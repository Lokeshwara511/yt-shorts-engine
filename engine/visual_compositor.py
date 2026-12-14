from __future__ import annotations

import math
import os
import re
import subprocess
import wave
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel

from engine import AudioPackage, ScriptBeat, ViralScript, WordTimestamp
from engine.config import CHANNELS
from engine.media_fetcher import MediaAsset, fetch_real_media_candidates, generate_flux_image, prepare_vertical_canvas
from engine.motion_graphics import FPS, HEIGHT, WIDTH, MotionGraphicsRenderer, encode_image_b64

MAX_FLUX_SCENES = 3
MAX_STATIC_CLIP_SEC = 3.2
SAMPLE_RATE = 48000

CandidateScorer = Callable[[list[MediaAsset], ScriptBeat, str], Optional[MediaAsset]]


class VisualSegmentReport(BaseModel):
    beat_index: int
    beat_type: str
    layer: str
    source: str
    duration_sec: float
    sub_cuts: int = 1
    asset_path: str = ""


class RenderResult(BaseModel):
    video_path: str
    duration_sec: float
    real_media_pct: float
    motion_graphic_pct: float
    flux_pct: float
    flux_scenes_used: int
    segments: list[VisualSegmentReport]


def _run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {proc.stderr[-800:]}")
    return proc.stdout


def _ffmpeg_has_filter(name: str) -> bool:
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True)
    return bool(re.search(rf"\b{re.escape(name)}\b", proc.stdout))


def compute_subcut_spans(start: float, end: float, words: list[WordTimestamp], max_clip_sec: float = MAX_STATIC_CLIP_SEC) -> list[tuple[float, float]]:
    dur = end - start
    if dur <= max_clip_sec:
        return [(start, end)]
    n_parts = max(2, math.ceil(dur / max_clip_sec))
    spans: list[tuple[float, float]] = []
    cur = start
    for idx in range(1, n_parts):
        ideal = start + (dur * idx / n_parts)
        lo = cur + 1.4
        hi = min(end - 1.0, cur + max_clip_sec)
        if lo >= hi:
            cut = ideal
        else:
            candidates = [w.start for w in words if lo <= w.start <= hi]
            cut = min(candidates, key=lambda t: abs(t - ideal)) if candidates else min(max(ideal, lo), hi)
        spans.append((cur, cut))
        cur = cut
    spans.append((cur, end))
    return [(round(a, 4), round(b, 4)) for a, b in spans if (b - a) >= 0.20]


def render_image_subclip(canvas_jpg: str, duration_sec: float, punch_in: bool, out_mp4: str) -> str:
    frames = max(1, int(round(duration_sec * FPS)))
    denom = max(1, frames - 1)
    z_expr = f"1.24+0.04*on/{denom}" if punch_in else f"1.00+0.07*on/{denom}"
    vf = f"zoompan=z='{z_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={WIDTH}x{HEIGHT}:fps={FPS},format=yuv420p"
    _run_cmd(["ffmpeg", "-y", "-i", canvas_jpg, "-vf", vf, "-t", f"{duration_sec:.4f}", "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-an", out_mp4])
    return out_mp4


def _fmt_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    return f"{int(sec // 3600)}:{int((sec % 3600) // 60):02d}:{sec % 60.0:05.2f}"


def group_caption_chunks(words: list[WordTimestamp], max_words: int = 3) -> list[list[WordTimestamp]]:
    chunks, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) >= max_words or sum(len(x.word) for x in cur) >= 17 or (re.search(r"[.!?,;:]$", w.word) and len(cur) >= 2):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def build_safe_zone_ass(words: list[WordTimestamp], channel_key: str, out_ass: Path) -> Path:
    hi_color = CHANNELS[channel_key]["highlight_color"]
    header = (
        f"[Script Info]\nScriptType: v4.00+\nPlayResX: {WIDTH}\nPlayResY: {HEIGHT}\nWrapStyle: 2\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: ShortsSafe,DejaVu Sans,78,&H00FFFFFF,{hi_color},&H00000000,&H96000000,-1,0,0,0,100,100,1,0,1,6,2,2,80,190,680,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = [header]
    for chunk in group_caption_chunks(words, max_words=3):
        for active_idx, active_word in enumerate(chunk):
            st = active_word.start
            en = max(active_word.end, chunk[active_idx + 1].start) if active_idx + 1 < len(chunk) else active_word.end
            if en <= st:
                en = st + 0.12
            parts = [
                f"{{\\c{hi_color}\\fscx108\\fscy108}}{t.word.replace('{','').replace('}','').upper()}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}"
                if j == active_idx else t.word.replace("{", "").replace("}", "").upper()
                for j, t in enumerate(chunk)
            ]
            lines.append(f"Dialogue: 0,{_fmt_ass_time(st)},{_fmt_ass_time(en)},ShortsSafe,,0,0,0,,{' '.join(parts)}\n")
    out_ass.write_text("".join(lines), encoding="utf-8")
    return out_ass


def _render_caption_png_fallback(video_in: str, words: list[WordTimestamp], channel_key: str, work_dir: Path, video_out: str) -> str:
    chunks = group_caption_chunks(words, max_words=3)
    if not chunks:
        subprocess.run(["cp", video_in, video_out], check=True)
        return video_out
    accent_rgb = (240, 190, 82) if channel_key == "bharat" else (0, 229, 255)
    font = ImageFont.load_default()
    for fp in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        if os.path.exists(fp):
            try:
                font = ImageFont.truetype(fp, size=66)
                break
            except Exception:
                continue
    inputs, filters, prev_label = ["-i", video_in], [], "0:v"
    cap_dir = work_dir / "cap_pngs"
    cap_dir.mkdir(exist_ok=True)
    for idx, chunk in enumerate(chunks):
        st, en = chunk[0].start, max(chunk[0].start + 0.15, chunk[-1].end)
        text = " ".join(w.word.upper() for w in chunk)
        canvas = Image.new("RGBA", (WIDTH, 180), (0, 0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = max(80, min((WIDTH - 190 - tw) // 2 + 40, WIDTH - 190 - tw))
        draw.text((tx, (180 - th) // 2), text, font=font, fill=accent_rgb + (255,), stroke_width=6, stroke_fill=(0, 0, 0, 255))
        png_path = str(cap_dir / f"c_{idx:03d}.png")
        canvas.save(png_path)
        inputs.extend(["-i", png_path])
        out_label = f"v{idx}"
        filters.append(f"[{prev_label}][{idx + 1}:v]overlay=0:1140:enable='between(t,{st:.3f},{en:.3f})'[{out_label}]")
        prev_label = out_label
    _run_cmd(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(filters), "-map", f"[{prev_label}]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-an", video_out])
    return video_out


def synthesize_tick_sfx(out_wav: str) -> str:
    dur = 0.045
    t = np.linspace(0.0, dur, int(SAMPLE_RATE * dur), endpoint=False, dtype=np.float64)
    sig = (np.sin(2.0 * math.pi * 1650.0 * t) + 0.5 * np.sin(2.0 * math.pi * 3300.0 * t)) * np.exp(-t * 95.0)
    pcm = np.clip((sig / (np.max(np.abs(sig)) or 1.0)) * 0.65 * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SAMPLE_RATE); wf.writeframes(pcm.tobytes())
    return out_wav


def mix_graphic_ticks(master_audio_wav: str, tick_times: list[float], duration_sec: float, work_dir: Path) -> str:
    valid_ticks = [round(t, 4) for t in tick_times if 0.15 < t < (duration_sec - 0.1)]
    if not valid_ticks:
        return master_audio_wav
    tick_wav = synthesize_tick_sfx(str(work_dir / "tick_sfx.wav"))
    out_wav = str(work_dir / "master_with_ticks.wav")
    inputs, filters, mix_labels = ["-i", master_audio_wav], [], ["[0:a]"]
    for i, ts in enumerate(valid_ticks, 1):
        inputs.extend(["-i", tick_wav])
        ms = int(round(ts * 1000))
        filters.append(f"[{i}:a]volume=-18dB,adelay={ms}|{ms}[tk{i}]")
        mix_labels.append(f"[tk{i}]")
    filters.append(f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=0:normalize=0,alimiter=limit=0.89,atrim=0:{duration_sec:.4f}[aout]")
    _run_cmd(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(filters), "-map", "[aout]", "-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", out_wav])
    return out_wav


def _pick_candidate(candidates: list[MediaAsset], beat: ScriptBeat, channel_key: str, scorer: Optional[CandidateScorer]) -> Optional[MediaAsset]:
    if not candidates:
        return None
    return scorer(candidates, beat, channel_key) if scorer is not None else candidates[0]


async def compose_3layer_video(
    script: ViralScript, audio_pkg: AudioPackage, channel_key: str,
    work_dir: Path, out_mp4: str, candidate_scorer: Optional[CandidateScorer] = None,
) -> RenderResult:
    work_dir.mkdir(parents=True, exist_ok=True)
    theme = CHANNELS[channel_key]["theme"]
    used_urls: set[str] = set()
    clip_paths, reports, tick_times = [], [], []
    flux_used = 0
    beat_timings, total_dur = audio_pkg.beat_timings, audio_pkg.duration_sec

    async with MotionGraphicsRenderer() as mg:
        for idx, (beat, bt) in enumerate(zip(script.beats, beat_timings)):
            seg_start = 0.0 if idx == 0 else beat_timings[idx - 1].end
            seg_end = total_dur if idx == len(beat_timings) - 1 else bt.end
            seg_dur = max(0.35, seg_end - seg_start)

            if idx == 0 and beat.beat_type == "anchor_hook":
                left_cands = fetch_real_media_candidates(channel_key, script.split_left_query, script.split_left_query, script.split_left_query, work_dir, "b0_left", used_urls, limit=2)
                left_asset = _pick_candidate(left_cands, beat, channel_key, candidate_scorer) or (left_cands[0] if left_cands else None)
                if left_asset and left_asset.url:
                    used_urls.add(left_asset.url)
                right_cands = fetch_real_media_candidates(channel_key, script.split_right_query, script.split_right_query, script.split_right_query, work_dir, "b0_right", used_urls, limit=2)
                right_asset = _pick_candidate(right_cands, beat, channel_key, candidate_scorer) or (right_cands[0] if right_cands else None)
                if right_asset and right_asset.url:
                    used_urls.add(right_asset.url)
                seg_mp4 = str(work_dir / f"seg_{idx:02d}_split.mp4")
                await mg.render_template("split_hook", {
                    "theme": theme, "left_label": script.split_left_label, "right_label": script.split_right_label,
                    "left_img_b64": encode_image_b64(left_asset.path if left_asset else None),
                    "right_img_b64": encode_image_b64(right_asset.path if right_asset else None),
                    "left_credit": left_asset.attribution if left_asset else "",
                    "right_credit": right_asset.attribution if right_asset else "",
                }, seg_dur, seg_mp4)
                clip_paths.append(seg_mp4)
                reports.append(VisualSegmentReport(beat_index=idx, beat_type=beat.beat_type, layer="motion_graphic", source="playwright:split_hook", duration_sec=round(seg_dur, 3), sub_cuts=1, asset_path=seg_mp4))
                continue

            if beat.visual_layer == "motion_graphic" or beat.graphic_data is not None:
                bg_cands = fetch_real_media_candidates(channel_key, beat.wikimedia_query or script.topic_title, beat.nasa_query, beat.visual_cue or script.topic_title, work_dir, f"b{idx}_bg", used_urls, limit=1)
                bg_asset = bg_cands[0] if bg_cands else None
                if bg_asset and bg_asset.url:
                    used_urls.add(bg_asset.url)
                seg_mp4 = str(work_dir / f"seg_{idx:02d}_mg.mp4")
                gd = beat.graphic_data
                if gd is not None and gd.chart_type == "metric_bar":
                    await mg.render_template("metric_bar", {
                        "theme": theme, "title": gd.title, "left_label": gd.left_label, "left_value": gd.left_value, "left_unit": gd.left_unit,
                        "right_label": gd.right_label, "right_value": gd.right_value, "right_unit": gd.right_unit, "callout_note": gd.callout_note,
                        "bg_img_b64": encode_image_b64(bg_asset.path if bg_asset else None),
                    }, seg_dur, seg_mp4)
                    src_tag = "playwright:metric_bar"
                else:
                    await mg.render_template("spec_card", {
                        "theme": theme, "badge": "MECHANISM SPEC" if channel_key == "engineered" else "VERIFIED FACT",
                        "headline": gd.title if gd else (beat.visual_cue or script.topic_title),
                        "stat_value": f"{gd.right_value:g}{gd.right_unit}" if gd else "",
                        "stat_label": gd.right_label if gd else "",
                        "note": gd.callout_note if gd else beat.display_text,
                        "bg_img_b64": encode_image_b64(bg_asset.path if bg_asset else None),
                    }, seg_dur, seg_mp4)
                    src_tag = "playwright:spec_card"
                tick_times.append(seg_start)
                clip_paths.append(seg_mp4)
                reports.append(VisualSegmentReport(beat_index=idx, beat_type=beat.beat_type, layer="motion_graphic", source=src_tag, duration_sec=round(seg_dur, 3), sub_cuts=1, asset_path=seg_mp4))
                continue

            chosen_asset, chosen_layer = None, "real_media"
            if beat.visual_layer == "flux_ai" and flux_used < MAX_FLUX_SCENES:
                chosen_asset = generate_flux_image(beat.flux_prompt or beat.visual_cue or beat.display_text, channel_key, work_dir / f"b{idx}_flux.jpg")
                if chosen_asset is not None:
                    flux_used += 1
                    chosen_layer = "flux_ai"

            if chosen_asset is None:
                cands = fetch_real_media_candidates(channel_key, beat.wikimedia_query or script.topic_title, beat.nasa_query, beat.visual_cue or script.topic_title, work_dir, f"b{idx}_real", used_urls, limit=3)
                chosen_asset = _pick_candidate(cands, beat, channel_key, candidate_scorer)
                if chosen_asset is not None:
                    chosen_layer = "real_media"
                    if chosen_asset.url:
                        used_urls.add(chosen_asset.url)

            if chosen_asset is None:
                seg_mp4 = str(work_dir / f"seg_{idx:02d}_fallback_card.mp4")
                await mg.render_template("spec_card", {
                    "theme": theme, "badge": beat.beat_type.replace("_", " ").upper(),
                    "headline": beat.visual_cue or script.topic_title, "stat_value": "", "stat_label": "",
                    "note": beat.display_text, "bg_img_b64": "",
                }, seg_dur, seg_mp4)
                tick_times.append(seg_start)
                clip_paths.append(seg_mp4)
                reports.append(VisualSegmentReport(beat_index=idx, beat_type=beat.beat_type, layer="motion_graphic", source="playwright:spec_card_fallback", duration_sec=round(seg_dur, 3), sub_cuts=1, asset_path=seg_mp4))
                continue

            canvas_jpg = prepare_vertical_canvas(chosen_asset.path, str(work_dir / f"b{idx}_canvas.jpg"), attribution=chosen_asset.attribution if chosen_layer == "real_media" else "")
            spans = compute_subcut_spans(seg_start, seg_end, audio_pkg.words, MAX_STATIC_CLIP_SEC)
            for s_idx, (s_a, s_b) in enumerate(spans):
                sub_mp4 = str(work_dir / f"seg_{idx:02d}_sub_{s_idx:02d}.mp4")
                render_image_subclip(canvas_jpg, max(0.25, s_b - s_a), punch_in=(s_idx % 2 == 1), out_mp4=sub_mp4)
                clip_paths.append(sub_mp4)
            reports.append(VisualSegmentReport(beat_index=idx, beat_type=beat.beat_type, layer=chosen_layer, source=chosen_asset.source, duration_sec=round(seg_dur, 3), sub_cuts=len(spans), asset_path=chosen_asset.path))

    concat_file = work_dir / "video_concat.txt"
    with open(concat_file, "w", encoding="utf-8") as f:
        for cp in clip_paths:
            f.write(f"file '{str(Path(cp).resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'\n")

    raw_video = str(work_dir / "video_raw.mp4")
    _run_cmd(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file), "-t", f"{total_dur:.4f}", "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-an", raw_video])

    captioned_video = str(work_dir / "video_captioned.mp4")
    if audio_pkg.words:
        ass_path = build_safe_zone_ass(audio_pkg.words, channel_key, work_dir / "captions.ass")
        if _ffmpeg_has_filter("ass"):
            esc_ass = str(ass_path.resolve()).replace("\\", "\\\\").replace(":", "\\:")
            _run_cmd(["ffmpeg", "-y", "-i", raw_video, "-vf", f"ass='{esc_ass}'", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-an", captioned_video])
        else:
            print("[Captions] Local ffmpeg lacks libass; using Pillow PNG caption overlay fallback.")
            _render_caption_png_fallback(raw_video, audio_pkg.words, channel_key, work_dir, captioned_video)
    else:
        captioned_video = raw_video

    final_audio = mix_graphic_ticks(audio_pkg.master_audio_path, tick_times, total_dur, work_dir)
    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    _run_cmd(["ffmpeg", "-y", "-i", captioned_video, "-i", final_audio, "-t", f"{total_dur:.4f}", "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out_mp4])

    tot_seg = sum(r.duration_sec for r in reports) or 1.0
    real_pct = round(100.0 * sum(r.duration_sec for r in reports if r.layer == "real_media") / tot_seg, 1)
    mg_pct = round(100.0 * sum(r.duration_sec for r in reports if r.layer == "motion_graphic") / tot_seg, 1)
    flux_pct = round(100.0 * sum(r.duration_sec for r in reports if r.layer == "flux_ai") / tot_seg, 1)
    print(f"[Compositor] Rendered {out_mp4} ({total_dur:.2f}s) | Real Media: {real_pct}% | Motion Graphics: {mg_pct}% | FLUX AI: {flux_pct}% ({flux_used}/{MAX_FLUX_SCENES})")
    return RenderResult(video_path=out_mp4, duration_sec=round(total_dur, 4), real_media_pct=real_pct, motion_graphic_pct=mg_pct, flux_pct=flux_pct, flux_scenes_used=flux_used, segments=reports)
