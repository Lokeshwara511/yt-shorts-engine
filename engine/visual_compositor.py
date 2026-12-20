from __future__ import annotations

import math
import os
import re
import subprocess
import wave
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

from engine import AudioPackage, BeatTiming, ScriptBeat, ViralScript, WordTimestamp
from engine.audio_engine import ensure_bgm_wav, mix_audio_with_mute_drop, synthesize_impact_sfx
from engine.config import (
    CAPTION_SAFE_ZONE,
    CHANNELS,
    CHANNEL_BRAND_TOKENS,
    PRE_TWIST_MUTE_SEC,
    SAFE_ZONE,
)
from engine.media_fetcher import MediaAsset, fetch_real_media_candidates, generate_flux_image, prepare_vertical_canvas
from engine.motion_graphics import (
    FPS,
    HEIGHT,
    WIDTH,
    MotionGraphicsRenderer,
    _hex_to_rgb,
    encode_image_b64,
    resolve_beat_status,
)

MAX_FLUX_SCENES = 3
MAX_STATIC_CLIP_SEC = 3.2
SAMPLE_RATE = 48000

CandidateScorer = Callable[[list[MediaAsset], ScriptBeat, str], Optional[MediaAsset]]


class VisualSegmentReport(BaseModel):
    beat_index: int
    beat_type: str
    arc_beat: Optional[str] = None
    state_status: str = "info"
    layer: str
    source: str
    duration_sec: float
    sub_cuts: int = 1
    asset_path: str = ""
    layout_boxes: list[dict[str, Any]] = Field(default_factory=list)


class RenderResult(BaseModel):
    video_path: str
    duration_sec: float
    real_media_pct: float
    motion_graphic_pct: float
    flux_pct: float
    flux_scenes_used: int
    pre_twist_mute_window: Optional[tuple[float, float]] = None
    caption_boxes: list[dict[str, Any]] = Field(default_factory=list)
    segments: list[VisualSegmentReport]


def _run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {proc.stderr[-800:]}")
    return proc.stdout


def _ffmpeg_has_filter(name: str) -> bool:
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True)
    return bool(re.search(rf"\b{re.escape(name)}\b", proc.stdout))


def compute_pre_twist_mute_window(
    beat_timings: list[BeatTiming],
    duration_sec: float,
    drop_sec: float = PRE_TWIST_MUTE_SEC,
) -> Optional[tuple[float, float]]:
    """Return a `drop_sec` mute-drop window right before mechanism_twist / worldview_flip."""
    twist_beat = next(
        (bt for bt in beat_timings if bt.beat_type in {"worldview_flip", "mechanism_twist"}),
        None,
    )
    if twist_beat is None:
        return None
    end_t = min(float(duration_sec), max(0.0, float(twist_beat.start)))
    start_t = max(0.0, end_t - float(drop_sec))
    if end_t - start_t < 0.05:
        return None
    return (round(start_t, 4), round(end_t, 4))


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


def group_caption_chunks(words: list[WordTimestamp], max_words: int = CAPTION_SAFE_ZONE["max_words"]) -> list[list[WordTimestamp]]:
    chunks, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) >= max_words or sum(len(x.word) for x in cur) >= 24 or (re.search(r"[.!?,;:]$", w.word) and len(cur) >= 2):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def build_safe_zone_ass(words: list[WordTimestamp], channel_key: str, out_ass: Path) -> Path:
    hi_color = CHANNELS[channel_key]["highlight_color"]
    margin_l = SAFE_ZONE["x_min"]
    margin_r = WIDTH - SAFE_ZONE["x_max"]
    margin_v = HEIGHT - (CAPTION_SAFE_ZONE["y_max"] - 36)
    header = (
        f"[Script Info]\nScriptType: v4.00+\nPlayResX: {WIDTH}\nPlayResY: {HEIGHT}\nWrapStyle: 2\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: ShortsSafe,DejaVu Sans,68,&H00FFFFFF,{hi_color},&H00000000,&H96000000,-1,0,0,0,100,100,1,0,1,6,2,2,{margin_l},{margin_r},{margin_v},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = [header]
    for chunk in group_caption_chunks(words, max_words=CAPTION_SAFE_ZONE["max_words"]):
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


def _load_caption_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _wrap_caption_lines(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: int) -> str:
    tokens = text.split()
    if not tokens:
        return text
    lines: list[str] = []
    cur = tokens[0]
    for tok in tokens[1:]:
        cand = f"{cur} {tok}"
        bbox = draw.textbbox((0, 0), cand, font=font, stroke_width=5)
        if (bbox[2] - bbox[0]) <= max_width:
            cur = cand
        else:
            lines.append(cur)
            cur = tok
    lines.append(cur)
    return "\n".join(lines[:2])


def _render_caption_png_fallback(
    video_in: str,
    words: list[WordTimestamp],
    channel_key: str,
    work_dir: Path,
    video_out: str,
) -> tuple[str, list[dict[str, Any]]]:
    chunks = group_caption_chunks(words, max_words=CAPTION_SAFE_ZONE["max_words"])
    if not chunks:
        subprocess.run(["cp", video_in, video_out], check=True)
        return video_out, []

    tokens = CHANNEL_BRAND_TOKENS.get(channel_key, CHANNEL_BRAND_TOKENS["bharat"])
    accent_rgb = _hex_to_rgb(tokens["accent"], (224, 122, 31))
    font = _load_caption_font(size=56)

    x_min = CAPTION_SAFE_ZONE["x_min"]
    x_max = CAPTION_SAFE_ZONE["x_max"]
    center_x = CAPTION_SAFE_ZONE["center_x"]
    overlay_y = 980
    overlay_h = 220  # 980..1200 px, strictly inside y: 900-1248 px
    max_text_w = (x_max - x_min) - 16

    inputs, filters, prev_label = ["-i", video_in], [], "0:v"
    cap_dir = work_dir / "cap_pngs"
    cap_dir.mkdir(exist_ok=True)
    caption_boxes: list[dict[str, Any]] = []

    for idx, chunk in enumerate(chunks):
        st, en = chunk[0].start, max(chunk[0].start + 0.15, chunk[-1].end)
        raw_text = " ".join(w.word.upper() for w in chunk)
        canvas = Image.new("RGBA", (WIDTH, overlay_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        wrapped = _wrap_caption_lines(draw, raw_text, font, max_text_w)
        bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, stroke_width=5, align="center")
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if tw > max_text_w:
            small_font = _load_caption_font(size=42)
            wrapped = _wrap_caption_lines(draw, raw_text, small_font, max_text_w)
            bbox = draw.multiline_textbbox((0, 0), wrapped, font=small_font, stroke_width=4, align="center")
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            use_font = small_font
            stroke_w = 4
        else:
            use_font = font
            stroke_w = 5

        tx = max(x_min, min(center_x - tw // 2, x_max - tw))
        ty = max(8, min((overlay_h - th) // 2, overlay_h - th - 8))
        draw.multiline_text(
            (tx, ty),
            wrapped,
            font=use_font,
            fill=accent_rgb + (255,),
            stroke_width=stroke_w,
            stroke_fill=(0, 0, 0, 255),
            align="center",
        )
        png_path = str(cap_dir / f"c_{idx:03d}.png")
        canvas.save(png_path)
        inputs.extend(["-i", png_path])
        out_label = f"v{idx}"
        filters.append(f"[{prev_label}][{idx + 1}:v]overlay=0:{overlay_y}:enable='between(t,{st:.3f},{en:.3f})'[{out_label}]")
        prev_label = out_label
        caption_boxes.append({
            "name": f"caption_{idx:03d}",
            "x": int(tx),
            "y": int(overlay_y + ty),
            "w": int(tw),
            "h": int(th),
        })

    _run_cmd([
        "ffmpeg", "-y", *inputs, "-filter_complex", f"{';'.join(filters)};[{prev_label}]format=yuv420p[vout]",
        "-map", "[vout]", "-r", str(FPS), "-color_range", "tv",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-an", video_out,
    ])
    return video_out, caption_boxes


def _build_flow_nodes(beat: ScriptBeat, state_status: str) -> list[dict[str, str]]:
    gd = beat.graphic_data
    if gd is not None:
        return [
            {"label": gd.left_label.upper(), "value": f"{gd.left_value:g}{gd.left_unit}"},
            {"label": "BOTTLENECK" if state_status == "fail" else "MECHANISM", "value": "VS"},
            {"label": gd.right_label.upper(), "value": f"{gd.right_value:g}{gd.right_unit}"},
        ]
    label_mid = "STRESS LIMIT" if state_status == "fail" else ("FIXED FLOW" if state_status == "pass" else "CORE MECHANISM")
    nums = re.findall(r"\b\d[\d,\.]*\s*(?:%|°[CF]?|mm|cm|m|km|kg|tons?|years?|min|sec|ms|x)?", beat.display_text)
    val_mid = nums[0].strip() if nums else ""
    return [
        {"label": "INPUT", "value": "LOAD"},
        {"label": label_mid, "value": val_mid},
        {"label": "RESULT", "value": "FAIL" if state_status == "fail" else ("HOLD" if state_status == "pass" else "OUTPUT")},
    ]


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
    brand_tokens = dict(CHANNEL_BRAND_TOKENS[channel_key])
    used_urls: set[str] = set()
    clip_paths, reports, tick_times = [], [], []
    flux_used = 0
    beat_timings, total_dur = audio_pkg.beat_timings, audio_pkg.duration_sec

    async with MotionGraphicsRenderer() as mg:
        for idx, (beat, bt) in enumerate(zip(script.beats, beat_timings)):
            seg_start = 0.0 if idx == 0 else beat_timings[idx - 1].end
            seg_end = total_dur if idx == len(beat_timings) - 1 else bt.end
            seg_dur = max(0.35, seg_end - seg_start)
            state_status = resolve_beat_status(beat.beat_type, beat.arc_beat or "")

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
                    "channel_key": channel_key,
                    "theme": theme,
                    "brand_tokens": brand_tokens,
                    "beat_type": beat.beat_type,
                    "arc_beat": beat.arc_beat or "",
                    "state_status": state_status,
                    "left_label": script.split_left_label,
                    "right_label": script.split_right_label,
                    "left_img_b64": encode_image_b64(left_asset.path if left_asset else None),
                    "right_img_b64": encode_image_b64(right_asset.path if right_asset else None),
                    "left_credit": left_asset.attribution if left_asset else "",
                    "right_credit": right_asset.attribution if right_asset else "",
                }, seg_dur, seg_mp4)
                clip_paths.append(seg_mp4)
                reports.append(VisualSegmentReport(
                    beat_index=idx, beat_type=beat.beat_type, arc_beat=beat.arc_beat,
                    state_status=state_status, layer="motion_graphic",
                    source="playwright:split_hook", duration_sec=round(seg_dur, 3),
                    sub_cuts=1, asset_path=seg_mp4, layout_boxes=list(mg.last_layout_boxes),
                ))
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
                        "channel_key": channel_key,
                        "theme": theme,
                        "brand_tokens": brand_tokens,
                        "beat_type": beat.beat_type,
                        "arc_beat": beat.arc_beat or "",
                        "state_status": state_status,
                        "title": gd.title, "left_label": gd.left_label, "left_value": gd.left_value, "left_unit": gd.left_unit,
                        "right_label": gd.right_label, "right_value": gd.right_value, "right_unit": gd.right_unit, "callout_note": gd.callout_note,
                        "bg_img_b64": encode_image_b64(bg_asset.path if bg_asset else None),
                    }, seg_dur, seg_mp4)
                    src_tag = "playwright:metric_bar"
                elif beat.arc_beat in {"escalation_1", "escalation_2", "escalation_3", "mechanism_twist"} or beat.beat_type == "worldview_flip":
                    await mg.render_template("flow_diagram", {
                        "channel_key": channel_key,
                        "theme": theme,
                        "brand_tokens": brand_tokens,
                        "beat_type": beat.beat_type,
                        "arc_beat": beat.arc_beat or "",
                        "state_status": state_status,
                        "eyebrow": "MECHANISM FLOW" if channel_key == "engineered" else "STRUCTURAL FLOW",
                        "headline": gd.title if gd else (beat.visual_cue or script.topic_title),
                        "note": gd.callout_note if gd else beat.display_text,
                        "flow_nodes": _build_flow_nodes(beat, state_status),
                    }, seg_dur, seg_mp4)
                    src_tag = "playwright:flow_diagram"
                else:
                    await mg.render_template("spec_card", {
                        "channel_key": channel_key,
                        "theme": theme,
                        "brand_tokens": brand_tokens,
                        "beat_type": beat.beat_type,
                        "arc_beat": beat.arc_beat or "",
                        "state_status": state_status,
                        "badge": "MECHANISM SPEC" if channel_key == "engineered" else "VERIFIED FACT",
                        "headline": gd.title if gd else (beat.visual_cue or script.topic_title),
                        "stat_value": f"{gd.right_value:g}{gd.right_unit}" if gd else "",
                        "stat_label": gd.right_label if gd else "",
                        "note": gd.callout_note if gd else beat.display_text,
                        "bg_img_b64": encode_image_b64(bg_asset.path if bg_asset else None),
                    }, seg_dur, seg_mp4)
                    src_tag = "playwright:spec_card"
                tick_times.append(seg_start)
                clip_paths.append(seg_mp4)
                reports.append(VisualSegmentReport(
                    beat_index=idx, beat_type=beat.beat_type, arc_beat=beat.arc_beat,
                    state_status=state_status, layer="motion_graphic",
                    source=src_tag, duration_sec=round(seg_dur, 3),
                    sub_cuts=1, asset_path=seg_mp4, layout_boxes=list(mg.last_layout_boxes),
                ))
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
                tpl = "flow_diagram" if state_status in {"fail", "pass"} else "spec_card"
                await mg.render_template(tpl, {
                    "channel_key": channel_key,
                    "theme": theme,
                    "brand_tokens": brand_tokens,
                    "beat_type": beat.beat_type,
                    "arc_beat": beat.arc_beat or "",
                    "state_status": state_status,
                    "badge": (beat.arc_beat or beat.beat_type).replace("_", " ").upper(),
                    "headline": beat.visual_cue or script.topic_title,
                    "stat_value": "",
                    "stat_label": "",
                    "note": beat.display_text,
                    "bg_img_b64": "",
                    "flow_nodes": _build_flow_nodes(beat, state_status),
                }, seg_dur, seg_mp4)
                tick_times.append(seg_start)
                clip_paths.append(seg_mp4)
                reports.append(VisualSegmentReport(
                    beat_index=idx, beat_type=beat.beat_type, arc_beat=beat.arc_beat,
                    state_status=state_status, layer="motion_graphic",
                    source=f"playwright:{tpl}_fallback", duration_sec=round(seg_dur, 3),
                    sub_cuts=1, asset_path=seg_mp4, layout_boxes=list(mg.last_layout_boxes),
                ))
                continue

            canvas_jpg = prepare_vertical_canvas(chosen_asset.path, str(work_dir / f"b{idx}_canvas.jpg"), attribution=chosen_asset.attribution if chosen_layer == "real_media" else "")
            spans = compute_subcut_spans(seg_start, seg_end, audio_pkg.words, MAX_STATIC_CLIP_SEC)
            for s_idx, (s_a, s_b) in enumerate(spans):
                sub_mp4 = str(work_dir / f"seg_{idx:02d}_sub_{s_idx:02d}.mp4")
                render_image_subclip(canvas_jpg, max(0.25, s_b - s_a), punch_in=(s_idx % 2 == 1), out_mp4=sub_mp4)
                clip_paths.append(sub_mp4)
            reports.append(VisualSegmentReport(
                beat_index=idx, beat_type=beat.beat_type, arc_beat=beat.arc_beat,
                state_status=state_status, layer=chosen_layer,
                source=chosen_asset.source, duration_sec=round(seg_dur, 3),
                sub_cuts=len(spans), asset_path=chosen_asset.path,
            ))

    concat_file = work_dir / "video_concat.txt"
    with open(concat_file, "w", encoding="utf-8") as f:
        for cp in clip_paths:
            f.write(f"file '{str(Path(cp).resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'\n")

    raw_video = str(work_dir / "video_raw.mp4")
    _run_cmd([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
        "-t", f"{total_dur:.4f}", "-r", str(FPS),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-an", raw_video,
    ])

    captioned_video = str(work_dir / "video_captioned.mp4")
    caption_boxes: list[dict[str, Any]] = []
    if audio_pkg.words:
        ass_path = build_safe_zone_ass(audio_pkg.words, channel_key, work_dir / "captions.ass")
        if _ffmpeg_has_filter("ass"):
            esc_ass = str(ass_path.resolve()).replace("\\", "\\\\").replace(":", "\\:")
            _run_cmd([
                "ffmpeg", "-y", "-i", raw_video, "-vf", f"ass='{esc_ass}'",
                "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-an", captioned_video,
            ])
        else:
            print("[Captions] Local ffmpeg lacks libass; using Pillow PNG caption overlay fallback.")
            _, caption_boxes = _render_caption_png_fallback(raw_video, audio_pkg.words, channel_key, work_dir, captioned_video)
    else:
        captioned_video = raw_video

    # Keep BGM ducked under narration with a 0.4s mute-drop right before mechanism_twist (worldview_flip).
    pre_twist_window = compute_pre_twist_mute_window(beat_timings, total_dur, drop_sec=PRE_TWIST_MUTE_SEC)
    base_audio = audio_pkg.master_audio_path
    if pre_twist_window is not None and audio_pkg.voice_only_path and Path(audio_pkg.voice_only_path).exists():
        bgm_wav = ensure_bgm_wav(channel_key, total_dur, work_dir)
        sfx_wav = synthesize_impact_sfx(str(work_dir / "compositor_impact.wav"))
        remixed_wav = str(work_dir / "master_pretwist.wav")
        mix_audio_with_mute_drop(
            voice_wav=audio_pkg.voice_only_path,
            bgm_wav=bgm_wav,
            impact_sfx_wav=sfx_wav,
            duration_sec=total_dur,
            mute_drop_window=audio_pkg.mute_drop_window,
            impact_sfx_time=audio_pkg.impact_sfx_time,
            out_master_wav=remixed_wav,
            extra_mute_windows=[pre_twist_window],
        )
        base_audio = remixed_wav

    final_audio = mix_graphic_ticks(base_audio, tick_times, total_dur, work_dir)
    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    _run_cmd([
        "ffmpeg", "-y", "-i", captioned_video, "-i", final_audio,
        "-t", f"{total_dur:.4f}", "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out_mp4,
    ])

    tot_seg = sum(r.duration_sec for r in reports) or 1.0
    real_pct = round(100.0 * sum(r.duration_sec for r in reports if r.layer == "real_media") / tot_seg, 1)
    mg_pct = round(100.0 * sum(r.duration_sec for r in reports if r.layer == "motion_graphic") / tot_seg, 1)
    flux_pct = round(100.0 * sum(r.duration_sec for r in reports if r.layer == "flux_ai") / tot_seg, 1)
    print(
        f"[Compositor] Rendered {out_mp4} ({total_dur:.2f}s) | "
        f"Real Media: {real_pct}% | Motion Graphics: {mg_pct}% | FLUX AI: {flux_pct}% ({flux_used}/{MAX_FLUX_SCENES}) | "
        f"Pre-twist mute-drop: {pre_twist_window}"
    )
    return RenderResult(
        video_path=out_mp4,
        duration_sec=round(total_dur, 4),
        real_media_pct=real_pct,
        motion_graphic_pct=mg_pct,
        flux_pct=flux_pct,
        flux_scenes_used=flux_used,
        pre_twist_mute_window=pre_twist_window,
        caption_boxes=caption_boxes,
        segments=reports,
    )

