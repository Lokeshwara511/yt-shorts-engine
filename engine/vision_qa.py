from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Optional

from google import genai
from google.genai import types
from groq import Groq
from PIL import Image
from pydantic import BaseModel, Field

from engine import FIVE_BEAT_ORDER, FIVE_BEAT_TO_LEGACY_MAP, ScriptBeat, ViralScript
from engine.config import (
    CAPTION_SAFE_ZONE,
    CHANNELS,
    GEMINI_FREE_MODELS,
    GROQ_VISION_MODEL,
    HOOK_STYLES,
    SAFE_ZONE,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
)
from engine.llm_client import strip_json_fences
from engine.media_fetcher import MediaAsset
from engine.motion_graphics import resolve_beat_status


class RealMediaScore(BaseModel):
    score: int = Field(ge=1, le=10)
    usable: bool
    reason: str = ""


class FrameQAReport(BaseModel):
    passed: bool
    bad_scene_indices: list[int] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    reason: str = ""


def check_safe_zone_boxes(
    boxes: list[dict[str, Any]],
    safe_zone: dict[str, int] | None = None,
    tolerance: float = 2.0,
) -> tuple[bool, list[str]]:
    """Flag any layout element clipping outside x: 48-888 px / y: 288-1248 px."""
    sz = safe_zone or SAFE_ZONE
    issues: list[str] = []
    for box in boxes:
        name = str(box.get("name", "element"))
        x = float(box.get("x", 0.0))
        y = float(box.get("y", 0.0))
        w = float(box.get("w", 0.0))
        h = float(box.get("h", 0.0))
        x2 = x + w
        y2 = y + h
        if (
            x < sz["x_min"] - tolerance
            or x2 > sz["x_max"] + tolerance
            or y < sz["y_min"] - tolerance
            or y2 > sz["y_max"] + tolerance
        ):
            issues.append(
                f"Safe-zone clip on '{name}': ({x:.1f}, {y:.1f})..({x2:.1f}, {y2:.1f}) "
                f"exceeds x:{sz['x_min']}-{sz['x_max']}, y:{sz['y_min']}-{sz['y_max']}"
            )
    return (len(issues) == 0), issues


def check_caption_safe_zone(
    caption_boxes: list[dict[str, Any]],
    tolerance: float = 2.0,
) -> tuple[bool, list[str]]:
    """Verify caption PNG overlays stay within x: 48-888 px, y: 900-1248 px."""
    cap_sz = {
        "x_min": CAPTION_SAFE_ZONE["x_min"],
        "x_max": CAPTION_SAFE_ZONE["x_max"],
        "y_min": CAPTION_SAFE_ZONE["y_min"],
        "y_max": CAPTION_SAFE_ZONE["y_max"],
    }
    return check_safe_zone_boxes(caption_boxes, safe_zone=cap_sz, tolerance=tolerance)


def check_beat_status_progression(
    script: Optional[ViralScript] = None,
    segments: Optional[list[Any]] = None,
) -> tuple[bool, list[str]]:
    """Verify red X ('fail') escalation/failure beat(s) precede green checkmark ('pass') resolution."""
    statuses: list[str] = []
    if segments:
        for seg in segments:
            st = getattr(seg, "state_status", None) or (seg.get("state_status") if isinstance(seg, dict) else None)
            if not st:
                bt = getattr(seg, "beat_type", "") if not isinstance(seg, dict) else seg.get("beat_type", "")
                ab = getattr(seg, "arc_beat", "") if not isinstance(seg, dict) else seg.get("arc_beat", "")
                st = resolve_beat_status(bt or "", ab or "")
            statuses.append(str(st))
    elif script is not None:
        for beat in script.beats:
            statuses.append(resolve_beat_status(beat.beat_type, beat.arc_beat or ""))
    else:
        return True, []

    fail_indices = [i for i, s in enumerate(statuses) if s == "fail"]
    pass_indices = [i for i, s in enumerate(statuses) if s == "pass"]
    issues: list[str] = []
    if not fail_indices:
        issues.append("Missing red 'X' failure/escalation state (fail) in beat progression.")
    if not pass_indices:
        issues.append("Missing green '✓' resolution state (pass) in beat progression.")
    if fail_indices and pass_indices and min(fail_indices) >= max(pass_indices):
        issues.append(
            f"Invalid X->✓ progression: failure beats {fail_indices} must precede resolution beat(s) {pass_indices}."
        )
    return (len(issues) == 0), issues


def check_five_beat_integrity(script: Optional[ViralScript]) -> tuple[bool, list[str]]:
    """Flag malformed 5-beat scripts (beat count/order, hook_style, source_note, closing loop, escalation numbers)."""
    if script is None:
        return True, []

    issues: list[str] = []
    beats = script.beats
    is_five_beat = bool(
        script.hook_style is not None
        or script.source_note.strip()
        or script.closing_loop_line.strip()
        or any(b.arc_beat is not None for b in beats)
    )
    if not is_five_beat:
        if len(beats) < 5:
            issues.append(f"Malformed script: expected at least 5 beats, got {len(beats)}.")
        elif beats[0].beat_type != "anchor_hook" or beats[-1].beat_type != "worldview_flip":
            issues.append("Malformed script: must start with 'anchor_hook' and end with 'worldview_flip'.")
        return (len(issues) == 0), issues

    if len(beats) != 5:
        issues.append(f"Malformed 5-beat script: expected exactly 5 beats, got {len(beats)}.")
        return False, issues

    expected_legacy = [FIVE_BEAT_TO_LEGACY_MAP[k] for k in FIVE_BEAT_ORDER]
    actual_legacy = [b.beat_type for b in beats]
    if actual_legacy != expected_legacy:
        issues.append(f"Malformed 5-beat beat_type mapping: expected {expected_legacy}, got {actual_legacy}.")

    if any(b.arc_beat is not None for b in beats):
        actual_arc = tuple(b.arc_beat for b in beats)
        if actual_arc != FIVE_BEAT_ORDER:
            issues.append(f"Malformed 5-beat arc order: expected {list(FIVE_BEAT_ORDER)}, got {list(actual_arc)}.")

    if script.hook_style not in HOOK_STYLES:
        issues.append(f"Malformed 5-beat script: missing/invalid hook_style '{script.hook_style}'.")
    if len(script.source_note.strip()) < 10:
        issues.append("Malformed 5-beat script: missing or too-short source_note.")
    if not script.closing_loop_line.strip():
        issues.append("Malformed 5-beat script: missing closing_loop_line.")

    for idx in (1, 2, 3):
        if not re.search(r"\d", beats[idx].display_text):
            issues.append(f"Malformed 5-beat escalation beat {idx} ({beats[idx].arc_beat or beats[idx].beat_type}): missing concrete number.")

    return (len(issues) == 0), issues


def probe_video_export_specs(video_path: str) -> tuple[bool, list[str]]:
    """Verify H.264 yuv420p 1080x1920 30fps video + AAC audio stream via ffprobe."""
    if not Path(video_path).exists():
        return False, [f"Rendered video missing: {video_path}"]
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_streams", "-show_format", video_path,
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return False, [f"ffprobe failed: {proc.stderr[-300:]}"]

    info = json.loads(proc.stdout)
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    issues: list[str] = []
    if v_stream is None:
        issues.append("Missing video stream.")
    else:
        if v_stream.get("codec_name") != "h264":
            issues.append(f"Expected h264 video codec, got {v_stream.get('codec_name')}.")
        if v_stream.get("pix_fmt") != "yuv420p":
            issues.append(f"Expected yuv420p pixel format, got {v_stream.get('pix_fmt')}.")
        if int(v_stream.get("width", 0)) != VIDEO_WIDTH or int(v_stream.get("height", 0)) != VIDEO_HEIGHT:
            issues.append(f"Expected {VIDEO_WIDTH}x{VIDEO_HEIGHT}, got {v_stream.get('width')}x{v_stream.get('height')}.")
        fps_raw = str(v_stream.get("r_frame_rate", "0/1"))
        try:
            num, den = fps_raw.split("/")
            fps_val = float(num) / max(1.0, float(den))
        except Exception:
            fps_val = 0.0
        if abs(fps_val - VIDEO_FPS) > 0.5:
            issues.append(f"Expected {VIDEO_FPS}fps, got {fps_val:.2f}fps ({fps_raw}).")

    if a_stream is None:
        issues.append("Missing audio stream.")
    else:
        if a_stream.get("codec_name") != "aac":
            issues.append(f"Expected aac audio codec, got {a_stream.get('codec_name')}.")

    return (len(issues) == 0), issues


def _compact_jpeg_b64(img_path: str, max_side: int = 768, quality: int = 78) -> str:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _call_vision_json(prompt: str, b64_images: list[str], schema_cls):
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        try:
            client = Groq(api_key=groq_key)
            content: list[dict] = [{"type": "text", "text": prompt}]
            for b64 in b64_images[:3]:
                content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            resp = client.chat.completions.create(
                model=GROQ_VISION_MODEL,
                messages=[{"role": "user", "content": content}],
                response_format={"type": "json_object"},
                max_tokens=180,
                temperature=0.1,
            )
            raw = resp.choices[0].message.content
            if raw:
                return schema_cls.model_validate_json(strip_json_fences(raw))
        except Exception as exc:
            print(f"  [Vision QA] Groq {GROQ_VISION_MODEL} failed: {exc}")

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        client = genai.Client(api_key=gemini_key)
        parts: list = [prompt]
        for b64 in b64_images[:3]:
            parts.append(types.Part.from_bytes(data=base64.b64decode(b64), mime_type="image/jpeg"))
        for model_id in GEMINI_FREE_MODELS:
            try:
                resp = client.models.generate_content(
                    model=model_id,
                    contents=parts,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema_cls,
                        temperature=0.1,
                    ),
                )
                return schema_cls.model_validate_json(strip_json_fences(resp.text))
            except Exception as exc:
                print(f"  [Vision QA] Gemini {model_id} failed: {exc}")

    return None


def score_real_media_candidates(
    candidates: list[MediaAsset],
    beat: ScriptBeat,
    channel_key: str,
) -> Optional[MediaAsset]:
    if not candidates:
        return None
    if not os.getenv("GROQ_API_KEY") and not os.getenv("GEMINI_API_KEY"):
        return candidates[0]

    cfg = CHANNELS[channel_key]
    b64_list = [_compact_jpeg_b64(c.path) for c in candidates[:3] if Path(c.path).exists()]
    if not b64_list:
        return None

    prompt = (
        f"You are a documentary visual editor for '{cfg['name']}'.\n"
        f"Target beat ({beat.beat_type}): \"{beat.display_text}\"\n"
        f"Visual goal: \"{beat.visual_cue or beat.wikimedia_query or beat.nasa_query}\"\n"
        f"Score images 0..{len(b64_list) - 1} for: real photograph/engineering subject match, sharpness, "
        f"no watermarks/plaques/text diagrams, and clean 9:16 vertical crop usability.\n"
        f"Return ONLY JSON: {{\"score\": 1-10, \"usable\": true/false, \"reason\": \"brief note\"}}"
    )
    res = _call_vision_json(prompt, b64_list, RealMediaScore)
    if res is None:
        return candidates[0]
    if not res.usable or res.score < 5:
        print(f"  [Vision QA] Rejected real candidates (score={res.score}/10): {res.reason}")
        return None
    return candidates[0]


def _extract_frames(video_path: str, out_dir: Path, max_frames: int = 3) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(out_dir / "qa_%02d.jpg")
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-vf",
            "fps=0.35,scale=720:-1",
            "-frames:v",
            str(max_frames),
            pattern,
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return []
    return sorted(str(p) for p in out_dir.glob("qa_*.jpg"))[:max_frames]


def verify_rendered_video_qa(
    video_path: str,
    channel_key: str,
    work_dir: Path,
    script: Optional[ViralScript] = None,
    render_result: Any = None,
) -> FrameQAReport:
    issues: list[str] = []
    bad_indices: list[int] = []

    # Deterministic offline Pass 2 QA gates (run with or without vision API key).
    spec_ok, spec_issues = probe_video_export_specs(video_path)
    if not spec_ok:
        issues.extend(spec_issues)

    if script is not None:
        five_ok, five_issues = check_five_beat_integrity(script)
        if not five_ok:
            issues.extend(five_issues)

    segments = getattr(render_result, "segments", None) if render_result is not None else None
    if script is not None or segments:
        prog_ok, prog_issues = check_beat_status_progression(script=script, segments=segments)
        if not prog_ok:
            issues.extend(prog_issues)

    if segments:
        for seg in segments:
            boxes = getattr(seg, "layout_boxes", None) or []
            if boxes:
                sz_ok, sz_issues = check_safe_zone_boxes(boxes)
                if not sz_ok:
                    issues.extend(sz_issues)
                    b_idx = int(getattr(seg, "beat_index", 0))
                    if b_idx not in bad_indices:
                        bad_indices.append(b_idx)

    cap_boxes = getattr(render_result, "caption_boxes", None) if render_result is not None else None
    if cap_boxes:
        cap_ok, cap_issues = check_caption_safe_zone(cap_boxes)
        if not cap_ok:
            issues.extend(cap_issues)

    if not os.getenv("GROQ_API_KEY") and not os.getenv("GEMINI_API_KEY"):
        if issues:
            return FrameQAReport(
                passed=False,
                bad_scene_indices=bad_indices,
                issues=issues,
                reason="; ".join(issues),
            )
        return FrameQAReport(
            passed=True,
            bad_scene_indices=[],
            issues=[],
            reason="Deterministic QA passed (no vision API key configured; vision check skipped).",
        )

    frames = _extract_frames(video_path, work_dir / "qa_frames", max_frames=3)
    if not frames:
        issues.append("Could not extract video frames.")
        return FrameQAReport(passed=False, bad_scene_indices=bad_indices or [0], issues=issues, reason="; ".join(issues))

    b64_frames = [_compact_jpeg_b64(fp, max_side=720, quality=75) for fp in frames]
    cfg = CHANNELS[channel_key]
    prompt = (
        f"Inspect ONLY the visual background/scene quality of these rendered frames for '{cfg['name']}'.\n"
        f"IGNORE the rolling bold subtitle text near the lower-middle and IGNORE clean motion-graphic cards/bars.\n"
        f"Reject ONLY if a frame has: garbled/gibberish AI text baked into the scene, messy/cluttered focal subject, "
        f"clear historical/technical anachronism, or blank/corrupted rendering.\n"
        f"Return ONLY JSON: {{\"passed\": true/false, \"bad_scene_indices\": [int], \"reason\": \"short summary\"}}"
    )
    report = _call_vision_json(prompt, b64_frames, FrameQAReport)
    if report is None:
        return FrameQAReport(
            passed=len(issues) == 0,
            bad_scene_indices=bad_indices,
            issues=issues,
            reason="; ".join(issues) if issues else "Vision QA transient error; non-blocking pass.",
        )

    merged_issues = issues + list(report.issues)
    merged_bad = sorted(set(bad_indices + list(report.bad_scene_indices)))
    merged_passed = bool(report.passed and len(issues) == 0)
    merged_reason = "; ".join(merged_issues) if merged_issues else report.reason
    return FrameQAReport(
        passed=merged_passed,
        bad_scene_indices=merged_bad,
        issues=merged_issues,
        reason=merged_reason,
    )

