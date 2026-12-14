from __future__ import annotations

import base64
import io
import os
import subprocess
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types
from groq import Groq
from PIL import Image
from pydantic import BaseModel, Field

from engine import ScriptBeat
from engine.config import CHANNELS, GEMINI_FREE_MODELS, GROQ_VISION_MODEL
from engine.llm_client import strip_json_fences
from engine.media_fetcher import MediaAsset


class RealMediaScore(BaseModel):
    score: int = Field(ge=1, le=10)
    usable: bool
    reason: str = ""


class FrameQAReport(BaseModel):
    passed: bool
    bad_scene_indices: list[int] = Field(default_factory=list)
    reason: str = ""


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
) -> FrameQAReport:
    if not os.getenv("GROQ_API_KEY") and not os.getenv("GEMINI_API_KEY"):
        return FrameQAReport(passed=True, bad_scene_indices=[], reason="No vision API key configured; skipped.")

    frames = _extract_frames(video_path, work_dir / "qa_frames", max_frames=3)
    if not frames:
        return FrameQAReport(passed=False, bad_scene_indices=[0], reason="Could not extract video frames.")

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
        return FrameQAReport(passed=True, bad_scene_indices=[], reason="Vision QA transient error; non-blocking pass.")
    return report
