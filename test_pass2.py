from __future__ import annotations

import asyncio
import json
import math
import subprocess
import tempfile
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from engine import (
    AudioPackage,
    BeatTiming,
    FiveBeatItem,
    FiveBeatScript,
    MetricComparison,
    WordTimestamp,
)
from engine.audio_engine import SAMPLE_RATE, ensure_bgm_wav, mix_audio_with_mute_drop, synthesize_impact_sfx
from engine.config import CAPTION_SAFE_ZONE, PRE_TWIST_MUTE_SEC, SAFE_ZONE
from engine.vision_qa import (
    check_beat_status_progression,
    check_caption_safe_zone,
    check_five_beat_integrity,
    check_safe_zone_boxes,
    verify_rendered_video_qa,
)
from engine.visual_compositor import (
    compose_3layer_video,
    compute_pre_twist_mute_window,
    group_caption_chunks,
)


def _make_five_beat_script(channel_key: str):
    if channel_key == "bharat":
        return FiveBeatScript(
            topic_slug="konark-wheel-sundial",
            topic_title="How Konark's Carved Stone Wheels Track Solar Time",
            paradox_summary="Konark's 3-meter wheel axle turns sunlight shadows into an accurate dial.",
            hook_style="paradox",
            source_note="ASI Konark Sun Temple Guide.",
            closing_loop_line="That is why a stone wheel still tells time.",
            split_left_label="3 METERS",
            split_right_label="90 MINS",
            split_left_query="Konark wheel",
            split_right_query="wristwatch",
            beats=[
                FiveBeatItem(arc_beat="paradox_hook", display_text="This stone wheel tells solar time.", visual_layer="motion_graphic"),
                FiveBeatItem(arc_beat="escalation_1", display_text="Each wheel spans 3 meters with 8 spokes.", visual_layer="real_media"),
                FiveBeatItem(
                    arc_beat="escalation_2",
                    display_text="Wrong. Those 8 spokes slice daylight into 90-minute bands.",
                    bgm_mute_drop=True,
                    visual_layer="motion_graphic",
                ),
                FiveBeatItem(
                    arc_beat="escalation_3",
                    display_text="30 beads split each 90-minute gap into 3-minute ticks.",
                    visual_layer="motion_graphic",
                    graphic_data=MetricComparison(
                        chart_type="metric_bar",
                        title="Konark Dial Resolution",
                        left_label="Major Spoke",
                        left_value=90.0,
                        left_unit="min",
                        right_label="Single Bead",
                        right_value=3.0,
                        right_unit="min",
                        callout_note="30 beads per 90-minute band",
                    ),
                ),
                FiveBeatItem(arc_beat="mechanism_twist", display_text="That is why a stone wheel still tells time.", visual_layer="motion_graphic"),
            ],
        ).to_viral_script()

    return FiveBeatScript(
        topic_slug="turbine-blade-film-cooling",
        topic_title="How Jet Turbine Blades Survive Above Melting Point",
        paradox_summary="Microscopic film-cooling holes shield blades in 1,700°C gas.",
        hook_style="failure_first",
        source_note="NASA Glenn Propulsion Handbook.",
        closing_loop_line="That is why these blades never melt.",
        split_left_label="1,350°C MELT",
        split_right_label="1,700°C GAS",
        split_left_query="jet turbine blade",
        split_right_query="afterburner flame",
        beats=[
            FiveBeatItem(arc_beat="paradox_hook", display_text="Gas hits 1,700°C, yet metal stays solid.", visual_layer="motion_graphic"),
            FiveBeatItem(arc_beat="escalation_1", display_text="Nickel alloy softens near 1,350°C inside jets.", visual_layer="real_media"),
            FiveBeatItem(
                arc_beat="escalation_2",
                display_text="Wrong. Solid metal fails in under 10 seconds.",
                bgm_mute_drop=True,
                visual_layer="motion_graphic",
            ),
            FiveBeatItem(
                arc_beat="escalation_3",
                display_text="Air bleeds through 0.5 mm holes to drop heat by 350°C.",
                visual_layer="motion_graphic",
                graphic_data=MetricComparison(
                    chart_type="metric_bar",
                    title="Gas vs Blade Limit",
                    left_label="Alloy Limit",
                    left_value=1350.0,
                    left_unit="C",
                    right_label="Core Gas",
                    right_value=1700.0,
                    right_unit="C",
                    callout_note="Film cooling holds a 350°C margin",
                ),
            ),
            FiveBeatItem(arc_beat="mechanism_twist", display_text="That is why these blades never melt.", visual_layer="motion_graphic"),
        ],
    ).to_viral_script()


def _probe_audio_bitrate(mp4_path: str) -> int:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=bit_rate", "-of", "default=noprint_wrappers=1:nokey=1", mp4_path],
        capture_output=True, text=True, check=True,
    )
    return int(proc.stdout.strip())


def test_qa_negative_cases() -> None:
    # Safe-zone clipping detection
    ok, issues = check_safe_zone_boxes([
        {"name": "bad_right", "x": 100, "y": 320, "w": 850, "h": 200},
        {"name": "bad_top", "x": 60, "y": 200, "w": 400, "h": 150},
    ])
    assert not ok and len(issues) == 2, f"Expected 2 safe-zone failures, got {issues}"

    # Caption safe-zone clipping detection
    cap_ok, cap_issues = check_caption_safe_zone([
        {"name": "cap_too_high", "x": 200, "y": 780, "w": 300, "h": 60},
    ])
    assert not cap_ok and len(cap_issues) == 1

    # Missing X -> check progression
    bharat_script = _make_five_beat_script("bharat")
    no_pass = bharat_script.model_copy(deep=True)
    no_pass.beats[-1].beat_type = "mechanism"
    no_pass.beats[-1].arc_beat = "escalation_3"
    prog_ok, prog_issues = check_beat_status_progression(script=no_pass)
    assert not prog_ok and any("✓" in x for x in prog_issues), f"Missed missing checkmark: {prog_issues}"

    # Malformed 5-beat script (only 4 beats + empty source_note)
    malformed = bharat_script.model_copy(deep=True)
    malformed.beats = malformed.beats[:4]
    malformed.source_note = ""
    five_ok, five_issues = check_five_beat_integrity(malformed)
    assert not five_ok and len(five_issues) >= 1
    print("[PASS] Vision QA negative checks caught safe-zone clipping, missing X->✓ progression, and malformed 5-beat script.")


async def run_channel_dry_run_preview(channel_key: str, out_root: Path) -> None:
    out_dir = out_root / channel_key
    out_dir.mkdir(parents=True, exist_ok=True)
    script = _make_five_beat_script(channel_key)

    dur = 7.5
    t = np.linspace(0.0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    voice_sig = (0.22 * np.sin(2 * math.pi * 220 * t) * 32767).astype(np.int16)
    voice_wav = str(out_dir / "voice.wav")
    with wave.open(voice_wav, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SAMPLE_RATE); wf.writeframes(voice_sig.tobytes())

    bgm_wav = ensure_bgm_wav(channel_key, dur, out_dir)
    sfx_wav = synthesize_impact_sfx(str(out_dir / "impact.wav"))
    master_wav = str(out_dir / "master.wav")
    mix_audio_with_mute_drop(voice_wav, bgm_wav, sfx_wav, dur, (2.6, 3.3), 3.3, master_wav)

    beat_timings = [
        BeatTiming(beat_index=0, beat_type=script.beats[0].beat_type, display_text=script.beats[0].display_text, start=0.0, end=1.4),
        BeatTiming(beat_index=1, beat_type=script.beats[1].beat_type, display_text=script.beats[1].display_text, start=1.4, end=2.8),
        BeatTiming(beat_index=2, beat_type=script.beats[2].beat_type, display_text=script.beats[2].display_text, start=2.8, end=4.2, bgm_mute_drop=True),
        BeatTiming(beat_index=3, beat_type=script.beats[3].beat_type, display_text=script.beats[3].display_text, start=4.2, end=6.0),
        BeatTiming(beat_index=4, beat_type=script.beats[4].beat_type, display_text=script.beats[4].display_text, start=6.0, end=7.5),
    ]
    pre_twist = compute_pre_twist_mute_window(beat_timings, dur, drop_sec=PRE_TWIST_MUTE_SEC)
    assert pre_twist == (5.6, 6.0), f"Expected 0.4s pre-twist mute window (5.6, 6.0), got {pre_twist}"

    words: list[WordTimestamp] = []
    for bt in beat_timings:
        toks = bt.display_text.split()
        step = (bt.end - bt.start) / max(1, len(toks))
        for k, tok in enumerate(toks):
            words.append(WordTimestamp(word=tok, start=round(bt.start + k * step, 3), end=round(bt.start + (k + 1) * step, 3)))

    chunks = group_caption_chunks(words, max_words=CAPTION_SAFE_ZONE["max_words"])
    assert all(len(c) <= 4 for c in chunks), "Caption chunk exceeded max 4 words"

    audio_pkg = AudioPackage(
        master_audio_path=master_wav,
        voice_only_path=voice_wav,
        duration_sec=dur,
        words=words,
        beat_timings=beat_timings,
        mute_drop_window=(2.6, 3.3),
        impact_sfx_time=3.3,
    )

    out_mp4 = str(out_dir / f"{channel_key}_pass2_preview.mp4")
    # Run fully offline by returning no remote candidates so templates/SVG diagrams render cleanly.
    with patch("engine.visual_compositor.fetch_real_media_candidates", return_value=[]):
        res = await compose_3layer_video(script, audio_pkg, channel_key, out_dir / "work", out_mp4)

    assert Path(res.video_path).exists() and Path(res.video_path).stat().st_size > 30_000
    assert res.pre_twist_mute_window == (5.6, 6.0)
    assert any(s.state_status == "fail" for s in res.segments)
    assert any(s.state_status == "pass" for s in res.segments)
    assert any("flow_diagram" in s.source for s in res.segments), f"Expected flow_diagram segment: {[s.source for s in res.segments]}"

    qa = verify_rendered_video_qa(res.video_path, channel_key, out_dir / "qa", script=script, render_result=res)
    assert qa.passed, f"{channel_key} QA failed: {qa.issues}"

    a_br = _probe_audio_bitrate(res.video_path)
    assert 100_000 <= a_br <= 220_000, f"Unexpected AAC bitrate: {a_br}"
    print(
        f"[PASS] {channel_key} dry-run preview rendered & passed QA "
        f"(size={Path(res.video_path).stat().st_size}B, aac={a_br // 1000}kbps, "
        f"caps={len(res.caption_boxes)}, pre_twist={res.pre_twist_mute_window})"
    )


async def main() -> None:
    test_qa_negative_cases()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        await run_channel_dry_run_preview("bharat", root)
        await run_channel_dry_run_preview("engineered", root)
    print("[ALL PASS] Pass 2 visual, safe-zone, caption, audio, and QA checks succeeded.")


if __name__ == "__main__":
    asyncio.run(main())
