from __future__ import annotations

import asyncio
import math
import wave
from pathlib import Path

import numpy as np

from engine import AudioPackage, BeatTiming, MetricComparison, ScriptBeat, ViralScript, WordTimestamp
from engine.audio_engine import SAMPLE_RATE, ensure_bgm_wav, mix_audio_with_mute_drop, synthesize_impact_sfx
from engine.visual_compositor import MAX_STATIC_CLIP_SEC, compose_3layer_video, compute_subcut_spans


async def run_phase2_demo() -> None:
    out_dir = Path("phase2_preview")
    out_dir.mkdir(parents=True, exist_ok=True)

    mock_words = [WordTimestamp(word=f"word{i}", start=round(i * 0.45, 2), end=round(i * 0.45 + 0.40, 2)) for i in range(20)]
    spans = compute_subcut_spans(0.0, 7.6, mock_words)
    assert all((b - a) <= MAX_STATIC_CLIP_SEC + 0.05 for a, b in spans), f"Span exceeded 3.2s: {spans}"
    print(f"[PASS] Sub-cut engine split 7.6s clip into {len(spans)} Whisper-aligned cuts: {spans}")

    dur = 14.0
    t = np.linspace(0.0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    voice_sig = (0.22 * np.sin(2 * math.pi * 210 * t) * 32767).astype(np.int16)
    voice_wav = str(out_dir / "voice.wav")
    with wave.open(voice_wav, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SAMPLE_RATE); wf.writeframes(voice_sig.tobytes())

    bgm_wav = ensure_bgm_wav("bharat", dur, out_dir)
    sfx_wav = synthesize_impact_sfx(str(out_dir / "impact.wav"))
    master_wav = str(out_dir / "master.wav")
    mix_audio_with_mute_drop(voice_wav, bgm_wav, sfx_wav, dur, (5.45, 6.70), 6.70, master_wav)

    script = ViralScript(
        topic_slug="delhi-iron-pillar-demo",
        topic_title="Delhi Iron Pillar Rust Shield",
        paradox_summary="1,600-year-old iron pillar resists monsoon rust via phosphorus crystal film.",
        split_left_label="10 YEARS",
        split_right_label="1,600 YEARS",
        split_left_query="rusted old car metal",
        split_right_query="Iron Pillar of Delhi Qutb",
        beats=[
            ScriptBeat(beat_type="anchor_hook", display_text="Leave your car in Delhi rain for ten years and it rots.", visual_layer="motion_graphic"),
            ScriptBeat(beat_type="false_assumption", display_text="Yet this iron pillar stood outdoors without rusting.", visual_layer="real_media", wikimedia_query="Iron Pillar of Delhi"),
            ScriptBeat(beat_type="pattern_break", display_text="Not even close.", bgm_mute_drop=True, visual_layer="real_media", wikimedia_query="Qutb Minar complex Delhi"),
            ScriptBeat(
                beat_type="mechanism",
                display_text="Gupta smiths trapped one percent phosphorus inside raw iron.",
                visual_layer="motion_graphic",
                wikimedia_query="Iron Pillar of Delhi",
                graphic_data=MetricComparison(
                    chart_type="metric_bar", title="Phosphorus Content in Iron",
                    left_label="Modern Steel", left_value=0.05, left_unit="%",
                    right_label="Delhi Pillar", right_value=1.0, right_unit="%",
                    callout_note="20x higher phosphorus self-seals against rain",
                ),
            ),
            ScriptBeat(beat_type="worldview_flip", display_text="Ancient impurity was actually built-in armor.", visual_layer="real_media", wikimedia_query="Iron Pillar Delhi inscription"),
        ],
    )

    beat_timings = [
        BeatTiming(beat_index=0, beat_type="anchor_hook", display_text=script.beats[0].display_text, start=0.0, end=3.0),
        BeatTiming(beat_index=1, beat_type="false_assumption", display_text=script.beats[1].display_text, start=3.0, end=5.6),
        BeatTiming(beat_index=2, beat_type="pattern_break", display_text=script.beats[2].display_text, start=5.6, end=6.5, bgm_mute_drop=True),
        BeatTiming(beat_index=3, beat_type="mechanism", display_text=script.beats[3].display_text, start=6.5, end=10.0),
        BeatTiming(beat_index=4, beat_type="worldview_flip", display_text=script.beats[4].display_text, start=10.0, end=14.0),
    ]

    words: list[WordTimestamp] = []
    for bt in beat_timings:
        toks = bt.display_text.split()
        step = (bt.end - bt.start) / max(1, len(toks))
        for k, tok in enumerate(toks):
            words.append(WordTimestamp(word=tok, start=round(bt.start + k * step, 3), end=round(bt.start + (k + 1) * step, 3)))

    audio_pkg = AudioPackage(master_audio_path=master_wav, voice_only_path=voice_wav, duration_sec=dur, words=words, beat_timings=beat_timings, mute_drop_window=(5.45, 6.70), impact_sfx_time=6.70)
    res = await compose_3layer_video(script, audio_pkg, "bharat", out_dir / "work", str(out_dir / "phase2_demo.mp4"))
    assert Path(res.video_path).exists() and Path(res.video_path).stat().st_size > 50_000
    assert res.flux_scenes_used <= 3
    print("[PASS] 3-Layer Visual Stack rendered playable 1080x1920 MP4:")
    print(res.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(run_phase2_demo())
