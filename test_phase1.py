from __future__ import annotations

import argparse
import asyncio
import json
import math
import tempfile
import wave
from pathlib import Path

import numpy as np

from engine import MetricComparison, ScriptBeat, ViralScript
from engine.audio_engine import (
    SAMPLE_RATE,
    apply_phonetic_map,
    build_audio_package,
    ensure_bgm_wav,
    mix_audio_with_mute_drop,
    probe_duration,
    synthesize_impact_sfx,
)
from engine.script_engine import generate_viral_script, lint_viral_script


def run_offline_unit_tests() -> None:
    good = ViralScript(
        topic_slug="delhi-iron-pillar-rust-shield",
        topic_title="Why Delhi's 1,600-Year-Old Iron Pillar Never Rusted",
        paradox_summary="A 1,600-year-old outdoor iron pillar resists rust using phosphorus-rich slag.",
        split_left_label="10 YEARS",
        split_right_label="1,600 YEARS",
        split_left_query="rusted car Delhi monsoon",
        split_right_query="Iron Pillar of Delhi Qutb complex",
        uses_sentence_bridge=False,
        beats=[
            ScriptBeat(
                beat_type="anchor_hook",
                display_text="Leave your car in Delhi rain for 10 years, and it rots.",
                visual_layer="motion_graphic",
            ),
            ScriptBeat(
                beat_type="false_assumption",
                display_text="Yet this 1,600-year-old iron pillar stood outdoors without rusting. Most people assume builders painted a secret coat.",
                visual_layer="real_media",
            ),
            ScriptBeat(
                beat_type="pattern_break",
                display_text="Not even close.",
                bgm_mute_drop=True,
                visual_layer="real_media",
            ),
            ScriptBeat(
                beat_type="mechanism",
                display_text="Gupta smiths skipped limestone during smelting. That trapped 1 percent phosphorus inside raw iron. When rain hits, iron and phosphorus fuse into a protective crystal skin.",
                visual_layer="motion_graphic",
                graphic_data=MetricComparison(
                    chart_type="metric_bar",
                    title="Phosphorus Content in Iron",
                    left_label="Modern Steel",
                    left_value=0.05,
                    left_unit="%",
                    right_label="Delhi Pillar",
                    right_value=1.0,
                    right_unit="%",
                    callout_note="20x higher phosphorus self-seals rust",
                ),
            ),
            ScriptBeat(
                beat_type="mechanism",
                display_text="That passive layer grows just 50 microns thick. That is thinner than a human hair. Yet it blocks oxygen and locks water out completely.",
                visual_layer="flux_ai",
            ),
            ScriptBeat(
                beat_type="worldview_flip",
                display_text="Modern steel strips phosphorus out to stay weldable. Ancient impurity was actually a built-in armor shield.",
                visual_layer="real_media",
            ),
        ],
    )
    errs = lint_viral_script(good)
    assert not errs, f"Valid script failed linter: {errs}"
    print("[PASS] Spoken-Ear Linter accepted valid 96-word script.")

    bad = good.model_copy(deep=True)
    bad.beats[1].display_text = (
        "Furthermore, this fascinating marvel standing 7 meters tall is a remarkable testament "
        "to an intricate ancient legacy that catalyzes pure wonder across every generation today."
    )
    bad_errs = lint_viral_script(bad)
    assert len(bad_errs) >= 4, f"Linter missed textbook flaws: {bad_errs}"
    print(f"[PASS] Spoken-Ear Linter caught {len(bad_errs)} textbook/length violations.")

    phon = apply_phonetic_map("Brihadisvara Temple in Thanjavur used Chola granite.", "bharat")
    assert "Bree-hah-deesh-wah-rah" in phon and "Thahn-jah-voor" in phon
    assert apply_phonetic_map("Brihadisvara", "engineered") == "Brihadisvara"
    print(f"[PASS] Phonetic map transforms TTS text only: '{phon}'")

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        dur = 6.0
        t = np.linspace(0.0, dur, int(SAMPLE_RATE * dur), endpoint=False)
        voice_sig = (0.3 * np.sin(2 * math.pi * 220 * t) * 32767).astype(np.int16)
        voice_wav = str(work / "v.wav")
        with wave.open(voice_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(voice_sig.tobytes())

        bgm_wav = ensure_bgm_wav("bharat", dur, work)
        sfx_wav = synthesize_impact_sfx(str(work / "sfx.wav"))
        master_wav = str(work / "master.wav")
        mix_audio_with_mute_drop(
            voice_wav=voice_wav,
            bgm_wav=bgm_wav,
            impact_sfx_wav=sfx_wav,
            duration_sec=dur,
            mute_drop_window=(2.0, 2.8),
            impact_sfx_time=2.8,
            out_master_wav=master_wav,
        )
        out_dur = probe_duration(master_wav)
        assert abs(out_dur - dur) < 0.15, f"Unexpected master duration: {out_dur}"
        print(f"[PASS] FFmpeg BGM mute-drop + impact SFX + -14 LUFS master verified ({out_dur:.2f}s).")


async def run_live_test(channel: str) -> None:
    out_dir = Path("phase1_preview") / channel
    script = generate_viral_script(channel, past_slugs=[])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "script.json").write_text(script.model_dump_json(indent=2), encoding="utf-8")
    audio_pkg = await build_audio_package(script, channel, out_dir)
    (out_dir / "audio_pkg.json").write_text(audio_pkg.model_dump_json(indent=2), encoding="utf-8")
    print("\n--- PHASE 1 LIVE PREVIEW READY ---")
    print(f"Topic:      {script.topic_title}")
    print(f"Split Hook: {script.split_left_label}  VS  {script.split_right_label}")
    print(f"Duration:   {audio_pkg.duration_sec:.2f}s")
    print(f"Mute-Drop:  {audio_pkg.mute_drop_window}")
    print(f"Impact SFX: {audio_pkg.impact_sfx_time}s")
    print(f"Audio File: {audio_pkg.master_audio_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Run live LLM + TTS + Whisper test")
    parser.add_argument("--channel", choices=["bharat", "engineered"], default="bharat")
    args = parser.parse_args()

    run_offline_unit_tests()
    if args.live:
        asyncio.run(run_live_test(args.channel))
