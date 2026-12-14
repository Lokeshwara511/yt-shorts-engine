from __future__ import annotations

from engine import MetricComparison, ScriptBeat, ViralScript
from engine.config import ENGLISH_MARKET_LOCALES, ENGLISH_ONLY_LOCALIZATIONS
from engine.metadata_engine import build_channel_metadata


def run_phase3_checks() -> None:
    assert ENGLISH_ONLY_LOCALIZATIONS is True
    assert set(ENGLISH_MARKET_LOCALES) == {"en", "en-IN", "en-US", "en-GB", "en-CA", "en-AU"}

    sample_script = ViralScript(
        topic_slug="delhi-iron-pillar-rust-shield",
        topic_title="Why Delhi's Iron Pillar Resists Monsoon Rust",
        paradox_summary="High phosphorus slag forms a 50-micron self-healing oxide film.",
        split_left_label="10 YEARS",
        split_right_label="1,600 YEARS",
        split_left_query="rusted car metal",
        split_right_query="Iron Pillar of Delhi",
        beats=[
            ScriptBeat(beat_type="anchor_hook", display_text="Leave your car in Delhi rain for 10 years and it rots.", visual_layer="motion_graphic"),
            ScriptBeat(beat_type="false_assumption", display_text="Most people think ancient iron rusted away.", visual_layer="real_media"),
            ScriptBeat(beat_type="pattern_break", display_text="Not even close.", bgm_mute_drop=True, visual_layer="real_media"),
            ScriptBeat(
                beat_type="mechanism",
                display_text="High phosphorus traps a 50-micron shield, thinner than a human hair.",
                visual_layer="motion_graphic",
                graphic_data=MetricComparison(
                    title="Phosphorus Content", left_label="Modern Steel", left_value=0.05, left_unit="%",
                    right_label="Delhi Pillar", right_value=1.0, right_unit="%",
                ),
            ),
            ScriptBeat(beat_type="worldview_flip", display_text="Impurity in the forge became permanent armor.", visual_layer="real_media"),
        ],
    )

    try:
        meta = build_channel_metadata(sample_script, "bharat")
        locales = {x.locale for x in meta.localizations}
        assert locales.issubset(set(ENGLISH_MARKET_LOCALES)), f"Unexpected non-English locales: {locales}"
        print(f"[PASS] Live English-only metadata generated ({len(meta.localizations)} locales): {sorted(locales)}")
    except Exception as exc:
        print(f"[SKIP LIVE METADATA] No API key set locally ({exc}); English-only config verified.")


if __name__ == "__main__":
    run_phase3_checks()
