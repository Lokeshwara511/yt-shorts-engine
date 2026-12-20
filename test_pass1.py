from __future__ import annotations

import json
import re
import sqlite3
import tempfile
from pathlib import Path

from engine import (
    FIVE_BEAT_ORDER,
    FIVE_BEAT_TO_LEGACY_MAP,
    FiveBeatItem,
    FiveBeatScript,
    MetricComparison,
)
from engine.config import (
    CHANNEL_BRAND_TOKENS,
    CHANNEL_HASHTAGS,
    HOOK_STYLES,
    pick_bgm_track,
)
from engine.metadata_engine import (
    build_fallback_metadata,
    format_seo_description,
    format_seo_title,
)
from engine.script_engine import (
    _word_count,
    lint_viral_script,
    select_next_hook_style,
    validate_five_beat_payload,
)
from run_cloud_slot import get_past_slugs, init_db, load_topics, pick_next_topic, record_upload


def test_brand_tokens() -> None:
    b = CHANNEL_BRAND_TOKENS["bharat"]
    assert b["primary"] == "#10182B"
    assert b["accent"] == "#E07A1F"
    assert b["surface"] == "#171D28"
    assert b["text"] == "#F6F2E9"
    assert b["verified"] == "#22C55E"
    assert b["alert"] == "#EF4444"
    assert b["voice"] == "en-US-GuyNeural"
    assert list(b["fonts"].values()) == ["Oswald", "Inter", "Montserrat"]

    e = CHANNEL_BRAND_TOKENS["engineered"]
    assert e["primary"] == "#0B1220"
    assert e["accent"] == "#00C2FF"
    assert e["surface"] == "#0E1726"
    assert e["text"] == "#F1F5F9"
    assert e["amber"] == "#F59E0B"
    assert e["alert"] == "#EF4444"
    assert e["voice"] == "am_michael"
    assert list(e["fonts"].values()) == ["Space Grotesk", "Inter", "JetBrains Mono"]
    print("[PASS] Brand design tokens verified for bharat and engineered.")


def test_topics_queue_and_migrations() -> None:
    topics = load_topics(Path("topics.json"))
    for ch in ("bharat", "engineered"):
        assert ch in topics, f"Missing channel '{ch}' in topics.json"
        entries = topics[ch]
        assert len(entries) == 20, f"Expected 20 topics for {ch}, got {len(entries)}"
        seen: set[str] = set()
        for item in entries:
            for key in ("slug", "title", "angle"):
                assert key in item and str(item[key]).strip(), f"Invalid item in {ch}: {item}"
            assert item["slug"] not in seen, f"Duplicate slug '{item['slug']}' in {ch}"
            seen.add(item["slug"])

    with tempfile.TemporaryDirectory() as td:
        db_file = Path(td) / "legacy.db"
        conn = sqlite3.connect(str(db_file))
        conn.execute(
            "CREATE TABLE uploads (id INTEGER PRIMARY KEY AUTOINCREMENT, channel TEXT, slug TEXT UNIQUE, created_at TEXT)"
        )
        conn.execute(
            "INSERT INTO uploads (channel, slug, created_at) VALUES (?, ?, ?)",
            ("bharat", "delhi-iron-pillar-rust", "2026-12-13T00:00:00+00:00"),
        )
        conn.execute(
            "INSERT INTO uploads (channel, slug, created_at) VALUES (?, ?, ?)",
            ("bharat", "lepakshi-hanging-pillar-engineering", "2026-12-14T00:00:00+00:00"),
        )
        conn.commit()

        # Idempotent additive migration check
        init_db(conn)
        init_db(conn)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(uploads)").fetchall()}
        assert {"hook_style", "bgm_track", "source_note", "title"}.issubset(cols)
        past = get_past_slugs(conn, "bharat")
        assert len(past) == 2
        nxt = pick_next_topic("bharat", past, Path("topics.json"))
        assert nxt is not None and nxt["slug"] == "rani-ki-vav-stepwell-engineering", f"Unexpected next topic: {nxt}"

        # Exhausted queue returns None so caller falls back to LLM
        all_slugs = [t["slug"] for t in topics["bharat"]]
        assert pick_next_topic("bharat", all_slugs, Path("topics.json")) is None
        conn.close()
    print("[PASS] topics.json (20/channel), additive DB migration, and queue skipping verified.")


def test_hook_style_rotation() -> None:
    with tempfile.TemporaryDirectory() as td:
        db_file = Path(td) / "hooks.db"
        conn = sqlite3.connect(str(db_file))
        init_db(conn)

        picked: list[str] = []
        for i in range(6):
            style = select_next_hook_style("bharat", db_path=db_file)
            assert style in HOOK_STYLES
            if picked:
                assert style != picked[-1], f"Consecutive repeat at step {i}: {picked}"
            assert style not in picked[-3:], f"Repeated within last 3 at step {i}: {picked}"
            picked.append(style)
            record_upload(conn, "bharat", f"slug-{i}", hook_style=style)

        # engineered channel history is independent
        assert select_next_hook_style("engineered", db_path=db_file) == "paradox"
        conn.close()
    print(f"[PASS] hook_style rotation verified across 6 runs: {picked}")


def test_bgm_track_rotation_and_fallback() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        db_file = tmp / "bgm.db"
        conn = sqlite3.connect(str(db_file))
        init_db(conn)

        t1, t2, t3 = tmp / "t1.mp3", tmp / "t2.mp3", tmp / "t3.mp3"
        missing = tmp / "missing.mp3"
        # No tracks on disk -> None fallback
        assert pick_bgm_track("bharat", db_path=db_file, pool=[str(missing)]) is None

        # Only 1 track on disk -> gracefully reuses that track even if played last run
        t1.write_bytes(b"fake1")
        record_upload(conn, "bharat", "s1", bgm_track=str(t1))
        assert pick_bgm_track("bharat", db_path=db_file, pool=[str(t1)]) == str(t1)

        # 2 tracks on disk -> avoids the most recent track even when both are in last 2 runs
        t2.write_bytes(b"fake2")
        record_upload(conn, "bharat", "s2", bgm_track=str(t2))
        assert pick_bgm_track("bharat", db_path=db_file, pool=[str(t1), str(t2)]) == str(t1)

        # 3 tracks on disk -> avoids both tracks from last 2 runs
        t3.write_bytes(b"fake3")
        assert pick_bgm_track("bharat", db_path=db_file, pool=[str(t1), str(t2), str(t3)]) == str(t3)
        conn.close()
    print("[PASS] BGM track rotation and disk/history fallbacks verified.")


def test_five_beat_schema_and_linter() -> None:
    five = FiveBeatScript(
        topic_slug="konark-wheel-sundial",
        topic_title="How Konark's Carved Stone Wheels Track Solar Time",
        paradox_summary="Konark's 3-meter stone wheel axle turns sunlight shadows into an accurate sundial.",
        hook_style="paradox",
        source_note="ASI Konark Sun Temple Guide; Journal of Astronomical History and Heritage.",
        closing_loop_line="That is why a stone wheel still tells time on your wrist.",
        split_left_label="3 METERS",
        split_right_label="90 MINS",
        split_left_query="Konark Sun Temple wheel",
        split_right_query="modern wristwatch dial",
        beats=[
            FiveBeatItem(
                arc_beat="paradox_hook",
                display_text="This 13th-century stone wheel tracks solar time better than most wall clocks.",
                visual_layer="motion_graphic",
            ),
            FiveBeatItem(
                arc_beat="escalation_1",
                display_text="Tourists assume 24 sculpted wheels are just temple art. Each wheel spans nearly 3 meters across thick sandstone. Yet builders spaced 8 thick spokes with exact geometry.",
                visual_layer="real_media",
            ),
            FiveBeatItem(
                arc_beat="escalation_2",
                display_text="Wrong. Those 8 spokes slice daylight into crisp 90-minute bands. Between every major spoke sit 30 carved beads. Each bead marks roughly 3 minutes of sun drift.",
                bgm_mute_drop=True,
                visual_layer="real_media",
            ),
            FiveBeatItem(
                arc_beat="escalation_3",
                display_text="Stick your finger at the central axle hub. Its crisp shadow lands thinner than a human hair edge. As Earth rotates 15 degrees each hour, shadows sweep across beads. No gears move inside this 3-meter stone dial.",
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
                    callout_note="30 beads subdivide every 90-minute gap",
                ),
            ),
            FiveBeatItem(
                arc_beat="mechanism_twist",
                display_text="Modern watches hide tiny quartz crystals behind glass. Konark turned sunlight itself into steady gears. That is why a stone wheel still tells time on your wrist.",
                visual_layer="real_media",
            ),
        ],
    )
    validated, errs = validate_five_beat_payload(five)
    assert validated is not None and not errs, f"Valid 5-beat failed schema: {errs}"
    viral = validated.to_viral_script()
    assert [b.beat_type for b in viral.beats] == [FIVE_BEAT_TO_LEGACY_MAP[k] for k in FIVE_BEAT_ORDER]
    wc = _word_count(viral.full_display_text)
    lint_errs = lint_viral_script(viral)
    assert not lint_errs, f"Valid 5-beat ({wc} words) failed linter: {lint_errs}"
    print(f"[PASS] 5-beat arc mapped cleanly to Phase 2 beat types and passed linter ({wc} words).")

    # Missing source_note, hook_style, or beat produces clear validation errors
    bad_payload = json.loads(five.model_dump_json())
    bad_payload.pop("source_note")
    bad_payload.pop("hook_style")
    bad_payload["beats"] = bad_payload["beats"][:4]
    bad_model, bad_errs = validate_five_beat_payload(bad_payload)
    assert bad_model is None and len(bad_errs) >= 2, f"Expected schema errors, got: {bad_errs}"
    print(f"[PASS] 5-beat schema caught missing fields cleanly ({len(bad_errs)} error(s)).")


def test_seo_metadata() -> None:
    title = format_seo_title(
        "SHOCKING!! How Konark's Carved Stone Wheels Track Solar Time Accurately Without Batteries #Shorts"
    )
    assert len(title) <= 70, f"Title too long ({len(title)}): {title}"
    assert "shocking" not in title.lower() and "#shorts" not in title.lower()

    desc = format_seo_description(
        summary=(
            "Konark's carved stone wheels act as precision sundials using 8 major spokes and 30 beads per gap. "
            "Earth's steady 15-degree hourly rotation sweeps the axle shadow across exact time marks. "
            "This third sentence should be dropped cleanly."
        ),
        source_note="ASI Konark Guide; Journal of Astronomical History.",
        channel_key="bharat",
        extra_hashtags=["#Sundial", "#HistoryOfScience", "#ExtraShouldBeTrimmed"],
    )
    tags = re.findall(r"#[A-Za-z0-9_]+", desc)
    assert 3 <= len(tags) <= 5, f"Expected 3-5 hashtags, got {tags}"
    for req in CHANNEL_HASHTAGS["bharat"]:
        assert req in tags, f"Missing required hashtag {req} in {tags}"
    assert "Source: ASI Konark Guide" in desc
    assert "third sentence" not in desc

    eng_desc = format_seo_description(
        summary="Jet turbine blades stay solid inside 1,700°C gas using microscopic film-cooling holes.",
        source_note="NASA Glenn Propulsion Handbook.",
        channel_key="engineered",
    )
    eng_tags = re.findall(r"#[A-Za-z0-9_]+", eng_desc)
    assert eng_tags == CHANNEL_HASHTAGS["engineered"]

    sample_script = FiveBeatScript(
        topic_slug="konark-wheel-sundial",
        topic_title="How Konark's Stone Wheels Track Solar Time",
        paradox_summary="Konark's 3-meter stone wheel axle turns sunlight into an accurate dial.",
        hook_style="paradox",
        source_note="ASI Konark Sun Temple Guide.",
        closing_loop_line="That is why a stone wheel still tells time.",
        split_left_label="3 METERS",
        split_right_label="90 MINS",
        split_left_query="Konark wheel",
        split_right_query="wristwatch dial",
        beats=[
            FiveBeatItem(arc_beat="paradox_hook", display_text="A stone wheel tells time.", visual_layer="motion_graphic"),
            FiveBeatItem(arc_beat="escalation_1", display_text="It uses 8 spokes.", visual_layer="real_media"),
            FiveBeatItem(arc_beat="escalation_2", display_text="Each gap is 90 minutes.", bgm_mute_drop=True, visual_layer="real_media"),
            FiveBeatItem(arc_beat="escalation_3", display_text="30 beads mark 3 minutes.", visual_layer="motion_graphic"),
            FiveBeatItem(arc_beat="mechanism_twist", display_text="That is why a stone wheel still tells time.", visual_layer="real_media"),
        ],
    ).to_viral_script()
    fb = build_fallback_metadata(sample_script, "bharat")
    assert len(fb.title) <= 70
    assert {loc.locale for loc in fb.localizations} == {"en", "en-IN", "en-US", "en-GB", "en-CA", "en-AU"}
    print("[PASS] SEO metadata formatting (<=70 chars, source_note, 3-5 hashtags, English-only fallback) verified.")


if __name__ == "__main__":
    test_brand_tokens()
    test_topics_queue_and_migrations()
    test_hook_style_rotation()
    test_bgm_track_rotation_and_fallback()
    test_five_beat_schema_and_linter()
    test_seo_metadata()
    print("[ALL PASS] Pass 1 offline verification suite succeeded.")
