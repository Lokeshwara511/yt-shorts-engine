from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from engine.config import CHANNELS
from engine.script_engine import generate_viral_script
from run_cloud_slot import DB_PATH, TOPICS_PATH, get_past_slugs, init_db, pick_next_topic

VOICEOVER_DIR = Path("voiceovers")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the next queued 5-beat script so you can record your own voiceover."
    )
    parser.add_argument(
        "--channel",
        choices=sorted(CHANNELS.keys()),
        default="engineered",
        help="Target channel key (default: engineered).",
    )
    args = parser.parse_args()

    conn = sqlite3.connect(str(DB_PATH))
    try:
        init_db(conn)
        past_slugs = get_past_slugs(conn, args.channel)
    finally:
        conn.close()

    queued = pick_next_topic(args.channel, past_slugs, topics_path=TOPICS_PATH)
    script = generate_viral_script(
        args.channel,
        past_slugs=past_slugs,
        topic_override=queued,
        db_path=DB_PATH,
    )

    VOICEOVER_DIR.mkdir(parents=True, exist_ok=True)
    out_json = VOICEOVER_DIR / f"{script.topic_slug}_script.json"
    out_json.write_text(script.model_dump_json(indent=2), encoding="utf-8")

    print(f"\n=== {CHANNELS[args.channel]['name']} | {script.topic_title} ===")
    print(f"Slug: {script.topic_slug} | Hook: {script.hook_style}")
    print(f"Saved script JSON: {out_json}\n")
    print("--- READ THIS INTO VOICE MEMOS (~45s, natural pace) ---")
    for idx, beat in enumerate(script.beats, start=1):
        cue = " [PAUSE 0.4s BEFORE THIS LINE]" if beat.bgm_mute_drop else ""
        print(f"\n[{idx}. {beat.beat_type.upper()}]{cue}")
        print(beat.display_text)

    print("\n--- NEXT STEP ---")
    print(f"1. Save your Voice Memos recording as: voiceovers/{script.topic_slug}.m4a")
    print(
        f"2. Preview locally:\n"
        f"   FORCE_CHANNEL={args.channel} SCRIPT_JSON_PATH={out_json} "
        f"VOICEOVER_PATH=voiceovers/{script.topic_slug}.m4a DRY_RUN=1 .venv/bin/python run_cloud_slot.py"
    )
    print(
        f"3. Upload live when happy:\n"
        f"   FORCE_CHANNEL={args.channel} SCRIPT_JSON_PATH={out_json} "
        f"VOICEOVER_PATH=voiceovers/{script.topic_slug}.m4a .venv/bin/python run_cloud_slot.py"
    )


if __name__ == "__main__":
    main()
