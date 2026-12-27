from __future__ import annotations

import asyncio
import json
import os
import shutil
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from engine import ViralScript
from engine.audio_engine import build_audio_package
from engine.config import CHANNELS, pick_bgm_track
from engine.metadata_engine import VideoMetadataPackage, build_channel_metadata
from engine.script_engine import generate_viral_script
from engine.vision_qa import score_real_media_candidates, verify_rendered_video_qa
from engine.visual_compositor import compose_3layer_video

DB_PATH = Path("history.db")
TOPICS_PATH = Path("topics.json")
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]

_ADDITIVE_UPLOAD_COLUMNS: tuple[tuple[str, str], ...] = (
    ("hook_style", "TEXT"),
    ("bgm_track", "TEXT"),
    ("source_note", "TEXT"),
    ("title", "TEXT"),
)


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS uploads (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            channel TEXT NOT NULL,
            slug TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(channel, slug)
        )
        """
    )
    existing_cols = {
        row[1] for row in conn.execute("PRAGMA table_info(uploads)").fetchall()
    }
    for col_name, col_type in _ADDITIVE_UPLOAD_COLUMNS:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE uploads ADD COLUMN {col_name} {col_type}")
    conn.commit()


def load_topics(topics_path: Path = TOPICS_PATH) -> dict[str, list[dict]]:
    if not topics_path.exists():
        return {}
    data = json.loads(topics_path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def pick_next_topic(
    channel_key: str,
    past_slugs: list[str],
    topics_path: Path = TOPICS_PATH,
) -> dict | None:
    """Return the first unused {slug, title, angle} entry for `channel_key`, or None."""
    topics_by_channel = load_topics(topics_path)
    queue = topics_by_channel.get(channel_key, [])
    past_set = {s.lower().strip() for s in past_slugs}
    for entry in queue:
        if not isinstance(entry, dict):
            continue
        slug = str(entry.get("slug", "")).strip()
        if not slug:
            continue
        if slug.lower() not in past_set:
            return entry
    return None


def pick_channel(conn: sqlite3.Connection) -> str:
    forced = os.getenv("FORCE_CHANNEL", "").strip().lower()
    if forced in CHANNELS:
        return forced

    counts = {k: 0 for k in CHANNELS}
    for ch, cnt in conn.execute("SELECT channel, COUNT(*) FROM uploads GROUP BY channel"):
        if ch in counts:
            counts[ch] = int(cnt)

    return min(CHANNELS.keys(), key=lambda k: (counts[k], k))


def get_past_slugs(conn: sqlite3.Connection, channel_key: str) -> list[str]:
    rows = conn.execute("SELECT slug FROM uploads WHERE channel = ?", (channel_key,)).fetchall()
    return [str(r[0]) for r in rows]


def record_upload(
    conn: sqlite3.Connection,
    channel_key: str,
    slug: str,
    hook_style: str | None = None,
    bgm_track: str | None = None,
    source_note: str | None = None,
    title: str | None = None,
) -> None:
    conn.execute(
        """
        INSERT OR IGNORE INTO uploads (channel, slug, created_at, hook_style, bgm_track, source_note, title)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            channel_key,
            slug,
            datetime.now(timezone.utc).isoformat(),
            hook_style,
            bgm_track,
            source_note,
            title,
        ),
    )
    conn.commit()


def upload_to_youtube(channel_key: str, mp4_path: str, meta: VideoMetadataPackage) -> str:
    cfg = CHANNELS[channel_key]
    token_file = Path(cfg["token_path"])
    if not token_file.exists():
        raise FileNotFoundError(f"YouTube OAuth token missing at {token_file}")

    creds = Credentials.from_authorized_user_file(str(token_file), SCOPES)
    youtube = build("youtube", "v3", credentials=creds)

    loc_map = {
        entry.locale: {"title": entry.title[:95], "description": entry.description[:4900]}
        for entry in meta.localizations
        if entry.title and entry.description
    }

    body: dict = {
        "snippet": {
            "title": meta.title[:95],
            "description": meta.description[:4900],
            "tags": meta.tags[:15],
            "categoryId": "28" if channel_key == "engineered" else "27",
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en",
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
    }
    if loc_map:
        body["localizations"] = loc_map

    media = MediaFileUpload(mp4_path, mimetype="video/mp4", resumable=True)
    req = youtube.videos().insert(part="snippet,status,localizations" if loc_map else "snippet,status", body=body, media_body=media)

    resp = None
    while resp is None:
        _, resp = req.next_chunk()

    video_id = resp["id"]
    url = f"https://youtube.com/shorts/{video_id}"
    print(f"[YouTube] Uploaded to {cfg['name']}: {url}")

    if meta.pinned_comment.strip():
        try:
            c_req = youtube.commentThreads().insert(
                part="snippet",
                body={
                    "snippet": {
                        "videoId": video_id,
                        "topLevelComment": {"snippet": {"textOriginal": meta.pinned_comment.strip()[:1000]}},
                    }
                },
            )
            c_resp = c_req.execute()
            comment_id = c_resp.get("id")
            if comment_id:
                youtube.comments().setModerationStatus(id=comment_id, moderationStatus="published").execute()
        except Exception as exc:
            print(f"[YouTube] Comment step note: {exc}")

    return url


async def run_pipeline_once(
    channel_key: str,
    work_dir: Path,
    dry_run: bool = False,
    run_record: dict | None = None,
    db_path: Path = DB_PATH,
    topics_path: Path = TOPICS_PATH,
) -> str:
    past_slugs = get_past_slugs_from_env_or_db(work_dir, channel_key, db_path=db_path)
    queued_topic = pick_next_topic(channel_key, past_slugs, topics_path=topics_path)
    if queued_topic:
        print(f"[Topic Queue] Picked queued topic '{queued_topic['slug']}' for '{channel_key}'.")
    else:
        print(f"[Topic Queue] No unused queued topics left for '{channel_key}'; falling back to LLM topic selection.")

    bgm_track = pick_bgm_track(channel_key, db_path=db_path)
    script_json_path = os.getenv("SCRIPT_JSON_PATH", "").strip()
    if script_json_path:
        script_file = Path(script_json_path).expanduser()
        script = ViralScript.model_validate_json(script_file.read_text(encoding="utf-8"))
        print(f"[Script] Loaded pre-generated script '{script.topic_slug}' from {script_file}.")
    else:
        script = generate_viral_script(
            channel_key,
            past_slugs=past_slugs,
            topic_override=queued_topic,
            db_path=db_path,
        )
    if run_record is not None:
        run_record.update(
            {
                "slug": script.topic_slug,
                "hook_style": script.hook_style,
                "bgm_track": bgm_track,
                "source_note": script.source_note,
                "title": script.topic_title,
                "queued_topic_used": bool(queued_topic) and not bool(script_json_path),
            }
        )

    voiceover_path = os.getenv("VOICEOVER_PATH", "").strip() or None
    audio_pkg = await build_audio_package(
        script,
        channel_key,
        work_dir / "audio",
        voiceover_path=voiceover_path,
    )

    out_mp4 = str(work_dir / "final_short.mp4")
    render_res = await compose_3layer_video(
        script=script,
        audio_pkg=audio_pkg,
        channel_key=channel_key,
        work_dir=work_dir / "visual",
        out_mp4=out_mp4,
        candidate_scorer=score_real_media_candidates,
    )

    qa = verify_rendered_video_qa(
        render_res.video_path,
        channel_key,
        work_dir / "qa",
        script=script,
        render_result=render_res,
    )
    if not qa.passed and render_res.flux_scenes_used > 0:
        print(f"[Vision QA] Flagged frames ({qa.reason}) — regenerating with capped FLUX fallback...")
        script_no_flux = script.model_copy(deep=True)
        for b in script_no_flux.beats:
            if b.visual_layer == "flux_ai":
                b.visual_layer = "real_media"
        render_res = await compose_3layer_video(
            script=script_no_flux,
            audio_pkg=audio_pkg,
            channel_key=channel_key,
            work_dir=work_dir / "visual_retry",
            out_mp4=out_mp4,
            candidate_scorer=score_real_media_candidates,
        )

    meta = build_channel_metadata(script, channel_key)
    if run_record is not None:
        run_record["title"] = meta.title
    if dry_run:
        (work_dir / "dry_run_summary.json").write_text(
            json.dumps(
                {
                    "channel": channel_key,
                    "queued_topic_used": bool(queued_topic),
                    "bgm_track": bgm_track,
                    "hook_style": script.hook_style,
                    "source_note": script.source_note,
                    "voiceover_qa": audio_pkg.qa_report,
                    "script": script.model_dump(),
                    "render": render_res.model_dump(),
                    "metadata": meta.model_dump(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return out_mp4

    qa_report = audio_pkg.qa_report or {}
    allow_unsafe = os.getenv("ALLOW_UNSAFE_VO_UPLOAD", "").strip().lower() in {"1", "true", "yes"}
    if qa_report and not qa_report.get("passed", True) and not allow_unsafe:
        defects = "; ".join(qa_report.get("critical_defects") or ["Voice-over score below threshold"])
        raise RuntimeError(
            f"[VO Upload Gate BLOCKED] Voice-over failed pre-upload QA "
            f"(score={qa_report.get('score')}/100): {defects}. "
            f"Run with DRY_RUN=1 to inspect, or set ALLOW_UNSAFE_VO_UPLOAD=1 to override."
        )

    return upload_to_youtube(channel_key, render_res.video_path, meta)


def get_past_slugs_from_env_or_db(
    work_dir: Path,
    channel_key: str,
    db_path: Path = DB_PATH,
) -> list[str]:
    if not db_path.exists():
        return []
    conn = sqlite3.connect(str(db_path))
    try:
        init_db(conn)
        return get_past_slugs(conn, channel_key)
    finally:
        conn.close()


def main() -> None:
    dry_run = os.getenv("DRY_RUN", "").strip().lower() in {"1", "true", "yes"}
    conn = sqlite3.connect(str(DB_PATH))
    try:
        init_db(conn)
        ch = pick_channel(conn)
        run_record: dict = {}
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            result = asyncio.run(
                run_pipeline_once(ch, work, dry_run=dry_run, run_record=run_record)
            )
            slug = run_record.get("slug") or f"{ch}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
            if dry_run:
                out_dir = Path("output")
                out_dir.mkdir(parents=True, exist_ok=True)
                saved_preview = out_dir / f"{slug}_preview.mp4"
                shutil.copy2(result, saved_preview)
                result = str(saved_preview)
            else:
                record_upload(
                    conn,
                    channel_key=ch,
                    slug=slug,
                    hook_style=run_record.get("hook_style"),
                    bgm_track=run_record.get("bgm_track"),
                    source_note=run_record.get("source_note"),
                    title=run_record.get("title"),
                )
            print(f"[Done] Result: {result}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()

