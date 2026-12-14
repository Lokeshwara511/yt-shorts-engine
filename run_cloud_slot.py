from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from engine.audio_engine import build_audio_package
from engine.config import CHANNELS
from engine.metadata_engine import VideoMetadataPackage, build_channel_metadata
from engine.script_engine import generate_viral_script
from engine.vision_qa import score_real_media_candidates, verify_rendered_video_qa
from engine.visual_compositor import compose_3layer_video

DB_PATH = Path("history.db")
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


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
    conn.commit()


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


async def run_pipeline_once(channel_key: str, work_dir: Path, dry_run: bool = False) -> str:
    past_slugs = get_past_slugs_from_env_or_db(work_dir, channel_key)
    script = generate_viral_script(channel_key, past_slugs=past_slugs)
    audio_pkg = await build_audio_package(script, channel_key, work_dir / "audio")

    out_mp4 = str(work_dir / "final_short.mp4")
    render_res = await compose_3layer_video(
        script=script,
        audio_pkg=audio_pkg,
        channel_key=channel_key,
        work_dir=work_dir / "visual",
        out_mp4=out_mp4,
        candidate_scorer=score_real_media_candidates,
    )

    qa = verify_rendered_video_qa(render_res.video_path, channel_key, work_dir / "qa")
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
    if dry_run:
        (work_dir / "dry_run_summary.json").write_text(
            json.dumps(
                {
                    "channel": channel_key,
                    "script": script.model_dump(),
                    "render": render_res.model_dump(),
                    "metadata": meta.model_dump(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return out_mp4

    return upload_to_youtube(channel_key, render_res.video_path, meta)


def get_past_slugs_from_env_or_db(work_dir: Path, channel_key: str) -> list[str]:
    if not DB_PATH.exists():
        return []
    conn = sqlite3.connect(str(DB_PATH))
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
        slugs = get_past_slugs(conn, ch)
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            # Reuse slugs already loaded
            _ = slugs
            result = asyncio.run(run_pipeline_once(ch, work, dry_run=dry_run))
            if not dry_run:
                # Record upload slug from latest history or run
                conn.execute(
                    "INSERT OR IGNORE INTO uploads (channel, slug, created_at) VALUES (?, ?, ?)",
                    (ch, f"{ch}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}", datetime.now(timezone.utc).isoformat()),
                )
                conn.commit()
            print(f"[Done] Result: {result}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
