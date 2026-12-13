import asyncio
import json
import os
import random
import sqlite3
import subprocess
from datetime import datetime, timezone
import edge_tts
import requests
from faster_whisper import WhisperModel
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from groq import Groq
from pydantic import BaseModel

CHANNELS = {
    "bharat": {
        "name": "Bharat Unfolded",
        "token_path": "tokens/token_bharat.json",
        "voice": "en-IN-PrabhatNeural",
        "subtitle_color": "&H0000D7FF",
        "niche_prompt": (
            "Indian history, ancient architecture, temple engineering, or lost Indian scientific "
            "knowledge. Tell a gripping 4-act micro-story (Hook -> Context -> Twist -> Takeaway) "
            "in 105-125 words."
        ),
    },
    "engineered": {
        "name": "Engineered Truth",
        "token_path": "tokens/token_engineered.json",
        "voice": "en-US-AndrewNeural",
        "subtitle_color": "&H00FFFF00",
        "niche_prompt": (
            "Everyday science, engineering, ISRO space tech, railways, or software/hardware "
            "mechanics under the hood. Tell a sharp 4-act micro-story (Hook -> Mechanism -> "
            "Surprising Detail -> Takeaway) in 105-125 words."
        ),
    },
}

class VideoBlueprint(BaseModel):
    topic_slug: str
    title: str
    description: str
    tags: list[str]
    narration_script: str
    scene_queries: list[str]

def init_db():
    conn = sqlite3.connect("history.db")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS uploads "
        "(id INTEGER PRIMARY KEY AUTOINCREMENT, channel TEXT, slug TEXT UNIQUE, created_at TEXT)"
    )
    conn.commit()
    return conn

def pick_channel(conn) -> str:
    row = conn.execute("SELECT channel FROM uploads ORDER BY id DESC LIMIT 1").fetchone()
    return "engineered" if (row and row[0] == "bharat") else "bharat"

def get_past_slugs(conn, channel_key: str) -> list[str]:
    rows = conn.execute(
        "SELECT slug FROM uploads WHERE channel = ? ORDER BY id DESC LIMIT 30", (channel_key,)
    ).fetchall()
    return [r[0] for r in rows]

def generate_blueprint(channel_key: str, past_slugs: list[str]) -> VideoBlueprint:
    cfg = CHANNELS[channel_key]
    prompt = f"""
Create 1 original, YPP-safe YouTube Short script for the channel '{cfg['name']}'.
Topic focus: {cfg['niche_prompt']}
Avoid these already-used topics: {past_slugs}

Return ONLY valid JSON matching this exact schema:
{{
  "topic_slug": "short-kebab-case-slug",
  "title": "Compelling title under 70 chars #Shorts",
  "description": "2-sentence documentary summary with 3 relevant hashtags",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5"],
  "narration_script": "105 to 125 words of clean spoken narration. No stage directions, no emojis.",
  "scene_queries": ["9 short 2-3 word visual search terms for stock video clips matching the story"]
}}
"""
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        client = genai.Client(api_key=gemini_key)
        for model_id in ["gemini-3.5-flash-lite", "gemini-4-hydrogen"]:
            try:
                resp = client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=VideoBlueprint,
                        temperature=0.8,
                    ),
                )
                return VideoBlueprint.model_validate_json(resp.text)
            except Exception as e:
                print(f"Gemini {model_id} failed: {e}")

    groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])
    chat = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.8,
    )
    return VideoBlueprint.model_validate_json(chat.choices[0].message.content)

def fetch_pixabay_clips(queries: list[str], work_dir: str) -> list[str]:
    api_key = os.environ["PIXABAY_API_KEY"]
    clip_paths = []
    for idx, q in enumerate(queries[:9]):
        clean_q = " ".join(q.split()[:3])
        url = f"https://pixabay.com/api/videos/?key={api_key}&q={requests.utils.quote(clean_q)}&per_page=5"
        resp = requests.get(url, timeout=30)
        hits = resp.json().get("hits", []) if resp.status_code == 200 else []

        if not hits:
            fb = requests.get(
                f"https://pixabay.com/api/videos/?key={api_key}&q=architecture+science+abstract&per_page=10",
                timeout=30,
            )
            hits = fb.json().get("hits", [])

        chosen = random.choice(hits)
        video_url = chosen["videos"].get("medium", chosen["videos"]["small"])["url"]
        out_path = os.path.join(work_dir, f"raw_{idx:02d}.mp4")
        with open(out_path, "wb") as f:
            f.write(requests.get(video_url, timeout=60).content)
        clip_paths.append(out_path)
    return clip_paths

def format_ass_time(sec: float) -> str:
    h, m, s = int(sec // 3600), int((sec % 3600) // 60), int(sec % 60)
    cs = int((sec - int(sec)) * 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

async def render_video(channel_key: str, bp: VideoBlueprint) -> str:
    cfg = CHANNELS[channel_key]
    work_dir = os.path.join("output", bp.topic_slug)
    os.makedirs(work_dir, exist_ok=True)
    voice_path = os.path.join(work_dir, "voice.mp3")

    await edge_tts.Communicate(bp.narration_script, cfg["voice"], rate="+4%").save(voice_path)

    dur_res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", voice_path],
        capture_output=True, text=True, check=True,
    )
    total_dur = float(dur_res.stdout.strip()) + 0.4

    whisper = WhisperModel("tiny", device="cpu", compute_type="int8")
    segments, _ = whisper.transcribe(voice_path, word_timestamps=True)
    words = [(w.start, w.end, w.word.strip()) for seg in segments if seg.words for w in seg.words]

    ass_path = os.path.join(work_dir, "captions.ass")
    lines = [f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,66,{cfg['subtitle_color']},&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,2,60,60,340,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""]
    for i in range(0, len(words), 3):
        chunk = words[i:i + 3]
        phrase = " ".join(w[2] for w in chunk).upper()
        lines.append(
            f"Dialogue: 0,{format_ass_time(chunk[0][0])},{format_ass_time(chunk[-1][1] + 0.08)},Default,,0,0,0,,{phrase}\n"
        )
    with open(ass_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    raw_clips = fetch_pixabay_clips(bp.scene_queries, work_dir)
    clip_dur = total_dur / len(raw_clips)
    norm_files = []
    for idx, raw in enumerate(raw_clips):
        norm = f"norm_{idx:02d}.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", os.path.basename(raw),
            "-t", f"{clip_dur:.3f}",
            "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", norm
        ], cwd=work_dir, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        norm_files.append(norm)

    with open(os.path.join(work_dir, "concat.txt"), "w", encoding="utf-8") as f:
        for n in norm_files:
            f.write(f"file '{n}'\n")

    final_name = f"{bp.topic_slug}.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "concat.txt",
        "-i", "voice.mp3", "-vf", "ass=captions.ass",
        "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "48000", "-b:a", "192k", "-shortest", final_name
    ], cwd=work_dir, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return os.path.join(work_dir, final_name)

def upload_to_youtube(channel_key: str, video_path: str, bp: VideoBlueprint):
    token_path = CHANNELS[channel_key]["token_path"]
    creds = Credentials.from_authorized_user_file(
        token_path, ["https://www.googleapis.com/auth/youtube.upload"]
    )
    youtube = build("youtube", "v3", credentials=creds)
    body = {
        "snippet": {
            "title": bp.title[:100],
            "description": bp.description,
            "tags": bp.tags,
            "categoryId": "27",
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(video_path, mimetype="video/mp4", resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = req.execute()
    print(f"Uploaded to {CHANNELS[channel_key]['name']} -> https://youtube.com/shorts/{resp['id']}")

if __name__ == "__main__":
    conn = init_db()
    ch = pick_channel(conn)
    bp = generate_blueprint(ch, get_past_slugs(conn, ch))
    mp4 = asyncio.run(render_video(ch, bp))
    upload_to_youtube(ch, mp4, bp)
    conn.execute(
        "INSERT OR IGNORE INTO uploads (channel, slug, created_at) VALUES (?, ?, ?)",
        (ch, bp.topic_slug, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
