import asyncio
import json
import os
import random
import sqlite3
import subprocess
from datetime import datetime, timezone
import edge_tts
import numpy as np
import requests
import soundfile as sf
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
        "tts_engine": "edge",
        "voice": "en-US-GuyNeural",
        "rate": "+10%",
        "subtitle_color": "&H0000D7FF",
        "niche_prompt": (
            "Indian history, ancient architecture, temple engineering, or lost Indian scientific "
            "knowledge. Tell a gripping 4-act micro-story (Pattern-Interrupt Hook -> Context -> "
            "Mind-Blowing Twist -> Punchy Takeaway) in 105-125 words."
        ),
    },
    "engineered": {
        "name": "Engineered Truth",
        "token_path": "tokens/token_engineered.json",
        "tts_engine": "kokoro",
        "voice": "am_michael",
        "speed": 1.12,
        "subtitle_color": "&H00FFFF00",
        "niche_prompt": (
            "Everyday science, engineering, ISRO space tech, railways, or software/hardware "
            "mechanics under the hood. Tell a sharp 4-act micro-story (Pattern-Interrupt Hook -> "
            "Mechanism -> Surprising Detail -> Punchy Takeaway) in 105-125 words."
        ),
    },
}

TARGET_LANGUAGES = {
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
    "bn": "Bengali",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "es": "Spanish",
    "pt": "Portuguese",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "ru": "Russian",
    "ja": "Japanese",
    "ko": "Korean",
    "ar": "Arabic",
    "id": "Indonesian",
    "nl": "Dutch",
    "pl": "Polish",
    "uk": "Ukrainian",
    "he": "Hebrew",
    "tr": "Turkish",
    "vi": "Vietnamese",
}

XFADE_TRANSITIONS = ["smoothleft", "fade", "smoothup", "dissolve", "smoothright", "slideleft"]

class LocalizedEntry(BaseModel):
    lang: str
    title: str
    description: str

class VideoBlueprint(BaseModel):
    topic_slug: str
    title: str
    description: str
    tags: list[str]
    narration_script: str
    scene_queries: list[str]
    localizations: list[LocalizedEntry]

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
    lang_list = ", ".join(f"{code} ({name})" for code, name in TARGET_LANGUAGES.items())
    prompt = f"""
Create 1 original, YPP-safe YouTube Short script for the channel '{cfg['name']}'.
Topic focus: {cfg['niche_prompt']}
Avoid these already-used topics: {past_slugs}

CRITICAL HOOK & VOICE RULES:
1. FIRST SENTENCE (0-3s): Must be under 12 words and create an instant curiosity gap, bold claim, or shocking number.
2. BANNED OPENERS: Never start with "Did you know", "Have you ever wondered", "Today we're looking at", "Welcome", "Imagine", or "In this video".
3. SPOKEN ENGLISH ONLY: Write like a real person talking to a friend—use contractions ("don't", "it's", "that's"), short punchy sentences (6-14 words), and natural transitions ("Wait—here's the crazy part."). Never use essay words like "Furthermore", "Moreover", "Remarkably", or "In conclusion".
4. LOCALIZATIONS: Include an entry in "localizations" for ALL 25 of these language codes: {lang_list}.
   For each language, write a natural, catchy title (under 75 chars, ending with #Shorts) and a crisp 1-2 sentence description with 3 hashtags. Never use '<' or '>' characters.

Return ONLY valid JSON matching this exact schema:
{{
  "topic_slug": "short-kebab-case-slug",
  "title": "Compelling title under 70 chars #Shorts",
  "description": "2-sentence documentary summary with 3 relevant hashtags",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5"],
  "narration_script": "105 to 125 words of natural spoken narration. No stage directions, no emojis.",
  "scene_queries": ["9 short 2-3 word visual search terms for stock video clips matching the story"],
  "localizations": [
    {{"lang": "hi", "title": "Hindi title #Shorts", "description": "Hindi 1-2 sentence summary with hashtags"}}
  ]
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

async def generate_voiceover(cfg: dict, text: str, work_dir: str) -> str:
    final_voice = os.path.join(work_dir, "voice.mp3")

    if cfg["tts_engine"] == "kokoro":
        from kokoro import KPipeline
        raw_voice = os.path.join(work_dir, "voice_raw.wav")
        pipeline = KPipeline(lang_code="a")
        chunks = [
            np.asarray(audio, dtype=np.float32)
            for _, _, audio in pipeline(text, voice=cfg["voice"], speed=cfg.get("speed", 1.12))
        ]
        sf.write(raw_voice, np.concatenate(chunks), 24000)
    else:
        raw_voice = os.path.join(work_dir, "voice_raw.mp3")
        await edge_tts.Communicate(text, cfg["voice"], rate=cfg.get("rate", "+10%")).save(raw_voice)

    # Strip leading dead air, tighten sentence gaps, and normalize volume
    subprocess.run([
        "ffmpeg", "-y", "-i", raw_voice,
        "-af", "silenceremove=start_periods=1:start_threshold=-40dB:stop_periods=-1:stop_duration=0.14:stop_threshold=-40dB,loudnorm",
        "-ar", "48000", "-b:a", "192k", final_voice
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return final_voice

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

    voice_path = await generate_voiceover(cfg, bp.narration_script, work_dir)

    dur_res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", voice_path],
        capture_output=True, text=True, check=True,
    )
    total_dur = float(dur_res.stdout.strip()) + 0.3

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
    n_clips = len(raw_clips)
    fade_dur = 0.3

    # Fast 1.8s cuts for the first 3 clips (0-5s hook), then steady pacing for the rest
    if n_clips > 3 and total_dur > 10.0:
        hook_durs = [1.8, 1.8, 1.8]
        rem_dur = (total_dur - sum(hook_durs)) / (n_clips - 3)
        vis_durs = hook_durs + [rem_dur] * (n_clips - 3)
    else:
        vis_durs = [total_dur / n_clips] * n_clips

    norm_files = []
    for idx, raw in enumerate(raw_clips):
        norm = f"norm_{idx:02d}.mp4"
        clip_len = vis_durs[idx] + (fade_dur if idx < n_clips - 1 else 0.0)
        subprocess.run([
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", os.path.basename(raw),
            "-t", f"{clip_len:.3f}",
            "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,format=yuv420p",
            "-r", "30", "-video_track_timescale", "30000",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", norm
        ], cwd=work_dir, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        norm_files.append(norm)

    final_name = f"{bp.topic_slug}.mp4"
    cmd = ["ffmpeg", "-y"]
    for n in norm_files:
        cmd.extend(["-i", n])
    cmd.extend(["-i", "voice.mp3"])

    filter_parts = [f"[{i}:v]settb=AVTB,fps=30,format=yuv420p[s{i}]" for i in range(n_clips)]
    if n_clips == 1:
        filter_parts.append("[s0]ass=captions.ass[vout]")
    else:
        prev = "s0"
        offset = 0.0
        for i in range(1, n_clips):
            offset += vis_durs[i - 1]
            tr = XFADE_TRANSITIONS[(i - 1) % len(XFADE_TRANSITIONS)]
            out_lbl = f"xf{i}"
            filter_parts.append(
                f"[{prev}][s{i}]xfade=transition={tr}:duration={fade_dur}:offset={offset:.3f}[{out_lbl}]"
            )
            prev = out_lbl
        filter_parts.append(f"[{prev}]ass=captions.ass[vout]")

    cmd.extend([
        "-filter_complex", ";".join(filter_parts),
        "-map", "[vout]", "-map", f"{n_clips}:a",
        "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "48000", "-b:a", "192k", "-shortest", final_name
    ])
    subprocess.run(cmd, cwd=work_dir, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return os.path.join(work_dir, final_name)

def clean_yt_text(text: str, max_len: int) -> str:
    return text.replace("<", "").replace(">", "").strip()[:max_len]

def upload_to_youtube(channel_key: str, video_path: str, bp: VideoBlueprint):
    token_path = CHANNELS[channel_key]["token_path"]
    creds = Credentials.from_authorized_user_file(
        token_path, ["https://www.googleapis.com/auth/youtube.upload"]
    )
    youtube = build("youtube", "v3", credentials=creds)

    localizations = {}
    for entry in bp.localizations:
        code = entry.lang.strip().lower()
        if code in TARGET_LANGUAGES:
            t = clean_yt_text(entry.title, 100)
            d = clean_yt_text(entry.description, 5000)
            if t and d:
                localizations[code] = {"title": t, "description": d}

    body = {
        "snippet": {
            "title": clean_yt_text(bp.title, 100),
            "description": clean_yt_text(bp.description, 5000),
            "tags": bp.tags,
            "categoryId": "27",
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en",
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
        "localizations": localizations,
    }
    media = MediaFileUpload(video_path, mimetype="video/mp4", resumable=True)
    req = youtube.videos().insert(part="snippet,status,localizations", body=body, media_body=media)
    resp = req.execute()
    print(f"Uploaded to {CHANNELS[channel_key]['name']} ({len(localizations)} languages) -> https://youtube.com/shorts/{resp['id']}")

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
