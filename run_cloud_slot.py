import asyncio
import base64
import json
import math
import os
import random
import sqlite3
import subprocess
import time
from datetime import datetime, timezone
import edge_tts
import numpy as np
import requests
import soundfile as sf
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
        "rate": "+5%",
        "highlight_color": "&H0000D7FF",
        "bgm_mood": "ancient",
        "visual_style": (
            "cinematic documentary photography, authentic ancient Indian architecture and heritage, "
            "golden hour warm lighting, ultra detailed stone carvings, dramatic depth, 8k, no text, no watermark"
        ),
        "niche_prompt": (
            "Indian history, ancient architecture, temple engineering, water systems, metallurgy, or classical "
            "Indian science. Teach ONE specific, verifiable marvel in depth: name the exact place, region, "
            "century/dynasty, exact dimensions or numbers, and explain HOW the engineering physically works "
            "and WHY it survived."
        ),
    },
    "engineered": {
        "name": "Engineered Truth",
        "token_path": "tokens/token_engineered.json",
        "tts_engine": "kokoro",
        "voice": "am_michael",
        "speed": 1.05,
        "highlight_color": "&H00FFFF00",
        "bgm_mood": "tech",
        "visual_style": (
            "cinematic high-contrast engineering photography and technical macro visualization, "
            "dramatic studio lighting, crisp metallic textures, documentary realism, 8k, no text, no watermark"
        ),
        "niche_prompt": (
            "Real-world engineering, ISRO spaceflight, railways, aviation, materials science, or hardware/software "
            "systems under the hood. Teach ONE specific engineering breakthrough in depth: name the exact system, "
            "the failure or problem it had to solve, exact numbers/specs, and step-by-step HOW the mechanism works."
        ),
    },
}

TARGET_LANGUAGES = {
    "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "ml": "Malayalam", "kn": "Kannada",
    "bn": "Bengali", "mr": "Marathi", "gu": "Gujarati", "pa": "Punjabi", "es": "Spanish",
    "pt": "Portuguese", "fr": "French", "de": "German", "it": "Italian", "ru": "Russian",
    "ja": "Japanese", "ko": "Korean", "ar": "Arabic", "id": "Indonesian", "nl": "Dutch",
    "pl": "Polish", "uk": "Ukrainian", "he": "Hebrew", "tr": "Turkish", "vi": "Vietnamese",
}

GEMINI_FREE_MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
GEMINI_VISION_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
GROQ_VISION_MODEL = "qwen/qwen3.8-27b"
CF_FLUX_MODEL = "@cf/black-forest-labs/flux-1-schnell"
XFADE_TRANSITIONS = ["smoothleft", "fade", "smoothup", "dissolve", "smoothright", "slideleft"]
WIKI_HEADERS = {"User-Agent": "YTShortsEngine/3.0 (https://github.com/Lokeshwara511/yt-shorts-engine)"}


# ---------- Schemas ----------
class ScenePlan(BaseModel):
    narration_cue: str
    image_prompt: str
    stock_query: str
    wiki_query: str


class ScriptBlueprint(BaseModel):
    topic_slug: str
    narration_script: str
    scenes: list[ScenePlan]


class BatchQAReport(BaseModel):
    passed: bool
    critical_failure: bool
    bad_scene_indices: list[int]
    reason: str


class LocalizedEntry(BaseModel):
    lang: str
    title: str
    description: str


class ViralMetadata(BaseModel):
    title: str
    description: str
    pinned_comment: str
    tags: list[str]
    localizations: list[LocalizedEntry]


# ---------- DB Helpers ----------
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


# ---------- Free LLM Helpers ----------
def strip_json_fences(raw: str) -> str:
    txt = (raw or "").strip()
    if txt.startswith("```"):
        txt = txt.split("\n", 1)[-1]
        if txt.endswith("```"):
            txt = txt.rsplit("```", 1)[0]
    txt = txt.strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end != -1 and end > start:
        return txt[start:end + 1]
    return txt


def call_free_json_llm(prompt: str, schema_cls, temperature: float = 0.75):
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        client = genai.Client(api_key=gemini_key)
        for attempt in range(2):
            for model_id in GEMINI_FREE_MODELS:
                try:
                    resp = client.models.generate_content(
                        model=model_id,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=schema_cls,
                            temperature=temperature,
                        ),
                    )
                    return schema_cls.model_validate_json(strip_json_fences(resp.text))
                except Exception as e:
                    print(f"[LLM] Gemini {model_id} failed: {e}")
            if attempt == 0:
                time.sleep(3)

    groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])
    schema_json = json.dumps(schema_cls.model_json_schema())
    groq_prompt = (
        f"{prompt}\n\n"
        f"Output strictly a single valid JSON object matching this JSON Schema (no markdown, no extra text):\n"
        f"{schema_json}"
    )
    last_err = None
    for model_id in ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]:
        for use_json_mode in (True, False):
            try:
                kwargs = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": groq_prompt}],
                    "temperature": temperature,
                    "reasoning_effort": "low",
                    "max_completion_tokens": 6000,
                }
                if use_json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                chat = groq_client.chat.completions.create(**kwargs)
                raw = chat.choices[0].message.content
                if not raw:
                    raise ValueError("Empty content returned by Groq")
                return schema_cls.model_validate_json(strip_json_fences(raw))
            except Exception as e:
                last_err = e
                print(f"[LLM] Groq {model_id} (json_mode={use_json_mode}) failed: {e}")
    raise last_err


# ---------- WORKER 1: Retention Script Director ----------
def worker_script_director(channel_key: str, past_slugs: list[str]) -> ScriptBlueprint:
    cfg = CHANNELS[channel_key]
    prompt = f"""
You are Worker 1 (Mini-Documentary Shorts Scriptwriter) for '{cfg['name']}'.
Topic focus: {cfg['niche_prompt']}
Avoid these already-used topics: {past_slugs}

STRICT SUBSTANCE & RETENTION RULES:
1. LENGTH: Strictly 120 to 145 words (~45-52 seconds spoken). Never write a shallow 20-second teaser.
2. STRUCTURE (4 dense beats):
   - Beat 1 — Hook (under 12 words): A sharp, concrete fact or engineering paradox that makes viewers stop scrolling.
   - Beat 2 — Exact Context (25-35 words): Name the exact place/system, city/country, era or year, and the real problem builders or engineers faced.
   - Beat 3 — The Real Mechanism (55-70 words): Explain STEP BY STEP *how* it physically works using at least TWO concrete numbers, materials, or measurements. Teach something genuinely insightful the viewer can repeat to a friend.
   - Beat 4 — Proof & Takeaway (20-30 words): Real-world proof it worked (e.g., earthquakes survived, mission cost, modern adoption) with a clean closing line.
3. ZERO FLUFF / BANNED CLICHES:
   - Never start with "Did you know", "Have you ever", "Today we're", "Welcome", "Imagine", or "In this video".
   - NEVER use empty mystery filler like "baffles scientists to this day", "nobody knows how", "pure magic", or "impossible mystery". Always explain the real science or craftsmanship.
4. SPOKEN CLARITY: Natural conversational English with contractions and crisp 8-16 word sentences. No stage directions, no emojis.
5. SCENES: Output exactly 8 sequential visual scenes tightly synchronized to the narration beats:
   - narration_cue: 6-14 words describing the exact concrete visual required.
   - image_prompt: Rich 18-28 word FLUX visual prompt with a centered hero subject (safe for vertical 9:16 crop), historically/technically accurate details, dramatic documentary lighting, zero text, zero letters, zero signs.
   - stock_query: 2-3 simple words for stock fallback.
   - wiki_query: Exact real-world landmark/subject for Wikimedia fallback.

Return ONLY valid JSON matching this schema:
{{
  "topic_slug": "short-kebab-case-slug",
  "narration_script": "120 to 145 words of deeply informative spoken narration.",
  "scenes": [
    {{
      "narration_cue": "exact visual matching this beat",
      "image_prompt": "detailed visual prompt centered for vertical frame, no text",
      "stock_query": "2-3 word video search",
      "wiki_query": "exact landmark or subject"
    }}
  ]
}}
"""
    print("[Worker 1] Generating 120-145 word high-substance documentary script & 8 FLUX scenes...")
    bp = call_free_json_llm(prompt, ScriptBlueprint, temperature=0.75)
    wc = len(bp.narration_script.split())
    if wc < 105 or len(bp.scenes) < 8:
        print(f"[Worker 1] Draft too short ({wc} words, {len(bp.scenes)} scenes) — expanding for deeper explanation...")
        expand_prompt = (
            f"{prompt}\n\n"
            f"Your previous draft on '{bp.topic_slug}' was only {wc} words and felt too brief. "
            f"Rewrite it to strictly 125-145 words with deeper step-by-step technical/historical explanation, "
            f"at least 2 exact numbers/measurements, and exactly 8 detailed scenes."
        )
        bp = call_free_json_llm(expand_prompt, ScriptBlueprint, temperature=0.7)
    print(f"[Worker 1] Final script ready: {len(bp.narration_script.split())} words, {len(bp.scenes)} scenes ({bp.topic_slug}).")
    return bp


# ---------- Audio: Voiceover + Groq Whisper Captions + Subtle BGM ----------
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

    subprocess.run([
        "ffmpeg", "-y", "-i", raw_voice,
        "-af", "silenceremove=start_periods=1:start_threshold=-40dB:stop_periods=-1:stop_duration=0.22:stop_threshold=-40dB,loudnorm",
        "-ar", "48000", "-b:a", "192k", final_voice
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return final_voice


def transcribe_words(voice_path: str, script_hint: str = "") -> list[tuple[float, float, str]]:
    """Uses Groq whisper-large-v3-turbo (~1s, high accuracy) with local faster-whisper fallback."""
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        try:
            client = Groq(api_key=groq_key)
            with open(voice_path, "rb") as audio_file:
                tx = client.audio.transcriptions.create(
                    file=(os.path.basename(voice_path), audio_file.read()),
                    model="whisper-large-v3-turbo",
                    response_format="verbose_json",
                    timestamp_granularities=["word"],
                    language="en",
                    **({"prompt": script_hint[:800]} if script_hint else {}),
                )
            raw_words = getattr(tx, "words", None) or (tx.get("words") if isinstance(tx, dict) else None) or []
            words = []
            for w in raw_words:
                start = float(w["start"] if isinstance(w, dict) else w.start)
                end = float(w["end"] if isinstance(w, dict) else w.end)
                token = (w["word"] if isinstance(w, dict) else w.word).strip()
                if token:
                    words.append((start, end, token))
            if words:
                print(f"[Captions] Groq whisper-large-v3-turbo transcribed {len(words)} words.")
                return words
        except Exception as e:
            print(f"[Captions] Groq Whisper failed ({e}), falling back to local faster-whisper...")

    from faster_whisper import WhisperModel
    whisper = WhisperModel("tiny", device="cpu", compute_type="int8")
    segments, _ = whisper.transcribe(voice_path, word_timestamps=True)
    return [(w.start, w.end, w.word.strip()) for seg in segments if seg.words for w in seg.words]


def get_or_synthesize_bgm(channel_key: str, duration: float, work_dir: str) -> str:
    """Uses custom royalty-free track in assets/bgm/ if present, else synthesizes a clean ambient bed."""
    bgm_dir = os.path.join("assets", "bgm")
    if os.path.isdir(bgm_dir):
        preferred = os.path.join(bgm_dir, f"{channel_key}.mp3")
        if os.path.isfile(preferred):
            return preferred
        tracks = [os.path.join(bgm_dir, f) for f in os.listdir(bgm_dir) if f.endswith((".mp3", ".wav"))]
        if tracks:
            return random.choice(tracks)

    sr = 48000
    n_samples = int((duration + 2.0) * sr)
    t = np.linspace(0, duration + 2.0, n_samples, dtype=np.float32)

    if CHANNELS[channel_key]["bgm_mood"] == "ancient":
        freqs = [73.42, 110.0, 146.83, 220.0, 293.66]
        amps = [0.35, 0.25, 0.20, 0.12, 0.08]
    else:
        freqs = [55.0, 110.0, 130.81, 164.81, 220.0]
        amps = [0.35, 0.25, 0.18, 0.14, 0.08]

    lfo = 0.85 + 0.15 * np.sin(2.0 * math.pi * 0.18 * t)
    sig = np.zeros(n_samples, dtype=np.float32)
    for idx, (f, a) in enumerate(zip(freqs, amps)):
        detune = 1.0 + (idx - 2) * 0.0012
        sig += a * np.sin(2.0 * math.pi * f * detune * t + idx * 0.7)

    sig = (sig * lfo)
    sig = sig / (np.max(np.abs(sig)) + 1e-6) * 0.45
    stereo = np.stack([sig, np.roll(sig, 420)], axis=1)

    bgm_path = os.path.join(work_dir, "bgm_synth.wav")
    sf.write(bgm_path, stereo, sr)
    return bgm_path


# ---------- WORKER 2: Cloudflare FLUX.1 Schnell Visual Generator (+ Stock Fallbacks) ----------
def generate_cf_flux_image(prompt: str, out_path: str, steps: int = 6) -> bool:
    account_id = os.getenv("CF_ACCOUNT_ID", "").strip()
    api_token = os.getenv("CF_API_TOKEN", "").strip()
    if not account_id or not api_token:
        print("  [CF FLUX] Skipped: CF_ACCOUNT_ID or CF_API_TOKEN secret is not set in GitHub.")
        return False

    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{CF_FLUX_MODEL}"
    try:
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"},
            json={"prompt": prompt, "steps": steps},
            timeout=60,
        )
        if resp.status_code != 200:
            print(f"  [CF FLUX] HTTP {resp.status_code}: {resp.text[:180]}")
            return False

        ctype = resp.headers.get("Content-Type", "")
        if "application/json" in ctype:
            b64_img = resp.json().get("result", {}).get("image")
            if not b64_img:
                return False
            img_bytes = base64.b64decode(b64_img)
        else:
            img_bytes = resp.content

        if len(img_bytes) < 5000:
            return False
        with open(out_path, "wb") as f:
            f.write(img_bytes)
        return True
    except Exception as e:
        print(f"  [CF FLUX] Error: {e}")
        return False


def fetch_fallback_stock(idx: int, scene: ScenePlan, channel_key: str, work_dir: str, exclude_urls: set) -> tuple[str, str, str]:
    # 1. Wikimedia Commons photo
    try:
        resp = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            headers=WIKI_HEADERS,
            params={
                "action": "query", "generator": "search",
                "gsrsearch": f"{scene.wiki_query} filetype:bitmap", "gsrnamespace": 6,
                "gsrlimit": 5, "prop": "imageinfo", "iiprop": "url|mime|size",
                "iiurlwidth": 1280, "format": "json",
            },
            timeout=20,
        )
        if resp.status_code == 200:
            for p in resp.json().get("query", {}).get("pages", {}).values():
                infos = p.get("imageinfo", [])
                if not infos:
                    continue
                info = infos[0]
                url = info.get("thumburl") or info.get("url")
                if info.get("mime") in ("image/jpeg", "image/png") and info.get("width", 0) >= 600 and url and url not in exclude_urls:
                    out_path = os.path.join(work_dir, f"raw_{idx:02d}_{random.randint(100,999)}.jpg")
                    r = requests.get(url, headers=WIKI_HEADERS, timeout=45)
                    if r.status_code == 200 and len(r.content) > 5000:
                        with open(out_path, "wb") as f:
                            f.write(r.content)
                        return out_path, "image", url
    except Exception as e:
        print(f"  [Wikimedia fallback] {e}")

    # 2. Pexels portrait video
    pexels_key = os.getenv("PEXELS_API_KEY")
    if pexels_key:
        try:
            resp = requests.get(
                "https://api.pexels.com/videos/search",
                headers={"Authorization": pexels_key},
                params={"query": scene.stock_query, "orientation": "portrait", "per_page": 4},
                timeout=20,
            )
            if resp.status_code == 200:
                for v in resp.json().get("videos", []):
                    files = [f for f in v.get("video_files", []) if f.get("file_type") == "video/mp4"]
                    if not files:
                        continue
                    files.sort(key=lambda f: abs((f.get("height") or 1080) - 1280))
                    url = files[0]["link"]
                    if url not in exclude_urls:
                        out_path = os.path.join(work_dir, f"raw_{idx:02d}_{random.randint(100,999)}.mp4")
                        with open(out_path, "wb") as f:
                            f.write(requests.get(url, timeout=60).content)
                        return out_path, "video", url
        except Exception as e:
            print(f"  [Pexels fallback] {e}")

    # 3. Pixabay video
    pixabay_key = os.getenv("PIXABAY_API_KEY")
    if pixabay_key:
        clean_q = " ".join(scene.stock_query.split()[:3])
        resp = requests.get(
            f"https://pixabay.com/api/videos/?key={pixabay_key}&q={requests.utils.quote(clean_q)}&per_page=5",
            timeout=20,
        )
        hits = resp.json().get("hits", []) if resp.status_code == 200 else []
        if not hits:
            fb = requests.get(
                f"https://pixabay.com/api/videos/?key={pixabay_key}&q=architecture+science&per_page=8",
                timeout=20,
            )
            hits = fb.json().get("hits", [])
        chosen = random.choice(hits)
        url = chosen["videos"].get("medium", chosen["videos"]["small"])["url"]
        out_path = os.path.join(work_dir, f"raw_{idx:02d}_{random.randint(100,999)}.mp4")
        with open(out_path, "wb") as f:
            f.write(requests.get(url, timeout=60).content)
        return out_path, "video", url

    raise RuntimeError(f"Could not source any visual for scene {idx}")


def fetch_scene_asset(idx: int, scene: ScenePlan, channel_key: str, work_dir: str,
                      exclude_urls: set, repair_hint: str = "") -> tuple[str, str, str]:
    style = CHANNELS[channel_key]["visual_style"]
    flux_prompt = (
        f"{scene.image_prompt}. Centered main subject with generous vertical headroom for 9:16 portrait framing. "
        f"{style}."
    )
    if repair_hint:
        flux_prompt += " Pure realistic photography with zero text, zero letters, zero signs, historically accurate subject, dynamic framing."

    flux_path = os.path.join(work_dir, f"flux_{idx:02d}_{random.randint(100,999)}.jpg")
    if generate_cf_flux_image(flux_prompt, flux_path, steps=6):
        print(f"  [Scene {idx}] Generated custom visual via Cloudflare FLUX.1 Schnell")
        return flux_path, "image", f"flux://{flux_path}"

    print(f"  [Scene {idx}] Falling back to Wikimedia/Pexels/Pixabay...")
    return fetch_fallback_stock(idx, scene, channel_key, work_dir, exclude_urls)


def normalize_scene_clip(idx: int, raw_path: str, kind: str, clip_len: float, work_dir: str) -> str:
    norm = f"norm_{idx:02d}.mp4"
    if kind == "image":
        frames = max(30, int(math.ceil(clip_len * 30)) + 2)
        if idx % 2 == 0:
            z_expr = "min(zoom+0.0016,1.20)"
            x_expr = "iw/2-(iw/zoom/2)"
        else:
            z_expr = "if(eq(on,1),1.18,max(1.0,zoom-0.0016))"
            x_expr = "iw/2-(iw/zoom/2)+on*0.35"
        vf = (
            f"scale=1440:2560:force_original_aspect_ratio=increase,crop=1440:2560,"
            f"zoompan=z='{z_expr}':x='{x_expr}':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps=30,"
            f"format=yuv420p"
        )
        subprocess.run([
            "ffmpeg", "-y", "-i", os.path.basename(raw_path),
            "-vf", vf, "-t", f"{clip_len:.3f}",
            "-r", "30", "-video_track_timescale", "30000",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", norm
        ], cwd=work_dir, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        subprocess.run([
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", os.path.basename(raw_path),
            "-t", f"{clip_len:.3f}",
            "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,format=yuv420p",
            "-r", "30", "-video_track_timescale", "30000",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", norm
        ], cwd=work_dir, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return norm


# ---------- Word-by-Word Highlighted Captions (Safe Zone) ----------
def format_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h, m, s = int(sec // 3600), int((sec % 3600) // 60), int(sec % 60)
    cs = int((sec - int(sec)) * 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_word_highlight_ass(words: list[tuple[float, float, str]], highlight_color: str, ass_path: str):
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,74,&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,5,3,2,70,70,600,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    chunk_size = 3
    for i in range(0, len(words), chunk_size):
        chunk = words[i:i + chunk_size]
        for active_idx, (w_start, w_end, _) in enumerate(chunk):
            end_t = max(w_end, chunk[active_idx + 1][0]) if active_idx + 1 < len(chunk) else (w_end + 0.08)
            rendered_tokens = []
            for j, (_, _, token) in enumerate(chunk):
                clean = token.upper().replace("{", "").replace("}", "")
                if j == active_idx:
                    rendered_tokens.append(f"{{\\c{highlight_color}&\\fscx112\\fscy112}}{clean}{{\\r}}")
                else:
                    rendered_tokens.append(clean)
            lines.append(
                f"Dialogue: 0,{format_ass_time(w_start)},{format_ass_time(end_t)},Default,,0,0,0,,{' '.join(rendered_tokens)}\n"
            )
    with open(ass_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def assemble_video(norm_files: list[str], vis_durs: list[float], fade_dur: float, total_dur: float,
                   bgm_path: str, final_name: str, work_dir: str):
    n_clips = len(norm_files)
    cmd = ["ffmpeg", "-y"]
    for n in norm_files:
        cmd.extend(["-i", n])
    cmd.extend(["-i", "voice.mp3", "-i", os.path.abspath(bgm_path)])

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

    fade_out_start = max(0.5, total_dur - 1.2)
    filter_parts.append(
        f"[{n_clips}:a]volume=1.0[va];"
        f"[{n_clips + 1}:a]aloop=loop=-1:size=2000000000,atrim=0:{total_dur:.3f},"
        f"volume=0.11,afade=t=in:st=0:d=1.0,afade=t=out:st={fade_out_start:.3f}:d=1.2[ba];"
        f"[va][ba]amix=inputs=2:duration=first:dropout_transition=2,loudnorm[aout]"
    )

    cmd.extend([
        "-filter_complex", ";".join(filter_parts),
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "48000", "-b:a", "192k", "-shortest", final_name
    ])
    subprocess.run(cmd, cwd=work_dir, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ---------- WORKER 3: Groq qwen/qwen3.8-27b Frame-by-Frame Vision QA (Gemini Backup) ----------
def inspect_batch_groq(batch: list[tuple[int, str, bytes]], script: str, channel_name: str) -> BatchQAReport | None:
    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        return None
    content = [{
        "type": "text",
        "text": (
            f"You are Worker 3 (Final YouTube Shorts QA Inspector) for '{channel_name}'.\n"
            f"Script: {script}\n"
            "Inspect ONLY the background image of these frames (max 3 per batch). "
            "IMPORTANT: The bold uppercase 3-word text in the lower-middle is the intentional rolling subtitle overlay (a 3-word fragment, NOT a full sentence and NOT baked-in image text) — IGNORE IT completely.\n"
            "Flag a scene in bad_scene_indices ONLY if the background image is a completely wrong subject/country, badly distorted, or blank/black.\n"
            "Set critical_failure=true ONLY if frames are black, blank, or corrupted; otherwise ALWAYS set critical_failure=false.\n"
            "Return ONLY valid JSON: "
            '{"passed": true/false, "critical_failure": true/false, "bad_scene_indices": [int], "reason": "short summary"}'
        ),
    }]
    for idx, cue, img_bytes in batch:
        b64 = base64.b64encode(img_bytes).decode("utf-8")
        content.append({"type": "text", "text": f"Scene {idx} (expected: {cue}):"})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    try:
        client = Groq(api_key=groq_key)
        resp = client.chat.completions.create(
            model=GROQ_VISION_MODEL,
            messages=[{"role": "user", "content": content}],
            response_format={"type": "json_object"},
            max_tokens=160,
            temperature=0.1,
        )
        return BatchQAReport.model_validate_json(strip_json_fences(resp.choices[0].message.content))
    except Exception as e:
        print(f"  [Groq Vision QA] Failed ({e}), trying Gemini Vision fallback...")
        return None


def inspect_batch_gemini(batch: list[tuple[int, str, bytes]], script: str, channel_name: str) -> BatchQAReport | None:
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        return None
    parts = [
        f"You are Worker 3 (Final YouTube Shorts QA Inspector) for '{channel_name}'.\n"
        f"Script: {script}\n"
        "Inspect ONLY the background image of these frames; IGNORE the bold uppercase 3-word rolling subtitle overlay in the lower-middle.\n"
        "Flag a scene ONLY if the background image is a completely wrong subject/country, badly distorted, or blank/black.\n"
        "Set critical_failure=true ONLY if frames are black, blank, or corrupted; otherwise set critical_failure=false.\n"
        "Return ONLY JSON matching BatchQAReport."
    ]
    for idx, cue, img_bytes in batch:
        parts.append(f"Scene {idx} (expected: {cue}):")
        parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))

    client = genai.Client(api_key=gemini_key)
    for model_id in GEMINI_VISION_MODELS:
        try:
            resp = client.models.generate_content(
                model=model_id,
                contents=parts,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=BatchQAReport,
                    temperature=0.1,
                ),
            )
            return BatchQAReport.model_validate_json(strip_json_fences(resp.text))
        except Exception as e:
            print(f"  [Gemini Vision QA] {model_id} failed: {e}")
    return None


def worker_final_qa(video_path: str, total_dur: float, bp: ScriptBlueprint, channel_name: str) -> BatchQAReport:
    print(f"[Worker 3] Running frame-by-frame Vision QA via Groq {GROQ_VISION_MODEL}...")
    scenes = bp.scenes[:8]
    n_scenes = len(scenes)
    frames_data = []

    for idx in range(n_scenes):
        ts = min(total_dur - 0.3, max(0.5, (idx + 0.5) * (total_dur / n_scenes)))
        frame_path = f"{video_path}_qa_{idx}.jpg"
        subprocess.run([
            "ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", video_path,
            "-frames:v", "1", "-q:v", "4", frame_path
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.isfile(frame_path) and os.path.getsize(frame_path) > 1500:
            with open(frame_path, "rb") as f:
                frames_data.append((idx, scenes[idx].narration_cue, f.read()))

    if not frames_data:
        return BatchQAReport(passed=False, critical_failure=True, bad_scene_indices=[], reason="No frames extracted")

    bad_indices = set()
    critical = False
    reasons = []

    # Process in batches of 3 images (Groq qwen/qwen3.8-27b limit = 3 images/request)
    for start in range(0, len(frames_data), 3):
        batch = frames_data[start:start + 3]
        rep = inspect_batch_groq(batch, bp.narration_script, channel_name)
        if rep is None:
            rep = inspect_batch_gemini(batch, bp.narration_script, channel_name)
        if rep is not None:
            if not rep.passed:
                for bi in rep.bad_scene_indices:
                    if 0 <= bi < n_scenes:
                        bad_indices.add(bi)
            if rep.critical_failure:
                critical = True
            if rep.reason:
                reasons.append(rep.reason)

    passed = (len(bad_indices) == 0) and (not critical)
    summary = " | ".join(reasons) if reasons else "Passed QA"
    print(f"[Worker 3 QA] passed={passed}, bad_scenes={sorted(bad_indices)}, reason={summary}")
    return BatchQAReport(passed=passed, critical_failure=critical, bad_scene_indices=sorted(bad_indices), reason=summary)


# ---------- WORKER 4: Viral Metadata & 25-Language Optimizer ----------
def worker_viral_metadata(channel_key: str, bp: ScriptBlueprint) -> ViralMetadata:
    cfg = CHANNELS[channel_key]
    lang_list = ", ".join(f"{code} ({name})" for code, name in TARGET_LANGUAGES.items())
    prompt = f"""
You are Worker 4 (Viral YouTube Shorts Title, Caption & Localization Strategist) for '{cfg['name']}'.
Based on this finalized Shorts script:
"{bp.narration_script}"

TASKS:
1. Craft an irresistible, high-CTR curiosity-gap title (under 65 chars, ending with #Shorts). No clickbait lies—make it punchy and scroll-stopping.
2. Write a 2-sentence hook description with 3 high-reach hashtags.
3. Write 1 engaging pinned_comment question that sparks replies in the comments.
4. Provide 6 targeted SEO tags.
5. Provide natural, catchy localized titles (under 75 chars, ending with #Shorts) and 1-2 sentence descriptions for ALL 25 language codes: {lang_list}. Never use '<' or '>' characters.

Return ONLY valid JSON matching the schema.
"""
    print("[Worker 4] Generating viral title, description, pinned comment & 25 localizations...")
    return call_free_json_llm(prompt, ViralMetadata, temperature=0.75)


# ---------- Main Render + Auto-Repair Pipeline ----------
async def render_and_verify_video(channel_key: str, bp: ScriptBlueprint) -> str:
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

    words = transcribe_words(voice_path, bp.narration_script)
    build_word_highlight_ass(words, cfg["highlight_color"], os.path.join(work_dir, "captions.ass"))

    bgm_path = get_or_synthesize_bgm(channel_key, total_dur, work_dir)

    scenes = bp.scenes[:8]
    n_clips = len(scenes)
    fade_dur = 0.3

    if n_clips > 3 and total_dur > 9.0:
        hook_durs = [2.2, 2.2, 2.2]
        rem_dur = (total_dur - sum(hook_durs)) / (n_clips - 3)
        vis_durs = hook_durs + [rem_dur] * (n_clips - 3)
    else:
        vis_durs = [total_dur / n_clips] * n_clips

    used_urls = set()
    norm_files = []
    print("[Worker 2] Generating custom visuals (Cloudflare FLUX.1 Schnell)...")
    for idx, scene in enumerate(scenes):
        raw_path, kind, chosen_url = fetch_scene_asset(idx, scene, channel_key, work_dir, used_urls)
        used_urls.add(chosen_url)
        clip_len = vis_durs[idx] + (fade_dur if idx < n_clips - 1 else 0.0)
        norm_files.append(normalize_scene_clip(idx, raw_path, kind, clip_len, work_dir))

    final_name = f"{bp.topic_slug}.mp4"
    final_path = os.path.join(work_dir, final_name)
    assemble_video(norm_files, vis_durs, fade_dur, total_dur, bgm_path, final_name, work_dir)

    qa = worker_final_qa(final_path, total_dur, bp, cfg["name"])
    if not qa.passed and qa.bad_scene_indices:
        print(f"[Auto-Repair] Regenerating flagged scenes: {qa.bad_scene_indices}")
        for bad_idx in qa.bad_scene_indices:
            if 0 <= bad_idx < n_clips:
                raw_path, kind, chosen_url = fetch_scene_asset(
                    bad_idx, scenes[bad_idx], channel_key, work_dir, used_urls, repair_hint=qa.reason
                )
                used_urls.add(chosen_url)
                clip_len = vis_durs[bad_idx] + (fade_dur if bad_idx < n_clips - 1 else 0.0)
                norm_files[bad_idx] = normalize_scene_clip(bad_idx, raw_path, kind, clip_len, work_dir)
        assemble_video(norm_files, vis_durs, fade_dur, total_dur, bgm_path, final_name, work_dir)
        qa = worker_final_qa(final_path, total_dur, bp, cfg["name"])

    if qa.critical_failure:
        raise RuntimeError(f"Aborted upload after QA critical failure: {qa.reason}")

    return final_path


# ---------- Upload ----------
def clean_yt_text(text: str, max_len: int) -> str:
    return text.replace("<", "").replace(">", "").strip()[:max_len]


def upload_to_youtube(channel_key: str, video_path: str, meta: ViralMetadata):
    token_path = CHANNELS[channel_key]["token_path"]
    creds = Credentials.from_authorized_user_file(
        token_path, ["https://www.googleapis.com/auth/youtube.upload"]
    )
    youtube = build("youtube", "v3", credentials=creds)

    localizations = {}
    for entry in meta.localizations:
        code = entry.lang.strip().lower()
        if code in TARGET_LANGUAGES:
            t = clean_yt_text(entry.title, 100)
            d = clean_yt_text(entry.description, 5000)
            if t and d:
                localizations[code] = {"title": t, "description": d}

    body = {
        "snippet": {
            "title": clean_yt_text(meta.title, 100),
            "description": clean_yt_text(meta.description, 5000),
            "tags": meta.tags,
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
    print(f"Suggested Pinned Comment: {meta.pinned_comment}")


if __name__ == "__main__":
    conn = init_db()
    ch = pick_channel(conn)
    bp = worker_script_director(ch, get_past_slugs(conn, ch))
    mp4 = asyncio.run(render_and_verify_video(ch, bp))
    meta = worker_viral_metadata(ch, bp)
    upload_to_youtube(ch, mp4, meta)
    conn.execute(
        "INSERT OR IGNORE INTO uploads (channel, slug, created_at) VALUES (?, ?, ?)",
        (ch, bp.topic_slug, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
