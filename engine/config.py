from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

GEMINI_FREE_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]

GROQ_JSON_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

GROQ_WHISPER_MODEL = "whisper-large-v3-turbo"
GROQ_VISION_MODEL = "qwen/qwen3.8-27b"

ENGLISH_ONLY_LOCALIZATIONS = True
ENGLISH_MARKET_LOCALES = ["en", "en-IN", "en-US", "en-GB", "en-CA", "en-AU"]

VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
VIDEO_FPS = 30
SAFE_ZONE = {
    "x_min": 48,
    "x_max": 888,
    "y_min": 288,
    "y_max": 1248,
}
CAPTION_SAFE_ZONE = {
    "center_x": 468,
    "x_min": 48,
    "x_max": 888,
    "y_min": 900,
    "y_max": 1248,
    "max_words": 4,
}
PRE_TWIST_MUTE_SEC = 0.4

HOOK_STYLES = ("paradox", "rule_of_three", "failure_first", "myth_vs_physics")

CHANNEL_BRAND_TOKENS = {
    "bharat": {
        "primary": "#10182B",
        "accent": "#E07A1F",
        "surface": "#171D28",
        "text": "#F6F2E9",
        "verified": "#22C55E",
        "alert": "#EF4444",
        "fonts": {
            "display": "Oswald",
            "body": "Inter",
            "caption": "Montserrat",
        },
        "voice": "en-US-GuyNeural",
    },
    "engineered": {
        "primary": "#0B1220",
        "accent": "#00C2FF",
        "surface": "#0E1726",
        "text": "#F1F5F9",
        "amber": "#F59E0B",
        "alert": "#EF4444",
        "fonts": {
            "display": "Space Grotesk",
            "body": "Inter",
            "mono": "JetBrains Mono",
        },
        "voice": "am_michael",
    },
}

CHANNEL_HASHTAGS = {
    "bharat": ["#BharatUnfolded", "#AncientEngineering", "#IndianArchitecture"],
    "engineered": ["#EngineeredTruth", "#MechanicalEngineering", "#Physics"],
}

BGM_TRACK_POOLS = {
    "bharat": [
        "assets/bgm_ancient_01.mp3",
        "assets/bgm_ancient_02.mp3",
        "assets/bgm_ancient_03.mp3",
        "assets/bgm_ancient.mp3",
    ],
    "engineered": [
        "assets/bgm_tech_01.mp3",
        "assets/bgm_tech_02.mp3",
        "assets/bgm_tech_03.mp3",
        "assets/bgm_tech.mp3",
    ],
}


def pick_bgm_track(
    channel: str,
    db_path: str | Path = "history.db",
    pool: Optional[list[str]] = None,
) -> Optional[str]:
    """Pick a BGM track for `channel`, avoiding tracks played in the last 2 runs.

    Falls back gracefully if fewer tracks exist on disk or if `history.db` is missing
    or lacks the `bgm_track` column. Returns `None` when no track files exist on disk.
    """
    candidates = list(pool if pool is not None else BGM_TRACK_POOLS.get(channel, []))
    if not candidates:
        return None

    existing = [track for track in candidates if Path(track).exists()]
    if not existing:
        return None

    recent: list[str] = []
    db_file = Path(db_path)
    if db_file.exists():
        conn = sqlite3.connect(str(db_file))
        try:
            tables = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if "uploads" in tables:
                cols = {
                    row[1]
                    for row in conn.execute("PRAGMA table_info(uploads)").fetchall()
                }
                if "bgm_track" in cols:
                    rows = conn.execute(
                        "SELECT bgm_track FROM uploads "
                        "WHERE channel = ? AND bgm_track IS NOT NULL AND bgm_track != '' "
                        "ORDER BY id DESC LIMIT 2",
                        (channel,),
                    ).fetchall()
                    recent = [str(r[0]) for r in rows]
        finally:
            conn.close()

    recent_set = set(recent)
    fresh = [track for track in existing if track not in recent_set]
    if fresh:
        return fresh[0]

    # Fewer than 3 tracks exist on disk: avoid the most recent run if possible.
    if recent and len(existing) > 1:
        for track in existing:
            if track != recent[0]:
                return track

    return existing[0]


BANNED_FILLER_PHRASES = [
    "catalyzes",
    "furthermore",
    "remarkably",
    "testament",
    "fascinating",
    "legacy",
    "marvel",
    "engineered to",
    "delve",
    "intricate",
    "tapestry",
    "unsung",
    "in conclusion",
]

BANNED_INTRO_OUTRO_PHRASES = [
    "did you know",
    "have you ever",
    "welcome back",
    "in this video",
    "subscribe",
    "hit the like",
    "comment below",
    "to summarize",
    "in summary",
    "baffles scientists",
    "nobody knows how",
]

BANNED_REGEX_PATTERNS = [
    (r"\bstanding\s+[\d,\.]+\s*(?:meters?|metres?|feet|ft)\b", "standing X meters"),
]

HUMAN_SCALE_ANALOGY_PATTERNS = [
    r"\b(?:thinner|thicker|heavier|lighter|hotter|colder|faster|slower|stronger|wider|taller|smaller|larger|deeper|sharper|louder|quieter)\s+than\b",
    r"\b\d+(?:\.\d+)?\s*(?:x|times)\s+(?:its|the|a|an|hotter|stronger|heavier|faster|wider|thicker|more|higher|longer)\b",
    r"\b(?:human hair|melting point|boiling point|jumbo jet|school bus|cargo ship|football field|credit card|sheet of paper|fingernail|car|truck|elephant|blue whale|skyscraper|bullet|sound barrier|matchstick|kitchen oven)\b",
    r"\bas\s+(?:thin|thick|hot|cold|heavy|light|fast|strong|wide|tall|loud|sharp|hard)\s+as\b",
    r"\blike\s+(?:a|an)\s+[a-z]+\b",
]

MEASUREMENT_PATTERN = (
    r"(?<![A-Za-z0-9_])\d[\d,\.]*\s*"
    r"(?:%|percent|°\s?[cf]|degrees?|celsius|fahrenheit|kelvin|mm|cm|m|km|"
    r"meters?|metres?|microns?|nanometers?|nm|tons?|tonnes?|kg|grams?|g|"
    r"years?|centuries|seconds?|ms|bar|psi|kpa|mpa|gpa|kn|mw|kw|hz|khz|mach|db|x|times|lbs?|pounds?|feet|ft|inches?)"
    r"(?![A-Za-z0-9_])"
)

PHONETIC_MAP_BHARAT = {
    "Thanjavur": "Thahn-jah-voor",
    "Tanjore": "Tahn-jor",
    "Brihadisvara": "Bree-hah-deesh-wah-rah",
    "Brihadeeswarar": "Bree-hah-deesh-wah-rar",
    "Lepakshi": "Leh-pahk-shee",
    "Kailasa": "Kye-lah-sah",
    "Ellora": "Eh-loh-rah",
    "Ajanta": "Ah-jahn-tah",
    "Chola": "Choh-lah",
    "Pallava": "Pahl-lah-vah",
    "Hoysala": "Hoy-sah-lah",
    "Vijayanagara": "Vee-jah-yah-nah-gah-rah",
    "Hampi": "Hahm-pee",
    "Qutb": "Koo-toob",
    "Mehrauli": "Meh-row-lee",
    "Wootz": "Woots",
    "Rani ki Vav": "Rah-nee kee Vahv",
    "Konark": "Koh-nark",
    "Modhera": "Moh-deh-rah",
    "Patan": "Pah-tahn",
    "Kallanai": "Kahl-lah-nye",
    "Cauvery": "Kah-veh-ree",
    "Kaveri": "Kah-veh-ree",
    "Sushruta": "Soosh-roo-tah",
    "Aryabhata": "Ahr-yah-bah-tah",
    "Jantar Mantar": "Jahn-tar Mahn-tar",
    "Gol Gumbaz": "Gohl Goom-bahz",
    "Mahabalipuram": "Mah-hah-bah-lee-poo-rahm",
    "Shikhara": "Shee-kah-rah",
    "Vimana": "Vee-mah-nah",
    "Gopuram": "Goh-poo-rahm",
    "Mandapa": "Mahn-dah-pah",
    "Baoli": "Bow-lee",
    "Chand Baori": "Chahnd Bow-ree",
    "Abhaneri": "Ahb-hah-neh-ree",
    "Sringeri": "Shreen-geh-ree",
    "Kumbhalgarh": "Koom-bahl-gahr",
    "Chittorgarh": "Chit-tor-gahr",
    "Panchaloha": "Pahn-chah-loh-hah",
    "Nataraja": "Nah-tah-rah-jah",
}

CHANNELS = {
    "bharat": {
        "name": "Bharat Unfolded",
        "token_path": "tokens/token_bharat.json",
        "tts_engine": "edge",
        "voice": "en-US-GuyNeural",
        "bgm_mood": "ancient",
        "bgm_pool": BGM_TRACK_POOLS["bharat"],
        "theme": "stone_gold",
        "highlight_color": "&H0000D7FF",
        "brand": CHANNEL_BRAND_TOKENS["bharat"],
        "hashtags": CHANNEL_HASHTAGS["bharat"],
        "beat_prosody": {
            "anchor_hook": {"rate": "+6%", "pitch": "+2Hz"},
            "false_assumption": {"rate": "+1%", "pitch": "+0Hz"},
            "pattern_break": {"rate": "-6%", "pitch": "-3Hz"},
            "mechanism": {"rate": "+0%", "pitch": "+0Hz"},
            "worldview_flip": {"rate": "+3%", "pitch": "+1Hz"},
        },
        "niche_prompt": (
            "Ancient Indian architecture, temple engineering, water systems, metallurgy, and classical science. "
            "Focus strictly on counterintuitive physical mechanisms with concrete measurements and real surviving sites."
        ),
    },
    "engineered": {
        "name": "Engineered Truth",
        "token_path": "tokens/token_engineered.json",
        "tts_engine": "chatterbox_mlx",
        "voice": "am_michael",
        "voice_ref_path": "voiceovers/my_voice_ref.wav",
        "chatterbox_model": "mlx-community/chatterbox-fp16",
        "bgm_mood": "tech",
        "bgm_pool": BGM_TRACK_POOLS["engineered"],
        "theme": "carbon_cyan",
        "highlight_color": "&H00FFFF00",
        "brand": CHANNEL_BRAND_TOKENS["engineered"],
        "hashtags": CHANNEL_HASHTAGS["engineered"],
        "beat_prosody": {
            "anchor_hook": {"speed": 1.08, "pitch_factor": 1.02, "exaggeration": 0.62, "cfg_weight": 0.62},
            "false_assumption": {"speed": 1.02, "pitch_factor": 1.00, "exaggeration": 0.45, "cfg_weight": 0.68},
            "pattern_break": {"speed": 0.92, "pitch_factor": 0.97, "exaggeration": 0.38, "cfg_weight": 0.58},
            "mechanism": {"speed": 1.01, "pitch_factor": 1.00, "exaggeration": 0.52, "cfg_weight": 0.65},
            "worldview_flip": {"speed": 1.04, "pitch_factor": 1.01, "exaggeration": 0.60, "cfg_weight": 0.64},
        },
        "niche_prompt": (
            "Real-world engineering, ISRO spaceflight, railways, aviation, materials science, and hardware/software systems. "
            "Focus strictly on counterintuitive physical mechanisms where naive intuition fails and exact engineering saves the system."
        ),
    },
}
