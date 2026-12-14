from __future__ import annotations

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
        "theme": "stone_gold",
        "highlight_color": "&H0000D7FF",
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
        "tts_engine": "kokoro",
        "voice": "am_michael",
        "bgm_mood": "tech",
        "theme": "carbon_cyan",
        "highlight_color": "&H00FFFF00",
        "beat_prosody": {
            "anchor_hook": {"speed": 1.08, "pitch_factor": 1.02},
            "false_assumption": {"speed": 1.02, "pitch_factor": 1.00},
            "pattern_break": {"speed": 0.92, "pitch_factor": 0.97},
            "mechanism": {"speed": 1.01, "pitch_factor": 1.00},
            "worldview_flip": {"speed": 1.04, "pitch_factor": 1.01},
        },
        "niche_prompt": (
            "Real-world engineering, ISRO spaceflight, railways, aviation, materials science, and hardware/software systems. "
            "Focus strictly on counterintuitive physical mechanisms where naive intuition fails and exact engineering saves the system."
        ),
    },
}
