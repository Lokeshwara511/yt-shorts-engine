from __future__ import annotations

from pydantic import BaseModel, Field

from engine import ViralScript
from engine.config import CHANNELS, ENGLISH_MARKET_LOCALES, ENGLISH_ONLY_LOCALIZATIONS
from engine.llm_client import call_structured_llm

LEGACY_25_LOCALES = [
    "en", "hi", "ta", "te", "kn", "ml", "bn", "mr", "gu", "pa",
    "es", "fr", "de", "pt", "ja", "ko", "zh-Hans", "ar", "ru", "id",
    "vi", "th", "tr", "it", "nl",
]


class LocalizedEntry(BaseModel):
    locale: str
    title: str
    description: str


class VideoMetadataPackage(BaseModel):
    title: str
    description: str
    tags: list[str] = Field(default_factory=list)
    pinned_comment: str = ""
    localizations: list[LocalizedEntry] = Field(default_factory=list)


def build_channel_metadata(
    script: ViralScript,
    channel_key: str,
    english_only: Optional[bool] = None,
) -> VideoMetadataPackage:
    cfg = CHANNELS[channel_key]
    use_eng_only = ENGLISH_ONLY_LOCALIZATIONS if english_only is None else english_only
    target_locales = ENGLISH_MARKET_LOCALES if use_eng_only else LEGACY_25_LOCALES

    lang_rule = (
        "CRITICAL LANGUAGE RULE: Write ALL titles, descriptions, tags, pinned_comment, and localizations "
        "STRICTLY IN NATURAL ENGLISH tailored for English-speaking / high-English-proficiency regions "
        f"({', '.join(target_locales)}). Do NOT translate into non-English languages."
        if use_eng_only
        else f"Generate localized English-first entries for locales: {', '.join(target_locales)}."
    )

    prompt = f"""
You are a YouTube Shorts metadata specialist for '{cfg['name']}' ({cfg['niche_prompt']}).
Topic: {script.topic_title} ({script.topic_slug})
Core Paradox: {script.paradox_summary}
Narration: {script.full_display_text}

{lang_rule}

Rules:
- title: Punchy, curiosity-driven English Shorts title under 75 characters (include #Shorts).
- description: 2-3 concise English sentences summarizing the mechanism + 3-5 relevant English hashtags.
- tags: 8-12 concise English keywords/tags.
- pinned_comment: 1 sharp follow-up question that sparks debate in English.
- localizations: Provide an entry for each locale in {target_locales}.
"""
    meta = call_structured_llm(prompt, VideoMetadataPackage, temperature=0.55)
    meta.title = meta.title[:95].strip()
    if use_eng_only:
        allowed = set(ENGLISH_MARKET_LOCALES)
        meta.localizations = [loc for loc in meta.localizations if loc.locale in allowed]
    return meta
