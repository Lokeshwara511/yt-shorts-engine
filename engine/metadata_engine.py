from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel, Field

from engine import ViralScript
from engine.config import (
    CHANNELS,
    CHANNEL_HASHTAGS,
    ENGLISH_MARKET_LOCALES,
    ENGLISH_ONLY_LOCALIZATIONS,
)
from engine.llm_client import call_structured_llm

LEGACY_25_LOCALES = [
    "en", "hi", "ta", "te", "kn", "ml", "bn", "mr", "gu", "pa",
    "es", "fr", "de", "pt", "ja", "ko", "zh-Hans", "ar", "ru", "id",
    "vi", "th", "tr", "it", "nl",
]

MAX_SEO_TITLE_LEN = 70
_CLICKBAIT_TOKENS = re.compile(
    r"(?:\b(?:you won'?t believe|mind[- ]?blowing|insane|shocking|secret they hide|gone wrong)\b|[!?]{2,})",
    flags=re.IGNORECASE,
)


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


def format_seo_title(raw_title: str, max_len: int = MAX_SEO_TITLE_LEN) -> str:
    """Return a concise, non-clickbait title trimmed cleanly to <= max_len chars."""
    title = re.sub(r"\s*#shorts\b", "", raw_title or "", flags=re.IGNORECASE)
    title = _CLICKBAIT_TOKENS.sub("", title)
    title = re.sub(r"\s+", " ", title).strip(" -:|.,!?")
    if len(title) <= max_len:
        return title

    trimmed = title[:max_len].rsplit(" ", 1)[0].strip(" -:|.,!?")
    return trimmed if trimmed else title[:max_len].strip()


def _extract_factual_summary(text: str, max_sentences: int = 2) -> str:
    cleaned = re.sub(r"#\w+", "", text or "")
    cleaned = re.sub(r"\bSource\s*:.*$", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", cleaned)
    sentences = [s.replace("<DOT>", ".").strip() for s in re.split(r"(?<=[.!?])\s+", protected) if s.strip()]
    picked = sentences[:max_sentences]
    out = " ".join(picked).strip()
    if out and out[-1] not in ".!?":
        out += "."
    return out


def _normalize_hashtags(channel_key: str, extra_hashtags: Optional[list[str]] = None) -> list[str]:
    base = list(CHANNEL_HASHTAGS.get(channel_key, []))
    seen = {h.lower() for h in base}
    tags = list(base)
    for raw in extra_hashtags or []:
        tok = raw.strip()
        if not tok:
            continue
        if not tok.startswith("#"):
            tok = "#" + re.sub(r"[^A-Za-z0-9]", "", tok)
        if len(tok) <= 1 or tok.lower() == "#shorts":
            continue
        if tok.lower() not in seen:
            seen.add(tok.lower())
            tags.append(tok)
        if len(tags) >= 5:
            break
    return tags[:5]


def format_seo_description(
    summary: str,
    source_note: str,
    channel_key: str,
    extra_hashtags: Optional[list[str]] = None,
) -> str:
    """Build clean description: (a) 1-2 factual sentences, (b) source_note, (c) 3-5 niche hashtags."""
    summary_text = _extract_factual_summary(summary, max_sentences=2)
    hashtags = _normalize_hashtags(channel_key, extra_hashtags=extra_hashtags)
    parts: list[str] = []
    if summary_text:
        parts.append(summary_text)
    clean_source = (source_note or "").strip()
    if clean_source:
        prefix = "" if clean_source.lower().startswith("source:") else "Source: "
        parts.append(f"{prefix}{clean_source}")
    if hashtags:
        parts.append(" ".join(hashtags))
    return "\n\n".join(parts)


def build_fallback_metadata(
    script: ViralScript,
    channel_key: str,
    english_only: Optional[bool] = None,
) -> VideoMetadataPackage:
    """Deterministic offline English-only metadata package (no API key required)."""
    use_eng_only = ENGLISH_ONLY_LOCALIZATIONS if english_only is None else english_only
    target_locales = ENGLISH_MARKET_LOCALES if use_eng_only else LEGACY_25_LOCALES
    title = format_seo_title(script.topic_title, max_len=MAX_SEO_TITLE_LEN)
    description = format_seo_description(
        summary=script.paradox_summary,
        source_note=script.source_note,
        channel_key=channel_key,
    )
    tags = [h.lstrip("#") for h in CHANNEL_HASHTAGS.get(channel_key, [])]
    slug_words = [w for w in script.topic_slug.split("-") if len(w) > 2]
    for w in slug_words:
        if w.lower() not in {t.lower() for t in tags}:
            tags.append(w)
    return VideoMetadataPackage(
        title=title,
        description=description,
        tags=tags[:12],
        pinned_comment="Which design trade-off surprised you most here?",
        localizations=[
            LocalizedEntry(locale=loc, title=title, description=description)
            for loc in target_locales
        ],
    )


def build_channel_metadata(
    script: ViralScript,
    channel_key: str,
    english_only: Optional[bool] = None,
    fallback_on_missing_key: bool = False,
) -> VideoMetadataPackage:
    cfg = CHANNELS[channel_key]
    use_eng_only = ENGLISH_ONLY_LOCALIZATIONS if english_only is None else english_only
    target_locales = ENGLISH_MARKET_LOCALES if use_eng_only else LEGACY_25_LOCALES
    required_tags = " ".join(CHANNEL_HASHTAGS.get(channel_key, []))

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
Source Note: {script.source_note}
Narration: {script.full_display_text}

{lang_rule}

Rules:
- title: Concise, non-clickbait engineering/history hook, strictly <= 70 characters.
- description:
  (a) 1-2 factual sentences summarizing the real physical mechanism,
  (b) Source: {script.source_note or 'Include verifiable reference'},
  (c) strictly 3-5 niche hashtags including: {required_tags}.
- tags: 8-12 concise English keywords/tags.
- pinned_comment: 1 sharp follow-up question that sparks informed engineering/history discussion.
- localizations: Provide an entry for each locale in {target_locales}.
"""
    try:
        meta = call_structured_llm(prompt, VideoMetadataPackage, temperature=0.55)
    except KeyError:
        if fallback_on_missing_key:
            return build_fallback_metadata(script, channel_key, english_only=use_eng_only)
        raise

    meta.title = format_seo_title(meta.title, max_len=MAX_SEO_TITLE_LEN)
    extra_tags = re.findall(r"#[A-Za-z0-9_]+", meta.description)
    meta.description = format_seo_description(
        summary=meta.description or script.paradox_summary,
        source_note=script.source_note,
        channel_key=channel_key,
        extra_hashtags=extra_tags,
    )
    if use_eng_only:
        allowed = set(ENGLISH_MARKET_LOCALES)
        meta.localizations = [
            LocalizedEntry(
                locale=loc.locale,
                title=format_seo_title(loc.title, max_len=MAX_SEO_TITLE_LEN),
                description=format_seo_description(
                    summary=loc.description or script.paradox_summary,
                    source_note=script.source_note,
                    channel_key=channel_key,
                    extra_hashtags=re.findall(r"#[A-Za-z0-9_]+", loc.description),
                ),
            )
            for loc in meta.localizations
            if loc.locale in allowed
        ]
    return meta

