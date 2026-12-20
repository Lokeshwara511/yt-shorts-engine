from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional

from pydantic import ValidationError

from engine import (
    FIVE_BEAT_ORDER,
    FIVE_BEAT_TO_LEGACY_MAP,
    FiveBeatScript,
    TopicCandidate,
    TopicSelection,
    ViralScript,
)
from engine.config import (
    BANNED_FILLER_PHRASES,
    BANNED_INTRO_OUTRO_PHRASES,
    BANNED_REGEX_PATTERNS,
    CHANNELS,
    HOOK_STYLES,
    HUMAN_SCALE_ANALOGY_PATTERNS,
    MEASUREMENT_PATTERN,
)
from engine.llm_client import call_structured_llm

HOOK_STYLE_GUIDANCE = {
    "paradox": "Open with a sharp physical contradiction between everyday expectation and the real surviving result.",
    "rule_of_three": "Open with three ultra-short punchy facts or constraints stacked in one rhythmic hook line.",
    "failure_first": "Open with the exact moment a naive modern design fails, breaks, or melts under load.",
    "myth_vs_physics": "Open by naming the popular myth in one crisp clause and colliding it with hard physical reality.",
}


def _split_sentences(text: str) -> list[str]:
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", text.strip())
    protected = re.sub(r"\b(Dr|Mr|Ms|St|vs|U\.S|U\.K)\.", r"\1<DOT>", protected, flags=re.IGNORECASE)
    parts = re.split(r"[.!?]+", protected)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def _word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", text))


def select_next_hook_style(channel_key: str, db_path: str | Path = "history.db") -> str:
    """Rotate hook_style across HOOK_STYLES, avoiding the last 3 rows for `channel_key`."""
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
                if "hook_style" in cols:
                    rows = conn.execute(
                        "SELECT hook_style FROM uploads "
                        "WHERE channel = ? AND hook_style IS NOT NULL AND hook_style != '' "
                        "ORDER BY id DESC LIMIT 3",
                        (channel_key,),
                    ).fetchall()
                    recent = [str(r[0]).strip().lower() for r in rows]
        finally:
            conn.close()

    recent_set = set(recent)
    for style in HOOK_STYLES:
        if style not in recent_set:
            return style

    for style in reversed(recent):
        if style in HOOK_STYLES:
            return style
    return HOOK_STYLES[0]


def topic_candidate_from_queue_entry(entry: dict[str, Any]) -> TopicCandidate:
    """Build a TopicCandidate from a topics.json entry ({slug, title, angle})."""
    slug = str(entry["slug"]).strip()
    title = str(entry["title"]).strip()
    angle = str(entry["angle"]).strip()
    return TopicCandidate(
        topic_slug=slug,
        title=title,
        paradox_hook=title,
        physical_mechanism=angle,
        visual_contrast_score=9,
        paradox_score=9,
        is_passive_encyclopedia=False,
    )


def validate_five_beat_payload(
    payload: FiveBeatScript | dict[str, Any] | str,
) -> tuple[Optional[FiveBeatScript], list[str]]:
    """Validate raw JSON/dict/model against the strict 5-beat schema.

    Returns (validated_model, error_messages).
    """
    errors: list[str] = []
    if isinstance(payload, FiveBeatScript):
        model = payload
    else:
        try:
            if isinstance(payload, str):
                model = FiveBeatScript.model_validate_json(payload)
            else:
                model = FiveBeatScript.model_validate(payload)
        except ValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(p) for p in err.get("loc", ()))
                msg = err.get("msg", "invalid value")
                errors.append(f"Schema error at '{loc}': {msg}")
            return None, errors
        except json.JSONDecodeError as exc:
            return None, [f"Invalid JSON payload: {exc.msg}"]

    if model.hook_style not in HOOK_STYLES:
        errors.append(f"Missing or invalid hook_style '{model.hook_style}'. Must be one of {list(HOOK_STYLES)}.")
    if len(model.source_note.strip()) < 10:
        errors.append("Missing or too-short 'source_note' (provide 1-2 verifiable references).")
    if not model.closing_loop_line.strip():
        errors.append("Missing 'closing_loop_line' connecting smoothly back to the opening hook.")
    if len(model.beats) != 5:
        errors.append(f"Expected strictly 5 beats {list(FIVE_BEAT_ORDER)}; got {len(model.beats)}.")
    else:
        actual_order = tuple(b.arc_beat for b in model.beats)
        if actual_order != FIVE_BEAT_ORDER:
            errors.append(
                f"5-beat order must be strictly {list(FIVE_BEAT_ORDER)}; got {list(actual_order)}."
            )
        for idx, b in enumerate(model.beats):
            if not b.display_text.strip():
                errors.append(f"Beat {idx} ({b.arc_beat}) has empty display_text.")

    if errors:
        return None, errors
    return model, []


def score_and_select_topic(channel_key: str, past_slugs: list[str]) -> TopicCandidate:
    cfg = CHANNELS[channel_key]
    past_set = {s.lower().strip() for s in past_slugs}

    prompt = f"""
You are a YouTube Shorts retention strategist for '{cfg['name']}'.
Niche: {cfg['niche_prompt']}
Already covered slugs (NEVER repeat these or close variations): {sorted(past_set)}

Propose 3 candidate topics and score each harshly from 1 to 10.
REJECT passive encyclopedia topics (like "History of Temple X" or "Overview of Rocket Y").
ACCEPT ONLY topics framed around a sharp, counterintuitive physical paradox with strong visual contrast
(e.g., everyday modern failure vs. surprising real-world physics/engineering proof).

Return JSON matching TopicSelection with:
- candidates: 3 candidates with topic_slug (kebab-case), title, paradox_hook, physical_mechanism,
  visual_contrast_score (1-10), paradox_score (1-10), is_passive_encyclopedia (bool)
- selected_index: 0, 1, or 2 for the strongest non-encyclopedia candidate
- rejection_notes: 1 sentence explaining why the others scored lower
"""

    best_candidate: TopicCandidate | None = None
    for attempt in range(2):
        selection = call_structured_llm(prompt, TopicSelection, temperature=0.8)
        valid = [
            c
            for c in selection.candidates
            if not c.is_passive_encyclopedia
            and c.topic_slug.lower().strip() not in past_set
            and c.paradox_score >= 7
            and c.visual_contrast_score >= 7
        ]
        if valid:
            valid.sort(key=lambda c: (c.paradox_score + c.visual_contrast_score), reverse=True)
            chosen = valid[0]
            print(
                f"[Topic Gate] Selected '{chosen.topic_slug}' "
                f"(paradox={chosen.paradox_score}/10, visual={chosen.visual_contrast_score}/10)"
            )
            return chosen
        if selection.candidates:
            best_candidate = max(
                selection.candidates,
                key=lambda c: (0 if c.is_passive_encyclopedia else 5) + c.paradox_score + c.visual_contrast_score,
            )
        print(f"[Topic Gate] Attempt {attempt + 1} failed paradox threshold; retrying...")
        prompt += "\nPrevious candidates were too passive or scored below 7. Pick sharper physical paradoxes."

    assert best_candidate is not None
    return best_candidate


def _is_five_beat_script(script: ViralScript) -> bool:
    return bool(
        script.hook_style is not None
        or script.source_note.strip()
        or script.closing_loop_line.strip()
        or any(b.arc_beat is not None for b in script.beats)
    )


def lint_viral_script(script: ViralScript) -> list[str]:
    errors: list[str] = []
    beats = script.beats
    five_beat_mode = _is_five_beat_script(script)

    if five_beat_mode:
        if len(beats) != 5:
            errors.append(f"5-beat arc requires strictly 5 beats; got {len(beats)}.")
            return errors

        expected_legacy = [FIVE_BEAT_TO_LEGACY_MAP[k] for k in FIVE_BEAT_ORDER]
        actual_legacy = [b.beat_type for b in beats]
        if actual_legacy != expected_legacy:
            errors.append(
                f"5-beat mapped beat_type order must be {expected_legacy}; got {actual_legacy}."
            )

        if any(b.arc_beat is not None for b in beats):
            actual_arc = tuple(b.arc_beat for b in beats)
            if actual_arc != FIVE_BEAT_ORDER:
                errors.append(
                    f"5-beat arc_beat order must be {list(FIVE_BEAT_ORDER)}; got {list(actual_arc)}."
                )

        if script.hook_style not in HOOK_STYLES:
            errors.append(f"Missing or invalid hook_style '{script.hook_style}'. Must be one of {list(HOOK_STYLES)}.")
        if len(script.source_note.strip()) < 10:
            errors.append("Missing or too-short 'source_note' (require 1-2 verifiable references).")
        if not script.closing_loop_line.strip():
            errors.append("Missing 'closing_loop_line' connecting smoothly back to the opening hook.")

        pb = beats[2]
        if not pb.bgm_mute_drop:
            errors.append("'escalation_2' (pattern_break) beat must set bgm_mute_drop=true.")

        # Require concrete numbers/mechanics in each escalation beat (beats 1, 2, 3).
        for esc_idx in (1, 2, 3):
            esc_beat = beats[esc_idx]
            label = esc_beat.arc_beat or f"escalation_{esc_idx}"
            if not re.search(r"\d", esc_beat.display_text):
                errors.append(
                    f"Beat {esc_idx} ({label}) must include a concrete number or quantitative mechanic."
                )

        if not any(b.graphic_data is not None for b in beats[1:4]):
            errors.append("At least one escalation beat (especially escalation_3) must include graphic_data.")
    else:
        if len(beats) < 5 or len(beats) > 6:
            errors.append(f"Expected 5 or 6 beats (hook, myth, break, 2-3 mechanism, flip); got {len(beats)}.")
            return errors

        if beats[0].beat_type != "anchor_hook":
            errors.append("Beat 0 must be 'anchor_hook'.")
        if beats[1].beat_type != "false_assumption":
            errors.append("Beat 1 must be 'false_assumption'.")
        if beats[2].beat_type != "pattern_break":
            errors.append("Beat 2 must be 'pattern_break'.")
        if beats[-1].beat_type != "worldview_flip":
            errors.append("Final beat must be 'worldview_flip'.")

        pattern_breaks = [b for b in beats if b.beat_type == "pattern_break"]
        if len(pattern_breaks) != 1:
            errors.append(f"Must contain exactly 1 'pattern_break' beat; found {len(pattern_breaks)}.")
        else:
            pb = pattern_breaks[0]
            pb_words = _word_count(pb.display_text)
            if not (1 <= pb_words <= 3):
                errors.append(f"'pattern_break' must be 1-3 blunt words; got {pb_words} ('{pb.display_text}').")
            if not pb.bgm_mute_drop:
                errors.append("'pattern_break' beat must set bgm_mute_drop=true.")

        mech_beats = [b for b in beats if b.beat_type == "mechanism"]
        if not (2 <= len(mech_beats) <= 3):
            errors.append(f"Must contain 2-3 'mechanism' beats; found {len(mech_beats)}.")
        if not any(b.graphic_data is not None for b in mech_beats):
            errors.append("At least one 'mechanism' beat must include structured graphic_data for motion graphics.")

    hook_wc = _word_count(beats[0].display_text)
    if hook_wc > 14:
        errors.append(f"'anchor_hook' exceeds 14 words ({hook_wc} words).")
    if not script.split_left_label.strip() or not script.split_right_label.strip():
        errors.append("Both split_left_label and split_right_label are required for Frame-1 split screen.")

    full_text = script.full_display_text
    total_words = _word_count(full_text)
    if five_beat_mode:
        if not (120 <= total_words <= 145):
            errors.append(f"5-beat script word count must be 120-145 words (~45-52s); got {total_words} words.")
    else:
        if not (85 <= total_words <= 110):
            errors.append(f"Total word count must be strictly 85-110 words (32-40s); got {total_words} words.")

    all_sentences: list[str] = []
    for idx, beat in enumerate(beats):
        for sent in _split_sentences(beat.display_text):
            swc = _word_count(sent)
            all_sentences.append(sent)
            if swc > 14:
                errors.append(f"Beat {idx} ({beat.beat_type}) has a {swc}-word sentence (max 14): '{sent}'")

    if all_sentences:
        avg_len = sum(_word_count(s) for s in all_sentences) / len(all_sentences)
        if avg_len > 11.5:
            errors.append(f"Average sentence length is {avg_len:.1f} words (target 7-10 words, hard max 11.5).")

    lower_text = full_text.lower()
    for phrase in BANNED_FILLER_PHRASES + BANNED_INTRO_OUTRO_PHRASES:
        if re.search(rf"\b{re.escape(phrase)}\b", lower_text):
            errors.append(f"Contains banned textbook/AI filler phrase: '{phrase}'.")

    for pattern, label in BANNED_REGEX_PATTERNS:
        if re.search(pattern, lower_text):
            errors.append(f"Matches banned phrasing pattern: '{label}'.")

    if not re.search(MEASUREMENT_PATTERN, lower_text, flags=re.IGNORECASE):
        errors.append("Missing a concrete physical measurement with units (e.g., 1,085°C, 1,600 years, 40 microns).")

    if not any(re.search(pat, lower_text, flags=re.IGNORECASE) for pat in HUMAN_SCALE_ANALOGY_PATTERNS):
        errors.append(
            "Missing an everyday human-scale comparison for a technical number "
            "(e.g., 'thinner than a human hair', '3x its melting point', 'heavier than a truck')."
        )

    flux_count = sum(1 for b in beats if b.visual_layer == "flux_ai")
    if flux_count > 3:
        errors.append(f"Too many FLUX scenes requested ({flux_count}); hard cap is 3 per Short.")

    return errors


def generate_viral_script(
    channel_key: str,
    past_slugs: list[str],
    max_attempts: int = 4,
    topic_override: TopicCandidate | dict[str, Any] | None = None,
    db_path: str | Path = "history.db",
    hook_style_override: Optional[str] = None,
) -> ViralScript:
    cfg = CHANNELS[channel_key]

    if topic_override is None:
        topic = score_and_select_topic(channel_key, past_slugs)
    elif isinstance(topic_override, TopicCandidate):
        topic = topic_override
    else:
        topic = topic_candidate_from_queue_entry(topic_override)

    selected_hook_style = (
        hook_style_override
        if hook_style_override in HOOK_STYLES
        else select_next_hook_style(channel_key, db_path=db_path)
    )
    hook_instruction = HOOK_STYLE_GUIDANCE[selected_hook_style]

    base_prompt = f"""
You are a senior YouTube Shorts retention writer for '{cfg['name']}'.
Write a punchy spoken 5-beat script for this verified physical paradox:
- topic_slug: {topic.topic_slug}
- topic_title: {topic.title}
- paradox_hook: {topic.paradox_hook}
- core_mechanism: {topic.physical_mechanism}
- required hook_style: {selected_hook_style} ({hook_instruction})

STRICT 5-BEAT STRUCTURE (Total spoken length across ALL 5 beats: 120 to 145 words, ~45-52 seconds):
Zero greetings. Zero summary outros. Zero "subscribe" or CTA lines.

EXACT BEAT ORDER (strictly 5 beats):
1. paradox_hook (MAX 14 words, visual_layer="motion_graphic"):
   Use hook_style='{selected_hook_style}'.
   Fill split_left_label, split_right_label (short punchy caps like "10 YEARS" vs "1,600 YEARS"),
   and split_left_query / split_right_query for real Wikimedia/NASA photos.
2. escalation_1 (visual_layer="real_media"):
   State the false assumption / first physical constraint WITH at least one concrete number.
3. escalation_2 (visual_layer="real_media", bgm_mute_drop=true):
   Break the naive expectation sharply WITH a concrete number or measured physical fact.
4. escalation_3 (visual_layer="motion_graphic"):
   Explain the core physical mechanism using vivid physical verbs and concrete measurements paired
   with an everyday human-scale comparison (e.g., "thinner than a human hair", "3x its melting point").
   Populate graphic_data with real numeric comparison values.
5. mechanism_twist (visual_layer="real_media"):
   Deliver the counterintuitive payoff and END with closing_loop_line so the last sentence loops
   smoothly back into word 1 of paradox_hook. Set closing_loop_line equal to that final sentence.

REQUIRED TOP-LEVEL METADATA:
- hook_style: strictly "{selected_hook_style}"
- source_note: 1-2 verifiable real-world references (paper, museum/ASI report, NASA/IEEE spec, textbook)
- closing_loop_line: exact final sentence that bridges smoothly back to paradox_hook

SPOKEN-EAR RHYTHM RULES (ENFORCED BY STRICT PYTHON LINTER):
- EVERY single sentence MUST be 14 words or fewer. Aim for 7-10 words average.
- Use contractions and spoken rhythm. Never sound like Wikipedia.
- STRICTLY BANNED WORDS/PHRASES:
  catalyzes, furthermore, remarkably, testament, fascinating, legacy, marvel, engineered to,
  standing X meters, delve, intricate, tapestry, unsung, in conclusion, did you know,
  have you ever, baffles scientists, nobody knows how, subscribe.

Return ONLY valid JSON matching FiveBeatScript.
"""

    prompt = base_prompt
    best_script: ViralScript | None = None
    best_error_count = 999

    for attempt in range(1, max_attempts + 1):
        print(
            f"[Script Engine] Generating 5-beat '{topic.topic_slug}' "
            f"(hook_style={selected_hook_style}, attempt {attempt}/{max_attempts})..."
        )
        try:
            raw_five_beat = call_structured_llm(prompt, FiveBeatScript, temperature=0.7 if attempt == 1 else 0.55)
        except KeyError:
            raise
        except Exception as exc:
            err_msg = f"Schema validation failed on attempt {attempt}: {exc}"
            print(f"[Script Engine] {err_msg}")
            prompt = (
                f"{base_prompt}\n\n"
                f"YOUR PREVIOUS OUTPUT FAILED SCHEMA VALIDATION. FIX THIS ERROR:\n- {err_msg}"
            )
            continue

        validated, schema_errors = validate_five_beat_payload(raw_five_beat)
        if schema_errors or validated is None:
            print(f"[Script Engine] 5-beat schema check failed ({len(schema_errors)} issue(s)):")
            for err in schema_errors:
                print(f"  - {err}")
            feedback = "\n".join(f"- {e}" for e in schema_errors)
            prompt = (
                f"{base_prompt}\n\n"
                f"YOUR PREVIOUS DRAFT WAS MISSING REQUIRED 5-BEAT FIELDS. FIX ALL ERRORS:\n{feedback}"
            )
            continue

        validated.topic_slug = topic.topic_slug
        validated.hook_style = selected_hook_style  # type: ignore[assignment]
        script = validated.to_viral_script()

        for b in script.beats:
            b.bgm_mute_drop = (b.beat_type == "pattern_break")

        errors = lint_viral_script(script)
        if not errors:
            wc = _word_count(script.full_display_text)
            print(f"[Spoken-Ear Linter] PASSED on attempt {attempt} ({wc} words, {len(script.beats)} beats, hook={script.hook_style}).")
            return script

        print(f"[Spoken-Ear Linter] Failed attempt {attempt} with {len(errors)} issue(s):")
        for err in errors:
            print(f"  - {err}")

        if len(errors) < best_error_count:
            best_error_count = len(errors)
            best_script = script

        feedback = "\n".join(f"- {e}" for e in errors)
        prompt = (
            f"{base_prompt}\n\n"
            f"YOUR PREVIOUS DRAFT FAILED THE SPOKEN-EAR LINTER. FIX EVERY SINGLE ERROR BELOW:\n"
            f"{feedback}\n\n"
            f"Previous draft JSON for repair:\n{validated.model_dump_json()}"
        )

    if best_script is None:
        raise RuntimeError(
            f"Failed to produce a schema-valid 5-beat script for '{topic.topic_slug}' after {max_attempts} attempts."
        )

    best_script.topic_slug = topic.topic_slug
    for b in best_script.beats:
        b.bgm_mute_drop = (b.beat_type == "pattern_break")
    print(
        f"[Spoken-Ear Linter] Using best draft after {max_attempts} attempts "
        f"(remaining notes: {lint_viral_script(best_script)})"
    )
    return best_script

