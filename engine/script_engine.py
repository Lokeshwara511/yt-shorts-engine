from __future__ import annotations

import re

from engine import TopicCandidate, TopicSelection, ViralScript
from engine.config import (
    BANNED_FILLER_PHRASES,
    BANNED_INTRO_OUTRO_PHRASES,
    BANNED_REGEX_PATTERNS,
    CHANNELS,
    HUMAN_SCALE_ANALOGY_PATTERNS,
    MEASUREMENT_PATTERN,
)
from engine.llm_client import call_structured_llm


def _split_sentences(text: str) -> list[str]:
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", text.strip())
    protected = re.sub(r"\b(Dr|Mr|Ms|St|vs|U\.S|U\.K)\.", r"\1<DOT>", protected, flags=re.IGNORECASE)
    parts = re.split(r"[.!?]+", protected)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def _word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", text))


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


def lint_viral_script(script: ViralScript) -> list[str]:
    errors: list[str] = []
    beats = script.beats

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


def generate_viral_script(channel_key: str, past_slugs: list[str], max_attempts: int = 4) -> ViralScript:
    cfg = CHANNELS[channel_key]
    topic = score_and_select_topic(channel_key, past_slugs)

    base_prompt = f"""
You are a senior YouTube Shorts retention writer for '{cfg['name']}'.
Write a punchy spoken script for this verified physical paradox:
- topic_slug: {topic.topic_slug}
- topic_title: {topic.title}
- paradox_hook: {topic.paradox_hook}
- core_mechanism: {topic.physical_mechanism}

STRICT STRUCTURE — "Anchor -> Myth -> Pattern Break -> Mechanism -> Flip":
Total spoken length across ALL beats: STRICTLY 85 to 110 words (32-40 seconds).
Zero greetings. Zero summary outros. Zero "subscribe" or CTA lines.

EXACT BEAT ORDER (5 or 6 beats total):
1. anchor_hook (0:00-0:03, MAX 14 words): Put a familiar everyday object/experience side-by-side with the impossible engineering fact.
   Also fill split_left_label, split_right_label (short punchy caps like "10 YEARS" vs "1,600 YEARS"),
   and split_left_query / split_right_query for real Wikimedia/NASA photos.
   Set visual_layer="motion_graphic".
2. false_assumption (0:03-0:08): State what people instinctively assume explains it.
   Set visual_layer="real_media".
3. pattern_break (STRICTLY 1 to 3 blunt words ONLY, e.g., "Wrong." / "It failed." / "Not even close."):
   MUST set bgm_mute_drop=true. Set visual_layer="real_media".
4. mechanism (2 or 3 tight beats, 0:08-0:28): Explain ONLY the single core physical mechanism using vivid physical verbs
   (crushes, seals, melts, traps, locks, channels, cools).
   EVERY technical number MUST be paired with an everyday human-scale comparison
   (e.g., "thinner than a human hair", "3x its melting point", "heavier than a school bus").
   At least one mechanism beat MUST set visual_layer="motion_graphic" and populate graphic_data with real numeric comparison values.
   Reserve visual_layer="flux_ai" ONLY for shots no real camera can capture (MAX 2-3 beats total).
5. worldview_flip (0:28-0:36): End on a sharp, counterintuitive mental flip that sparks comments — NEVER a polite wrap-up.
   Optionally end with a Sentence-Bridge clause that loops cleanly into word 1 (set uses_sentence_bridge=true if so).

SPOKEN-EAR RHYTHM RULES (ENFORCED BY STRICT PYTHON LINTER):
- EVERY single sentence MUST be 14 words or fewer. Aim for 7-10 words average.
- Use contractions and spoken rhythm. Never sound like Wikipedia.
- STRICTLY BANNED WORDS/PHRASES:
  catalyzes, furthermore, remarkably, testament, fascinating, legacy, marvel, engineered to,
  standing X meters, delve, intricate, tapestry, unsung, in conclusion, did you know,
  have you ever, baffles scientists, nobody knows how, subscribe.

Return ONLY valid JSON matching ViralScript.
"""

    prompt = base_prompt
    best_script: ViralScript | None = None
    best_error_count = 999

    for attempt in range(1, max_attempts + 1):
        print(f"[Script Engine] Generating '{topic.topic_slug}' (attempt {attempt}/{max_attempts})...")
        script = call_structured_llm(prompt, ViralScript, temperature=0.7 if attempt == 1 else 0.55)
        script.topic_slug = topic.topic_slug

        for b in script.beats:
            if b.beat_type == "pattern_break":
                b.bgm_mute_drop = True
            else:
                b.bgm_mute_drop = False

        errors = lint_viral_script(script)
        if not errors:
            wc = _word_count(script.full_display_text)
            print(f"[Spoken-Ear Linter] PASSED on attempt {attempt} ({wc} words, {len(script.beats)} beats).")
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
            f"Previous draft JSON for repair:\n{script.model_dump_json()}"
        )

    assert best_script is not None
    best_script.topic_slug = topic.topic_slug
    for b in best_script.beats:
        b.bgm_mute_drop = (b.beat_type == "pattern_break")
    print(
        f"[Spoken-Ear Linter] Using best draft after {max_attempts} attempts "
        f"(remaining notes: {lint_viral_script(best_script)})"
    )
    return best_script
