from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class TopicCandidate(BaseModel):
    topic_slug: str
    title: str
    paradox_hook: str
    physical_mechanism: str
    visual_contrast_score: int = Field(ge=1, le=10)
    paradox_score: int = Field(ge=1, le=10)
    is_passive_encyclopedia: bool


class TopicSelection(BaseModel):
    candidates: list[TopicCandidate]
    selected_index: int
    rejection_notes: str = ""


class MetricComparison(BaseModel):
    chart_type: Literal["metric_bar", "spec_card"] = "metric_bar"
    title: str
    left_label: str
    left_value: float
    left_unit: str
    right_label: str
    right_value: float
    right_unit: str
    callout_note: str = ""


class ScriptBeat(BaseModel):
    beat_type: Literal[
        "anchor_hook",
        "false_assumption",
        "pattern_break",
        "mechanism",
        "worldview_flip",
    ]
    display_text: str
    bgm_mute_drop: bool = False
    visual_layer: Literal["real_media", "motion_graphic", "flux_ai"] = "real_media"
    visual_cue: str = ""
    wikimedia_query: str = ""
    nasa_query: str = ""
    flux_prompt: str = ""
    graphic_data: Optional[MetricComparison] = None


class ViralScript(BaseModel):
    topic_slug: str
    topic_title: str
    paradox_summary: str
    split_left_label: str
    split_right_label: str
    split_left_query: str
    split_right_query: str
    uses_sentence_bridge: bool = False
    beats: list[ScriptBeat]

    @property
    def full_display_text(self) -> str:
        return " ".join(b.display_text.strip() for b in self.beats if b.display_text.strip())


class WordTimestamp(BaseModel):
    word: str
    start: float
    end: float


class BeatTiming(BaseModel):
    beat_index: int
    beat_type: str
    display_text: str
    start: float
    end: float
    bgm_mute_drop: bool = False


class AudioPackage(BaseModel):
    master_audio_path: str
    voice_only_path: str
    duration_sec: float
    words: list[WordTimestamp]
    beat_timings: list[BeatTiming]
    mute_drop_window: Optional[tuple[float, float]] = None
    impact_sfx_time: Optional[float] = None
