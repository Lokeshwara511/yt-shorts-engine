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


HookStyle = Literal["paradox", "rule_of_three", "failure_first", "myth_vs_physics"]
ArcBeatType = Literal[
    "paradox_hook",
    "escalation_1",
    "escalation_2",
    "escalation_3",
    "mechanism_twist",
]

FIVE_BEAT_ORDER: tuple[str, ...] = (
    "paradox_hook",
    "escalation_1",
    "escalation_2",
    "escalation_3",
    "mechanism_twist",
)

FIVE_BEAT_TO_LEGACY_MAP: dict[str, str] = {
    "paradox_hook": "anchor_hook",
    "escalation_1": "false_assumption",
    "escalation_2": "pattern_break",
    "escalation_3": "mechanism",
    "mechanism_twist": "worldview_flip",
}

LEGACY_TO_FIVE_BEAT_MAP: dict[str, str] = {
    v: k for k, v in FIVE_BEAT_TO_LEGACY_MAP.items()
}


class ScriptBeat(BaseModel):
    beat_type: Literal[
        "anchor_hook",
        "false_assumption",
        "pattern_break",
        "mechanism",
        "worldview_flip",
    ]
    arc_beat: Optional[ArcBeatType] = None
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
    hook_style: Optional[HookStyle] = None
    source_note: str = ""
    closing_loop_line: str = ""
    beats: list[ScriptBeat]

    @property
    def full_display_text(self) -> str:
        return " ".join(b.display_text.strip() for b in self.beats if b.display_text.strip())


class FiveBeatItem(BaseModel):
    arc_beat: ArcBeatType
    display_text: str
    bgm_mute_drop: bool = False
    visual_layer: Literal["real_media", "motion_graphic", "flux_ai"] = "real_media"
    visual_cue: str = ""
    wikimedia_query: str = ""
    nasa_query: str = ""
    flux_prompt: str = ""
    graphic_data: Optional[MetricComparison] = None


class FiveBeatScript(BaseModel):
    topic_slug: str
    topic_title: str
    paradox_summary: str
    hook_style: HookStyle
    source_note: str
    closing_loop_line: str
    split_left_label: str
    split_right_label: str
    split_left_query: str
    split_right_query: str
    uses_sentence_bridge: bool = True
    beats: list[FiveBeatItem]

    def to_viral_script(self) -> ViralScript:
        mapped_beats: list[ScriptBeat] = []
        for item in self.beats:
            legacy_type = FIVE_BEAT_TO_LEGACY_MAP[item.arc_beat]
            mapped_beats.append(
                ScriptBeat(
                    beat_type=legacy_type,  # type: ignore[arg-type]
                    arc_beat=item.arc_beat,
                    display_text=item.display_text,
                    bgm_mute_drop=(legacy_type == "pattern_break"),
                    visual_layer=item.visual_layer,
                    visual_cue=item.visual_cue,
                    wikimedia_query=item.wikimedia_query,
                    nasa_query=item.nasa_query,
                    flux_prompt=item.flux_prompt,
                    graphic_data=item.graphic_data,
                )
            )
        return ViralScript(
            topic_slug=self.topic_slug,
            topic_title=self.topic_title,
            paradox_summary=self.paradox_summary,
            split_left_label=self.split_left_label,
            split_right_label=self.split_right_label,
            split_left_query=self.split_left_query,
            split_right_query=self.split_right_query,
            uses_sentence_bridge=bool(self.closing_loop_line.strip()) or self.uses_sentence_bridge,
            hook_style=self.hook_style,
            source_note=self.source_note.strip(),
            closing_loop_line=self.closing_loop_line.strip(),
            beats=mapped_beats,
        )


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
    qa_report: Optional[dict] = None
