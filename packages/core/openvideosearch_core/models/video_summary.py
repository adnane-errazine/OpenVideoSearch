"""VideoSummary — hierarchical summary artifact produced during media ingestion.

Applies to all media kinds (video, audio, image). The name is retained for
historical reasons; it is not video-specific.

Built from segment_summaries by the video_summary pipeline stage:
- `global_summary`: root of the hierarchical summary tree
- `chapters`: semantic topic chapters (title + gist), the agent-facing navigation map

Level-1 time-based window summaries are an internal scaffold used while collapsing to the
global summary (see WindowSummary, built in the stage). They are NOT persisted — nothing reads
them back, so they stay a stage-local detail rather than a stored/exposed field.
"""

from pydantic import BaseModel, Field


class WindowSummary(BaseModel):
    """One leaf-level time window — stage-internal scaffold for the hierarchical global summary.

    Built and consumed entirely within the video_summary stage; never persisted or exposed.
    """

    start_sec: float
    end_sec: float
    summary: str


class Chapter(BaseModel):
    """One semantic chapter — a topic-bounded span the agent uses to navigate.

    Boundaries land on segment edges; the gist lets the agent judge relevance without
    opening the span."""

    start_sec: float
    end_sec: float
    title: str
    gist: str = ""


class VideoSummary(BaseModel):
    """Hierarchical summary artifact for a media item.

    - `global_summary`: root of the summary tree (built from window/super-window summaries)
    - `chapters`: semantic topic chapters, the agent-facing navigation map
    """

    media_id: str
    duration_sec: float = 0.0
    global_summary: str = ""
    chapters: list[Chapter] = Field(default_factory=list)
