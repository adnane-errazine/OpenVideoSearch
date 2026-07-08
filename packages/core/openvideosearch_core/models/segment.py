"""Segment — a temporal (or single-frame) slice of media with transcript + grounded summary."""

from openvideosearch_core.ids import generate_id
from pydantic import BaseModel, Field


class Segment(BaseModel):
    """Unified retrieval unit — one duration-bounded window of media.

    For images this is a single segment with start_sec == end_sec == 0.
    """

    id: str = Field(default_factory=generate_id)
    media_id: str
    index: int = 0
    start_sec: float
    end_sec: float

    transcript_text: str = ""
    frame_keys: list[str] = Field(default_factory=list)

    # VLM-generated summary grounding transcript with visual evidence from frames.
    segment_summary: str = ""
    # transcript_text + segment_summary concatenated for hybrid retrieval indexing.
    search_text: str = ""
