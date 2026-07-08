"""FrameMeta — metadata for an extracted keyframe."""

from typing import Literal

from pydantic import BaseModel

FrameType = Literal["scene_change", "coverage"]


class FrameMeta(BaseModel):
    """One entry in the per-video frame manifest."""

    key: str
    timestamp_sec: float
    type: FrameType
    # Normalised scene-change score [0, 1]. Non-zero only for scene_change frames.
    # Higher = more visually distinct cut. Used to rank frames before selection.
    scene_score: float = 0.0
