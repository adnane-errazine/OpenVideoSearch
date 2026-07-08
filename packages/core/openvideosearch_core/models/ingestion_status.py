# packages/core/openvideosearch_core/models/ingestion_status.py
"""IngestionStatus enum — tracks media item processing state through the ingestion pipeline.

Values: pending → uploading → processing → transcribing → extracting_frames
        → segmenting → embedding → video_summary → ready | failed
"""

from enum import StrEnum


class IngestionStatus(StrEnum):
    pending = "pending"
    uploading = "uploading"
    processing = "processing"
    transcribing = "transcribing"
    extracting_frames = "extracting_frames"
    segmenting = "segmenting"
    embedding = "embedding"
    video_summary = "video_summary"
    ready = "ready"
    failed = "failed"
