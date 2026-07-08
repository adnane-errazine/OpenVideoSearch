"""Canonical S3/MinIO key prefixes for per-media artifacts.

All ingestion stages and retrieval tools build their storage keys from these
helpers so the layout stays consistent across video, audio, and image kinds.
"""


def media_prefix(media_id: str) -> str:
    return f"media/{media_id}"


def transcript_key(media_id: str) -> str:
    return f"{media_prefix(media_id)}/transcript.json"


def segments_key(media_id: str) -> str:
    return f"{media_prefix(media_id)}/segments.json"


def summary_key(media_id: str) -> str:
    return f"{media_prefix(media_id)}/summary.json"


def frames_prefix(media_id: str) -> str:
    return f"{media_prefix(media_id)}/frames"


def frame_manifest_key(media_id: str) -> str:
    return f"{frames_prefix(media_id)}/manifest.json"


# Content-addressed cache for deterministic, expensive stage outputs (frames, ASR), keyed by the
# source object's ETag so re-ingesting the SAME video reuses them. Lives outside media/{id}/ so a
# media delete or re-ingest doesn't drop it; shared across identical uploads.
def frames_cache_prefix(content_id: str) -> str:
    return f"cache/frames/{content_id}"


def frames_cache_manifest_key(content_id: str) -> str:
    return f"{frames_cache_prefix(content_id)}/manifest.json"


def asr_cache_key(content_id: str, asr_model: str) -> str:
    safe_model = asr_model.replace("/", "_") or "default"
    return f"cache/asr/{content_id}.{safe_model}.json"


def progress_channel(media_id: str) -> str:
    return f"media:{media_id}:progress"
