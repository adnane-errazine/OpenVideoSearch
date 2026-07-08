"""Typed ASR ingestion errors.

Fail-loud doctrine: every ASR failure raises one of these — no silent fallbacks, no
fabricated data. Scoped to ingestion (the ASR stage + backends). Query-time tools
(`read_span`, `enrich_segments`) degrade on their own and are not governed here.
"""


class AsrError(RuntimeError):
    """Base for all ASR ingestion failures."""


class AsrFfmpegError(AsrError):
    """ffmpeg / ffprobe exited non-zero (carries the stderr tail)."""


class AsrChunkTooLargeError(AsrError):
    """A produced chunk exceeded the backend's max_upload_bytes."""


class AsrBackendError(AsrError):
    """The ASR provider call failed (non-2xx / SDK error)."""


class AsrTimestampError(AsrError):
    """The model returned no word-level timestamps (e.g. gpt-4o-transcribe)."""


class AsrEmptyTranscriptError(AsrError):
    """Zero words transcribed for media that has an audio track."""
