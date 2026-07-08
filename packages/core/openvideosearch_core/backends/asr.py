# packages/core/openvideosearch_core/backends/asr.py
"""Abstract AsrBackend -- provider-agnostic speech-to-text."""

from abc import ABC, abstractmethod
from pathlib import Path

from ..models.transcript import TranscriptWord


class AsrBackend(ABC):
    # Hard per-call upload ceiling (bytes) for size-limited (cloud) backends; the ASR
    # stage chunks audio on silence below it. None → the backend streams arbitrarily long
    # audio itself (e.g. the faster-whisper sidecar) and is never chunked.
    max_upload_bytes: int | None = None

    @abstractmethod
    async def transcribe(
        self, audio_path: Path, media_id: str, language: str = "en"
    ) -> list[TranscriptWord]:
        """Transcribe ONE audio file (16 kHz mono) into a word-level transcript.

        Args:
            audio_path: local path to a single audio file (FLAC/WAV). For chunked cloud
                transcription this is one chunk; for streaming backends, the whole file.
            media_id: stamps each TranscriptWord.
            language: ISO 639-1 code from the upload request (e.g. "en", "fr").

        Returns:
            Word-level TranscriptWords. `word` is a bare, whitespace-stripped token.

        Raises:
            AsrError subclasses on any failure. Fail loud — never return fabricated or
            silently-empty data.
        """
