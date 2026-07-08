"""OpenAI-compatible ASR backend.

Targets any OpenAI-compatible `/audio/transcriptions` endpoint (OpenAI, Azure-compatible,
vLLM, …). Requires a model that returns word-level timestamps via `verbose_json` +
`timestamp_granularities=["word"]`; a model that can't (e.g. gpt-4o-transcribe, which
returns json/text only) fails loud. No diarization, no fabricated confidence.
"""

from pathlib import Path

from openai import AsyncOpenAI, OpenAIError
from openvideosearch_core.asr_errors import AsrBackendError, AsrTimestampError
from openvideosearch_core.backends.asr import AsrBackend
from openvideosearch_core.models.transcript import TranscriptWord

_CONTENT_TYPES = {
    ".flac": "audio/flac",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".ogg": "audio/ogg",
    ".webm": "audio/webm",
}


class OpenAICompatibleAsrBackend(AsrBackend):
    """Word-timestamp transcription over an OpenAI-compatible endpoint.

    Verified word-timestamp models: whisper-1 (OpenAI), Azure OpenAI whisper.
    gpt-4o-transcribe / gpt-4o-mini-transcribe return json/text only and are
    rejected at runtime.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        # None → the endpoint streams long audio itself (e.g. the faster-whisper
        # sidecar); the ASR stage skips silence-chunking entirely.
        max_upload_bytes: int | None = 25_000_000,
    ) -> None:
        self._model = model
        self.max_upload_bytes = max_upload_bytes
        # max_retries=5 (SDK default 2): ride out provider rate-limiting with the SDK's
        # exponential backoff + Retry-After handling — same posture as the chat client
        # (llm_client.py) and the Vertex embedder; a 429 mid-ingestion kills the whole run.
        self._client = AsyncOpenAI(
            api_key=api_key or "EMPTY", base_url=base_url.rstrip("/"), max_retries=5
        )

    async def transcribe(
        self, audio_path: Path, media_id: str, language: str = "en"
    ) -> list[TranscriptWord]:
        # Inputs are ≤ max_upload_bytes by construction (the stage chunks first), so
        # reading the file into memory is bounded.
        data = audio_path.read_bytes()
        content_type = _CONTENT_TYPES.get(audio_path.suffix.lower(), "audio/flac")
        try:
            transcript = await self._client.audio.transcriptions.create(
                model=self._model,
                file=(audio_path.name, data, content_type),
                response_format="verbose_json",
                timestamp_granularities=["word"],
                language=language,
                timeout=600.0,
            )
        except OpenAIError as exc:
            raise AsrBackendError(f"{self._model!r} transcription failed: {exc}") from exc

        words = transcript.words or []
        if not words:
            # Two different no-word cases — only one is an error:
            #   • text present, words absent → wrong model (e.g. gpt-4o-transcribe emits
            #     text/json but no word timestamps). A real misconfiguration: fail loud.
            #   • text also absent → the audio genuinely has no speech (silence, music,
            #     applause, a non-speech chunk of a longer file). Return nothing so the
            #     item still ingests on its other modalities instead of failing outright;
            #     a single silent chunk must not sink a whole multi-chunk transcription.
            if (transcript.text or "").strip():
                raise AsrTimestampError(
                    f"{self._model!r} returned text but no word-level timestamps. OVS "
                    "requires them for citations — use whisper-1, whisper-large-v3, "
                    "Azure whisper, or any model supporting "
                    "timestamp_granularities=['word'] (gpt-4o-transcribe does not)."
                )
            return []
        return [
            TranscriptWord(
                media_id=media_id,
                word=w.word.strip(),
                start_sec=float(w.start),
                end_sec=float(w.end),
            )
            for w in words
            if (w.word or "").strip()
        ]
