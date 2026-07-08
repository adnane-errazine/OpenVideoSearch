"""Stage 1 — Audio extraction + transcription.

Normalizes the source to 16 kHz mono FLAC (streamed from storage via ffmpeg, so a 10 h
file never lands in RAM), then routes to the ASR backend:
  - streaming backends (faster-whisper, max_upload_bytes=None) get the whole file;
  - size-limited cloud backends go through the silence-chunker (asr_chunking).

Returns word-level TranscriptWords; the DAG persists them (single writer). Fail-loud:
ffmpeg/ffprobe/ASR failures raise typed AsrErrors — no raw-bytes fallback, no fabrication.
"""

import asyncio
import json
import subprocess
import tempfile
from pathlib import Path

from openvideosearch_core.asr_errors import AsrEmptyTranscriptError, AsrError, AsrFfmpegError
from openvideosearch_core.backends.asr import AsrBackend
from openvideosearch_core.backends.storage import StorageBackend
from openvideosearch_core.config import get_settings
from openvideosearch_core.models.transcript import TranscriptWord
from openvideosearch_core.storage_paths import asr_cache_key

from .asr_chunking import ffprobe_duration, ffprobe_has_audio, transcribe_chunked


async def run_asr_stage(
    media_id: str,
    media_s3_key: str,
    asr: AsrBackend,
    storage: StorageBackend,
    language: str = "en",
    *,
    allow_empty: bool = False,
) -> list[TranscriptWord]:
    """Transcribe the media's audio track. Returns word-level transcript (the DAG persists it).

    allow_empty=True (video path): a source with no audio stream, no decodable audio, or no
    detected speech returns [] instead of failing — the video is indexed visual-only downstream.
    allow_empty=False (audio path): any of those fail loud (an audio file with no words has
    nothing to index)."""
    # Content-addressed cache: same source + same ASR model → reuse the transcript (skips the
    # expensive transcription on re-ingest). Keyed by the source ETag + model; lives under cache/.
    content_id = await storage.etag(media_s3_key)
    cache_key = (
        asr_cache_key(content_id, get_settings().asr_openai_compatible_model)
        if content_id
        else None
    )
    if cache_key and await storage.exists(cache_key):
        words = [TranscriptWord(**w) for w in json.loads(await storage.get(cache_key))]
        return words

    url = await storage.presigned_get_url(media_s3_key, internal=True)
    if allow_empty and not await asyncio.to_thread(ffprobe_has_audio, url):
        return []  # visual-only video — no audio track to transcribe
    with tempfile.TemporaryDirectory() as tmp:
        audio = Path(tmp) / "audio.flac"
        try:
            await asyncio.to_thread(_ffmpeg_to_flac_16k_mono, url, audio)
        except AsrFfmpegError:
            if allow_empty:
                return []  # no decodable audio — index visuals only
            raise
        duration = await asyncio.to_thread(ffprobe_duration, audio)

        if asr.max_upload_bytes is None:
            words = await asr.transcribe(audio, media_id, language)
        else:
            words = await transcribe_chunked(asr, audio, duration, media_id, language)

    if not words:
        if allow_empty:
            return []  # silent video — index visuals only
        raise AsrEmptyTranscriptError(
            f"no words transcribed for media {media_id} ({duration:.1f}s of audio)"
        )
    _assert_valid_spans(words)
    if cache_key:  # populate the cache for the next ingestion of this video
        await storage.put(
            cache_key, json.dumps([w.model_dump() for w in words]).encode(), "application/json"
        )
    return words


def _ffmpeg_to_flac_16k_mono(input_url: str, out_path: Path) -> None:
    """Decode the source (streamed from `input_url`) to 16 kHz mono FLAC. Raises on failure."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-i",
            input_url,
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "flac",
            str(out_path),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AsrFfmpegError(
            f"audio extraction failed (ffmpeg {proc.returncode}): {proc.stderr.strip()[-500:]}"
        )


def _assert_valid_spans(words: list[TranscriptWord]) -> None:
    """Fail loud on impossible timings (negative or end-before-start)."""
    for w in words:
        if w.start_sec < -1e-6 or w.end_sec < w.start_sec - 1e-6:
            raise AsrError(f"invalid word span in transcript: {w!r}")
