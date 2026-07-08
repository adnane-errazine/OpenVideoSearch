"""Cloud-path audio chunking.

A size-limited (cloud) ASR backend can't accept long files (e.g. OpenAI caps uploads
at 25 MB ≈ 13 min of WAV). This splits the normalized FLAC on silence into per-upload
chunks, transcribes each, and stitches word timestamps back to absolute time.
faster-whisper (the `http` provider) streams long audio itself and never reaches here.

Cut strategy: cut INSIDE a silence near each target stride, so no word spans a boundary —
hence no overlap/dedup. If a stride has no silence within the search window (rare for
speech), hard-cut at the stride and accept a possible split word there.
"""

import asyncio
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from openvideosearch_core.asr_errors import AsrChunkTooLargeError, AsrFfmpegError
from openvideosearch_core.backends.asr import AsrBackend
from openvideosearch_core.config import get_settings
from openvideosearch_core.models.transcript import TranscriptWord

_SILENCE_NOISE_DB = "-30dB"
_SILENCE_MIN_SEC = 0.5
# Half-width of the window (fraction of the target length) searched around each stride.
_SEARCH_FRACTION = 0.2


@dataclass(frozen=True)
class _Chunk:
    path: Path
    offset_sec: float  # absolute start of this chunk within the source


# ── pure: cut planning ───────────────────────────────────────────────────────


def nearest_silence_midpoint(
    silences: list[tuple[float, float]], target: float, search: float
) -> float | None:
    """A cut point inside the silence closest to `target` within ±`search`, else None.

    If a silence contains `target`, cut exactly at `target` (already inside silence);
    otherwise cut at the silence's midpoint.
    """
    best: float | None = None
    best_dist = search
    for s0, s1 in silences:
        cut = target if s0 <= target <= s1 else (s0 + s1) / 2.0
        dist = abs(cut - target)
        if dist <= best_dist:
            best_dist = dist
            best = cut
    return best


def plan_cut_times(
    duration: float, target_sec: float, silences: list[tuple[float, float]]
) -> list[float]:
    """Interior cut times covering [0, duration] in ~target_sec chunks, snapped to silence.

    Returns the cut points to feed ffmpeg `-segment_times`; [] means a single chunk.
    """
    if duration <= target_sec:
        return []
    search = max(1.0, target_sec * _SEARCH_FRACTION)
    cuts: list[float] = []
    stride = target_sec
    while stride < duration - 1.0:
        snapped = nearest_silence_midpoint(silences, stride, search)
        cut = snapped if snapped is not None else stride
        prev = cuts[-1] if cuts else 0.0
        if cut <= prev + 1.0:  # never emit a sub-1s or out-of-order chunk
            cut = stride
        if cut >= duration - 1.0:
            break
        cuts.append(cut)
        stride = cut + target_sec
    return cuts


# ── pure: stitch ─────────────────────────────────────────────────────────────


def shift_words(words: list[TranscriptWord], offset_sec: float) -> list[TranscriptWord]:
    """Return words with timings shifted into absolute time by `offset_sec`."""
    if offset_sec == 0.0:
        return words
    return [
        w.model_copy(
            update={"start_sec": w.start_sec + offset_sec, "end_sec": w.end_sec + offset_sec}
        )
        for w in words
    ]


# ── I/O: ffmpeg / ffprobe (blocking; call via asyncio.to_thread) ─────────────


def ffprobe_duration(path: str | Path) -> float:
    label = Path(str(path)).name
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AsrFfmpegError(f"ffprobe failed for {label}: {proc.stderr.strip()[-500:]}")
    try:
        return float(proc.stdout.strip())
    except ValueError as exc:
        raise AsrFfmpegError(f"ffprobe returned no duration for {label}: {proc.stdout!r}") from exc


def ffprobe_has_audio(path: str | Path) -> bool:
    """True if the source has at least one audio stream. Used to skip ASR cleanly on a
    visual-only video (no brittle stderr parsing). Accepts a local path or a URL."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and "audio" in proc.stdout


_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)")


def detect_silences(path: Path) -> list[tuple[float, float]]:
    """Return [(start, end)] of silences via ffmpeg silencedetect."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-i",
            str(path),
            "-af",
            f"silencedetect=noise={_SILENCE_NOISE_DB}:d={_SILENCE_MIN_SEC}",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AsrFfmpegError(f"silencedetect failed for {path.name}: {proc.stderr.strip()[-500:]}")
    silences: list[tuple[float, float]] = []
    for m in _SILENCE_END_RE.finditer(proc.stderr):
        end, dur = float(m.group(1)), float(m.group(2))
        silences.append((end - dur, end))
    return silences


def segment_flac(src: Path, cut_times: list[float], out_dir: Path, max_bytes: int) -> list[_Chunk]:
    """Split `src` into FLAC chunks at `cut_times` in one ffmpeg pass. Each chunk < max_bytes."""
    pattern = out_dir / "chunk_%05d.flac"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "flac",
        "-f",
        "segment",
        "-reset_timestamps",
        "1",
    ]
    if cut_times:
        cmd += ["-segment_times", ",".join(f"{t:.3f}" for t in cut_times)]
    cmd.append(str(pattern))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AsrFfmpegError(f"segmenting failed for {src.name}: {proc.stderr.strip()[-500:]}")

    files = sorted(out_dir.glob("chunk_*.flac"))
    offsets = [0.0, *cut_times]
    chunks: list[_Chunk] = []
    for path, offset in zip(files, offsets):
        size = path.stat().st_size
        if size > max_bytes:
            raise AsrChunkTooLargeError(
                f"chunk {path.name} is {size} bytes (> {max_bytes}); lower ASR_CHUNK_SIZE_SAFETY."
            )
        chunks.append(_Chunk(path=path, offset_sec=offset))
    return chunks


# ── orchestrator ─────────────────────────────────────────────────────────────


async def transcribe_chunked(
    asr: AsrBackend, audio_path: Path, duration: float, media_id: str, language: str
) -> list[TranscriptWord]:
    """Transcribe a (possibly long) FLAC via a size-limited backend by silence-chunking."""
    max_bytes = asr.max_upload_bytes
    assert max_bytes is not None  # only size-limited backends reach here
    if audio_path.stat().st_size <= max_bytes:
        return await asr.transcribe(audio_path, media_id, language)

    settings = get_settings()
    # The chunk target is purely SIZE-driven: a fixed duration can't respect a byte cap because
    # FLAC size depends on audio density. Convert the byte budget into seconds via the file's own
    # measured bitrate, so each chunk lands near asr_chunk_size_safety × cap regardless of density.
    # The safety fraction (<1.0) leaves headroom for the ±_SEARCH_FRACTION silence snap (a chunk
    # can run up to 1.2× target) plus within-file variance; segment_flac hard-errors as a backstop.
    bytes_per_sec = audio_path.stat().st_size / max(duration, 1.0)
    target_sec = settings.asr_chunk_size_safety * max_bytes / bytes_per_sec
    silences = await asyncio.to_thread(detect_silences, audio_path)
    cut_times = plan_cut_times(duration, target_sec, silences)

    with tempfile.TemporaryDirectory() as tmp:
        chunks = await asyncio.to_thread(segment_flac, audio_path, cut_times, Path(tmp), max_bytes)
        sem = asyncio.Semaphore(settings.asr_chunk_concurrency)

        async def run(chunk: _Chunk) -> list[TranscriptWord]:
            async with sem:
                words = await asr.transcribe(chunk.path, media_id, language)
                return shift_words(words, chunk.offset_sec)

        # return_exceptions=False → the first chunk failure aborts the whole job.
        parts = await asyncio.gather(*(run(c) for c in chunks))

    words = [w for part in parts for w in part]
    words.sort(key=lambda w: w.start_sec)  # chunk order is already sorted; defensive
    return words
