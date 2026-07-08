"""Stage 0 — Normalise uploads to MP4(H.264/AAC) + faststart, downscaled to ≤720p, dense keyframes.

The video stream is always re-encoded with a keyframe pinned to every coverage interval, so frame
extraction (keyframe-grab) and zoom_clip (seek) decode cheaply. The encode runs on the GPU
(`h264_nvenc`) when a device is present, else on the CPU (`libx264 -preset ultrafast`); both
downscale to at most 720p. Decode + downscale stay on the CPU even on the GPU path: benchmarks on
this class of hardware show full-GPU decode (NVDEC + scale_cuda) is slower than a CPU decode
feeding NVENC, since the dedicated encode block is the only part that reliably beats the CPU.
Concurrent GPU encodes are capped (`gpu_transcode_concurrency`) because the NVENC engine and VRAM
are shared. AAC audio is copied. See `_normalize_to_mp4`.
"""

import asyncio
import os
import tempfile
from contextlib import AbstractAsyncContextManager, nullcontext

import httpx
import structlog
from openvideosearch_core.backends.storage import StorageBackend
from openvideosearch_core.config import get_settings

log = structlog.get_logger()

# Process-wide cap on concurrent GPU transcodes: the GPU has one NVENC engine and limited VRAM, so
# parallel encodes only time-slice it and add memory pressure. Lazily bound to the worker's loop.
_gpu_transcode_sem: asyncio.Semaphore | None = None


def _gpu_transcode_semaphore() -> asyncio.Semaphore:
    global _gpu_transcode_sem
    if _gpu_transcode_sem is None:
        _gpu_transcode_sem = asyncio.Semaphore(get_settings().gpu_transcode_concurrency)
    return _gpu_transcode_sem


async def run_transcode_stage(
    media_id: str,
    video_s3_key: str,
    storage: StorageBackend,
) -> str:
    """Stage 0: transcode the raw upload to H.264 ≤720p + faststart, re-upload to same S3 key.

    Args:
        media_id: id of the MediaItem.
        video_s3_key: S3 key of the raw uploaded video.
        storage: storage backend.

    Returns:
        Same video_s3_key (the raw file is replaced in-place with the optimised version).

    Notes:
        ffmpeg reads the source from a local temp copy of the upload — the multi-GB raw upload of a
        long video never lands in the worker's RAM (only the re-encoded output, the smaller side,
        is read back for the re-upload). Video is downscaled to ≤720p and encoded on the GPU
        (h264_nvenc) when available, else CPU (libx264 -preset ultrafast); AAC audio is copied.

        Transcoding is a playback optimisation, not a correctness stage: if ffmpeg is missing or
        fails, the original file is left untouched and ingestion continues (browser playback /
        on-demand frame seeking may be degraded for non-H.264 sources).
    """
    source_url = await storage.presigned_get_url(video_s3_key, internal=True)

    try:
        output, mode = await _normalize_to_mp4(source_url)
    except (FileNotFoundError, RuntimeError) as exc:
        log.error(
            "transcode_skipped",
            media_id=str(media_id),
            reason=str(exc),
            impact="video stored without H.264/faststart — browser playback may be degraded",
        )
        return video_s3_key

    await storage.put(video_s3_key, output, "video/mp4")
    log.info(
        "transcode_complete",
        media_id=str(media_id),
        output_bytes=len(output),
        mode=mode,  # the video encoder used: "h264_nvenc" (GPU) or "libx264" (CPU)
    )
    return video_s3_key


async def _probe_codec(source_url: str, stream: str) -> str | None:
    """ffprobe the codec_name of the first `stream` (e.g. "v:0", "a:0"); None if absent.

    Raises FileNotFoundError if ffprobe is not installed (shares ffmpeg's safety net).
    """
    proc = await asyncio.create_subprocess_exec(
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        stream,
        "-show_entries",
        "stream=codec_name",
        "-of",
        "default=nw=1:nk=1",
        source_url,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    out, _ = await proc.communicate()
    name = out.decode(errors="replace").strip()
    return name or None


async def _probe_duration(source_url: str) -> float | None:
    """ffprobe the container duration in seconds; None if unavailable/unparseable."""
    proc = await asyncio.create_subprocess_exec(
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=nw=1:nk=1",
        source_url,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    out, _ = await proc.communicate()
    try:
        return float(out.decode(errors="replace").strip())
    except (ValueError, AttributeError):
        return None


# One-time per worker process: does this host have a usable NVENC encoder (GPU + driver)?
_nvenc_available: bool | None = None


async def _probe_nvenc() -> bool:
    """True if ffmpeg can actually encode with h264_nvenc here (encoder compiled AND a GPU present).

    Runs a sub-second throwaway encode of a synthetic clip. This proves the full path — the encoder
    is built in *and* libnvidia-encode + a capable device are reachable — not merely that the
    encoder name is known. Cached for the process so the cost is paid once.
    """
    global _nvenc_available
    if _nvenc_available is not None:
        return _nvenc_available
    try:
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=0.1:size=256x256:rate=5",  # >NVENC's min frame size (128px fails)
            "-c:v",
            "h264_nvenc",
            "-f",
            "null",
            "-",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.communicate()
        _nvenc_available = proc.returncode == 0
    except FileNotFoundError:
        _nvenc_available = False
    log.info("nvenc_probe", available=_nvenc_available)
    return _nvenc_available


async def _download_to_file(url: str, dest: str) -> None:
    """Stream `url` to local `dest` in 1 MB chunks — never the whole file in RAM.

    Raises RuntimeError if the body is short of its Content-Length, so a dropped download fails
    loudly instead of feeding a truncated source into the encoder.
    """
    timeout = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)
    written = 0
    expected: int | None = None
    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("GET", url) as resp:
            resp.raise_for_status()
            cl = resp.headers.get("content-length")
            expected = int(cl) if cl and cl.isdigit() else None
            with open(dest, "wb") as f:
                async for chunk in resp.aiter_bytes(1024 * 1024):
                    f.write(chunk)
                    written += len(chunk)
    if expected is not None and written < expected:
        raise RuntimeError(f"source download truncated: {written} of {expected} bytes")


async def _normalize_to_mp4(source_url: str) -> tuple[bytes, str]:
    """Normalise the source to MP4(H.264/AAC)+faststart with dense keyframes.

    The source is streamed to a local temp file first, then re-encoded from disk (see
    `_download_to_file`). The video is always re-encoded — downscaled to ≤720p with a keyframe
    forced every `interval`s (cheap keyframe-grab + seek), on the GPU when available — and AAC
    audio is copied, any other audio re-encoded.

    Returns:
        (mp4_bytes, mode) — mode is the video encoder used ("h264_nvenc" or "libx264").

    Raises:
        FileNotFoundError: if ffmpeg/ffprobe is not installed.
        RuntimeError: if the download is short, ffmpeg fails, or the output is truncated.
    """
    interval = get_settings().frame_coverage_interval_sec

    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "source")
        out_path = os.path.join(tmpdir, "output.mp4")

        # Pull the source to local disk first (streamed, 1 MB chunks — never the whole file in
        # RAM), then encode from the file. Reading locally instead of holding an HTTP connection
        # open for the minutes-long re-encode is what stops a slow/concurrent encode from
        # silently truncating on a dropped read (the in-place overwrite made that data loss).
        await _download_to_file(source_url, src_path)
        acodec = await _probe_codec(src_path, "a:0")
        src_duration = await _probe_duration(src_path)

        # Downscale to at most 720p, never upscale ('-2' keeps the aspect ratio + an even width;
        # the comma in min() is quoted so the filtergraph parser doesn't read it as a separator).
        scale_filter = "scale=-2:'min(720,ih)'"
        keyframes = ["-force_key_frames", f"expr:gte(t,n_forced*{interval})"]

        # Re-encode the video (never copy) with a keyframe forced every `interval` seconds — the
        # encoder may add more at scene cuts (free). Dense keyframes make keyframe-grab extraction
        # + seek decode cheap. Encode on the GPU (NVENC) when a device is present — it offloads the
        # CPU-bound libx264 work to the GPU's dedicated encode block; else fall back to libx264 at
        # its fastest preset. The GPU encode is gated by a process-wide semaphore (shared engine +
        # VRAM); the CPU path holds no GPU slot.
        if await _probe_nvenc():
            mode = "h264_nvenc"
            video_args = [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p1",  # fastest NVENC preset
                "-rc",
                "vbr",
                "-cq",
                "23",
                "-b:v",
                "0",  # let -cq drive the bitrate (constant-quality)
                "-vf",
                scale_filter,
                *keyframes,
            ]
            guard: AbstractAsyncContextManager = _gpu_transcode_semaphore()
        else:
            mode = "libx264"
            video_args = [
                "-c:v",
                "libx264",
                "-crf",
                "23",
                "-preset",
                "ultrafast",
                "-vf",
                scale_filter,
                *keyframes,
            ]
            guard = nullcontext()
        if acodec is None:
            audio_args = ["-an"]
        elif acodec == "aac":
            audio_args = ["-c:a", "copy"]
        else:
            audio_args = ["-c:a", "aac"]

        async with guard:
            proc = await asyncio.create_subprocess_exec(
                "ffmpeg",
                "-nostdin",
                "-y",
                "-i",
                src_path,
                *video_args,
                *audio_args,
                "-movflags",
                "+faststart",
                out_path,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await proc.communicate()

        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg {mode} failed (code {proc.returncode}): "
                f"{stderr.decode(errors='replace')[-800:]}"
            )

        # Belt-and-suspenders: never let a clipped re-encode overwrite the source in-place
        # (that overwrite is irrecoverable). If the output is short of the source, raise so the
        # caller keeps the original untouched and ingestion continues on it.
        out_duration = await _probe_duration(out_path)
        if src_duration and out_duration and out_duration < src_duration * 0.98:
            raise RuntimeError(
                f"transcode truncated: output {out_duration:.0f}s < source {src_duration:.0f}s"
            )

        with open(out_path, "rb") as f:
            return f.read(), mode
