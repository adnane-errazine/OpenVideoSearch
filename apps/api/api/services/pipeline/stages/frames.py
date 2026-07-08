"""Stage 3 — FFmpeg keyframe extraction → MinIO, with a type-tagged manifest."""

import asyncio
import json
import logging
import os
import re
import tempfile

from openvideosearch_core.backends.storage import StorageBackend
from openvideosearch_core.models.frame import FrameMeta
from openvideosearch_core.storage_paths import (
    frame_manifest_key,
    frames_cache_manifest_key,
    frames_cache_prefix,
    frames_prefix,
)

logger = logging.getLogger(__name__)


async def run_frames_stage(
    media_id: str,
    video_s3_key: str,
    storage: StorageBackend,
) -> list[FrameMeta]:
    """Extract coverage frames as the video's keyframes, return a typed manifest.

    The transcode stage pins a keyframe every coverage interval (the encoder may add more at scene
    cuts — free coverage), so a single `-skip_frame nokey` pass decodes ONLY keyframes — the
    order-of-magnitude saving over a full-decode pass. Frames upload to
    media/{media_id}/frames/{ts_ms:012d}.jpg, manifest at .../frames/manifest.json; all tagged
    "coverage".
    """
    # Content-addressed cache: identical (transcoded) video → reuse frames + manifest from a prior
    # ingestion (ETag = content identity). Frames live under cache/ so they survive media delete.
    content_id = await storage.etag(video_s3_key)
    if content_id is not None:
        cached = await _load_cached_manifest(storage, content_id)
        if cached is not None:
            logger.info("frames cache HIT for %s (%d frames)", media_id, len(cached))
            await storage.put(
                frame_manifest_key(media_id),
                json.dumps([m.model_dump() for m in cached], indent=2).encode(),
                "application/json",
            )
            return cached

    frame_prefix = frames_cache_prefix(content_id) if content_id else frames_prefix(media_id)
    source_url = await storage.presigned_get_url(video_s3_key, internal=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        timestamps = await _extract_keyframes(source_url, tmpdir)
        manifest: list[FrameMeta] = sorted(
            (
                FrameMeta(
                    key=f"{frame_prefix}/{int(ts * 1000):012d}.jpg",
                    timestamp_sec=ts,
                    type="coverage",
                )
                for ts in timestamps
            ),
            key=lambda m: m.timestamp_sec,
        )
        await _upload_frames(tmpdir, timestamps, frame_prefix, storage)

        manifest_bytes = json.dumps([m.model_dump() for m in manifest], indent=2).encode()
        await storage.put(frame_manifest_key(media_id), manifest_bytes, "application/json")
        if content_id is not None:  # populate the cache for the next ingestion of this video
            await storage.put(
                frames_cache_manifest_key(content_id), manifest_bytes, "application/json"
            )

    return manifest


async def _load_cached_manifest(storage: StorageBackend, content_id: str) -> list[FrameMeta] | None:
    """Load a cached frame manifest by content id, or None if absent."""
    key = frames_cache_manifest_key(content_id)
    if not await storage.exists(key):
        return None
    raw = await storage.get(key)
    return [FrameMeta(**m) for m in json.loads(raw)]


async def _extract_keyframes(source: str, out_dir: str) -> list[float]:
    """Decode ONLY keyframes (`-skip_frame nokey`) in one pass — no GOP walk. Transcode pinned a
    keyframe every coverage interval, so the keyframes are the coverage grid. Returns their
    timestamps. `source` is a file path or presigned URL ffmpeg reads directly."""
    vf = "scale=trunc(iw/2)*2:trunc(ih/2)*2,showinfo,format=yuvj420p"
    out_pattern = os.path.join(out_dir, "%06d.jpg")

    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-nostdin",
        "-y",
        "-skip_frame",
        "nokey",  # decoder skips non-keyframes — the order-of-magnitude saving
        "-i",
        source,
        "-an",  # no audio
        "-vf",
        vf,
        "-vsync",
        "vfr",
        "-pix_fmt",
        "yuvj420p",
        "-q:v",
        "3",
        out_pattern,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr_bytes = await proc.communicate()

    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg keyframe extraction failed (code {proc.returncode}): "
            f"{stderr_bytes.decode(errors='replace')[-800:]}"
        )

    timestamps = _parse_pts_times(stderr_bytes.decode(errors="replace"))
    files = sorted(f for f in os.listdir(out_dir) if f.endswith(".jpg"))
    if len(files) != len(timestamps):
        logger.warning(
            "frame timestamp/file count mismatch (%d ts vs %d files); truncating",
            len(timestamps),
            len(files),
        )
        timestamps = timestamps[: len(files)]
    return timestamps


def _parse_pts_times(stderr: str) -> list[float]:
    """Extract pts_time values from ffmpeg showinfo filter output."""
    times: list[float] = []
    for line in stderr.splitlines():
        if "Parsed_showinfo" in line and "pts_time:" in line:
            m = re.search(r"pts_time:(\d+(?:\.\d+)?)", line)
            if m:
                times.append(float(m.group(1)))
    return times


# Cap concurrent frame uploads so a frame-dense video doesn't open hundreds of S3 clients at once.
_UPLOAD_CONCURRENCY = 16


async def _upload_frames(
    local_dir: str,
    timestamps: list[float],
    frame_prefix: str,
    storage: StorageBackend,
) -> None:
    """Upload locally-extracted frames to S3 with timestamp-based naming (bounded-parallel)."""
    files = sorted(f for f in os.listdir(local_dir) if f.endswith(".jpg"))
    sem = asyncio.Semaphore(_UPLOAD_CONCURRENCY)

    async def _put(fname: str, ts: float) -> None:
        async with sem:
            ts_ms = int(ts * 1000)
            s3_key = f"{frame_prefix}/{ts_ms:012d}.jpg"
            with open(os.path.join(local_dir, fname), "rb") as fh:
                data = fh.read()
            await storage.put(s3_key, data, "image/jpeg")

    await asyncio.gather(*(_put(fname, ts) for fname, ts in zip(files, timestamps, strict=False)))
