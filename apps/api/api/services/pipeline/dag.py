"""Ingestion DAG — dispatches per-kind pipelines (video, audio, image)."""

import asyncio
import json
import time

import redis.asyncio as aioredis
import structlog
from openvideosearch_core.backends.asr import AsrBackend
from openvideosearch_core.backends.embedder import EmbedderBackend
from openvideosearch_core.backends.storage import StorageBackend
from openvideosearch_core.backends.vlm import VLMBackend
from openvideosearch_core.models.ingestion_status import IngestionStatus
from openvideosearch_core.models.video_summary import VideoSummary
from openvideosearch_core.storage_paths import progress_channel, segments_key, transcript_key
from pymilvus import MilvusClient

from .stages.asr import run_asr_stage
from .stages.asr_chunking import ffprobe_duration
from .stages.caption_image import run_caption_image_stage
from .stages.embedding import run_embedding_stage
from .stages.frames import run_frames_stage
from .stages.segment_enrich import run_audio_segment_stage, run_segment_enrich_stage
from .stages.transcode import run_transcode_stage
from .stages.video_summary import persist_summary, run_video_summary_stage

log = structlog.get_logger()


async def _run_stage(name: str, fn, *args, **kwargs):
    """Call a pipeline stage function, tagging any exception with the stage name."""
    try:
        return await fn(*args, **kwargs)
    except Exception as exc:
        exc._pipeline_stage = name  # type: ignore[attr-defined]
        raise RuntimeError(f"[{name}] {type(exc).__name__}: {exc}") from exc


async def _run_timed(stage: str, media_id: str, fn, *args, **kwargs):
    t = time.perf_counter()
    result = await _run_stage(stage, fn, *args, **kwargs)
    ms = round((time.perf_counter() - t) * 1000)
    log.info("stage_complete", stage=stage, media_id=str(media_id), duration_ms=ms)
    return result


class IngestionDAG:
    """Dispatches per-kind ingestion pipelines (video, audio, image).

    Progress events published to Redis channel "media:{media_id}:progress".
    """

    def __init__(
        self,
        asr: AsrBackend,
        storage: StorageBackend,
        vlm: VLMBackend,
        embedder: EmbedderBackend,
        milvus: MilvusClient,
        redis_client: aioredis.Redis,
        language: str = "en",
    ) -> None:
        self._asr = asr
        self._language = language
        self._storage = storage
        self._vlm = vlm
        self._embedder = embedder
        self._milvus = milvus
        self._redis = redis_client

    async def run(
        self,
        media_id: str,
        media_s3_key: str,
        kind: str,
        duration_sec: float,
        *,
        on_stage_complete=None,
    ) -> VideoSummary:
        """Execute the pipeline for the given media kind, returning a VideoSummary."""

        async def progress(status: IngestionStatus, stage: str, message: str = "") -> None:
            payload = json.dumps({"status": status.value, "stage": stage, "message": message})
            await self._redis.publish(progress_channel(media_id), payload)
            log.info(
                "pipeline_progress",
                media_id=str(media_id),
                kind=kind,
                stage=stage,
                status=status.value,
                message=message,
            )

        async def notify(stage: str) -> None:
            if on_stage_complete is not None:
                await on_stage_complete(stage)

        try:
            if kind == "image":
                summary = await self._run_image(media_id, media_s3_key, progress, notify)
            elif kind == "audio":
                summary = await self._run_audio(
                    media_id, media_s3_key, duration_sec, progress, notify
                )
            else:
                summary = await self._run_video(
                    media_id, media_s3_key, duration_sec, progress, notify
                )
            await progress(IngestionStatus.ready, "done", "Ingestion complete.")
            return summary
        except Exception as exc:
            stage = getattr(exc, "_pipeline_stage", "unknown")
            await progress(IngestionStatus.failed, "error", str(exc))
            log.exception("pipeline_failed", media_id=str(media_id), stage=stage, error=str(exc))
            raise

    # ── Per-kind pipelines ───────────────────────────────────────────────────

    async def _run_video(
        self, media_id: str, media_s3_key: str, duration_sec: float, progress, notify
    ) -> VideoSummary:
        # Stage 0 — Transcode
        await progress(IngestionStatus.processing, "transcode", "Transcoding video...")
        media_s3_key = await _run_timed(
            "transcode", media_id, run_transcode_stage, media_id, media_s3_key, self._storage
        )
        await notify("transcode")

        # Stage 1 — ASR. Video tolerates no/empty speech (allow_empty): a silent clip, a
        # no-audio-track video, or game/music-only footage is indexed visual-only rather than
        # failing. (Audio kind keeps fail-loud — see _run_audio.)
        await progress(IngestionStatus.transcribing, "asr", "Running ASR...")
        words = await _run_timed(
            "asr",
            media_id,
            run_asr_stage,
            media_id,
            media_s3_key,
            self._asr,
            self._storage,
            language=self._language,
            allow_empty=True,
        )
        await self._persist_asr(media_id, words)
        if not words:
            await progress(
                IngestionStatus.transcribing, "asr", "No speech detected — indexing visuals only."
            )
        await notify("asr")

        # Ground-truth duration from the (transcoded) source — reliable even when there is no
        # speech to derive a timeline from, and covers any visual tail after the last word.
        src_url = await self._storage.presigned_get_url(media_s3_key, internal=True)
        probed = await _run_timed(
            "probe_duration", media_id, asyncio.to_thread, ffprobe_duration, src_url
        )
        media_duration = max(probed, words[-1].end_sec if words else 0.0)

        # Stage 3 — Frames (stage uploads manifest.json itself)
        await progress(IngestionStatus.extracting_frames, "frames", "Extracting frames...")
        frame_manifest = await _run_timed(
            "frames", media_id, run_frames_stage, media_id, media_s3_key, self._storage
        )
        await notify("frames")

        # Stage 4 — Segment & Enrich
        await progress(
            IngestionStatus.segmenting, "segment_enrich", "Segmenting and enriching with VLM..."
        )
        segments = await _run_timed(
            "segment_enrich",
            media_id,
            run_segment_enrich_stage,
            media_id,
            words,
            frame_manifest,
            self._vlm,
            self._storage,
            media_duration,
        )
        await self._persist_segments(media_id, segments)
        await notify("segmenting")

        # Stage 5 — Embedding
        await progress(IngestionStatus.embedding, "embedding", "Embedding into Milvus...")
        segments = await _run_timed(
            "embedding",
            media_id,
            run_embedding_stage,
            media_id,
            "video",
            segments,
            self._embedder,
            self._milvus,
        )
        await self._persist_segments(media_id, segments)
        await notify("embedding")

        # Stage 6 — Hierarchical summary. media_duration (probed above) is the ground truth;
        # the client-supplied value is often 0.0 (presigned upload before the browser probed it).
        await progress(IngestionStatus.video_summary, "video_summary", "Building video summary...")
        summary = await _run_timed(
            "video_summary",
            media_id,
            run_video_summary_stage,
            media_id,
            segments,
            media_duration,
            self._vlm,
            self._storage,
        )
        await notify("video_summary")
        return summary

    async def _run_audio(
        self, media_id: str, media_s3_key: str, duration_sec: float, progress, notify
    ) -> VideoSummary:
        # Stage 1 — ASR (extracts audio + transcribes; no transcode/frames)
        await progress(IngestionStatus.transcribing, "asr", "Running ASR...")
        words = await _run_timed(
            "asr",
            media_id,
            run_asr_stage,
            media_id,
            media_s3_key,
            self._asr,
            self._storage,
            language=self._language,
        )
        await self._persist_asr(media_id, words)
        await notify("asr")

        # Stage 4' — Transcript-only segmentation (no VLM, no frames)
        await progress(IngestionStatus.segmenting, "segment", "Segmenting transcript...")
        segments = await _run_timed("segment", media_id, run_audio_segment_stage, media_id, words)
        await self._persist_segments(media_id, segments)
        await notify("segmenting")

        # Stage 5 — Embedding
        await progress(IngestionStatus.embedding, "embedding", "Embedding into Milvus...")
        segments = await _run_timed(
            "embedding",
            media_id,
            run_embedding_stage,
            media_id,
            "audio",
            segments,
            self._embedder,
            self._milvus,
        )
        await self._persist_segments(media_id, segments)
        await notify("embedding")

        # Stage 6 — Hierarchical summary (works from transcript windows)
        actual_duration = words[-1].end_sec if words else duration_sec
        await progress(IngestionStatus.video_summary, "video_summary", "Building summary...")
        summary = await _run_timed(
            "video_summary",
            media_id,
            run_video_summary_stage,
            media_id,
            segments,
            actual_duration,
            self._vlm,
            self._storage,
        )
        await notify("video_summary")
        return summary

    async def _run_image(self, media_id: str, image_s3_key: str, progress, notify) -> VideoSummary:
        # Stage — Caption (VLM description + OCR) → single segment
        await progress(IngestionStatus.processing, "caption", "Describing image...")
        segments, caption = await _run_timed(
            "caption",
            media_id,
            run_caption_image_stage,
            media_id,
            image_s3_key,
            self._vlm,
            self._storage,
        )
        await self._persist_segments(media_id, segments)
        await notify("caption")

        # Stage — Embedding (single row)
        await progress(IngestionStatus.embedding, "embedding", "Embedding into Milvus...")
        segments = await _run_timed(
            "embedding",
            media_id,
            run_embedding_stage,
            media_id,
            "image",
            segments,
            self._embedder,
            self._milvus,
        )
        await notify("embedding")

        # Trivial summary — the caption is the global summary; no windows/chapters.
        summary = VideoSummary(media_id=media_id, duration_sec=0.0, global_summary=caption)
        await persist_summary(media_id, summary, self._storage)
        return summary

    # ── Intermediate result persistence ─────────────────────────────────────

    async def _persist_asr(self, media_id: str, words) -> None:
        data = json.dumps([w.model_dump(mode="json") for w in words]).encode()
        await self._storage.put(transcript_key(media_id), data, "application/json")

    async def _persist_segments(self, media_id: str, segments) -> None:
        data = json.dumps([s.model_dump(mode="json") for s in segments]).encode()
        await self._storage.put(segments_key(media_id), data, "application/json")
