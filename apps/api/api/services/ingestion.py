# apps/api/services/ingestion.py
"""Ingestion service — triggers the per-kind ingestion DAG as a background task."""

import json
import logging

import redis.asyncio as aioredis
from openvideosearch_core.backends.asr import AsrBackend
from openvideosearch_core.backends.embedder import EmbedderBackend
from openvideosearch_core.backends.storage import StorageBackend
from openvideosearch_core.backends.vlm import VLMBackend
from openvideosearch_core.storage_paths import frame_manifest_key
from pymilvus import MilvusClient
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlmodel.ext.asyncio.session import AsyncSession

from api.db.repositories.media import MediaRepository

logger = logging.getLogger(__name__)

# Persisted media.status after each completed stage = the status of the stage that runs NEXT,
# kept in lockstep with the IngestionStatus values the DAG publishes to Redis so the live SSE
# status and the reload-from-DB status agree (e.g. after ASR the next stage is frame extraction).
_STAGE_TO_STATUS: dict[str, dict[str, str]] = {
    "video": {
        "transcode": "transcribing",
        "asr": "extracting_frames",
        "frames": "segmenting",
        "segmenting": "embedding",
        "embedding": "video_summary",
    },
    "audio": {
        "asr": "transcribing",
        "segmenting": "embedding",
        "embedding": "video_summary",
    },
    "image": {
        "caption": "embedding",
        "embedding": "video_summary",
    },
}

# Stages after which the thumbnail can be derived from the frame manifest.
_THUMBNAIL_STAGES = {"frames", "caption"}


async def trigger_ingestion(
    media_id: str,
    media_s3_key: str,
    kind: str,
    duration_sec: float,
    *,
    language: str = "en",
    redis: aioredis.Redis,
    storage: StorageBackend,
    asr: AsrBackend,
    vlm: VLMBackend,
    embedder: EmbedderBackend,
    milvus: MilvusClient,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Run the per-kind ingestion DAG. Called as an arq worker job."""
    from api.services.pipeline.dag import IngestionDAG

    async with session_factory() as session:
        media_repo = MediaRepository(session)

        # The media may have been deleted between enqueue and now (e.g. the user deleted it while
        # the job sat in the queue). Check FIRST: inserting a pipeline_run for a missing media_item
        # trips the foreign key (pipeline_run_media_id_fkey) and crashes the job before its handler.
        if await media_repo.get(media_id) is None:
            logger.info("Media %s deleted before ingestion started, skipping", media_id)
            return

        run = await media_repo.create_pipeline_run(media_id)
        await media_repo.update_status(media_id, "processing")

        dag = IngestionDAG(
            asr=asr,
            language=language,
            storage=storage,
            vlm=vlm,
            embedder=embedder,
            milvus=milvus,
            redis_client=redis,
        )

        stage_to_status = _STAGE_TO_STATUS.get(kind, _STAGE_TO_STATUS["video"])

        # Thumbnail: first scene-change frame (or first entry) of the frame manifest.
        async def _set_thumbnail_from_manifest() -> None:
            try:
                raw = await storage.get(frame_manifest_key(media_id))
                manifest = json.loads(raw)
                if not manifest:
                    return
                scene = next((m for m in manifest if m.get("type") == "scene_change"), None)
                chosen = scene or manifest[0]
                await media_repo.update_thumbnail_key(media_id, chosen["key"])
            except Exception:
                pass

        try:

            async def _on_stage_complete(stage: str) -> None:
                if await media_repo.get(media_id) is None:
                    raise RuntimeError(f"Media {media_id} was deleted mid-ingestion")
                await media_repo.record_stage(run.id, stage)
                next_status = stage_to_status.get(stage)
                if next_status:
                    await media_repo.update_status(media_id, next_status)
                if stage in _THUMBNAIL_STAGES:
                    await _set_thumbnail_from_manifest()

            video_summary = await dag.run(
                media_id,
                media_s3_key,
                kind,
                duration_sec,
                on_stage_complete=_on_stage_complete,
            )

            await media_repo.save_video_summary(
                media_id=media_id,
                global_summary=video_summary.global_summary,
                duration_sec=video_summary.duration_sec,
                chapters=[c.model_dump() for c in video_summary.chapters],
            )
            if video_summary.duration_sec > 0:
                await media_repo.update_duration(media_id, video_summary.duration_sec)

            await media_repo.complete_pipeline_run(run.id)
            await media_repo.update_status(media_id, "ready")
            logger.info("Ingestion complete for media_id=%s (kind=%s)", media_id, kind)

        except Exception as exc:
            still_exists = await media_repo.get(media_id) is not None
            if still_exists:
                await media_repo.complete_pipeline_run(run.id, error=str(exc))
                await media_repo.update_status(media_id, "failed", error_message=str(exc))
                logger.exception("Ingestion failed for media_id=%s (kind=%s)", media_id, kind)
            else:
                # Deleted mid-ingestion (the user deleted it): NOT a failure — stop quietly and
                # drop any vectors this run wrote after the delete's own cleanup ran. Logging this
                # as an exception (with a traceback) wrongly looks like a crash, so log INFO.
                try:
                    milvus.delete(collection_name="segments", filter=f'media_id == "{media_id}"')
                except Exception:
                    pass
                logger.info("Ingestion stopped for media_id=%s — deleted mid-ingestion", media_id)
