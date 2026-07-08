"""arq worker — runs ingestion jobs from the Redis queue in a separate process.

Start with: arq api.worker.WorkerSettings
"""

import redis.asyncio as aioredis
from arq.connections import RedisSettings
from openvideosearch_core.config import get_settings
from pymilvus import MilvusClient

from .backends.factory import (
    build_asr_backend,
    build_embedder_backend,
    build_storage_backend,
    build_vlm_backend,
)
from .db.repositories.media import MediaRepository
from .db.session import build_engine, build_session_factory
from .services.ingestion import trigger_ingestion

_settings = get_settings()


async def startup(ctx: dict) -> None:
    ctx["storage"] = build_storage_backend(_settings)
    ctx["asr"] = build_asr_backend(_settings)
    ctx["vlm"] = build_vlm_backend(_settings)
    ctx["embedder"] = build_embedder_backend(_settings)
    ctx["milvus"] = MilvusClient(
        uri=_settings.milvus_uri,
        token=_settings.milvus_token or None,
    )
    ctx["redis"] = aioredis.from_url(_settings.redis_url)
    engine = build_engine(_settings.database_url)
    ctx["session_factory"] = build_session_factory(engine)
    ctx["engine"] = engine
    # Sweep media stuck in an in-progress status. This belongs HERE, not in the API's
    # lifespan: the pipeline runs in this process, so in-flight media are truly dead
    # only when THIS process restarts (max_tries=1 — an interrupted job is not retried).
    # Sweeping at API startup falsely failed media the worker was still processing.
    async with ctx["session_factory"]() as session:
        await MediaRepository(session).reset_stale_media()


async def shutdown(ctx: dict) -> None:
    if "redis" in ctx:
        await ctx["redis"].aclose()
    if "milvus" in ctx:
        ctx["milvus"].close()
    if "engine" in ctx:
        await ctx["engine"].dispose()


async def run_ingestion(
    ctx: dict,
    *,
    media_id: str,
    media_s3_key: str,
    kind: str = "video",
    duration_sec: float = 0.0,
    language: str = "en",
) -> None:
    await trigger_ingestion(
        media_id=media_id,
        media_s3_key=media_s3_key,
        kind=kind,
        duration_sec=duration_sec,
        language=language,
        redis=ctx["redis"],
        storage=ctx["storage"],
        asr=ctx["asr"],
        vlm=ctx["vlm"],
        embedder=ctx["embedder"],
        milvus=ctx["milvus"],
        session_factory=ctx["session_factory"],
    )


class WorkerSettings:
    functions = [run_ingestion]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(_settings.redis_url)
    # Cap concurrent ingestions (arq's default 10 overran the host). The binding constraint is
    # RAM, not CPU — each job holds ffmpeg transcode + decoded frames in memory — so this is
    # env-tunable via INGEST_MAX_CONCURRENT_VIDEOS: keep it low (2–3) on a memory-constrained
    # box, raise it on a big server. ASR stays single-lane behind the sidecar's inference lock.
    max_jobs = _settings.ingest_max_concurrent_videos
    # Ingesting a long video (transcode + ASR + per-segment VLM calls) takes far longer
    # than arq's 300s default job timeout — a 14-min video died in transcode alone.
    # Budget for the 8h upload ceiling.
    job_timeout = 6 * 3600
    # A retry re-runs the whole pipeline and re-bills every cloud ASR/VLM call; the DAG
    # already fail-louds and marks the media failed. One attempt only.
    max_tries = 1
    # Job results are unused (status lives in the DB). Keeping them would also make the
    # per-media _job_id dedup key linger after completion, blocking a legitimate
    # re-ingestion for the retention window. 0 = dedup only while queued or running.
    keep_result = 0
