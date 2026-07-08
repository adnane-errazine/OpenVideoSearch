"""Media (video/audio/image) upload + ingestion status endpoints."""

import asyncio
import json
import logging

from arq.jobs import Job, JobStatus
from fastapi import APIRouter, Depends, HTTPException, Request, status
from openvideosearch_core.ids import generate_id
from openvideosearch_core.models.ingestion_status import IngestionStatus
from openvideosearch_core.models.transcript import TranscriptWord
from openvideosearch_core.storage_paths import (
    frames_prefix,
    progress_channel,
    segments_key,
    summary_key,
    transcript_key,
)
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from ..db.repositories.collection import CollectionRepository
from ..db.repositories.media import MediaRepository
from ..deps import get_collection_repo, get_current_user_id, get_media_repo
from ..errors import ResourceNotFoundError, ValidationError

router = APIRouter()
logger = logging.getLogger(__name__)


def infer_kind(content_type: str) -> str:
    """Map an upload content type to a media kind."""
    ct = (content_type or "").lower()
    if ct.startswith("image/"):
        return "image"
    if ct.startswith("audio/"):
        return "audio"
    return "video"


async def _get_thumbnail_url(storage, key: str | None) -> str | None:
    if not key:
        return None
    try:
        return await storage.presigned_get_url(key, expires_in=3600)
    except Exception:
        return None


def _check_ownership(resource_user_id: str | None, caller_user_id: str, resource_id: str) -> None:
    """Raise 404 if the caller does not own the resource."""
    if resource_user_id != caller_user_id:
        raise ResourceNotFoundError(resource_id, "Media")


class UploadRequest(BaseModel):
    filename: str
    content_type: str = "video/mp4"
    file_size_bytes: int = 0
    language: str = "en"


class UploadResponse(BaseModel):
    media_id: str
    presigned_url: str
    s3_key: str
    kind: str
    language: str


class BatchUploadItem(BaseModel):
    filename: str
    content_type: str = "application/octet-stream"
    language: str = "en"


class BatchUploadRequest(BaseModel):
    items: list[BatchUploadItem]


class CompleteUploadBody(BaseModel):
    s3_key: str
    duration_sec: float = 0.0
    language: str = "en"


async def _provision_upload(
    *,
    filename: str,
    content_type: str,
    language: str,
    storage,
    media_repo: MediaRepository,
    user_id: str,
) -> UploadResponse:
    """Create a media record and return a presigned PUT URL for direct upload."""
    if not filename:
        raise ValidationError("Filename cannot be empty", "filename is empty")

    kind = infer_kind(content_type)
    media_id = generate_id()
    s3_key = f"media/{media_id}/source/{filename}"

    presigned_url = await storage.presigned_put_url(s3_key, expires_in=3600)

    await media_repo.create(
        media_id=media_id,
        kind=kind,
        title=filename,
        s3_key=s3_key,
        language=language if kind != "image" else None,
        user_id=user_id,
    )

    return UploadResponse(
        media_id=media_id,
        presigned_url=presigned_url,
        s3_key=s3_key,
        kind=kind,
        language=language,
    )


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def request_upload(
    body: UploadRequest,
    request: Request,
    media_repo: MediaRepository = Depends(get_media_repo),
    user_id: str = Depends(get_current_user_id),
) -> UploadResponse:
    """Step 1: return a presigned PUT URL. Browser uploads directly to MinIO/R2."""
    if body.file_size_bytes < 0:
        raise ValidationError(
            "File size cannot be negative",
            f"file_size_bytes is {body.file_size_bytes}",
        )
    return await _provision_upload(
        filename=body.filename,
        content_type=body.content_type,
        language=body.language,
        storage=request.app.state.storage,
        media_repo=media_repo,
        user_id=user_id,
    )


@router.post(
    "/upload/batch",
    response_model=list[UploadResponse],
    status_code=status.HTTP_201_CREATED,
)
async def request_upload_batch(
    body: BatchUploadRequest,
    request: Request,
    media_repo: MediaRepository = Depends(get_media_repo),
    user_id: str = Depends(get_current_user_id),
) -> list[UploadResponse]:
    """Provision many uploads at once — e.g. dumping a phone gallery of images."""
    if not body.items:
        raise ValidationError("No items to upload", "batch items list is empty")
    storage = request.app.state.storage
    results: list[UploadResponse] = []
    for item in body.items:
        results.append(
            await _provision_upload(
                filename=item.filename,
                content_type=item.content_type,
                language=item.language,
                storage=storage,
                media_repo=media_repo,
                user_id=user_id,
            )
        )
    return results


@router.post("/{media_id}/complete")
async def complete_upload(
    media_id: str,
    body: CompleteUploadBody,
    request: Request,
    media_repo: MediaRepository = Depends(get_media_repo),
    user_id: str = Depends(get_current_user_id),
):
    media = await media_repo.get(media_id)
    if media is None:
        raise ResourceNotFoundError(media_id, "Media")
    _check_ownership(media.user_id, user_id, media_id)

    if body.duration_sec < 0:
        raise ValidationError(
            "Duration cannot be negative",
            f"duration_sec is {body.duration_sec}",
        )

    if body.duration_sec > 0:
        await media_repo.update_duration(media_id, body.duration_sec)

    # _job_id dedups per media: enqueue_job returns None when this media is already
    # queued or mid-pipeline, instead of stacking a duplicate full run (double VLM/ASR
    # billing, starved worker slots). keep_result=0 in WorkerSettings frees the id on
    # completion, so a later legitimate re-ingestion still works.
    job = await request.app.state.arq_pool.enqueue_job(
        "run_ingestion",
        media_id=media_id,
        media_s3_key=body.s3_key,
        kind=media.kind,
        duration_sec=body.duration_sec,
        language=body.language,
        _job_id=f"ingest:{media_id}",
    )
    if job is None:
        return {"media_id": media_id, "status": "already_queued"}
    return {"media_id": media_id, "status": "ingestion_started"}


@router.get("/{media_id}/status")
async def media_status_stream(
    media_id: str,
    request: Request,
    media_repo: MediaRepository = Depends(get_media_repo),
    user_id: str = Depends(get_current_user_id),
) -> EventSourceResponse:
    """SSE stream of ingestion progress events (owner-scoped, like every other by-id route)."""
    media = await media_repo.get(media_id)
    if media is None:
        raise ResourceNotFoundError(media_id, "Media")
    _check_ownership(media.user_id, user_id, media_id)
    redis_client = request.app.state.redis

    async def event_generator():
        pubsub = redis_client.pubsub()
        channel = progress_channel(media_id)
        await pubsub.subscribe(channel)

        try:
            async for message in pubsub.listen():
                if message["type"] == "message":
                    data = message["data"]
                    if isinstance(data, bytes):
                        data = data.decode()
                    yield {"data": data}

                    parsed = json.loads(data)
                    if parsed.get("status") in (
                        IngestionStatus.ready.value,
                        IngestionStatus.failed.value,
                    ):
                        break
        finally:
            await pubsub.unsubscribe(channel)

    return EventSourceResponse(event_generator())


def _media_payload(media, thumb: str | None) -> dict:
    return {
        "id": media.id,
        "kind": media.kind,
        "title": media.title,
        "s3_key": media.s3_key,
        "duration_sec": media.duration_sec,
        "language": media.language,
        "status": media.status,
        "error_message": media.error_message,
        "user_id": media.user_id,
        "created_at": media.created_at,
        "updated_at": media.updated_at,
        "thumbnail_url": thumb,
    }


@router.get("")
async def list_media(
    request: Request,
    kind: str | None = None,
    media_repo: MediaRepository = Depends(get_media_repo),
    user_id: str = Depends(get_current_user_id),
):
    items = await media_repo.list_all(user_id=user_id, kind=kind)
    storage = request.app.state.storage
    thumbnail_urls = await asyncio.gather(
        *[_get_thumbnail_url(storage, m.thumbnail_s3_key) for m in items]
    )
    return [_media_payload(media, thumb) for media, thumb in zip(items, thumbnail_urls)]


@router.get("/{media_id}")
async def get_media(
    media_id: str,
    media_repo: MediaRepository = Depends(get_media_repo),
    user_id: str = Depends(get_current_user_id),
):
    media = await media_repo.get(media_id)
    if media is None:
        raise ResourceNotFoundError(media_id, "Media")
    _check_ownership(media.user_id, user_id, media_id)
    latest_run = await media_repo.get_latest_run(media_id)
    return {"media": _media_payload(media, None), "latest_run": latest_run}


@router.get("/{media_id}/stream-url")
async def get_stream_url(
    media_id: str,
    request: Request,
    media_repo: MediaRepository = Depends(get_media_repo),
    user_id: str = Depends(get_current_user_id),
):
    media = await media_repo.get(media_id)
    if media is None:
        raise ResourceNotFoundError(media_id, "Media")
    _check_ownership(media.user_id, user_id, media_id)
    url = await request.app.state.storage.presigned_get_url(media.s3_key, expires_in=3600)
    return {"url": url, "expires_in": 3600}


@router.get("/{media_id}/briefing")
async def get_briefing(
    media_id: str,
    media_repo: MediaRepository = Depends(get_media_repo),
    user_id: str = Depends(get_current_user_id),
):
    media = await media_repo.get(media_id)
    if media is None:
        raise ResourceNotFoundError(media_id, "Media")
    _check_ownership(media.user_id, user_id, media_id)
    vs = await media_repo.get_video_summary(media_id)
    if vs is None:
        raise HTTPException(status_code=404, detail="Summary not ready yet")
    return vs


@router.get("/{media_id}/transcript")
async def get_transcript(
    media_id: str,
    request: Request,
    media_repo: MediaRepository = Depends(get_media_repo),
    user_id: str = Depends(get_current_user_id),
):
    media = await media_repo.get(media_id)
    if media is None:
        raise ResourceNotFoundError(media_id, "Media")
    _check_ownership(media.user_id, user_id, media_id)

    try:
        raw = await request.app.state.storage.get(transcript_key(media_id))
    except Exception:
        raise HTTPException(status_code=404, detail="Transcript not available")

    return [TranscriptWord(**w) for w in json.loads(raw)]


@router.get("/{media_id}/runs")
async def get_runs(
    media_id: str,
    media_repo: MediaRepository = Depends(get_media_repo),
    user_id: str = Depends(get_current_user_id),
):
    media = await media_repo.get(media_id)
    if media is None:
        raise ResourceNotFoundError(media_id, "Media")
    _check_ownership(media.user_id, user_id, media_id)
    return await media_repo.get_runs(media_id)


class UpdateMediaBody(BaseModel):
    title: str | None = None


@router.patch("/{media_id}")
async def update_media(
    media_id: str,
    body: UpdateMediaBody,
    media_repo: MediaRepository = Depends(get_media_repo),
    user_id: str = Depends(get_current_user_id),
):
    existing = await media_repo.get(media_id)
    if existing is None:
        raise ResourceNotFoundError(media_id, "Media")
    _check_ownership(existing.user_id, user_id, media_id)
    if body.title is not None:
        media = await media_repo.update_title(media_id, body.title.strip())
        return media
    raise ValidationError("Nothing to update", "request body has no recognized fields")


@router.delete("/{media_id}", status_code=204)
async def delete_media(
    media_id: str,
    request: Request,
    media_repo: MediaRepository = Depends(get_media_repo),
    collection_repo: CollectionRepository = Depends(get_collection_repo),
    user_id: str = Depends(get_current_user_id),
):
    media = await media_repo.get(media_id)
    if media is None:
        raise ResourceNotFoundError(media_id, "Media")
    _check_ownership(media.user_id, user_id, media_id)
    await collection_repo.remove_media_from_all(media_id)
    await media_repo.delete_pipeline_runs(media_id)
    await media_repo.delete_video_summary(media_id)
    await media_repo.delete(media_id)

    storage = request.app.state.storage
    milvus = request.app.state.milvus

    try:
        await storage.delete_prefix(f"media/{media_id}/")
    except Exception as exc:
        logger.debug("storage cleanup skipped for %s: %s", media_id, exc)
    try:
        milvus.delete(collection_name="segments", filter=f'media_id == "{media_id}"')
    except Exception as exc:
        logger.debug("milvus cleanup skipped for %s: %s", media_id, exc)


@router.post("/{media_id}/retry", status_code=202)
async def retry_ingestion(
    media_id: str,
    request: Request,
    media_repo: MediaRepository = Depends(get_media_repo),
    user_id: str = Depends(get_current_user_id),
):
    media = await media_repo.get(media_id)
    if media is None:
        raise ResourceNotFoundError(media_id, "Media")
    _check_ownership(media.user_id, user_id, media_id)

    # Refuse while an ingestion is already queued or running — BEFORE the cleanup below,
    # which would otherwise purge the artifacts a live pipeline is still writing. (The
    # _job_id on enqueue dedups too, but by then the damage would be done.)
    existing = Job(f"ingest:{media_id}", request.app.state.arq_pool)
    if await existing.status() in (JobStatus.deferred, JobStatus.queued, JobStatus.in_progress):
        raise HTTPException(
            status_code=409, detail="An ingestion for this media is already in progress."
        )

    # Purge derived artifacts before re-running, else a retry duplicates Milvus vectors (segment ids
    # are regenerated each run, so a stale embedding isn't overwritten). Keep the source video
    # (media.s3_key) — no re-upload — and the shared frames/ASR cache (so the re-run is fast).
    storage = request.app.state.storage
    milvus = request.app.state.milvus
    for key in (transcript_key(media_id), segments_key(media_id), summary_key(media_id)):
        try:
            await storage.delete(key)
        except Exception as exc:
            logger.debug("retry cleanup skipped for %s: %s", key, exc)
    try:
        await storage.delete_prefix(frames_prefix(media_id))
    except Exception as exc:
        logger.debug("retry frames cleanup skipped for %s: %s", media_id, exc)
    try:
        milvus.delete(collection_name="segments", filter=f'media_id == "{media_id}"')
    except Exception as exc:
        logger.debug("retry milvus cleanup skipped for %s: %s", media_id, exc)
    await media_repo.delete_video_summary(media_id)
    await media_repo.update_status(media_id, "processing")

    await request.app.state.arq_pool.enqueue_job(
        "run_ingestion",
        media_id=media_id,
        media_s3_key=media.s3_key,
        kind=media.kind,
        duration_sec=media.duration_sec,
        language=media.language or "en",
        _job_id=f"ingest:{media_id}",
    )
    return {"media_id": media_id, "status": "ingestion_started"}
