"""MediaRepository — DB access for the media (video/audio/image) and insights domain."""

from datetime import UTC, datetime
from typing import Any

from openvideosearch_core.models.ingestion_status import IngestionStatus
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from ...errors import DatabaseError
from ..models import MediaItem, PipelineRun, VideoSummaryRecord


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class MediaRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    # ── Media ─────────────────────────────────────────────────────────────────

    async def create(
        self,
        title: str,
        s3_key: str,
        user_id: str,
        kind: str = "video",
        duration_sec: float = 0.0,
        language: str | None = None,
        media_id: str | None = None,
    ) -> MediaItem:
        media = MediaItem(
            **({"id": media_id} if media_id else {}),
            kind=kind,
            title=title,
            s3_key=s3_key,
            duration_sec=duration_sec,
            language=language,
            user_id=user_id,
        )
        self._s.add(media)
        await self._s.commit()
        await self._s.refresh(media)
        return media

    async def get(self, media_id: str) -> MediaItem | None:
        try:
            return await self._s.get(MediaItem, media_id)
        except Exception as e:
            raise DatabaseError(f"Failed to get media {media_id}: {e}. Check database service.")

    async def list_all(self, user_id: str, kind: str | None = None) -> list[MediaItem]:
        try:
            stmt = select(MediaItem).where(MediaItem.user_id == user_id)
            if kind is not None:
                stmt = stmt.where(MediaItem.kind == kind)
            result = await self._s.exec(stmt.order_by(MediaItem.created_at.desc()))
            return list(result.all())
        except Exception as e:
            raise DatabaseError(f"Failed to list media: {e}. Check database service.")

    async def list_by_ids(self, media_ids: list[str], user_id: str) -> list[MediaItem]:
        """Return the caller's media for the given ids in ONE query (no per-id round trips).

        Owner-scoped: items not owned by user_id are excluded, mirroring the per-item guard
        used by corpus resolution. Order is unspecified; callers that need membership order
        re-sort by their own id list.
        """
        if not media_ids:
            return []
        try:
            result = await self._s.exec(
                select(MediaItem).where(
                    MediaItem.id.in_(media_ids),
                    MediaItem.user_id == user_id,
                )
            )
            return list(result.all())
        except Exception as e:
            raise DatabaseError(f"Failed to list media by ids: {e}. Check database service.")

    async def update_thumbnail_key(self, media_id: str, key: str) -> None:
        await self._update(media_id, thumbnail_s3_key=key)

    async def update_duration(self, media_id: str, duration_sec: float) -> MediaItem | None:
        return await self._update(media_id, duration_sec=duration_sec)

    async def update_title(self, media_id: str, title: str) -> MediaItem | None:
        return await self._update(media_id, title=title)

    async def update_status(
        self, media_id: str, status: str, error_message: str | None = None
    ) -> MediaItem | None:
        fields: dict = {"status": status}
        if error_message is not None:
            fields["error_message"] = error_message
        return await self._update(media_id, **fields)

    async def _update(self, media_id: str, **fields) -> MediaItem | None:
        media = await self.get(media_id)
        if media is None:
            return None
        for k, v in fields.items():
            setattr(media, k, v)
        media.updated_at = _now()
        self._s.add(media)
        await self._s.commit()
        await self._s.refresh(media)
        return media

    # ── Pipeline ──────────────────────────────────────────────────────────────

    async def create_pipeline_run(self, media_id: str) -> PipelineRun:
        run = PipelineRun(media_id=media_id)
        self._s.add(run)
        await self._s.commit()
        await self._s.refresh(run)
        return run

    async def record_stage(self, run_id: str, stage: str) -> PipelineRun | None:
        """Record that a stage has been completed."""
        run = await self._s.get(PipelineRun, run_id)
        if run is None:
            return None
        run.current_stage = stage
        if stage not in run.stages_run:
            run.stages_run = [*run.stages_run, stage]
        self._s.add(run)
        await self._s.commit()
        await self._s.refresh(run)
        return run

    async def complete_pipeline_run(
        self, run_id: str, error: str | None = None
    ) -> PipelineRun | None:
        run = await self._s.get(PipelineRun, run_id)
        if run is None:
            return None
        run.status = "failed" if error else "completed"
        run.error_message = error
        run.completed_at = _now()
        self._s.add(run)
        await self._s.commit()
        await self._s.refresh(run)
        return run

    # ── VideoSummary ──────────────────────────────────────────────────────────

    async def save_video_summary(
        self,
        media_id: str,
        global_summary: str,
        duration_sec: float,
        chapters: list[Any],
    ) -> VideoSummaryRecord:
        # Upsert in a single transaction: update the existing row in place if present, else
        # insert. (The old delete-then-insert committed twice and could lose the summary if the
        # process died in between.)
        existing = await self.get_video_summary(media_id)
        if existing is not None:
            existing.global_summary = global_summary
            existing.duration_sec = duration_sec
            existing.chapters = chapters
            self._s.add(existing)
            await self._s.commit()
            await self._s.refresh(existing)
            return existing

        vs = VideoSummaryRecord(
            media_id=media_id,
            global_summary=global_summary,
            duration_sec=duration_sec,
            chapters=chapters,
        )
        self._s.add(vs)
        await self._s.commit()
        await self._s.refresh(vs)
        return vs

    async def get_video_summary(self, media_id: str) -> VideoSummaryRecord | None:
        result = await self._s.exec(
            select(VideoSummaryRecord).where(VideoSummaryRecord.media_id == media_id)
        )
        return result.first()

    # ── Pipeline runs query ────────────────────────────────────────────────────

    async def get_runs(self, media_id: str) -> list[PipelineRun]:
        result = await self._s.exec(
            select(PipelineRun)
            .where(PipelineRun.media_id == media_id)
            .order_by(PipelineRun.started_at.desc())
        )
        return list(result.all())

    async def get_latest_run(self, media_id: str) -> PipelineRun | None:
        result = await self._s.exec(
            select(PipelineRun)
            .where(PipelineRun.media_id == media_id)
            .order_by(PipelineRun.started_at.desc())
        )
        return result.first()

    async def delete_pipeline_runs(self, media_id: str) -> None:
        """Delete all pipeline runs for a media item."""
        runs = await self.get_runs(media_id)
        for run in runs:
            await self._s.delete(run)
        await self._s.commit()

    async def delete_video_summary(self, media_id: str) -> None:
        """Delete the media item's summary rows. video_summary FKs media_item, so these must
        go before the media_item row or the delete trips the foreign key."""
        result = await self._s.exec(
            select(VideoSummaryRecord).where(VideoSummaryRecord.media_id == media_id)
        )
        for row in result.all():
            await self._s.delete(row)
        await self._s.commit()

    async def reset_stale_media(self) -> None:
        in_progress = {
            IngestionStatus.processing,
            IngestionStatus.transcribing,
            IngestionStatus.extracting_frames,
            IngestionStatus.segmenting,
            IngestionStatus.embedding,
            IngestionStatus.video_summary,
        }
        result = await self._s.exec(select(MediaItem).where(MediaItem.status.in_(in_progress)))
        for media in result.all():
            media.status = "failed"
            # Give the UI a reason instead of a bare "failed" (issue 6): these were mid-pipeline
            # when the server (re)started, so their worker job was orphaned. Re-ingest to retry.
            media.error_message = "Interrupted by a server restart while still processing."
            media.updated_at = _now()
            self._s.add(media)
        await self._s.commit()

    async def delete(self, media_id: str) -> None:
        media = await self.get(media_id)
        if media is None:
            return
        await self._s.delete(media)
        await self._s.commit()
