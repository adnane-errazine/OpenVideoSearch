"""CollectionRepository — DB access for the collections domain."""

from datetime import UTC, datetime

from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from ..models import CollectionMediaItem, CollectionRecord, MediaItem


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class CollectionRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    # ── Collection CRUD ───────────────────────────────────────────────────────

    async def create(self, name: str, description: str, user_id: str) -> CollectionRecord:
        collection = CollectionRecord(name=name, description=description, user_id=user_id)
        self._s.add(collection)
        await self._s.commit()
        await self._s.refresh(collection)
        return collection

    async def get(self, collection_id: str) -> CollectionRecord | None:
        return await self._s.get(CollectionRecord, collection_id)

    async def list_all(self, user_id: str) -> list[CollectionRecord]:
        result = await self._s.exec(
            select(CollectionRecord)
            .where(CollectionRecord.user_id == user_id)
            .order_by(CollectionRecord.created_at.desc())
        )
        return list(result.all())

    async def update(self, collection_id: str, **fields) -> CollectionRecord | None:
        collection = await self.get(collection_id)
        if collection is None:
            return None
        for k, v in fields.items():
            setattr(collection, k, v)
        collection.updated_at = _now()
        self._s.add(collection)
        await self._s.commit()
        await self._s.refresh(collection)
        return collection

    async def delete(self, collection_id: str) -> None:
        # Remove membership rows first
        members = await self._s.exec(
            select(CollectionMediaItem).where(CollectionMediaItem.collection_id == collection_id)
        )
        for row in members.all():
            await self._s.delete(row)
        await self._s.commit()

        collection = await self.get(collection_id)
        if collection is not None:
            await self._s.delete(collection)
            await self._s.commit()

    # ── Membership ────────────────────────────────────────────────────────────

    async def add_media(self, collection_id: str, media_id: str) -> bool:
        """Add a media item to a collection. Returns False if already a member."""
        existing = await self._s.exec(
            select(CollectionMediaItem).where(
                CollectionMediaItem.collection_id == collection_id,
                CollectionMediaItem.media_id == media_id,
            )
        )
        if existing.first() is not None:
            return False
        self._s.add(CollectionMediaItem(collection_id=collection_id, media_id=media_id))
        await self._s.commit()
        return True

    async def remove_media(self, collection_id: str, media_id: str) -> None:
        result = await self._s.exec(
            select(CollectionMediaItem).where(
                CollectionMediaItem.collection_id == collection_id,
                CollectionMediaItem.media_id == media_id,
            )
        )
        row = result.first()
        if row is not None:
            await self._s.delete(row)
            await self._s.commit()

    async def remove_media_from_all(self, media_id: str) -> None:
        """Remove a media item from every collection — called on media deletion."""
        result = await self._s.exec(
            select(CollectionMediaItem).where(CollectionMediaItem.media_id == media_id)
        )
        for row in result.all():
            await self._s.delete(row)
        await self._s.commit()

    async def list_media_ids(self, collection_id: str) -> list[str]:
        result = await self._s.exec(
            select(CollectionMediaItem.media_id)
            .where(CollectionMediaItem.collection_id == collection_id)
            .order_by(CollectionMediaItem.added_at.asc())
        )
        return list(result.all())

    async def count_media(self, collection_id: str) -> int:
        result = await self._s.exec(
            select(CollectionMediaItem).where(CollectionMediaItem.collection_id == collection_id)
        )
        return len(result.all())

    async def list_media(self, collection_id: str, user_id: str) -> list[MediaItem]:
        """Return MediaItems for all media in the collection owned by user_id."""
        media_ids = await self.list_media_ids(collection_id)
        if not media_ids:
            return []
        result = await self._s.exec(
            select(MediaItem).where(
                MediaItem.id.in_(media_ids),
                MediaItem.user_id == user_id,
            )
        )
        by_id = {m.id: m for m in result.all()}
        # Preserve membership order
        return [by_id[mid] for mid in media_ids if mid in by_id]
