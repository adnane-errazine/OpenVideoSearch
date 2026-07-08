"""Corpus resolution helpers for agent runs."""

from api.db.models import ThreadRecord
from api.db.repositories.collection import CollectionRepository
from api.db.repositories.media import MediaRepository


def _entry(m) -> dict:
    # duration_sec rides the scope snapshot so the model can route by length without
    # spending a get_media_info round-trip per item (0 for images — omitted at render).
    return {"id": str(m.id), "title": m.title, "kind": m.kind, "duration_sec": m.duration_sec}


def _snapshot(corpus_mode: str, ready: list, **extra) -> dict:
    return {
        "corpus_mode": corpus_mode,
        "media_ids": [str(m.id) for m in ready],
        "media": [_entry(m) for m in ready],
        **extra,
    }


async def _owns_collection(
    collection_repo: CollectionRepository | None, collection_id: str, user_id: str
) -> bool:
    """True only if the collection exists and belongs to user_id (checked up front, so a
    foreign collection_id resolves to an empty scope without touching its media)."""
    if collection_repo is None:
        return False
    collection = await collection_repo.get(collection_id)
    return collection is not None and collection.user_id == user_id


async def _ready_media_in_order(
    media_repo: MediaRepository, media_ids: list[str], user_id: str
) -> list:
    """Owner-scoped, ready-only media for `media_ids`, de-duped and in first-seen order.

    One batched query (no per-id round trip): list_by_ids already filters to the caller's
    media, then we keep only `ready` items and re-impose the caller's ordering.
    """
    seen: set[str] = set()
    ordered_ids: list[str] = []
    for raw in media_ids:
        mid = str(raw)
        if mid not in seen:
            seen.add(mid)
            ordered_ids.append(mid)
    by_id = {
        m.id: m for m in await media_repo.list_by_ids(ordered_ids, user_id) if m.status == "ready"
    }
    return [by_id[mid] for mid in ordered_ids if mid in by_id]


async def resolve_corpus(
    *,
    thread: ThreadRecord,
    user_id: str,
    media_repo: MediaRepository,
    collection_repo: CollectionRepository | None = None,
) -> dict:
    if thread.corpus_mode == "library":
        items = await media_repo.list_all(user_id=user_id)
        ready = [m for m in items if m.status == "ready"]
        return _snapshot("library", ready)

    if thread.corpus_mode == "selected_media":
        media_ids: list[str] = [str(mid) for mid in thread.corpus_media_ids]
        if collection_repo is not None:
            for raw_coll_id in thread.corpus_collection_ids or []:
                if await _owns_collection(collection_repo, str(raw_coll_id), user_id):
                    media_ids.extend(await collection_repo.list_media_ids(str(raw_coll_id)))
        ready = await _ready_media_in_order(media_repo, media_ids, user_id)
        return _snapshot("selected_media", ready)

    if thread.corpus_mode == "collection":
        cid = thread.corpus_collection_id
        if (
            not cid
            or collection_repo is None
            or not await _owns_collection(collection_repo, cid, user_id)
        ):
            return _snapshot("collection", [], collection_id=cid)
        media_ids = await collection_repo.list_media_ids(cid)
        ready = await _ready_media_in_order(media_repo, media_ids, user_id)
        return _snapshot("collection", ready, collection_id=cid)

    raise ValueError(f"Unknown corpus_mode: {thread.corpus_mode}")
