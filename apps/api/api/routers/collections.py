"""Collections — named groups of videos (and future assets)."""

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel

from ..db.repositories.collection import CollectionRepository
from ..db.repositories.media import MediaRepository
from ..deps import get_collection_repo, get_current_user_id, get_media_repo

router = APIRouter()


# ── Request bodies ─────────────────────────────────────────────────────────────


class CreateCollectionBody(BaseModel):
    name: str
    description: str = ""


class UpdateCollectionBody(BaseModel):
    name: str | None = None
    description: str | None = None
    cover_media_id: str | None = None


class AddMediaBody(BaseModel):
    media_id: str


# ── Helpers ───────────────────────────────────────────────────────────────────


async def _get_thumbnail_url(storage, key: str | None) -> str | None:
    if not key:
        return None
    try:
        return await storage.presigned_get_url(key, expires_in=3600)
    except Exception:
        return None


async def _owned_collection(
    collection_repo: CollectionRepository,
    collection_id: str,
    user_id: str,
):
    collection = await collection_repo.get(collection_id)
    if collection is None or collection.user_id != user_id:
        raise HTTPException(status_code=404, detail="Collection not found.")
    return collection


def _collection_payload(collection, media_ids: list[str]) -> dict:
    return {
        "id": collection.id,
        "name": collection.name,
        "description": collection.description,
        "user_id": collection.user_id,
        "cover_media_id": collection.cover_media_id,
        "media_count": len(media_ids),
        "media_ids": media_ids,
        "created_at": collection.created_at,
        "updated_at": collection.updated_at,
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_collection(
    body: CreateCollectionBody,
    collection_repo: CollectionRepository = Depends(get_collection_repo),
    user_id: str = Depends(get_current_user_id),
):
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Collection name cannot be empty.")
    collection = await collection_repo.create(
        name=name,
        description=body.description.strip(),
        user_id=user_id,
    )
    return _collection_payload(collection, media_ids=[])


@router.get("")
async def list_collections(
    collection_repo: CollectionRepository = Depends(get_collection_repo),
    user_id: str = Depends(get_current_user_id),
):
    collections = await collection_repo.list_all(user_id=user_id)
    ids_lists = await asyncio.gather(*[collection_repo.list_media_ids(c.id) for c in collections])
    return [_collection_payload(c, ids) for c, ids in zip(collections, ids_lists)]


@router.get("/{collection_id}")
async def get_collection(
    collection_id: str,
    collection_repo: CollectionRepository = Depends(get_collection_repo),
    user_id: str = Depends(get_current_user_id),
):
    collection = await _owned_collection(collection_repo, collection_id, user_id)
    media_ids = await collection_repo.list_media_ids(collection_id)
    return _collection_payload(collection, media_ids)


@router.patch("/{collection_id}")
async def update_collection(
    collection_id: str,
    body: UpdateCollectionBody,
    collection_repo: CollectionRepository = Depends(get_collection_repo),
    user_id: str = Depends(get_current_user_id),
):
    await _owned_collection(collection_repo, collection_id, user_id)
    fields = {}
    if body.name is not None:
        name = body.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Collection name cannot be empty.")
        fields["name"] = name
    if body.description is not None:
        fields["description"] = body.description.strip()
    if body.cover_media_id is not None:
        fields["cover_media_id"] = body.cover_media_id or None
    if not fields:
        raise HTTPException(status_code=400, detail="Nothing to update.")
    collection = await collection_repo.update(collection_id, **fields)
    media_ids = await collection_repo.list_media_ids(collection_id)
    return _collection_payload(collection, media_ids)


@router.delete("/{collection_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_collection(
    collection_id: str,
    collection_repo: CollectionRepository = Depends(get_collection_repo),
    user_id: str = Depends(get_current_user_id),
):
    await _owned_collection(collection_repo, collection_id, user_id)
    await collection_repo.delete(collection_id)


@router.post("/{collection_id}/media", status_code=status.HTTP_201_CREATED)
async def add_media_to_collection(
    collection_id: str,
    body: AddMediaBody,
    request: Request,
    collection_repo: CollectionRepository = Depends(get_collection_repo),
    media_repo: MediaRepository = Depends(get_media_repo),
    user_id: str = Depends(get_current_user_id),
):
    await _owned_collection(collection_repo, collection_id, user_id)

    media = await media_repo.get(body.media_id)
    if media is None or media.user_id != user_id:
        raise HTTPException(status_code=404, detail="Media not found.")

    added = await collection_repo.add_media(collection_id, body.media_id)
    if not added:
        raise HTTPException(status_code=409, detail="Media is already in this collection.")

    # Auto-set cover if this is the first item
    collection = await collection_repo.get(collection_id)
    if collection and collection.cover_media_id is None:
        await collection_repo.update(collection_id, cover_media_id=body.media_id)

    return {"collection_id": collection_id, "media_id": body.media_id}


@router.delete("/{collection_id}/media/{media_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_media_from_collection(
    collection_id: str,
    media_id: str,
    collection_repo: CollectionRepository = Depends(get_collection_repo),
    user_id: str = Depends(get_current_user_id),
):
    collection = await _owned_collection(collection_repo, collection_id, user_id)
    await collection_repo.remove_media(collection_id, media_id)

    # Clear cover if the removed item was the cover
    if collection.cover_media_id == media_id:
        remaining = await collection_repo.list_media_ids(collection_id)
        new_cover = remaining[0] if remaining else None
        await collection_repo.update(collection_id, cover_media_id=new_cover)
