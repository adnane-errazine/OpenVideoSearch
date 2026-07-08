# apps/api/deps.py
"""FastAPI dependency providers for shared resources initialized in lifespan."""

from collections.abc import AsyncGenerator

import redis.asyncio as aioredis
from fastapi import Depends, Request
from openvideosearch_core.backends.asr import AsrBackend
from openvideosearch_core.backends.embedder import EmbedderBackend
from openvideosearch_core.backends.reranker import RerankerBackend
from openvideosearch_core.backends.storage import StorageBackend
from pymilvus import MilvusClient
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlmodel.ext.asyncio.session import AsyncSession

from .db.repositories.collection import CollectionRepository
from .db.repositories.media import MediaRepository
from .db.repositories.thread import ThreadRepository


def get_asr(request: Request) -> AsrBackend:
    return request.app.state.asr


def get_storage(request: Request) -> StorageBackend:
    return request.app.state.storage


def get_milvus(request: Request) -> MilvusClient:
    return request.app.state.milvus


def get_embedder(request: Request) -> EmbedderBackend:
    return request.app.state.embedder


def get_reranker(request: Request) -> RerankerBackend:
    return request.app.state.reranker


def get_redis(request: Request) -> aioredis.Redis:
    return request.app.state.redis


async def get_db_session(request: Request) -> AsyncGenerator[AsyncSession, None]:
    factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    async with factory() as session:
        yield session


def get_media_repo(session: AsyncSession = Depends(get_db_session)) -> MediaRepository:
    return MediaRepository(session)


def get_thread_repo(session: AsyncSession = Depends(get_db_session)) -> ThreadRepository:
    return ThreadRepository(session)


def get_collection_repo(session: AsyncSession = Depends(get_db_session)) -> CollectionRepository:
    return CollectionRepository(session)


def get_current_user_id(request: Request) -> str:
    """Return the authenticated user's ID.

    When AUTH_ENABLED=true, set by AuthMiddleware from the JWT sub claim.
    When AUTH_ENABLED=false, falls back to LOCAL_USER_ID so records always
    have an owner and are never orphaned if auth is later enabled.
    """
    user_id = getattr(request.state, "user_id", None)
    if user_id is not None:
        return user_id
    from openvideosearch_core.config import get_settings

    return get_settings().local_user_id
