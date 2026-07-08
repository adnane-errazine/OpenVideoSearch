"""Root conftest — shared fixtures for all tests (apps/api/tests + packages/core/tests)."""

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession


@pytest.fixture
async def db_engine() -> AsyncEngine:
    """In-memory SQLite engine for integration tests — no Docker required."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        import api.db.models  # noqa: F401 — register all table models

        await conn.run_sync(SQLModel.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest.fixture
async def db_session(db_engine: AsyncEngine):
    """Single-session fixture wrapping the in-memory engine."""
    factory = async_sessionmaker(db_engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session


@pytest.fixture
async def session_factory(db_engine: AsyncEngine):
    """Session factory fixture for tests that need to spawn multiple sessions."""
    return async_sessionmaker(db_engine, class_=AsyncSession, expire_on_commit=False)
