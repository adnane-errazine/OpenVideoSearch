"""Async SQLAlchemy engine + session factory."""

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession


def build_engine(database_url: str) -> AsyncEngine:
    return create_async_engine(database_url, echo=False, pool_pre_ping=True)


def build_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def create_tables(engine: AsyncEngine) -> None:
    import api.db.models  # noqa: F401 — ensure all models are registered

    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
        await _migrate(conn)


async def _migrate(conn) -> None:
    """Additive column migrations for tables that already exist from an earlier deployment.

    `create_all()` never ALTERs an existing table, so a column added to a model after a
    deployment already created its table needs a one-off ALTER. This is **Postgres-only**:
    the syntax (`ADD COLUMN IF NOT EXISTS`, `::json`) is Postgres-specific, and on a fresh
    SQLite database (the default and the test backend) `create_all` already includes every
    current column — there is nothing to migrate. Guarding by dialect keeps the default
    SQLite path from crashing on the Postgres-only DDL.
    """
    if conn.dialect.name != "postgresql":
        return
    await conn.execute(
        text(
            "ALTER TABLE thread ADD COLUMN IF NOT EXISTS"
            " corpus_collection_ids JSON DEFAULT '[]'::json"
        )
    )
