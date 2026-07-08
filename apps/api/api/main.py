# apps/api/main.py
"""OpenVideoSearch FastAPI application — API + serves Vite SPA at /."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import redis.asyncio as aioredis
import structlog
from arq import create_pool
from arq.connections import RedisSettings as ArqRedisSettings
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from openvideosearch_core.config import get_settings
from pymilvus import MilvusClient
from sqlmodel import select

from .backends.factory import (
    build_asr_backend,
    build_embedder_backend,
    build_reranker_backend,
    build_storage_backend,
)
from .db.repositories.thread import ThreadRepository
from .db.session import build_engine, build_session_factory, create_tables
from .errors import AppError
from .logging_config import configure_logging
from .middleware.auth import AuthMiddleware
from .middleware.request_context import RequestContextMiddleware
from .routers import collections, media, runs, threads
from .services.agent.agent_executor import AgentExecutor
from .telemetry import setup_telemetry

settings = get_settings()
configure_logging(debug=settings.log_debug)
log = structlog.get_logger()


def app_error_to_http_status(error_type: str) -> int:
    """Map error type to HTTP status code."""
    if error_type == "ValidationError":
        return status.HTTP_400_BAD_REQUEST
    if error_type == "ResourceNotFoundError":
        return status.HTTP_404_NOT_FOUND
    if error_type == "MediaNotReadyError":
        return status.HTTP_409_CONFLICT
    # Default to 503 for service/infrastructure errors
    return status.HTTP_503_SERVICE_UNAVAILABLE


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.settings = settings
    app.state.storage = build_storage_backend(settings)
    app.state.asr = build_asr_backend(settings)
    app.state.embedder = build_embedder_backend(settings)
    app.state.reranker = build_reranker_backend(settings)
    app.state.milvus = MilvusClient(
        uri=settings.milvus_uri,
        token=settings.milvus_token or None,
    )
    app.state.redis = aioredis.from_url(settings.redis_url)
    app.state.arq_pool = await create_pool(ArqRedisSettings.from_dsn(settings.redis_url))
    app.state.agent_run_execution_slots = asyncio.Semaphore(
        settings.agent_run_max_concurrent_executions
    )

    engine = build_engine(settings.database_url)
    await create_tables(engine)
    app.state.db_engine = engine
    app.state.session_factory = build_session_factory(engine)
    # One executor for the app's lifetime: its __init__ builds both agents and token-counts
    # their instruction sets — far too heavy to repeat on every run request.
    app.state.agent_executor = AgentExecutor(
        redis=app.state.redis,
        storage=app.state.storage,
        embedder=app.state.embedder,
        reranker=app.state.reranker,
        milvus=app.state.milvus,
        session_factory=app.state.session_factory,
        settings=settings,
    )
    async with app.state.session_factory() as session:
        await ThreadRepository(session).mark_stale_runs_interrupted(
            older_than_minutes=settings.agent_stale_run_timeout_minutes,
        )
        # Stale MEDIA are swept by the worker's startup (see worker.py) — the pipeline
        # runs there, so only a worker restart proves an in-progress media is dead.

    yield
    await app.state.arq_pool.aclose()
    await app.state.redis.aclose()
    app.state.milvus.close()
    await app.state.db_engine.dispose()


app = FastAPI(
    title="OpenVideoSearch",
    description="Long-video comprehension and agentic Q&A",
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)


@app.exception_handler(AppError)
async def app_error_handler(request, exc: AppError):
    """Convert AppError to an HTTP response.

    `technical_details` (raw exception text, storage keys, backend errors) is always logged
    server-side, but only returned to the client when LOG_DEBUG is on. In production the
    response carries just the user-facing message + error type — internals are not disclosed.
    """
    status_code = app_error_to_http_status(exc.error_type)
    log.warning(
        "app_error",
        error_type=exc.error_type,
        user_message=exc.user_message,
        technical_details=exc.technical_details,
        path=request.url.path,
        status_code=status_code,
    )
    detail: dict = {"error": exc.user_message, "error_type": exc.error_type}
    if settings.log_debug:
        detail["details"] = exc.technical_details
    return JSONResponse(status_code=status_code, content={"detail": detail})


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestContextMiddleware)
if settings.auth_enabled:
    app.add_middleware(AuthMiddleware)

setup_telemetry(app, settings)

app.include_router(media.router, prefix="/api/media", tags=["media"])
app.include_router(collections.router, prefix="/api/collections", tags=["collections"])
app.include_router(threads.router, prefix="/api/threads", tags=["threads"])
app.include_router(runs.router, prefix="/api/runs", tags=["runs"])


@app.get("/api/health", tags=["health"])
async def health(request: Request):
    checks: dict[str, str] = {}
    ok = True

    try:
        await request.app.state.redis.ping()
        checks["redis"] = "ok"
    except Exception:
        checks["redis"] = "error"
        ok = False

    try:
        async with request.app.state.session_factory() as session:
            await session.exec(select(1))
        checks["db"] = "ok"
    except Exception:
        checks["db"] = "error"
        ok = False

    try:
        await asyncio.to_thread(request.app.state.milvus.list_collections)
        checks["milvus"] = "ok"
    except Exception:
        checks["milvus"] = "error"
        ok = False

    try:
        await request.app.state.storage.exists("__health__")
        checks["storage"] = "ok"
    except Exception:
        checks["storage"] = "error"
        ok = False

    code = status.HTTP_200_OK if ok else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=code, content={"status": "ok" if ok else "degraded", **checks})


_web_out = Path(__file__).parent.parent.parent.parent / "apps" / "web" / "dist"
if _web_out.exists():
    app.mount("/", StaticFiles(directory=str(_web_out), html=True), name="web")
else:

    @app.get("/", include_in_schema=False)
    async def ui_not_built():
        return {
            "message": "UI not built yet. Run: cd apps/web && npm install && npm run build",
            "api_docs": "/api/docs",
        }
