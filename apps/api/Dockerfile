# ── Dev stage ─────────────────────────────────────────────────────────────────
# Minimal image with ffmpeg. Source code and .venv come from mounted volumes
# at runtime — nothing is COPY'd here, so rebuilds are instant.
FROM ghcr.io/astral-sh/uv:python3.12-trixie-slim AS dev

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Web build ──────────────────────────────────────────────────────────────────
FROM node:24-alpine AS web-builder

WORKDIR /web
COPY apps/web/package*.json ./
RUN npm ci
COPY apps/web/ ./
RUN npm run build

# ── Production stage ───────────────────────────────────────────────────────────
FROM ghcr.io/astral-sh/uv:python3.12-trixie-slim AS prod

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies (cached layer — only reruns when lock file changes)
COPY pyproject.toml uv.lock ./
COPY packages/ packages/
COPY apps/api/ apps/api/
RUN uv sync --frozen --no-dev

# Bundle the built frontend so FastAPI can serve it at /
COPY --from=web-builder /web/dist apps/web/dist

ENV PATH="/app/.venv/bin:$PATH"

# Run as non-root for production safety.
RUN addgroup --system app && adduser --system --ingroup app app
USER app

CMD ["/app/.venv/bin/uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
