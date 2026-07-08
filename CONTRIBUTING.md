# Contributing to OpenVideoSearch

Thanks for your interest. OpenVideoSearch is an early-stage project and contributions of any size are welcome.

## Getting started

### Path 1: Cloud models

Uses OpenAI or any OpenAI-compatible API for ASR, VLM, embeddings, and the agent.

```bash
git clone https://github.com/adnane-errazine/OpenVideoSearch
cd OpenVideoSearch
cp .env.example .env
# Set the *_API_KEY values in the MODELS section
docker compose -f compose.dev.yml up                          # CPU
docker compose -f compose.dev.yml -f compose.gpu.yml up       # with an NVIDIA GPU (NVENC transcode)
```

Open [http://localhost:3000](http://localhost:3000). Phoenix tracing is at [http://localhost:6006](http://localhost:6006).

### Path 2: Local models (GPU required)

Runs the full stack with no external API: Qwen3.5-9B for VLM/agent, Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B via vLLM, and faster-whisper large-v3 for ASR.

```bash
git clone https://github.com/adnane-errazine/OpenVideoSearch
cd OpenVideoSearch
cp .env.example .env
# Edit .env with the local model settings from docs/local-models.md
docker compose -f compose.models.yml up                       # local model servers (localhost:8100-8104)
docker compose -f compose.dev.yml up                          # the app (CPU)
docker compose -f compose.dev.yml -f compose.gpu.yml up       # the app (with an NVIDIA GPU, NVENC)
```

See [docs/local-models.md](docs/local-models.md) for GPU requirements, per-service startup, and complete `.env` configuration.

## How to contribute

**Bug reports:** Open an issue with steps to reproduce, what you expected, and what actually happened.

**Feature ideas:** Open an issue to discuss before writing code. Features that fit the roadmap are much more likely to get merged.

**Code changes:** Fork the repo, create a branch, open a PR. Link the relevant issue in the PR description.

**Docs and typos:** Just open a PR directly, no issue needed.

## Setting up git hooks

```bash
uv run pre-commit install
```

This installs a pre-commit hook that runs `ruff check` (lint) and `ruff format` before every commit. Both must pass for the commit to go through.

## Running tests locally

```bash
uv run pytest -q
```

Test layout:
- `apps/api/tests/unit/` — pure logic, no I/O (milvus_expr, http_errors, segment_ops)
- `apps/api/tests/integration/` — SQLite in-memory DB, no Docker required
- `packages/core/tests/` — Settings validators
- `eval/tests/` — accuracy scorer unit tests

## Pre-PR checklist

All of these must pass before opening a pull request:

```bash
# Python — lint + format + type check + tests
uv run ruff check .
uv run ruff format --check .
uv run ty check                              # informational during early dev — fix errors you introduce
uv run pytest -q                             # all tests must pass

# Frontend — lint + build (must produce no errors)
cd apps/web
npm audit --audit-level=high
npm run lint
npm run build

# Containers — validate compose files and the production image
cd ../..
docker compose -f compose.dev.yml config -q
POSTGRES_PASSWORD=ci STORAGE_ACCESS_KEY=ci STORAGE_SECRET_KEY=ci STORAGE_PUBLIC_ENDPOINT=http://ci \
  docker compose config -q
POSTGRES_PASSWORD=ci STORAGE_ACCESS_KEY=ci STORAGE_SECRET_KEY=ci STORAGE_PUBLIC_ENDPOINT=http://ci \
  docker compose -f compose.yml -f compose.gpu.yml config -q
docker compose -f compose.models.yml config -q
docker build -f apps/api/Dockerfile --target prod .
```

Why each step matters:
- **ruff** — catches bugs (unused imports, bad syntax) and enforces a single code style.
- **ruff format** — keeps diffs readable by preventing reformatting noise in PRs.
- **ty** — catches type errors before they reach production. New code should not introduce new `ty` errors; old ones are tracked and being cleaned up incrementally.
- **pytest** — guards the security-critical path (tenant isolation, corpus scoping, HTTP status codes) and core pipeline logic. Do not remove or skip tests to make your PR green.
- **npm audit** — blocks known high-severity frontend dependency advisories.
- **npm run build** — TypeScript + Vite must compile cleanly. Runtime JS errors are blocked at the build step.
- **docker compose / docker build** — verifies the self-hosted deployment path still parses and the production image can be built.

## Code standards

- Add Python dependencies with `uv add --package openvideosearch-api <pkg>` (never edit `pyproject.toml` by hand).
- Add frontend deps with `npm install --save-dev <pkg>` inside `apps/web/`.
- No `console.log` or debug prints in committed code.
- No `# type: ignore` or `@ts-ignore` without an explanatory comment.
- Match existing patterns — surgical changes only; don't refactor adjacent code unless asked.

## Questions

Open an issue with your question. No gatekeeping.
