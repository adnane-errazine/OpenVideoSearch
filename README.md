# OpenVideoSearch

> Index your video library. Ask any question across your recordings and get grounded answers with exact timestamp citations.

<p align="center">
  <a href="https://www.openvideosearch.com/"><img alt="Website" src="https://img.shields.io/badge/website-openvideosearch.com-0ea5e9?style=for-the-badge&labelColor=0d1117" /></a>
  <a href="https://github.com/adnane-errazine/OpenVideoSearch/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/adnane-errazine/OpenVideoSearch/ci.yml?branch=main&style=for-the-badge&labelColor=0d1117&label=CI" /></a>
  <a href="https://github.com/adnane-errazine/OpenVideoSearch/stargazers"><img alt="Stars" src="https://img.shields.io/github/stars/adnane-errazine/OpenVideoSearch?style=for-the-badge&labelColor=0d1117&color=ffd700&logo=github&logoColor=white" /></a>
  <a href="https://github.com/adnane-errazine/OpenVideoSearch/releases"><img alt="Version" src="https://img.shields.io/badge/version-v0.1.0-8b5cf6?style=for-the-badge&labelColor=0d1117" /></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-22c55e?style=for-the-badge&labelColor=0d1117" /></a>
</p>

---

## Demo

<p align="center">
  <img src="docs/ovs_demo.gif" alt="OpenVideoSearch demo - drop in a video, ask a question no transcript could answer, jump to the cited moment" width="800" />
</p>

Drop in any recording, ask a question that needs comprehension (not keyword match) and click the citation to jump to the exact second. Full walkthrough at [openvideosearch.com](https://www.openvideosearch.com/#demo).

---

## What it does

Most video tools search transcripts. OpenVideoSearch builds a deep understanding of your media before a single question is asked.

During ingestion, a VLM reads every segment, and a hierarchical summarizer produces a navigable **VideoSummary** that scales to 10+ hour recordings. All segments are indexed for hybrid semantic + BM25 search. When you ask a question, an agentic loop reasons across your entire media corpus, retrieves selectively, verifies with raw frames, and cites exact timestamps.

The result: answers that require cross-media reasoning and visual evidence across an entire library of recordings.

Supported media kinds: **video** (transcript + visual timeline), **audio** (transcript only), **image** (VLM description + OCR).

| | |
|---|---|
| **Input** | Videos, audio recordings, and images - corpus search across everything indexed |
| **Deployment** | Self-hosted (this repo, MIT) or hosted early access (managed, coming soon) |
| **Models** | Any OpenAI-compatible endpoint, cloud or local |
| **Stack** | Python 3.12, FastAPI, React + Vite, PostgreSQL, Redis, Milvus, MinIO, arq |
| **License** | MIT |

---

## Quickstart

### Path 1: Cloud models

Uses OpenAI or any OpenAI-compatible API for ASR, VLM, embeddings, and the agent.

**Prerequisites:** Docker, an API key.

```bash
git clone https://github.com/adnane-errazine/OpenVideoSearch
cd OpenVideoSearch
cp .env.example .env
# Set the *_API_KEY values in the MODELS section (every endpoint is
# OpenAI-compatible - point the BASE_URLs anywhere)
docker compose up
```

If you have an NVIDIA GPU, add the GPU overlay so the worker uses NVENC for transcode:

```bash
docker compose -f compose.yml -f compose.gpu.yml up
```

Open [http://localhost:8000](http://localhost:8000).

### Path 2: Local models (GPU required)

Runs the full stack with no external API: Qwen3.5-9B for VLM/agent, Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B via vLLM, and faster-whisper large-v3 for ASR.

```bash
git clone https://github.com/adnane-errazine/OpenVideoSearch
cd OpenVideoSearch
cp .env.example .env
# Edit .env with the local model settings from docs/local-models.md.
# The app runs in containers, so point every model BASE_URL at
# http://host.docker.internal:<port>/v1 (not localhost); the compose file
# already maps host.docker.internal to the host.
docker compose -f compose.models.yml up    # 1. local model servers (published on localhost:8100-8104)
docker compose up                          # 2. the app, in another terminal
```

If you have an NVIDIA GPU, run the app with the GPU overlay instead (NVENC transcode):

```bash
docker compose -f compose.yml -f compose.gpu.yml up
```

See [docs/local-models.md](docs/local-models.md) for GPU requirements, per-service startup, and complete `.env` configuration.

---

## Configuration

All variables live in `.env` - see [.env.example](.env.example) for the full annotated list, including model endpoints and pipeline tuning (segment length, summary windows, search depth).

**What each model role must support.** Bringing your own endpoints? The capability requirements differ by role - get these right and any compliant model works:

| Role | API | Must support | Watch out for |
|---|---|---|---|
| **Agent (chat)** | chat completions | **vision** + **tool/function calling** + a **large context window** | The most demanding role - it sees frames as images and drives every retrieval as a tool call. A text-only or tool-less model **will not work**. Local vLLM: `--max-model-len` must match `AGENT_CONTEXT_WINDOW_TOKENS`. Reasoning models are supported (set `AGENT_REASONING_EFFORT`; local needs `--reasoning-parser`). |
| **Ingestion VLM** | chat completions | **vision** | Captions frames + writes summaries; no tool-calling needed. On a **reasoning** model, `VLM_INGESTION_MAX_OUTPUT_TOKENS` (default 8192) must leave room for thinking *on top of* the visible output, or summaries come back empty. |
| **ASR** | `/audio/transcriptions` | **word-level timestamps** (`verbose_json` with a `words[]` array) | Non-negotiable - citations depend on word timings, and the stage **fails loud** without them. `whisper-1` and the local faster-whisper service return them; `gpt-4o-transcribe` does **not**. No speaker diarization required. |
| **Embeddings** | `/embeddings` | a fixed output dimension | `EMBED_DIM` must equal the model's dimension **and** the Milvus collection's; changing it needs a reindex. |
| **Reranker** | Cohere `/rerank` | relevance scoring | **Optional** - leave empty to disable; search still runs on dense + BM25. |

Each model is an independent `BASE_URL` / `API_KEY` / `MODEL` triplet - config names protocols, never vendors, so there are no provider switches or fallbacks.

---

## How it works

### Ingestion (once per media item)

Different pipelines run depending on the media kind:

| Stage | Video | Audio | Image |
|---|---|---|---|
| Transcode | ✓ ffmpeg → H.264/AAC MP4, faststart, dense keyframes | - | - |
| ASR | ✓ word-level transcript | ✓ same | - |
| Frames | ✓ scene-change + coverage frames | - | ✓ image is its own frame |
| Segment + Enrich | ✓ VLM captions overlapping segments | ✓ transcript-only (no VLM) | ✓ one VLM call (description + OCR) |
| Embed | ✓ `transcript + summary` → Milvus | ✓ same | ✓ caption text |
| Summary | ✓ hierarchical leaf windows + global | ✓ same | ✓ caption is the summary |

### Query (per question)

A two-tier agent answers each question: an **orchestrator** plans and writes the grounded, cited answer; a **searcher** subagent does the heavy retrieval (hybrid search, exact-term scans, transcript reads, on-demand frame decoding) and hands back distilled, timestamped evidence. For focused questions the orchestrator retrieves directly; for broad ones it delegates. It loops until the answer is grounded and cited.

Context is managed automatically: each call gets all the room left in the model's window (minus a reserve that guarantees space for the answer), retrieved assets are loaded on demand and unloaded when done, and older turns are summarized - so long, multi-hour, multi-question sessions don't overflow. With a reasoning model, the chain-of-thought is captured and shown in a collapsible thinking panel.

---

## Project structure

```
OpenVideoSearch/
├── packages/core/              Data models, backend ABCs, config (no GPU deps)
├── apps/api/api/               FastAPI server: routers, agent loop, pipeline stages
├── apps/web/                   Vite + React SPA (served by FastAPI at / when built)
├── inference/
│   └── asr-faster-whisper/     Custom ASR inference service (faster-whisper large-v3)
├── compose.yml                 Production deployment (standalone)
├── compose.dev.yml             Local development (hot-reload + debug tools)
├── compose.gpu.yml             GPU overlay for the worker (NVENC; layer onto compose.yml)
├── compose.models.yml          Optional local inference services (standalone)
└── .env.example                All variables documented
```

---

## Infrastructure

**Production** (`docker compose up`, or add `-f compose.gpu.yml` with an NVIDIA GPU):

| Service | Port | |
|---|---|---|
| Web UI + API | 8000 | [http://localhost:8000](http://localhost:8000) |
| MinIO UI | 9001 | [http://localhost:9001](http://localhost:9001) |
| Phoenix (tracing) | 6006 | [http://localhost:6006](http://localhost:6006) |

Development (`docker compose -f compose.dev.yml up`) adds hot-reload, the Vite dev server on `:3000`, and database GUIs (Attu, RedisInsight) - see [compose.dev.yml](compose.dev.yml).

---

## Roadmap

What is coming next:

- **Vision embedder** Replace per-segment VLM captioning with a CLIP-style vision encoder - direct frame embeddings at a fraction of the cost. Enables appearance-based search (find every moment a product, logo, or scene type appears) without LLM inference per frame.
- **Cross-video identity resolution** Recognize and track a person across an entire video library. Associate speakers and faces automatically, building a persistent identity graph.
- **Cross-session memory** Multi-turn memory that survives across threads, so the agent builds on earlier questions and findings instead of starting cold each session.
- **Voice fingerprinting** Speaker recognition without diarization labels, building speaker profiles from audio alone.
- **Structured extraction** Pull entities, decisions, action items, and timelines from meeting recordings and long-form interviews into structured outputs.

---

## Contributing

1. Fork, create a feature branch, open a PR against `main`
2. Run the checks in [CONTRIBUTING.md](CONTRIBUTING.md) before pushing
3. Add dependencies with `uv add --package openvideosearch-api <pkg>`, never edit `pyproject.toml` by hand

---

## Author

Built by [Adnane Errazine](https://adnane-errazine.github.io/).

---

## License

[MIT](LICENSE)
