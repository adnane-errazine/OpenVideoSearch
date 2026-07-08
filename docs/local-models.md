# Local Models Guide

Run OpenVideoSearch with local inference services instead of hosted model APIs.

`compose.dev.yml` is the app infrastructure for local development. Model services
live in `compose.models.yml`, which is a **standalone** compose project — it runs the
inference services on their own and publishes each to a host port. The app reaches them
over the host (see [Reachability](#reachability)), not over a shared compose network.
The goal of this file is to describe the intended local model shape; it is not a benchmark report.

---

## Source-of-Truth Models

Recommended one-GPU local profile:


| Capability                      | Service       | Model                                    | Hugging Face                                                                                                                   | Port | Contract                                                        |
| ------------------------------- | ------------- | ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ---- | --------------------------------------------------------------- |
| VLM / agent                     | `vllm-vlm`    | `Qwen/Qwen3.5-9B`                        | [https://huggingface.co/Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)                                               | 8100 | OpenAI-compatible chat/completions                              |
| Embeddings                      | `vllm-embed`  | `Qwen/Qwen3-Embedding-0.6B`              | [https://huggingface.co/Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)                           | 8101 | OpenAI-compatible embeddings                                    |
| Reranking                       | `vllm-reranker` | `Qwen/Qwen3-Reranker-0.6B`            | [https://huggingface.co/Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)                             | 8102 | vLLM `/rerank` (Jina/Cohere-compatible)                         |
| ASR                             | `asr-faster-whisper` | `Systran/faster-whisper-large-v3` | [https://huggingface.co/Systran/faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) | 8104 | Custom inference service `POST /transcribe`                     |


Notes:

- `Qwen/Qwen3.5-9B` is a vision-language model, not just a text LLM. Its model card lists image-text-to-text usage and vLLM serving, so it is the first local choice for frame captioning and agent responses.
- `Qwen/Qwen3-Embedding-0.6B` is the first local dense embedder. Keep `EMBED_DIM=1024` unless the model/server reports a different native dimension.
- `Qwen/Qwen3-Reranker-0.6B` is served directly by vLLM via its `/rerank` endpoint (Jina/Cohere-compatible). vLLM requires `--hf_overrides` to configure the classifier token mapping for this model family.
- `Systran/faster-whisper-large-v3` is served by a custom ASR inference service (`inference/asr-faster-whisper/`), not the vLLM OpenAI server. faster-whisper (CTranslate2) streams arbitrarily long audio itself and returns word-level timestamps, so the OVS ASR stage never chunks for it. OVS does not run diarization; speaker labels are not produced.

---

## Architecture

Every model capability is provider-agnostic. The app cares about contracts:


| Capability  | App contract                                          | Cloud/default provider                                                  |
| ----------- | ----------------------------------------------------- | ----------------------------------------------------------------------- |
| ASR         | OpenAI-compatible `/audio/transcriptions` (word timestamps) | `whisper-1` at api.openai.com, or the local faster-whisper service |
| Embeddings  | OpenAI-compatible `/v1/embeddings`                    | OpenAI-compatible embedder                                              |
| Reranking   | Cohere-compatible `POST {base}/rerank`                | Optional; passthrough when off/unconfigured                             |
| VLM (ingestion + chat) | OpenAI-compatible chat/completions with vision | OpenAI-compatible chat/VLM endpoint                              |


The local stack replaces those endpoints with inference services:

```text
API/worker (on the host)
  -> localhost:8100/v1     Qwen/Qwen3.5-9B            (vllm-vlm)
  -> localhost:8101/v1     Qwen/Qwen3-Embedding-0.6B  (vllm-embed)
  -> localhost:8102/rerank Qwen/Qwen3-Reranker-0.6B   (vllm-reranker)
  -> localhost:8104        Systran/faster-whisper-large-v3 (asr-faster-whisper)
```

---

## Quick Start

### Prerequisites

```bash
docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
```

### One-time setup

No Hugging Face token is required for the default public models.

### Start the app with local inference services

The model servers are a separate, standalone project. Start them first, then start the app:

```bash
docker compose -f compose.models.yml up --build               # model servers (localhost:8100-8104)
docker compose -f compose.dev.yml up                          # the app (CPU)
docker compose -f compose.dev.yml -f compose.gpu.yml up       # the app (with an NVIDIA GPU, NVENC)
```

### Start app only, using hosted/cloud APIs

```bash
docker compose -f compose.dev.yml up                          # CPU
docker compose -f compose.dev.yml -f compose.gpu.yml up       # with an NVIDIA GPU (NVENC transcode)
```

### Reachability

`compose.models.yml` does **not** share a network with the app — it publishes each model
server to a host port, and the app connects over the host. The `.env` base URL therefore
depends on where the app runs:

| App (the caller) runs as… | `.env` base URL | Extra setup |
|---|---|---|
| Host process (`uvicorn`/`arq` on your machine) | `http://localhost:<port>/v1` | none |
| Container (`compose.yml`, production) | `http://host.docker.internal:<port>/v1` | none — `extra_hosts` is preconfigured on `api` + `worker` |
| Container (`compose.dev.yml`) | `http://host.docker.internal:<port>/v1` | add `extra_hosts: ["host.docker.internal:host-gateway"]` to the `api` + `worker` services |

The `.env.example` defaults use `localhost` (host-process). Ports: VLM `8100`, embed `8101`,
reranker `8102`, ASR `8104`.

---

## App Configuration

Set these in `.env` when running the local model stack.

### VLM (ingestion + chat)

Both VLMs can share one local server — point both triplets at it. (They are
separate so you can mix, e.g. a local caption model + a cloud agent model.)

```env
VLM_INGESTION_OPENAI_COMPATIBLE_BASE_URL=http://localhost:8100/v1
VLM_INGESTION_OPENAI_COMPATIBLE_API_KEY=local
VLM_INGESTION_OPENAI_COMPATIBLE_MODEL=qwen3.5-9b
VLM_CHAT_OPENAI_COMPATIBLE_BASE_URL=http://localhost:8100/v1
VLM_CHAT_OPENAI_COMPATIBLE_API_KEY=local
VLM_CHAT_OPENAI_COMPATIBLE_MODEL=qwen3.5-9b
```

### Embeddings

```env
EMBED_OPENAI_COMPATIBLE_BASE_URL=http://localhost:8101/v1
EMBED_OPENAI_COMPATIBLE_API_KEY=local
EMBED_OPENAI_COMPATIBLE_MODEL=qwen3-embed-0.6b
EMBED_DIM=1024
```

Changing `EMBED_DIM` after the Milvus collection is created requires dropping and
rebuilding the collection. The Milvus dense vector dimension must match the
embedding model output dimension.

### Reranker

```env
RERANKER_MODE=auto
RERANKER_COHERE_COMPATIBLE_BASE_URL=http://localhost:8102/v1
RERANKER_COHERE_COMPATIBLE_API_KEY=
RERANKER_COHERE_COMPATIBLE_MODEL=qwen3-reranker-0.6b
```

Search behavior:

- `off`: skip reranking and return Milvus hybrid/RRF results.
- `auto`: use the reranker when configured; fall back to Milvus hybrid/RRF if not.
- `required`: fail loudly when the reranker is unavailable or misconfigured.

### ASR

```env
ASR_OPENAI_COMPATIBLE_BASE_URL=http://localhost:8104/v1
ASR_OPENAI_COMPATIBLE_API_KEY=
ASR_OPENAI_COMPATIBLE_MODEL=large-v3
ASR_MAX_UPLOAD_BYTES=0
```

The service serves the OpenAI-compatible `/v1/audio/transcriptions` protocol.
faster-whisper streams arbitrarily long audio and returns word-level timestamps, so
`ASR_MAX_UPLOAD_BYTES=0` disables silence-chunking. OVS does not run diarization. For
the cloud path, point the same triplet at any OpenAI-compatible endpoint (e.g.
`whisper-1` at `https://api.openai.com/v1`) and set `ASR_MAX_UPLOAD_BYTES=25000000`
(files above it are silence-chunked before upload).

---

## Docker Compose Inference Services

`compose.models.yml` intentionally keeps every inference service separate:

```bash
# VLM / agent only
docker compose -f compose.models.yml up vllm-vlm

# Embedding only
docker compose -f compose.models.yml up vllm-embed

# Reranker only
docker compose -f compose.models.yml up vllm-reranker

# ASR only
docker compose -f compose.models.yml up asr-faster-whisper
```

For small GPUs, start one service at a time. For a larger single GPU, start the
set you need.

---

## Model Cache

Runtime model downloads stay inside Docker-managed container storage. Docker
image layers stay in Docker's image storage.

Cleanup:

```bash
docker compose -f compose.models.yml down
docker compose -f compose.dev.yml down
```

---

## Service Details

### `vllm-vlm` - Qwen3.5 VLM / agent

Model: `Qwen/Qwen3.5-9B`

Hugging Face: [https://huggingface.co/Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)

Purpose:

- Frame captioning and visual understanding.
- Agent/chat responses through the same OpenAI-compatible chat endpoint.

Served as `qwen3.5-9b`, published on `http://localhost:8100/v1`.

### `vllm-embed` - Qwen3 embedding

Model: `Qwen/Qwen3-Embedding-0.6B`

Hugging Face: [https://huggingface.co/Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)

Purpose:

- Dense vectors for Milvus hybrid search.
- Native output dimension should match `EMBED_DIM`.

Served as `qwen3-embed-0.6b`, published on `http://localhost:8101/v1`.

Local embedding servers typically do not support OpenAI's `dimensions`
truncation parameter. The app sends it only when
`EMBED_OPENAI_COMPATIBLE_BASE_URL` points at api.openai.com.

### `vllm-reranker` - Qwen3 reranker

Model: `Qwen/Qwen3-Reranker-0.6B`

Hugging Face: [https://huggingface.co/Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)

Purpose:

- Re-score candidate text segments after Milvus hybrid retrieval.

Served by the official vLLM image via its `/rerank` endpoint (Jina/Cohere-compatible).
No custom inference service code required.

vLLM requires `--hf_overrides` to configure the yes/no classifier token mapping
for Qwen3-Reranker. This is already set in `compose.models.yml`.

The app's HTTP reranker adapter calls:

```json
{
  "model": "qwen3-reranker-0.6b",
  "query": "...",
  "documents": ["...", "..."],
  "top_n": 10
}
```

Response shape from vLLM:

```json
{
  "results": [
    { "index": 0, "relevance_score": 0.92 }
  ]
}
```

### `asr-faster-whisper` - faster-whisper ASR

Model: `Systran/faster-whisper-large-v3`

Hugging Face: [https://huggingface.co/Systran/faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3)

Purpose:

- Local ASR (the default local backend).
- Streams arbitrarily long audio (CTranslate2 + PyAV) — no upload cap, no chunking.
- Word-level timestamps for citations.

Source: `inference/asr-faster-whisper/`

Keeps CTranslate2/cuDNN out of the main API image and exposes the app's local ASR
contract — word + timing only (OVS does not run diarization):

```json
[
  { "word": "hello", "start_sec": 0.0, "end_sec": 0.4 }
]
```

Configure via `FW_MODEL` (default `large-v3`), `FW_DEVICE` (default `cuda`), and
`FW_COMPUTE_TYPE` (default `float16`). The model cache persists in the
`fw-model-cache` volume across restarts.

---

## Troubleshooting

### OOM / CUDA out of memory

Lower `--gpu-memory-utilization` in `compose.models.yml` for the
offending service and stop other model services first.

### Milvus dimension mismatch

If you change `EMBED_DIM` after videos were already indexed, the API can fail
with a dimension mismatch. Drop the collection and reindex all videos:

```bash
python3 -c "
from pymilvus import MilvusClient
c = MilvusClient('http://localhost:19530')
c.drop_collection('segments')
print('dropped')
"
```

Then re-trigger ingestion for every video from the UI, or wipe and reupload.

### Slow first start

Model download happens on first start. Downloads stay inside Docker-managed
container storage.
