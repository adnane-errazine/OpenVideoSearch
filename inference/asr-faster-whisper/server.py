"""faster-whisper ASR sidecar (local default).

Speaks the OpenAI-compatible transcription protocol so OVS needs no special backend:

    POST /v1/audio/transcriptions  (multipart: file, model, language, response_format)
    → verbose_json: {"text": ..., "words": [{"word": "hello", "start": 0.0, "end": 0.4}]}

faster-whisper (CTranslate2 + PyAV) streams arbitrarily long audio itself, so set
ASR_MAX_UPLOAD_BYTES=0 (no chunking). Word timestamps are required for citations, so
they are always produced regardless of timestamp_granularities; words carry leading
spaces from the tokenizer and are stripped here to satisfy the bare-token contract.

The model (Systran/faster-whisper-large-v3) is downloaded from HuggingFace on first
start into HF_HOME (mounted volume, so it survives restarts).

App config: ASR_OPENAI_COMPATIBLE_BASE_URL=http://localhost:8104/v1,
            ASR_OPENAI_COMPATIBLE_MODEL=large-v3 (informational; this server runs
            FW_MODEL regardless), ASR_MAX_UPLOAD_BYTES=0
"""

import asyncio
import logging
import os
import tempfile
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, UploadFile
from faster_whisper import BatchedInferencePipeline, WhisperModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_ID = os.environ.get("FW_MODEL", "large-v3")
DEVICE = os.environ.get("FW_DEVICE", "cuda")
COMPUTE_TYPE = os.environ.get("FW_COMPUTE_TYPE", "float16")
VAD_FILTER = os.environ.get("FW_VAD_FILTER", "true").lower() == "true"
# Batched inference VAD-chunks the file and decodes chunks together on the GPU — a large
# per-file speedup, so the queue behind _inference_lock drains far faster. Tune to fit VRAM
# (large-v3 ≈ 3 GB weights + batch activations; lower if a CUDA OOM appears on an 8 GB card).
BATCH_SIZE = int(os.environ.get("FW_BATCH_SIZE", "8"))

_model: WhisperModel | None = None
_pipeline: BatchedInferencePipeline | None = None
# One shared CTranslate2 model is not safe to drive from concurrent threads, and the arq
# worker can issue parallel /transcribe calls. Serialize inference so only one runs at a time
# (a single GPU does one large-v3 decode at a time anyway; extra calls queue here).
_inference_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model, _pipeline
    logger.info("Loading faster-whisper %s on %s (%s) …", MODEL_ID, DEVICE, COMPUTE_TYPE)
    _model = WhisperModel(MODEL_ID, device=DEVICE, compute_type=COMPUTE_TYPE)
    _pipeline = BatchedInferencePipeline(model=_model)
    logger.info("Model ready (batched inference, batch_size=%d).", BATCH_SIZE)
    yield


app = FastAPI(lifespan=lifespan)


def _run_inference(audio_path: str, language: str) -> list[dict]:
    """CPU/GPU-bound inference — must run in a thread, not on the event loop.

    `transcribe` returns a lazy generator; iterating it drives the actual decoding and
    keeps memory bounded for hours-long audio (segments are consumed one at a time).
    """
    assert _pipeline is not None
    segments, _info = _pipeline.transcribe(
        audio_path,
        language=language or None,  # None → auto-detect
        word_timestamps=True,
        vad_filter=VAD_FILTER,
        batch_size=BATCH_SIZE,
    )
    words: list[dict] = []
    for segment in segments:
        for w in segment.words or []:
            token = w.word.strip()
            if token:
                words.append({"word": token, "start": round(w.start, 3), "end": round(w.end, 3)})
    return words


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    model: str = Form(default=""),  # informational — this server runs FW_MODEL  # noqa: ARG001
    language: str = Form(default="en"),
    response_format: str = Form(default="verbose_json"),  # noqa: ARG001 — always verbose_json
):
    # Stream the upload to a temp file (audio may be hours long — never buffer it all in
    # RAM), then transcribe by path. faster-whisper/PyAV demux the container itself.
    # (timestamp_granularities[] is accepted and ignored — words are always produced.)
    suffix = os.path.splitext(file.filename or "")[1] or ".flac"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        while chunk := await file.read(1024 * 1024):
            tmp.write(chunk)
        tmp.flush()
        # Uploads may overlap; only the model inference is serialized.
        async with _inference_lock:
            words = await asyncio.to_thread(_run_inference, tmp.name, language)
    return {
        "task": "transcribe",
        "language": language,
        "duration": words[-1]["end"] if words else 0.0,
        "text": " ".join(w["word"] for w in words),
        "words": words,
    }


@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_ID, "device": DEVICE}
