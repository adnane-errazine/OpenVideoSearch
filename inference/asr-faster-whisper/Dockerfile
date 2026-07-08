# CUDA 12 + cuDNN 9 runtime — CTranslate2 (faster-whisper's backend) links cuBLAS and
# cuDNN 9 directly; this base image bundles both, no torch needed.
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip \
 && rm -rf /var/lib/apt/lists/*

# Pinned for reproducible sidecar builds (the main app is uv.lock-pinned; this isn't part of
# that workspace). Re-pin after a verified
# `docker compose -f compose.models.yml build asr-faster-whisper`.
#   - huggingface_hub is held to the 0.x line faster-whisper 1.1.1 targets: hub 1.x dropped the
#     transitive `requests` dependency (and changed download APIs), which makes faster-whisper's
#     `import requests` fail at startup. `requests` is also listed explicitly since faster-whisper
#     imports it directly.
RUN pip3 install --no-cache-dir \
    "fastapi==0.115.6" \
    "uvicorn[standard]==0.34.0" \
    "python-multipart==0.0.20" \
    "huggingface_hub==0.27.1" \
    "requests==2.32.3" \
    "faster-whisper==1.1.1"

COPY server.py .

# Run as non-root; the model cache (HF_HOME) must be writable by that user. A named
# volume initializes from this dir's ownership, so app:app owns the persisted cache.
ENV HF_HOME=/models
RUN groupadd --system app && useradd --system --gid app app \
 && mkdir -p /models && chown -R app:app /models
USER app

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
