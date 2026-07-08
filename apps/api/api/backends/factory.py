# apps/api/backends/factory.py
"""Factory functions — instantiate concrete backends from settings."""

import logging

from openvideosearch_core.backends.asr import AsrBackend
from openvideosearch_core.backends.embedder import EmbedderBackend
from openvideosearch_core.backends.reranker import RerankerBackend
from openvideosearch_core.backends.storage import StorageBackend
from openvideosearch_core.backends.vlm import VLMBackend
from openvideosearch_core.config import Settings

from .storage.s3 import S3StorageBackend

logger = logging.getLogger(__name__)


def build_storage_backend(settings: Settings) -> StorageBackend:
    return S3StorageBackend()


def build_vlm_backend(settings: Settings) -> VLMBackend:
    from .gcp_auth import resolve_token_provider
    from .vlm.openai_compat import OpenAICompatBackend

    return OpenAICompatBackend(
        base_url=settings.vlm_ingestion_openai_compatible_base_url,
        api_key=settings.vlm_ingestion_openai_compatible_api_key or "not-used",
        model=settings.vlm_ingestion_openai_compatible_model,
        token_provider=resolve_token_provider(
            settings.vlm_ingestion_openai_compatible_service_account_file,
            settings.vlm_ingestion_openai_compatible_service_account_json,
        ),
    )


def build_asr_backend(settings: Settings) -> AsrBackend:
    if not settings.asr_openai_compatible_model:
        raise ValueError("ASR_OPENAI_COMPATIBLE_MODEL must be set (e.g. whisper-1, large-v3).")
    from .asr.openai_asr import OpenAICompatibleAsrBackend

    return OpenAICompatibleAsrBackend(
        api_key=settings.asr_openai_compatible_api_key,
        base_url=settings.asr_openai_compatible_base_url,
        model=settings.asr_openai_compatible_model,
        # 0 = the endpoint streams long audio itself (e.g. the bundled sidecar) —
        # silence-chunking is disabled entirely.
        max_upload_bytes=settings.asr_max_upload_bytes or None,
    )


def build_embedder_backend(settings: Settings) -> EmbedderBackend:
    if settings.embed_google_vertex_model:
        from .embedder.vertex_embedder import VertexEmbedder

        return VertexEmbedder()
    from .embedder.openai_embedder import OpenAIEmbedder

    return OpenAIEmbedder()


def build_reranker_backend(settings: Settings) -> RerankerBackend:
    from .reranker.passthrough import PassthroughReranker

    mode = settings.reranker_mode  # auto | off | required
    if mode == "off":
        return PassthroughReranker(quiet=True)
    if settings.reranker_cohere_compatible_base_url:
        from .reranker.cohere_compat import CohereCompatReranker

        return CohereCompatReranker()
    if mode == "required":
        raise ValueError(
            "RERANKER_MODE=required but no reranker is configured. Set "
            "RERANKER_COHERE_COMPATIBLE_BASE_URL (e.g. https://api.cohere.com/v2 or a "
            "local vLLM …/v1) plus its API key and model."
        )
    logger.warning(
        "No reranker configured (RERANKER_COHERE_COMPATIBLE_BASE_URL is empty) — search returns "
        "Milvus RRF-fused order without reranking, which lowers result quality. Configure a "
        "Cohere-compatible reranker, or set RERANKER_MODE=off to silence this."
    )
    return PassthroughReranker()
