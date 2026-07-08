# apps/api/backends/reranker/passthrough.py
"""PassthroughReranker — identity reranker used when no reranker is configured.

Returns the top_n documents in their original Milvus RRF score order without
any cross-encoder reranking. Logs a one-time info message so it's visible
in logs (not a warning — passthrough is a valid intentional configuration).
"""

import logging

from openvideosearch_core.backends.reranker import RankedResult, RerankerBackend

logger = logging.getLogger(__name__)

_logged = False


class PassthroughReranker(RerankerBackend):
    """Identity reranker — preserves Milvus RRF retrieval order, no API call."""

    def __init__(self, *, quiet: bool = False) -> None:
        global _logged
        if not quiet and not _logged:
            logger.info(
                "Reranker: passthrough (Milvus RRF order). "
                "Set RERANKER_COHERE_COMPATIBLE_BASE_URL (+ key/model) "
                "to enable cross-encoder reranking."
            )
            _logged = True

    async def rerank(self, query: str, documents: list[str], top_n: int) -> list[RankedResult]:
        return [RankedResult(index=i, score=1.0) for i in range(min(top_n, len(documents)))]
