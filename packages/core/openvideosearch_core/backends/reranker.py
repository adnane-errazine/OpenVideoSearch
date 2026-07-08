# packages/core/openvideosearch_core/backends/reranker.py
"""RerankerBackend — abstract interface for cross-encoder reranking."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class RankedResult:
    index: int  # position in the original documents list
    score: float  # relevance score (higher = more relevant)


class RerankerBackend(ABC):
    @abstractmethod
    async def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> list[RankedResult]:
        """Rerank *documents* by relevance to *query*, return *top_n* results."""
