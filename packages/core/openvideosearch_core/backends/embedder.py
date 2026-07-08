# packages/core/openvideosearch_core/backends/embedder.py
"""EmbedderBackend — abstract interface for dense text embeddings."""

from abc import ABC, abstractmethod


class EmbedderBackend(ABC):
    """Dense embedding provider (Cohere, OpenAI, local, etc.).

    Distinguishes query vs document embedding — many models use different
    representations for retrieval (asymmetric embedding).
    """

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""

    @abstractmethod
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents for indexing or retrieval."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Embedding vector dimension."""
