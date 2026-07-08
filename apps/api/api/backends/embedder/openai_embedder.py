# apps/api/backends/embedder/openai_embedder.py
"""OpenAIEmbedder — dense embeddings via any OpenAI-compatible endpoint."""

from openai import AsyncOpenAI
from openvideosearch_core.backends.embedder import EmbedderBackend
from openvideosearch_core.config import get_settings


class OpenAIEmbedder(EmbedderBackend):
    """OpenAI-compatible embedding backend.

    Works with OpenAI (text-embedding-3-small), vLLM pooling models, TEI, Cohere's
    compatibility API, etc. Reads the EMBED_OPENAI_COMPATIBLE_* triplet + EMBED_DIM
    from settings.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self._dim = settings.embed_dim
        self._model = settings.embed_openai_compatible_model
        base_url = settings.embed_openai_compatible_base_url
        # Only OpenAI itself supports the `dimensions` truncation parameter — skip it
        # for every other instance (most local/compat servers reject it).
        self._custom_endpoint = "api.openai.com" not in base_url
        self._client = AsyncOpenAI(
            api_key=settings.embed_openai_compatible_api_key or "not-used",
            base_url=base_url,
        )

    @property
    def dimension(self) -> int:
        return self._dim

    async def embed_query(self, text: str) -> list[float]:
        kw = {} if self._custom_endpoint else {"dimensions": self._dim}
        response = await self._client.embeddings.create(model=self._model, input=text, **kw)
        return response.data[0].embedding

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        kw = {} if self._custom_endpoint else {"dimensions": self._dim}
        response = await self._client.embeddings.create(model=self._model, input=texts, **kw)
        return [d.embedding for d in sorted(response.data, key=lambda x: x.index)]
