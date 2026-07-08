# apps/api/backends/reranker/cohere_compat.py
"""CohereCompatReranker — cross-encoder reranking via any Cohere-compatible endpoint.

POST {base_url}/rerank
  headers: Authorization: Bearer <api_key>   (omitted when no key is configured)
  body: {"model": "...", "query": "...", "documents": [...], "top_n": N}
  response: {"results": [{"index": 0, "relevance_score": 0.92}, ...]}

Instances: Cohere (base_url=https://api.cohere.com/v2), vLLM (http://host:8000/v1),
Jina — anything speaking the Cohere/Jina rerank contract. Implementations that return
`score` instead of `relevance_score` are accepted too.
"""

import httpx
from openvideosearch_core.backends.reranker import RankedResult, RerankerBackend
from openvideosearch_core.config import get_settings


class CohereCompatReranker(RerankerBackend):
    def __init__(self) -> None:
        settings = get_settings()
        self._base_url = settings.reranker_cohere_compatible_base_url.rstrip("/")
        self._api_key = settings.reranker_cohere_compatible_api_key
        self._model = settings.reranker_cohere_compatible_model

    async def rerank(self, query: str, documents: list[str], top_n: int) -> list[RankedResult]:
        if not documents:
            return []
        payload = {
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
        }
        if self._model:
            payload["model"] = self._model
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(f"{self._base_url}/rerank", json=payload, headers=headers)
            resp.raise_for_status()
        results = resp.json().get("results", [])
        return [
            RankedResult(index=r["index"], score=r.get("relevance_score", r.get("score", 0.0)))
            for r in results
        ]
