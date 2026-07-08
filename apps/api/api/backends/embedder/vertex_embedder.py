"""VertexEmbedder — dense embeddings via Vertex AI's native :predict API.

Vertex serves Google's embedding models (gemini-embedding-001, text-embedding-005, …)
on the `publishers/google/models/{model}:predict` endpoint. Vertex's OpenAI-compatible
shim does NOT serve them ("OpenMaaS model … not supported"), so this is a dedicated
adapter rather than the OpenAI-compatible embedder. Auth is a rotating service-account
OAuth2 token (same provider the Vertex chat VLM uses). The native API takes a `task_type`,
so queries and documents are embedded asymmetrically (RETRIEVAL_QUERY / RETRIEVAL_DOCUMENT)
for better retrieval.
"""

import asyncio

import httpx
from openvideosearch_core.backends.embedder import EmbedderBackend
from openvideosearch_core.config import get_settings

from ..gcp_auth import resolve_token_provider

# Vertex caps instances per :predict request (and total tokens); stay well under both.
_MAX_BATCH = 20

# Vertex drops connections under load and rate-limits (429) when a batch upload floods the
# embedding quota; retry transient errors, 429, and 5xx with backoff so one blip doesn't fail a
# whole ingestion. Mirrors the chat client's max_retries=5 (llm_client.py). Other 4xx are real
# errors — raised immediately.
_RETRY_ATTEMPTS = 6
_MAX_BACKOFF_SEC = 30.0
_TRANSIENT = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.RemoteProtocolError,
)


def _retry_after_seconds(resp: httpx.Response) -> float | None:
    """Honor a Retry-After header in delta-seconds form; None if absent or an HTTP-date."""
    raw = resp.headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return None  # HTTP-date form — fall back to exponential backoff


async def _post_with_retry(
    client: httpx.AsyncClient, url: str, body: dict, headers: dict
) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(_RETRY_ATTEMPTS):
        backoff = min(0.5 * 2**attempt, _MAX_BACKOFF_SEC)
        try:
            resp = await client.post(url, json=body, headers=headers)
        except _TRANSIENT as exc:
            last_exc = exc
        else:
            # 429 (rate limit) and 5xx are transient — retry. Other 4xx are real errors.
            if resp.status_code != 429 and resp.status_code < 500:
                resp.raise_for_status()  # 2xx → return; other 4xx → raise (not retryable)
                return resp
            last_exc = httpx.HTTPStatusError(
                f"retryable status {resp.status_code}", request=resp.request, response=resp
            )
            after = _retry_after_seconds(resp)
            if after is not None:
                backoff = min(after, _MAX_BACKOFF_SEC)
        if attempt < _RETRY_ATTEMPTS - 1:
            await asyncio.sleep(backoff)
    assert last_exc is not None
    raise last_exc


class VertexEmbedder(EmbedderBackend):
    """Google Vertex AI text embeddings over the native predict protocol."""

    def __init__(self) -> None:
        settings = get_settings()
        self._dim = settings.embed_dim
        self._model = settings.embed_google_vertex_model
        location = settings.embed_google_vertex_location
        project = settings.embed_google_vertex_project
        self._url = (
            f"https://{location}-aiplatform.googleapis.com/v1/projects/{project}"
            f"/locations/{location}/publishers/google/models/{self._model}:predict"
        )
        token_provider = resolve_token_provider(
            settings.embed_google_vertex_service_account_file,
            settings.embed_google_vertex_service_account_json,
        )
        if token_provider is None:
            raise ValueError(
                "VertexEmbedder requires Google auth. Set EMBED_GOOGLE_VERTEX_SERVICE_ACCOUNT_JSON "
                "(inline JSON content) or EMBED_GOOGLE_VERTEX_SERVICE_ACCOUNT_FILE (path to file)."
            )
        self._token = token_provider

    @property
    def dimension(self) -> int:
        return self._dim

    async def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []
        token = await self._token()
        headers = {"Authorization": f"Bearer {token}"}
        out: list[list[float]] = []
        async with httpx.AsyncClient(timeout=120.0) as client:
            for i in range(0, len(texts), _MAX_BATCH):
                batch = texts[i : i + _MAX_BATCH]
                body = {"instances": [{"content": t, "task_type": task_type} for t in batch]}
                resp = await _post_with_retry(client, self._url, body, headers)
                out.extend(p["embeddings"]["values"] for p in resp.json()["predictions"])
        return out

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], "RETRIEVAL_QUERY"))[0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts, "RETRIEVAL_DOCUMENT")
