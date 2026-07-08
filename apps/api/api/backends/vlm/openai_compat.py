# apps/api/backends/vlm/openai_compat.py
"""OpenAI-compatible VLM backend — works with OpenAI and local vLLM endpoints.

One backend serves both the cloud (`VLM_PROVIDER=openai`) and local vLLM
(`VLM_PROVIDER=local`) paths; the factory injects the right base_url / api_key /
model. The only behavioural difference between the two is the token-limit
parameter name: OpenAI uses `max_completion_tokens`; most local servers still
follow the older `max_tokens` name. This backend detects which to use from the
configured base_url.
"""

from typing import Any

from openai import AsyncOpenAI
from openvideosearch_core.backends.vlm import Message, VLMBackend
from openvideosearch_core.config import get_settings

from api.backends.gcp_auth import TokenProvider

_OPENAI_NATIVE_HOST = "api.openai.com"

# Transient endpoint failures (429 / 5xx / connection drops) are retried by the SDK with
# exponential backoff. Bumped above the SDK default (2) so ingestion rides out brief provider
# blips instead of failing a segment — segment enrichment is fail-loud, so this resilience is
# what keeps a momentary hiccup from failing a whole ingest.
_VLM_MAX_RETRIES = 4


class OpenAICompatBackend(VLMBackend):
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        token_provider: TokenProvider | None = None,
    ) -> None:
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=_VLM_MAX_RETRIES)
        self._model = model
        self._openai_native = _OPENAI_NATIVE_HOST in base_url
        # Optional vendor-neutral auth hook: a fresh bearer token is applied before each
        # request when set (e.g. Vertex AI's rotating OAuth2 tokens).
        self._token_provider = token_provider

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        if max_tokens is None:
            max_tokens = get_settings().vlm_ingestion_max_output_tokens
        if self._token_provider is not None:
            self._client.api_key = await self._token_provider()
        # OpenAI uses max_completion_tokens; vLLM/local endpoints use max_tokens.
        token_param = "max_completion_tokens" if self._openai_native else "max_tokens"
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            token_param: max_tokens,
            "temperature": temperature,
        }
        # Optional reasoning budget for ingestion captions/summaries. "" omits it (model default);
        # a low tier keeps captioning cheap and fast. Top-level kwarg — Gemini's compat endpoint
        # maps it to a thinking budget; gated so non-reasoning models stay unaffected.
        reasoning_effort = get_settings().vlm_ingestion_reasoning_effort
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
        if tools:
            kwargs["tools"] = tools
        response = await self._client.chat.completions.create(**kwargs)
        return response.model_dump()
