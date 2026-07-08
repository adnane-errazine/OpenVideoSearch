"""LLMClient — the only module in this package that touches the OpenAI SDK.

Centralises base_url, api_key, and model name. Any provider switch (OpenAI → local
vLLM → another OpenAI-compatible endpoint) is a single change in llm_model.py; no
other module imports AsyncOpenAI.

Two methods:
  complete()        — non-streaming, returns the ChatCompletion object directly.
                      Used by Agent._loop when stream=False (searcher, compaction).
  complete_stream() — streaming with stream_options={"include_usage": True}.
                      Returns a raw async iterator of ChatCompletionChunk objects.
                      StreamAccumulator in stream.py consumes it.

model_settings are passed as **kwargs to the underlying create() call. Call sites
always use {"max_completion_tokens": N}. This client normalises that to max_tokens
for non-OpenAI endpoints (local vLLM, LM Studio, etc.) which follow the older spec.
"""

from openai import AsyncOpenAI, BadRequestError

from api.backends.gcp_auth import TokenProvider

_OPENAI_NATIVE_HOST = "api.openai.com"

# vLLM-specific knobs that are not part of the OpenAI request schema. They must travel
# under extra_body, and are dropped entirely against an OpenAI-native endpoint.
_EXTRA_BODY_KEYS = frozenset({"thinking_token_budget", "chat_template_kwargs"})


class LLMClient:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        token_provider: TokenProvider | None = None,
    ) -> None:
        # max_retries=5 (SDK default 2): ride out Vertex 429 throttling — the SDK does exponential
        # backoff and honors the Retry-After header on rate-limit responses.
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=5)
        self._model = model
        self._openai_native = _OPENAI_NATIVE_HOST in base_url
        # Some strict OpenAI-compatible instances (e.g. Gemini's compat endpoint) reject
        # the vLLM extra_body knobs as unknown fields. Learned at runtime: flipped off
        # after the first such 400, so every later call skips them outright.
        self._extra_body_ok = True
        # Optional vendor-neutral auth hook: when set, a fresh bearer token is fetched
        # and applied before each request (e.g. Vertex AI's rotating OAuth2 tokens).
        self._token_provider = token_provider

    async def _ensure_auth(self) -> None:
        if self._token_provider is not None:
            self._client.api_key = await self._token_provider()

    def _adapt_settings(self, settings: dict | None) -> dict:
        """Normalise model_settings for the target provider.

        - max_completion_tokens → max_tokens on non-OpenAI endpoints (vLLM, LM Studio).
        - reasoning_effort stays a top-level kwarg (the OpenAI SDK and vLLM both accept it).
        - vLLM-only knobs (thinking_token_budget, chat_template_kwargs) move under extra_body
          for vLLM, and are dropped against OpenAI-native (they are not in its schema).
        - None-valued keys are dropped (an unset knob must not be sent).
        """
        if not settings:
            return {}
        s = {k: v for k, v in settings.items() if v is not None}
        if not self._openai_native and "max_completion_tokens" in s:
            s["max_tokens"] = s.pop("max_completion_tokens")
        extra_body: dict = {}
        for key in list(s):
            if key in _EXTRA_BODY_KEYS:
                value = s.pop(key)
                if not self._openai_native and self._extra_body_ok:
                    extra_body[key] = value
        if extra_body:
            s["extra_body"] = {**extra_body, **(s.get("extra_body") or {})}
        return s

    async def _create(self, kwargs: dict):
        try:
            return await self._client.chat.completions.create(**kwargs)
        except BadRequestError:
            # A 400 on a request carrying extra_body usually means a strict endpoint
            # rejected the vLLM-only knobs. Drop them, remember, retry once — a 400
            # with a different cause re-raises from the retry unchanged.
            if "extra_body" not in kwargs:
                raise
            self._extra_body_ok = False
            kwargs = {k: v for k, v in kwargs.items() if k != "extra_body"}
            return await self._client.chat.completions.create(**kwargs)

    def _outbound_messages(self, messages: list[dict]) -> list[dict]:
        """Strip the round-tripped `reasoning` field against an OpenAI-native endpoint.

        vLLM wants prior-turn reasoning passed back on assistant messages (interleaved
        thinking, cache continuity); OpenAI Chat Completions rejects the unknown field.
        OpenAI never emits reasoning here, so this only guards against a proxy that both
        emits and rejects it. Rebuilds the list only when a strip is actually needed.
        """
        if not self._openai_native or not any("reasoning" in m for m in messages):
            return messages
        return [{k: v for k, v in m.items() if k != "reasoning"} for m in messages]

    async def complete(
        self,
        *,
        messages: list[dict],
        tools: list[dict] | None = None,
        response_format: dict | None = None,
        model_settings: dict | None = None,
    ):
        await self._ensure_auth()
        kwargs: dict = {
            "model": self._model,
            "messages": self._outbound_messages(messages),
            **self._adapt_settings(model_settings),
        }
        if tools:
            kwargs["tools"] = tools
        if response_format:
            kwargs["response_format"] = response_format
        return await self._create(kwargs)

    async def complete_stream(
        self,
        *,
        messages: list[dict],
        tools: list[dict] | None = None,
        response_format: dict | None = None,
        model_settings: dict | None = None,
    ):
        await self._ensure_auth()
        kwargs: dict = {
            "model": self._model,
            "messages": self._outbound_messages(messages),
            "stream": True,
            "stream_options": {"include_usage": True},
            **self._adapt_settings(model_settings),
        }
        if tools:
            kwargs["tools"] = tools
        if response_format:
            kwargs["response_format"] = response_format
        return await self._create(kwargs)
