# packages/core/openvideosearch_core/backends/vlm.py
"""Abstract VLMBackend — OpenAI-format chat interface."""

import base64
from abc import ABC, abstractmethod
from typing import Any, TypedDict


class Message(TypedDict, total=False):
    role: str
    content: str | list[dict[str, Any]]


class VLMBackend(ABC):
    @abstractmethod
    async def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """OpenAI-format chat completion. Returns raw API response dict."""


def image_content_block(jpeg_bytes: bytes) -> dict[str, Any]:
    """Return an OpenAI-compatible image_url content block for a JPEG frame.

    Works with any OpenAI-compatible endpoint (vLLM + qwen3.5-9b, GPT-*, etc.).

    Returns:
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
    """
    b64 = base64.b64encode(jpeg_bytes).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


def message_text(response: dict[str, Any]) -> str:
    """Assistant text from an OpenAI-format chat response, parsed defensively.

    Some providers return no choices or a *null* `message` (e.g. Gemini on a safety
    block or an empty/truncated generation) rather than empty content. Return "" in
    those cases instead of raising AttributeError; callers treat "" as "model produced
    nothing" and degrade (empty summary/caption) rather than failing the whole stage.
    """
    choices = response.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return message.get("content") or ""
