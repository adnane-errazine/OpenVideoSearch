"""Tokenizer-backed budget accounting for agent context assembly."""

import json
from functools import cached_property
from typing import Any

import tiktoken
from openvideosearch_core.config import Settings

from api.db.models import AssetRecord, MessageRecord
from api.services.agent.asset_content import asset_image_parts, content_parts_without_binary


class TokenCounter:
    """Counts text with a tokenizer and estimates non-text model input."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @cached_property
    def encoding(self) -> tiktoken.Encoding:
        model_name = self._settings.agent_tokenizer_model_name or _runtime_model_name(
            self._settings
        )
        try:
            return tiktoken.encoding_for_model(model_name)
        except KeyError:
            try:
                return tiktoken.get_encoding("o200k_base")
            except ValueError:
                return tiktoken.get_encoding("cl100k_base")

    def count_text(self, text: str | None) -> int:
        if not text:
            return 0
        return len(self.encoding.encode(text))

    def count_json(self, value: Any) -> int:
        return self.count_text(json.dumps(value, ensure_ascii=False, default=str))

    def count_message(self, message: MessageRecord) -> int:
        if message.token_count_estimate is not None:
            return message.token_count_estimate
        payload = {
            "role": message.role,
            "content": message.content or "",
            "asset_ids": message.asset_ids,
            "tool_name": message.tool_name,
            "metadata": message.record_metadata,
        }
        total = self.count_json(payload)
        # content_parts (image blocks) aren't in the JSON payload above; budget the per-image
        # estimate so a message carrying images without a cached estimate isn't counted as ~0.
        for part in message.content_parts or []:
            if isinstance(part, dict) and part.get("type") == "image_url":
                total += self._settings.agent_image_token_estimate
        return total

    def count_native_messages(self, messages: list[dict]) -> int:
        """Token estimate for the in-memory OpenAI-shaped message list.

        The one counter used for the live mid-run measure and any in-memory sizing: counts
        text content, reasoning, and tool_calls; image blocks count as the per-image estimate
        (not their base64). Reconcile against usage.prompt_tokens after each call for accuracy.
        """
        total = 0
        for m in messages:
            content = m.get("content")
            if isinstance(content, str):
                total += self.count_text(content)
            elif isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text":
                        total += self.count_text(block.get("text", ""))
                    elif block.get("type") == "image_url":
                        total += self._settings.agent_image_token_estimate
            if m.get("reasoning"):
                total += self.count_text(m["reasoning"])
            if m.get("tool_calls"):
                total += self.count_json(m["tool_calls"])
        return total

    def count_asset_manifest_entry(self, entry: dict[str, Any]) -> int:
        return self.count_json(entry)

    def count_asset_content(self, asset: AssetRecord) -> int:
        return self.count_text(asset.content_text) + self.count_asset_images(asset)

    def count_asset_images(self, asset: AssetRecord) -> int:
        return len(asset_image_parts(asset)) * self._settings.agent_image_token_estimate

    def count_content_parts_public(self, parts: list[Any]) -> int:
        return self.count_json(content_parts_without_binary(parts))

    def usable_input_budget(self, system_overhead: int = 0) -> int:
        # The input ceiling — the prompt-size limit, distinct from the output cap
        # (agent_max_output_tokens). The one line the status signal, the donut, and both
        # compaction triggers all read. Explicit via agent_max_input_tokens; otherwise the
        # window minus two reserves (one for the answer floor, one for the safety buffer).
        s = self._settings
        input_ceiling = s.agent_max_input_tokens or (
            s.agent_context_window_tokens - 2 * s.agent_reserve_tokens
        )
        return max(1, input_ceiling - system_overhead)


def _runtime_model_name(settings: Settings) -> str:
    return settings.vlm_chat_openai_compatible_model
