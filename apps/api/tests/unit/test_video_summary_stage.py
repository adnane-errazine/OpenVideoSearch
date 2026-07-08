"""video_summary stage — reasoning-model token headroom + empty-input filtering.

Guards the failure mode that left global summaries empty/garbage in production: a reasoning
ingestion model (gemini-*-flash with reasoning_effort) splits its token budget between thinking
and visible text, so a summary call whose API ceiling equals its visible target truncates to an
empty window summary. Empty windows then cascade — the global synthesis is handed an empty INPUT
and the model replies conversationally ("you haven't provided the sub-summaries yet…").

Two guards, both asserted here without needing a live reasoning model:
  1. _llm_call widens the API ceiling to target + reserve (thinking can't starve the output).
  2. _summarize_merge/_summarize_global drop blank inputs and never call the model with an
     empty INPUT.
"""

from typing import Any

from api.services.pipeline.stages import video_summary
from openvideosearch_core.backends.vlm import Message, VLMBackend
from openvideosearch_core.config import get_settings


class RecordingVLM(VLMBackend):
    """Records the prompt content and token ceiling of each call; returns fixed text."""

    def __init__(self) -> None:
        self.contents: list[str] = []
        self.max_tokens_seen: list[int | None] = []

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        self.contents.append(str(messages[-1]["content"]))
        self.max_tokens_seen.append(max_tokens)
        return {"choices": [{"message": {"content": "SYNTHESIZED"}}]}


async def test_llm_call_passes_token_cap_through():
    """_llm_call sends exactly the API cap it is given (no hidden adjustment)."""
    vlm = RecordingVLM()
    await video_summary._llm_call(vlm, "PROMPT", 1234)
    assert vlm.max_tokens_seen[0] == 1234


async def test_summary_call_uses_flat_ingestion_cap_with_headroom():
    """Summaries send the flat ingestion cap as the API ceiling, and that cap sits strictly above
    the visible-target ceiling — so a reasoning model always has thinking room and can't exhaust
    the budget and truncate to empty (the bug that left global summaries blank)."""
    vlm = RecordingVLM()
    settings = get_settings()
    enc = video_summary._encoder()
    await video_summary._summarize_global(["sub one", "sub two"], vlm, settings, enc)
    assert vlm.max_tokens_seen[0] == settings.vlm_ingestion_max_output_tokens
    assert settings.video_summary_max_output_tokens < settings.vlm_ingestion_max_output_tokens


async def test_global_summary_skips_llm_when_all_inputs_empty():
    """All-blank inputs → "" without ever feeding the model an empty INPUT (no garbage reply)."""
    vlm = RecordingVLM()
    enc = video_summary._encoder()
    out = await video_summary._summarize_global(["", "  ", "\n"], vlm, get_settings(), enc)
    assert out == ""
    assert vlm.contents == []


async def test_global_summary_filters_blank_inputs():
    """A blank window is dropped from the join — never an empty separator block in the prompt."""
    vlm = RecordingVLM()
    enc = video_summary._encoder()
    out = await video_summary._summarize_global(
        ["real one", "", "real two"], vlm, get_settings(), enc
    )
    assert out == "SYNTHESIZED"
    sent = vlm.contents[0]
    assert "real one" in sent and "real two" in sent
    assert "\n\n---\n\n\n\n---\n\n" not in sent  # no empty block from the dropped blank


async def test_merge_skips_llm_when_all_inputs_empty():
    vlm = RecordingVLM()
    enc = video_summary._encoder()
    out = await video_summary._summarize_merge(["", "   "], vlm, get_settings(), enc)
    assert out == ""
    assert vlm.contents == []
