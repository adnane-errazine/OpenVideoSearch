"""Unit tests for the reasoning-trace plumbing (no DB, no model calls).

Covers the four structural invariants of the reasoning design:
- the streaming accumulator captures reasoning on a channel separate from answer text
- compaction's summarizer input (render_message) never sees reasoning
- cross-turn replay (replay_native) round-trips reasoning onto assistant messages
- llm_client routes vLLM-only knobs to extra_body and strips reasoning for OpenAI-native
"""

from types import SimpleNamespace

from api.db.models import MessageRecord
from api.services.agent.context_builder import render_message, replay_native
from api.services.agent.runtime.llm_client import LLMClient
from api.services.agent.runtime.stream import StreamAccumulator


def _chunk(*, content=None, reasoning=None, finish_reason=None):
    delta = SimpleNamespace(content=content, reasoning=reasoning, tool_calls=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)], usage=None
    )


async def _aiter(items):
    for item in items:
        yield item


class TestStreamAccumulatorReasoning:
    async def test_reasoning_is_separate_from_text(self):
        acc = StreamAccumulator()
        seen: list[str] = []

        async def on_reasoning(text):
            seen.append(text)

        stream = _aiter(
            [
                _chunk(reasoning="think "),
                _chunk(reasoning="hard"),
                _chunk(content="answer"),
                _chunk(finish_reason="stop"),
            ]
        )
        text_out = [t async for t in acc.consume(stream, reasoning_cb=on_reasoning)]

        # Reasoning never leaks into the yielded answer stream.
        assert text_out == ["answer"]
        assert "".join(seen) == "think hard"
        msg = acc.assembled_message()
        assert msg["content"] == "answer"
        assert msg["reasoning"] == "think hard"
        assert acc.finish_reason == "stop"

    async def test_no_reasoning_means_no_key(self):
        acc = StreamAccumulator()
        stream = _aiter([_chunk(content="hi"), _chunk(finish_reason="stop")])
        _ = [t async for t in acc.consume(stream)]
        assert "reasoning" not in acc.assembled_message()


class TestReasoningStaysOutOfCompaction:
    def test_render_message_omits_assistant_reasoning(self):
        row = MessageRecord(
            thread_id="t",
            run_id="r",
            sequence_number=1,
            role="assistant",
            content="the answer",
            record_metadata={"reasoning": "SECRET_COT"},
        )
        rendered = render_message(row, {})
        assert rendered == "assistant: the answer"
        assert "SECRET_COT" not in rendered

    def test_render_message_tool_call_row_stays_invisible(self):
        row = MessageRecord(
            thread_id="t",
            run_id="r",
            sequence_number=1,
            role="assistant_tool_call",
            content="",
            record_metadata={"reasoning": "SECRET_COT", "tool_calls": []},
        )
        assert "SECRET_COT" not in render_message(row, {})


class TestReasoningReplaysAcrossTurns:
    def test_replay_round_trips_reasoning(self):
        rows = [
            MessageRecord(
                thread_id="t",
                run_id="r",
                sequence_number=1,
                role="assistant_tool_call",
                content="",
                record_metadata={
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "x", "arguments": "{}"},
                        }
                    ],
                    "reasoning": "step reasoning",
                },
            ),
            MessageRecord(
                thread_id="t",
                run_id="r",
                sequence_number=2,
                role="tool_result",
                tool_call_id="c1",
                content="res",
            ),
            MessageRecord(
                thread_id="t",
                run_id="r",
                sequence_number=3,
                role="assistant",
                content="final",
                record_metadata={"reasoning": "final reasoning"},
            ),
        ]
        native = replay_native(rows)
        assert native[0]["reasoning"] == "step reasoning"
        assert native[-1]["reasoning"] == "final reasoning"

    def test_replay_without_reasoning_has_no_key(self):
        row = MessageRecord(
            thread_id="t", run_id="r", sequence_number=1, role="assistant", content="hi"
        )
        assert "reasoning" not in replay_native([row])[0]


class TestLLMClientReasoningPlumbing:
    def _vllm(self) -> LLMClient:
        return LLMClient(base_url="http://localhost:8000/v1", api_key="x", model="m")

    def _openai(self) -> LLMClient:
        return LLMClient(base_url="https://api.openai.com/v1", api_key="x", model="gpt")

    def test_vllm_routes_vllm_only_knobs_to_extra_body(self):
        s = self._vllm()._adapt_settings(
            {
                "max_completion_tokens": 100,
                "reasoning_effort": "high",
                "thinking_token_budget": 256,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        assert s["max_tokens"] == 100 and "max_completion_tokens" not in s
        assert s["reasoning_effort"] == "high"  # stays top-level
        assert s["extra_body"] == {
            "thinking_token_budget": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        }

    def test_openai_native_drops_vllm_only_knobs(self):
        s = self._openai()._adapt_settings(
            {
                "max_completion_tokens": 100,
                "reasoning_effort": "high",
                "thinking_token_budget": 256,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        assert s["max_completion_tokens"] == 100  # native keeps the name
        assert s["reasoning_effort"] == "high"
        assert "extra_body" not in s

    def test_none_values_are_dropped(self):
        s = self._vllm()._adapt_settings({"max_completion_tokens": 100, "reasoning_effort": None})
        assert "reasoning_effort" not in s

    def test_outbound_strips_reasoning_for_openai_native(self):
        msgs = [{"role": "assistant", "content": "a", "reasoning": "cot"}]
        assert "reasoning" not in self._openai()._outbound_messages(msgs)[0]

    def test_outbound_keeps_reasoning_for_vllm(self):
        msgs = [{"role": "assistant", "content": "a", "reasoning": "cot"}]
        assert self._vllm()._outbound_messages(msgs)[0]["reasoning"] == "cot"
