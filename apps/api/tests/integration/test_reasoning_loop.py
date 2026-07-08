"""Reasoning capture, within-turn round-trip, and truncation through the real Agent._loop.

Drives the loop (stream=False) with a ScriptedLLMClient that now carries a `reasoning`
field and a `finish_reason`. Asserts the orchestrator/searcher loop surfaces the final
reasoning, replays interleaved reasoning into the next round (the cache/continuity lever),
and converts a reasoning-starved empty answer into OutputTruncated rather than a schema retry.
"""

import pytest
from api.services.agent.runtime import Agent, RunContext, Tool, UsageLimits
from api.services.agent.runtime.errors import OutputTruncated

from .scripted import ScriptedLLMClient, ScriptedResponse, ToolCallSpec, make_deps


async def fake_search(ctx: RunContext) -> dict:  # noqa: ARG001 — ctx marks a context tool
    return {"asset_ref": "asset_1", "content_text": "body"}


def _agent(script) -> Agent:
    return Agent(
        ScriptedLLMClient(script),
        output_type=str,
        instructions="SYS",
        tools=[Tool.from_fn(fake_search, runtime_persisted=True, creates_asset=True)],
    )


@pytest.fixture
def usage_limits():
    return UsageLimits(request_limit=10, tool_calls_limit=10)


class TestLoopReasoning:
    async def test_final_reasoning_is_surfaced(self, usage_limits):
        agent = _agent([ScriptedResponse(content="answer", reasoning="final thoughts")])
        out = await agent.run("Q", deps=make_deps(), usage_limits=usage_limits)
        assert out.output == "answer"
        assert out.reasoning() == "final thoughts"

    async def test_interleaved_reasoning_round_trips_into_next_round(self, usage_limits):
        agent = _agent(
            [
                ScriptedResponse(
                    tool_calls=[ToolCallSpec("fake_search", "{}", "c1")], reasoning="why search"
                ),
                ScriptedResponse(content="answer", reasoning="final"),
            ]
        )
        client: ScriptedLLMClient = agent._client  # type: ignore[assignment]
        out = await agent.run("Q", deps=make_deps(), usage_limits=usage_limits)
        assert out.reasoning() == "final"
        # Round 2's payload carries the tool-calling assistant message, reasoning attached —
        # this is what gives the model interleaved within-turn reasoning continuity.
        second_payload = client.captured[1]
        asst = next(m for m in second_payload if m["role"] == "assistant" and m.get("tool_calls"))
        assert asst["reasoning"] == "why search"

    async def test_empty_content_with_length_finish_raises_truncated(self, usage_limits):
        agent = _agent([ScriptedResponse(content=None, finish_reason="length")])
        with pytest.raises(OutputTruncated):
            await agent.run("Q", deps=make_deps(), usage_limits=usage_limits)
