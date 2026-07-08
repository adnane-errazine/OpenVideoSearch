"""Scenario A — within-run native loop: ephemeral tail + in-place unload.

Drives the real Agent._loop (stream=False) with a ScriptedLLMClient and two fake tools:
a creates_asset-style tool and an unload tool that returns _context_edits. Asserts the
volatile bookkeeping rides the tail (never the front block), and that unload replaces the
asset's inline content in place (no double-history, content shrinks not grows).
"""

import pytest
from api.services.agent.runtime import Agent, RunContext, Tool

from .scripted import (
    ScriptedLLMClient,
    ScriptedResponse,
    ToolCallSpec,
    assert_valid_pairing,
    make_deps,
)

FULL_A = "FULL_CONTENT_OF_ASSET_1_" + "x" * 200
PREVIEW_A = "preview-of-asset_1"


async def fake_search(ctx: RunContext) -> dict:  # noqa: ARG001 — ctx marks a context tool
    return {"asset_ref": "asset_1", "kind": "search_bundle", "content_text": FULL_A}


async def unload_assets(ctx: RunContext, asset_refs: list[str]) -> dict:  # noqa: ARG001
    return {
        "unloaded": list(asset_refs),
        "_context_edits": [
            {"asset_ref": ref, "new_content": f'{PREVIEW_A} (call fetch_assets("{ref}") to reload)'}
            for ref in asset_refs
        ],
    }


def _build_agent(script):
    return Agent(
        ScriptedLLMClient(script),
        output_type=str,
        instructions="SYS",
        tools=[
            Tool.from_fn(fake_search, runtime_persisted=True, creates_asset=True),
            Tool.from_fn(unload_assets, runtime_persisted=True, mutates_context=True),
        ],
    )


async def _status_tail(used_input_tokens: int) -> dict:
    return {
        "role": "user",
        "content": f"# Available Assets\n(none)\n# Budget Status\nused={used_input_tokens}",
    }


@pytest.fixture
def usage_limits():
    from api.services.agent.runtime import UsageLimits

    return UsageLimits(request_limit=10, tool_calls_limit=10)


class TestNativeLoop:
    async def test_tail_is_appended_only_at_the_end(self, usage_limits):
        agent = _build_agent(
            [
                ScriptedResponse(tool_calls=[ToolCallSpec("fake_search", "{}", "call_1")]),
                ScriptedResponse(content="done"),
            ]
        )
        client: ScriptedLLMClient = agent._client  # type: ignore[assignment]
        await agent.run("QUESTION", deps=make_deps(_status_tail), usage_limits=usage_limits)

        for payload in client.captured:
            # The front user message is the question only — never the volatile bookkeeping.
            assert payload[0]["role"] == "system"
            assert payload[1]["role"] == "user"
            assert "# Budget Status" not in str(payload[1]["content"])
            # The tail (and only the tail) carries the bookkeeping.
            assert "# Budget Status" in str(payload[-1]["content"])

    async def test_unload_edits_in_place_no_double_history(self, usage_limits):
        agent = _build_agent(
            [
                ScriptedResponse(tool_calls=[ToolCallSpec("fake_search", "{}", "call_1")]),
                ScriptedResponse(
                    tool_calls=[
                        ToolCallSpec("unload_assets", '{"asset_refs": ["asset_1"]}', "call_2")
                    ]
                ),
                ScriptedResponse(content="final answer"),
            ]
        )
        client: ScriptedLLMClient = agent._client  # type: ignore[assignment]
        out = await agent.run("QUESTION", deps=make_deps(_status_tail), usage_limits=usage_limits)
        assert out.output == "final answer"

        # Before unload (call 2 payload): the search tool result carries the FULL content once.
        pre_unload = client.captured[1]
        assert sum(FULL_A in str(m.get("content")) for m in pre_unload) == 1

        # After unload (final call payload): the FULL content is gone, replaced in place by
        # the preview — and it appears exactly once (no duplicate rendered copy).
        final = client.captured[2]
        assert all(FULL_A not in str(m.get("content")) for m in final[:-1])
        assert sum(PREVIEW_A in str(m.get("content")) for m in final) == 1

        # In-place: the message count did not grow from the unload (unload adds its own
        # tool result, but no rebuild duplicated the history).
        roles = [m["role"] for m in final if m is not final[-1]]
        # system, user, assistant(call_1), tool(search), assistant(call_2), tool(unload)
        assert roles == ["system", "user", "assistant", "tool", "assistant", "tool"]

    async def test_tool_budget_returns_final_answer_not_failure(self):
        """At the tool-call limit the loop fulfils the in-flight round, then makes one tool-free
        call to answer from gathered evidence — instead of raising ToolCallLimitExceeded."""
        from api.services.agent.runtime import UsageLimits

        agent = _build_agent(
            [
                ScriptedResponse(tool_calls=[ToolCallSpec("fake_search", "{}", "call_1")]),
                ScriptedResponse(tool_calls=[ToolCallSpec("fake_search", "{}", "call_2")]),
                ScriptedResponse(content="answer from gathered evidence"),
            ]
        )
        client: ScriptedLLMClient = agent._client  # type: ignore[assignment]
        out = await agent.run(
            "QUESTION",
            deps=make_deps(_status_tail),
            usage_limits=UsageLimits(request_limit=10, tool_calls_limit=1),
        )
        # Graceful: an answer, not a ToolCallLimitExceeded.
        assert out.output == "answer from gathered evidence"
        # The final call carried the budget nudge, and both tool rounds were fulfilled (no orphans).
        final = client.captured[-1]
        assert any("tool-call budget" in str(m.get("content")) for m in final)
        assert_valid_pairing(final)

    async def test_question_budget_caps_total_even_under_generous_per_run_limit(self):
        """The shared per-question budget winds the loop down to a final answer once exhausted,
        even though the per-run tool_calls_limit is generous — the cross-searcher runaway guard."""
        from api.services.agent.runtime import UsageLimits
        from api.services.agent.video_agent_deps import QuestionToolBudget

        budget = QuestionToolBudget(cap=1)
        deps = make_deps(_status_tail)
        deps.question_tool_budget = budget
        agent = _build_agent(
            [
                ScriptedResponse(tool_calls=[ToolCallSpec("fake_search", "{}", "call_1")]),
                ScriptedResponse(content="final from question budget"),
            ]
        )
        client: ScriptedLLMClient = agent._client  # type: ignore[assignment]
        out = await agent.run(
            "QUESTION",
            deps=deps,
            usage_limits=UsageLimits(request_limit=10, tool_calls_limit=40),
        )
        assert out.output == "final from question budget"
        assert budget.used == 1  # the one round counted against the shared cap
        assert any("tool-call budget" in str(m.get("content")) for m in client.captured[-1])
