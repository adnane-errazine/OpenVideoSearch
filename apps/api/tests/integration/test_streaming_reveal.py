"""Shape-1 streaming reveal: only the final tool-free turn reaches the answer channel.

A model turn can carry prose AND a tool call together (finish_reason "tool_calls"); that
prose is a working note, not the answer. The loop must:
  - reveal text PER ROUND, not per token (buffer the round, release once);
  - send a tool round's prose on the reasoning/thinking channel, never the answer channel;
  - send only the final tool-free turn's prose on the answer channel, as one block;
  - keep the tool round's prose as content (not blanked) so it survives across turns.

Drives the real Agent._loop. Streaming routing is checked via run_stream; the blanking
removal is shared logic, checked via the non-streaming run() + captured payloads.
"""

from types import SimpleNamespace

from api.services.agent.runtime import Agent, RunContext, Tool, UsageLimits

from .scripted import ScriptedLLMClient, ScriptedResponse, ToolCallSpec, make_deps


async def fake_search(ctx: RunContext) -> dict:  # noqa: ARG001 — ctx marks a context tool
    return {"asset_ref": "asset_1", "result": "found"}


async def _stream_chunks(resp: ScriptedResponse):
    """Replay one ScriptedResponse as OpenAI-style streaming chunks: content tokens first,
    then tool-call deltas, then a trailing finish_reason+usage chunk (mirrors the real
    provider order verified against the live endpoint)."""

    def chunk(content=None, reasoning=None, tool_calls=None, finish_reason=None, usage=None):
        delta = SimpleNamespace(content=content, reasoning=reasoning, tool_calls=tool_calls)
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)], usage=usage
        )

    if resp.content:  # split to prove the loop buffers rather than forwarding per token
        mid = max(1, len(resp.content) // 2)
        yield chunk(content=resp.content[:mid])
        yield chunk(content=resp.content[mid:])
    if resp.reasoning:
        yield chunk(reasoning=resp.reasoning)
    for i, tc in enumerate(resp.tool_calls):
        yield chunk(
            tool_calls=[
                SimpleNamespace(
                    index=i,
                    id=tc.call_id,
                    function=SimpleNamespace(name=tc.name, arguments=tc.arguments),
                )
            ]
        )
    fr = resp.finish_reason or ("tool_calls" if resp.tool_calls else "stop")
    yield chunk(
        finish_reason=fr,
        usage=SimpleNamespace(
            prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens
        ),
    )


class ScriptedStreamingLLMClient:
    """Streaming drop-in for runtime.LLMClient — replays a fixed script as chunk streams."""

    def __init__(self, script: list[ScriptedResponse]) -> None:
        self._script = list(script)
        self.captured: list[list[dict]] = []

    async def complete(self, **_kw):
        raise NotImplementedError("streaming-only test client")

    async def complete_stream(
        self, *, messages, tools=None, response_format=None, model_settings=None
    ):
        import copy

        self.captured.append(copy.deepcopy(messages))
        if not self._script:
            raise AssertionError("ScriptedStreamingLLMClient ran out of scripted responses")
        return _stream_chunks(self._script.pop(0))


def _agent(client) -> Agent:
    return Agent(client, output_type=str, instructions="SYS", tools=[Tool.from_fn(fake_search)])


class TestStreamingReveal:
    async def test_tool_round_prose_goes_to_reasoning_final_to_answer(self):
        client = ScriptedStreamingLLMClient(
            [
                ScriptedResponse(
                    tool_calls=[ToolCallSpec("fake_search", "{}", "call_1")],
                    content="Let me search the timeline.",
                ),
                ScriptedResponse(content="The final answer."),
            ]
        )
        agent = _agent(client)
        limits = UsageLimits(request_limit=10, tool_calls_limit=10)
        async with agent.run_stream("Q", deps=make_deps(), usage_limits=limits) as stream:
            texts = [t async for t in stream.stream_text(delta=True)]
            reasonings = [r async for r in stream.stream_reasoning()]
            out = await stream.get_output()

        assert out == "The final answer."
        # Answer channel: ONLY the final turn, as ONE block (not per token, not the draft).
        assert texts == ["The final answer."]
        assert "Let me search the timeline." not in "".join(texts)
        # Reasoning/thinking channel: the tool round's prose (the working note).
        assert "Let me search the timeline." in "".join(reasonings)

    async def test_tool_round_content_not_blanked_survives_next_turn(self):
        client = ScriptedLLMClient(
            [
                ScriptedResponse(
                    tool_calls=[ToolCallSpec("fake_search", "{}", "call_1")],
                    content="working note: searching",
                ),
                ScriptedResponse(content="final answer"),
            ]
        )
        agent = _agent(client)
        limits = UsageLimits(request_limit=10, tool_calls_limit=10)
        out = await agent.run("Q", deps=make_deps(), usage_limits=limits)
        assert out.output == "final answer"
        # The second call's payload still carries the tool round's prose as assistant content —
        # the loop no longer blanks it, so the model keeps its own working note across turns.
        second_call = client.captured[1]
        tool_round = next(
            m for m in second_call if m["role"] == "assistant" and m.get("tool_calls")
        )
        assert tool_round["content"] == "working note: searching"
