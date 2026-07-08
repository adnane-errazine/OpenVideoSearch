"""Deterministic test doubles for the agent runtime.

ScriptedLLMClient records every `messages` payload it is sent and returns scripted
responses from a queue — the only way to assert on cache-prefix stability, tail
placement, and "no double-history" without real models. See dev/context-window-architecture.md §9.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace


@dataclass
class ToolCallSpec:
    name: str
    arguments: str = "{}"
    call_id: str = "call_x"


@dataclass
class ScriptedResponse:
    """One model turn: either tool calls or final content."""

    tool_calls: list[ToolCallSpec] = field(default_factory=list)
    content: str | None = None
    reasoning: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int = 100
    completion_tokens: int = 10


def _fake_completion(resp: ScriptedResponse):
    tool_calls = None
    if resp.tool_calls:
        tool_calls = [
            SimpleNamespace(
                id=tc.call_id,
                type="function",
                function=SimpleNamespace(name=tc.name, arguments=tc.arguments),
            )
            for tc in resp.tool_calls
        ]
    message = SimpleNamespace(content=resp.content, tool_calls=tool_calls, reasoning=resp.reasoning)
    usage = SimpleNamespace(
        prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens
    )
    finish_reason = resp.finish_reason or ("tool_calls" if resp.tool_calls else "stop")
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)], usage=usage
    )


class ScriptedLLMClient:
    """Drop-in for runtime.LLMClient. Records payloads; replays a fixed script."""

    def __init__(self, script: list[ScriptedResponse]) -> None:
        self._script = list(script)
        self.captured: list[list[dict]] = []

    def _next(self):
        if not self._script:
            raise AssertionError("ScriptedLLMClient ran out of scripted responses")
        return _fake_completion(self._script.pop(0))

    async def complete(self, *, messages, tools=None, response_format=None, model_settings=None):
        import copy

        self.captured.append(copy.deepcopy(messages))
        return self._next()

    async def complete_stream(
        self, *, messages, tools=None, response_format=None, model_settings=None
    ):
        raise NotImplementedError("tests drive the loop via run() (stream=False)")


def assert_valid_pairing(messages: list[dict]) -> None:
    """Every tool message must reference a tool_call id from an earlier assistant turn."""
    seen_ids: set[str] = set()
    for m in messages:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                seen_ids.add(tc["id"])
        elif m.get("role") == "tool":
            tcid = m["tool_call_id"]
            assert tcid in seen_ids, f"orphan tool result: tool_call_id={tcid!r} has no prior call"


def make_deps(build_status_tail=None) -> SimpleNamespace:
    """Minimal deps for driving Agent._loop directly (no DB persistence)."""
    return SimpleNamespace(
        build_status_tail=build_status_tail,
        persist_tool_result=None,
        persist_assistant_message=None,
    )
