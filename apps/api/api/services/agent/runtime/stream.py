"""OpenAI streaming response accumulator — the only subtle module in this package.

OpenAI sends streaming chunks as ChatCompletionChunk objects. Two non-obvious points:

1. Tool call arguments arrive as per-index deltas.
   When the model calls two tools, you receive something like:
     chunk: tool_calls=[{index:0, id:"call_abc", function:{name:"search", arguments:""}}]
     chunk: tool_calls=[{index:0, function:{arguments:'{"qu'}}]
     chunk: tool_calls=[{index:0, function:{arguments:'ery":'}}]
     chunk: tool_calls=[{index:1, id:"call_def", function:{name:"fetch", arguments:""}}]
     ...
   _accumulate_tool_call merges these by index. The resulting entry per index is the
   complete tool call: {id, name, arguments (full JSON string)}.

2. Usage is in the final chunk only.
   With stream_options={"include_usage": True}, the last chunk before [DONE] carries
   a CompletionUsage object (prompt_tokens, completion_tokens). All earlier chunks
   have usage=None. StreamAccumulator.usage_data is set only when a non-None usage
   arrives, so callers can safely read it after consume() finishes.

consume() is an async generator: it yields text content deltas as they arrive,
which agent.py forwards to the StreamContext queue for the caller. Tool call chunks
are accumulated silently (no yield). This means the caller gets text in real time
for the final response round, while tool-calling rounds are consumed without yielding.
"""

from collections.abc import AsyncIterator


class StreamAccumulator:
    def __init__(self) -> None:
        self._text_parts: list[str] = []
        self._reasoning_parts: list[str] = []
        self._tool_calls_by_index: dict[int, dict] = {}
        self._finish_reason: str | None = None
        self.usage_data = None

    async def consume(self, raw_stream, reasoning_cb=None) -> AsyncIterator[str]:
        """Consume the raw stream, yielding text deltas as they arrive.

        Reasoning deltas (vLLM's `delta.reasoning`, legacy `delta.reasoning_content`) are
        accumulated separately and forwarded to reasoning_cb — never yielded as text, so the
        chain-of-thought never lands in the answer stream.
        """
        async for chunk in raw_stream:
            choices = getattr(chunk, "choices", [])
            if choices:
                choice = choices[0]
                delta = choice.delta
                reasoning = getattr(delta, "reasoning", None) or getattr(
                    delta, "reasoning_content", None
                )
                if reasoning:
                    self._reasoning_parts.append(reasoning)
                    if reasoning_cb is not None:
                        await reasoning_cb(reasoning)
                if delta.content:
                    self._text_parts.append(delta.content)
                    yield delta.content
                if delta.tool_calls:
                    for tc_delta in delta.tool_calls:
                        self._accumulate_tool_call(tc_delta)
                if choice.finish_reason:
                    self._finish_reason = choice.finish_reason
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                self.usage_data = usage

    def assembled_message(self) -> dict:
        content = "".join(self._text_parts) or None
        reasoning = "".join(self._reasoning_parts) or None
        tool_calls_list = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": tc["arguments"],
                },
            }
            for tc in self._tool_calls_by_index.values()
        ]
        msg: dict = {"role": "assistant", "content": content}
        if reasoning:
            msg["reasoning"] = reasoning
        if tool_calls_list:
            msg["tool_calls"] = tool_calls_list
        return msg

    @property
    def finish_reason(self) -> str | None:
        return self._finish_reason

    def _accumulate_tool_call(self, tc_delta) -> None:
        idx = tc_delta.index
        if idx not in self._tool_calls_by_index:
            self._tool_calls_by_index[idx] = {"id": "", "name": "", "arguments": ""}
        entry = self._tool_calls_by_index[idx]
        if tc_delta.id:
            entry["id"] += tc_delta.id
        fn = tc_delta.function
        if fn:
            if fn.name:
                entry["name"] += fn.name
            if fn.arguments:
                entry["arguments"] += fn.arguments
