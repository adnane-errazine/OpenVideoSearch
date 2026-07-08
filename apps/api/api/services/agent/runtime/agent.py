"""Agent — owns the tool-call loop.

The loop (Agent._loop):
  1. Build messages (system + user prompt)
  2. Call the LLM (streaming or not)
  3. If the response has tool_calls: dispatch them in parallel, extend messages, loop
  4. If the response has content: parse output, return or retry

Owning this loop is what makes the rest possible:
  - System overhead is a precise token count (we build the system message ourselves)
  - Hook comments at PRE-CALL and POST-TOOL mark where light compaction and
    fire-and-forget task drain will be injected without restructuring the loop
  - Parallel tool dispatch (asyncio.gather) is explicit, not hidden behind an abstraction

tools + response_format
------------------------
Both are sent on every API call. On tool-calling rounds the model returns tool_calls
and the format constraint is a no-op (the response has no content to constrain). On the
final content round the schema applies and the model outputs valid structured JSON.

This matches OpenAI's own guidance: function calling and response_format are independent
concerns — tools gate what the model can do; response_format shapes what it returns
when it is done. Modern models (gpt-4o and later) handle both correctly.

run() vs run_stream()
---------------------
run() uses non-streaming API calls throughout — simplest path, used by the searcher
and compaction agents where text streaming isn't needed.

run_stream() runs the same loop with streaming=True via a background asyncio.Task and
asyncio.Queues. The caller consumes StreamContext as an async context manager, iterates
stream_text(), then calls get_output() for the final parsed result.

Text is revealed PER ROUND, not per token (the round is buffered, then released once we
know what it is). A model round can carry prose AND a tool call together (finish_reason
"tool_calls"); that prose is a working note, not the answer. So only the final tool-free
round's prose (finish_reason "stop") is sent on the text channel as the answer; a tool
round's prose is sent on the reasoning/thinking channel instead. This keeps the answer
the user sees identical to the persisted message — never a mid-loop draft.
"""

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

from .content import UserContent
from .dispatcher import dispatch_parallel
from .errors import OutputTruncated, ToolCallLimitExceeded, ValidationFailed
from .llm_client import LLMClient
from .message_format import format_user_content
from .output_handler import OutputHandler, build_output_handler
from .run_context import RunContext
from .stream import StreamAccumulator
from .tools import ToolRegistry
from .usage import Usage, UsageLimits, UsageTracker


@dataclass
class CompletionBudget:
    """Per-call completion budget: give the agent all remaining room minus a reserve.

    `max_completion = window − input − reserve` recomputed each call. `reserve` is both the
    never-allocated safety buffer and the floor the answer can't drop below. Reasoning (if
    enabled) is capped at `reasoning_ratio` of that budget, so it can't starve the answer.
    The caller's per-call input backstop (window − 2×reserve) keeps `input` low enough that
    max_completion never falls below `reserve`, so no clamp is needed here.
    """

    window: int
    reserve: int
    reasoning_ratio: float
    reasoning_effort: str = ""
    # Hard per-call output cap, independent of the window (e.g. Gemini's 64k out). 0 = none.
    max_output: int = 0

    def settings_for(self, input_tokens: int) -> dict:
        max_completion = self.window - input_tokens - self.reserve
        if self.max_output:
            max_completion = min(max_completion, self.max_output)
        out: dict = {"max_completion_tokens": max_completion}
        if self.reasoning_effort:
            out["reasoning_effort"] = self.reasoning_effort
            out["thinking_token_budget"] = int(max_completion * self.reasoning_ratio)
        return out


@dataclass
class _LoopResult:
    output: Any
    usage: Usage
    reasoning: str | None = None


class RunResult[Output]:
    def __init__(self, output: Output, _usage: Usage, reasoning: str | None = None) -> None:
        self.output = output
        self._usage = _usage
        self._reasoning = reasoning

    def usage(self) -> Usage:
        return self._usage

    def reasoning(self) -> str | None:
        """The final content round's reasoning trace, if the model emitted one."""
        return self._reasoning


class StreamContext[Output]:
    def __init__(
        self,
        agent: "Agent",
        prompt: str | list[UserContent],
        deps: Any,
        usage_limits: UsageLimits,
        model_settings: dict | None,
        history: list[dict] | None = None,
        budget: "CompletionBudget | None" = None,
        initial_input_tokens: int = 0,
    ) -> None:
        self._agent = agent
        self._prompt = prompt
        self._deps = deps
        self._usage_limits = usage_limits
        self._model_settings = model_settings
        self._history = history
        self._budget = budget
        self._initial_input_tokens = initial_input_tokens
        self._result: RunResult | None = None
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._reasoning_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._task: asyncio.Task | None = None
        self._error: BaseException | None = None

    async def __aenter__(self) -> "StreamContext[Output]":
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass

    async def stream_text(
        self, *, delta: bool = True, debounce_by: float = 0.05
    ) -> AsyncIterator[str]:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

        accumulated = ""
        while True:
            item = await self._queue.get()
            if item is None:
                break
            if delta:
                yield item
            else:
                accumulated += item
                yield accumulated

        if self._error is not None:
            raise self._error

    async def stream_reasoning(self) -> AsyncIterator[str]:
        """Yield reasoning (chain-of-thought) deltas as they arrive, on a channel separate
        from stream_text. Shares the single background run task; drains its own queue. Does
        not re-raise — errors surface through stream_text()/get_output()."""
        if self._task is None:
            self._task = asyncio.create_task(self._run())
        while True:
            item = await self._reasoning_queue.get()
            if item is None:
                break
            yield item

    def reasoning(self) -> str | None:
        assert self._result is not None, "Stream not yet consumed"
        return self._result.reasoning()

    async def get_output(self) -> Output:
        if self._task is None:
            self._task = asyncio.create_task(self._run())
        if not self._task.done():
            await self._task
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result.output  # type: ignore[return-value]

    def usage(self) -> Usage:
        assert self._result is not None, "Stream not yet consumed"
        return self._result.usage()

    async def _run(self) -> None:
        try:

            async def _on_text_delta(text: str) -> None:
                await self._queue.put(text)

            async def _on_reasoning_delta(text: str) -> None:
                await self._reasoning_queue.put(text)

            loop_result = await self._agent._loop(
                self._prompt,
                self._deps,
                self._usage_limits,
                self._model_settings,
                stream=True,
                text_cb=_on_text_delta,
                reasoning_cb=_on_reasoning_delta,
                history=self._history,
                budget=self._budget,
                initial_input_tokens=self._initial_input_tokens,
            )
            self._result = RunResult(
                output=loop_result.output,
                _usage=loop_result.usage,
                reasoning=loop_result.reasoning,
            )
        except BaseException as exc:
            self._error = exc
        finally:
            await self._queue.put(None)
            await self._reasoning_queue.put(None)


class Agent[Deps, Output]:
    def __init__(
        self,
        model: LLMClient,
        *,
        deps_type: type = object,
        output_type: type = str,
        instructions: str = "",
        tools: list[Callable] | None = None,
        retries: int = 1,
    ) -> None:
        self._client = model
        self._instructions = instructions
        self._registry = ToolRegistry.from_callables(tools or [])
        self._output: OutputHandler = build_output_handler(output_type)
        self._retries = retries

    def tool_schemas(self) -> list[dict]:
        """Return the OpenAI tool schemas for all registered tools."""
        return self._registry.schemas()

    async def run(
        self,
        prompt: str | list[UserContent],
        *,
        deps: Any = None,
        usage_limits: UsageLimits,
        model_settings: dict | None = None,
        history: list[dict] | None = None,
        budget: CompletionBudget | None = None,
        initial_input_tokens: int = 0,
    ) -> RunResult[Output]:
        loop_result = await self._loop(
            prompt,
            deps,
            usage_limits,
            model_settings,
            stream=False,
            text_cb=None,
            history=history,
            budget=budget,
            initial_input_tokens=initial_input_tokens,
        )
        return RunResult(
            output=loop_result.output, _usage=loop_result.usage, reasoning=loop_result.reasoning
        )

    def run_stream(
        self,
        prompt: str | list[UserContent],
        *,
        deps: Any = None,
        usage_limits: UsageLimits,
        model_settings: dict | None = None,
        history: list[dict] | None = None,
        budget: CompletionBudget | None = None,
        initial_input_tokens: int = 0,
    ) -> StreamContext[Output]:
        return StreamContext(
            self, prompt, deps, usage_limits, model_settings, history, budget, initial_input_tokens
        )

    async def _loop(
        self,
        prompt: str | list[UserContent],
        deps: Any,
        usage_limits: UsageLimits,
        model_settings: dict | None,
        *,
        stream: bool,
        text_cb,
        reasoning_cb=None,
        history: list[dict] | None = None,
        budget: CompletionBudget | None = None,
        initial_input_tokens: int = 0,
    ) -> _LoopResult:
        # The native message list is the single source of truth for the run:
        #   [system] + replayed prior turns (history) + [user(prompt)]
        # It is append-only, except unload_assets which replaces a tool message's content
        # in place (never deletes — preserving tool_use/tool_result pairing). Volatile
        # bookkeeping (scope/manifest/budget) is built fresh per call via build_status_tail
        # and concatenated at the tail, never stored — so the prefix stays cacheable.
        messages = self._build_messages(prompt, history)
        # Everything from here on is the current turn (the user prompt is the last element of the
        # freshly built list). Mid-run compaction summarizes only what's before this index.
        current_turn_start = len(messages) - 1
        ctx = RunContext(deps=deps)
        tracker = UsageTracker(usage_limits)
        retries_left = self._retries
        tools = self._registry.schemas() or None
        response_format = self._output.response_format()
        build_status_tail = getattr(deps, "build_status_tail", None)
        compact_inflight = getattr(deps, "compact_inflight", None)
        asset_index: dict[str, int] = {}  # asset_ref → position of its inline message
        # Seed with the caller's estimate so the FIRST call's budget and input backstop are
        # right; later iterations use each call's actual prompt size (raw_usage.prompt_tokens).
        last_input_tokens = initial_input_tokens
        # Hitting the tool-call budget is not a failure: we fulfil the in-flight round, then make
        # one final tool-free call so the agent answers from what it gathered (the searcher hands
        # back its findings; the orchestrator synthesizes). request_limit budgets for the slack.
        tool_budget_reached = False

        while True:
            # Tool budget spent: disable tools and nudge once, so this iteration produces the final
            # answer instead of requesting more work.
            if tool_budget_reached and tools is not None:
                tools = None
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You have reached your tool-call budget — do not request more tools. "
                            "Give your best final answer now from the evidence already gathered."
                        ),
                    }
                )
            # PRE-CALL HOOK — mid-run compaction. The callback measures the live context exactly
            # and, if over the input ceiling, compacts (orchestrator) or strips reasoning
            # (searcher). It's best-effort: if it still can't fit, the per-call input backstop
            # below raises InputTokensLimitExceeded — no separate exhaustion path needed.
            if compact_inflight is not None:
                live_size, rewrite = await compact_inflight(messages, current_turn_start)
                if rewrite is not None:
                    new_messages, new_cts = rewrite
                    shift = new_cts - current_turn_start
                    asset_index = {
                        ref: pos + shift
                        for ref, pos in asset_index.items()
                        if pos >= current_turn_start
                    }
                    messages, current_turn_start = new_messages, new_cts
                    last_input_tokens = live_size  # only adopt the estimate right after a rewrite

            tracker.before_request(last_input_tokens)

            # Per-call completion budget: max_completion = window − input − reserve, recomputed
            # so reasoning/answer get all remaining room and stay feasible as input grows.
            call_settings = model_settings
            if budget is not None:
                call_settings = {**(model_settings or {}), **budget.settings_for(last_input_tokens)}

            tail_message = None
            if build_status_tail is not None:
                tail_message = await build_status_tail(last_input_tokens)
            call_messages = [*messages, tail_message] if tail_message else messages

            if stream:
                accumulator = StreamAccumulator()
                raw_stream = await self._client.complete_stream(
                    messages=call_messages,
                    tools=tools,
                    response_format=response_format,
                    model_settings=call_settings,
                )
                # Buffer the round; do not forward per token. We reveal text once per round —
                # after we know whether it is the final answer (text channel) or a tool round
                # (reasoning/thinking channel). reasoning_cb still forwards the model's own CoT
                # deltas live as they arrive.
                async for _ in accumulator.consume(raw_stream, reasoning_cb=reasoning_cb):
                    pass
                message = accumulator.assembled_message()
                raw_usage = accumulator.usage_data
                finish_reason = accumulator.finish_reason
            else:
                resp = await self._client.complete(
                    messages=call_messages,
                    tools=tools,
                    response_format=response_format,
                    model_settings=call_settings,
                )
                choice = resp.choices[0]
                msg = choice.message
                tool_calls_raw = msg.tool_calls or []
                message = {
                    "role": "assistant",
                    "content": msg.content,
                }
                # vLLM reasoning bricks surface chain-of-thought as a sibling field
                # (`reasoning`; legacy `reasoning_content`). Capture it so it round-trips
                # for interleaved within-turn reasoning. OpenAI-native Chat Completions
                # never returns it, so this is a no-op there.
                reasoning = getattr(msg, "reasoning", None) or getattr(
                    msg, "reasoning_content", None
                )
                if reasoning:
                    message["reasoning"] = reasoning
                if tool_calls_raw:
                    message["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls_raw
                    ]
                raw_usage = resp.usage
                finish_reason = choice.finish_reason

            tracker.after_request(raw_usage)
            if raw_usage is not None:
                last_input_tokens = (
                    getattr(raw_usage, "prompt_tokens", 0)
                    or getattr(raw_usage, "input_tokens", 0)
                    or last_input_tokens
                )
            messages.append(message)

            tool_calls = message.get("tool_calls")
            if tool_calls:
                # A tool-calling turn's prose is a working note, not the delivered answer (only the
                # final tool-free turn is — enforced by the prompt contract). Surface it on the
                # reasoning/thinking channel, never the answer channel. Keep it as content (not
                # blanked) so the model retains its own working notes mid-run and cross-run.
                if stream and message.get("content") and reasoning_cb is not None:
                    await reasoning_cb(message["content"])
                persist_assistant = getattr(deps, "persist_assistant_message", None)
                if persist_assistant is not None:
                    await persist_assistant(message)
                try:
                    tracker.add_tool_calls(len(tool_calls))
                except ToolCallLimitExceeded:
                    # Over budget: still fulfil THIS round (the model already requested these tools,
                    # so their results must be appended or the message list orphans a tool_use),
                    # then the loop top disables tools for one final answer-only call.
                    tool_budget_reached = True
                # Per-question total ceiling — shared across the orchestrator and every searcher it
                # spawns, so re-delegation can't run away. Same graceful wind-down as the per-run.
                qb = getattr(deps, "question_tool_budget", None)
                if qb is not None:
                    qb.used += len(tool_calls)
                    if qb.used >= qb.cap:
                        tool_budget_reached = True
                dispatched = await dispatch_parallel(tool_calls, self._registry, ctx)
                base = len(messages)
                for offset, d in enumerate(dispatched):
                    messages.append(d.message)
                    if d.asset_ref:
                        asset_index[d.asset_ref] = base + offset
                # In-place compaction: a mutates_context tool (unload_assets) requests content
                # swaps on already-emitted tool messages. Replace, never delete — the message
                # stays, so its tool_use/tool_result pairing is preserved.
                for d in dispatched:
                    for edit in d.context_edits:
                        idx = asset_index.get(edit.asset_ref)
                        if idx is not None:
                            messages[idx]["content"] = edit.new_content
                # Vision tools (zoom_clip, fetch_assets) return image blocks. The model
                # only perceives images in user/system messages — image blocks inside a
                # tool message are accepted by the API but silently ignored. Relocate them
                # into a trailing user message so the images land in the model's view this
                # turn, leaving a text breadcrumb in the tool result to preserve pairing.
                relocated_images: list[dict] = []
                for offset in range(len(dispatched)):
                    tmsg = messages[base + offset]
                    content = tmsg.get("content")
                    if not isinstance(content, list):
                        continue
                    text_parts = [
                        b for b in content if isinstance(b, dict) and b.get("type") == "text"
                    ]
                    image_parts = [
                        b for b in content if isinstance(b, dict) and b.get("type") == "image_url"
                    ]
                    if image_parts:
                        relocated_images.extend(image_parts)
                        tmsg["content"] = text_parts or [
                            {"type": "text", "text": f"[{len(image_parts)} image(s) shown below]"}
                        ]
                if relocated_images:
                    messages.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Images returned by the tool call(s):"},
                                *relocated_images,
                            ],
                        }
                    )
                continue

            content = message.get("content") or ""
            # Reasoning-truncation guard: an empty answer after a length stop means the
            # completion budget was spent on reasoning tokens, not malformed output. Raise a
            # distinct error so we do NOT waste a reformat retry (see errors.OutputTruncated).
            if not content and finish_reason == "length":
                raise OutputTruncated(
                    "Model hit the length limit before emitting any content — reasoning "
                    "likely consumed the completion budget. Raise thinking_token_budget or "
                    "max_completion_tokens."
                )
            # Final tool-free turn: reveal its prose as the answer in one block (it was buffered
            # above, not streamed per token). Matches the persisted assistant message exactly.
            if stream and content and text_cb is not None:
                await text_cb(content)
            try:
                output = self._output.parse(content)
                return _LoopResult(
                    output=output, usage=tracker.snapshot(), reasoning=message.get("reasoning")
                )
            except ValidationFailed as exc:
                if retries_left <= 0:
                    raise
                retries_left -= 1
                messages.append({"role": "user", "content": self._output.retry_feedback(exc)})

    def _build_messages(
        self, prompt: str | list[UserContent], history: list[dict] | None = None
    ) -> list[dict]:
        messages: list[dict] = [{"role": "system", "content": self._instructions}]
        if history:
            messages.extend(history)
        if isinstance(prompt, str):
            messages.append({"role": "user", "content": prompt})
        else:
            content_blocks = format_user_content(prompt)
            messages.append({"role": "user", "content": content_blocks})
        return messages
