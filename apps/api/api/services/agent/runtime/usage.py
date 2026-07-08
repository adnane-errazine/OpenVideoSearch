"""Usage tracking and limit enforcement.

UsageTracker enforces limits at two points:
  before_request(estimated_tokens): called before every API call. Increments the request
    counter and checks request_limit. Also does a PER-CALL projective check on
    input_tokens_limit using the caller's estimate of THIS call's input — it fires before
    tokens are consumed, giving an early exit when a single prompt won't fit.
  after_request(raw_usage): called after every API call with the CompletionUsage object.
    Accumulates actual prompt/completion tokens (for reporting) and re-checks
    input_tokens_limit against THIS call's actual prompt size.
  add_tool_calls(n): called after dispatching tools, checks tool_calls_limit.

input_tokens_limit is a PER-CALL ceiling ("does this prompt fit"), not an accumulated sum
across the run — the model only enforces input+output per call, and the budget system holds
input below window − 2×reserve so this is just a last-resort backstop. There is no per-run
output limit: total output is bounded by request_limit × the per-call completion budget.

Note: OpenAI's CompletionUsage uses prompt_tokens / completion_tokens, not input / output.
The after_request() method handles both naming conventions via getattr.
"""

from dataclasses import dataclass

from .errors import (
    InputTokensLimitExceeded,
    RequestLimitExceeded,
    ToolCallLimitExceeded,
)


@dataclass
class UsageLimits:
    request_limit: int | None = None
    tool_calls_limit: int | None = None
    input_tokens_limit: int | None = None


@dataclass
class Usage:
    input_tokens: int = 0  # accumulated across all calls in the run
    output_tokens: int = 0
    requests: int = 0
    tool_calls: int = 0
    last_input_tokens: int = 0  # last call's prompt_tokens (window fill, not billing sum)


class UsageTracker:
    def __init__(self, limits: UsageLimits) -> None:
        self._limits = limits
        self._usage = Usage()

    def before_request(self, estimated_input_tokens: int) -> None:
        self._usage.requests += 1
        if (
            self._limits.request_limit is not None
            and self._usage.requests > self._limits.request_limit
        ):
            raise RequestLimitExceeded(
                f"Request limit of {self._limits.request_limit} exceeded "
                f"(made {self._usage.requests})."
            )
        if (
            self._limits.input_tokens_limit is not None
            and estimated_input_tokens > self._limits.input_tokens_limit
        ):
            raise InputTokensLimitExceeded(
                f"Input token limit of {self._limits.input_tokens_limit} would be exceeded "
                f"by this call (estimated {estimated_input_tokens})."
            )

    def after_request(self, raw_usage) -> None:
        """Accept an OpenAI CompletionUsage object or None."""
        if raw_usage is None:
            return
        input_tokens = getattr(raw_usage, "prompt_tokens", 0) or 0
        output_tokens = getattr(raw_usage, "completion_tokens", 0) or 0
        self._usage.input_tokens += input_tokens  # accumulated for billing/reporting
        self._usage.last_input_tokens = input_tokens  # current window fill
        self._usage.output_tokens += output_tokens
        if (
            self._limits.input_tokens_limit is not None
            and input_tokens > self._limits.input_tokens_limit
        ):
            raise InputTokensLimitExceeded(
                f"Input token limit of {self._limits.input_tokens_limit} exceeded "
                f"by this call (actual {input_tokens})."
            )

    def add_tool_calls(self, count: int) -> None:
        self._usage.tool_calls += count
        if (
            self._limits.tool_calls_limit is not None
            and self._usage.tool_calls > self._limits.tool_calls_limit
        ):
            raise ToolCallLimitExceeded(
                f"Tool call limit of {self._limits.tool_calls_limit} exceeded "
                f"(made {self._usage.tool_calls})."
            )

    def snapshot(self) -> Usage:
        return Usage(
            input_tokens=self._usage.input_tokens,
            output_tokens=self._usage.output_tokens,
            requests=self._usage.requests,
            tool_calls=self._usage.tool_calls,
            last_input_tokens=self._usage.last_input_tokens,
        )
