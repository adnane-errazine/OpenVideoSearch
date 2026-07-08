"""Unit tests for the per-call completion budget and the per-call input backstop (Level 1)."""

from types import SimpleNamespace

import pytest
from api.services.agent.runtime import CompletionBudget, InputTokensLimitExceeded, UsageLimits
from api.services.agent.runtime.usage import UsageTracker

WINDOW = 131072
RESERVE = 20000
BACKSTOP = WINDOW - 2 * RESERVE  # window − 2×reserve


class TestCompletionBudget:
    def test_gives_all_remaining_minus_reserve(self):
        b = CompletionBudget(window=WINDOW, reserve=RESERVE, reasoning_ratio=0.60)
        s = b.settings_for(input_tokens=44000)
        assert s["max_completion_tokens"] == WINDOW - 44000 - RESERVE
        # reasoning off → no reasoning keys
        assert "reasoning_effort" not in s
        assert "thinking_token_budget" not in s

    def test_reasoning_split_is_a_share_of_the_call_budget(self):
        b = CompletionBudget(
            window=WINDOW, reserve=RESERVE, reasoning_ratio=0.60, reasoning_effort="medium"
        )
        s = b.settings_for(input_tokens=0)
        mc = WINDOW - 0 - RESERVE
        assert s["max_completion_tokens"] == mc
        assert s["reasoning_effort"] == "medium"
        assert s["thinking_token_budget"] == int(mc * 0.60)

    def test_shrinks_as_input_grows_and_floors_at_reserve(self):
        b = CompletionBudget(window=WINDOW, reserve=RESERVE, reasoning_ratio=0.60)
        assert (
            b.settings_for(10000)["max_completion_tokens"]
            > (b.settings_for(90000)["max_completion_tokens"])
        )
        # At the input backstop the answer still gets exactly `reserve`.
        assert b.settings_for(BACKSTOP)["max_completion_tokens"] == RESERVE


def _usage(prompt: int):
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=10)


class TestPerCallInputBackstop:
    def test_before_request_rejects_one_oversized_prompt(self):
        t = UsageTracker(UsageLimits(input_tokens_limit=BACKSTOP))
        with pytest.raises(InputTokensLimitExceeded):
            t.before_request(BACKSTOP + 1)

    def test_does_not_accumulate_across_calls(self):
        # Two calls each under the limit must NOT trip, even though their sum exceeds it —
        # the old accumulated behaviour would have falsely raised here.
        t = UsageTracker(UsageLimits(input_tokens_limit=BACKSTOP))
        t.before_request(80000)
        t.after_request(_usage(80000))
        t.before_request(80000)
        t.after_request(_usage(80000))  # no raise
