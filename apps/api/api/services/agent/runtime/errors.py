"""Exception hierarchy for the agent runtime.

All exceptions inherit from AgentRuntimeError so callers can catch the whole family.

The non-Error suffix (ValidationFailed, UsageLimitExceeded) is intentional: these are
conditions, not bugs. Ruff's N818 rule disagrees; we suppress it project-wide for this
file to preserve the naming convention callers depend on.

ValidationFailed is raised by output_handler.py when parsing fails and retries are
exhausted. The agent loop catches it and re-raises after decrementing the retry counter.
"""


class AgentRuntimeError(Exception):
    pass


class ValidationFailed(AgentRuntimeError):  # noqa: N818
    pass


class OutputTruncated(AgentRuntimeError):  # noqa: N818
    """The response hit the length limit before emitting visible content.

    Distinct from ValidationFailed so the loop does NOT route it into a reformat
    retry: an empty answer after `finish_reason == "length"` means reasoning consumed
    the completion budget, not that the model produced malformed output.
    """

    pass


class UsageLimitExceeded(AgentRuntimeError):  # noqa: N818
    pass


class RequestLimitExceeded(UsageLimitExceeded):
    pass


class ToolCallLimitExceeded(UsageLimitExceeded):
    pass


class InputTokensLimitExceeded(UsageLimitExceeded):
    pass
