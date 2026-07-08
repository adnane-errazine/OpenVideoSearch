"""In-house agent runtime.

Why this exists
---------------
We own the agent loop directly so we can compact mid-turn, drain fire-and-forget
background tasks at turn boundaries, and compute a precise token count for the system
prompt we construct ourselves.

What this package provides
--------------------------
  - Agent     — drives the tool-call loop against OpenAI-compatible APIs
  - RunContext — typed dependency injection into tool functions
  - UsageLimits / Usage — enforce and track request/token budgets
  - TextContent / BinaryImage / UserContent — multimodal prompt types
  - LLMClient — thin AsyncOpenAI wrapper; the only file that touches the OpenAI SDK

Extension points
-----------------
agent.py keeps one append-only native message list per run. Context-mutating tools
(unload_assets) return context_edits that the loop applies in place (replace content,
never delete — pairing preserved). Volatile bookkeeping is supplied per call via the
deps build_status_tail callback and concatenated at the tail. A PRE-CALL HOOK is marked
but not yet wired — reserved for future compaction-before-call and async task drain.
"""

from .agent import Agent, CompletionBudget, RunResult, StreamContext
from .content import BinaryImage, TextContent, UserContent
from .errors import (
    AgentRuntimeError,
    InputTokensLimitExceeded,
    OutputTruncated,
    RequestLimitExceeded,
    ToolCallLimitExceeded,
    UsageLimitExceeded,
    ValidationFailed,
)
from .llm_client import LLMClient
from .run_context import RunContext
from .tools import Tool
from .usage import Usage, UsageLimits

__all__ = [
    "Agent",
    "CompletionBudget",
    "RunResult",
    "StreamContext",
    "RunContext",
    "LLMClient",
    "UsageLimits",
    "Usage",
    "TextContent",
    "BinaryImage",
    "UserContent",
    "Tool",
    "AgentRuntimeError",
    "ValidationFailed",
    "OutputTruncated",
    "UsageLimitExceeded",
    "RequestLimitExceeded",
    "ToolCallLimitExceeded",
    "InputTokensLimitExceeded",
]
