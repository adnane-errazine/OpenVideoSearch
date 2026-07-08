"""Generate OpenAI tool schemas from Python function signatures.

Key behaviour: tools that receive a RunContext[Deps] as their first parameter must NOT
include that parameter in the OpenAI schema — the model never sees it; the runtime
injects it.

Detection: _first_param_is_run_context checks if the first type hint's __origin__
is the RunContext class. RunContext[BaseAgentDeps] is a generic alias where
__origin__ == RunContext, so `origin is RunContext` is the correct test in Python 3.12.

Parameter schemas come from pydantic's TypeAdapter.json_schema(), which handles
Optional, list, dict, Literal, and nested models correctly. The title field is
stripped from each property schema — it's redundant noise in the tool spec.

Docstring extraction: only the first paragraph (split on blank line) is used as the
tool description. Full multi-paragraph docstrings bloat the system prompt token count.
"""

import inspect
import typing
from collections.abc import Callable

from pydantic import TypeAdapter


def build_tool_info(fn: Callable) -> tuple[dict, bool]:
    """Return (openai_tool_schema, takes_ctx) for a callable tool function."""
    sig = inspect.signature(fn)
    type_hints = typing.get_type_hints(fn)

    params = list(sig.parameters.items())
    takes_ctx = _first_param_is_run_context(params, type_hints)
    if takes_ctx:
        params = params[1:]

    properties: dict = {}
    required: list[str] = []
    for name, param in params:
        hint = type_hints.get(name, typing.Any)
        schema = TypeAdapter(hint).json_schema()
        schema.pop("title", None)
        if param.default is inspect.Parameter.empty:
            required.append(name)
        properties[name] = schema

    doc = inspect.getdoc(fn) or ""
    description = doc.split("\n\n")[0].strip()

    schema = {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }
    return schema, takes_ctx


def _first_param_is_run_context(
    params: list[tuple[str, inspect.Parameter]],
    type_hints: dict,
) -> bool:
    if not params:
        return False
    first_name = params[0][0]
    first_hint = type_hints.get(first_name)
    if first_hint is None:
        return False
    from .run_context import RunContext

    # Generic alias: RunContext[Deps] → __origin__ is RunContext
    origin = getattr(first_hint, "__origin__", None)
    if origin is not None:
        return origin is RunContext
    return first_hint is RunContext
