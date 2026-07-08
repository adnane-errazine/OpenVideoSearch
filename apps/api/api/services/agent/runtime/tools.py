"""Tool dataclass and registry.

Tool wraps a Python async function with its pre-computed OpenAI schema and runtime
flags. For default flags, pass a bare callable to Agent(tools=...). To override
flags, wrap with Tool.from_fn(fn, ...) at the registration site.

Flags:
  takes_ctx          — function's first parameter is RunContext; runtime injects deps.
  runtime_persisted  — dispatcher writes a tool_result MessageRecord for this call
                       via ctx.deps.persist_tool_result. Set True for tools whose
                       call/result should be in the persistent audit trail.
  creates_asset      — tool created an AssetRecord itself; the return dict carries
                       its asset_ref. Dispatcher extracts the ref and passes it to
                       persist_tool_result so the message is linked via asset_ids.
                       Set True for production tools (search_media_corpus etc.).
                       Requires runtime_persisted=True.
  mutates_context    — calling this tool changes context state in a way that should
                       be reflected in the NEXT model API call within the same loop.
                       Triggers the POST-TOOL HOOK to rebuild the user prompt from
                       the freshly-mutated DB state. Set True for unload_assets.
"""

from collections.abc import Callable
from dataclasses import dataclass

from .tool_schema import build_tool_info


@dataclass
class Tool:
    name: str
    fn: Callable
    schema: dict
    takes_ctx: bool
    runtime_persisted: bool = False
    creates_asset: bool = False
    mutates_context: bool = False

    @classmethod
    def from_fn(
        cls,
        fn: Callable,
        *,
        runtime_persisted: bool = False,
        creates_asset: bool = False,
        mutates_context: bool = False,
    ) -> "Tool":
        if creates_asset and not runtime_persisted:
            raise ValueError(
                f"Tool {fn.__name__!r}: creates_asset=True requires runtime_persisted=True"
            )
        schema, takes_ctx = build_tool_info(fn)
        return cls(
            name=fn.__name__,
            fn=fn,
            schema=schema,
            takes_ctx=takes_ctx,
            runtime_persisted=runtime_persisted,
            creates_asset=creates_asset,
            mutates_context=mutates_context,
        )


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools: dict[str, Tool] = {t.name: t for t in tools}

    @classmethod
    def from_callables(cls, items: list[Callable | Tool]) -> "ToolRegistry":
        tools = [item if isinstance(item, Tool) else Tool.from_fn(item) for item in items]
        return cls(tools)

    def schemas(self) -> list[dict]:
        return [t.schema for t in self._tools.values()]

    def dispatch(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name!r}")
        return self._tools[name]

    def __bool__(self) -> bool:
        return bool(self._tools)
