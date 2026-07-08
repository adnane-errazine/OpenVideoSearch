"""RunContext — typed dependency injection for tool functions.

Tool functions declare their first parameter as RunContext[SomeDeps]:
  async def search_segments(ctx: RunContext[SearcherAgentDeps], query: str) -> dict:

At dispatch time, the agent injects RunContext(deps=deps) as that first argument.
The tool accesses ctx.deps.session_factory, ctx.deps.milvus, etc.

tool_schema.py detects this pattern at registration time (checking __origin__ == RunContext)
and excludes the RunContext parameter from the generated OpenAI tool schema — the model
never knows it exists.
"""

from dataclasses import dataclass


@dataclass
class RunContext[Deps]:
    deps: Deps
