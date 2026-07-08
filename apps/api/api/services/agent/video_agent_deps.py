"""Project-level agent runtime types — deps and structured handoff schemas."""

from collections.abc import Awaitable, Callable
from dataclasses import KW_ONLY, dataclass, field

import redis.asyncio as aioredis
from openvideosearch_core.backends.embedder import EmbedderBackend
from openvideosearch_core.backends.reranker import RerankerBackend
from openvideosearch_core.backends.storage import StorageBackend
from openvideosearch_core.config import Settings
from pydantic import BaseModel, Field
from pymilvus import MilvusClient
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlmodel.ext.asyncio.session import AsyncSession

# Runtime callback signatures used by the agent loop and dispatcher.
#
# persist_tool_result is invoked by the dispatcher when a tool's Tool.runtime_persisted
# flag is True. Writes a tool_result MessageRecord for that call.
#
# persist_assistant_message is invoked by the agent loop when the model emits a
# tool-calling assistant message (B+). Writes an intermediate assistant MessageRecord
# so mid-turn tool-call traces are auditable without relying on Phoenix.
#
# build_status_tail is invoked by the agent loop once per API call. Given the current
# input-token estimate, it returns an ephemeral trailing message (scope + available-assets
# manifest + budget status) — or None. It is concatenated at the tail of the request and
# never stored, so the cacheable prefix (system + native history) stays stable.
PersistToolResult = Callable[..., Awaitable[None]]
PersistAssistantMessage = Callable[[dict], Awaitable[None]]
BuildStatusTail = Callable[[int], Awaitable[dict | None]]
# compact_inflight is invoked by the agent loop at the pre-call hook. Given the live messages
# and the index where the current turn begins, it measures the live context size and, if over the
# input ceiling, compacts (best-effort). Returns (live_size, rewrite | None):
#   rewrite = (new_messages, new_current_turn_start) if it compacted, else None
# If compaction can't bring it under the ceiling, the loop's per-call input backstop errors out.
CompactInflight = Callable[[list[dict], int], Awaitable[tuple[int, tuple[list[dict], int] | None]]]


class Finding(BaseModel):
    """One evidence-bearing observation the searcher wants the orchestrator to keep."""

    media_id: str
    start_sec: float | None = Field(
        default=None, description="Start of the span (seconds). None for images (no timeline)."
    )
    end_sec: float | None = Field(default=None, description="End of the span (seconds).")
    observation: str = Field(
        description="Specific, self-contained, evidence-bearing statement about this span."
    )


class SearcherHandoff(BaseModel):
    answer: str = Field(
        default="",
        description=(
            "Your direct answer to the task you were given. This is NOT the user-facing final "
            "answer — the orchestrator composes that from your answer plus findings."
        ),
    )
    findings: list[Finding] = Field(
        default_factory=list,
        description=(
            "The evidence ledger: one row per reusable observation, timestamped. Put every "
            "specific fact here (as many rows as warranted) so the orchestrator can cite it."
        ),
    )
    asset_refs: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


@dataclass
class QuestionToolBudget:
    """A hard ceiling on the TOTAL tool calls for one question, shared across the orchestrator and
    every searcher it spawns. Per-run limits cap a single agent; this caps the whole question so no
    amount of re-delegation/re-search can run away. Mutable: the runtime loop adds each round's
    tool calls and, once `used >= cap`, the loop winds the agent down to a final answer."""

    cap: int
    used: int = 0


@dataclass
class BaseAgentDeps:
    session_factory: async_sessionmaker[AsyncSession]
    storage: StorageBackend
    embedder: EmbedderBackend
    reranker: RerankerBackend
    milvus: MilvusClient
    redis: aioredis.Redis
    settings: Settings
    thread_id: str
    run_id: str
    user_id: str
    # Media IDs in scope for this run — set from scope_snapshot at run creation.
    # Retrieval tools validate their media_id arguments against this list to keep
    # the model constrained to the corpus the user chose for this conversation.
    run_scope_media_ids: list[str]
    emit_event: Callable[[str, dict], Awaitable[None]]
    _: KW_ONLY
    persist_tool_result: PersistToolResult | None = field(default=None)
    persist_assistant_message: PersistAssistantMessage | None = field(default=None)
    build_status_tail: BuildStatusTail | None = field(default=None)
    compact_inflight: CompactInflight | None = field(default=None)
    # Shared across the orchestrator + its searchers — the per-question total tool-call ceiling.
    question_tool_budget: "QuestionToolBudget | None" = field(default=None)
    # Scope snapshot media entries ({id, title, kind, duration_sec}) — lets tools render
    # titles (e.g. scout_corpus's per-media map) without a DB round-trip.
    run_scope_media: list[dict] = field(default_factory=list)


@dataclass
class OrchestratorAgentDeps(BaseAgentDeps):
    execute_searcher_child_run: Callable[
        [str, list[str]],
        Awaitable[SearcherHandoff],
    ]


@dataclass
class SearcherAgentDeps(BaseAgentDeps):
    pass
