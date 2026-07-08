"""Project-level execution service for orchestrator and searcher agent runs."""

import asyncio
import json
import logging

import redis.asyncio as aioredis
from openvideosearch_core.backends.embedder import EmbedderBackend
from openvideosearch_core.backends.reranker import RerankerBackend
from openvideosearch_core.backends.storage import StorageBackend
from openvideosearch_core.config import Settings
from pymilvus import MilvusClient
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlmodel.ext.asyncio.session import AsyncSession

from api.db.models import AgentRunRecord, AssetRecord, MessageRecord, RunEventRecord, ThreadRecord
from api.db.repositories.collection import CollectionRepository
from api.db.repositories.media import MediaRepository
from api.db.repositories.thread import ThreadRepository
from api.services.agent.agent_tracing import (
    add_span_event,
    agent_span,
    record_span_exception,
    set_agent_attributes,
    set_payload_attribute,
)
from api.services.agent.asset_content import (
    asset_image_parts,
    image_url_block,
    make_binary_image,
)
from api.services.agent.asset_store import AssetStore
from api.services.agent.compaction import CompactionService
from api.services.agent.context_builder import budget_tier, replay_native, strip_reasoning
from api.services.agent.runtime import CompletionBudget, TextContent, UsageLimits, UserContent
from api.services.agent.token_budget import TokenCounter
from api.services.agent.video_agent_deps import (
    OrchestratorAgentDeps,
    QuestionToolBudget,
    SearcherAgentDeps,
    SearcherHandoff,
)
from api.services.agent.video_agents import (
    build_orchestrator_agent,
    build_orchestrator_instructions,
    build_searcher_agent,
    build_searcher_instructions,
    compute_system_overhead,
)
from api.services.agent.video_scope import resolve_corpus

logger = logging.getLogger(__name__)

ORCHESTRATOR_MODEL_REQUEST_OVERHEAD = 4
SEARCHER_MODEL_REQUEST_OVERHEAD = 2

_DEFAULT_THREAD_TITLES = frozenset({"New conversation", "Video conversation"})


def _serialize_handoff(answer: str, findings: list) -> str:
    """Serialize a handoff (answer + evidence ledger) into the agent_result message content, so
    replay_native and the compaction renderer carry the findings across turns with no special
    handling. The structured findings are also kept in message metadata for the UI."""
    lines: list[str] = []
    if answer and answer.strip():
        lines.append(answer.strip())
    if findings:
        lines.append("\nFindings:")
        for f in findings:
            sid = (f.media_id or "")[:8]
            if f.start_sec is not None and f.end_sec is not None:
                loc = f"{f.start_sec:.0f}-{f.end_sec:.0f}s {sid}"
            elif f.start_sec is not None:
                loc = f"{f.start_sec:.0f}s {sid}"
            else:
                loc = f"image {sid}"
            lines.append(f"- [{loc}] {f.observation}")
    return "\n".join(lines)


def _duration_label(seconds: float) -> str:
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600} h {(s % 3600) // 60:02d} min"
    if s >= 60:
        return f"{s // 60} min"
    return f"{s} s"


def _scope_lines(scope_snapshot: dict) -> list[str]:
    """Render the # Media in Scope lines from a run's scope snapshot."""
    media = (scope_snapshot or {}).get("media", []) or []
    if not media:
        return ["(no ready media in scope)"]
    lines = []
    for m in media[:20]:
        dur = m.get("duration_sec") or 0
        dur_part = f", {_duration_label(dur)}" if dur else ""
        lines.append(f"- {m['id']} — {m.get('title', '')} ({m.get('kind', 'video')}{dur_part})")
    if len(media) > 20:
        lines.append(
            f"({len(media) - 20} more in scope"
            " — narrow with a search query to find the relevant items)"
        )
    return lines


def _format_manifest_entry(entry: dict) -> str:
    """Render one # Available Assets manifest line."""
    metadata = entry.get("metadata") or {}
    compact_meta = ", ".join(f"{k}={v}" for k, v in list(metadata.items())[:4])
    suffix = f" | {compact_meta}" if compact_meta else ""
    timing = f" | created {entry['created_ago']}" if entry.get("created_ago") else ""
    return (
        f"- {entry['ref']} | {entry['kind']} | {entry.get('title', '')} | "
        f"{entry.get('modality', 'text')}{timing}{suffix}"
    )


class AgentRuntimeError(RuntimeError):
    """Raised for user-visible agent runtime validation failures."""


class RunCancelled(BaseException):
    """User-requested cancellation, raised at a model-call boundary.

    Derives from BaseException on purpose: the tool dispatcher converts Exception into
    an error tool-result the model can react to — a cancellation must punch through
    every such trap and unwind straight to execute_run's handler."""


class AgentExecutor:
    """Creates, runs, and records orchestrator/searcher agent executions."""

    def __init__(
        self,
        *,
        redis: aioredis.Redis,
        storage: StorageBackend,
        embedder: EmbedderBackend,
        reranker: RerankerBackend,
        milvus: MilvusClient,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
    ) -> None:
        self._redis = redis
        self._storage = storage
        self._embedder = embedder
        self._reranker = reranker
        self._milvus = milvus
        self._session_factory = session_factory
        self._settings = settings
        self._orchestrator_agent = build_orchestrator_agent(settings)
        self._searcher_agent = build_searcher_agent(settings)
        self._orchestrator_system_overhead = compute_system_overhead(
            self._orchestrator_agent, build_orchestrator_instructions(settings), settings
        )
        self._searcher_system_overhead = compute_system_overhead(
            self._searcher_agent, build_searcher_instructions(settings), settings
        )
        logger.info(
            "agent_system_overhead_estimate: orchestrator=%d searcher=%d",
            self._orchestrator_system_overhead,
            self._searcher_system_overhead,
        )

    async def start_run(
        self,
        *,
        thread_id: str,
        user_id: str,
        message: str,
        asset_ids: list[str] | None = None,
    ) -> AgentRunRecord:
        """Persist a user message and create a root orchestrator run."""
        self._reject_oversized_user_message(message)
        async with self._session_factory() as session:
            thread_repo = ThreadRepository(session)
            media_repo = MediaRepository(session)
            thread = await self._get_owned_thread(thread_repo, thread_id, user_id)
            if thread.status == "busy":
                raise AgentRuntimeError("Thread already has a running agent run.")

            collection_repo = CollectionRepository(session)
            scope_snapshot = await resolve_corpus(
                thread=thread,
                user_id=user_id,
                media_repo=media_repo,
                collection_repo=collection_repo,
            )
            run = await thread_repo.create_run(
                thread_id=thread.id,
                agent_role="orchestrator",
                scope_snapshot=scope_snapshot,
            )

            clean_asset_ids = [str(asset_id) for asset_id in asset_ids or []]
            counter = TokenCounter(self._settings)
            asset_token_count = 0
            if clean_asset_ids:
                assets = await thread_repo.list_assets_by_ids(clean_asset_ids)
                for asset in assets:
                    asset_token_count += counter.count_asset_content(asset)
            await thread_repo.append_message(
                thread_id=thread.id,
                run_id=run.id,
                role="user",
                content=message,
                asset_ids=clean_asset_ids,
                token_count_estimate=counter.count_text(message) + asset_token_count,
            )

            await self._emit_event(
                run_id=run.id,
                event_type="run_created",
                payload={
                    "thread_id": str(thread.id),
                    "agent_role": run.agent_role,
                    "scope_snapshot": scope_snapshot,
                },
            )
            return run

    async def execute_run(
        self,
        *,
        run_id: str,
        user_id: str,
        current_input: str,
    ) -> None:
        """Execute a previously created root run in a background task."""
        async with self._session_factory() as session:
            thread_repo = ThreadRepository(session)
            run = await self._get_run(thread_repo, run_id)
            thread = await self._get_owned_thread(thread_repo, run.thread_id, user_id)
            with agent_span(
                self._settings,
                "agent.orchestrator_run",
                kind="AGENT",
                attributes={
                    "run_id": str(run.id),
                    "thread_id": str(thread.id),
                    "agent_role": run.agent_role,
                    "user_id": user_id,
                    "session.id": str(thread.id),
                    "scope_snapshot": run.scope_snapshot,
                },
                input_value=current_input,
            ) as root_span:
                # Hard time limit so a wedged run (e.g. a model stream that never closes)
                # can't leave the thread stuck "busy" forever: the timeout cancels the run,
                # and the failure path below marks it failed, frees the thread, and emits a
                # terminal event so the UI stops spinning. Shares the stale-run cutoff.
                timeout_sec = self._settings.agent_stale_run_timeout_minutes * 60
                try:
                    async with asyncio.timeout(timeout_sec):
                        await self._execute_orchestrator_run(
                            thread_repo=thread_repo,
                            run=run,
                            thread=thread,
                            user_id=user_id,
                            current_input=current_input,
                        )
                except RunCancelled:
                    logger.info("Agent run cancelled by user: run_id=%s", run_id)
                    await self._cancel_run(thread_repo, run_id)
                except TimeoutError as exc:
                    record_span_exception(root_span, exc)
                    logger.error("Agent run timed out after %ss: run_id=%s", timeout_sec, run_id)
                    await self._fail_run(
                        thread_repo,
                        run_id,
                        RuntimeError(f"Run stopped after exceeding the {timeout_sec}s time limit."),
                    )
                except Exception as exc:
                    record_span_exception(root_span, exc)
                    logger.exception("Agent run failed: run_id=%s", run_id)
                    await self._fail_run(thread_repo, run_id, exc)

    async def _execute_orchestrator_run(
        self,
        *,
        thread_repo: ThreadRepository,
        run: AgentRunRecord,
        thread: ThreadRecord,
        user_id: str,
        current_input: str,
    ) -> None:
        await self._emit_event(
            run_id=run.id,
            event_type="run_started",
            payload={"agent_role": run.agent_role},
        )

        with agent_span(
            self._settings,
            "agent.compaction_check",
            kind="CHAIN",
            attributes={"run_id": str(run.id), "thread_id": str(thread.id)},
        ) as compaction_span:
            compaction = await CompactionService(
                thread_repo,
                self._settings,
            ).maybe_compact(thread=thread, run=run)
            set_agent_attributes(
                compaction_span,
                {
                    "compacted": compaction.get("compacted", False),
                    "reason": compaction.get("reason", ""),
                },
            )
        await self._emit_event(
            run_id=run.id,
            event_type="compaction_checked",
            payload=compaction,
        )
        thread = await self._get_owned_thread(thread_repo, run.thread_id, user_id)

        token_counter = TokenCounter(self._settings)
        # ── Native cross-run assembly ─────────────────────────────────────────
        # Replay prior root-run turns into a native message list (single source of
        # truth, append-only) so run N+1's prefix extends run N's array. Exclude
        # searcher child-run rows (they would leak the searcher's raw tool results and
        # break tool-call pairing) and the current run's own user row (it's the prompt).
        with agent_span(
            self._settings,
            "agent.context_build",
            kind="CHAIN",
            attributes={"run_id": str(run.id), "thread_id": str(thread.id)},
        ) as ctx_span:
            all_runs = await thread_repo.list_runs_for_thread(thread.id)
            root_run_ids = {r.id for r in all_runs if r.parent_run_id is None}
            rows = await thread_repo.list_messages_after_cursor(
                thread_id=thread.id,
                cursor_message_id=thread.compaction_cursor_message_id,
            )
            prior_rows = [
                r
                for r in rows
                if r.run_id in root_run_ids and not (r.run_id == run.id and r.role == "user")
            ]
            # Native multimodal input. The model only perceives images in user/system
            # messages — images in tool messages are silently dropped — so attachments
            # must ride a user turn. This turn's images ride the prompt directly; prior
            # turns' images are replayed as user-role image blocks (cross-turn vision).
            current_user_row = next(
                (r for r in rows if r.run_id == run.id and r.role == "user"), None
            )
            prior_user_rows_with_assets = [
                r for r in prior_rows if r.role == "user" and r.asset_ids
            ]
            # Tool results that produced images (zoom_clip frames, fetched images), still live
            # (not unloaded/compacted) — their pixels rehydrate cross-run, same as user attachments.
            prior_tool_rows_with_images = [
                r
                for r in prior_rows
                if r.role == "tool_result" and r.asset_ids and not r.compacted_to_asset_id
            ]
            assets_by_id: dict[str, AssetRecord] = {}
            attach_ids = [
                str(a)
                for r in [
                    *prior_user_rows_with_assets,
                    *prior_tool_rows_with_images,
                    current_user_row,
                ]
                if r and r.asset_ids
                for a in r.asset_ids
            ]
            if attach_ids:
                loaded = await thread_repo.list_assets_by_ids(attach_ids)
                assets_by_id = {str(a.id): a for a in loaded}

            def _row_image_blocks(r: MessageRecord) -> list[dict]:
                return [
                    image_url_block(part)
                    for aid in r.asset_ids
                    if (asset := assets_by_id.get(str(aid)))
                    for part in asset_image_parts(asset)
                ]

            user_image_blocks: dict[str, list[dict]] = {}
            for r in prior_user_rows_with_assets:
                if blocks := _row_image_blocks(r):
                    user_image_blocks[str(r.id)] = blocks
            tool_image_blocks: dict[str, list[dict]] = {}
            for r in prior_tool_rows_with_images:
                if blocks := _row_image_blocks(r):
                    tool_image_blocks[str(r.id)] = blocks
            history = replay_native(prior_rows, user_image_blocks, tool_image_blocks)

            image_blocks: list[UserContent] = []
            if current_user_row and current_user_row.asset_ids:
                for aid in current_user_row.asset_ids:
                    asset = assets_by_id.get(str(aid))
                    if not asset:
                        continue
                    for part in asset_image_parts(asset):
                        image_blocks.append(
                            make_binary_image(part, identifier=f"attachment:{asset.id}")
                        )
            if thread.summary_content:
                history = [
                    {
                        "role": "assistant",
                        "content": "# Earlier conversation (summarized)\n" + thread.summary_content,
                    }
                ] + history
            usable_budget = token_counter.usable_input_budget(self._orchestrator_system_overhead)
            # Persisted row estimates were computed from text/placeholders; add the cost of the
            # images we rehydrate (user + tool) so the budget and input backstop see the true size.
            rehydrated_images = sum(len(b) for b in user_image_blocks.values()) + sum(
                len(b) for b in tool_image_blocks.values()
            )
            history_tokens = (
                sum((r.token_count_estimate or 0) for r in prior_rows)
                + rehydrated_images * self._settings.agent_image_token_estimate
            )
            input_tokens = token_counter.count_text(current_input)
            estimate = input_tokens + history_tokens
            # Interleave attached images after the question text so they sit in the
            # user turn the model actually reads. Falls back to the plain string when
            # there are no attachments (keeps the cache-friendly string prefix).
            prompt_content: str | list[UserContent] = (
                [TextContent(content=current_input), *image_blocks]
                if image_blocks
                else current_input
            )
            set_agent_attributes(
                ctx_span,
                {
                    "token_count_estimate": estimate,
                    "system_overhead": self._orchestrator_system_overhead,
                    "history_messages": len(history),
                },
            )
        est_pct = int(100 * estimate / usable_budget) if usable_budget else 0
        # Per-section breakdown for the debug donut. In the B2 architecture the stable
        # prefix is system + summary + replayed history + current input; the manifest and
        # media-in-scope ride the ephemeral tail (re-priced per call) so they are not part
        # of this pre-call estimate.
        sections_breakdown: dict[str, int] = {
            "system_overhead": self._orchestrator_system_overhead,
            "message_history": history_tokens,
            "current_input": input_tokens,
        }
        if thread.summary_content:
            sections_breakdown["thread_summary"] = token_counter.count_text(thread.summary_content)
        await self._emit_event(
            run_id=run.id,
            event_type="model_call_started",
            payload={
                "usable_input_budget": usable_budget,
                "token_count_estimate": estimate,
                "budget_pct": est_pct,
                "budget_tier": budget_tier(est_pct)[0],
                "sections_breakdown": sections_breakdown,
            },
        )

        # One shared ceiling on TOTAL tool calls for this question — the orchestrator and every
        # searcher it spawns draw from it, so re-delegation/re-search can't run away.
        question_budget = QuestionToolBudget(cap=self._settings.agent_max_question_tool_calls)

        async def _execute_searcher(
            task: str,
            asset_refs: list[str],
        ) -> SearcherHandoff:
            return await self._execute_searcher_child_run(
                thread_repo=thread_repo,
                parent_run=run,
                user_id=user_id,
                task=task,
                asset_refs=asset_refs,
                question_tool_budget=question_budget,
            )

        deps = self._build_orchestrator_deps(
            thread_id=thread.id,
            run_id=run.id,
            user_id=user_id,
            scope_snapshot=run.scope_snapshot or {},
            execute_searcher_child_run=_execute_searcher,
            system_overhead=self._orchestrator_system_overhead,
            question_tool_budget=question_budget,
        )
        usage = None
        with agent_span(
            self._settings,
            "agent.orchestrator_model_call",
            kind="LLM",
            attributes={
                "run_id": str(run.id),
                "thread_id": str(thread.id),
                "llm.model_name": self._model_name(),
            },
            input_value=current_input,
        ) as span:
            async with self._orchestrator_agent.run_stream(
                prompt_content,
                deps=deps,
                history=history,
                usage_limits=UsageLimits(
                    request_limit=(
                        self._settings.agent_max_tool_calls + ORCHESTRATOR_MODEL_REQUEST_OVERHEAD
                    ),
                    tool_calls_limit=self._settings.agent_max_tool_calls,
                    input_tokens_limit=self._input_backstop(),
                ),
                budget=self._completion_budget(),
                initial_input_tokens=estimate,
            ) as stream:

                async def _drain_reasoning() -> None:
                    async for chunk in stream.stream_reasoning():
                        await self._publish_reasoning_delta(run.id, chunk)

                reasoning_task = asyncio.create_task(_drain_reasoning())
                async for delta in stream.stream_text(delta=True, debounce_by=0.05):
                    await self._publish_delta(run.id, delta)
                await reasoning_task
                output = str(await stream.get_output())
                final_reasoning = stream.reasoning()
                usage = stream.usage()
            set_payload_attribute(self._settings, span, "output.value", output)
            if usage is not None:
                overhead_delta = usage.input_tokens - estimate
                set_agent_attributes(
                    span,
                    {
                        "llm.token_count.prompt": usage.input_tokens,
                        "llm.token_count.completion": usage.output_tokens,
                        "llm.system_overhead_delta": overhead_delta,
                    },
                )
                logger.info(
                    "orchestrator token delta: run=%s actual=%d estimated=%d delta=%d",
                    run.id,
                    usage.input_tokens,
                    estimate,
                    overhead_delta,
                )

        await self._emit_event(
            run_id=run.id,
            event_type="model_call_completed",
            payload={
                "input_tokens": usage.input_tokens if usage else None,
                "last_call_input_tokens": usage.last_input_tokens if usage else None,
                "output_tokens": usage.output_tokens if usage else None,
            },
        )
        # The final answer's reasoning rides metadata (never a column → no migration). It is
        # replayed across turns for cache/continuity and excluded from the compaction
        # summarizer; its tokens are folded into the estimate so compaction triggers honestly.
        final_metadata = {"reasoning": final_reasoning} if final_reasoning else {}
        await thread_repo.append_message(
            thread_id=thread.id,
            run_id=run.id,
            role="assistant",
            content=output,
            metadata=final_metadata,
            token_count_estimate=(
                token_counter.count_text(output) + token_counter.count_text(final_reasoning)
            ),
        )
        await self._emit_event(
            run_id=run.id,
            event_type="message_created",
            payload={"role": "assistant"},
        )
        await thread_repo.complete_run(
            run.id,
            status="completed",
            input_tokens=usage.input_tokens if usage else None,
            output_tokens=usage.output_tokens if usage else None,
        )
        if not thread.title or thread.title in _DEFAULT_THREAD_TITLES:
            auto_title = current_input[:60].rstrip() + ("…" if len(current_input) > 60 else "")
            await thread_repo.update_thread(str(thread.id), title=auto_title)
        await self._emit_event(
            run_id=run.id,
            event_type="run_completed",
            payload={
                "status": "completed",
                "input_tokens": usage.input_tokens if usage else None,
                "output_tokens": usage.output_tokens if usage else None,
            },
        )

    async def _execute_searcher_child_run(
        self,
        *,
        thread_repo: ThreadRepository,
        parent_run: AgentRunRecord,
        user_id: str,
        task: str,
        asset_refs: list[str],
        question_tool_budget: QuestionToolBudget,
    ) -> SearcherHandoff:
        # Extract string IDs before opening a fresh session. Multiple parallel
        # searcher calls share the caller's SQLAlchemy session; giving each its
        # own session prevents asyncpg connection contention on concurrent commits.
        parent_run_id = parent_run.id
        thread_id = parent_run.thread_id
        scope_snapshot = parent_run.scope_snapshot

        async with self._session_factory() as session:
            repo = ThreadRepository(session)
            asset_store = AssetStore(repo)
            parent_run_in_session = await repo.get_run(parent_run_id)
            if parent_run_in_session is None:
                raise AgentRuntimeError(f"Parent run {parent_run_id} not found")
            allowed_asset_ids = await asset_store.resolve_asset_refs(
                run=parent_run_in_session, asset_refs=asset_refs
            )
            child_run = await repo.create_run(
                thread_id=thread_id,
                parent_run_id=parent_run_id,
                agent_role="searcher",
                scope_snapshot=scope_snapshot,
            )
            await repo.append_message(
                thread_id=thread_id,
                run_id=parent_run_id,
                role="agent_call",
                content=task,
                asset_ids=[str(asset_id) for asset_id in allowed_asset_ids],
                tool_name="run_searcher_subagent",
                child_run_id=child_run.id,
                metadata={"arguments": {"task": task, "asset_refs": asset_refs or []}},
            )
            await self._emit_event(
                run_id=parent_run_id,
                event_type="agent_call_started",
                payload={
                    "child_run_id": str(child_run.id),
                    "agent_role": "searcher",
                    "task": task[:200] if task else "",
                },
            )
            await self._emit_event(
                run_id=child_run.id,
                event_type="run_started",
                payload={"agent_role": "searcher", "parent_run_id": parent_run_id},
            )

            # True delegation: the searcher gets a clean, isolated context — its task plus
            # the corpus scope, and nothing from the orchestrator's thread. It returns one
            # SearcherHandoff; only that handoff is appended to the orchestrator's history.
            scope_lines = _scope_lines(scope_snapshot)
            context_input = f"# Task\n{task}\n\n# Media in Scope\n" + "\n".join(scope_lines)
            await self._get_owned_thread(repo, thread_id, user_id)
            deps = self._build_searcher_deps(
                thread_id=thread_id,
                run_id=child_run.id,
                user_id=user_id,
                scope_snapshot=scope_snapshot,
                system_overhead=self._searcher_system_overhead,
                question_tool_budget=question_tool_budget,
            )

            with agent_span(
                self._settings,
                "agent.searcher_run",
                kind="AGENT",
                attributes={
                    "run_id": str(child_run.id),
                    "parent_run_id": parent_run_id,
                    "thread_id": thread_id,
                    "agent_role": "searcher",
                    "asset_refs": asset_refs,
                },
                input_value={"task": task},
            ) as searcher_span:
                try:
                    with agent_span(
                        self._settings,
                        "agent.searcher_model_call",
                        kind="LLM",
                        attributes={
                            "run_id": str(child_run.id),
                            "parent_run_id": parent_run_id,
                            "llm.model_name": self._model_name(),
                        },
                        input_value=context_input,
                    ) as span:
                        searcher_initial = self._searcher_system_overhead + TokenCounter(
                            self._settings
                        ).count_text(context_input)
                        result = await self._searcher_agent.run(
                            context_input,
                            deps=deps,
                            history=None,
                            usage_limits=UsageLimits(
                                request_limit=(
                                    self._settings.agent_max_tool_calls
                                    + SEARCHER_MODEL_REQUEST_OVERHEAD
                                ),
                                tool_calls_limit=self._settings.agent_max_tool_calls,
                                input_tokens_limit=self._input_backstop(),
                            ),
                            budget=self._completion_budget(),
                            initial_input_tokens=searcher_initial,
                        )
                        set_payload_attribute(self._settings, span, "output.value", result.output)
                    output = result.output
                    # Searcher reasoning lives only in the child run (never replayed into the
                    # orchestrator thread). Surface its final-round trace as an event so the UI
                    # thinking panel can show the sub-agent's reasoning post-hoc.
                    searcher_reasoning = result.reasoning()
                    if searcher_reasoning:
                        await self._emit_event(
                            run_id=child_run.id,
                            event_type="searcher_reasoning",
                            payload={"text": searcher_reasoning},
                        )
                    visible_assets = await self._promote_child_assets(
                        thread_repo=repo, child_run=child_run, asset_refs=output.asset_refs
                    )
                    handoff = SearcherHandoff(
                        answer=output.answer,
                        findings=output.findings,
                        asset_refs=[AssetStore.llm_ref(asset) for asset in visible_assets],
                        gaps=output.gaps,
                    )
                    handoff_content = _serialize_handoff(handoff.answer, handoff.findings)
                    usage = result.usage()
                    context_estimate = TokenCounter(self._settings).count_text(context_input)
                    overhead_delta = usage.input_tokens - context_estimate
                    logger.info(
                        "searcher token delta: run=%s actual=%d estimated=%d delta=%d",
                        child_run.id,
                        usage.input_tokens,
                        context_estimate,
                        overhead_delta,
                    )
                    set_agent_attributes(
                        searcher_span,
                        {
                            "llm.token_count.prompt": usage.input_tokens,
                            "llm.token_count.completion": usage.output_tokens,
                            "llm.system_overhead_delta": overhead_delta,
                            "returned_asset_count": len(handoff.asset_refs),
                            "finding_count": len(handoff.findings),
                            "gap_count": len(handoff.gaps),
                        },
                    )
                    set_payload_attribute(self._settings, searcher_span, "output.value", handoff)
                    await repo.append_message(
                        thread_id=thread_id,
                        run_id=parent_run_id,
                        role="agent_result",
                        content=handoff_content,
                        asset_ids=[str(asset.id) for asset in visible_assets],
                        tool_name="run_searcher_subagent",
                        child_run_id=child_run.id,
                        metadata={
                            "gaps": handoff.gaps,
                            "asset_refs": handoff.asset_refs,
                            "findings": [f.model_dump() for f in handoff.findings],
                        },
                    )
                    await repo.complete_run(
                        child_run.id,
                        status="completed",
                        input_tokens=usage.input_tokens,
                        output_tokens=usage.output_tokens,
                    )
                    await self._emit_event(
                        run_id=child_run.id,
                        event_type="run_completed",
                        payload={
                            "status": "completed",
                            "input_tokens": usage.input_tokens,
                            "output_tokens": usage.output_tokens,
                        },
                    )
                    await self._emit_event(
                        run_id=parent_run_id,
                        event_type="agent_call_completed",
                        payload={
                            "child_run_id": str(child_run.id),
                            "answer": handoff.answer,
                            "findings": [f.model_dump() for f in handoff.findings],
                            "asset_refs": handoff.asset_refs,
                            "gaps": handoff.gaps,
                        },
                    )
                    return handoff
                except Exception as exc:
                    logger.exception("Searcher run failed: run_id=%s", child_run.id)
                    record_span_exception(searcher_span, exc)
                    await self._fail_run(repo, child_run.id, exc)
                    handoff = SearcherHandoff(
                        answer="Searcher failed before producing evidence.",
                        asset_refs=[],
                        gaps=[str(exc)],
                    )
                    await repo.append_message(
                        thread_id=thread_id,
                        run_id=parent_run_id,
                        role="agent_result",
                        content=handoff.answer,
                        tool_name="run_searcher_subagent",
                        child_run_id=child_run.id,
                        metadata={"gaps": handoff.gaps},
                    )
                    return handoff

    async def _promote_child_assets(
        self,
        *,
        thread_repo: ThreadRepository,
        child_run: AgentRunRecord,
        asset_refs: list[str],
    ) -> list[AssetRecord]:
        visible: list[AssetRecord] = []
        for asset_ref in asset_refs:
            asset = await thread_repo.get_asset_by_llm_ref(
                thread_id=child_run.thread_id,
                llm_ref=asset_ref,
            )
            if asset is None:
                continue
            if asset.status != "available":
                continue
            if asset.thread_id != child_run.thread_id:
                continue
            if asset.produced_by_run_id == child_run.id:
                visible.append(asset)
        promoted = await AssetStore(thread_repo).make_thread_visible(
            [asset.id for asset in visible]
        )
        return promoted

    def _build_orchestrator_deps(
        self,
        *,
        thread_id: str,
        run_id: str,
        user_id: str,
        scope_snapshot: dict,
        execute_searcher_child_run,
        system_overhead: int,
        question_tool_budget: QuestionToolBudget,
    ) -> OrchestratorAgentDeps:
        async def _emit(event_type: str, payload: dict) -> None:
            await self._emit_event(run_id=run_id, event_type=event_type, payload=payload)

        persist = self._make_persist_tool_result(thread_id=thread_id, run_id=run_id)
        persist_assistant = self._make_persist_assistant_message(
            thread_id=thread_id,
            run_id=run_id,
            excluded_tool_names=frozenset({"run_searcher_subagent"}),
        )
        status_tail = self._make_build_status_tail(
            run_id=run_id, scope_snapshot=scope_snapshot, system_overhead=system_overhead
        )
        compact = self._make_compact_inflight_orchestrator(thread_id=thread_id, run_id=run_id)

        return OrchestratorAgentDeps(
            session_factory=self._session_factory,
            storage=self._storage,
            embedder=self._embedder,
            reranker=self._reranker,
            milvus=self._milvus,
            redis=self._redis,
            settings=self._settings,
            thread_id=thread_id,
            run_id=run_id,
            user_id=user_id,
            run_scope_media_ids=list(scope_snapshot.get("media_ids", [])),
            run_scope_media=list(scope_snapshot.get("media", []) or []),
            execute_searcher_child_run=execute_searcher_child_run,
            emit_event=_emit,
            persist_tool_result=persist,
            persist_assistant_message=persist_assistant,
            build_status_tail=status_tail,
            compact_inflight=compact,
            question_tool_budget=question_tool_budget,
        )

    def _build_searcher_deps(
        self,
        *,
        thread_id: str,
        run_id: str,
        user_id: str,
        scope_snapshot: dict,
        system_overhead: int,
        question_tool_budget: QuestionToolBudget,
    ) -> SearcherAgentDeps:
        async def _emit(event_type: str, payload: dict) -> None:
            await self._emit_event(run_id=run_id, event_type=event_type, payload=payload)

        persist = self._make_persist_tool_result(thread_id=thread_id, run_id=run_id)
        persist_assistant = self._make_persist_assistant_message(thread_id=thread_id, run_id=run_id)
        status_tail = self._make_build_status_tail(
            run_id=run_id, scope_snapshot=scope_snapshot, system_overhead=system_overhead
        )
        compact = self._make_compact_inflight_searcher(run_id=run_id)

        return SearcherAgentDeps(
            session_factory=self._session_factory,
            storage=self._storage,
            embedder=self._embedder,
            reranker=self._reranker,
            milvus=self._milvus,
            redis=self._redis,
            settings=self._settings,
            thread_id=thread_id,
            run_id=run_id,
            user_id=user_id,
            run_scope_media_ids=list(scope_snapshot.get("media_ids", [])),
            run_scope_media=list(scope_snapshot.get("media", []) or []),
            emit_event=_emit,
            persist_tool_result=persist,
            persist_assistant_message=persist_assistant,
            build_status_tail=status_tail,
            compact_inflight=compact,
            question_tool_budget=question_tool_budget,
        )

    async def _replay_prior_history(self, repo, thread, run) -> list[dict]:
        """Prior-turn history for the orchestrator's mid-run rebuild: the compaction summary +
        replay of post-cursor root-run rows, EXCLUDING the entire current run (its rows live in
        the in-memory current turn — replaying them would duplicate it). Mirrors the run-start
        assembly in _run_orchestrator; kept separate so that working path isn't disturbed."""
        all_runs = await repo.list_runs_for_thread(thread.id)
        root_run_ids = {r.id for r in all_runs if r.parent_run_id is None}
        rows = await repo.list_messages_after_cursor(
            thread_id=thread.id, cursor_message_id=thread.compaction_cursor_message_id
        )
        prior_rows = [r for r in rows if r.run_id in root_run_ids and r.run_id != run.id]
        prior_user_rows = [r for r in prior_rows if r.role == "user" and r.asset_ids]
        prior_tool_rows = [
            r
            for r in prior_rows
            if r.role == "tool_result" and r.asset_ids and not r.compacted_to_asset_id
        ]
        user_image_blocks: dict[str, list[dict]] = {}
        tool_image_blocks: dict[str, list[dict]] = {}
        rows_with_assets = [*prior_user_rows, *prior_tool_rows]
        if rows_with_assets:
            attach_ids = [str(a) for r in rows_with_assets for a in r.asset_ids]
            assets = {str(a.id): a for a in await repo.list_assets_by_ids(attach_ids)}

            def _blocks(r: MessageRecord) -> list[dict]:
                return [
                    image_url_block(part)
                    for aid in r.asset_ids
                    if (asset := assets.get(str(aid)))
                    for part in asset_image_parts(asset)
                ]

            for r in prior_user_rows:
                if blocks := _blocks(r):
                    user_image_blocks[str(r.id)] = blocks
            for r in prior_tool_rows:
                if blocks := _blocks(r):
                    tool_image_blocks[str(r.id)] = blocks
        history = replay_native(prior_rows, user_image_blocks, tool_image_blocks)
        if thread.summary_content:
            history = [
                {
                    "role": "assistant",
                    "content": "# Earlier conversation (summarized)\n" + thread.summary_content,
                }
            ] + history
        return history

    def _make_compact_inflight_orchestrator(self, *, thread_id: str, run_id: str):
        """Mid-run compaction for the orchestrator: summarize prior turns (durable), rebuild
        history, strip the current turn's reasoning. Protects the current turn; never replays it."""
        counter = TokenCounter(self._settings)
        ceiling = self._compaction_target()

        async def _compact(messages: list[dict], current_turn_start: int):
            if not self._settings.agent_inflight_compaction_enabled:
                return counter.count_native_messages(messages), None
            live = counter.count_native_messages(messages)
            if live <= ceiling:
                return live, None
            async with self._session_factory() as session:
                repo = ThreadRepository(session)
                thread = await repo.get_thread(thread_id)
                run = await repo.get_run(run_id)
                if thread is None or run is None:
                    return live, None
                await CompactionService(repo, self._settings).compact_prior_turns(
                    thread=thread, run=run
                )
                thread = await repo.get_thread(thread_id)  # refreshed summary + cursor
                prior_history = await self._replay_prior_history(repo, thread, run)
            new_messages = [
                messages[0],
                *prior_history,
                *strip_reasoning(messages[current_turn_start:]),
            ]
            new_size = counter.count_native_messages(new_messages)
            new_cts = 1 + len(prior_history)
            # Summarizing prior turns frees nothing when the weight sits in the CURRENT
            # turn — a direct-tools orchestrator zooming frames looks like a searcher
            # (e.g. first question of a thread: no prior turns at all). Without a second
            # move this loop frees 0 tokens forever and the run dies on the input
            # ceiling. Same remedy as the searcher: shed older already-seen frames,
            # keeping the freshest round (images after the last assistant message).
            if new_size > ceiling:
                protect_from = max(
                    (i for i, m in enumerate(new_messages) if m.get("role") == "assistant"),
                    default=len(new_messages),
                )
                new_messages = self._unload_prior_images(
                    new_messages,
                    self._settings.agent_image_token_estimate,
                    new_size - ceiling,
                    protect_from,
                )
                new_size = counter.count_native_messages(new_messages)
            await self._emit_event(
                run_id=run_id,
                event_type="compaction_inflight",
                payload={
                    "kind": "summarize_prior",
                    "before_tokens": live,
                    "after_tokens": new_size,
                    "freed_tokens": live - new_size,
                },
            )
            return new_size, (new_messages, new_cts)

        return _compact

    @staticmethod
    def _unload_prior_images(
        messages: list[dict], per_image_tokens: int, need: int, protect_from: int
    ) -> list[dict]:
        """Replace image_url blocks with a text breadcrumb, oldest first, until at least `need`
        tokens are freed. Only touches messages before `protect_from` (the freshest round's images
        are kept — the agent is actively looking at them). Block content changes in place, so
        tool_use/tool_result pairing is preserved. Returns a new list; inputs are untouched."""
        if need <= 0:
            return messages
        breadcrumb = {
            "type": "text",
            "text": "[earlier frame unloaded — re-fetch its asset to view it again]",
        }
        freed = 0
        out: list[dict] = []
        for i, m in enumerate(messages):
            content = m.get("content")
            if freed >= need or i >= protect_from or not isinstance(content, list):
                out.append(m)
                continue
            changed = False
            new_content: list = []
            for block in content:
                if freed < need and isinstance(block, dict) and block.get("type") == "image_url":
                    new_content.append(breadcrumb)
                    freed += per_image_tokens
                    changed = True
                else:
                    new_content.append(block)
            out.append({**m, "content": new_content} if changed else m)
        return out

    def _make_compact_inflight_searcher(self, *, run_id: str):
        """Mid-run compaction for the searcher: in-memory only, no DB. The searcher has no prior
        conversation to summarize, so it reclaims by (1) stripping its round's reasoning and
        (2) unloading the IMAGES from its earlier (already-seen) zoom/fetch turns — those frames are
        the real budget hog, and once read, the searcher's text carries what it learned. The
        freshest round's images (after the last assistant turn) are kept — it's still using them."""
        counter = TokenCounter(self._settings)
        target = self._compaction_target()

        async def _compact(messages: list[dict], current_turn_start: int):
            if not self._settings.agent_inflight_compaction_enabled:
                return counter.count_native_messages(messages), None
            live = counter.count_native_messages(messages)
            if live <= target:
                return live, None
            # Strip this round's reasoning (cheap), then shed older zoom images until we fit.
            msgs = [
                *messages[:current_turn_start],
                *strip_reasoning(messages[current_turn_start:]),
            ]
            protect_from = max(
                (i for i, m in enumerate(msgs) if m.get("role") == "assistant"),
                default=len(msgs),
            )
            need = counter.count_native_messages(msgs) - target
            msgs = self._unload_prior_images(
                msgs, self._settings.agent_image_token_estimate, need, protect_from
            )
            new_size = counter.count_native_messages(msgs)
            await self._emit_event(
                run_id=run_id,
                event_type="compaction_inflight",
                payload={
                    "kind": "unload_prior_images",
                    "before_tokens": live,
                    "after_tokens": new_size,
                    "freed_tokens": live - new_size,
                },
            )
            return new_size, (msgs, current_turn_start)

        return _compact

    def _make_persist_tool_result(self, *, thread_id: str, run_id: str):
        """Build the dispatcher's persist callback. Used for runtime_persisted tools.

        If asset_ref is provided (set by the dispatcher for creates_asset tools), it
        is resolved to an asset_id and attached to the message's asset_ids field.
        """

        async def _persist(
            *,
            tool_name: str,
            tool_call_id: str,
            content: str,
            arguments: dict,
            asset_ref: str | None = None,
        ) -> None:
            async with self._session_factory() as session:
                repo = ThreadRepository(session)
                asset_ids: list[str] = []
                # asset_ref is set by the dispatcher for creates_asset tools.
                # arguments.get("asset_ref") covers fetch_assets, which reads an
                # existing asset — we link it so replay_native can re-inject its images.
                ref_to_resolve = asset_ref or arguments.get("asset_ref")
                if ref_to_resolve:
                    asset = await repo.get_asset_by_llm_ref(
                        thread_id=thread_id, llm_ref=ref_to_resolve
                    )
                    if asset is not None:
                        asset_ids = [str(asset.id)]
                await repo.append_message(
                    thread_id=thread_id,
                    run_id=run_id,
                    role="tool_result",
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    content=content,
                    asset_ids=asset_ids,
                    metadata={"arguments": arguments},
                    token_count_estimate=TokenCounter(self._settings).count_text(content),
                )

        return _persist

    def _make_persist_assistant_message(
        self,
        *,
        thread_id: str,
        run_id: str,
        excluded_tool_names: frozenset[str] = frozenset(),
    ):
        """Build the loop's intermediate-assistant persist callback.

        Writes a role="assistant_tool_call" MessageRecord for each tool-calling
        turn so the UI can render the full agent trace. Tools in excluded_tool_names
        are stripped before writing; if none remain, the write is skipped entirely.
        (The searcher subagent call is excluded — it has its own agent_call/agent_result
        records.)
        """

        async def _persist(message: dict) -> None:
            tool_calls = [
                tc
                for tc in (message.get("tool_calls") or [])
                if tc.get("function", {}).get("name", "") not in excluded_tool_names
            ]
            if not tool_calls:
                return
            content = message.get("content") or ""
            serialized = json.dumps(tool_calls, default=str)
            # Reasoning rides metadata so it is replayed across turns (cache/continuity) but
            # stays out of the compaction summarizer. Its tokens count toward the estimate so
            # compaction triggers honestly.
            reasoning = message.get("reasoning")
            metadata: dict = {"tool_calls": tool_calls}
            if reasoning:
                metadata["reasoning"] = reasoning
            async with self._session_factory() as session:
                repo = ThreadRepository(session)
                await repo.append_message(
                    thread_id=thread_id,
                    run_id=run_id,
                    role="assistant_tool_call",
                    content=content,
                    metadata=metadata,
                    token_count_estimate=TokenCounter(self._settings).count_text(
                        content + serialized + (reasoning or "")
                    ),
                )

        return _persist

    async def _build_scope_card(self, scope_snapshot: dict) -> list[str]:
        """Render the # Media in Scope lines. For small scopes (≤10) enrich each item with its
        duration and a one-line gist from its already-persisted VideoSummary — orientation the
        orchestrator would otherwise spend a get_media_info call per item to obtain. Larger scopes
        keep the compact id/title/kind lines + the scout hint (a card would be too many tokens)."""
        media = (scope_snapshot or {}).get("media", []) or []
        if not media or len(media) > 10:
            return _scope_lines(scope_snapshot)
        async with self._session_factory() as session:
            repo = MediaRepository(session)
            lines: list[str] = []
            for m in media:
                mid = m["id"]
                item = await repo.get(mid)
                summary = await repo.get_video_summary(mid)
                dur = ""
                if item is not None and item.duration_sec:
                    total = int(item.duration_sec)
                    dur = f", {total // 3600}:{(total % 3600) // 60:02d}:{total % 60:02d}"
                line = f"- {mid} — {m.get('title', '')} ({m.get('kind', 'video')}{dur})"
                gist = (summary.global_summary or "").strip() if summary else ""
                if gist:
                    line += f" — {gist[:160]}" + ("…" if len(gist) > 160 else "")
                lines.append(line)
        return lines

    def _make_build_status_tail(
        self,
        *,
        run_id: str,
        scope_snapshot: dict,
        system_overhead: int,
    ):
        """Build the loop's ephemeral status-tail callback.

        Returns a callable that, given the current input-token estimate, produces the
        trailing message: # Media in Scope / # Available Assets / # Budget Status.
        Recomputed each API call and never stored, so the cacheable prefix stays stable.
        """
        counter = TokenCounter(self._settings)
        usable_budget = counter.usable_input_budget(system_overhead)
        # Built once per run on the first tail call (needs async DB access), then reused.
        scope_card: list[list[str] | None] = [None]

        async def _tail(used_input_tokens: int) -> dict | None:
            if scope_card[0] is None:
                scope_card[0] = await self._build_scope_card(scope_snapshot)
            scope_lines = scope_card[0]
            async with self._session_factory() as session:
                repo = ThreadRepository(session)
                run = await repo.get_run(run_id)
                if run is None:
                    return None
                manifest = await AssetStore(repo).manifest_for_run(run=run)
            manifest_lines = [_format_manifest_entry(e) for e in manifest] or ["(none)"]
            pct = int(100 * used_input_tokens / usable_budget) if usable_budget else 0
            tier, guidance = budget_tier(pct)
            budget_line = (
                f"Estimated this turn: {used_input_tokens} / {usable_budget} "
                f"tokens ({pct}%) — {tier}"
            )
            lines = [
                "# Media in Scope",
                *scope_lines,
                "",
                "# Available Assets",
                *manifest_lines,
                "",
                "# Budget Status",
                budget_line,
                guidance,
            ]
            return {"role": "user", "content": "\n".join(lines)}

        return _tail

    async def _publish_delta(self, run_id: str, text: str) -> None:
        """Publish a streaming text delta to Redis only — not persisted to DB."""
        data = json.dumps(
            {
                "run_id": str(run_id),
                "event_type": "text_delta",
                "payload": {"text": text},
            }
        )
        await self._redis.publish(f"run:{run_id}:events", data)

    async def _publish_reasoning_delta(self, run_id: str, text: str) -> None:
        """Publish a streaming reasoning (thinking) delta to Redis only — like text_delta,
        never persisted to DB. The durable reasoning trace rides the assistant MessageRecord
        metadata (see _make_persist_assistant_message); this is the live thinking panel feed."""
        data = json.dumps(
            {
                "run_id": str(run_id),
                "event_type": "reasoning_delta",
                "payload": {"text": text},
            }
        )
        await self._redis.publish(f"run:{run_id}:events", data)

    async def _emit_event(
        self,
        *,
        run_id: str,
        event_type: str,
        payload: dict,
    ) -> RunEventRecord:
        # Cancellation check. tool_call_started is the one event that fires repeatedly
        # DURING the loop (model_call_started fires only once, before the first call —
        # checking only there made cancel a no-op), so every tool execution is a cancel
        # point. RunCancelled is a BaseException precisely so it punches through the
        # dispatcher's per-tool `except Exception` trap. The flag is set by POST
        # /runs/{id}/cancel — Redis, so it works across uvicorn workers. Searcher child
        # runs are keyed by their own id and are not checked; the root-level check lands
        # as soon as control returns to the orchestrator.
        if event_type in ("model_call_started", "tool_call_started") and await self._redis.get(
            f"run:cancel:{run_id}"
        ):
            raise RunCancelled()
        async with self._session_factory() as session:
            event = await ThreadRepository(session).append_run_event(
                run_id=run_id,
                event_type=event_type,
                payload=payload,
            )
        data = _event_payload(event)
        await self._redis.publish(f"run:{run_id}:events", json.dumps(data, default=str))
        add_span_event(
            "run_event",
            {
                "run_id": str(run_id),
                "event_type": event_type,
                "sequence_number": event.sequence_number,
                "payload": payload,
            },
        )
        return event

    async def _fail_run(
        self,
        repo: ThreadRepository,
        run_id: str,
        exc: Exception,
    ) -> None:
        await repo.complete_run(run_id, status="failed", error_message=str(exc))
        try:
            await self._emit_event(
                run_id=run_id,
                event_type="run_failed",
                payload={"status": "failed", "error": str(exc)},
            )
        except Exception:
            logger.exception("Failed to emit run_failed event: run_id=%s", run_id)

    async def _cancel_run(self, repo: ThreadRepository, run_id: str) -> None:
        """Wind down a user-cancelled run: clear the flag, free the thread, notify the UI."""
        await self._redis.delete(f"run:cancel:{run_id}")
        await repo.complete_run(run_id, status="cancelled", error_message="Stopped by user.")
        try:
            await self._emit_event(
                run_id=run_id,
                event_type="run_cancelled",
                payload={"status": "cancelled"},
            )
        except Exception:
            logger.exception("Failed to emit run_cancelled event: run_id=%s", run_id)

    async def _get_owned_thread(
        self,
        repo: ThreadRepository,
        thread_id: str,
        user_id: str,
    ) -> ThreadRecord:
        thread = await repo.get_thread(thread_id)
        if thread is None or thread.user_id != user_id:
            raise AgentRuntimeError("Thread not found.")
        return thread

    async def _get_run(self, repo: ThreadRepository, run_id: str) -> AgentRunRecord:
        run = await repo.get_run(run_id)
        if run is None:
            raise AgentRuntimeError("Run not found.")
        return run

    def _model_name(self) -> str:
        return self._settings.vlm_chat_openai_compatible_model

    def _completion_budget(self) -> CompletionBudget:
        """Per-call budget shared by orchestrator and searcher: max_completion = window − input
        − reserve, with reasoning capped at the configured share of it."""
        return CompletionBudget(
            window=self._settings.agent_context_window_tokens,
            reserve=self._settings.agent_reserve_tokens,
            reasoning_ratio=self._settings.agent_reasoning_budget_ratio,
            reasoning_effort=self._settings.agent_reasoning_effort,
            max_output=self._settings.agent_max_output_tokens,
        )

    def _input_backstop(self) -> int:
        """Per-call input ceiling (prompt-size limit), distinct from the output cap
        (agent_max_output_tokens). Explicit via agent_max_input_tokens, else window − 2×reserve
        (one reserve for the answer floor, one for the safety buffer). Mid-run compaction
        (compact_inflight) fires at this line; this stays the UsageLimits hard backstop only
        when inflight compaction is disabled."""
        s = self._settings
        return s.agent_max_input_tokens or (
            s.agent_context_window_tokens - 2 * s.agent_reserve_tokens
        )

    def _compaction_target(self) -> int:
        """Inflight compaction fires here — one reserve BELOW the hard backstop — so the current
        turn's freshly-fetched images (which compaction can't shed) still have room before the
        ceiling. Without this slack, compaction triggered at the same line the backstop raises: too
        late to recover, which is how the searcher kept dying on zoom-image-heavy turns."""
        return max(1, self._input_backstop() - self._settings.agent_reserve_tokens)

    def _reject_oversized_user_message(self, message: str) -> None:
        token_count = TokenCounter(self._settings).count_text(message)
        max_tokens = self._settings.agent_max_user_message_tokens
        if token_count > max_tokens:
            raise ValueError(
                "Message is too large to send as a chat turn. "
                f"Estimated {token_count} tokens; limit is {max_tokens}. "
                "Upload or attach large source material as an asset instead."
            )


def _event_payload(event: RunEventRecord) -> dict:
    return {
        "id": str(event.id),
        "run_id": str(event.run_id),
        "sequence_number": event.sequence_number,
        "event_type": event.event_type,
        "payload": event.payload,
        "created_at": event.created_at.isoformat(),
    }
