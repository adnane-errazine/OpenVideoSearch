"""ThreadRepository — persistence for the asset-native agent runtime."""

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, func, update
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from ..models import (
    AgentRunRecord,
    AssetRecord,
    MessageRecord,
    RunEventRecord,
    ThreadRecord,
)


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


# Sentinel: "caller did not pass corpus_collection_id" vs "caller passed None to clear it".
_UNSET: Any = object()


class ThreadRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    # ── Threads ──────────────────────────────────────────────────────────────

    async def create_thread(
        self,
        *,
        user_id: str,
        title: str = "",
        corpus_mode: str = "library",
        corpus_media_ids: list[str] | None = None,
        corpus_collection_id: str | None = None,
        corpus_collection_ids: list[str] | None = None,
    ) -> ThreadRecord:
        thread = ThreadRecord(
            title=title,
            user_id=user_id,
            corpus_mode=corpus_mode,
            corpus_media_ids=corpus_media_ids or [],
            corpus_collection_id=corpus_collection_id,
            corpus_collection_ids=corpus_collection_ids or [],
        )
        return await self._save(thread)

    async def get_thread(self, thread_id: str) -> ThreadRecord | None:
        return await self._s.get(ThreadRecord, thread_id)

    async def list_threads(self, *, user_id: str) -> list[tuple[ThreadRecord, int]]:
        from sqlalchemy import select as sa_select

        count_sub = (
            sa_select(func.count(MessageRecord.id))
            .where(MessageRecord.thread_id == ThreadRecord.id)
            .where(MessageRecord.role.in_(["user", "assistant"]))
            .correlate(ThreadRecord)
            .scalar_subquery()
        )
        stmt = (
            sa_select(ThreadRecord, count_sub.label("message_count"))
            .where(ThreadRecord.user_id == user_id)
            .order_by(ThreadRecord.updated_at.desc())
        )
        result = await self._s.execute(stmt)
        return [(row[0], row[1]) for row in result.all()]

    async def update_thread(
        self,
        thread_id: str,
        *,
        title: str | None = None,
        corpus_mode: str | None = None,
        corpus_media_ids: list[str] | None = None,
        corpus_collection_id: str | None = _UNSET,
        corpus_collection_ids: list[str] | None = None,
    ) -> ThreadRecord | None:
        thread = await self.get_thread(thread_id)
        if thread is None:
            return None
        if title is not None:
            thread.title = title
        if corpus_mode is not None:
            thread.corpus_mode = corpus_mode
        if corpus_media_ids is not None:
            thread.corpus_media_ids = corpus_media_ids
        if corpus_collection_id is not _UNSET:
            thread.corpus_collection_id = corpus_collection_id  # type: ignore[assignment]
        if corpus_collection_ids is not None:
            thread.corpus_collection_ids = corpus_collection_ids
        thread.updated_at = _now()
        self._s.add(thread)
        await self._s.commit()
        await self._s.refresh(thread)
        return thread

    async def delete_thread(self, thread_id: str) -> None:
        runs = await self.list_runs_for_thread(thread_id)
        run_ids = [run.id for run in runs]
        asset_ids = await self._asset_ids_for_thread(thread_id)
        if run_ids:
            await self._s.execute(delete(RunEventRecord).where(RunEventRecord.run_id.in_(run_ids)))
            await self._s.execute(delete(MessageRecord).where(MessageRecord.run_id.in_(run_ids)))
        if asset_ids:
            await self._s.execute(delete(AssetRecord).where(AssetRecord.id.in_(asset_ids)))
        if run_ids:
            # agent_run self-references via parent_run_id and no relationship is mapped,
            # so ORM-object deletes flush in arbitrary order and can remove a parent
            # before its searcher children (FK violation). Two explicit statements pin
            # the order: children first, then roots.
            await self._s.execute(
                delete(AgentRunRecord).where(
                    AgentRunRecord.id.in_(run_ids),
                    AgentRunRecord.parent_run_id.is_not(None),
                )
            )
            await self._s.execute(delete(AgentRunRecord).where(AgentRunRecord.id.in_(run_ids)))
        await self._s.execute(delete(ThreadRecord).where(ThreadRecord.id == thread_id))
        await self._s.commit()

    # ── Runs ─────────────────────────────────────────────────────────────────

    async def create_run(
        self,
        *,
        thread_id: str,
        agent_role: str,
        scope_snapshot: dict[str, Any],
        parent_run_id: str | None = None,
    ) -> AgentRunRecord:
        run = AgentRunRecord(
            thread_id=thread_id,
            parent_run_id=parent_run_id,
            agent_role=agent_role,
            status="running",
            scope_snapshot=scope_snapshot,
            started_at=_now(),
        )
        self._s.add(run)
        await self._s.flush()

        if parent_run_id is None:
            thread = await self.get_thread(thread_id)
            if thread is not None:
                thread.status = "busy"
                thread.active_run_id = run.id
                thread.busy_since = run.started_at
                thread.updated_at = _now()
                self._s.add(thread)

        await self._s.commit()
        await self._s.refresh(run)
        return run

    async def get_run(self, run_id: str) -> AgentRunRecord | None:
        return await self._s.get(AgentRunRecord, run_id)

    async def list_runs_for_thread(self, thread_id: str) -> list[AgentRunRecord]:
        stmt = select(AgentRunRecord).where(AgentRunRecord.thread_id == thread_id)
        result = await self._s.exec(stmt.order_by(AgentRunRecord.created_at.desc()))
        return list(result.all())

    async def complete_run(
        self,
        run_id: str,
        *,
        status: str = "completed",
        error_message: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> AgentRunRecord | None:
        run = await self.get_run(run_id)
        if run is None:
            return None
        run.status = status
        run.error_message = error_message
        run.input_tokens = input_tokens
        run.output_tokens = output_tokens
        run.completed_at = _now()
        self._s.add(run)

        thread = await self.get_thread(run.thread_id)
        if thread is not None:
            if input_tokens is not None:
                thread.total_input_tokens += input_tokens
            if output_tokens is not None:
                thread.total_output_tokens += output_tokens
            if run.parent_run_id is None and thread.active_run_id == run.id:
                thread.status = "idle"
                thread.active_run_id = None
                thread.busy_since = None
            thread.updated_at = _now()
            self._s.add(thread)

        await self._s.commit()
        await self._s.refresh(run)
        return run

    async def mark_stale_runs_interrupted(self, *, older_than_minutes: int) -> int:
        cutoff = _now() - timedelta(minutes=older_than_minutes)
        stmt = select(AgentRunRecord).where(
            AgentRunRecord.status == "running",
            AgentRunRecord.started_at < cutoff,
        )
        result = await self._s.exec(stmt)
        runs = list(result.all())
        if not runs:
            return 0

        run_ids = [run.id for run in runs]
        for run in runs:
            run.status = "interrupted"
            run.error_message = "Interrupted by server restart or stale run recovery."
            run.completed_at = _now()
            self._s.add(run)

        threads_result = await self._s.exec(
            select(ThreadRecord).where(ThreadRecord.active_run_id.in_(run_ids))
        )
        for thread in threads_result.all():
            thread.status = "idle"
            thread.active_run_id = None
            thread.busy_since = None
            thread.updated_at = _now()
            self._s.add(thread)

        await self._s.commit()
        return len(runs)

    # ── Messages ─────────────────────────────────────────────────────────────

    async def append_message(
        self,
        *,
        thread_id: str,
        run_id: str,
        role: str,
        content: str | None = None,
        content_parts: list[Any] | None = None,
        asset_ids: list[str] | None = None,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        child_run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        token_count_estimate: int | None = None,
    ) -> MessageRecord:
        next_sequence = await self._next_message_sequence(thread_id)
        message = MessageRecord(
            thread_id=thread_id,
            run_id=run_id,
            sequence_number=next_sequence,
            role=role,
            content=content,
            content_parts=content_parts or [],
            asset_ids=asset_ids or [],
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            child_run_id=child_run_id,
            record_metadata=metadata or {},
            token_count_estimate=token_count_estimate,
        )
        self._s.add(message)
        thread = await self.get_thread(thread_id)
        if thread is not None:
            thread.updated_at = _now()
            self._s.add(thread)
        await self._s.commit()
        await self._s.refresh(message)
        return message

    async def list_messages_after_cursor(
        self,
        *,
        thread_id: str,
        cursor_message_id: str | None = None,
    ) -> list[MessageRecord]:
        min_sequence = -1
        if cursor_message_id is not None:
            cursor = await self._s.get(MessageRecord, cursor_message_id)
            if cursor is not None:
                min_sequence = cursor.sequence_number
        stmt = (
            select(MessageRecord)
            .where(
                MessageRecord.thread_id == thread_id,
                MessageRecord.sequence_number > min_sequence,
            )
            .order_by(MessageRecord.sequence_number)
        )
        result = await self._s.exec(stmt)
        return list(result.all())

    async def update_thread_compaction(
        self,
        *,
        thread_id: str,
        summary_content: str,
        cursor_message_id: str,
    ) -> ThreadRecord | None:
        thread = await self.get_thread(thread_id)
        if thread is None:
            return None
        thread.summary_content = summary_content
        thread.compaction_cursor_message_id = cursor_message_id
        thread.summary_updated_at = _now()
        thread.updated_at = _now()
        return await self._save(thread)

    # ── Assets ───────────────────────────────────────────────────────────────

    async def create_asset(
        self,
        *,
        thread_id: str,
        kind: str,
        produced_by_run_id: str | None = None,
        visibility: str = "thread",
        title: str = "",
        content_parts: list[Any] | None = None,
        content_text: str | None = None,
        content_uri: str | None = None,
        metadata: dict[str, Any] | None = None,
        status: str = "available",
    ) -> AssetRecord:
        llm_ref = await self._next_asset_llm_ref(thread_id)
        asset = AssetRecord(
            thread_id=thread_id,
            llm_ref=llm_ref,
            produced_by_run_id=produced_by_run_id,
            visibility=visibility,
            kind=kind,
            title=title,
            content_parts=content_parts or [],
            content_text=content_text,
            content_uri=content_uri,
            record_metadata=metadata or {},
            status=status,
        )
        return await self._save(asset)

    async def get_asset(self, asset_id: str) -> AssetRecord | None:
        return await self._s.get(AssetRecord, asset_id)

    async def get_asset_by_llm_ref(
        self,
        *,
        thread_id: str,
        llm_ref: str,
    ) -> AssetRecord | None:
        stmt = select(AssetRecord).where(
            AssetRecord.thread_id == thread_id,
            AssetRecord.llm_ref == llm_ref,
        )
        result = await self._s.exec(stmt)
        return result.first()

    async def list_assets_by_ids(self, asset_ids: list[str]) -> list[AssetRecord]:
        if not asset_ids:
            return []
        result = await self._s.exec(select(AssetRecord).where(AssetRecord.id.in_(asset_ids)))
        return list(result.all())

    async def list_thread_assets(self, *, thread_id: str) -> list[AssetRecord]:
        stmt = select(AssetRecord).where(
            AssetRecord.thread_id == thread_id,
            AssetRecord.status == "available",
            AssetRecord.visibility == "thread",
        )
        result = await self._s.exec(stmt.order_by(AssetRecord.created_at.desc()))
        return list(result.all())

    async def make_assets_thread_visible(self, asset_ids: list[str]) -> list[AssetRecord]:
        if not asset_ids:
            return []
        result = await self._s.exec(select(AssetRecord).where(AssetRecord.id.in_(asset_ids)))
        assets = list(result.all())
        now = _now()
        for asset in assets:
            asset.visibility = "thread"
            asset.updated_at = now
            self._s.add(asset)
        await self._s.commit()
        return assets

    async def compact_message(
        self,
        message_id: str,
        *,
        asset_id: str,
        preview: str,
    ) -> MessageRecord | None:
        message = await self._s.get(MessageRecord, message_id)
        if message is None:
            return None
        message.compacted_to_asset_id = asset_id
        message.compaction_preview = preview
        return await self._save(message)

    async def compact_user_attachment(
        self,
        message_id: str,
        *,
        asset_id_str: str,
        preview: str,
    ) -> MessageRecord | None:
        message = await self._s.get(MessageRecord, message_id)
        if message is None:
            return None
        previews = dict(message.compacted_asset_previews or {})
        previews[asset_id_str] = preview
        message.compacted_asset_previews = previews
        return await self._save(message)

    async def find_tool_result_for_asset(
        self,
        *,
        thread_id: str,
        asset_id: str,
    ) -> MessageRecord | None:
        stmt = select(MessageRecord).where(
            MessageRecord.thread_id == thread_id,
            MessageRecord.role == "tool_result",
        )
        result = await self._s.exec(stmt)
        for message in result.all():
            if asset_id in (message.asset_ids or []):
                return message
        return None

    async def find_user_message_for_asset(
        self,
        *,
        thread_id: str,
        asset_id: str,
    ) -> MessageRecord | None:
        stmt = select(MessageRecord).where(
            MessageRecord.thread_id == thread_id,
            MessageRecord.role == "user",
        )
        result = await self._s.exec(stmt)
        for message in result.all():
            if asset_id in (message.asset_ids or []):
                return message
        return None

    async def list_compacted_asset_ids(self, thread_id: str) -> set[str]:
        stmt = select(MessageRecord).where(
            MessageRecord.thread_id == thread_id,
            MessageRecord.role.in_(["tool_result", "user"]),
        )
        result = await self._s.exec(stmt)
        compacted: set[str] = set()
        for msg in result.all():
            if msg.role == "tool_result" and msg.compacted_to_asset_id is not None:
                compacted.add(msg.compacted_to_asset_id)
            elif msg.role == "user":
                for asset_id_str in msg.compacted_asset_previews or {}:
                    compacted.add(asset_id_str)
        return compacted

    async def list_inline_asset_ids(
        self,
        thread_id: str,
        *,
        cursor_message_id: str | None = None,
    ) -> set[str]:
        """Asset IDs currently rendered inline — not compacted — in the active window."""
        after_sequence = -1
        if cursor_message_id is not None:
            cursor = await self._s.get(MessageRecord, cursor_message_id)
            if cursor is not None:
                after_sequence = cursor.sequence_number
        stmt = select(MessageRecord).where(
            MessageRecord.thread_id == thread_id,
            MessageRecord.role.in_(["tool_result", "user"]),
            MessageRecord.sequence_number > after_sequence,
        )
        result = await self._s.exec(stmt)
        inline: set[str] = set()
        for msg in result.all():
            if msg.role == "tool_result" and msg.compacted_to_asset_id is None:
                for asset_id in msg.asset_ids or []:
                    inline.add(str(asset_id))
            elif msg.role == "user":
                compacted = msg.compacted_asset_previews or {}
                for asset_id in msg.asset_ids or []:
                    if str(asset_id) not in compacted:
                        inline.add(str(asset_id))
        return inline

    # ── Events ───────────────────────────────────────────────────────────────

    async def append_run_event(
        self,
        *,
        run_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> RunEventRecord:
        event = RunEventRecord(
            run_id=run_id,
            sequence_number=await self._next_run_event_sequence(run_id),
            event_type=event_type,
            payload=payload or {},
        )
        return await self._save(event)

    async def list_run_events_after(
        self,
        *,
        run_id: str,
        after_sequence: int = 0,
    ) -> list[RunEventRecord]:
        stmt = (
            select(RunEventRecord)
            .where(
                RunEventRecord.run_id == run_id,
                RunEventRecord.sequence_number > after_sequence,
            )
            .order_by(RunEventRecord.sequence_number)
        )
        result = await self._s.exec(stmt)
        return list(result.all())

    # ── Internals ────────────────────────────────────────────────────────────

    async def _save(self, record):
        self._s.add(record)
        await self._s.commit()
        await self._s.refresh(record)
        return record

    async def _next_message_sequence(self, thread_id: str) -> int:
        # Lock the parent thread row first so concurrent append_message calls for the same
        # thread serialize their `MAX(sequence_number)+1` read. The agent loop dispatches tool
        # calls in parallel and each persists its tool_result in a separate session, which would
        # otherwise race two inserts to the same number (there is no unique constraint to catch
        # it). `FOR UPDATE` is a real row lock on Postgres and a no-op on SQLite (which serializes
        # writes globally anyway); the lock is held until this session commits.
        await self._s.exec(
            select(ThreadRecord.id).where(ThreadRecord.id == thread_id).with_for_update()
        )
        result = await self._s.exec(
            select(func.max(MessageRecord.sequence_number)).where(
                MessageRecord.thread_id == thread_id
            )
        )
        current = result.first()
        return int(current or 0) + 1

    async def _next_run_event_sequence(self, run_id: str) -> int:
        # Same race as messages: parallel tool dispatch emits run events concurrently from
        # separate sessions. Lock the parent run row to serialize the MAX+1 read.
        await self._s.exec(
            select(AgentRunRecord.id).where(AgentRunRecord.id == run_id).with_for_update()
        )
        result = await self._s.exec(
            select(func.max(RunEventRecord.sequence_number)).where(RunEventRecord.run_id == run_id)
        )
        current = result.first()
        return int(current or 0) + 1

    async def _asset_ids_for_thread(self, thread_id: str) -> list[str]:
        result = await self._s.exec(
            select(AssetRecord.id).where(AssetRecord.thread_id == thread_id)
        )
        return list(result.all())

    async def _next_asset_llm_ref(self, thread_id: str) -> str:
        stmt = (
            update(ThreadRecord)
            .where(ThreadRecord.id == thread_id)
            .values(asset_counter=ThreadRecord.asset_counter + 1)
            .returning(ThreadRecord.asset_counter)
        )
        result = await self._s.execute(stmt)
        await self._s.commit()
        counter = result.scalar_one()
        return f"asset_{counter}"
