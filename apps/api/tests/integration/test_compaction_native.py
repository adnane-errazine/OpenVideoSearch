"""Scenario E — native thread-compaction: pair-boundary snap + replay-safety.

Compaction summarizes the oldest span and advances the cursor so future replays start
after it. The danger in a native world: if the cursor splits a tool_use from its
tool_result, replay orphans the pair and the API rejects the request. These tests assert
the snap keeps the boundary on a turn boundary, and that replaying the post-cursor rows is
always valid. The LLM summarization itself is stubbed — we verify the *mechanism*, which is
the deterministic part; the summary's prose quality is a full-stack concern.
"""

import pytest
from api.db.models import MessageRecord
from api.db.repositories.thread import ThreadRepository
from api.services.agent.compaction import CompactionService
from api.services.agent.context_builder import replay_native
from openvideosearch_core.config import Settings

from .scripted import assert_valid_pairing


def _tool_turn(seq: int, run_id: str, call_id: str) -> list[MessageRecord]:
    """An assistant tool-call turn + its tool result (a pair that must never be split)."""
    return [
        MessageRecord(
            thread_id="t",
            run_id=run_id,
            sequence_number=seq,
            role="assistant_tool_call",
            content="",
            record_metadata={
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "get_media_info", "arguments": "{}"},
                    }
                ]
            },
            token_count_estimate=5000,
        ),
        MessageRecord(
            thread_id="t",
            run_id=run_id,
            sequence_number=seq + 1,
            role="tool_result",
            tool_call_id=call_id,
            content="body " * 200,
            token_count_estimate=5000,
        ),
    ]


@pytest.fixture
def compaction_settings() -> Settings:
    # Tuned so compaction triggers on a small synthetic thread: the input ceiling is
    # window − 2×reserve = 20000 − 4000 = 16000, below the ~30K of seeded tool turns.
    return Settings(
        agent_context_window_tokens=20_000,
        agent_reserve_tokens=2_000,
        agent_compaction_min_messages=2,
        agent_compaction_keep_recent_messages=2,
        agent_compaction_summary_ratio=0.2,
    )


class TestSnapToTurnBoundary:
    def test_snaps_past_orphan_tool_results(self):
        window = [
            MessageRecord(thread_id="t", run_id="r", sequence_number=1, role="assistant_tool_call"),
            MessageRecord(thread_id="t", run_id="r", sequence_number=2, role="tool_result"),
            MessageRecord(thread_id="t", run_id="r", sequence_number=3, role="tool_result"),
            MessageRecord(thread_id="t", run_id="r", sequence_number=4, role="user"),
        ]
        # Raw split at index 1 would keep tool_results whose assistant is compacted.
        snapped = CompactionService._snap_to_turn_boundary(window, 1)
        assert window[snapped].role == "user"  # snapped forward to the next turn start

    def test_no_snap_needed_on_clean_boundary(self):
        window = [
            MessageRecord(thread_id="t", run_id="r", sequence_number=1, role="assistant"),
            MessageRecord(thread_id="t", run_id="r", sequence_number=2, role="user"),
        ]
        assert CompactionService._snap_to_turn_boundary(window, 1) == 1

    def test_agent_result_is_treated_as_pair_continuation(self):
        window = [
            MessageRecord(thread_id="t", run_id="r", sequence_number=1, role="agent_call"),
            MessageRecord(thread_id="t", run_id="r", sequence_number=2, role="agent_result"),
            MessageRecord(thread_id="t", run_id="r", sequence_number=3, role="assistant"),
        ]
        snapped = CompactionService._snap_to_turn_boundary(window, 1)
        assert window[snapped].role == "assistant"


class TestMaybeCompact:
    @pytest.fixture(autouse=True)
    def _stub_summary(self, monkeypatch):
        async def _fake_summarize(self, **kwargs):
            return "STUB SUMMARY"

        monkeypatch.setattr(CompactionService, "_summarize", _fake_summarize)

    async def _seed(self, db_session):
        repo = ThreadRepository(db_session)
        thread = await repo.create_thread(user_id="u", title="T")
        run = await repo.create_run(
            thread_id=thread.id, agent_role="orchestrator", scope_snapshot={}
        )
        # user, [tool pair], [tool pair], user, [tool pair] — enough to exceed thresholds.
        seq = 1
        await repo.append_message(
            thread_id=thread.id, run_id=run.id, role="user", content="Q1", token_count_estimate=10
        )
        seq += 1
        for call_id in ("call_1", "call_2", "call_3"):
            for m in _tool_turn(seq, run.id, call_id):
                await repo.append_message(
                    thread_id=thread.id,
                    run_id=run.id,
                    role=m.role,
                    content=m.content,
                    tool_call_id=m.tool_call_id,
                    metadata=m.record_metadata,
                    token_count_estimate=m.token_count_estimate,
                )
            seq += 2
        return repo, thread, run

    async def test_compaction_triggers_and_sets_cursor(self, db_session, compaction_settings):
        repo, thread, run = await self._seed(db_session)
        result = await CompactionService(repo, compaction_settings).maybe_compact(
            thread=thread, run=run
        )
        assert result["compacted"] is True
        refreshed = await repo.get_thread(thread.id)
        assert refreshed.compaction_cursor_message_id == result["cursor_message_id"]
        assert refreshed.summary_content == "STUB SUMMARY"

    async def test_post_cursor_replay_has_no_orphans(self, db_session, compaction_settings):
        repo, thread, run = await self._seed(db_session)
        await CompactionService(repo, compaction_settings).maybe_compact(thread=thread, run=run)
        refreshed = await repo.get_thread(thread.id)

        # Replay exactly what the next run would assemble: rows after the cursor.
        post_cursor = await repo.list_messages_after_cursor(
            thread_id=thread.id, cursor_message_id=refreshed.compaction_cursor_message_id
        )
        native = replay_native(post_cursor)
        assert_valid_pairing(native)

        # And the kept region starts at a turn boundary (not an orphaned tool result).
        assert post_cursor[0].role not in {"tool_result", "agent_result"}
