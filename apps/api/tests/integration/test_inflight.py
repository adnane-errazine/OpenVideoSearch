"""Mid-run compaction: the loop hook (rewrite + backstop error) and the duplication guard.

The orchestrator's hardest invariant is that compacting mid-run never duplicates the current
turn — its rows live in memory AND are persisted, so the rebuild must exclude the whole current
run. compact_prior_turns is the DB half of that: it must only ever compact prior-run rows.
"""

import pytest
from api.db.repositories.thread import ThreadRepository
from api.services.agent.compaction import CompactionService
from api.services.agent.runtime import Agent, InputTokensLimitExceeded, UsageLimits
from openvideosearch_core.config import Settings

from .scripted import ScriptedLLMClient, ScriptedResponse, make_deps
from .test_compaction_native import _tool_turn


def _agent(script) -> Agent:
    return Agent(ScriptedLLMClient(script), output_type=str, instructions="SYS")


@pytest.fixture
def usage_limits():
    return UsageLimits(request_limit=10, tool_calls_limit=10)


class TestInflightHookInLoop:
    async def test_rewrite_replaces_the_message_list(self, usage_limits):
        compacted = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "COMPACTED"}]

        async def _compact(messages, current_turn_start):
            return 100, (compacted, 1)

        deps = make_deps()
        deps.compact_inflight = _compact
        agent = _agent([ScriptedResponse(content="done")])
        client: ScriptedLLMClient = agent._client  # type: ignore[assignment]
        out = await agent.run("ORIGINAL", deps=deps, usage_limits=usage_limits)
        assert out.output == "done"
        payload = client.captured[0]
        assert any("COMPACTED" in str(m.get("content")) for m in payload)
        assert not any("ORIGINAL" in str(m.get("content")) for m in payload)

    async def test_backstop_errors_when_compaction_cant_fit(self):
        # Compaction ran but the rewrite is still over the ceiling — the loop adopts that size
        # and the per-call input backstop errors out. No separate exhaustion path.
        big = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "BIG"}]

        async def _compact(messages, current_turn_start):
            return 999_999, (big, 1)  # compacted, but still way over the ceiling

        deps = make_deps()
        deps.compact_inflight = _compact
        agent = _agent([ScriptedResponse(content="never reached")])
        client: ScriptedLLMClient = agent._client  # type: ignore[assignment]
        limits = UsageLimits(request_limit=10, tool_calls_limit=10, input_tokens_limit=4000)
        # No doomed model call: the backstop raises before the request, so nothing was captured.
        with pytest.raises(InputTokensLimitExceeded):
            await agent.run("Q", deps=deps, usage_limits=limits)
        assert client.captured == []


class TestCompactPriorTurns:
    @pytest.fixture(autouse=True)
    def _stub_summary(self, monkeypatch):
        async def _fake(self, **kwargs):
            return "STUB"

        monkeypatch.setattr(CompactionService, "_summarize", _fake)

    async def test_excludes_the_current_run(self, db_session):
        """The duplication guard: only prior-run rows get compacted; every current-run row
        survives post-cursor (it lives in the in-memory current turn)."""
        repo = ThreadRepository(db_session)
        thread = await repo.create_thread(user_id="u", title="T")
        prior = await repo.create_run(
            thread_id=thread.id, agent_role="orchestrator", scope_snapshot={}
        )
        cur = await repo.create_run(
            thread_id=thread.id, agent_role="orchestrator", scope_snapshot={}
        )

        async def _seed(run_id: str, label: str, n_turns: int, tok: int) -> None:
            await repo.append_message(
                thread_id=thread.id,
                run_id=run_id,
                role="user",
                content=f"{label} Q",
                token_count_estimate=tok,
            )
            for i in range(n_turns):
                for m in _tool_turn(0, run_id, f"{label}{i}"):
                    await repo.append_message(
                        thread_id=thread.id,
                        run_id=run_id,
                        role=m.role,
                        content=m.content,
                        tool_call_id=m.tool_call_id,
                        metadata=m.record_metadata,
                        token_count_estimate=tok,
                    )

        # Prior is heavy (7 × 500 = 3500 tok), current light — the token-based shed must reclaim
        # the prior to get under the target while leaving every current-run row verbatim.
        await _seed(prior.id, "P", 3, tok=500)  # 1 user + 6 tool rows = 7 prior rows
        await _seed(cur.id, "C", 1, tok=10)  # 1 user + 2 tool rows = 3 current rows (protected)

        # Small window → target = 0.6 × (8000 − 2×2000) = 2400; prior (3500) exceeds it → it sheds.
        settings = Settings(
            agent_context_window_tokens=8000,
            agent_reserve_tokens=2000,
            agent_compaction_keep_recent_messages=2,
        )
        summary = await CompactionService(repo, settings).compact_prior_turns(
            thread=thread, run=cur
        )
        assert summary == "STUB"

        refreshed = await repo.get_thread(thread.id)
        assert refreshed.compaction_cursor_message_id is not None
        post = await repo.list_messages_after_cursor(
            thread_id=thread.id, cursor_message_id=refreshed.compaction_cursor_message_id
        )
        # All 3 current-run rows are still post-cursor — none were compacted.
        assert len([r for r in post if r.run_id == cur.id]) == 3
