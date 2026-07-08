"""Thread deletion with searcher child runs — agent_run self-references via
parent_run_id, so children must be deleted before their parent. Seen live as a 500
on DELETE /threads once a run had delegated to a searcher (child rows present)."""

import pytest
from api.db.repositories.thread import ThreadRepository
from sqlalchemy import text


@pytest.fixture
async def thread_repo(db_session):
    # SQLite defaults FKs off; enable so the parent/child delete order is enforced
    # the way Postgres enforces it in production.
    await db_session.execute(text("PRAGMA foreign_keys=ON"))
    return ThreadRepository(db_session)


class TestDeleteThreadWithChildRuns:
    async def test_delete_thread_with_searcher_children(self, thread_repo):
        thread = await thread_repo.create_thread(user_id="u1", title="t")
        parent = await thread_repo.create_run(
            thread_id=thread.id, agent_role="orchestrator", scope_snapshot={}
        )
        child = await thread_repo.create_run(
            thread_id=thread.id,
            agent_role="searcher",
            scope_snapshot={},
            parent_run_id=parent.id,
        )
        await thread_repo.delete_thread(thread.id)
        assert await thread_repo.get_thread(thread.id) is None
        assert await thread_repo.get_run(parent.id) is None
        assert await thread_repo.get_run(child.id) is None
