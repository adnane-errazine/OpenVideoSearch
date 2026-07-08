"""Run inspection and SSE event streaming endpoints."""

import json

from fastapi import APIRouter, Depends, HTTPException, Request
from sse_starlette.sse import EventSourceResponse

from ..db.models import AgentRunRecord, RunEventRecord
from ..db.repositories.thread import ThreadRepository
from ..deps import get_current_user_id, get_thread_repo

router = APIRouter()

TERMINAL_EVENTS = {"run_completed", "run_failed", "run_cancelled", "run_interrupted"}


@router.get("/{run_id}")
async def get_run(
    run_id: str,
    thread_repo: ThreadRepository = Depends(get_thread_repo),
    user_id: str = Depends(get_current_user_id),
):
    run, thread_user_id = await _owned_run(thread_repo, run_id, user_id)
    return _run_payload(run, user_id=thread_user_id)


@router.post("/{run_id}/cancel", status_code=202)
async def cancel_run(
    run_id: str,
    request: Request,
    thread_repo: ThreadRepository = Depends(get_thread_repo),
    user_id: str = Depends(get_current_user_id),
):
    """Request cancellation of a running agent run.

    Sets a Redis flag the executor checks at its next model-call boundary (works across
    uvicorn workers — the run may live in another process, so no task handle is used).
    The run winds down as `cancelled`, frees its thread, and emits run_cancelled.
    """
    run, _ = await _owned_run(thread_repo, run_id, user_id)
    if run.status != "running":
        raise HTTPException(status_code=409, detail="Run is not running.")
    await request.app.state.redis.set(f"run:cancel:{run_id}", "1", ex=3600)
    return {"run_id": run_id, "status": "cancelling"}


@router.get("/{run_id}/events/list")
async def list_run_events(
    run_id: str,
    after_sequence: int = 0,
    thread_repo: ThreadRepository = Depends(get_thread_repo),
    user_id: str = Depends(get_current_user_id),
):
    await _owned_run(thread_repo, run_id, user_id)
    events = await thread_repo.list_run_events_after(
        run_id=run_id,
        after_sequence=after_sequence,
    )
    return [_event_payload(event) for event in events]


@router.get("/{run_id}/events")
async def stream_run_events(
    run_id: str,
    request: Request,
    after_sequence: int = 0,
    user_id: str = Depends(get_current_user_id),
) -> EventSourceResponse:
    async with request.app.state.session_factory() as session:
        repo = ThreadRepository(session)
        await _owned_run(repo, run_id, user_id)

    redis_client = request.app.state.redis
    session_factory = request.app.state.session_factory

    async def event_generator():
        last_sequence = after_sequence
        pubsub = redis_client.pubsub()
        channel = f"run:{run_id}:events"
        await pubsub.subscribe(channel)
        try:
            async with session_factory() as session:
                repo = ThreadRepository(session)
                events = await repo.list_run_events_after(
                    run_id=run_id,
                    after_sequence=after_sequence,
                )
            for event in events:
                payload = _event_payload(event)
                last_sequence = max(last_sequence, event.sequence_number)
                yield {
                    "id": str(event.sequence_number),
                    "event": event.event_type,
                    "data": json.dumps(payload, default=str),
                }
                if event.event_type in TERMINAL_EVENTS:
                    return

            async for message in pubsub.listen():
                if await request.is_disconnected():
                    break
                if message.get("type") != "message":
                    continue
                data = message["data"]
                if isinstance(data, bytes):
                    data = data.decode()
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError:
                    continue
                event_type = str(payload.get("event_type") or "message")
                sequence = int(payload.get("sequence_number") or 0)
                # text_delta is ephemeral (no sequence number, not in DB) — always forward
                if event_type != "text_delta":
                    if sequence <= last_sequence:
                        continue
                    last_sequence = sequence
                yield {
                    "id": str(sequence),
                    "event": event_type,
                    "data": json.dumps(payload, default=str),
                }
                if event_type in TERMINAL_EVENTS:
                    break
        finally:
            await pubsub.unsubscribe(channel)

    return EventSourceResponse(event_generator())


async def _owned_run(
    thread_repo: ThreadRepository,
    run_id: str,
    user_id: str,
) -> tuple[AgentRunRecord, str | None]:
    """Return (run, thread.user_id). Raises 404 if not found or not owned by caller."""
    run = await thread_repo.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    thread = await thread_repo.get_thread(run.thread_id)
    if thread is None or thread.user_id != user_id:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run, thread.user_id


def _run_payload(run: AgentRunRecord, user_id: str | None = None) -> dict:
    return {
        "id": str(run.id),
        "thread_id": str(run.thread_id),
        "parent_run_id": str(run.parent_run_id) if run.parent_run_id else None,
        "agent_role": run.agent_role,
        "status": run.status,
        "scope_snapshot": run.scope_snapshot,
        "local_state": run.local_state,
        "input_tokens": run.input_tokens,
        "output_tokens": run.output_tokens,
        "error_message": run.error_message,
        # user_id / tenant_id: owner of the parent thread — present for multi-tenant audit.
        "user_id": user_id,
        "created_at": run.created_at,
        "started_at": run.started_at,
        "completed_at": run.completed_at,
    }


def _event_payload(event: RunEventRecord) -> dict:
    return {
        "id": str(event.id),
        "run_id": str(event.run_id),
        "sequence_number": event.sequence_number,
        "event_type": event.event_type,
        "payload": event.payload,
        "created_at": event.created_at.isoformat(),
    }
