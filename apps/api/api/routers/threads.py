"""Thread, message, asset, and run-start endpoints for the agent runtime."""

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field

from ..db.models import AgentRunRecord, AssetRecord, MessageRecord, ThreadRecord
from ..db.repositories.thread import ThreadRepository
from ..deps import get_current_user_id, get_thread_repo
from ..services.agent import AgentExecutor, AgentRuntimeError
from ..services.agent.asset_content import asset_image_parts, decode_image_part

router = APIRouter()
logger = logging.getLogger(__name__)


class CreateThreadBody(BaseModel):
    title: str = ""
    corpus_mode: str = Field(default="library", pattern="^(library|selected_media|collection)$")
    corpus_media_ids: list[str] = Field(default_factory=list)
    corpus_collection_id: str | None = None
    corpus_collection_ids: list[str] = Field(default_factory=list)


class UpdateThreadBody(BaseModel):
    title: str | None = None
    corpus_mode: str | None = Field(default=None, pattern="^(library|selected_media|collection)$")
    corpus_media_ids: list[str] | None = None
    corpus_collection_id: str | None = None
    corpus_collection_ids: list[str] | None = None


class CreateAssetBody(BaseModel):
    kind: str
    title: str = ""
    content_text: str | None = None
    content_parts: list[Any] = Field(default_factory=list)
    content_uri: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CreateRunBody(BaseModel):
    message: str
    asset_ids: list[str] = Field(default_factory=list)


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_thread(
    body: CreateThreadBody,
    thread_repo: ThreadRepository = Depends(get_thread_repo),
    user_id: str = Depends(get_current_user_id),
):
    thread = await thread_repo.create_thread(
        user_id=user_id,
        title=body.title.strip(),
        corpus_mode=body.corpus_mode,
        corpus_media_ids=body.corpus_media_ids,
        corpus_collection_id=body.corpus_collection_id,
        corpus_collection_ids=body.corpus_collection_ids,
    )
    return _thread_payload(thread)


@router.get("")
async def list_threads(
    thread_repo: ThreadRepository = Depends(get_thread_repo),
    user_id: str = Depends(get_current_user_id),
):
    rows = await thread_repo.list_threads(user_id=user_id)
    return [_thread_payload(thread, message_count=count) for thread, count in rows]


@router.get("/{thread_id}")
async def get_thread(
    thread_id: str,
    thread_repo: ThreadRepository = Depends(get_thread_repo),
    user_id: str = Depends(get_current_user_id),
):
    thread = await _owned_thread(thread_repo, thread_id, user_id)
    return _thread_payload(thread)


@router.patch("/{thread_id}")
async def update_thread(
    thread_id: str,
    body: UpdateThreadBody,
    thread_repo: ThreadRepository = Depends(get_thread_repo),
    user_id: str = Depends(get_current_user_id),
):
    await _owned_thread(thread_repo, thread_id, user_id)
    thread = await thread_repo.update_thread(
        thread_id,
        title=body.title.strip() if body.title is not None else None,
        corpus_mode=body.corpus_mode,
        corpus_media_ids=body.corpus_media_ids,
        corpus_collection_id=body.corpus_collection_id,
        corpus_collection_ids=body.corpus_collection_ids,
    )
    return _thread_payload(thread)


@router.delete("/{thread_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_thread(
    thread_id: str,
    thread_repo: ThreadRepository = Depends(get_thread_repo),
    user_id: str = Depends(get_current_user_id),
):
    thread = await _owned_thread(thread_repo, thread_id, user_id)
    if thread.status == "busy":
        raise HTTPException(status_code=409, detail="Thread has a running agent run.")
    await thread_repo.delete_thread(thread_id)


@router.get("/{thread_id}/messages")
async def list_thread_messages(
    thread_id: str,
    thread_repo: ThreadRepository = Depends(get_thread_repo),
    user_id: str = Depends(get_current_user_id),
):
    thread = await _owned_thread(thread_repo, thread_id, user_id)
    messages = await thread_repo.list_messages_after_cursor(
        thread_id=thread.id,
        cursor_message_id=None,
    )
    return [_message_payload(message, user_id=user_id) for message in messages]


# Thread assets are durable user-provided context, e.g. images attached to chat.
# Runs reference these by ID so multimodal inputs can be reused across turns.
@router.post("/{thread_id}/assets", status_code=status.HTTP_201_CREATED)
async def create_thread_asset(
    thread_id: str,
    body: CreateAssetBody,
    thread_repo: ThreadRepository = Depends(get_thread_repo),
    user_id: str = Depends(get_current_user_id),
):
    thread = await _owned_thread(thread_repo, thread_id, user_id)
    if body.content_text is None and not body.content_parts and body.content_uri is None:
        raise HTTPException(status_code=400, detail="Asset content is empty.")
    asset = await thread_repo.create_asset(
        thread_id=thread.id,
        kind=body.kind,
        visibility="thread",
        title=body.title,
        content_text=body.content_text,
        content_parts=body.content_parts,
        content_uri=body.content_uri,
        metadata=body.metadata,
    )
    return _asset_payload(asset, include_content=True, user_id=user_id)


@router.get("/{thread_id}/assets")
async def list_thread_assets(
    thread_id: str,
    include_content: bool = False,
    thread_repo: ThreadRepository = Depends(get_thread_repo),
    user_id: str = Depends(get_current_user_id),
):
    thread = await _owned_thread(thread_repo, thread_id, user_id)
    assets = await thread_repo.list_thread_assets(thread_id=thread.id)
    return [
        _asset_payload(asset, include_content=include_content, user_id=user_id) for asset in assets
    ]


@router.get("/{thread_id}/assets/{asset_id}/image")
async def get_thread_asset_image(
    thread_id: str,
    asset_id: str,
    thread_repo: ThreadRepository = Depends(get_thread_repo),
    user_id: str = Depends(get_current_user_id),
) -> Response:
    """Serve the first image of an image-bearing asset (e.g. a user-uploaded attachment).

    Keeps the base64 out of the assets list payload — the frontend renders it as an
    <img> pointing here instead of embedding the data URI in JSON.
    """
    thread = await _owned_thread(thread_repo, thread_id, user_id)
    asset = await thread_repo.get_asset(asset_id)
    if asset is None or str(asset.thread_id) != str(thread.id):
        raise HTTPException(status_code=404, detail="Asset not found.")
    parts = asset_image_parts(asset)
    if not parts:
        raise HTTPException(status_code=404, detail="Asset has no image.")
    media_type, data = decode_image_part(parts[0])
    return Response(content=data, media_type=media_type)


@router.get("/{thread_id}/runs")
async def list_thread_runs(
    thread_id: str,
    thread_repo: ThreadRepository = Depends(get_thread_repo),
    user_id: str = Depends(get_current_user_id),
):
    thread = await _owned_thread(thread_repo, thread_id, user_id)
    runs = await thread_repo.list_runs_for_thread(thread.id)
    return [_run_payload(run, user_id=user_id) for run in runs]


@router.post("/{thread_id}/runs", status_code=status.HTTP_202_ACCEPTED)
async def start_thread_run(
    thread_id: str,
    body: CreateRunBody,
    request: Request,
    thread_repo: ThreadRepository = Depends(get_thread_repo),
    user_id: str = Depends(get_current_user_id),
):
    if not body.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    # Ownership check before consuming a semaphore slot — missing/unowned thread → 404.
    thread = await _owned_thread(thread_repo, thread_id, user_id)
    if thread.status == "busy":
        raise HTTPException(status_code=409, detail="Thread already has a running agent run.")

    agent_run_execution_slots = request.app.state.agent_run_execution_slots
    if not await _try_reserve_agent_run_execution_slot(agent_run_execution_slots):
        raise HTTPException(status_code=429, detail="Server is at capacity. Try again shortly.")

    executor = _executor_from_request(request)
    try:
        run = await executor.start_run(
            thread_id=thread_id,
            user_id=user_id,
            message=body.message,
            asset_ids=body.asset_ids,
        )
    except AgentRuntimeError as exc:
        agent_run_execution_slots.release()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        agent_run_execution_slots.release()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        agent_run_execution_slots.release()
        raise

    async def _execute():
        try:
            await executor.execute_run(
                run_id=run.id,
                user_id=user_id,
                current_input=body.message,
            )
        finally:
            agent_run_execution_slots.release()

    task = asyncio.create_task(_execute())
    task.add_done_callback(_log_background_error)
    return _run_payload(run, user_id=user_id)


async def _owned_thread(
    thread_repo: ThreadRepository,
    thread_id: str,
    user_id: str,
) -> ThreadRecord:
    thread = await thread_repo.get_thread(thread_id)
    if thread is None or thread.user_id != user_id:
        raise HTTPException(status_code=404, detail="Thread not found.")
    return thread


async def _try_reserve_agent_run_execution_slot(
    agent_run_execution_slots: asyncio.Semaphore,
) -> bool:
    if agent_run_execution_slots.locked():
        return False
    await agent_run_execution_slots.acquire()
    return True


def _executor_from_request(request: Request) -> AgentExecutor:
    # Shared app-lifetime instance built in main.py's lifespan — constructing one here
    # per request re-tokenized both agents' instructions and added ~1s to every send.
    return request.app.state.agent_executor


def _log_background_error(task: asyncio.Task) -> None:
    try:
        task.result()
    except asyncio.CancelledError:
        return
    except Exception:
        logger.exception("Background agent task crashed.")


def _thread_payload(thread: ThreadRecord | None, *, message_count: int | None = None) -> dict:
    if thread is None:
        raise HTTPException(status_code=404, detail="Thread not found.")
    return {
        "id": str(thread.id),
        "title": thread.title,
        "user_id": thread.user_id,
        "corpus_mode": thread.corpus_mode,
        "corpus_media_ids": thread.corpus_media_ids,
        "corpus_collection_id": thread.corpus_collection_id,
        "corpus_collection_ids": thread.corpus_collection_ids or [],
        "status": thread.status,
        "active_run_id": str(thread.active_run_id) if thread.active_run_id else None,
        "busy_since": thread.busy_since,
        "compaction_cursor_message_id": (
            str(thread.compaction_cursor_message_id)
            if thread.compaction_cursor_message_id
            else None
        ),
        "summary_content": thread.summary_content,
        "summary_updated_at": thread.summary_updated_at,
        "total_input_tokens": thread.total_input_tokens,
        "total_output_tokens": thread.total_output_tokens,
        "message_count": message_count,
        "created_at": thread.created_at,
        "updated_at": thread.updated_at,
    }


def _run_payload(run: AgentRunRecord, user_id: str | None = None) -> dict:
    return {
        "id": str(run.id),
        "thread_id": str(run.thread_id),
        "parent_run_id": str(run.parent_run_id) if run.parent_run_id else None,
        "agent_role": run.agent_role,
        "status": run.status,
        "scope_snapshot": run.scope_snapshot,
        "input_tokens": run.input_tokens,
        "output_tokens": run.output_tokens,
        "error_message": run.error_message,
        # user_id / tenant_id: owner of the parent thread — present for multi-tenant audit.
        "user_id": user_id,
        "created_at": run.created_at,
        "started_at": run.started_at,
        "completed_at": run.completed_at,
    }


def _message_payload(message: MessageRecord, user_id: str | None = None) -> dict:
    return {
        "id": str(message.id),
        "thread_id": str(message.thread_id),
        "run_id": str(message.run_id),
        "sequence_number": message.sequence_number,
        "role": message.role,
        "content": message.content,
        "content_parts": message.content_parts,
        "asset_ids": message.asset_ids,
        "tool_name": message.tool_name,
        "tool_call_id": message.tool_call_id,
        "child_run_id": str(message.child_run_id) if message.child_run_id else None,
        "token_count_estimate": message.token_count_estimate,
        "metadata": message.record_metadata,
        # user_id / tenant_id: owner of the parent thread.
        "user_id": user_id,
        "created_at": message.created_at,
    }


def _asset_payload(
    asset: AssetRecord, *, include_content: bool = False, user_id: str | None = None
) -> dict:
    payload: dict = {
        "id": str(asset.id),
        "llm_ref": asset.llm_ref,
        "thread_id": str(asset.thread_id),
        "produced_by_run_id": (str(asset.produced_by_run_id) if asset.produced_by_run_id else None),
        "visibility": asset.visibility,
        "kind": asset.kind,
        "title": asset.title,
        "content_uri": asset.content_uri,
        "metadata": asset.record_metadata,
        "status": asset.status,
        # user_id / tenant_id: owner of the parent thread.
        "user_id": user_id,
        "created_at": asset.created_at,
        "updated_at": asset.updated_at,
    }
    if include_content:
        payload["content_text"] = asset.content_text
        payload["content_parts"] = asset.content_parts
    return payload
