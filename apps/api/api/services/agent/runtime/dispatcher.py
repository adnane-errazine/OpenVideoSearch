"""Parallel async tool dispatch.

When the model returns multiple tool calls in one response (OpenAI sends them as a
list), we dispatch all of them concurrently with asyncio.gather. This matches the
OpenAI contract: tool calls within a single assistant message are independent —
the model issued them together because it expects them to run in parallel.

No semaphore: our tools are DB-bound or S3-bound async I/O. The model rarely emits
more than 3-4 parallel tool calls, and the backends (Milvus, Postgres) can absorb that.

Error handling: each tool call is wrapped in its own try/except inside _execute_one.
A failing tool returns a structured error dict as its tool message content rather than
raising. This keeps the gather from aborting all parallel calls on one failure, and
surfaces the error to the model so it can adapt (retry, skip, report).

The return value is a list of DispatchedTool, one per tool call, ordered to match the
input list. Each carries the OpenAI "tool" role message (with matching tool_call_id),
the asset_ref it produced/loaded (so the loop can index inline assets by ref), and any
context_edits a mutates_context tool requested (so the loop can compact native messages
in place — replace content, never delete, preserving tool_use/tool_result pairing).
"""

import asyncio
import json
from dataclasses import dataclass, field

from pydantic import BaseModel

from .run_context import RunContext
from .tools import ToolRegistry


@dataclass
class ContextEdit:
    """A request to replace the inline content of an already-emitted tool message."""

    asset_ref: str
    new_content: str


@dataclass
class DispatchedTool:
    message: dict  # {"role": "tool", "tool_call_id", "content"}
    asset_ref: str | None = None  # asset this message created (creates_asset) or loaded (fetch)
    context_edits: list[ContextEdit] = field(default_factory=list)


async def dispatch_parallel(
    tool_calls: list[dict],
    registry: ToolRegistry,
    ctx: RunContext,
) -> list[DispatchedTool]:
    return list(await asyncio.gather(*(_execute_one(tc, registry, ctx) for tc in tool_calls)))


def _extract_asset_ref(result) -> str | None:
    """Pull the asset_ref a tool produced or loaded, for the loop's ref→index map."""
    if isinstance(result, dict):
        ref = result.get("asset_ref")
        return ref if isinstance(ref, str) else None
    if isinstance(result, list) and result and isinstance(result[0], dict):
        ref = result[0].get("asset_ref")
        return ref if isinstance(ref, str) else None
    return None


async def _execute_one(tc: dict, registry: ToolRegistry, ctx: RunContext) -> DispatchedTool:
    fn_info = tc.get("function", {})
    name = fn_info.get("name", "")
    tool_call_id = tc.get("id", "")
    args: dict = {}
    runtime_persisted = False
    tool = None
    try:
        tool = registry.dispatch(name)
        runtime_persisted = tool.runtime_persisted
        args = json.loads(fn_info.get("arguments") or "{}")
        if tool.takes_ctx:
            result = await tool.fn(ctx, **args)
        else:
            result = await tool.fn(**args)
    except Exception as exc:
        result = {"error": str(exc), "tool": name}

    # A mutates_context tool may return "_context_edits" — pull it out BEFORE serializing
    # so the previews never leak into the tool's own model-visible content.
    context_edits: list[ContextEdit] = []
    if tool is not None and tool.mutates_context and isinstance(result, dict):
        for edit in result.pop("_context_edits", None) or []:
            if isinstance(edit, dict):
                context_edits.append(
                    ContextEdit(asset_ref=edit["asset_ref"], new_content=edit["new_content"])
                )

    asset_ref_for_index = _extract_asset_ref(result)
    content = _serialize(result)

    if runtime_persisted:
        persist = getattr(ctx.deps, "persist_tool_result", None)
        if persist is not None:
            # Derive the persisted text from the *raw* result, not the serialized
            # `content`: _serialize already turned BinaryImage into image_url dicts whose
            # data-URI base64 must never be written to the DB (it would bloat the row and
            # later flood compaction/replay as text). Strip images to a count placeholder.
            if isinstance(result, str):
                persisted_text = result
            elif isinstance(result, list):
                from .content import BinaryImage

                parts, image_count = [], 0
                for item in result:
                    if isinstance(item, BinaryImage):
                        image_count += 1
                    elif isinstance(item, str) and item.strip():
                        parts.append(item)
                    elif isinstance(item, dict):
                        parts.append(json.dumps(item, default=str))
                    else:
                        parts.append(str(item))
                if image_count:
                    parts.append(f"[{image_count} image(s) — re-fetch asset to view native blocks]")
                persisted_text = "\n".join(parts)
            else:
                persisted_text = json.dumps(result, default=str)
            # creates_asset tools put their AssetRecord's ref in the return dict.
            # The persist callback resolves it to an asset_id and links the message.
            asset_ref = None
            if (
                tool is not None
                and tool.creates_asset
                and isinstance(result, dict)
                and isinstance(result.get("asset_ref"), str)
            ):
                asset_ref = result["asset_ref"]
            await persist(
                tool_name=name,
                tool_call_id=tool_call_id,
                content=persisted_text,
                arguments=args,
                asset_ref=asset_ref,
            )

    return DispatchedTool(
        message={"role": "tool", "tool_call_id": tool_call_id, "content": content},
        asset_ref=asset_ref_for_index,
        context_edits=context_edits,
    )


def _serialize(result) -> str | list[dict]:
    """Serialise a tool return value to an OpenAI tool-message content.

    If the result is a list that contains BinaryImage objects (multimodal return from
    tools like fetch_assets), build a content-block array with image_url entries so
    OpenAI processes the images correctly.  Falling back to str() on a BinaryImage
    would produce a Python bytes repr — a massive garbled string, not an image.

    For all other result types, returns a plain string (the standard tool content).
    """
    from .content import BinaryImage

    if isinstance(result, list) and any(isinstance(item, BinaryImage) for item in result):
        import base64

        blocks: list[dict] = []
        for item in result:
            if isinstance(item, BinaryImage):
                b64 = base64.b64encode(item.data).decode()
                blocks.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{item.media_type};base64,{b64}"},
                    }
                )
            elif isinstance(item, str):
                if item.strip():
                    blocks.append({"type": "text", "text": item})
            elif isinstance(item, dict):
                blocks.append({"type": "text", "text": json.dumps(item, default=str)})
            else:
                blocks.append({"type": "text", "text": str(item)})
        return blocks

    if isinstance(result, str):
        return result
    if isinstance(result, BaseModel):
        # e.g. SearcherHandoff — clean JSON the model can parse, not a pydantic repr.
        return result.model_dump_json()
    try:
        return json.dumps(result, default=str)
    except Exception:
        return str(result)
