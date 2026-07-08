"""Rendering and native-replay helpers for asset-native agent runs.

The agent loop keeps one append-only native message list per run (see runtime/agent.py).
This module provides the durable-row → native-message replay used for cross-run assembly,
plus the shared text-rendering helpers used by CompactionService to feed the summarizer.
"""

import json
from typing import Any

from api.db.models import AssetRecord, MessageRecord
from api.services.agent.asset_content import (
    asset_image_parts,
    content_parts_without_binary,
    make_binary_image,
)
from api.services.agent.asset_store import AssetStore
from api.services.agent.runtime import TextContent, UserContent

# ── Native replay (single source of truth for cross-run history) ──────────────


def strip_reasoning(messages: list[dict]) -> list[dict]:
    """Drop the `reasoning` key from assistant messages — the current-turn handling for mid-run
    compaction. Coherence is preserved (content + tool_calls + tool results untouched); only the
    chain-of-thought scratch is shed from the live view. The DB rows keep reasoning for the trace.
    """
    return [
        {k: v for k, v in m.items() if k != "reasoning"} if m.get("role") == "assistant" else m
        for m in messages
    ]


def _attach_reasoning(msg: dict, record: MessageRecord) -> None:
    """Round-trip the stored reasoning trace onto a replayed assistant message.

    Orchestrator reasoning is persisted in record_metadata["reasoning"] and replayed across
    turns so the cacheable prefix stays stable and the model keeps its reasoning continuity
    (vLLM accepts `reasoning` on inbound assistant messages; llm_client strips it for
    OpenAI-native). Compaction evicts it by replacing the region with a summary; it is never
    fed to the summarizer (render_message ignores it).
    """
    reasoning = (record.record_metadata or {}).get("reasoning")
    if reasoning:
        msg["reasoning"] = reasoning


def replay_native(
    rows: list[MessageRecord],
    user_image_blocks: dict[str, list[dict]] | None = None,
    tool_image_blocks: dict[str, list[dict]] | None = None,
) -> list[dict]:
    """Reconstruct the native OpenAI message list from durable MessageRecord rows.

    Append-only conversation history, faithfully replayable so run N+1's prefix extends
    run N's array (cross-run prompt-cache reuse). The caller is responsible for passing
    only root-run rows (orchestrator lineage) — searcher child-run rows must be excluded,
    or their tool results leak in and their pairing breaks the request.

    Pairing: `assistant_tool_call` rows carry the original tool_calls (with ids) in
    metadata; their `tool_result` rows carry the matching tool_call_id. The searcher
    delegation is stored as `agent_call`/`agent_result`; we synthesize a consistent
    tool_call id from the shared child_run_id so the pair validates.

    `user_image_blocks` maps a message id → OpenAI image_url blocks for user turns that
    had image attachments, so a prior turn's image stays visible to the model in later
    turns. `tool_image_blocks` does the same for tool_result rows that produced images
    (zoom_clip frames, fetched images): since tool-role images are ignored, they are
    relocated into a trailing user message after each batch of tool replies — mirroring
    the in-run relocation. The blocks are deterministic (base64 of the stored asset), so
    the cacheable prefix stays byte-stable across runs.
    """
    images = user_image_blocks or {}
    tool_images = tool_image_blocks or {}
    out: list[dict] = []
    pending_tool_images: list[dict] = []

    def _flush_tool_images() -> None:
        if pending_tool_images:
            out.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Images from the tool call(s):"},
                        *pending_tool_images,
                    ],
                }
            )
            pending_tool_images.clear()

    for m in rows:
        # Flush a finished batch of tool-result images before any non-tool-reply message,
        # so the OpenAI assistant→tool pairing stays intact (all replies precede the user msg).
        if m.role in ("user", "assistant", "assistant_tool_call", "agent_call"):
            _flush_tool_images()
        if m.role == "user":
            blocks = images.get(str(m.id))
            if blocks:
                out.append(
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": m.content or ""}, *blocks],
                    }
                )
            else:
                out.append({"role": "user", "content": m.content or ""})
        elif m.role == "assistant_tool_call":
            tool_calls = (m.record_metadata or {}).get("tool_calls") or []
            msg: dict = {
                "role": "assistant",
                "content": m.content or None,
                "tool_calls": tool_calls,
            }
            _attach_reasoning(msg, m)
            out.append(msg)
        elif m.role == "tool_result":
            content = m.compaction_preview if m.compacted_to_asset_id else m.content
            out.append(
                {"role": "tool", "tool_call_id": m.tool_call_id or "", "content": content or ""}
            )
            # Rehydrate this result's images (unless unloaded/compacted) — buffered, flushed as a
            # trailing user message after the batch so the model sees them like it did in-run.
            if not m.compacted_to_asset_id:
                blocks = tool_images.get(str(m.id))
                if blocks:
                    pending_tool_images.extend(blocks)
        elif m.role == "assistant":
            msg = {"role": "assistant", "content": m.content or ""}
            _attach_reasoning(msg, m)
            out.append(msg)
        elif m.role == "agent_call":
            cid = f"call_{m.child_run_id}"
            args = (m.record_metadata or {}).get("arguments") or {"task": m.content or ""}
            out.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": m.tool_name or "run_searcher_subagent",
                                "arguments": json.dumps(args, default=str),
                            },
                        }
                    ],
                }
            )
        elif m.role == "agent_result":
            cid = f"call_{m.child_run_id}"
            out.append({"role": "tool", "tool_call_id": cid, "content": m.content or ""})
        # assistant_tool_call for run_searcher is never written (excluded), and unknown
        # roles are intentionally skipped.
    _flush_tool_images()  # trailing batch (history ending on tool results)
    return _sanitize_tool_pairing(out)


def _sanitize_tool_pairing(messages: list[dict]) -> list[dict]:
    """Drop unpaired tool plumbing from a replayed history.

    Not every tool persists a result row (scout_corpus is pointers-only by design), so a
    faithful replay can emit an assistant tool_calls entry with no tool reply. Lenient
    endpoints ignore that; strict ones (Anthropic's OpenAI-compat layer) reject the whole
    request with a 400, permanently wedging the thread. Filter both directions: calls
    whose result row is missing, and result rows whose call is missing. An assistant
    message left with neither content nor calls is dropped entirely."""
    result_ids = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
    call_ids = {tc["id"] for m in messages for tc in (m.get("tool_calls") or [])}
    out: list[dict] = []
    for m in messages:
        if m.get("role") == "tool" and m.get("tool_call_id") not in call_ids:
            continue
        calls = m.get("tool_calls")
        if calls:
            kept = [tc for tc in calls if tc["id"] in result_ids]
            if kept != calls:
                m = {k: v for k, v in m.items() if k != "tool_calls"}
                if kept:
                    m["tool_calls"] = kept
                elif not m.get("content"):
                    continue
        out.append(m)
    return out


def budget_tier(pct: int) -> tuple[str, str]:
    """Map a context-usage percentage to a tier label and unloading guidance."""
    if pct < 50:
        return "HEALTHY", "No action needed. Unload assets only when done synthesising from them."
    if pct < 70:
        return "MODERATE", (
            "When done with a set of results, batch-unload them: "
            'unload_assets(["asset_1", "asset_3"]). Prefer 3+ refs per call.'
        )
    return "HIGH", (
        "Before fetching any new asset, unload a batch you no longer need. "
        "Each unload call breaks the KV cache — minimise calls by batching."
    )


# ── Module-level rendering helpers (shared with CompactionService) ────────────


def render_asset_refs(
    asset_ids: list[Any],
    asset_refs_by_id: dict[str, str],
) -> list[str]:
    refs: list[str] = []
    for asset_id in asset_ids or []:
        asset_ref = asset_refs_by_id.get(str(asset_id))
        if asset_ref is not None:
            refs.append(asset_ref)
        elif str(asset_id).startswith("asset_"):
            refs.append(str(asset_id))
    return refs


def render_message(
    message: MessageRecord,
    asset_refs_by_id: dict[str, str],
    assets_by_id: dict[str, AssetRecord] | None = None,
) -> str:
    if message.role == "user":
        refs = render_asset_refs(message.asset_ids, asset_refs_by_id)
        suffix = f" [{', '.join(refs)}]" if refs else ""
        lines = [f"user{suffix}: {message.content or ''}"]
        compacted = message.compacted_asset_previews or {}
        for aid_str in message.asset_ids or []:
            ref = asset_refs_by_id.get(str(aid_str), str(aid_str))
            asset = (assets_by_id or {}).get(str(aid_str))
            kind = asset.kind if asset else "attachment"
            if str(aid_str) in compacted:
                preview = compacted[str(aid_str)]
                lines.append(
                    f"--- attachment {ref} ({kind}) [compacted] ---\n"
                    f"{preview}\n"
                    f'(call fetch_assets("{ref}") to reload full content)'
                )
            else:
                if asset and asset.content_text:
                    lines.append(f"--- attachment {ref} ({kind}) ---\n{asset.content_text}")
                elif asset and asset.content_parts and not asset_image_parts(asset):
                    safe = content_parts_without_binary(asset.content_parts)
                    lines.append(f"--- attachment {ref} ({kind}) ---\n{safe}")
                elif asset and asset_image_parts(asset):
                    lines.append(f"--- attachment {ref} ({kind}) [image — not shown; in {ref}] ---")
        return "\n".join(lines)

    if message.role == "assistant" and message.content:
        return f"assistant: {message.content}"

    if message.role == "tool_result":
        tool = message.tool_name or ""
        refs = render_asset_refs(message.asset_ids, asset_refs_by_id)
        ref_str = f" [{', '.join(refs)}]" if refs else ""
        args = (message.record_metadata or {}).get("arguments") or {}
        args_str = ""
        if args:
            args_str = (
                " ("
                + ", ".join(
                    f'{k}="{v}"' if isinstance(v, str) else f"{k}={v}" for k, v in args.items()
                )
                + ")"
            )
        if message.compacted_to_asset_id is not None:
            compacted_ref = asset_refs_by_id.get(
                str(message.compacted_to_asset_id), str(message.compacted_to_asset_id)
            )
            preview = message.compaction_preview or ""
            return (
                f"tool_result {tool}{ref_str}{args_str} [compacted]: {preview}"
                f' (call fetch_assets("{compacted_ref}") to reload)'
            )
        return f"tool_result {tool}{ref_str}{args_str}:\n{message.content or ''}"

    if message.role == "agent_call":
        return "\n".join(
            [
                f"agent_call: {message.tool_name or ''}",
                f"Task: {message.content or ''}",
            ]
        )

    if message.role == "agent_result":
        refs = render_asset_refs(message.asset_ids, asset_refs_by_id)
        ref_str = f" [{', '.join(refs)}]" if refs else ""
        gaps = (message.record_metadata or {}).get("gaps") or []
        # content is the serialized handoff (answer + findings ledger) — self-describing.
        lines = [
            f"agent_result: {message.tool_name or ''}{ref_str}",
            message.content or "",
        ]
        if gaps:
            lines.append(f"Gaps: {'; '.join(gaps)}")
        return "\n".join(lines)

    if message.role == "assistant_tool_call":
        return ""  # UI-only trace record; intentionally invisible to the model

    return ""


def render_asset_images(asset: AssetRecord) -> list[UserContent]:
    parts: list[UserContent] = []
    asset_ref = AssetStore.llm_ref(asset)
    for index, image_part in enumerate(asset_image_parts(asset), start=1):
        identifier = f"asset:{asset_ref}:image:{index}"
        parts.append(
            TextContent(
                content=(
                    f'Native image block for asset="{asset_ref}" '
                    f'kind="{asset.kind}" title="{asset.title}" image_index="{index}".'
                )
            )
        )
        parts.append(make_binary_image(image_part, identifier=identifier))
    return parts


def flush_text_sections(parts: list[UserContent], sections: list[str]) -> None:
    if not sections:
        return
    text = "\n".join(sections)
    if text.strip():
        parts.append(TextContent(content=text))
    sections.clear()
