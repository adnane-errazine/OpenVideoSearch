"""Agent tools that turn local media evidence into assets.

Tool surface:
  - get_media_info        : orientation — global summary + chapter map (video/audio/image)
  - hybrid_search         : hybrid semantic + keyword search across the scoped media (searcher)
  - scout_corpus          : compact hybrid scan returning pointers only (orchestrator routing)
  - read_span             : transcript + segment summaries for a range or center
  - zoom_clip             : decode evenly-spaced frames from a video source span (or the image)
"""

import asyncio
import base64
import json
import re as _re

from openvideosearch_core.storage_paths import segments_key, transcript_key
from pymilvus import AnnSearchRequest, RRFRanker

from api.db.repositories.media import MediaRepository
from api.db.repositories.thread import ThreadRepository
from api.services.agent.agent_tracing import agent_span, set_agent_attributes
from api.services.agent.asset_content import (
    asset_image_parts,
    content_parts_without_binary,
)
from api.services.agent.asset_store import AssetStore
from api.services.agent.runtime import RunContext
from api.services.agent.video_agent_deps import BaseAgentDeps

# Hard ceiling on hybrid_search results, independent of the reranker. Tracks the fused
# candidate pool (search_top_k_*); the reranker only reorders that pool, the count is the
# agent's max_results clamped here.
HYBRID_SEARCH_MAX_RESULTS = 20
# Reranked pool scout groups per-media. Big enough that every scoped media with real
# matches surfaces; small enough for one reranker call.
SCOUT_POOL_RESULTS = 20

# Soft ceiling on a single read_span window. Longer reads dump tens of thousands of tokens
# into one tool message; the agent is told to read in chunks instead.
READ_SPAN_MAX_SEC = 1800.0

# Cap on find_mentions hits returned in one call (full list persisted as an asset).
FIND_MENTIONS_MAX_HITS = 200

# ── Scope guard ───────────────────────────────────────────────────────────────


def _check_scope(ctx: RunContext[BaseAgentDeps], media_id: str) -> str | None:
    """Return an error string if media_id is not in this run's corpus scope.

    The scope was fixed at run-creation time by resolve_corpus() and stored in
    run_scope_media_ids on the deps. This keeps the model constrained to the media
    the user explicitly included in this conversation — regardless of how the
    model was instructed.
    """
    if not _safe_media_id(media_id):
        return f"Invalid media_id format: {media_id!r}"
    authorised: set[str] = set(ctx.deps.run_scope_media_ids or [])
    if media_id not in authorised:
        return f"Media {media_id} is not in scope for this run."
    return None


# ── get_media_info ────────────────────────────────────────────────────────────


async def get_media_info(ctx: RunContext[BaseAgentDeps], media_id: str) -> dict:
    """Orientation for a media item (video, audio, or image): the global summary plus the
    chapter map — topic-bounded spans, each with a title and one-line gist. Use this first to
    learn what the media is and where its topics are, then hybrid_search / read_span / zoom_clip
    to dig in. Chapters are empty for images and structureless media. Titles, kinds, and
    durations already appear in your Media in Scope list — never call this just for length,
    and only for items your evidence actually points at.

    Returns: {media_kind, duration_sec, content_text (the global summary as prose + a readable
    chapter list), chapters: [{start_sec, end_sec, title, gist}], asset_ref}. This is tool
    EVIDENCE about the media — it is not one of your own prior answers.
    """
    if err := _check_scope(ctx, media_id):
        return {"error": err}
    async with ctx.deps.session_factory() as session:
        media_repo = MediaRepository(session)
        media = await media_repo.get(media_id)
        vs = await media_repo.get_video_summary(media_id)
    if vs is None:
        return {"error": f"Summary not available for media {media_id}"}
    await _emit(ctx, "tool_call_started", {"tool": "get_media_info", "media_id": media_id})
    chapter_lines = (
        "\n".join(
            f"- [{c.get('start_sec')}–{c.get('end_sec')}s] {c.get('title')}: {c.get('gist')}"
            for c in vs.chapters
        )
        or "(no chapters)"
    )
    summary = (vs.global_summary or "").strip()
    content_text = (f"{summary}\n\n" if summary else "") + f"## Chapters\n{chapter_lines}"
    asset = await _create_asset(
        ctx,
        tool_name="get_media_info",
        kind="media_info",
        title=f"Media info: {media.title if media else media_id}",
        content_text=content_text,
        metadata={"media_id": media_id},
    )
    await _emit(
        ctx,
        "tool_call_completed",
        {"tool": "get_media_info", "media_id": media_id, "asset_ref": AssetStore.llm_ref(asset)},
    )
    # Chapters ride content_text as compact markdown above — don't also inline the structured
    # array (it repeats every chapter's title/gist with per-field JSON keys, ~doubling the tokens).
    return _asset_tool_payload(
        asset,
        extra={
            "media_kind": media.kind if media else "video",
            "duration_sec": vs.duration_sec,
        },
    )


# ── hybrid_search / scout_corpus ──────────────────────────────────────────────


def _resolve_scope(
    ctx: RunContext[BaseAgentDeps], media_ids: list[str] | None
) -> tuple[list[str], str | None]:
    """Resolve the search scope: the media authorised at run creation, optionally narrowed
    (never widened) by model-supplied media_ids. Returns (scoped_ids, error)."""
    authorised_ids = set(ctx.deps.run_scope_media_ids)
    if media_ids is not None:
        requested = {mid for mid in media_ids if _safe_media_id(mid)}
        scoped = [mid for mid in requested if mid in authorised_ids]
        if not scoped:
            return [], "None of the requested media_ids are in scope for this run."
        return scoped, None
    if not authorised_ids:
        return [], "No ready media are in scope for this run."
    return list(authorised_ids), None


async def _hybrid_hits(
    ctx: RunContext[BaseAgentDeps],
    query: str,
    scoped_media_ids: list[str],
    start_sec: float | None,
    end_sec: float | None,
    top_n: int,
) -> tuple[list[dict], str | None]:
    """Shared hybrid (dense COSINE + BM25, RRF-fused) + rerank core. Returns (results, error)."""
    top_k = ctx.deps.settings.search_top_k_semantic
    expr = _milvus_expr(scoped_media_ids, start_sec=start_sec, end_sec=end_sec)

    with agent_span(
        ctx.deps.settings, "agent.embed_query", kind="CHAIN", attributes={"query": query}
    ):
        dense_vec = await ctx.deps.embedder.embed_query(query)

    sparse_req = AnnSearchRequest(
        data=[query],
        anns_field="sparse_vector",
        param={"metric_type": "BM25"},
        limit=top_k,
        expr=expr,
    )
    dense_req = AnnSearchRequest(
        data=[dense_vec],
        anns_field="dense_vector",
        param={"metric_type": "COSINE"},
        limit=top_k,
        expr=expr,
    )
    with agent_span(
        ctx.deps.settings,
        "agent.milvus_search",
        kind="CHAIN",
        attributes={"top_k": top_k, "media_count": len(scoped_media_ids)},
    ) as milvus_span:
        try:
            raw = await asyncio.to_thread(
                ctx.deps.milvus.hybrid_search,
                collection_name="segments",
                reqs=[sparse_req, dense_req],
                ranker=RRFRanker(),
                limit=top_k,
                output_fields=[
                    "id",
                    "media_id",
                    "media_kind",
                    "start_sec",
                    "end_sec",
                    "segment_index",
                    "content",
                    "extra",
                ],
            )
            hits = raw[0] if raw else []
        except Exception as exc:
            set_agent_attributes(milvus_span, {"hit_count": 0, "error": str(exc)})
            return [], f"search failed: {exc}"
        set_agent_attributes(milvus_span, {"hit_count": len(hits)})

    if not hits:
        return [], None

    texts = [hit.get("entity", {}).get("content", "") for hit in hits]
    with agent_span(
        ctx.deps.settings,
        "agent.rerank",
        kind="CHAIN",
        attributes={"candidate_count": len(texts), "top_n": top_n},
    ):
        reranked = await ctx.deps.reranker.rerank(query, texts, top_n=top_n)

    results = []
    for ranked in reranked:
        entity = hits[ranked.index].get("entity", {})
        results.append(
            {
                "media_id": entity.get("media_id"),
                "media_kind": entity.get("media_kind"),
                "start_sec": entity.get("start_sec"),
                "end_sec": entity.get("end_sec"),
                "score": ranked.score,
                "snippet": (entity.get("content") or "")[:1400],
            }
        )
    return results, None


async def hybrid_search(
    ctx: RunContext[BaseAgentDeps],
    query: str,
    media_ids: list[str] | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    max_results: int = 5,
) -> dict:
    """EXPLOIT — deep retrieval where you already know roughly where to look. Semantic
    embeddings AND exact keyword (BM25), fused, reranked; returns the top segments with full
    snippets. Narrow it with media_ids and start_sec/end_sec — the filters are the point of
    this tool; for a corpus-wide "where is X at all?" map, scout_corpus answers in one call.
    Include exact names, terms, or codes verbatim in the query when you know them — BM25
    matches them literally at the word level. The semantic side already matches synonyms and
    paraphrases — ONE query per concept; a reworded query re-ranks the same index and returns
    the same evidence. Best-N by relevance, not exhaustive — to enumerate every occurrence of
    a term, use find_mentions.

    Returns: {asset_ref, results: [{media_id, media_kind, start_sec, end_sec, score, snippet}]},
    ordered by relevance (default 5, hard cap 20 — raise max_results explicitly only when you
    genuinely need breadth). Use start_sec/end_sec to locate evidence, then read_span or
    zoom_clip to verify. For images, start_sec/end_sec are 0.
    """
    scoped_media_ids, err = _resolve_scope(ctx, media_ids)
    if err:
        return {"error": err}
    await _emit(
        ctx,
        "tool_call_started",
        {"tool": "hybrid_search", "query": query, "media_count": len(scoped_media_ids)},
    )

    top_n = max(1, min(max_results, HYBRID_SEARCH_MAX_RESULTS))
    results, err = await _hybrid_hits(ctx, query, scoped_media_ids, start_sec, end_sec, top_n)
    if err:
        await _emit(
            ctx, "tool_call_completed", {"tool": "hybrid_search", "hit_count": 0, "error": err}
        )
        return {"asset_ref": None, "results": [], "error": err}
    if not results:
        await _emit(ctx, "tool_call_completed", {"tool": "hybrid_search", "hit_count": 0})
        return {"asset_ref": None, "results": []}

    asset = await _create_asset(
        ctx,
        tool_name="hybrid_search",
        kind="search_bundle",
        title=f"Search results: {query[:80]}",
        content_text=json.dumps(results, indent=2),
        metadata={"query": query, "hit_count": len(results), "media_ids": scoped_media_ids},
    )
    await _emit(
        ctx,
        "tool_call_completed",
        {
            "tool": "hybrid_search",
            "query": query,
            "hit_count": len(results),
            "asset_ref": AssetStore.llm_ref(asset),
        },
    )
    return _asset_tool_payload(asset, extra={"results": results}, include_content=False)


def _media_matches(results: list[dict], media_by_id: dict[str, dict]) -> list[dict]:
    """Group a reranked hit pool by media: each media's single best hit plus its match
    density (pool_hits). Rows keep first-appearance order, so the list is ordered by each
    media's best rank. This is scout's EXPLORE contract — coverage across media by
    construction, where a global top-N can collapse onto one talkative video."""
    rows: dict[str, dict] = {}
    for r in results:  # results arrive ranked best-first
        mid = str(r.get("media_id") or "")
        if mid in rows:
            rows[mid]["pool_hits"] += 1
            continue
        rows[mid] = {
            "media_id": mid,
            "title": media_by_id.get(mid, {}).get("title"),
            "start_sec": r.get("start_sec"),
            "end_sec": r.get("end_sec"),
            "snippet": (r.get("snippet") or "")[:150],
            "pool_hits": 1,
        }
    return list(rows.values())


async def scout_corpus(
    ctx: RunContext[BaseAgentDeps],
    query: str,
    media_ids: list[str] | None = None,
) -> dict:
    """EXPLORE — one call maps the entire corpus. Returns the best matching moment in EVERY
    scoped media that matches at all (best first), with pool_hits as match density — how many
    of the overall top segments belong to that media. There is no pagination and no deeper
    page: a reworded scout re-ranks the same index and returns the same map, so scout ONCE
    per question concept, then exploit — read_span / zoom_clip the winners, or hybrid_search
    within a located media/time range for full detail. Media absent from the map had no
    matching segments.

    Returns: {media_matches: [{media_id, title, start_sec, end_sec, snippet, pool_hits}]}
    — compact pointers only, no asset.
    """
    scoped_media_ids, err = _resolve_scope(ctx, media_ids)
    if err:
        return {"error": err}
    await _emit(
        ctx,
        "tool_call_started",
        {"tool": "scout_corpus", "query": query, "media_count": len(scoped_media_ids)},
    )
    results, err = await _hybrid_hits(
        ctx, query, scoped_media_ids, None, None, top_n=SCOUT_POOL_RESULTS
    )
    if err:
        await _emit(
            ctx, "tool_call_completed", {"tool": "scout_corpus", "hit_count": 0, "error": err}
        )
        return {"media_matches": [], "error": err}
    media_by_id = {str(m.get("id") or ""): m for m in ctx.deps.run_scope_media}
    matches = _media_matches(results, media_by_id)
    await _emit(ctx, "tool_call_completed", {"tool": "scout_corpus", "hit_count": len(matches)})
    return {"media_matches": matches}


# ── find_mentions ──────────────────────────────────────────────────


async def find_mentions(
    ctx: RunContext[BaseAgentDeps],
    term: str,
    media_ids: list[str] | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> dict:
    """Exhaustively list EVERY segment whose transcript/caption text contains an exact term, with
    timestamps — for enumeration questions ("every mention of X", "everywhere they say Y"). Matches
    transcript/caption TEXT only — it cannot find visual events (things seen but not said); use
    zoom_clip to see. Unlike hybrid_search (best-N by relevance), this returns all keyword hits,
    unranked. Whole-word match via the standard analyzer (not substring). Multiple words are
    matched as OR — call once per exact term for AND-style needs.

    Returns: {hit_count, hits: [{media_id, media_kind, start_sec, end_sec, snippet}]}, chronological
    (asset_ref holds the full list; the inline hits are capped at 40). Adjacent overlapping segments
    may repeat a mention near a boundary. For images, start_sec/end_sec are 0.
    """
    safe = _safe_term(term)
    if safe is None:
        return {"error": f"Invalid or unsafe term: {term!r}"}
    scoped_media_ids, err = _resolve_scope(ctx, media_ids)
    if err:
        return {"error": err}
    await _emit(
        ctx,
        "tool_call_started",
        {"tool": "find_mentions", "term": safe, "media_count": len(scoped_media_ids)},
    )

    scope_expr = _milvus_expr(scoped_media_ids, start_sec=start_sec, end_sec=end_sec)
    filter_expr = f'TEXT_MATCH(content, "{safe}") and ({scope_expr})'
    try:
        rows = await asyncio.to_thread(
            ctx.deps.milvus.query,
            collection_name="segments",
            filter=filter_expr,
            output_fields=[
                "media_id",
                "media_kind",
                "start_sec",
                "end_sec",
                "segment_index",
                "content",
            ],
            limit=FIND_MENTIONS_MAX_HITS,
        )
    except Exception as exc:
        await _emit(
            ctx, "tool_call_completed", {"tool": "find_mentions", "hit_count": 0, "error": str(exc)}
        )
        return {"asset_ref": None, "hits": [], "error": f"find_mentions failed: {exc}"}

    hits = sorted(
        (
            {
                "media_id": r.get("media_id"),
                "media_kind": r.get("media_kind"),
                "start_sec": r.get("start_sec"),
                "end_sec": r.get("end_sec"),
                "snippet": _mention_snippet(r.get("content") or "", safe),
            }
            for r in rows
        ),
        key=lambda h: (h["media_id"] or "", h["start_sec"] or 0.0),
    )
    if not hits:
        await _emit(ctx, "tool_call_completed", {"tool": "find_mentions", "hit_count": 0})
        return {"asset_ref": None, "hits": [], "term": safe}

    asset = await _create_asset(
        ctx,
        tool_name="find_mentions",
        kind="search_bundle",
        title=f"Mentions of: {safe[:80]}",
        content_text=json.dumps(hits, indent=2),
        metadata={"term": safe, "hit_count": len(hits), "media_ids": scoped_media_ids},
    )
    await _emit(
        ctx,
        "tool_call_completed",
        {
            "tool": "find_mentions",
            "term": safe,
            "hit_count": len(hits),
            "asset_ref": AssetStore.llm_ref(asset),
        },
    )
    # Inline: first 40 hits (full list is in the asset — fetch it for the rest). Matches the
    # docstring cap; 80 inline hits of a common word flooded the context.
    return _asset_tool_payload(
        asset,
        extra={"hits": hits[:40]},
        include_content=False,
    )


def _mention_snippet(content: str, term: str, window: int = 120) -> str:
    """Return a ±window-char snippet around the first case-insensitive occurrence of term."""
    if not content:
        return ""
    idx = content.lower().find(term.lower())
    if idx < 0:
        return content[: window * 2]
    lo = max(0, idx - window)
    hi = min(len(content), idx + len(term) + window)
    prefix = "…" if lo > 0 else ""
    suffix = "…" if hi < len(content) else ""
    return f"{prefix}{content[lo:hi]}{suffix}"


# ── read_span ──────────────────────────────────────────────────────


async def read_span(
    ctx: RunContext[BaseAgentDeps],
    media_id: str,
    start_sec: float | None = None,
    end_sec: float | None = None,
    center_sec: float | None = None,
    before_sec: float = 45.0,
    after_sec: float = 45.0,
) -> dict:
    """Transcript + segment summaries for a time range (video/audio only).

    Supply either (start_sec, end_sec) for an explicit range, or center_sec with
    before_sec/after_sec for a symmetric window around a point. A single read covers at most
    30 minutes — read longer material in chunks. Read WIDE: one generous window covering all
    nearby hits beats several tiny reads, and re-reading just a hit's own 15-30s bounds returns
    the text its snippet already showed you.

    Returns: {asset_ref, segment_count, content_text} — content_text is readable Markdown with a
    "## Transcript" section (carries [t=Ns] anchors for precise citation) and a "## Segment
    summaries" section. This is your main evidence for a range.
    """
    if err := _check_scope(ctx, media_id):
        return {"error": err}
    if center_sec is not None:
        start_sec = max(0.0, center_sec - before_sec)
        end_sec = center_sec + after_sec
    if start_sec is None or end_sec is None:
        return {"error": "Provide either (start_sec, end_sec) or center_sec"}
    if end_sec <= start_sec:
        return {"error": f"end_sec ({end_sec}) must be > start_sec ({start_sec})"}
    if end_sec - start_sec > READ_SPAN_MAX_SEC:
        return {
            "error": (
                f"Span {end_sec - start_sec:.0f}s exceeds the {READ_SPAN_MAX_SEC:.0f}s read limit. "
                f"Read in chunks, e.g. ({start_sec:.0f}, {start_sec + READ_SPAN_MAX_SEC:.0f}) then "
                f"({start_sec + READ_SPAN_MAX_SEC:.0f}, {end_sec:.0f})."
            )
        }

    await _emit(
        ctx,
        "tool_call_started",
        {
            "tool": "read_span",
            "media_id": media_id,
            "start_sec": start_sec,
            "end_sec": end_sec,
        },
    )

    transcript_text = ""
    try:
        raw = await ctx.deps.storage.get(transcript_key(media_id))
        words = json.loads(raw)
        selected_words = [
            w for w in words if w.get("start_sec", 0) < end_sec and w.get("end_sec", 0) > start_sec
        ]
        transcript_text = _join_words(selected_words)
    except Exception as exc:
        transcript_text = f"(transcript unavailable: {exc})"

    segments_text = ""
    seg_count = 0
    try:
        raw = await ctx.deps.storage.get(segments_key(media_id))
        segments = json.loads(raw)
        selected_segments = [
            s
            for s in segments
            if s.get("start_sec", 0) < end_sec and s.get("end_sec", 0) > start_sec
        ]
        seg_count = len(selected_segments)
        segments_text = _format_segments(selected_segments)
    except Exception as exc:
        segments_text = f"(segments unavailable: {exc})"

    content = (
        f"# Timeline context for media {media_id} [{start_sec:.1f}s - {end_sec:.1f}s]\n\n"
        f"## Transcript\n{transcript_text}\n\n"
        f"## Segment summaries\n{segments_text}"
    )

    asset = await _create_asset(
        ctx,
        tool_name="read_span",
        kind="timeline_context",
        title=f"Timeline {start_sec:.0f}s-{end_sec:.0f}s",
        content_text=content,
        metadata={
            "media_id": media_id,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "segment_count": seg_count,
        },
    )
    await _emit(
        ctx,
        "tool_call_completed",
        {
            "tool": "read_span",
            "media_id": media_id,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "segment_count": seg_count,
            "asset_ref": AssetStore.llm_ref(asset),
        },
    )
    # segment_count already rides metadata (set on the asset above) — don't echo it in extra.
    return _asset_tool_payload(asset)


# ── zoom_clip ─────────────────────────────────────────────────────────────────


async def _decode_frame(url: str, ts: float) -> bytes | None:
    """ffmpeg fast-seek a single JPEG at `ts` from a (faststart) source URL over HTTP range.

    Input-seek (`-ss` before `-i`) only fetches/decodes bytes around `ts`, not the whole file."""
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-ss",
        f"{ts:.3f}",
        "-i",
        url,
        "-frames:v",
        "1",
        "-f",
        "image2",
        "-c:v",
        "mjpeg",
        "pipe:1",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    out, _ = await proc.communicate()
    return out or None


async def zoom_clip(
    ctx: RunContext[BaseAgentDeps],
    media_id: str,
    start_sec: float = 0.0,
    end_sec: float = 0.0,
    num_frames: int = 2,
) -> list | dict:
    """Decode evenly-spaced frames from a video's source between two timestamps, inline for you to
    see. The window width sets the resolution: a NARROW [start_sec, end_sec] (a few seconds) gives
    fine visual detail, a WIDER span gives an overview. num_frames is exact (max 4), evenly spaced
    across the span. For an IMAGE, returns the image itself (start/end ignored). Not for audio.

    Returns: the decoded frames as inline images you can see right now, plus {asset_ref,
    frame_count} (re-view later with fetch_assets(asset_ref)). If nothing decodes: {frame_count: 0}.
    """
    if err := _check_scope(ctx, media_id):
        return {"error": err}
    from api.services.agent.runtime.content import BinaryImage

    num_frames = max(1, min(num_frames, 4))  # hard cap (each frame is a heavy image in context)
    async with ctx.deps.session_factory() as session:
        media = await MediaRepository(session).get(media_id)
    if media is None:
        return {"error": f"Media {media_id} not found"}

    await _emit(
        ctx,
        "tool_call_started",
        {
            "tool": "zoom_clip",
            "media_id": media_id,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "num_frames": num_frames,
        },
    )

    if media.kind == "image":
        try:
            raw = await ctx.deps.storage.get(media.s3_key)
        except Exception as exc:
            return {"error": f"image unavailable: {exc}"}
        media_type = "image/png" if media.s3_key.lower().endswith(".png") else "image/jpeg"
        frames = [(0.0, raw)]
        binary_images = [BinaryImage(data=raw, media_type=media_type, identifier=media_id)]
    elif media.kind == "video":
        if end_sec <= start_sec:
            return {"error": f"end_sec ({end_sec}) must be > start_sec ({start_sec})"}
        if num_frames == 1:
            timestamps = [(start_sec + end_sec) / 2.0]
        else:
            step = (end_sec - start_sec) / (num_frames - 1)
            timestamps = [start_sec + i * step for i in range(num_frames)]
        # Decode from the in-cluster endpoint (the public presigned host is unreachable here),
        # in parallel. The source is faststart H.264, so each fast-seek fetches only nearby bytes.
        url = await ctx.deps.storage.presigned_get_url(media.s3_key, internal=True)
        decoded = await asyncio.gather(*[_decode_frame(url, ts) for ts in timestamps])
        frames = [
            (ts, b)
            for ts, b in zip(timestamps, decoded, strict=False)
            if isinstance(b, bytes) and b
        ]
        binary_images = [
            BinaryImage(data=b, media_type="image/jpeg", identifier=f"{media_id}@{ts:.2f}")
            for ts, b in frames
        ]
    else:
        return {"error": "zoom_clip returns frames for video or image media only (not audio)."}

    if not binary_images:
        await _emit(ctx, "tool_call_completed", {"tool": "zoom_clip", "frame_count": 0})
        return {"asset_ref": None, "frame_count": 0, "note": "no frames decoded for the span"}

    frames_info = [{"timestamp_sec": round(ts, 2)} for ts, _ in frames]
    # Persist the decoded frames as image content_parts (base64) so the asset is a first-class image
    # asset: visible across runs via the normal hydration path, unloadable like any asset, and
    # re-loadable by fetch_assets without re-decoding. The base64 lives in the asset record and is
    # emitted only as image_url (never as replayed message text), so the b64-as-text blowup can't
    # recur. Timestamps stay in metadata for labels/citations.
    content_parts = [
        {
            "type": "image",
            "media_type": "image/jpeg",
            "data_base64": base64.b64encode(b).decode(),
            "timestamp_sec": round(ts, 2),
        }
        for ts, b in frames
    ]
    asset = await _create_asset(
        ctx,
        tool_name="zoom_clip",
        kind="frames",
        title=f"Frames {start_sec:.0f}s-{end_sec:.0f}s" if media.kind == "video" else "Image",
        content_text=f"{len(frames_info)} frame(s) from media {media_id} at "
        + ", ".join(f"{f['timestamp_sec']:.1f}s" for f in frames_info),
        content_parts=content_parts,
        metadata={
            "media_id": media_id,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "frame_count": len(frames_info),
            "frames": frames_info,
        },
    )
    ref = AssetStore.llm_ref(asset)
    await _emit(
        ctx,
        "tool_call_completed",
        {
            "tool": "zoom_clip",
            "media_id": media_id,
            "frame_count": len(frames_info),
            "asset_ref": ref,
            "frames": frames_info,
        },
    )
    # In-run: metadata dict first, then one inline image per decoded frame (the loop relocates the
    # images into a user message so the model sees them this run). The same frames are persisted in
    # the asset above (content_parts) for cross-run hydration and fetch_assets — no re-decode.
    return [
        {
            "asset_ref": ref,
            "frame_count": len(frames_info),
            "frames": frames_info,
        },
        *binary_images,
    ]


# ── Helpers ───────────────────────────────────────────────────────────────────


async def _emit(ctx: RunContext[BaseAgentDeps], event_type: str, payload: dict) -> None:
    await ctx.deps.emit_event(event_type, payload)


async def _create_asset(
    ctx: RunContext[BaseAgentDeps],
    *,
    tool_name: str,  # noqa: ARG001 — kept for call-site clarity; persistence is dispatcher's job
    kind: str,
    title: str,
    content_text: str | None = None,
    content_parts: list | None = None,
    metadata: dict,
):
    """Create a durable AssetRecord for a production tool.

    Does NOT persist the tool_result MessageRecord. The dispatcher handles that via
    ctx.deps.persist_tool_result for any tool with runtime_persisted=True. When the
    tool's return dict contains asset_ref, the dispatcher passes it to the persist
    callback which resolves the ref and attaches the asset_id to the message.

    Production tools are registered with runtime_persisted=True, creates_asset=True.
    """
    async with ctx.deps.session_factory() as session:
        repo = ThreadRepository(session)
        run = await repo.get_run(ctx.deps.run_id)
        if run is None:
            raise ValueError(f"Run {ctx.deps.run_id} not found")
        asset = await AssetStore(repo).create_asset(
            run=run,
            kind=kind,
            title=title,
            content_text=content_text,
            content_parts=content_parts or [],
            metadata=metadata,
            visibility="run" if run.parent_run_id else "thread",
        )
    return asset


# Nanoid alphabet — letters, digits, underscore, hyphen. Max 32 chars for safety.
_SAFE_ID_RE = _re.compile(r"^[A-Za-z0-9_-]{1,32}$")


def _safe_media_id(mid: str) -> bool:
    """Return True if the ID is a safe nanoid that can be interpolated into a Milvus expression."""
    return bool(_SAFE_ID_RE.match(mid))


def _safe_term(term: str) -> str | None:
    """Sanitise a search term for interpolation into a Milvus TEXT_MATCH expression.

    Reject (don't escape) the characters that could break out of the quoted string literal —
    double quote and backslash — and require non-empty content. Mirrors _safe_media_id's
    reject-don't-escape posture."""
    t = (term or "").strip()
    if not t or '"' in t or "\\" in t:
        return None
    return t


def _milvus_expr(
    media_ids: list[str],
    *,
    start_sec: float | None,
    end_sec: float | None,
) -> str:
    # IDs come from scope_snapshot (server-controlled), but guard anyway against
    # any future path where an unvalidated string reaches here.
    safe_ids = [mid for mid in media_ids if _safe_media_id(mid)]
    if not safe_ids:
        # Return an expression that matches nothing rather than an invalid one.
        return 'media_id == "__no_match__"'
    if len(safe_ids) == 1:
        expr = f'media_id == "{safe_ids[0]}"'
    else:
        ids = ", ".join(f'"{mid}"' for mid in safe_ids)
        expr = f"media_id in [{ids}]"
    if start_sec is not None:
        expr += f" and end_sec > {start_sec}"
    if end_sec is not None:
        expr += f" and start_sec < {end_sec}"
    return expr


def _join_words(words: list[dict], anchor_step_sec: int = 15) -> str:
    """Join words into transcript text with inline [t=Ns] timestamp anchors every
    ~anchor_step_sec, so a citation can resolve to sub-segment precision. Word timings are
    already loaded; this only changes rendering."""
    out: list[str] = []
    next_anchor: int | None = None
    for w in words:
        t = float(w.get("start_sec", 0) or 0)
        if next_anchor is None:
            next_anchor = int(t // anchor_step_sec) * anchor_step_sec
            out.append(f"[t={next_anchor}s]")
        while t >= next_anchor + anchor_step_sec:
            next_anchor += anchor_step_sec
            out.append(f"[t={next_anchor}s]")
        out.append(str(w.get("word", "")))
    return " ".join(out)


def _format_segments(segments: list[dict]) -> str:
    lines: list[str] = []
    for seg in segments:
        header = (
            f"[{seg.get('start_sec', 0):.0f}s-{seg.get('end_sec', 0):.0f}s] "
            f"segment={seg.get('index')}"
        )
        summary = seg.get("segment_summary") or ""
        lines.append(f"{header}\n{summary}")
    return "\n\n".join(lines)


def _asset_tool_payload(asset, extra: dict | None = None, include_content: bool = True) -> dict:
    ref = AssetStore.llm_ref(asset)
    payload: dict = {
        "asset_ref": ref,
        "kind": asset.kind,
        "title": asset.title,
        "metadata": asset.record_metadata,
    }
    # include_content=False: the structured `extra` IS the inline evidence (e.g. search results),
    # so don't ALSO inline the asset's content_text — it would double the tokens. The full text
    # stays in the asset for fetch_assets recall.
    if include_content and asset.content_text is not None:
        payload["content_text"] = asset.content_text
    if asset.content_parts:
        payload["content_parts"] = content_parts_without_binary(asset.content_parts)
        if asset_image_parts(asset):
            payload["image_note"] = (
                f"This asset contains {len(asset_image_parts(asset))} image(s). "
                f'Call fetch_assets("{ref}") to view them inline.'
            )
    if extra:
        payload.update(extra)
    return payload
