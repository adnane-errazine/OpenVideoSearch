"""Stage 6 — Hierarchical video summary.

Builds a `VideoSummary` from the segment_summaries produced by stage 4.
Algorithm:

  1. Group segments into time-based windows (video_summary_window_sec).
     LLM-summarize each → leaf window summaries. These are a stage-internal
     scaffold for the collapse below — never persisted, never exposed.

  2. While the number of items exceeds video_summary_target_fanin, split into
     roughly-equal count-based chunks and LLM-summarize each. Repeat until
     we're down to <= target_fanin items. These super-window summaries are
     scratch — never persisted, never exposed.

  3. Collapse the surviving items into the global_summary.

  4. Separately, build semantic chapters over all segments (bounded/hierarchical
     so it scales to long media) — the persisted, agent-facing navigation map.

The prompt's visible target is input_tokens * output_ratio, clamped [min, max], so the LLM can
self-pace. The API token cap is the flat ingestion ceiling (vlm_ingestion_max_output_tokens),
set well above that target so a reasoning model has room to think without truncating to empty.
"""

import asyncio
import json
import logging
import math

import tiktoken
from openvideosearch_core.backends.storage import StorageBackend
from openvideosearch_core.backends.vlm import Message, VLMBackend, message_text
from openvideosearch_core.config import Settings, get_settings
from openvideosearch_core.models.segment import Segment
from openvideosearch_core.models.video_summary import Chapter, VideoSummary, WindowSummary
from openvideosearch_core.storage_paths import summary_key

logger = logging.getLogger(__name__)


# ── Prompts ────────────────────────────────────────────────────────────────────

_WINDOW_PROMPT = """\
You are summarizing one window of a longer video. The window spans \
[{start_min:.1f}m - {end_min:.1f}m] ({duration_min:.1f} minutes).

Below are segment-level summaries (each already grounded in transcript and visual \
evidence). Your job is to produce a faithful window summary \
that preserves the important topics, transitions, visual highlights, \
and any notable events.

Target output size: ~{target_tokens} tokens (~{target_words} words). Be proportional \
to the input — do not pad short input, do not over-compress long input. Be specific: \
include relevant timestamps where they matter.

SEGMENT SUMMARIES:
{content}"""

_MERGE_PROMPT = """\
You are merging {n} consecutive sub-summaries of a video into one coherent summary. \
These sub-summaries are already distilled; preserve their information faithfully \
without re-inventing structure.

Target output size: ~{target_tokens} tokens (~{target_words} words). Be proportional \
to the input.

SUB-SUMMARIES:
{content}"""

_GLOBAL_PROMPT = """\
You are producing the final video-level summary. Below are the highest-level \
sub-summaries of the entire video, in chronological order. Synthesize them into a \
single coherent global summary that captures what the video is about, its main \
arc, key takeaways, and any notable events.

Target output size: ~{target_tokens} tokens (~{target_words} words). Be proportional \
to the input.

INPUT:
{content}"""

_CHAPTERS_PROMPT = """\
You are creating a chapter list (like YouTube chapters) for a recording. Below are \
timestamped segment summaries in chronological order. Group consecutive segments into \
coherent CHAPTERS at topic boundaries — a new chapter begins when the topic changes. \
Use as many chapters as the content needs; a short or single-topic recording may be one chapter.

Output ONLY a JSON array (no preamble, no code fences), one object per chapter:
[{{"start_sec": 0.0, "end_sec": 95.0, "title": "<= 8 words", "gist": "<= 20 words: what happens"}}]

Rules:
- The first chapter's start_sec is 0; chapters are contiguous and chronological.
- The last chapter's end_sec is the end of the final segment.
- title is a short topic label; gist is one line that lets a reader judge relevance.

SEGMENT SUMMARIES:
{content}"""


# ── Token accounting ──────────────────────────────────────────────────────────


def _encoder():
    try:
        return tiktoken.get_encoding("o200k_base")
    except Exception:
        return tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str, enc) -> int:
    if not text:
        return 0
    return len(enc.encode(text))


def _calc_max_output_tokens(input_tokens: int, settings: Settings) -> int:
    target = int(input_tokens * settings.video_summary_output_ratio)
    return max(
        settings.video_summary_min_output_tokens,
        min(target, settings.video_summary_max_output_tokens),
    )


# ── Grouping ──────────────────────────────────────────────────────────────────


def _group_segments_into_time_windows(
    segments: list[Segment], window_sec: int
) -> list[list[Segment]]:
    """Time-based grouping. Each window covers [k*W, (k+1)*W) seconds."""
    if not segments:
        return []
    groups: dict[int, list[Segment]] = {}
    for seg in segments:
        # Use segment midpoint to decide which window it belongs to.
        midpoint = (seg.start_sec + seg.end_sec) / 2.0
        bucket = int(midpoint // window_sec)
        groups.setdefault(bucket, []).append(seg)
    return [groups[k] for k in sorted(groups.keys())]


def _split_into_roughly_equal_chunks(items: list, max_size: int) -> list[list]:
    """For 18 items with max_size=15, returns groups of [9, 9] (not [15, 3])."""
    if not items:
        return []
    n_groups = math.ceil(len(items) / max_size)
    group_size = math.ceil(len(items) / n_groups)
    return [items[i : i + group_size] for i in range(0, len(items), group_size)]


# ── LLM calls ─────────────────────────────────────────────────────────────────


async def _llm_call(vlm: VLMBackend, prompt: str, max_tokens: int) -> str:
    # max_tokens is the API token cap (thinking + visible). Callers pass the flat ingestion cap
    # (vlm_ingestion_max_output_tokens), which sits well above the prompt's proportional visible
    # target so a reasoning model has room to think — without this headroom gemini-*-flash with
    # reasoning_effort exhausts the budget thinking and returns an empty (truncated) summary.
    messages: list[Message] = [{"role": "user", "content": prompt}]
    response = await vlm.chat(messages, max_tokens=max_tokens, temperature=0.2)
    return message_text(response)


async def _summarize_window(
    segments: list[Segment], vlm: VLMBackend, settings: Settings, enc
) -> WindowSummary:
    start_sec = min(s.start_sec for s in segments)
    end_sec = max(s.end_sec for s in segments)

    content_lines = []
    for s in segments:
        text = s.segment_summary or s.transcript_text[:400]
        content_lines.append(f"[{s.start_sec:.0f}s - {s.end_sec:.0f}s] {text}")
    content = "\n\n".join(content_lines)

    input_tokens = _count_tokens(content, enc) + 200  # prompt envelope
    target = _calc_max_output_tokens(input_tokens, settings)

    prompt = _WINDOW_PROMPT.format(
        start_min=start_sec / 60.0,
        end_min=end_sec / 60.0,
        duration_min=(end_sec - start_sec) / 60.0,
        target_tokens=target,
        target_words=int(target * 0.75),
        content=content,
    )

    summary = await _llm_call(vlm, prompt, settings.vlm_ingestion_max_output_tokens)
    return WindowSummary(start_sec=start_sec, end_sec=end_sec, summary=summary.strip())


async def _summarize_merge(
    sub_summaries: list[str], vlm: VLMBackend, settings: Settings, enc
) -> str:
    # Drop blank inputs (a window/sub-summary the model returned empty for, e.g. a safety block)
    # so they neither inject empty separators nor leave the merge with nothing to summarize.
    parts = [s for s in sub_summaries if s.strip()]
    if not parts:
        return ""
    content = "\n\n---\n\n".join(parts)
    input_tokens = _count_tokens(content, enc) + 200
    target = _calc_max_output_tokens(input_tokens, settings)

    prompt = _MERGE_PROMPT.format(
        n=len(sub_summaries),
        target_tokens=target,
        target_words=int(target * 0.75),
        content=content,
    )
    return (await _llm_call(vlm, prompt, settings.vlm_ingestion_max_output_tokens)).strip()


async def _summarize_global(
    sub_summaries: list[str], vlm: VLMBackend, settings: Settings, enc
) -> str:
    # Never synthesize from an empty INPUT — that is what makes the model reply conversationally
    # ("you haven't provided the sub-summaries yet…"). Drop blanks; if nothing survives, return "".
    parts = [s for s in sub_summaries if s.strip()]
    if not parts:
        return ""
    content = "\n\n---\n\n".join(parts)
    input_tokens = _count_tokens(content, enc) + 200
    target = _calc_max_output_tokens(input_tokens, settings)

    prompt = _GLOBAL_PROMPT.format(
        target_tokens=target,
        target_words=int(target * 0.75),
        content=content,
    )
    return (await _llm_call(vlm, prompt, settings.vlm_ingestion_max_output_tokens)).strip()


# Keep each chapter-generation call's input within a safe budget so the pass can't overflow the
# model context on very long media. ~12K tokens matches the merge fan-in budget (see config).
_CHAPTER_INPUT_TOKEN_BUDGET = 12_000


def _chunk_segments_for_chapters(segments: list[Segment], enc) -> list[list[Segment]]:
    """Greedily group consecutive segments so each group's chapter prompt fits the budget."""
    groups: list[list[Segment]] = []
    current: list[Segment] = []
    current_tokens = 0
    for s in segments:
        line_tokens = _count_tokens(s.segment_summary or s.transcript_text[:200], enc) + 12
        if current and current_tokens + line_tokens > _CHAPTER_INPUT_TOKEN_BUDGET:
            groups.append(current)
            current, current_tokens = [], 0
        current.append(s)
        current_tokens += line_tokens
    if current:
        groups.append(current)
    return groups


async def _chapters_for_segments(
    segments: list[Segment], vlm: VLMBackend, settings: Settings
) -> list[Chapter]:
    """One LLM pass over a (bounded) run of segments → topic chapters within their span.

    Returns parsed chapters (possibly empty); the caller supplies any fallback."""
    content = "\n".join(
        f"[{s.start_sec:.0f}s - {s.end_sec:.0f}s] {s.segment_summary or s.transcript_text[:200]}"
        for s in segments
    )
    raw = await _llm_call(
        vlm, _CHAPTERS_PROMPT.format(content=content), settings.vlm_ingestion_max_output_tokens
    )
    cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.warning("Chapter pass returned invalid JSON: %s", exc)
        return []

    chapters: list[Chapter] = []
    for entry in data if isinstance(data, list) else []:
        try:
            chapters.append(
                Chapter(
                    start_sec=float(entry["start_sec"]),
                    end_sec=float(entry["end_sec"]),
                    title=str(entry.get("title", "")).strip(),
                    gist=str(entry.get("gist", "")).strip(),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return chapters


def _stitch_chapters(chapters: list[Chapter], start_sec: float, end_sec: float) -> list[Chapter]:
    """Order chapters and force a contiguous, gap-free chronological cover of [start, end].

    Per-chunk chapters are already consecutive; this only repairs boundaries (each chapter
    starts where the previous ended; the last reaches end_sec) and drops degenerate spans."""
    out: list[Chapter] = []
    for ch in sorted(chapters, key=lambda c: c.start_sec):
        s = start_sec if not out else out[-1].end_sec
        if ch.end_sec <= s:
            continue  # fully behind the cursor — fold away
        out.append(Chapter(start_sec=s, end_sec=ch.end_sec, title=ch.title, gist=ch.gist))
    if out:
        last = out[-1]
        out[-1] = Chapter(
            start_sec=last.start_sec, end_sec=end_sec, title=last.title, gist=last.gist
        )
    return out


async def _build_chapters(
    segments: list[Segment], vlm: VLMBackend, settings: Settings, enc
) -> list[Chapter]:
    """Semantic topic chapters spanning the whole recording.

    Boundaries land on segment edges (good enough for navigation; the agent refines with
    read_span/zoom_clip). To scale to 10h+ media without overflowing the model context, the
    segments are chunked to a bounded input size, chaptered per chunk (in parallel), then
    stitched into one contiguous chronological list. A normal-length recording is a single
    chunk — one pass. Degrades to a single full-recording chapter when nothing usable returns."""
    start_sec = min(s.start_sec for s in segments)
    end_sec = max(s.end_sec for s in segments)
    fallback = [Chapter(start_sec=start_sec, end_sec=end_sec, title="Full recording", gist="")]

    groups = _chunk_segments_for_chapters(segments, enc)
    if len(groups) == 1:
        parsed = await _chapters_for_segments(groups[0], vlm, settings)
        return _stitch_chapters(parsed, start_sec, end_sec) or fallback

    per_group = await asyncio.gather(*[_chapters_for_segments(g, vlm, settings) for g in groups])
    chapters = [c for group_chapters in per_group for c in group_chapters]
    return _stitch_chapters(chapters, start_sec, end_sec) or fallback


# ── Stage entry point ────────────────────────────────────────────────────────


async def run_video_summary_stage(
    media_id: str,
    segments: list[Segment],
    duration_sec: float,
    vlm: VLMBackend,
    storage: StorageBackend,
) -> VideoSummary:
    """Build hierarchical VideoSummary from segments, persist to S3, return it."""
    settings = get_settings()
    enc = _encoder()

    if not segments:
        result = VideoSummary(media_id=media_id, duration_sec=duration_sec)
        await _persist(media_id, result, storage)
        return result

    # Level 1: time-based grouping → leaf window summaries. Windows are independent, so
    # summarize them in parallel (gather preserves order). These leaves are the stage-internal
    # scaffold for the global collapse — built here, never persisted.
    level_1_groups = _group_segments_into_time_windows(segments, settings.video_summary_window_sec)
    window_summaries: list[WindowSummary] = list(
        await asyncio.gather(
            *[_summarize_window(group, vlm, settings, enc) for group in level_1_groups]
        )
    )

    # Level 2+: count-based recursive merge until <= target_fanin items. Each level's merges are
    # independent → parallel; levels stay sequential (each consumes the previous level's output).
    current = [ws.summary for ws in window_summaries]
    while len(current) > settings.video_summary_target_fanin:
        groups = _split_into_roughly_equal_chunks(
            current, max_size=settings.video_summary_target_fanin
        )
        current = list(
            await asyncio.gather(*[_summarize_merge(g, vlm, settings, enc) for g in groups])
        )

    # Final: if only one summary remains, it is already the global summary.
    # Calling _summarize_global on a single item would be a redundant LLM call.
    if len(current) == 1:
        global_summary = current[0]
    else:
        global_summary = await _summarize_global(current, vlm, settings, enc)

    chapters = await _build_chapters(segments, vlm, settings, enc)

    result = VideoSummary(
        media_id=media_id,
        duration_sec=duration_sec,
        global_summary=global_summary,
        chapters=chapters,
    )
    await _persist(media_id, result, storage)
    return result


async def persist_summary(media_id: str, summary: VideoSummary, storage: StorageBackend) -> None:
    """Public: write a VideoSummary to storage. Used by kinds that build it directly."""
    await _persist(media_id, summary, storage)


async def _persist(media_id: str, summary: VideoSummary, storage: StorageBackend) -> None:
    await storage.put(
        summary_key(media_id), summary.model_dump_json(indent=2).encode(), "application/json"
    )
