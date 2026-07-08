"""Stage 4 — Segment & Enrich: build segments from transcript, then enrich with VLM."""

import asyncio
import logging

from openvideosearch_core.backends.storage import StorageBackend
from openvideosearch_core.backends.vlm import (
    Message,
    VLMBackend,
    image_content_block,
    message_text,
)
from openvideosearch_core.config import get_settings
from openvideosearch_core.models.frame import FrameMeta
from openvideosearch_core.models.segment import Segment
from openvideosearch_core.models.transcript import TranscriptWord

logger = logging.getLogger(__name__)


# ── Phase A: Segmentation (text-only, no VLM) ────────────────────────────────


def build_segments(
    media_id: str,
    words: list[TranscriptWord],
    frame_manifest: list[FrameMeta],
    duration_sec: float = 0.0,
    segment_duration_sec: int | None = None,
    segment_overlap_sec: int | None = None,
) -> list[Segment]:
    """Build overlapping segments on a time-based grid over the full media duration.

    The grid spans 0 → max(duration_sec, last word end), so visuals are indexed even where
    speech is absent — silent videos, silent stretches inside a spoken video, and the tail
    after the last word. A window is kept if it has speech OR at least one frame; a window
    with neither is skipped. Visual-only windows get transcript_text="" and are described by
    the VLM from their frames. Each segment stores its transcript and overlapping frame keys
    (frame-type selection happens in enrichment)."""
    settings = get_settings()
    duration = segment_duration_sec or settings.segment_duration_sec
    overlap = segment_overlap_sec or settings.segment_overlap_sec
    step = duration - overlap

    last_word_end = words[-1].end_sec if words else 0.0
    end_time = max(duration_sec, last_word_end)
    if end_time <= 0:
        return []

    segments: list[Segment] = []
    start = 0.0
    index = 0

    while start < end_time:
        end = start + duration
        seg_words = [w for w in words if w.start_sec < end and w.end_sec > start]
        seg_frames = _frames_in_range(frame_manifest, start, end)

        # Skip only truly empty windows (no speech and no frames to describe). A window with
        # frames but no words becomes a visual-only segment (transcript_text="").
        if not seg_words and not seg_frames:
            start += step
            continue

        segments.append(
            Segment(
                media_id=media_id,
                index=index,
                start_sec=start,
                end_sec=min(end, end_time),
                transcript_text=" ".join(w.word for w in seg_words),
                frame_keys=[f.key for f in seg_frames],
            )
        )
        index += 1
        start += step

    return segments


def _frames_in_range(
    frame_manifest: list[FrameMeta], t1_sec: float, t2_sec: float
) -> list[FrameMeta]:
    """Filter frame manifest to entries within [t1_sec, t2_sec)."""
    return [f for f in frame_manifest if t1_sec <= f.timestamp_sec < t2_sec]


# ── Frame selection for VLM input ────────────────────────────────────────────


def select_vlm_frames(
    segment_frames: list[FrameMeta],
    *,
    max_scene_change: int,
    max_total: int,
) -> list[FrameMeta]:
    """Select frames for VLM enrichment, prioritizing visually significant scene-changes.

    Algorithm:
      1. Rank scene-change frames by scene_score descending (90% cut > 31% cut).
      2. Take up to `max_scene_change` of those.
      3. remaining = max_total - len(scene_taken).
      4. If remaining > 0: take `remaining` coverage frames evenly spaced over the segment.
      5. Return merged list sorted by timestamp (chronological for the VLM prompt).
    """
    scene = [f for f in segment_frames if f.type == "scene_change"]
    coverage = [f for f in segment_frames if f.type == "coverage"]

    # Rank by visual significance: a 90% scene change is more informative than a 31% one.
    # After selecting the top N by score, sort back to chronological for the VLM prompt.
    scene_taken = sorted(scene, key=lambda f: f.scene_score, reverse=True)[:max_scene_change]
    remaining = max_total - len(scene_taken)

    coverage_taken: list[FrameMeta] = []
    if remaining > 0 and coverage:
        if len(coverage) <= remaining:
            coverage_taken = coverage
        else:
            step = len(coverage) / remaining
            coverage_taken = [coverage[int(i * step)] for i in range(remaining)]

    return sorted(scene_taken + coverage_taken, key=lambda f: f.timestamp_sec)


# ── Phase B: Enrichment (VLM visual understanding) ───────────────────────────

_ENRICH_PROMPT = """\
You are analyzing a segment of a video. You will see frames from this segment along with \
the transcript of what is being said.

## Context
- This segment covers [{start:.0f}s - {end:.0f}s] of the video.
- Frame timestamps tell you when each frame was captured.
- The surrounding transcript (before/after this segment) is provided for narrative context. \
The segment you are analyzing is marked with [SEGMENT START] and [SEGMENT END].

## Surrounding transcript (for context)
{surrounding_transcript}

## Segment transcript
[SEGMENT START]
{segment_transcript}
[SEGMENT END]

## Frame timestamps
{frame_timestamps}

## Your task
Write a faithful, factual account of what is visually happening in this segment and how it \
relates to what is being said. Cover, when present:

1. On-screen text — transcribe VERBATIM every readable piece of text in the frames (slides, \
code, signs, captions, lower-thirds, UI labels, documents, handwriting). This is OCR: be exact. \
Mark text that is only partially legible rather than guessing at it.
2. People & delivery — when people are visible, report factually: how many and their apparent \
roles, facial expressions, posture, gestures, gaze/eye-contact, and visible energy or nervousness. \
Describe only what is observable; do not infer inner feelings beyond the visuals.
3. Time-anchored observations — tie visual events to the frame timestamps above, e.g. \
"at ~73s the slide changes", so the summary supports precise citation.
4. Setting & objects — the scene/location cues, notable objects, and any brands or logos.

Relate the visuals to the transcript (agreement, contradiction, or detail they add). Be specific \
and factual — no interpretation beyond the evidence, and no markdown. Length follows information, \
not a target: capture ALL on-screen text and every visual fact that could answer a question, then \
stop. A static talking-head or simple scene needs only a few sentences — do not narrate routine \
gestures or posture frame by frame. Reserve longer descriptions (up to ~350 words) for genuinely \
dense visuals like slides, diagrams, charts, or text-heavy screens."""


async def enrich_segments(
    segments: list[Segment],
    words: list[TranscriptWord],
    frame_manifest: list[FrameMeta],
    vlm: VLMBackend,
    storage: StorageBackend,
) -> list[Segment]:
    """Phase B: enrich each segment with VLM visual understanding.

    Frames are selected per-segment with scene-change priority + coverage fill,
    bounded by caption_max_scene_change_frames and caption_max_frames settings.
    Calls are parallelized across segments.
    """
    if not segments:
        return segments

    settings = get_settings()
    context_sec = settings.enrich_transcript_context_sec
    max_sc = settings.caption_max_scene_change_frames
    max_total = settings.caption_max_frames
    max_tokens = settings.vlm_ingestion_max_output_tokens

    # Build a key -> FrameMeta lookup for the segment's frames so we can recover type info
    manifest_by_key = {f.key: f for f in frame_manifest}

    # Cap concurrent VLM calls: one call per segment, so a long video would otherwise fire
    # hundreds at once and trip provider rate limits whose backoff serializes them the slow way.
    sem = asyncio.Semaphore(settings.enrich_vlm_concurrency)

    async def _bounded(seg: Segment) -> Segment:
        async with sem:
            return await _enrich_one_segment(
                seg,
                words,
                manifest_by_key,
                vlm,
                storage,
                context_sec,
                max_sc,
                max_total,
                max_tokens,
            )

    # Each VLM call already retries transient endpoint errors (429/5xx/network) in the backend,
    # so an exception that survives to here is a real failure. Fail loud — no silent fallback to
    # an empty summary, and no marking the media "ready" with missing visual understanding.
    enriched = await asyncio.gather(*[_bounded(seg) for seg in segments], return_exceptions=True)
    failures: list[str] = []
    for i, result in enumerate(enriched):
        if isinstance(result, Exception):
            failures.append(
                f"segment {segments[i].index} "
                f"[{segments[i].start_sec:.0f}-{segments[i].end_sec:.0f}s]: {result}"
            )
        else:
            segments[i] = result
    if failures:
        raise RuntimeError(
            f"VLM enrichment failed for {len(failures)}/{len(segments)} segment(s) after retries. "
            f"First failure — {failures[0]}"
        )

    # Build search_text for all segments (every segment is enriched at this point). Visual-only
    # segments have no transcript, so their search_text is the summary alone — no leading separator.
    for seg in segments:
        if seg.transcript_text and seg.segment_summary:
            seg.search_text = f"{seg.transcript_text}\n---\n{seg.segment_summary}"
        else:
            seg.search_text = seg.segment_summary or seg.transcript_text

    return segments


async def _enrich_one_segment(
    segment: Segment,
    words: list[TranscriptWord],
    manifest_by_key: dict[str, FrameMeta],
    vlm: VLMBackend,
    storage: StorageBackend,
    context_sec: int,
    max_sc: int,
    max_total: int,
    max_tokens: int = 1024,
) -> Segment:
    """Build multimodal prompt for one segment and call the VLM."""
    # Surrounding transcript for context
    ctx_start = max(0.0, segment.start_sec - context_sec)
    ctx_end = segment.end_sec + context_sec
    ctx_words = [w for w in words if w.start_sec < ctx_end and w.end_sec > ctx_start]

    before_words = [w for w in ctx_words if w.end_sec <= segment.start_sec]
    after_words = [w for w in ctx_words if w.start_sec >= segment.end_sec]

    surrounding_parts = []
    if before_words:
        surrounding_parts.append(
            f"[Before, {ctx_start:.0f}s-{segment.start_sec:.0f}s]\n"
            f"{' '.join(w.word for w in before_words)}"
        )
    if after_words:
        surrounding_parts.append(
            f"[After, {segment.end_sec:.0f}s-{ctx_end:.0f}s]\n"
            f"{' '.join(w.word for w in after_words)}"
        )
    surrounding_transcript = (
        "\n\n".join(surrounding_parts) if surrounding_parts else "(no surrounding context)"
    )

    # Select frames with scene-change priority. Every key in segment.frame_keys comes from the
    # frame manifest (build_segments derives them from it), so the lookup always resolves.
    seg_meta = [manifest_by_key[k] for k in segment.frame_keys if k in manifest_by_key]
    selected = select_vlm_frames(seg_meta, max_scene_change=max_sc, max_total=max_total)

    # Frame timestamps description (includes type for VLM context)
    if selected:
        frame_ts_lines = [f"- Frame at {f.timestamp_sec:.1f}s ({f.type})" for f in selected]
        frame_timestamps = "\n".join(frame_ts_lines)
    else:
        frame_timestamps = "(no frames available)"

    prompt_text = _ENRICH_PROMPT.format(
        start=segment.start_sec,
        end=segment.end_sec,
        surrounding_transcript=surrounding_transcript,
        segment_transcript=segment.transcript_text.strip() or "(no speech in this segment)",
        frame_timestamps=frame_timestamps,
    )

    # Fetch frame bytes and build image blocks
    image_blocks: list[dict] = []
    if selected:
        frame_bytes_list = await asyncio.gather(
            *[storage.get(f.key) for f in selected], return_exceptions=True
        )
        for result in frame_bytes_list:
            if isinstance(result, Exception):
                logger.warning("Failed to fetch frame for enrichment: %s", result)
                continue
            image_blocks.append(image_content_block(result))

    # Build content: text prompt first, then image blocks
    content: list[dict] | str
    if image_blocks:
        content = [{"type": "text", "text": prompt_text}, *image_blocks]
    else:
        content = prompt_text

    messages: list[Message] = [{"role": "user", "content": content}]

    response = await vlm.chat(messages, max_tokens=max_tokens, temperature=0.2)
    visual_understanding = message_text(response)

    return segment.model_copy(update={"segment_summary": visual_understanding})


# ── Stage entry point ─────────────────────────────────────────────────────────


async def run_segment_enrich_stage(
    media_id: str,
    words: list[TranscriptWord],
    frame_manifest: list[FrameMeta],
    vlm: VLMBackend,
    storage: StorageBackend,
    duration_sec: float = 0.0,
) -> list[Segment]:
    """Stage 4 entry point (video): build segments (Phase A) then enrich with VLM (Phase B).

    duration_sec is the media's ground-truth length so the grid covers visual-only stretches
    (silent video, gaps, post-speech tail) that carry no transcript words."""
    segments = build_segments(media_id, words, frame_manifest, duration_sec=duration_sec)
    segments = await enrich_segments(segments, words, frame_manifest, vlm, storage)
    return segments


async def run_audio_segment_stage(
    media_id: str,
    words: list[TranscriptWord],
) -> list[Segment]:
    """Audio segmentation: build transcript-only segments, no VLM enrichment.

    search_text is the raw transcript text — no frames, no captioning. Cheap.
    """
    segments = build_segments(media_id, words, frame_manifest=[])
    for seg in segments:
        seg.search_text = seg.transcript_text
    return segments
