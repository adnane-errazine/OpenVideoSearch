"""Image caption stage — one VLM call producing a description + OCR transcription.

An image is modeled as a single-frame, single-segment medium:
  - The image itself is the one "frame" (so zoom_clip can surface it).
  - The VLM caption (visual description + verbatim on-image text) is the one
    segment's search_text and becomes the global_summary.
No transcode, ASR, or frame-extraction stages run for images.
"""

import json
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
from openvideosearch_core.storage_paths import frame_manifest_key

logger = logging.getLogger(__name__)

_IMAGE_PROMPT = """\
You are analyzing a single image to make it searchable and answerable. Produce a \
thorough, factual description in plain prose.

Cover, in this order:
1. Visual content — the main subjects, objects, people, scene, setting, actions, \
notable colors, and composition.
2. On-image text — transcribe VERBATIM every piece of text visible in the image \
(signs, captions, UI labels, handwriting, documents, slides, screenshots, receipts, \
memes). Be complete and accurate; this is OCR.
3. Notable details — appearance and expressions of people, brands, logos, locations, \
and any time/date cues.

Write one to three paragraphs. No markdown, no preamble, no headings."""


async def run_caption_image_stage(
    media_id: str,
    image_s3_key: str,
    vlm: VLMBackend,
    storage: StorageBackend,
) -> tuple[list[Segment], str]:
    """Caption an image with the VLM. Returns (segments, caption).

    The single segment carries the caption as both segment_summary and search_text.
    A one-entry frame manifest is written for thumbnailing; zoom_clip serves the image
    itself from its source key.
    """
    image_bytes = await storage.get(image_s3_key)

    content = [{"type": "text", "text": _IMAGE_PROMPT}, image_content_block(image_bytes)]
    messages: list[Message] = [{"role": "user", "content": content}]
    response = await vlm.chat(
        messages, max_tokens=get_settings().vlm_ingestion_max_output_tokens, temperature=0.2
    )
    caption = message_text(response)

    # The image is its own single frame — timestamp 0, treated as a scene change so
    # frame selection and thumbnail logic pick it.
    manifest = [
        FrameMeta(key=image_s3_key, timestamp_sec=0.0, type="scene_change", scene_score=1.0)
    ]
    manifest_bytes = json.dumps([m.model_dump() for m in manifest]).encode()
    await storage.put(frame_manifest_key(media_id), manifest_bytes, "application/json")

    segment = Segment(
        media_id=media_id,
        index=0,
        start_sec=0.0,
        end_sec=0.0,
        transcript_text="",
        frame_keys=[image_s3_key],
        segment_summary=caption,
        search_text=caption,
    )
    logger.info("Captioned image media_id=%s (%d chars)", media_id, len(caption))
    return [segment], caption
