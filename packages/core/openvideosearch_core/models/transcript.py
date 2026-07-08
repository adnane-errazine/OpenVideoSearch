# packages/core/openvideosearch_core/models/transcript.py
"""TranscriptWord — one word with absolute timing. The canonical ASR output shape
(Whisper verbose_json / faster-whisper): word + timing only. No speaker (diarization is
a separate model OVS does not run) and no confidence (was dead, fabricated data).

`word` is a BARE token, stripped of leading/trailing whitespace. The whole pipeline
rebuilds readable text with `" ".join(w.word)` — segment building, read_span, and the
frontend — so a non-stripped word (faster-whisper returns a leading space) would
double-space every downstream view. Backends MUST strip.
"""

from pydantic import BaseModel


class TranscriptWord(BaseModel):
    media_id: str
    word: str
    start_sec: float
    end_sec: float
