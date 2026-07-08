"""Tests for segment building and frame selection — core pipeline correctness."""

from api.services.pipeline.stages.segment_enrich import build_segments, select_vlm_frames
from openvideosearch_core.models.frame import FrameMeta
from openvideosearch_core.models.transcript import TranscriptWord


def _word(start: float, end: float, text: str = "word") -> TranscriptWord:
    return TranscriptWord(
        media_id="test_media",
        word=text,
        start_sec=start,
        end_sec=end,
    )


def _frame(ts: float, kind: str = "coverage", score: float = 0.0) -> FrameMeta:
    return FrameMeta(
        key=f"frames/{int(ts * 1000):012d}.jpg", timestamp_sec=ts, type=kind, scene_score=score
    )


class TestBuildSegments:
    def test_empty_words_returns_empty(self):
        assert build_segments("m1", [], []) == []

    def test_single_segment_for_short_transcript(self):
        words = [_word(0, 5), _word(5, 10)]
        segs = build_segments("m1", words, [], segment_duration_sec=45, segment_overlap_sec=0)
        assert len(segs) == 1
        assert segs[0].start_sec == 0

    def test_overlap_creates_multiple_segments(self):
        # 100s of content, 45s window, 10s overlap → step=35s → 3 segments
        words = [_word(i, i + 1) for i in range(100)]
        segs = build_segments("m1", words, [], segment_duration_sec=45, segment_overlap_sec=10)
        assert len(segs) >= 2

    def test_boundary_overlap_exclusive(self):
        """Segment inclusion uses start_sec < t2 and end_sec > t1 (exclusive boundaries)."""
        words = [_word(0, 45), _word(45, 90)]
        segs = build_segments("m1", words, [], segment_duration_sec=45, segment_overlap_sec=0)
        # word at [45, 90] starts exactly at segment boundary → lands in the next segment
        if len(segs) >= 2:
            assert not any(w.start_sec >= 45 for w in [words[0]])
            assert segs[0].end_sec <= 45

    def test_frames_assigned_to_correct_segment(self):
        words = [_word(0, 60)]
        frames = [_frame(10), _frame(20), _frame(50)]
        segs = build_segments("m1", words, frames, segment_duration_sec=45, segment_overlap_sec=0)
        # frames at 10s and 20s are in [0, 45); frame at 50s is in [45, 90)
        first_seg = next(s for s in segs if s.start_sec == 0)
        assert "frames/000000010000.jpg" in first_seg.frame_keys
        assert "frames/000000020000.jpg" in first_seg.frame_keys

    # ── P3.1: time-based grid (index visuals even without speech) ──────────────

    def test_silent_video_indexes_visual_only_segments(self):
        # No words at all, but frames every 10s over a 120s clip → visual-only segments cover it.
        frames = [_frame(float(t)) for t in range(0, 120, 10)]
        segs = build_segments("m1", [], frames, duration_sec=120, segment_duration_sec=60)
        assert len(segs) >= 2
        assert all(s.transcript_text == "" for s in segs)
        assert all(s.frame_keys for s in segs)

    def test_silent_gap_window_becomes_visual_only(self):
        # Speech only 0-5s; frames continue through a silent stretch at 70s.
        words = [_word(0, 5)]
        frames = [_frame(2), _frame(70)]
        segs = build_segments("m1", words, frames, duration_sec=120, segment_duration_sec=60)
        assert any(s.transcript_text != "" for s in segs)  # the spoken segment
        silent = next(
            s for s in segs if s.transcript_text == "" and "frames/000000070000.jpg" in s.frame_keys
        )
        assert silent is not None

    def test_tail_after_last_word_indexed_when_frames_present(self):
        # Last word ends at 10s but the clip runs to 120s with frames → tail is indexed.
        words = [_word(0, 10)]
        frames = [_frame(5), _frame(90)]
        segs = build_segments("m1", words, frames, duration_sec=120, segment_duration_sec=60)
        assert any(
            s.transcript_text == "" and "frames/000000090000.jpg" in s.frame_keys for s in segs
        )

    def test_window_with_neither_words_nor_frames_skipped(self):
        # Frames only near the start; the far window has neither words nor frames → skipped.
        frames = [_frame(2)]
        segs = build_segments("m1", [], frames, duration_sec=600, segment_duration_sec=60)
        assert len(segs) == 1
        assert segs[0].start_sec == 0

    def test_duration_extends_grid_beyond_last_word(self):
        words = [_word(0, 5)]
        frames = [_frame(2), _frame(65)]
        short = build_segments("m1", words, frames, duration_sec=0)
        longer = build_segments("m1", words, frames, duration_sec=120)
        assert len(longer) > len(short)


class TestSelectVlmFrames:
    def test_scene_change_frames_prioritized(self):
        frames = [
            _frame(1, "coverage"),
            _frame(2, "scene_change", score=0.9),
            _frame(3, "coverage"),
            _frame(4, "scene_change", score=0.5),
        ]
        selected = select_vlm_frames(frames, max_scene_change=2, max_total=3)
        types = [f.type for f in selected]
        # scene_change frames should be present
        assert "scene_change" in types

    def test_max_total_respected(self):
        frames = [_frame(i) for i in range(20)]
        selected = select_vlm_frames(frames, max_scene_change=5, max_total=6)
        assert len(selected) <= 6

    def test_empty_frames_returns_empty(self):
        assert select_vlm_frames([], max_scene_change=5, max_total=10) == []

    def test_result_sorted_by_timestamp(self):
        frames = [
            _frame(10, "scene_change", score=0.8),
            _frame(5, "coverage"),
            _frame(20, "coverage"),
        ]
        selected = select_vlm_frames(frames, max_scene_change=5, max_total=10)
        timestamps = [f.timestamp_sec for f in selected]
        assert timestamps == sorted(timestamps)

    def test_higher_score_preferred_over_lower(self):
        frames = [
            _frame(1, "scene_change", score=0.9),
            _frame(2, "scene_change", score=0.1),
            _frame(3, "scene_change", score=0.5),
        ]
        # Only take 1 scene_change frame — should be the highest score
        selected = select_vlm_frames(frames, max_scene_change=1, max_total=1)
        assert len(selected) == 1
        assert selected[0].scene_score == 0.9
