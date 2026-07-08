"""Unit tests for the cloud-path ASR chunker — pure logic, no ffmpeg/network."""

from api.services.pipeline.stages.asr_chunking import (
    nearest_silence_midpoint,
    plan_cut_times,
    shift_words,
)
from openvideosearch_core.models.transcript import TranscriptWord


def _w(start: float, end: float, text: str = "word") -> TranscriptWord:
    return TranscriptWord(media_id="m", word=text, start_sec=start, end_sec=end)


class TestPlanCutTimes:
    def test_short_audio_no_cuts(self):
        assert plan_cut_times(duration=120.0, target_sec=600.0, silences=[]) == []

    def test_no_silence_hard_cuts_at_stride(self):
        assert plan_cut_times(duration=1500.0, target_sec=600.0, silences=[]) == [600.0, 1200.0]

    def test_snaps_to_nearby_silence(self):
        # silence around 590s is within ±120s of the 600s stride → cut at its midpoint
        cuts = plan_cut_times(duration=1300.0, target_sec=600.0, silences=[(588.0, 592.0)])
        assert abs(cuts[0] - 590.0) < 1e-6
        assert len(cuts) == 2  # second stride (1190) has no silence → hard cut

    def test_far_silence_ignored(self):
        # silence at 100s is outside the ±120s window around 600 → hard cut at 600
        assert plan_cut_times(duration=900.0, target_sec=600.0, silences=[(100.0, 104.0)]) == [
            600.0
        ]

    def test_silence_containing_stride_cuts_at_stride(self):
        cuts = plan_cut_times(duration=1300.0, target_sec=600.0, silences=[(595.0, 605.0)])
        assert cuts[0] == 600.0


class TestNearestSilenceMidpoint:
    def test_returns_none_when_far(self):
        assert nearest_silence_midpoint([(0.0, 1.0)], target=600.0, search=120.0) is None

    def test_picks_closest_interval(self):
        # (610,612) midpoint 611 is 11s from 600; (580,582) midpoint 581 is 19s → pick 611
        assert nearest_silence_midpoint([(580.0, 582.0), (610.0, 612.0)], 600.0, 120.0) == 611.0

    def test_cuts_at_target_when_inside_silence(self):
        assert nearest_silence_midpoint([(595.0, 605.0)], 600.0, 120.0) == 600.0


class TestShiftWords:
    def test_zero_offset_is_identity(self):
        words = [_w(0.0, 1.0)]
        assert shift_words(words, 0.0) is words

    def test_shifts_into_absolute_time(self):
        shifted = shift_words([_w(0.0, 1.0), _w(1.0, 2.0)], 600.0)
        assert (shifted[0].start_sec, shifted[0].end_sec) == (600.0, 601.0)
        assert (shifted[1].start_sec, shifted[1].end_sec) == (601.0, 602.0)
