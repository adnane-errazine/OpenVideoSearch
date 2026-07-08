"""Unit tests for Phase 2 retrieval/handoff logic (pure functions, no I/O).

Covers: read_span timestamp anchors (P2.4), find_mentions term sanitiser + snippet (P2.3),
and the SearcherHandoff serialization into agent_result content (P2.1).
"""

from api.services.agent.agent_executor import _serialize_handoff
from api.services.agent.video_agent_deps import Finding
from api.services.agent.video_retrieval_tools import (
    _join_words,
    _mention_snippet,
    _safe_term,
)


class TestSafeTerm:
    def test_plain_term_passes(self):
        assert _safe_term("kubernetes") == "kubernetes"

    def test_strips_whitespace(self):
        assert _safe_term("  non disclosure  ") == "non disclosure"

    def test_rejects_double_quote(self):
        assert _safe_term('foo"bar') is None

    def test_rejects_backslash(self):
        assert _safe_term("foo\\bar") is None

    def test_rejects_empty(self):
        assert _safe_term("") is None
        assert _safe_term("   ") is None


class TestJoinWordsAnchors:
    def test_prepends_anchor_at_span_start(self):
        words = [{"word": "hello", "start_sec": 2.0}, {"word": "world", "start_sec": 3.0}]
        out = _join_words(words)
        assert out.startswith("[t=0s] hello world")

    def test_emits_anchor_each_step(self):
        # words at 0, 16, 31 -> anchors at 0, 15, 30 (step=15)
        words = [
            {"word": "a", "start_sec": 0.0},
            {"word": "b", "start_sec": 16.0},
            {"word": "c", "start_sec": 31.0},
        ]
        out = _join_words(words)
        assert out == "[t=0s] a [t=15s] b [t=30s] c"

    def test_anchor_aligns_to_step_boundary(self):
        # first word at 73s -> first anchor at floor(73/15)*15 = 60
        words = [{"word": "x", "start_sec": 73.0}]
        assert _join_words(words) == "[t=60s] x"

    def test_empty_words(self):
        assert _join_words([]) == ""


class TestMentionSnippet:
    def test_window_around_first_occurrence(self):
        content = "the quick brown fox jumps over the lazy dog"
        snip = _mention_snippet(content, "fox", window=5)
        assert "fox" in snip
        assert snip.startswith("…")  # truncated on the left
        assert snip.endswith("…")  # truncated on the right

    def test_short_content_no_ellipsis(self):
        assert _mention_snippet("hello fox", "fox", window=120) == "hello fox"

    def test_term_absent_returns_prefix(self):
        assert _mention_snippet("nothing here", "fox", window=4) == "nothing "


class TestSerializeHandoff:
    def test_answer_only(self):
        assert _serialize_handoff("The answer is 42.", []) == "The answer is 42."

    def test_answer_with_findings(self):
        findings = [
            Finding(
                media_id="abc12345xyz", start_sec=312.0, end_sec=340.0, observation="Open posture."
            ),
            Finding(media_id="img99999", observation="Logo visible."),  # image: no timestamps
        ]
        out = _serialize_handoff("Grows confident.", findings)
        assert out.splitlines()[0] == "Grows confident."
        assert "Findings:" in out
        assert "- [312-340s abc12345] Open posture." in out
        assert "- [image img99999] Logo visible." in out

    def test_findings_use_shortid(self):
        findings = [
            Finding(media_id="0123456789abcdef", start_sec=10.0, end_sec=20.0, observation="x")
        ]
        out = _serialize_handoff("a", findings)
        assert "01234567" in out  # first 8 chars only
        assert "89abcdef" not in out

    def test_empty(self):
        assert _serialize_handoff("", []) == ""
