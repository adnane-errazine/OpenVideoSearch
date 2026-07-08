"""Tests for Milvus expression builder and the scope/injection guards (E1/E2)."""

from unittest.mock import MagicMock

from api.services.agent.video_retrieval_tools import (
    _check_scope,
    _milvus_expr,
    _safe_media_id,
)


def _mock_ctx(scope_ids: list[str]):
    """Build a minimal RunContext mock with the given scope."""
    ctx = MagicMock()
    ctx.deps.run_scope_media_ids = scope_ids
    return ctx


class TestCheckScope:
    def test_in_scope_returns_none(self):
        ctx = _mock_ctx(["abc123"])
        assert _check_scope(ctx, "abc123") is None

    def test_not_in_scope_returns_error(self):
        ctx = _mock_ctx(["abc123"])
        err = _check_scope(ctx, "xyz999")
        assert err is not None
        assert "not in scope" in err

    def test_empty_scope_rejects_any_id(self):
        ctx = _mock_ctx([])
        assert _check_scope(ctx, "abc123") is not None

    def test_invalid_format_rejected_before_scope_check(self):
        ctx = _mock_ctx(['bad"id'])
        err = _check_scope(ctx, 'bad"id')
        assert err is not None
        assert "Invalid" in err


class TestSafeMediaId:
    def test_valid_nanoid(self):
        assert _safe_media_id("abc123XYZ_-") is True

    def test_11_char_nanoid(self):
        assert _safe_media_id("Abc12345678") is True

    def test_empty_string_invalid(self):
        assert _safe_media_id("") is False

    def test_quote_injection_rejected(self):
        assert _safe_media_id('abc"def') is False

    def test_space_rejected(self):
        assert _safe_media_id("abc def") is False

    def test_too_long_rejected(self):
        assert _safe_media_id("a" * 33) is False

    def test_sql_fragment_rejected(self):
        assert _safe_media_id("'; DROP TABLE") is False

    def test_brackets_rejected(self):
        assert _safe_media_id("abc[def]") is False


class TestMilvusExpr:
    def test_single_id(self):
        expr = _milvus_expr(["abc123"], start_sec=None, end_sec=None)
        assert expr == 'media_id == "abc123"'

    def test_multiple_ids(self):
        expr = _milvus_expr(["aaa", "bbb", "ccc"], start_sec=None, end_sec=None)
        assert "media_id in" in expr
        assert '"aaa"' in expr
        assert '"bbb"' in expr
        assert '"ccc"' in expr

    def test_time_range_added(self):
        expr = _milvus_expr(["abc"], start_sec=10.0, end_sec=50.0)
        assert "end_sec > 10.0" in expr
        assert "start_sec < 50.0" in expr

    def test_only_start_sec(self):
        expr = _milvus_expr(["abc"], start_sec=5.0, end_sec=None)
        assert "end_sec > 5.0" in expr
        assert "start_sec" not in expr

    def test_injection_attempt_filtered(self):
        # ID with quote injection should be silently dropped; returns no-match expr
        expr = _milvus_expr(['abc"OR 1=1--'], start_sec=None, end_sec=None)
        assert "__no_match__" in expr

    def test_mixed_valid_and_invalid_ids_filters_invalid(self):
        # Only valid IDs reach the expression
        expr = _milvus_expr(["valid1", 'bad"id', "valid2"], start_sec=None, end_sec=None)
        assert "valid1" in expr
        assert "valid2" in expr
        assert 'bad"id' not in expr
        assert "__no_match__" not in expr  # we have valid IDs, no fallback needed
