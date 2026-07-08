"""Tests for Settings validators — the production-safety guards added in Phase 2."""

import pytest
from openvideosearch_core.config import Settings
from pydantic import ValidationError


def _settings(**overrides):
    """Return a Settings instance with defaults, applying overrides."""
    base = {
        "database_url": "sqlite+aiosqlite:///:memory:",
        "redis_url": "redis://localhost:6379",
    }
    base.update(overrides)
    return Settings(**base)


class TestSegmentOverlapValidator:
    def test_valid_overlap(self):
        s = _settings(segment_duration_sec=45, segment_overlap_sec=10)
        assert s.segment_overlap_sec < s.segment_duration_sec

    def test_equal_overlap_raises(self):
        with pytest.raises(ValidationError, match="segment_overlap_sec must be less than"):
            _settings(segment_duration_sec=30, segment_overlap_sec=30)

    def test_overlap_greater_raises(self):
        with pytest.raises(ValidationError, match="segment_overlap_sec must be less than"):
            _settings(segment_duration_sec=30, segment_overlap_sec=35)


class TestAuthProductionGuards:
    def test_auth_disabled_allows_weak_secret(self):
        # When auth is off, placeholder secret is fine (local dev)
        s = _settings(auth_enabled=False, jwt_secret="change-me-in-production")
        assert not s.auth_enabled

    def test_auth_enabled_weak_secret_raises(self):
        with pytest.raises(ValidationError, match="JWT_SECRET is still the placeholder"):
            _settings(
                auth_enabled=True,
                jwt_secret="change-me-in-production",
                cors_allowed_origins=["https://myapp.com"],
            )

    def test_auth_enabled_empty_secret_raises(self):
        with pytest.raises(ValidationError, match="JWT_SECRET is still the placeholder"):
            _settings(
                auth_enabled=True,
                jwt_secret="",
                cors_allowed_origins=["https://myapp.com"],
            )

    def test_auth_enabled_wildcard_cors_raises(self):
        with pytest.raises(ValidationError, match="CORS_ALLOWED_ORIGINS is still"):
            _settings(
                auth_enabled=True,
                jwt_secret="a_very_strong_secret_at_least_32_chars_long",
                cors_allowed_origins=["*"],
            )

    def test_auth_enabled_minioadmin_storage_raises(self):
        with pytest.raises(ValidationError, match="STORAGE_ACCESS_KEY"):
            _settings(
                auth_enabled=True,
                jwt_secret="a_very_strong_secret_at_least_32_chars_long",
                cors_allowed_origins=["https://app.example.com"],
                # storage credentials left at default "minioadmin"
            )

    def test_auth_enabled_all_strong_passes(self):
        s = _settings(
            auth_enabled=True,
            jwt_secret="a_very_strong_secret_at_least_32_chars_long",
            cors_allowed_origins=["https://app.example.com"],
            storage_access_key="prod-access-key",
            storage_secret_key="prod-secret-key",
        )
        assert s.auth_enabled
