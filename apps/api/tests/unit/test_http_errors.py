"""Tests for HTTP status code mapping — verifies Phase 2 C1/D4 fix."""

from api.main import app_error_to_http_status


class TestErrorStatusMapping:
    def test_resource_not_found_returns_404(self):
        assert app_error_to_http_status("ResourceNotFoundError") == 404

    def test_media_not_ready_returns_409(self):
        assert app_error_to_http_status("MediaNotReadyError") == 409

    def test_validation_error_returns_400(self):
        assert app_error_to_http_status("ValidationError") == 400

    def test_database_error_returns_503(self):
        assert app_error_to_http_status("DatabaseError") == 503

    def test_storage_error_returns_503(self):
        assert app_error_to_http_status("StorageError") == 503

    def test_unknown_error_returns_503(self):
        assert app_error_to_http_status("SomeUnknownError") == 503

    def test_old_invalid_video_error_name_not_409(self):
        # InvalidVideoError was the old name that incorrectly returned 409.
        # It no longer exists; anything unmapped should return 503, not 409.
        assert app_error_to_http_status("InvalidVideoError") == 503
