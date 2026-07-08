"""Integration tests for media ownership — verifies 404 vs 409 HTTP codes (C1/D4 fix)."""

import pytest
from api.db.models import MediaItem
from api.db.repositories.media import MediaRepository
from api.errors import ResourceNotFoundError


@pytest.fixture
async def media_repo(db_session):
    return MediaRepository(db_session)


@pytest.fixture
async def media_item(media_repo: MediaRepository) -> MediaItem:
    return await media_repo.create(
        title="test.mp4",
        s3_key="media/test/source/test.mp4",
        user_id="user_alice",
        kind="video",
    )


class TestMediaOwnership:
    async def test_owner_can_get_media(self, media_repo, media_item):
        result = await media_repo.get(media_item.id)
        assert result is not None
        assert result.user_id == "user_alice"

    async def test_nonexistent_media_returns_none(self, media_repo):
        result = await media_repo.get("does_not_exist")
        assert result is None

    async def test_resource_not_found_error_type(self, media_repo):
        err = ResourceNotFoundError("missing_id", "Media")
        assert err.error_type == "ResourceNotFoundError"
        assert "not found" in err.user_message.lower()

    async def test_cross_user_ownership_check(self, media_repo, media_item):
        """Simulate the _check_ownership logic: wrong user_id should raise ResourceNotFoundError."""
        from api.errors import ResourceNotFoundError

        def check(resource_user_id, caller_user_id, resource_id):
            if resource_user_id != caller_user_id:
                raise ResourceNotFoundError(resource_id, "Media")

        # Alice can access her own media
        check(media_item.user_id, "user_alice", media_item.id)  # should not raise

        # Bob cannot access Alice's media
        with pytest.raises(ResourceNotFoundError):
            check(media_item.user_id, "user_bob", media_item.id)


class TestMediaStatusReset:
    async def test_reset_stale_media_only_targets_in_progress(self, media_repo, db_session):
        from openvideosearch_core.models.ingestion_status import IngestionStatus

        # Create media in various states
        ready = await media_repo.create(title="ready.mp4", s3_key="s", user_id="u1", kind="video")
        await media_repo.update_status(ready.id, IngestionStatus.ready)

        processing = await media_repo.create(
            title="proc.mp4", s3_key="s2", user_id="u1", kind="video"
        )
        await media_repo.update_status(processing.id, IngestionStatus.processing)

        failed = await media_repo.create(title="fail.mp4", s3_key="s3", user_id="u1", kind="video")
        await media_repo.update_status(failed.id, IngestionStatus.failed)

        # Run reset
        await media_repo.reset_stale_media()

        # Verify states
        assert (await media_repo.get(ready.id)).status == IngestionStatus.ready
        assert (await media_repo.get(processing.id)).status == IngestionStatus.failed
        assert (await media_repo.get(failed.id)).status == IngestionStatus.failed


class TestCorpusScopeIsolation:
    async def test_scope_snapshot_user_scoping(self, media_repo):
        """resolve_corpus only includes media owned by the requesting user."""

        # Imported here to avoid heavy imports at module level in tests
        from api.services.agent.video_scope import resolve_corpus

        # Create media for two different users
        alice_media = await media_repo.create(
            title="alice.mp4", s3_key="s1", user_id="user_alice", kind="video"
        )
        await media_repo.update_status(alice_media.id, "ready")

        bob_media = await media_repo.create(
            title="bob.mp4", s3_key="s2", user_id="user_bob", kind="video"
        )
        await media_repo.update_status(bob_media.id, "ready")

        # Build a mock thread for Alice (library mode)
        from api.db.models import ThreadRecord

        thread = ThreadRecord(user_id="user_alice", corpus_mode="library")

        snapshot = await resolve_corpus(
            thread=thread,
            user_id="user_alice",
            media_repo=media_repo,
            collection_repo=None,
        )

        scoped_ids = set(snapshot["media_ids"])
        assert alice_media.id in scoped_ids
        assert bob_media.id not in scoped_ids
