# packages/core/openvideosearch_core/backends/storage.py
"""Abstract StorageBackend — S3-compatible object store."""

from abc import ABC, abstractmethod


class StorageBackend(ABC):
    @abstractmethod
    async def put(
        self, key: str, data: bytes, content_type: str = "application/octet-stream"
    ) -> str:
        """Upload data. Returns URL."""

    @abstractmethod
    async def get(self, key: str) -> bytes:
        """Download data by key."""

    @abstractmethod
    async def presigned_put_url(self, key: str, expires_in: int = 3600) -> str:
        """Generate a presigned URL for direct client upload."""

    @abstractmethod
    async def presigned_get_url(
        self, key: str, expires_in: int = 3600, internal: bool = False
    ) -> str:
        """Generate a presigned URL for direct download. internal=True signs against the
        in-cluster endpoint (for server-side consumers), else the browser-facing endpoint."""

    @abstractmethod
    async def delete(self, key: str) -> None:
        """Delete an object."""

    @abstractmethod
    async def exists(self, key: str) -> bool:
        """Return True if key exists."""

    @abstractmethod
    async def etag(self, key: str) -> str | None:
        """The object's ETag (content identity, computed by the store at upload) via a cheap HEAD,
        or None if the key is missing. Used as a content-addressed cache key without downloading."""

    @abstractmethod
    async def delete_prefix(self, prefix: str) -> None:
        """Delete all objects whose key starts with prefix."""
