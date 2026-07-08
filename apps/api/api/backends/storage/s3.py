# apps/api/backends/storage/s3.py
"""S3StorageBackend — aioboto3 wrapper for MinIO (local) or Cloudflare R2 (hosted)."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import aioboto3
from botocore.config import Config
from botocore.exceptions import ClientError
from openvideosearch_core.backends.storage import StorageBackend
from openvideosearch_core.config import get_settings

from ...errors import StorageError


class S3StorageBackend(StorageBackend):
    def __init__(self) -> None:
        settings = get_settings()
        self._endpoint = settings.storage_endpoint
        self._public_endpoint = settings.storage_public_endpoint or settings.storage_endpoint
        self._access_key = settings.storage_access_key
        self._secret_key = settings.storage_secret_key
        self._bucket = settings.storage_bucket
        self._region = settings.storage_region
        self._session = aioboto3.Session()

    @asynccontextmanager
    async def _client(self, public: bool = False) -> AsyncGenerator:
        async with self._session.client(
            "s3",
            endpoint_url=self._public_endpoint if public else self._endpoint,
            aws_access_key_id=self._access_key,
            aws_secret_access_key=self._secret_key,
            region_name=self._region,
            config=Config(signature_version="s3v4"),
        ) as client:
            yield client

    async def put(
        self, key: str, data: bytes, content_type: str = "application/octet-stream"
    ) -> str:
        try:
            async with self._client() as s3:
                await s3.put_object(
                    Bucket=self._bucket, Key=key, Body=data, ContentType=content_type
                )
        except Exception as e:
            raise StorageError(technical_details=f"Put failed for key {key!r}: {e}.")
        return f"{self._endpoint}/{self._bucket}/{key}"

    async def get(self, key: str) -> bytes:
        try:
            async with self._client() as s3:
                response = await s3.get_object(Bucket=self._bucket, Key=key)
                return await response["Body"].read()
        except Exception as e:
            raise StorageError(technical_details=f"Get failed for key {key!r}: {e}.")

    async def etag(self, key: str) -> str | None:
        """Object ETag via HEAD (no download); None if missing. Content-addressed cache key."""
        try:
            async with self._client() as s3:
                resp = await s3.head_object(Bucket=self._bucket, Key=key)
                return resp["ETag"].strip('"')
        except ClientError:
            return None

    async def presigned_put_url(self, key: str, expires_in: int = 3600) -> str:
        try:
            async with self._client(public=True) as s3:
                return await s3.generate_presigned_url(
                    "put_object",
                    Params={"Bucket": self._bucket, "Key": key},
                    ExpiresIn=expires_in,
                )
        except Exception as e:
            raise StorageError(
                technical_details=(
                    f"Upload URL generation failed: {e}. Check storage service is "
                    "running and accessible."
                )
            )

    async def presigned_get_url(
        self, key: str, expires_in: int = 3600, internal: bool = False
    ) -> str:
        # internal=True signs against the in-cluster endpoint (minio:9000) so server-side
        # consumers like zoom_clip's ffmpeg can range-seek it; the public endpoint
        # (localhost:9000) is for the browser and is unreachable from inside the api container.
        try:
            async with self._client(public=not internal) as s3:
                return await s3.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": self._bucket, "Key": key},
                    ExpiresIn=expires_in,
                )
        except Exception as e:
            raise StorageError(
                technical_details=(
                    f"Download URL generation failed: {e}. Check storage service "
                    "is running and accessible."
                )
            )

    async def delete(self, key: str) -> None:
        try:
            async with self._client() as s3:
                await s3.delete_object(Bucket=self._bucket, Key=key)
        except Exception as e:
            raise StorageError(technical_details=f"Delete failed for key {key!r}: {e}.")

    async def exists(self, key: str) -> bool:
        try:
            async with self._client() as s3:
                await s3.head_object(Bucket=self._bucket, Key=key)
                return True
        except ClientError:
            return False
        except Exception as e:
            raise StorageError(technical_details=f"Exists check failed for key {key!r}: {e}.")

    async def delete_prefix(self, prefix: str) -> None:
        try:
            async with self._client() as s3:
                paginator = s3.get_paginator("list_objects_v2")
                async for page in paginator.paginate(Bucket=self._bucket, Prefix=prefix):
                    objects = [{"Key": obj["Key"]} for obj in page.get("Contents", [])]
                    if objects:
                        await s3.delete_objects(Bucket=self._bucket, Delete={"Objects": objects})
        except StorageError:
            raise
        except Exception as e:
            raise StorageError(technical_details=f"Delete prefix failed for {prefix!r}: {e}.")
