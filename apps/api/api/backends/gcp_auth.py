# apps/api/backends/gcp_auth.py
"""Google Cloud auth adapter for Vertex AI's OpenAI-compatible endpoint.

Vertex AI (base_url on aiplatform.googleapis.com) authenticates with short-lived
OAuth2 bearer tokens minted from a service-account key — not a static API key. This
module is the single place that knows about Google: it turns a service-account file
or inline JSON content into a generic async `token_provider` the vendor-neutral
OpenAI-compatible clients can call before each request. `google-auth` is imported
lazily, so nothing here is required unless Vertex auth is actually configured.
"""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable

# Async callable returning a currently-valid bearer token. The OpenAI-compatible
# clients accept one of these and stay free of any Google import.
TokenProvider = Callable[[], Awaitable[str]]

# Vertex AI endpoints require the cloud-platform scope.
_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]


def _make_token_provider(creds) -> TokenProvider:  # type: ignore[no-untyped-def]
    """Wrap any google-auth Credentials object into an async token provider."""
    try:
        from google.auth.transport.requests import Request
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError(
            "A *_SERVICE_ACCOUNT_* is configured but `google-auth` is not installed. "
            "Install it with: uv add --package openvideosearch-api google-auth"
        ) from exc

    request = Request()
    lock = asyncio.Lock()

    def _refresh() -> None:
        # The oauth2 host occasionally drops a connection under load; retry a couple times with a
        # short backoff so a transient blip doesn't fail the caller (it killed an ingestion).
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                creds.refresh(request)
                return
            except Exception as exc:  # transient network blip → retry
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.5 * 2**attempt)
        assert last_exc is not None
        raise last_exc

    async def provider() -> str:
        if not creds.valid:
            async with lock:
                if not creds.valid:  # re-check: another coroutine may have refreshed it
                    # refresh() is blocking (urllib3) — keep it off the event loop. Happens
                    # ~once an hour, so the brief thread hop is negligible.
                    await asyncio.to_thread(_refresh)
        return creds.token

    return provider


def service_account_token_provider(key_file: str) -> TokenProvider:
    """Build a token provider from a service-account JSON file on disk."""
    try:
        from google.oauth2 import service_account
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError(
            "A *_SERVICE_ACCOUNT_FILE is configured but `google-auth` is not installed. "
            "Install it with: uv add --package openvideosearch-api google-auth"
        ) from exc

    creds = service_account.Credentials.from_service_account_file(key_file, scopes=_SCOPES)
    return _make_token_provider(creds)


def service_account_token_provider_from_json(sa_json: str) -> TokenProvider:
    """Build a token provider from the raw JSON content of a service-account key.

    Accepts the JSON string directly — no file on disk required. Inject the content
    via an env var (e.g. *_SERVICE_ACCOUNT_JSON) from a secret manager.
    """
    try:
        from google.oauth2 import service_account
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError(
            "A *_SERVICE_ACCOUNT_JSON is configured but `google-auth` is not installed. "
            "Install it with: uv add --package openvideosearch-api google-auth"
        ) from exc

    info = json.loads(sa_json)
    creds = service_account.Credentials.from_service_account_info(info, scopes=_SCOPES)
    return _make_token_provider(creds)


def resolve_token_provider(sa_file: str, sa_json: str) -> TokenProvider | None:
    """Return a token provider from whichever SA credential is configured, or None.

    Priority: sa_json (inline content) > sa_file (path on disk) > None.
    None means no GCP auth — the caller falls back to a static API key.
    """
    if sa_json:
        return service_account_token_provider_from_json(sa_json)
    if sa_file:
        return service_account_token_provider(sa_file)
    return None
