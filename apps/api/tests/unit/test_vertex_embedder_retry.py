"""The embedder retries transient blips instead of dying on one (issue #1)."""

import httpx
import pytest
from api.backends.embedder import vertex_embedder


async def _noop(*_a, **_k) -> None:
    return None


class _Resp:
    def __init__(
        self, status_code: int, json_data: dict | None = None, headers: dict | None = None
    ) -> None:
        self.status_code = status_code
        self._json = json_data or {}
        self.headers = headers or {}
        self.request = httpx.Request("POST", "http://x")

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("err", request=self.request, response=self)  # type: ignore[arg-type]

    def json(self) -> dict:
        return self._json


class _Client:
    """Replays a scripted sequence of post() outcomes (Exception → raise, _Resp → return)."""

    def __init__(self, behaviors: list) -> None:
        self._behaviors = list(behaviors)

    async def post(self, url, json, headers):  # noqa: A002 - mirror httpx signature
        b = self._behaviors.pop(0)
        if isinstance(b, Exception):
            raise b
        return b


async def test_retry_succeeds_after_transient(monkeypatch):
    monkeypatch.setattr(vertex_embedder.asyncio, "sleep", _noop)
    client = _Client([httpx.ConnectError("blip"), httpx.ReadTimeout("blip"), _Resp(200, {"ok": 1})])
    resp = await vertex_embedder._post_with_retry(client, "http://x", {}, {})
    assert resp.status_code == 200


async def test_retry_gives_up_and_raises(monkeypatch):
    monkeypatch.setattr(vertex_embedder.asyncio, "sleep", _noop)
    client = _Client([httpx.ConnectError(str(i)) for i in range(vertex_embedder._RETRY_ATTEMPTS)])
    with pytest.raises(httpx.ConnectError):
        await vertex_embedder._post_with_retry(client, "http://x", {}, {})


async def test_4xx_raises_immediately_without_retry(monkeypatch):
    monkeypatch.setattr(vertex_embedder.asyncio, "sleep", _noop)
    client = _Client([_Resp(400)])  # one behavior only — a retry would IndexError
    with pytest.raises(httpx.HTTPStatusError):
        await vertex_embedder._post_with_retry(client, "http://x", {}, {})


async def test_429_rate_limit_is_retried(monkeypatch):
    # 429 is a transient rate-limit (batch upload floods the embedding quota), not a fatal 4xx.
    monkeypatch.setattr(vertex_embedder.asyncio, "sleep", _noop)
    client = _Client([_Resp(429), _Resp(429), _Resp(200, {"ok": 1})])
    resp = await vertex_embedder._post_with_retry(client, "http://x", {}, {})
    assert resp.status_code == 200


async def test_retry_after_header_drives_backoff(monkeypatch):
    slept: list[float] = []

    async def _record(sec):
        slept.append(sec)

    monkeypatch.setattr(vertex_embedder.asyncio, "sleep", _record)
    client = _Client([_Resp(429, headers={"Retry-After": "7"}), _Resp(200, {"ok": 1})])
    await vertex_embedder._post_with_retry(client, "http://x", {}, {})
    assert slept == [7.0]
