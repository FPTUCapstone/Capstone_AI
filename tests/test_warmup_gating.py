"""Khởi động nạp model không tự phá chính nó (2026-11-11).

Đo trên CPU: nạp bge-m3 mất hơn 4 giây (EMBEDDING_TIMEOUT_SECONDS). Request xếp hạng gửi tới Ollama trong lúc đang nạp
bị hủy sau 4 giây, và Ollama hủy luôn lần nạp ("client connection closed before llama-server finished loading, aborting
load"), nên request sau lại nạp từ đầu: 42/42 request lỗi 504 ngay sau khi khởi động lại. Sửa:
- nạp embedding trước (xếp hạng cần nó), LLM sau và có thể tắt bằng LLM_WARMUP=false;
- chưa nạp xong thì endpoint trả 503 ngay, không gửi gì tới Ollama;
- Ollama chưa sẵn sàng (container còn khởi động) thì thử lại trong ngân sách khởi động.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Iterator
from contextlib import contextmanager

import httpx
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.config import Settings
from app.main import API_KEY_HEADER, create_app
from tests.conftest import TEST_KEY, itinerary_payload
from tests.fake_ollama import FakeOllama

RANK_BODY = {
    "preferenceTokens": ["culture"],
    "candidates": [{"poiId": 1, "name": "Cham Museum", "categoryName": "Museum", "tagNames": ["history"]}],
}


class GatedOllama:
    """Bọc FakeOllama: lời gọi nạp model (warmup) chờ tới khi test mở cổng, để giả lập Ollama đang nạp."""

    def __init__(self, fake: FakeOllama) -> None:
        self.fake = fake
        self.calls: list[str] = []
        self.embed_open = asyncio.Event()
        self.llm_open = asyncio.Event()
        self.failures_before_success = 0

    async def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.calls.append(path)
        if self.failures_before_success > 0 and path in {"/api/embed", "/api/generate"}:
            self.failures_before_success -= 1
            raise httpx.ConnectError("ollama is still starting")
        if path == "/api/embed" and b'"warmup"' in request.content:
            await self.embed_open.wait()
        if path == "/api/generate":
            await self.llm_open.wait()
        return self.fake.handler(request)


@contextmanager
def _start(settings: Settings, gated: GatedOllama) -> Iterator[tuple[TestClient, object]]:
    http = httpx.AsyncClient(transport=httpx.MockTransport(gated.handler), base_url=settings.ollama_base_url)
    app = create_app(settings, http_client=http)
    with TestClient(app) as client:
        client.headers[API_KEY_HEADER] = TEST_KEY
        try:
            yield client, app
        finally:
            client.portal.call(gated.embed_open.set)
            client.portal.call(gated.llm_open.set)
            client.portal.call(http.aclose)


async def _settle(task: asyncio.Task | None) -> None:
    if task is not None:
        await task


def _warm(settings: Settings, **changes: object) -> Settings:
    return dataclasses.replace(settings, model_warmup=True, **changes)


def test_warmup_loads_the_embedding_model_before_the_llm(settings: Settings, fake: FakeOllama) -> None:
    gated = GatedOllama(fake)
    with _start(_warm(settings), gated) as (client, app):
        client.portal.call(gated.embed_open.set)
        client.portal.call(gated.llm_open.set)
        client.portal.call(_settle, app.state.warmup)

    loads = [path for path in gated.calls if path in {"/api/embed", "/api/generate"}]
    assert loads == ["/api/embed", "/api/generate"]


def test_llm_warmup_false_loads_only_the_embedding_model(settings: Settings, fake: FakeOllama) -> None:
    gated = GatedOllama(fake)
    with _start(_warm(settings, llm_warmup=False), gated) as (client, app):
        client.portal.call(gated.embed_open.set)
        client.portal.call(_settle, app.state.warmup)

    assert "/api/generate" not in gated.calls
    assert gated.calls.count("/api/embed") == 1


def test_rank_answers_503_at_once_while_the_embedding_model_loads(settings: Settings, fake: FakeOllama) -> None:
    gated = GatedOllama(fake)
    with _start(_warm(settings), gated) as (client, _):
        response = client.post("/v1/rank-pois", json=RANK_BODY)

        assert response.status_code == 503
        assert response.json() == {"detail": "The model is still loading."}
        # Only the warm-up reached Ollama: the request did not start (and later abort) a second load.
        assert gated.calls.count("/api/embed") == 1


def test_rank_works_once_embeddings_are_warm_while_explanations_still_wait_for_the_llm(
    settings: Settings, fake: FakeOllama
) -> None:
    gated = GatedOllama(fake)
    with _start(_warm(settings), gated) as (client, _):
        client.portal.call(gated.embed_open.set)
        client.portal.call(_wait_for_call, gated, "/api/generate")

        assert client.post("/v1/rank-pois", json=RANK_BODY).status_code == 200
        explained = client.post("/v1/explain-itinerary", json=itinerary_payload())
        assert explained.status_code == 503
        assert explained.json() == {"detail": "The model is still loading."}


def test_warmup_retries_while_ollama_is_still_starting(
    settings: Settings, fake: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "_WARMUP_RETRY_SECONDS", 0.0)
    gated = GatedOllama(fake)
    gated.failures_before_success = 2
    gated.embed_open.set()
    gated.llm_open.set()
    with _start(_warm(settings), gated) as (client, app):
        client.portal.call(_settle, app.state.warmup)

        assert client.post("/v1/rank-pois", json=RANK_BODY).status_code == 200
        assert client.get("/ready").status_code == 200

    assert gated.calls.count("/api/embed") >= 3


async def _wait_for_call(gated: GatedOllama, path: str) -> None:
    for _ in range(200):
        if path in gated.calls:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"{path} was never called")
