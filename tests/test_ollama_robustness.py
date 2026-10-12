"""Ollama trả dữ liệu sai định dạng thì service trả 502/503 đúng hợp đồng, không bao giờ 500;
keep_alive dạng số giây được gửi đúng kiểu số JSON."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import API_KEY_HEADER, create_app
from tests.conftest import TEST_KEY, itinerary_payload
from tests.fake_ollama import FakeOllama

RANKING = {"preferenceTokens": ["biển"], "candidates": [{"poiId": 1, "name": "Mỹ Khê"}, {"poiId": 2, "name": "Chợ Hàn"}]}


def _client(settings: Settings, handler: Callable[[httpx.Request], httpx.Response]) -> TestClient:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=settings.ollama_base_url)
    client = TestClient(create_app(settings, http_client=http), raise_server_exceptions=False)
    client.headers[API_KEY_HEADER] = TEST_KEY
    return client


def _embed_with(fake: FakeOllama, vectors_for: Callable[[int], list]) -> Callable[[httpx.Request], httpx.Response]:
    """Trả `vectors_for(số văn bản)` cho /api/embed; mọi đường dẫn khác do FakeOllama trả lời."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            count = len(json.loads(request.content)["input"])
            # json.dumps để NaN/Infinity đi qua đúng như một server viết sai (httpx từ chối NaN khi mã hóa json=).
            content = json.dumps({"embeddings": vectors_for(count)}).encode()
            return httpx.Response(200, content=content, headers={"content-type": "application/json"})
        return fake.handler(request)

    return handler


@pytest.mark.parametrize(
    "vector",
    [
        None,
        "abc",
        {"a": 1},
        [],
        ["x", "y"],
        [1.0, None],
        ["NaN", 1.0],
        [True, 0.5],
        [float("nan"), 1.0],
        [float("inf"), 1.0],
        [10**400, 1.0],
    ],
    ids=["null", "string", "dict", "empty", "strings", "null-component", "nan-string", "bool", "nan", "inf", "huge-int"],
)
def test_malformed_embedding_vectors_return_502(settings: Settings, fake: FakeOllama, vector: object) -> None:
    with _client(settings, _embed_with(fake, lambda count: [vector] * count)) as client:
        response = client.post("/v1/rank-pois", json=RANKING)

    assert response.status_code == 502
    assert response.json() == {"detail": "The model runtime returned an invalid response."}


def test_embedding_vectors_of_different_dimensions_return_502(settings: Settings, fake: FakeOllama) -> None:
    with _client(settings, _embed_with(fake, lambda count: [[1.0, 0.0]] + [[1.0]] * (count - 1))) as client:
        response = client.post("/v1/rank-pois", json=RANKING)

    assert response.status_code == 502


def test_integer_embedding_components_are_accepted(settings: Settings, fake: FakeOllama) -> None:
    with _client(settings, _embed_with(fake, lambda count: [[1, 0]] * count)) as client:
        response = client.post("/v1/rank-pois", json=RANKING)

    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    "tags",
    [
        httpx.Response(200, text="<html>not ollama</html>"),
        httpx.Response(200, json=[]),
        httpx.Response(200, json={"error": "x"}),
        httpx.Response(200, json={"models": None}),
        httpx.Response(200, json={"models": "bge-m3"}),
        httpx.Response(200, json={"models": ["bge-m3"]}),
        httpx.Response(200, json={"models": [{"size": 1}]}),
        httpx.Response(200, json={"models": [{"name": 5}]}),
    ],
    ids=["html", "list", "no-models", "null", "string", "item-not-dict", "item-without-name", "name-not-string"],
)
def test_malformed_tags_make_ready_503_not_500(settings: Settings, fake: FakeOllama, tags: httpx.Response) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return tags if request.url.path == "/api/tags" else fake.handler(request)

    with _client(settings, handler) as client:
        response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {"status": "ollama_unreachable"}


def test_tags_listed_under_model_only_are_still_found(settings: Settings, fake: FakeOllama) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"model": "bge-m3:latest"}, {"name": "qwen3:1.7b"}]})
        return fake.handler(request)

    with _client(settings, handler) as client:
        assert client.get("/ready").json()["status"] == "ready"


# ---------- keep_alive ----------


def test_numeric_keep_alive_is_sent_as_a_json_number(
    settings: Settings, fake: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_KEEP_ALIVE", "-1")
    settings = dataclasses.replace(settings, llm_keep_alive=Settings.from_env().llm_keep_alive)
    sent: dict[str, object] = {}

    def capture(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            sent[request.url.path] = json.loads(request.content)["keep_alive"]
        return fake.handler(request)

    with _client(settings, capture) as client:
        assert client.post("/v1/rank-pois", json=RANKING).status_code == 200
        assert client.post("/v1/explain-itinerary", json=itinerary_payload()).status_code == 200

    assert sent == {"/api/embed": -1, "/api/chat": -1}
    assert all(type(value) is int for value in sent.values())
