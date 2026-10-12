"""Mã lỗi Ollama -> mã HTTP của service, đúng như bảng lỗi trong README.

BE quyết định thử lại dựa vào mã này (explain chỉ thử lại 429/503; ranking coi 5xx là ServerError, 4xx là
InvalidResponse), nên đổi 502 <-> 503 hay 504 là đổi hành vi bên BE.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import API_KEY_HEADER, create_app
from tests.conftest import TEST_KEY, itinerary_payload
from tests.fake_ollama import FakeOllama

RANK_BODY = {"preferenceTokens": ["biển"], "candidates": [{"poiId": 1, "name": "Mỹ Khê"}]}
ENDPOINTS = ["/v1/rank-pois", "/v1/explain-itinerary"]


def _post(client: TestClient, path: str) -> httpx.Response:
    return client.post(path, json=RANK_BODY if "rank" in path else itinerary_payload())


@pytest.mark.parametrize("path", ENDPOINTS)
@pytest.mark.parametrize(
    ("ollama_status", "expected"),
    [
        # Ollama lỗi phía server hoặc chưa tải model (404): 503, BE explain thử lại một lần.
        (500, 503),
        (502, 503),
        (503, 503),
        (404, 503),
        # Lỗi 4xx khác: request hỏng, thử lại vô ích -> 502.
        (400, 502),
        (401, 502),
        (422, 502),
    ],
)
def test_ollama_http_status_maps_to_the_documented_code(
    client: TestClient, fake: FakeOllama, path: str, ollama_status: int, expected: int
) -> None:
    fake.status_override = ollama_status

    assert _post(client, path).status_code == expected


@pytest.mark.parametrize("path", ENDPOINTS)
@pytest.mark.parametrize(
    ("error", "expected"),
    [(httpx.ReadTimeout("slow"), 504), (httpx.ConnectError("refused"), 503)],
    ids=["read-timeout", "connect-error"],
)
def test_transport_errors_map_to_the_documented_code(
    client: TestClient, fake: FakeOllama, path: str, error: Exception, expected: int
) -> None:
    fake.fail_with = error

    assert _post(client, path).status_code == expected


@pytest.mark.parametrize("path", ENDPOINTS)
def test_a_non_json_ollama_body_maps_to_502(settings: Settings, fake: FakeOllama, path: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path in ("/api/embed", "/api/chat"):
            return httpx.Response(200, text="<html>not json</html>")
        return fake.handler(request)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=settings.ollama_base_url)
    with TestClient(create_app(settings, http_client=http)) as client:
        client.headers[API_KEY_HEADER] = TEST_KEY
        assert _post(client, path).status_code == 502


@pytest.mark.parametrize("path", ENDPOINTS)
def test_a_json_body_that_is_not_an_object_maps_to_502(client: TestClient, fake: FakeOllama, path: str) -> None:
    def not_an_object(method: str, request_path: str, body: dict[str, Any]) -> tuple[int, Any]:
        return 200, ["not", "an", "object"]

    fake.respond = not_an_object  # type: ignore[method-assign]

    assert _post(client, path).status_code == 502


def test_embedding_response_with_a_missing_vector_maps_to_502(client: TestClient, fake: FakeOllama) -> None:
    original = fake.respond

    def one_vector_short(method: str, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        status, payload = original(method, path, body)
        if path == "/api/embed":
            payload["embeddings"] = payload["embeddings"][:-1]
        return status, payload

    fake.respond = one_vector_short  # type: ignore[method-assign]

    assert client.post("/v1/rank-pois", json=RANK_BODY).status_code == 502
