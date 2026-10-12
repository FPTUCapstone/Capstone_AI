"""Request /v1/* bị chặn trước khi FastAPI đọc body: sai khóa trả 401, body quá lớn trả 413."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import API_KEY_HEADER, MAX_BODY_BYTES, create_app
from tests.conftest import TEST_KEY
from tests.fake_ollama import FakeOllama

JSON = {"content-type": "application/json"}
CHUNK = 65_536


class BodyCounter:
    """ASGI shim đếm số byte body mà app thực sự đọc qua receive()."""

    def __init__(self, app) -> None:
        self.app = app
        self.bytes_read = 0

    async def __call__(self, scope, receive, send) -> None:
        async def counting_receive():
            message = await receive()
            if message["type"] == "http.request":
                self.bytes_read += len(message.get("body", b""))
            return message

        await self.app(scope, counting_receive, send)


@pytest.fixture
def counted(settings: Settings, fake: FakeOllama) -> Iterator[tuple[TestClient, BodyCounter]]:
    http = httpx.AsyncClient(transport=fake.transport(), base_url=settings.ollama_base_url)
    counter = BodyCounter(create_app(settings, http_client=http))
    with TestClient(counter) as test_client:
        test_client.headers[API_KEY_HEADER] = TEST_KEY
        yield test_client, counter


def _ranking_body(size: int) -> bytes:
    """Body JSON hợp lệ của /v1/rank-pois có đúng `size` byte (độn bằng một trường bị bỏ qua)."""
    empty = json.dumps({"preferenceTokens": [], "candidates": [], "pad": ""}).encode()
    return json.dumps({"preferenceTokens": [], "candidates": [], "pad": "a" * (size - len(empty))}).encode()


def test_malformed_body_without_key_is_401_not_422(client: TestClient) -> None:
    del client.headers[API_KEY_HEADER]

    response = client.post("/v1/rank-pois", content=b"{not json", headers=JSON)

    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid or missing API key."}


@pytest.mark.parametrize("key", [None, "wrong"])
def test_body_is_not_read_before_auth(counted: tuple[TestClient, BodyCounter], key: str | None) -> None:
    client, counter = counted
    del client.headers[API_KEY_HEADER]
    headers = JSON if key is None else {**JSON, API_KEY_HEADER: key}

    response = client.post("/v1/rank-pois", content=_ranking_body(2 * MAX_BODY_BYTES), headers=headers)

    assert response.status_code == 401
    assert counter.bytes_read == 0


def test_oversized_body_with_key_is_413_without_reading_it(
    counted: tuple[TestClient, BodyCounter], fake: FakeOllama
) -> None:
    client, counter = counted

    response = client.post("/v1/rank-pois", content=_ranking_body(MAX_BODY_BYTES + 1), headers=JSON)

    assert response.status_code == 413
    assert response.json() == {"detail": "Request body too large."}
    assert counter.bytes_read == 0
    assert fake.embed_calls == 0


@pytest.mark.parametrize("length", ["abc", "-1", "1e3", str(MAX_BODY_BYTES + 1)])
def test_bad_or_too_large_content_length_is_413(counted: tuple[TestClient, BodyCounter], length: str) -> None:
    client, counter = counted

    response = client.post("/v1/rank-pois", content=b"{}", headers={**JSON, "content-length": length})

    assert response.status_code == 413
    assert counter.bytes_read == 0


def test_oversized_chunked_body_is_413(client: TestClient) -> None:
    chunks = (b"a" * CHUNK for _ in range(40))  # generator: httpx gửi chunked, không có Content-Length

    response = client.post("/v1/rank-pois", content=chunks, headers=JSON)

    assert response.status_code == 413
    assert response.json() == {"detail": "Request body too large."}


def test_chunked_body_is_not_read_past_the_limit(settings: Settings, fake: FakeOllama) -> None:
    sent = 0

    async def chunks():
        nonlocal sent
        for _ in range(40):
            sent += 1
            yield b"a" * CHUNK

    async def scenario() -> httpx.Response:
        http = httpx.AsyncClient(transport=fake.transport(), base_url=settings.ollama_base_url)
        app = create_app(settings, http_client=http)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://ai", headers={API_KEY_HEADER: TEST_KEY}
            ) as ai:
                return await ai.post("/v1/rank-pois", content=chunks(), headers=JSON)

    response = asyncio.run(scenario())

    assert response.status_code == 413
    assert sent <= MAX_BODY_BYTES // CHUNK + 1


@pytest.mark.parametrize("chunked", [False, True])
def test_body_at_the_limit_is_accepted(client: TestClient, chunked: bool) -> None:
    body = _ranking_body(MAX_BODY_BYTES)
    assert len(body) == MAX_BODY_BYTES
    content = (body[i : i + CHUNK] for i in range(0, len(body), CHUNK)) if chunked else body

    response = client.post("/v1/rank-pois", content=content, headers=JSON)

    assert response.status_code == 200, response.text
    assert response.json() == {"ranked": []}


def test_normal_requests_and_health_are_unaffected(client: TestClient) -> None:
    ranked = client.post(
        "/v1/rank-pois", json={"preferenceTokens": ["biển"], "candidates": [{"poiId": 1, "name": "Mỹ Khê"}]}
    )
    assert ranked.status_code == 200
    assert [item["poiId"] for item in ranked.json()["ranked"]] == [1]

    del client.headers[API_KEY_HEADER]
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").status_code == 200


def test_body_limit_also_applies_in_anonymous_mode(settings: Settings, fake: FakeOllama) -> None:
    open_settings = dataclasses.replace(settings, api_key="", allow_anonymous=True)
    http = httpx.AsyncClient(transport=fake.transport(), base_url=settings.ollama_base_url)

    with TestClient(create_app(open_settings, http_client=http)) as open_client:
        assert open_client.post("/v1/rank-pois", content=b"{not json", headers=JSON).status_code == 422
        assert open_client.post("/v1/rank-pois", content=_ranking_body(MAX_BODY_BYTES + 1), headers=JSON).status_code == 413
