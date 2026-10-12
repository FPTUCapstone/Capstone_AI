from __future__ import annotations

import dataclasses

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import API_KEY_HEADER, create_app
from tests.conftest import itinerary_payload
from tests.fake_ollama import FakeOllama


def test_health_needs_no_key(client: TestClient) -> None:
    del client.headers[API_KEY_HEADER]

    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("path", ["/v1/rank-pois", "/v1/explain-itinerary"])
def test_endpoints_reject_missing_or_wrong_key(client: TestClient, path: str) -> None:
    body = itinerary_payload() if "explain" in path else {"preferenceTokens": [], "candidates": []}

    del client.headers[API_KEY_HEADER]
    assert client.post(path, json=body).status_code == 401
    assert client.post(path, json=body, headers={API_KEY_HEADER: "wrong"}).status_code == 401


def test_ready_reports_missing_models(client: TestClient, fake: FakeOllama) -> None:
    assert client.get("/ready").status_code == 200

    fake.models = ["bge-m3:latest"]
    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["models"] == {"bge-m3": True, "qwen3:1.7b": False}


def test_unreachable_ollama_maps_to_503(client: TestClient, fake: FakeOllama) -> None:
    fake.fail_with = httpx.ConnectError("refused")

    response = client.post("/v1/rank-pois", json={"preferenceTokens": ["biển"], "candidates": [{"poiId": 1, "name": "Mỹ Khê"}]})

    assert response.status_code == 503


def test_ollama_timeout_maps_to_504(client: TestClient, fake: FakeOllama) -> None:
    fake.fail_with = httpx.ReadTimeout("slow")

    assert client.post("/v1/explain-itinerary", json=itinerary_payload()).status_code == 504


def test_model_not_pulled_maps_to_503(client: TestClient, fake: FakeOllama) -> None:
    fake.status_override = 404

    assert client.post("/v1/explain-itinerary", json=itinerary_payload()).status_code == 503


def test_invalid_request_is_rejected_with_422(client: TestClient) -> None:
    payload = itinerary_payload()
    payload["items"] = []

    assert client.post("/v1/explain-itinerary", json=payload).status_code == 422


def test_service_refuses_to_start_without_a_key(settings: Settings) -> None:
    with pytest.raises(RuntimeError):
        create_app(dataclasses.replace(settings, api_key="", allow_anonymous=False))


def test_anonymous_mode_is_explicit(settings: Settings, fake: FakeOllama) -> None:
    open_settings = dataclasses.replace(settings, api_key="", allow_anonymous=True)
    http = httpx.AsyncClient(transport=fake.transport(), base_url=settings.ollama_base_url)

    with TestClient(create_app(open_settings, http_client=http)) as open_client:
        assert open_client.post("/v1/rank-pois", json={"preferenceTokens": [], "candidates": []}).status_code == 200
