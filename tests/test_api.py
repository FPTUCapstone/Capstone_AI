from fastapi.testclient import TestClient

from app.main import create_app
from app.ollama_client import OllamaTimeout, OllamaUnavailable
from tests.fake_ollama import FakeOllama, explain_reply


def test_health_needs_no_key(settings, fake):
    with TestClient(create_app(settings, fake)) as c:
        assert c.get("/health").json() == {"status": "ok"}


def test_ready_ok(client):
    assert client.get("/ready").json() == {"status": "ready"}


def test_ready_reports_missing_models(settings):
    with TestClient(create_app(settings, FakeOllama(models={"bge-m3:latest"}))) as c:
        r = c.get("/ready")
    assert r.status_code == 503
    assert r.json()["missingModels"] == ["qwen3:1.7b"]


def test_missing_key_is_401(settings, fake, rank_body):
    with TestClient(create_app(settings, fake)) as c:
        assert c.post("/v1/rank-pois", json=rank_body).status_code == 401


def test_wrong_key_is_401(settings, fake, rank_body):
    with TestClient(create_app(settings, fake), headers={"X-TripMate-Ai-Key": "nope"}) as c:
        assert c.post("/v1/rank-pois", json=rank_body).status_code == 401


def test_unconfigured_server_key_rejects_everything(fake, rank_body):
    from app.config import Settings

    with TestClient(create_app(Settings(api_key=""), fake), headers={"X-TripMate-Ai-Key": ""}) as c:
        assert c.post("/v1/rank-pois", json=rank_body).status_code == 401


def test_too_many_candidates_is_422(client, rank_body):
    rank_body["candidates"] = [rank_body["candidates"][0]] * 201
    assert client.post("/v1/rank-pois", json=rank_body).status_code == 422


def test_ollama_down_maps_to_503(settings, rank_body):
    class Down(FakeOllama):
        async def embed(self, texts):
            raise OllamaUnavailable("down")

    with TestClient(create_app(settings, Down()), headers={"X-TripMate-Ai-Key": "test-key"}) as c:
        assert c.post("/v1/rank-pois", json=rank_body).status_code == 503


def test_ollama_timeout_maps_to_504(settings, explain_body):
    class Slow(FakeOllama):
        async def chat_json(self, system, user):
            raise OllamaTimeout("slow")

    with TestClient(create_app(settings, Slow()), headers={"X-TripMate-Ai-Key": "test-key"}) as c:
        assert c.post("/v1/explain-itinerary", json=explain_body).status_code == 504


def test_explain_end_to_end_uses_camel_case(settings, explain_body):
    fake = FakeOllama([explain_reply((1, "a"), (2, "b"), (3, "c"), (4, "d"))])
    with TestClient(create_app(settings, fake), headers={"X-TripMate-Ai-Key": "test-key"}) as c:
        r = c.post("/v1/explain-itinerary", json=explain_body)
    assert r.status_code == 200
    assert r.json()["items"][0] == {"sequenceNo": 1, "poiId": 12, "friendlyExplanation": "a"}
