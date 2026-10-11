import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.fake_ollama import FakeOllama

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
KEY = "test-key"


@pytest.fixture
def settings() -> Settings:
    # Embedding giả là túi-từ thưa nên độ giống thấp; hạ ngưỡng để điểm không bị cắt về 0.
    return Settings(
        api_key=KEY,
        llm_max_retries=1,
        ranking_similarity_floor=0.0,
        ranking_similarity_ceiling=0.6,
    )


@pytest.fixture
def fake() -> FakeOllama:
    return FakeOllama()


@pytest.fixture
def client(settings, fake):
    with TestClient(create_app(settings, fake), headers={"X-TripMate-Ai-Key": KEY}) as c:
        yield c


@pytest.fixture
def rank_body() -> dict:
    return json.loads((SAMPLES / "rank_request.json").read_text(encoding="utf-8"))


@pytest.fixture
def explain_body() -> dict:
    return json.loads((SAMPLES / "explain_request.json").read_text(encoding="utf-8"))
