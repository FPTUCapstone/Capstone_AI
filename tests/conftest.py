from __future__ import annotations

import dataclasses
from collections.abc import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import API_KEY_HEADER, create_app
from tests.fake_ollama import FakeOllama

TEST_KEY = "test-only-shared-key"


@pytest.fixture
def settings() -> Settings:
    return dataclasses.replace(
        Settings.from_env(),
        api_key=TEST_KEY,
        allow_anonymous=False,
        ollama_base_url="http://ollama.test",
        embedding_model="bge-m3",
        llm_model="qwen3:1.7b",
        llm_timeout_seconds=5.0,
        # Nạp sẵn model lúc khởi động gọi thêm Ollama; tắt ở đây để số lần gọi trong các test khác không đổi.
        model_warmup=False,
    )


@pytest.fixture
def fake() -> FakeOllama:
    return FakeOllama()


@pytest.fixture
def client(settings: Settings, fake: FakeOllama) -> Iterator[TestClient]:
    http = httpx.AsyncClient(transport=fake.transport(), base_url=settings.ollama_base_url)
    with TestClient(create_app(settings, http_client=http)) as test_client:
        test_client.headers[API_KEY_HEADER] = TEST_KEY
        yield test_client


def itinerary_payload() -> dict:
    """Payload giống hệt JSON mà BE gửi (ItineraryExplanationInput, camelCase, enum dạng chữ thường)."""
    return {
        "items": [
            {
                "sequenceNo": 1,
                "poiId": 12,
                "poiName": "Bảo tàng Điêu khắc Chăm",
                "categoryName": "Bảo tàng",
                "tagNames": ["lịch sử", "văn hóa"],  # NormalizeTags: xếp theo bản đã chuẩn hóa
                "kind": "visit",
                "isMandatory": True,
                "plannedArrivalUtc": "2026-10-20T01:30:00+00:00",
                "plannedDepartureUtc": "2026-10-20T02:30:00+00:00",
                "stayDurationMinutes": 60,
                "estimatedCost": 60000,
                "travelDurationToNextMinutes": 15,
                "cspRecommendationReason": "Mandatory location",
            },
            {
                "sequenceNo": 2,
                "poiId": None,
                "poiName": None,
                "categoryName": None,
                "tagNames": [],
                "kind": "rest",
                "isMandatory": False,
                "plannedArrivalUtc": "2026-10-20T02:45:00+00:00",
                "plannedDepartureUtc": "2026-10-20T03:15:00+00:00",
                "stayDurationMinutes": 30,
                "estimatedCost": None,
                "travelDurationToNextMinutes": 10,
                "cspRecommendationReason": "Free/rest time",
            },
            {
                "sequenceNo": 3,
                "poiId": 28,
                "poiName": "Chợ Hàn",
                "categoryName": "Chợ",
                "tagNames": ["ẩm thực", "mua sắm"],
                "kind": "visit",
                "isMandatory": False,
                "plannedArrivalUtc": "2026-10-20T03:25:00+00:00",
                "plannedDepartureUtc": "2026-10-20T04:25:00+00:00",
                "stayDurationMinutes": 60,
                "estimatedCost": 0,
                "travelDurationToNextMinutes": None,
                "cspRecommendationReason": "Suggested nearby location",
            },
        ],
        "context": {
            "preferenceTokens": ["am thuc", "van hoa"],  # bỏ dấu, chữ thường, bỏ trùng, sắp xếp ordinal
            "startAtUtc": "2026-10-20T01:00:00+00:00",
            "timeZoneId": "Asia/Ho_Chi_Minh",
            "totalDurationMinutes": 240,
        },
    }
