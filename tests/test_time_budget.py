"""Ngân sách thời gian của lời giải thích: mọi lần thử dùng chung một hạn chót LLM_TIMEOUT_SECONDS.

BE (TripMateAiExplanationProvider) chờ mỗi lần gọi tối đa AiExplanation__TimeoutSeconds và không thử lại khi
hết giờ, nên service phải trả lời trong LLM_TIMEOUT_SECONDS kể cả khi phải thử lại. Đồng hồ ở đây là giả:
mỗi lần gọi /api/chat "tốn" một số giây cố định, và timeout đọc mà httpx nhận được được ghi lại để kiểm tra.
"""

from __future__ import annotations

import dataclasses
import time as real_time
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

import app.explanation as explanation_module
from app.config import Settings
from app.main import API_KEY_HEADER, create_app
from tests.conftest import TEST_KEY, itinerary_payload
from tests.fake_ollama import FakeOllama

BUDGET = 5.0


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake_clock = FakeClock()
    # Chỉ thay monotonic(); các hàm khác của module time (nếu explanation.py dùng) vẫn là hàm thật.
    public = {name: getattr(real_time, name) for name in dir(real_time) if not name.startswith("_")}
    monkeypatch.setattr(explanation_module, "time", SimpleNamespace(**{**public, "monotonic": fake_clock.monotonic}))
    return fake_clock


def _timed_client(
    settings: Settings, fake: FakeOllama, clock: FakeClock, seconds_per_chat: float
) -> tuple[TestClient, list[float]]:
    read_timeouts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            read_timeouts.append(request.extensions["timeout"]["read"])
            clock.now += seconds_per_chat
        return fake.handler(request)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=settings.ollama_base_url)
    client = TestClient(create_app(settings, http_client=http))
    client.headers[API_KEY_HEADER] = TEST_KEY
    return client, read_timeouts


@pytest.fixture
def budget_settings(settings: Settings) -> Settings:
    return dataclasses.replace(settings, llm_timeout_seconds=BUDGET, explanation_max_attempts=2)


def test_first_attempt_gets_the_whole_budget_as_its_read_timeout(
    budget_settings: Settings, fake: FakeOllama, clock: FakeClock
) -> None:
    client, read_timeouts = _timed_client(budget_settings, fake, clock, seconds_per_chat=1.0)

    with client:
        response = client.post("/v1/explain-itinerary", json=itinerary_payload())

    assert response.status_code == 200, response.text
    assert read_timeouts == [pytest.approx(BUDGET)]


def test_retry_only_gets_what_is_left_of_the_shared_budget(
    budget_settings: Settings, fake: FakeOllama, clock: FakeClock
) -> None:
    fake.chat_modes_queue = ["missing_item", "ok"]
    client, read_timeouts = _timed_client(budget_settings, fake, clock, seconds_per_chat=2.0)

    with client:
        response = client.post("/v1/explain-itinerary", json=itinerary_payload())

    assert response.status_code == 200, response.text
    # Lần 1 tốn 2 giây và trả sai: lần 2 chỉ còn 3 giây, không được nhận lại trọn 5 giây.
    assert read_timeouts == [pytest.approx(BUDGET), pytest.approx(BUDGET - 2.0)]


def test_no_retry_when_less_than_the_minimum_attempt_time_is_left(
    budget_settings: Settings, fake: FakeOllama, clock: FakeClock
) -> None:
    fake.chat_mode = "missing_item"
    # Lần 1 tốn 4 giây: còn 1 giây, ít hơn 1,5 giây tối thiểu cho một lần thử.
    client, read_timeouts = _timed_client(budget_settings, fake, clock, seconds_per_chat=BUDGET - 1.0)

    with client:
        response = client.post("/v1/explain-itinerary", json=itinerary_payload())

    assert response.status_code == 422
    assert fake.chat_calls == 1
    assert read_timeouts == [pytest.approx(BUDGET)]


def test_retry_still_runs_when_just_over_the_minimum_is_left(
    budget_settings: Settings, fake: FakeOllama, clock: FakeClock
) -> None:
    fake.chat_modes_queue = ["missing_item", "ok"]
    # Lần 1 tốn 3,4 giây: còn 1,6 giây, vẫn đủ cho một lần thử nữa.
    client, read_timeouts = _timed_client(budget_settings, fake, clock, seconds_per_chat=BUDGET - 1.6)

    with client:
        response = client.post("/v1/explain-itinerary", json=itinerary_payload())

    assert response.status_code == 200, response.text
    assert read_timeouts == [pytest.approx(BUDGET), pytest.approx(1.6)]
