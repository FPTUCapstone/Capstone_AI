"""Kiểm tra ngôn ngữ của lời giải thích và giới hạn số lời gọi LLM chạy cùng lúc."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import time
import unicodedata
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.explanation import InvalidModelOutputError, clean_explanation
from app.main import API_KEY_HEADER, create_app
from tests.conftest import TEST_KEY, itinerary_payload
from tests.fake_ollama import FakeOllama

DATASETS = Path(__file__).resolve().parents[1] / "training" / "llm" / "datasets"


# ---------- Ngôn ngữ của lời giải thích ----------


def test_english_explanation_is_rejected_for_a_vietnamese_request() -> None:
    with pytest.raises(InvalidModelOutputError, match="Vietnamese"):
        clean_explanation("Visit the Cham Museum at 08:30 because it matches your interest in culture.", "vi")


def test_a_vietnamese_place_name_alone_passes_the_vietnamese_check() -> None:
    """Giới hạn đã biết (MVP): kiểm tra tiếng Việt chỉ đòi một chữ có dấu, nên tên POI tiếng Việt đủ để một câu
    tiếng Anh đi qua. Siết lại (mask tên POI rồi đòi tín hiệu tiếng Việt thật) là việc sau MVP, xem mục "Giới hạn
    hiện tại" trong README. Khi siết, test này phải đổi theo cùng lúc với README."""
    assert clean_explanation("Visit Chợ Hàn for local food.", "vi") == "Visit Chợ Hàn for local food."


@pytest.mark.parametrize(
    "text",
    [
        "Bảo tàng Chăm phù hợp sở thích văn hóa của bạn。",
        "Bảo tàng Chăm phù hợp sở thích văn hóa của bạn！",
        "Bạn ghé chợ，rồi nghỉ ngơi.",
        "Bạn ghé 「Chợ Hàn」 lúc 09:00.",
    ],
)
@pytest.mark.parametrize("language", ["vi", "en", None])
def test_cjk_and_fullwidth_punctuation_is_rejected_in_any_language(text: str, language: str | None) -> None:
    with pytest.raises(InvalidModelOutputError, match="punctuation"):
        clean_explanation(text, language)


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("Bảo tàng Điêu khắc Chăm fits your interest in culture.", "en"),  # tên riêng tiếng Việt trong câu tiếng Anh
        ("Take a short break at 09:45 before the rest of the trip.", "en"),
        ("Bạn ghé Кафе để nghỉ chân.", "vi"),  # POI thật trong catalog có tên chữ Kirin
        ("ĐI DẠO BÃI BIỂN MỸ KHÊ.", "vi"),
        ("Visit the Cham Museum at 08:30.", None),  # không chỉ định ngôn ngữ: giữ hành vi cũ
    ],
)
def test_explanations_in_the_requested_language_are_accepted(text: str, language: str | None) -> None:
    assert clean_explanation(text, language) == text


def test_decomposed_vietnamese_is_normalized_to_nfc_and_accepted() -> None:
    composed = "Bạn ghé chợ Hàn lúc 09:00 để thưởng thức ẩm thực."
    decomposed = unicodedata.normalize("NFD", composed)
    assert decomposed != composed

    assert clean_explanation(decomposed, "vi") == composed


def test_english_output_for_a_vietnamese_request_is_retried(client: TestClient, fake: FakeOllama) -> None:
    fake.chat_modes_queue = ["english", "ok"]

    response = client.post("/v1/explain-itinerary", json=itinerary_payload())

    assert response.status_code == 200, response.text
    assert fake.chat_calls == 2


def test_persistently_english_output_returns_422(client: TestClient, fake: FakeOllama) -> None:
    fake.chat_mode = "english"

    response = client.post("/v1/explain-itinerary", json=itinerary_payload())

    assert response.status_code == 422
    assert fake.chat_calls == 2


def test_every_committed_dataset_explanation_passes_the_language_checks() -> None:
    files = sorted(DATASETS.glob("*.jsonl"))
    assert files, f"no datasets in {DATASETS}"
    problems: list[str] = []
    checked = 0
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            language = record["request"].get("language", "vi")
            for index, text in enumerate(record["explanations"]):
                checked += 1
                try:
                    clean_explanation(text, language)
                except InvalidModelOutputError as exc:
                    problems.append(f"{path.name} {record['id']}[{index}]: {exc}")

    assert checked > 0
    assert not problems, "\n".join(problems[:20])


# ---------- Số lời gọi LLM cùng lúc (Ollama mặc định OLLAMA_NUM_PARALLEL=1) ----------


async def _explain_concurrently(
    settings: Settings,
    fake: FakeOllama,
    payloads: list[dict],
    chat_seconds: float,
    chat_log: list[tuple[float, str]],
) -> list[tuple[int, float]]:
    """Gửi các request cùng lúc tới service; Ollama giả xử lý /api/chat lần lượt từng cái (khóa + ngủ)."""
    lock = asyncio.Lock()

    async def serialized(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/api/chat":
            return fake.handler(request)
        async with lock:
            chat_log.append((request.extensions["timeout"]["read"], json.loads(request.content)["messages"][-1]["content"]))
            await asyncio.sleep(chat_seconds)
            return fake.handler(request)

    http = httpx.AsyncClient(transport=httpx.MockTransport(serialized), base_url=settings.ollama_base_url)
    app = create_app(settings, http_client=http)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://ai", headers={API_KEY_HEADER: TEST_KEY}, timeout=30
        ) as ai:

            async def call(payload: dict) -> tuple[int, float]:
                started = time.perf_counter()
                response = await ai.post("/v1/explain-itinerary", json=payload)
                return response.status_code, time.perf_counter() - started

            return await asyncio.gather(*(call(payload) for payload in payloads))


def _run(settings: Settings, fake: FakeOllama, chat_seconds: float, payloads: list[dict] | None = None):
    chat_log: list[tuple[float, str]] = []
    payloads = payloads or [itinerary_payload(), itinerary_payload()]
    results = asyncio.run(_explain_concurrently(settings, fake, payloads, chat_seconds, chat_log))
    return sorted(results), chat_log


def test_second_concurrent_request_fails_fast_when_the_budget_cannot_cover_a_wait(
    settings: Settings, fake: FakeOllama
) -> None:
    # Ngân sách 1 giây nhỏ hơn thời gian tối thiểu cho một lần gọi (1.5 giây): không chờ lượt, báo bận ngay.
    results, _ = _run(dataclasses.replace(settings, llm_timeout_seconds=1.0), fake, chat_seconds=0.6)

    assert [code for code, _ in results] == [200, 503]
    assert results[1][1] < 0.3
    assert fake.chat_calls == 1


def test_second_concurrent_request_waits_for_the_slot_when_the_budget_allows(
    settings: Settings, fake: FakeOllama
) -> None:
    results, chat_log = _run(dataclasses.replace(settings, llm_timeout_seconds=5.0), fake, chat_seconds=0.3)

    assert [code for code, _ in results] == [200, 200]
    assert fake.chat_calls == 2
    # Thời gian chờ lượt tính vào cùng hạn chót: lần gọi thứ hai chỉ còn phần ngân sách sau khi chờ.
    first, second = (timeout for timeout, _ in chat_log)
    assert first == pytest.approx(5.0, abs=0.1)
    assert second <= 5.0 - 0.25


def test_waiting_for_a_slot_gives_up_before_the_attempt_budget_runs_out(settings: Settings, fake: FakeOllama) -> None:
    # Ngân sách 2 giây: chỉ chờ tối đa 2 - 1.5 = 0.5 giây, trong khi request đầu giữ lượt 1.2 giây.
    results, _ = _run(dataclasses.replace(settings, llm_timeout_seconds=2.0), fake, chat_seconds=1.2)

    assert [code for code, _ in results] == [200, 503]
    assert 0.4 <= results[1][1] < 1.0
    assert fake.chat_calls == 1


def test_the_slot_is_held_across_retries(settings: Settings, fake: FakeOllama) -> None:
    other = itinerary_payload()
    other["items"][0]["poiName"] = "Cầu Rồng"
    fake.chat_modes_queue = ["cjk", "ok", "ok"]  # lần gọi đầu tiên (của request nào đến trước) phải thử lại

    results, chat_log = _run(
        dataclasses.replace(settings, llm_timeout_seconds=5.0), fake, chat_seconds=0.1, payloads=[itinerary_payload(), other]
    )

    assert [code for code, _ in results] == [200, 200]
    owners = ["other" if "Cầu Rồng" in prompt else "first" for _, prompt in chat_log]
    assert owners[0] == owners[1] != owners[2]


def test_more_slots_allow_concurrent_requests(settings: Settings, fake: FakeOllama) -> None:
    results, _ = _run(
        dataclasses.replace(settings, llm_timeout_seconds=1.0, llm_max_concurrency=2), fake, chat_seconds=0.3
    )

    assert [code for code, _ in results] == [200, 200]
