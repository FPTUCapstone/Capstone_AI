"""Các lỗi được review xác nhận: gán nhầm lời giải thích, độ dài UTF-16, khóa mẫu, num_ctx, kết luận benchmark."""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.explanation import InvalidModelOutputError, clean_explanation, parse_model_output
from app.schemas import MAX_EXPLANATION_LENGTH, ExplanationRequest
from tests.conftest import itinerary_payload
from tests.fake_ollama import FakeOllama

REQUEST = ExplanationRequest.model_validate(itinerary_payload())  # 1: poiId 12, 2: nghỉ (null), 3: poiId 28


def _output(entries: list[tuple[int, int | None]]) -> str:
    return json.dumps(
        {"items": [{"sequenceNo": s, "poiId": p, "friendlyExplanation": f"Câu số {i}."} for i, (s, p) in enumerate(entries)]}
    )


# ---------- 1. Không gắn câu vào nhầm điểm ----------


@pytest.mark.parametrize(
    "entries",
    [
        [(1, 12), (3, 28), (3, 28)],  # trùng sequenceNo: câu của Chợ Hàn rơi vào mục nghỉ
        [(1, 12), (3, 28), (4, 99)],  # đánh số sai và poiId lạ
        [(2, 12), (1, None), (3, 28)],  # đánh số hoán vị: câu của bảo tàng thành câu của mục nghỉ
    ],
)
def test_output_whose_poi_ids_do_not_match_the_input_is_rejected(entries):
    with pytest.raises(InvalidModelOutputError):
        parse_model_output(_output(entries), REQUEST)


def test_misnumbered_output_with_matching_poi_ids_is_aligned_by_position():
    response = parse_model_output(_output([(100, 12), (101, None), (102, 28)]), REQUEST)
    assert [item.friendly_explanation for item in response.items] == ["Câu số 0.", "Câu số 1.", "Câu số 2."]


@pytest.mark.parametrize("rest_poi_id", [None, 0])
def test_a_rest_item_may_echo_a_null_or_zero_poi_id(rest_poi_id):
    response = parse_model_output(_output([(1, 12), (2, rest_poi_id), (3, 28)]), REQUEST)
    assert [item.poi_id for item in response.items] == [12, None, 28]


# ---------- 2. Độ dài theo UTF-16 như BE ----------


def _utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def test_explanation_length_is_measured_in_utf16_units_like_the_backend():
    text = "Một câu có biểu tượng " + "😀" * 300 + "."  # khoảng 320 code point nhưng hơn 600 đơn vị UTF-16
    cleaned = clean_explanation(text)
    assert _utf16_length(cleaned) <= MAX_EXPLANATION_LENGTH
    cleaned.encode("utf-8")  # không cắt đôi một cặp surrogate


def test_explanation_within_the_limit_is_kept_unchanged():
    text = "Bạn ghé bảo tàng để tìm hiểu văn hóa Chăm trong buổi sáng."
    assert clean_explanation(text) == text


# ---------- 3. Không chấp nhận khóa mẫu ----------


def test_service_refuses_the_placeholder_key_from_env_example(settings: Settings):
    placeholder = dataclasses.replace(settings, api_key="replace-with-a-long-random-secret")
    with pytest.raises(RuntimeError, match="AI_API_KEY"):
        placeholder.validate()


def test_env_example_ships_an_empty_key():
    lines = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8").splitlines()
    assert "AI_API_KEY=" in lines


# ---------- 4. num_ctx theo độ dài lịch trình ----------


def _long_payload(count: int) -> dict:
    payload = itinerary_payload()
    template = payload["items"][0]
    payload["items"] = []
    for number in range(1, count + 1):
        item = copy.deepcopy(template)
        item["sequenceNo"] = number
        item["poiId"] = 1000 + number
        payload["items"].append(item)
    return payload


def test_short_itineraries_keep_the_configured_context(client: TestClient, fake: FakeOllama):
    client.post("/v1/explain-itinerary", json=itinerary_payload())
    assert fake.last_chat_body["options"]["num_ctx"] == 4096


def test_long_itineraries_get_a_context_large_enough_for_prompt_and_output(client: TestClient, fake: FakeOllama):
    client.post("/v1/explain-itinerary", json=_long_payload(40))
    options = fake.last_chat_body["options"]
    prompt_chars = sum(len(message["content"]) for message in fake.last_chat_body["messages"])
    assert options["num_ctx"] > 4096
    assert options["num_ctx"] >= prompt_chars // 3 + options["num_predict"]


# ---------- 5. Kết luận của benchmark ----------


def _benchmark():
    path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmark_fails_when_any_run_fails():
    summary = _benchmark().summarize([8.6, 8.7, 8.9], failures=8, cold_start=12.0, limit=10.0)
    assert summary["ok"] is False


def test_benchmark_uses_nearest_rank_p95_so_an_outlier_counts():
    latencies = [1.0] * 9 + [12.0]
    summary = _benchmark().summarize(latencies, failures=0, cold_start=2.0, limit=10.0)
    assert summary["p95"] == 12.0 and summary["ok"] is False


def test_benchmark_reports_cold_start_separately_and_passes_when_everything_is_fast():
    summary = _benchmark().summarize([1.0, 1.2, 1.1], failures=0, cold_start=3.5, limit=10.0)
    assert summary["ok"] is True and summary["cold_start"] == 3.5
