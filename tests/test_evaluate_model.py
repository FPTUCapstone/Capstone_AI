"""Chấm model trên tập đánh giá qua đúng đường chạy của service (ở đây với Ollama giả)."""

from __future__ import annotations

import asyncio

import httpx

from tests.fake_ollama import FakeOllama
from training.llm import evaluate_model, generate_inputs

CATALOG = generate_inputs.load_catalog()


def _records(count: int = 3) -> list[dict]:
    rows = generate_inputs.generate(count, 21, CATALOG, "e")
    records = []
    for row in rows:
        texts = ["Một câu tham chiếu ngắn cho mục này trong lịch trình của bạn."] * len(row["request"]["items"])
        records.append({"id": f"{row['id']}-vi", "request": row["request"], "explanations": texts})
    return records


def _run(fake: FakeOllama, records: list[dict], settings) -> list[dict]:
    async def go() -> list[dict]:
        async with httpx.AsyncClient(transport=fake.transport(), base_url=settings.ollama_base_url) as http:
            return await evaluate_model.evaluate_records(records, http, settings, CATALOG)

    return asyncio.run(go())


def test_evaluate_runs_the_service_and_keeps_model_output(settings):
    fake = FakeOllama()
    records = _records()

    results = _run(fake, records, settings)

    assert [result["id"] for result in results] == [record["id"] for record in records]
    assert all(result["status"] == "ok" for result in results)
    assert all(len(result["explanations"]) == len(record["request"]["items"]) for result, record in zip(results, records))
    assert all(result["reference"] == record["explanations"] for result, record in zip(results, records))
    assert fake.chat_calls == len(records)


def test_evaluate_records_invalid_output_and_ollama_errors(settings):
    invalid = FakeOllama()
    invalid.chat_mode = "not_json"
    failing = FakeOllama()
    failing.status_override = 500

    assert {result["status"] for result in _run(invalid, _records(2), settings)} == {"invalid_output"}
    assert {result["status"] for result in _run(failing, _records(2), settings)} == {"ollama_error"}


def test_summary_reports_rates_problem_kinds_and_latency_per_language():
    results = [
        {"id": "a-vi", "language": "vi", "status": "ok", "latency_ms": 100.0, "explanations": ["Câu hay."], "problems": []},
        {
            "id": "b-vi",
            "language": "vi",
            "status": "ok",
            "latency_ms": 300.0,
            "explanations": ["Câu một.", "Câu hai."],
            "problems": ["b-vi #1: mentions money or prices", "b-vi #2: 340 characters, longer than 300"],
        },
        {"id": "c-en", "language": "en", "status": "invalid_output", "latency_ms": 900.0, "explanations": None, "problems": []},
    ]

    summary = evaluate_model.summarize(results)

    assert summary["vi"]["records"] == 2 and summary["vi"]["ok_rate"] == 1.0
    assert summary["vi"]["clean_rate"] == 0.5
    assert summary["vi"]["sentence_problem_rate"] == round(2 / 3, 4)
    assert summary["vi"]["problem_kinds"] == {"money": 1, "too_long": 1}
    assert summary["en"]["ok_rate"] == 0.0 and summary["en"]["statuses"] == {"invalid_output": 1}
    assert summary["all"]["records"] == 3
    assert summary["all"]["latency_ms"]["max"] == 900.0
