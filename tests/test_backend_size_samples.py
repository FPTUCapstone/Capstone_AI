"""Mẫu cỡ BE cho benchmark (F5 của review BE UC-10): 60 ứng viên xếp hạng, lịch trình 8 và 12 mục, ngày 720 phút.

Mẫu cũ trong samples/ chỉ có 15 ứng viên và 3 mục, trong khi BE gửi tới 60 ứng viên (MaxProviderCandidates) và lịch
trình cả ngày; độ trễ đo trên mẫu nhỏ không nói được gì về lúc chạy thật.
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.test_contract import EXPLAIN, RANK, be_norm

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
EXPLAIN_SIZES = {"explain_request_8.json": 8, "explain_request_12.json": 12}


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read(name: str) -> dict:
    return json.loads((SAMPLES / name).read_text(encoding="utf-8"))


def test_rank_sample_has_sixty_distinct_candidates_and_backend_tokens() -> None:
    body = _read("rank_request_60.json")

    candidates = body["candidates"]
    assert len(candidates) == 60  # PersonalizationRankingOptions.MaxProviderCandidates
    assert len({candidate["poiId"] for candidate in candidates}) == 60
    assert body["preferenceTokens"] == [be_norm(token) for token in body["preferenceTokens"]]
    assert len(set(body["preferenceTokens"])) == len(body["preferenceTokens"])


@pytest.mark.parametrize(("name", "size"), EXPLAIN_SIZES.items())
def test_explain_samples_are_full_day_backend_inputs(name: str, size: int) -> None:
    body = _read(name)
    items = body["items"]

    assert [item["sequenceNo"] for item in items] == list(range(1, size + 1))
    tokens = body["context"]["preferenceTokens"]
    assert tokens == sorted({be_norm(token) for token in tokens})
    for item in items:
        assert item["tagNames"] == sorted(item["tagNames"], key=be_norm)
    arrivals = [datetime.fromisoformat(item["plannedArrivalUtc"]) for item in items]
    departures = [datetime.fromisoformat(item["plannedDepartureUtc"]) for item in items]
    assert all(a <= d for a, d in zip(arrivals, departures))
    assert all(d <= a for d, a in zip(departures, arrivals[1:]))
    start = datetime.fromisoformat(body["context"]["startAtUtc"])
    # AvailableMinutes tối đa của BE là 720 (CreateSchedulingRequestCommandValidator).
    assert body["context"]["totalDurationMinutes"] <= 720
    assert departures[-1] <= start + timedelta(minutes=720)
    assert any(item["kind"] == "rest" for item in items)


def test_backend_size_samples_are_accepted_by_the_service(client: TestClient) -> None:
    rank = _read("rank_request_60.json")

    response = client.post(RANK, json=rank)

    assert response.status_code == 200, response.text
    assert len(response.json()["ranked"]) == 60
    for name, size in EXPLAIN_SIZES.items():
        response = client.post(EXPLAIN, json=_read(name))
        assert response.status_code == 200, response.text
        assert len(response.json()["items"]) == size


def test_samples_are_reproducible_from_the_generator() -> None:
    generated = _load_script("make_backend_samples").build_samples()

    assert set(generated) == {"rank_request_60.json", *EXPLAIN_SIZES}
    for name, body in generated.items():
        assert body == _read(name), f"samples/{name} is stale; rerun scripts/make_backend_samples.py"


def test_benchmark_summary_reports_the_slowest_measured_call() -> None:
    summary = _load_script("benchmark").summarize([1.0, 3.5, 2.0], failures=0, cold_start=4.0, limit=10.0)

    assert summary["max"] == 3.5


def test_benchmark_measures_the_backend_size_samples_against_the_backend_timeouts() -> None:
    cases = {(path, sample.name): limit for path, sample, limit in _load_script("benchmark").CASES}

    assert cases[(RANK, "rank_request_60.json")] == 5.0
    assert cases[(EXPLAIN, "explain_request_8.json")] == 10.0
    assert cases[(EXPLAIN, "explain_request_12.json")] == 10.0
