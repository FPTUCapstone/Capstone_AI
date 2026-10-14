"""Kernel đo CPU: chọn lịch trình theo số điểm dừng và tóm tắt số đo."""

from __future__ import annotations

import hashlib
import json

from training.llm.kaggle import bench_cpu, package


def _record(record_id: str, items: int, language: str = "vi") -> dict:
    request = {"items": [{"sequenceNo": n + 1, "poiId": n + 1} for n in range(items)], "context": {}}
    if language == "en":
        request["language"] = "en"
    return {"id": record_id, "request": request}


def test_picks_one_itinerary_per_size_and_language():
    records = [_record("a", 2), _record("b", 4), _record("c", 4, "en"), _record("d", 2, "en")]

    cases = bench_cpu.pick_itineraries(records, item_counts=(2, 4), languages=("vi", "en"))

    assert [(c["id"], c["items"], c["language"]) for c in cases] == [("a", 2, "vi"), ("d", 2, "en"), ("b", 4, "vi"), ("c", 4, "en")]


def test_shortens_the_closest_longer_itinerary_when_no_exact_size_exists():
    records = [_record("long", 9), _record("seven", 7)]

    [case] = bench_cpu.pick_itineraries(records, item_counts=(6,), languages=("vi",))

    assert case["id"] == "seven"
    assert [item["sequenceNo"] for item in case["request"]["items"]] == [1, 2, 3, 4, 5, 6]
    assert len(records[1]["request"]["items"]) == 7  # bản ghi gốc không bị sửa


def _call(model, items, total, first=False, valid=True):
    return {
        "model": model, "items": items, "language": "vi", "first_call": first, "total_s": total,
        "prompt_tokens": 1000, "prompt_s": total / 2, "output_tokens": 100, "output_s": total / 2,
        "output_tokens_per_s": 200 / total, "valid": valid,
    }


def test_summary_uses_the_median_and_skips_the_model_loading_call():
    calls = [_call("m", 2, 60.0, first=True), _call("m", 2, 4.0), _call("m", 2, 6.0), _call("m", 2, 20.0, valid=False)]

    [row] = bench_cpu.summarize(calls, budget=9.0)

    assert row["runs"] == 3 and row["total_s"] == 6.0 and row["within_budget"] is True
    assert row["valid_outputs"] == 2


def test_summary_flags_sizes_over_the_service_budget():
    [row] = bench_cpu.summarize([_call("m", 8, 15.0), _call("m", 8, 16.0)], budget=9.0)

    assert row["within_budget"] is False


def test_records_the_checksum_of_the_benchmarked_gguf(tmp_path, monkeypatch):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"v5 weights")
    monkeypatch.setattr(bench_cpu, "STATUS", {})

    bench_cpu.record_gguf_provenance(gguf)

    assert bench_cpu.STATUS["gguf"] == str(gguf)
    assert bench_cpu.STATUS["ggufSha256"] == hashlib.sha256(b"v5 weights").hexdigest()


def test_bench_kernel_runs_on_cpu_and_reads_the_trained_model_from_the_training_kernel(tmp_path):
    repo = tmp_path / "repo"
    (repo / "training/llm/kaggle").mkdir(parents=True)
    (repo / "training/llm/kaggle/bench_cpu.py").write_text("print('bench')\n", encoding="utf-8")

    ids = package.build_bench_kernel(repo, tmp_path / "out", owner="someone")

    meta = json.loads((tmp_path / "out" / "bench-kernel" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert ids["kernel"] == "someone/tripmate-explainer-cpu-bench" == meta["id"]
    assert meta["enable_gpu"] == "false" and meta["is_private"] == "true" and meta["enable_internet"] == "true"
    assert meta["docker_image_pinning_type"] == "original"
    assert meta["dataset_sources"] == ["someone/tripmate-ai-training-bundle"]
    assert meta["kernel_sources"] == ["someone/tripmate-explainer-qlora"]
    assert (tmp_path / "out" / "bench-kernel" / meta["code_file"]).read_text(encoding="utf-8") == "print('bench')\n"


def test_measure_sends_the_service_prompt_and_reads_ollama_timings(monkeypatch):
    from pathlib import Path

    from tests.conftest import itinerary_payload
    from tests.fake_ollama import FakeOllama

    fake = FakeOllama()
    sent = {}

    def post(path, body, timeout=600.0):
        sent.update(body)
        status, payload = fake.respond("POST", path, body)
        assert status == 200
        return {**payload, "prompt_eval_count": 900, "prompt_eval_duration": 3_000_000_000,
                "eval_count": 120, "eval_duration": 4_000_000_000, "load_duration": 0}

    monkeypatch.setattr(bench_cpu, "_post", post)
    monkeypatch.setattr(bench_cpu, "REPO", Path(__file__).resolve().parents[1])
    case = {"id": "x", "items": 3, "language": "vi", "request": itinerary_payload()}

    call = bench_cpu.measure("qwen3:1.7b", case, first_call=False)

    assert sent["think"] is False and sent["keep_alive"] == -1 and sent["options"]["num_predict"] == 3 * 160 + 64
    assert call["valid"] is True
    assert (call["prompt_s"], call["output_s"], call["output_tokens_per_s"]) == (3.0, 4.0, 30.0)
