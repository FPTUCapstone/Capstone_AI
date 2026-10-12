"""Chấm một model giải thích lịch trình trên tập đánh giá, theo đúng đường chạy của service.

Mỗi bản ghi được gửi qua app.explanation.ExplanationService với Ollama thật: cùng prompt, cùng JSON schema, cùng bước
kiểm tra đầu ra và số lần thử như production. Câu model viết được kiểm thêm bằng các quy tắc của validate_dataset.py
(giờ, số phút, tên POI, tiền, quyết định thay hệ thống, độ dài, ngôn ngữ). Kết quả từng bản ghi giữ cả câu tham
chiếu để nhóm so sánh khi chấm bằng mắt.

Cách dùng:
    python training/llm/evaluate_model.py --dataset training/llm/datasets/eval.jsonl --model qwen3:1.7b \
        --ollama http://localhost:11434 --output work/eval_base.jsonl --summary work/eval_base_summary.json
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

from app.config import Settings  # noqa: E402
from app.explanation import ExplanationFailedError, ExplanationService  # noqa: E402
from app.ollama_client import OllamaClient, OllamaError, OllamaTimeoutError  # noqa: E402
from app.schemas import ExplanationRequest  # noqa: E402
from training.llm.validate_dataset import check_record  # noqa: E402

_PROBLEM_KINDS = (
    ("longer than", "too_long"),
    ("one sentence", "not_one_sentence"),
    ("look like", "wrong_language"),
    ("mentions time", "time"),
    ("money", "money"),
    ("decision", "decision"),
    ("not in this itinerary", "unknown_poi"),
    ("phút", "duration"),
    ("tiếng", "duration"),
    ("minute", "duration"),
    ("hour", "duration"),
    ("CJK", "cjk"),
    ("not clean", "not_clean"),
)


def _problem_kind(problem: str) -> str:
    detail = problem.split(": ", 1)[-1]
    for needle, kind in _PROBLEM_KINDS:
        if needle in detail:
            return kind
    return "other"


async def evaluate_records(
    records: list[dict[str, Any]],
    http: httpx.AsyncClient,
    settings: Settings,
    catalog: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    service = ExplanationService(OllamaClient(http, keep_alive=settings.llm_keep_alive), settings)
    results: list[dict[str, Any]] = []
    for record in records:
        request = ExplanationRequest.model_validate(record["request"])
        language = record["request"].get("language", "vi")
        started = time.perf_counter()
        explanations: list[str] | None = None
        problems: list[str] = []
        try:
            response = await service.explain(request)
            explanations = [item.friendly_explanation for item in response.items]
            status = "ok"
            problems = check_record(
                {"id": record["id"], "request": record["request"], "explanations": explanations}, catalog
            )
        except ExplanationFailedError:
            status = "invalid_output"
        except OllamaTimeoutError:
            status = "timeout"
        except OllamaError:
            status = "ollama_error"
        results.append(
            {
                "id": record["id"],
                "language": language,
                "status": status,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "explanations": explanations,
                "reference": record.get("explanations"),
                "problems": problems,
            }
        )
    return results


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * fraction))] if ordered else 0.0


def _summarize_group(results: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [result for result in results if result["status"] == "ok"]
    sentences = [text for result in ok for text in result["explanations"]]
    problems = [problem for result in ok for problem in result["problems"]]
    latencies = [result["latency_ms"] for result in results]
    count = len(results)
    return {
        "records": count,
        "statuses": dict(Counter(result["status"] for result in results)),
        "ok_rate": round(len(ok) / count, 4) if count else 0.0,
        "clean_rate": round(sum(1 for result in ok if not result["problems"]) / count, 4) if count else 0.0,
        "sentences": len(sentences),
        "sentence_problem_rate": round(len(problems) / len(sentences), 4) if sentences else 0.0,
        "avg_chars": round(sum(len(text) for text in sentences) / len(sentences), 1) if sentences else 0.0,
        "problem_kinds": dict(Counter(_problem_kind(problem) for problem in problems)),
        "latency_ms": {
            "p50": _percentile(latencies, 0.5),
            "p95": _percentile(latencies, 0.95),
            "max": max(latencies) if latencies else 0.0,
        },
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {"all": _summarize_group(results)}
    for language in sorted({result["language"] for result in results}):
        summary[language] = _summarize_group([result for result in results if result["language"] == language])
    return summary


def main() -> None:
    from training.llm.generate_inputs import load_all_catalogs, load_catalog

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--ollama", default="http://localhost:11434")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-request budget in seconds (production: 9).")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--catalog", type=Path, help="Default: every poi_catalog*.json")
    args = parser.parse_args()

    records = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        records = records[: args.limit]
    settings = dataclasses.replace(
        Settings.from_env(),
        ollama_base_url=args.ollama.rstrip("/"),
        llm_model=args.model,
        llm_timeout_seconds=args.timeout,
    )

    async def run() -> list[dict[str, Any]]:
        async with httpx.AsyncClient(base_url=settings.ollama_base_url) as http:
            return await evaluate_records(records, http, settings, load_catalog(args.catalog) if args.catalog else load_all_catalogs())

    results = asyncio.run(run())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    summary = {"model": args.model, "dataset": args.dataset.name, **summarize(results)}
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
