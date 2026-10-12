"""Tạo dataset fine-tune (định dạng chat) cho model giải thích lịch trình.

Đầu vào: file JSONL, mỗi dòng là một lịch trình đã được nhóm viết lời giải thích mẫu:
    {"request": <JSON giống hệt BE gửi tới /v1/explain-itinerary>, "explanations": ["câu cho mục 1", "câu cho mục 2", ...]}

Đầu ra: file JSONL, mỗi dòng {"messages": [system, user, assistant]}. System và user được dựng bằng đúng hàm
mà service dùng lúc chạy (app.prompts.build_messages), nên prompt lúc huấn luyện và lúc chạy thật giống hệt nhau.

Cách dùng:
    python training/llm/build_dataset.py --input training/llm/examples.jsonl --output training/llm/data/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.explanation import InvalidModelOutputError, clean_explanation  # noqa: E402
from app.prompts import build_messages  # noqa: E402
from app.schemas import ExplanationRequest  # noqa: E402
from training.llm.generate_inputs import load_all_catalogs  # noqa: E402
from training.llm.validate_dataset import check_record  # noqa: E402

_CATALOG: list[dict] | None = None


def convert(line: str, line_no: int) -> dict:
    global _CATALOG
    record = json.loads(line)
    if _CATALOG is None:
        _CATALOG = load_all_catalogs()
    # Chỉ dữ liệu qua được validate_dataset mới được đưa vào huấn luyện.
    problems = check_record(record, _CATALOG)
    if problems:
        raise ValueError(f"line {line_no}: " + "; ".join(problems[:5]))
    request = ExplanationRequest.model_validate(record["request"])
    explanations = record["explanations"]
    if len(explanations) != len(request.items):
        raise ValueError(f"line {line_no}: {len(explanations)} explanations for {len(request.items)} items")

    items = []
    for item, text in zip(request.items, explanations):
        try:
            cleaned = clean_explanation(text)
        except InvalidModelOutputError as exc:
            raise ValueError(f"line {line_no}, sequenceNo {item.sequence_no}: {exc}") from exc
        items.append({"sequenceNo": item.sequence_no, "poiId": item.poi_id, "friendlyExplanation": cleaned})

    system, user = build_messages(request)
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps({"items": items}, ensure_ascii=False)},
        ]
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--eval-output", type=Path, help="Tách một phần làm tập đánh giá (không dùng để huấn luyện).")
    parser.add_argument("--eval-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    lines = [line for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [convert(line, number) for number, line in enumerate(lines, start=1)]
    random.Random(args.seed).shuffle(rows)

    eval_rows: list[dict] = []
    if args.eval_output and len(rows) > 1:
        cut = max(1, int(len(rows) * args.eval_ratio))
        eval_rows, rows = rows[:cut], rows[cut:]

    for path, data in ((args.output, rows), (args.eval_output, eval_rows)):
        if path is None:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for row in data:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {len(data)} examples -> {path}")


if __name__ == "__main__":
    main()
