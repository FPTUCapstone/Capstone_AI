"""Ghép câu giải thích (viết riêng) với đầu vào thành bản ghi dataset, mỗi ngôn ngữ một bản ghi.

Đầu vào: tệp JSON danh sách {"id", "request"} (từ generate_inputs.py) và tệp JSON {id: {"vi": [...], "en": [...]}}.
Đầu ra: JSONL {"id": "<id>-vi"|"<id>-en", "request", "explanations"}. Bản tiếng Việt giữ request đúng như BE gửi (không
có trường language); bản tiếng Anh thêm "language": "en".

Cách dùng:
    python training/llm/merge_texts.py --inputs work/eval_batch_1_inputs.json --texts work/eval_batch_1_texts.json \
        --output work/eval_batch_1.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

LANGUAGES = ("vi", "en")


def merge(inputs: list[dict[str, Any]], texts: dict[str, dict[str, list[str]]]) -> list[dict[str, Any]]:
    known = {row["id"] for row in inputs}
    extra = sorted(set(texts) - known)
    missing = sorted(known - set(texts))
    if extra or missing:
        raise ValueError(f"texts do not match inputs (missing: {missing}, unknown: {extra})")

    records: list[dict[str, Any]] = []
    for row in inputs:
        for language in LANGUAGES:
            request = copy.deepcopy(row["request"])
            if language != "vi":
                request["language"] = language
            records.append(
                {"id": f"{row['id']}-{language}", "request": request, "explanations": texts[row["id"]].get(language)}
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--texts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    texts = json.loads(args.texts.read_text(encoding="utf-8"))
    records = merge(inputs, texts)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} records -> {args.output}")


if __name__ == "__main__":
    main()
