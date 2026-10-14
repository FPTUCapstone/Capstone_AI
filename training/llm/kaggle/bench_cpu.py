"""Kernel Kaggle chạy CPU (không GPU): đo model giải thích gốc và model đã fine-tune trên CPU, tách thời gian đọc
prompt và thời gian viết câu trả lời, theo số điểm dừng của lịch trình.

Đầu vào:
- dataset tripmate-ai-training-bundle: code service (prompt thật) và dữ liệu (lịch trình mẫu);
- output của kernel tripmate-explainer-qlora: tripmate-explainer-q4_k_m.gguf.

Mỗi lần gọi gửi đúng prompt, JSON schema, num_ctx và num_predict mà ExplanationService gửi, và đọc số liệu Ollama trả
về: prompt_eval_count/duration (đọc prompt), eval_count/duration (viết), load_duration (nạp model).
Kết quả trong /kaggle/working: bench.jsonl (từng lần gọi), bench_summary.json, bench_report.md, status.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any

INPUT = Path(os.environ.get("TRIPMATE_KERNEL_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("TRIPMATE_KERNEL_WORK", "/kaggle/working"))
REPO = Path("/tmp/repo")
# Đổi được khi chạy đo trên máy khác (ví dụ Ollama trên Windows: http://host.docker.internal:11434).
OLLAMA = os.environ.get("TRIPMATE_BENCH_OLLAMA", "http://127.0.0.1:11434")
BASE_MODEL = "qwen3:1.7b"
TUNED_MODEL = "tripmate-explainer"
# Cùng phiên bản với kernel huấn luyện (run_kernel.py): số liệu tốc độ phụ thuộc phiên bản Ollama.
OLLAMA_VERSION = "0.40.3"
OLLAMA_INSTALLER = Path(f"/tmp/ollama-install-v{OLLAMA_VERSION}.sh")
OLLAMA_INSTALLER_URL = f"https://github.com/ollama/ollama/releases/download/v{OLLAMA_VERSION}/install.sh"
OLLAMA_INSTALLER_SHA256 = "25f64b810b947145095956533e1bdf56eacea2673c55a7e586be4515fc882c9f"
ITEM_COUNTS = (2, 4, 6, 8)
LANGUAGES = ("vi", "en")
RUNS = 3
# Ngân sách thời gian của service cho một lời giải thích (LLM_TIMEOUT_SECONDS) và thời gian BE chờ.
SERVICE_BUDGET_SECONDS = 9.0
STATUS: dict[str, Any] = {}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def run(command: str, cwd: Path | None = None) -> None:
    log(f"$ {command}")
    subprocess.run(command, shell=True, check=True, cwd=cwd)


def pick_itineraries(records: list[dict[str, Any]], item_counts=ITEM_COUNTS, languages=LANGUAGES) -> list[dict[str, Any]]:
    """Một lịch trình cho mỗi (số điểm dừng, ngôn ngữ): bản ghi đầu tiên có đúng số điểm đó, không có thì cắt bớt bản
    ghi dài hơn ngắn nhất (giữ các mục đầu, đánh lại sequenceNo)."""
    picked = []
    for count in item_counts:
        for language in languages:
            same_language = [r for r in records if r["request"].get("language", "vi") == language]
            exact = [r for r in same_language if len(r["request"]["items"]) == count]
            longer = sorted(
                (r for r in same_language if len(r["request"]["items"]) > count), key=lambda r: len(r["request"]["items"])
            )
            source = exact[0] if exact else (longer[0] if longer else None)
            if source is None:
                continue
            request = json.loads(json.dumps(source["request"]))
            request["items"] = request["items"][:count]
            for number, item in enumerate(request["items"], start=1):
                item["sequenceNo"] = number
            picked.append({"id": source["id"], "items": count, "language": language, "request": request})
    return picked


def summarize(calls: list[dict[str, Any]], budget: float = SERVICE_BUDGET_SECONDS) -> list[dict[str, Any]]:
    """Trung vị theo (model, số điểm dừng, ngôn ngữ), bỏ lần gọi đầu tiên của mỗi model (có nạp model)."""
    groups: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for call in calls:
        if call.get("error") or call.get("first_call"):
            continue
        groups.setdefault((call["model"], call["items"], call["language"]), []).append(call)
    rows = []
    for (model, items, language), group in sorted(groups.items()):
        total = statistics.median(c["total_s"] for c in group)
        rows.append({
            "model": model,
            "items": items,
            "language": language,
            "runs": len(group),
            "prompt_tokens": round(statistics.median(c["prompt_tokens"] for c in group)),
            "prompt_s": round(statistics.median(c["prompt_s"] for c in group), 2),
            "output_tokens": round(statistics.median(c["output_tokens"] for c in group)),
            "output_s": round(statistics.median(c["output_s"] for c in group), 2),
            "total_s": round(total, 2),
            "output_tokens_per_s": round(statistics.median(c["output_tokens_per_s"] for c in group), 1),
            "within_budget": total <= budget,
            "valid_outputs": sum(1 for c in group if c["valid"]),
        })
    return rows


def _post(path: str, body: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    request = urllib.request.Request(
        OLLAMA + path, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _ns_to_s(value: int | None) -> float:
    return (value or 0) / 1e9


def record_gguf_provenance(gguf: Path) -> None:
    """Record the exact model file measured by this benchmark."""
    digest = hashlib.sha256()
    with gguf.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    STATUS["gguf"] = str(gguf)
    STATUS["ggufSha256"] = digest.hexdigest()


def measure(model: str, case: dict[str, Any], first_call: bool) -> dict[str, Any]:
    sys.path.insert(0, str(REPO))
    from app.explanation import InvalidModelOutputError, context_size, max_output_tokens, parse_model_output
    from app.prompts import build_messages, response_schema
    from app.schemas import ExplanationRequest

    request = ExplanationRequest.model_validate(case["request"])
    system, user = build_messages(request)
    num_predict = max_output_tokens(len(request.items))
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        "format": response_schema(len(request.items)),
        "think": False,
        "keep_alive": -1,
        "options": {"temperature": 0.3, "num_ctx": context_size(system, user, num_predict, 4096), "num_predict": num_predict},
    }
    started = time.perf_counter()
    data = _post("/api/chat", body)
    wall = time.perf_counter() - started
    try:
        parse_model_output(data["message"]["content"], request)
        valid = True
    except (InvalidModelOutputError, KeyError, TypeError):
        valid = False
    output_tokens = data.get("eval_count") or 0
    output_s = _ns_to_s(data.get("eval_duration"))
    return {
        "model": model,
        "id": case["id"],
        "items": case["items"],
        "language": case["language"],
        "first_call": first_call,
        "total_s": round(wall, 3),
        "load_s": round(_ns_to_s(data.get("load_duration")), 3),
        "prompt_tokens": data.get("prompt_eval_count") or 0,
        "prompt_s": round(_ns_to_s(data.get("prompt_eval_duration")), 3),
        "output_tokens": output_tokens,
        "output_s": round(output_s, 3),
        "output_tokens_per_s": round(output_tokens / output_s, 2) if output_s else 0.0,
        "prompt_chars": len(system) + len(user),
        "valid": valid,
        "explanations": [len(item.get("friendlyExplanation", "")) for item in json.loads(data["message"]["content"]).get("items", [])]
        if valid else None,
    }


def setup() -> None:
    bundles = sorted(INPUT.rglob("app/explanation.py"))
    if not bundles:
        raise FileNotFoundError(f"No bundle under {INPUT}")
    shutil.copytree(bundles[0].parents[1], REPO, dirs_exist_ok=True)
    run(f"{sys.executable} -m pip install -q -r requirements.txt", cwd=REPO)
    ggufs = sorted(INPUT.rglob("tripmate-explainer-q4_k_m.gguf"))
    if not ggufs:
        raise FileNotFoundError(f"No tripmate-explainer-q4_k_m.gguf under {INPUT}")
    record_gguf_provenance(ggufs[0])
    STATUS["cpu_count"] = os.cpu_count()

    if shutil.which("ollama") is None:
        run("(apt-get -qq update && apt-get -qq install -y zstd pciutils) || true")
        run(f"curl -fsSL {OLLAMA_INSTALLER_URL} -o {OLLAMA_INSTALLER}")
        run(f"echo '{OLLAMA_INSTALLER_SHA256}  {OLLAMA_INSTALLER}' | sha256sum -c -")
        STATUS["ollamaInstallerSha256"] = OLLAMA_INSTALLER_SHA256
        run(f"OLLAMA_VERSION={OLLAMA_VERSION} sh {OLLAMA_INSTALLER}")
    environment = dict(os.environ, OLLAMA_HOST="127.0.0.1:11434", OLLAMA_MODELS="/tmp/ollama-models", OLLAMA_NUM_PARALLEL="1")
    subprocess.Popen(["ollama", "serve"], env=environment, stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(60):
        try:
            with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=2):
                break
        except OSError:
            time.sleep(2)
    else:
        raise RuntimeError("ollama serve did not start")
    # Ghi lại bản thật (bộ cài có thể không còn phát hành OLLAMA_VERSION, hoặc máy đã có sẵn bản khác).
    words = subprocess.run("ollama --version", shell=True, check=False, capture_output=True, text=True).stdout.split()
    log(f"ollama: {' '.join(words)}")
    STATUS["ollamaVersion"] = words[-1] if words else ""
    run(f"ollama pull {BASE_MODEL}")
    base_modelfile = subprocess.run(
        ["ollama", "show", BASE_MODEL, "--modelfile"], check=True, capture_output=True, text=True
    ).stdout
    lines = [f"FROM {ggufs[0]}" if line.startswith("FROM ") else line for line in base_modelfile.splitlines()]
    Path("/tmp/Modelfile").write_text("\n".join(lines) + "\n", encoding="utf-8")
    run(f"ollama create {TUNED_MODEL} -f /tmp/Modelfile")


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    calls: list[dict[str, Any]] = []
    try:
        setup()
        records = [
            json.loads(line)
            for line in (REPO / "training/llm/datasets/train.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        cases = pick_itineraries(records)
        STATUS["cases"] = [{k: case[k] for k in ("id", "items", "language")} for case in cases]
        for model in (BASE_MODEL, TUNED_MODEL):
            first = True
            for case in cases:
                for _ in range(RUNS):
                    try:
                        call = measure(model, case, first_call=first)
                    except Exception as exc:  # noqa: BLE001 - ghi lại rồi đo tiếp
                        call = {"model": model, "items": case["items"], "language": case["language"], "error": repr(exc)}
                    first = False
                    calls.append(call)
                    log(json.dumps(call, ensure_ascii=False))
                    with (WORK / "bench.jsonl").open("a", encoding="utf-8") as file:
                        file.write(json.dumps(call, ensure_ascii=False) + "\n")
        rows = summarize(calls)
        (WORK / "bench_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        report = [
            f"# CPU benchmark ({STATUS.get('cpu_count')} vCPU, Kaggle CPU kernel)",
            "",
            "Median of the runs after each model's first (model-loading) call. Budget: service 9 s.",
            "",
            "| Model | Items | Lang | Prompt tokens | Prompt s | Output tokens | Output s | Total s | Output tok/s | ≤ 9 s | Valid |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|",
            *[
                f"| {r['model']} | {r['items']} | {r['language']} | {r['prompt_tokens']} | {r['prompt_s']} | "
                f"{r['output_tokens']} | {r['output_s']} | {r['total_s']} | {r['output_tokens_per_s']} | "
                f"{'yes' if r['within_budget'] else 'no'} | {r['valid_outputs']}/{r['runs']} |"
                for r in rows
            ],
        ]
        first_calls = [c for c in calls if c.get("first_call") and not c.get("error")]
        report += ["", "First call per model (includes loading): " + ", ".join(
            f"{c['model']} {c['total_s']} s (load {c['load_s']} s)" for c in first_calls)]
        (WORK / "bench_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
        print("\n".join(report), flush=True)
        STATUS["ok"] = True
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        STATUS["ok"] = False
        STATUS["error"] = repr(exc)
    finally:
        (WORK / "status.json").write_text(json.dumps(STATUS, indent=2), encoding="utf-8")
        if Path("/tmp/ollama.log").exists():
            shutil.copyfile("/tmp/ollama.log", WORK / "ollama.log")


if __name__ == "__main__":
    main()
