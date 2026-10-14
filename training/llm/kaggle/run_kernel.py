"""Kernel Kaggle (GPU T4): fine-tune model giải thích lịch trình, xuất GGUF, chấm model gốc và model đã fine-tune.

Các bước, mỗi bước ghi vào /kaggle/working/status.json:
0. Kiểm tra đầu vào (preflight): đúng phiên bản dataset (BUNDLE_ID), có adapter khi được yêu cầu dùng lại. Sai thì
   dừng ngay thay vì chạy (và huấn luyện) cả tiếng rồi mới hỏng.
1. Giải nén bundle (code + dữ liệu) từ dataset riêng tư.
2. Fine-tune Qwen3-1.7B bằng QLoRA (training/llm/finetune_qlora.py), hoặc dùng lại adapter của lần chạy trước nếu
   dataset có; adapter lưu ngay vào /kaggle/working.
3. Gộp adapter vào model gốc (bước riêng, để lỗi ở đây không làm mất adapter).
4. Chuyển model đã gộp sang GGUF f16 bằng convert_hf_to_gguf.py, rồi lượng tử hóa Q4_K_M bằng llama-quantize; GGUF
   Q4_K_M lưu ngay vào /kaggle/working.
5. Cài Ollama, tải qwen3:1.7b, tạo model 'tripmate-explainer' từ GGUF Q4_K_M, cùng template với qwen3:1.7b.
6. Chấm cả hai model trên tập đánh giá bằng training/llm/evaluate_model.py (đúng đường chạy của service).

Bước 2, 3 hoặc 4 lỗi thì vẫn chấm model gốc, để lần chạy nào cũng có số liệu.
Kết quả trong /kaggle/working: adapter/, tripmate-explainer-q4_k_m.gguf, Modelfile, eval/, metrics.json, status.json.

Bộ công cụ được cố định ngay trong file này (llama.cpp theo commit, Ollama theo phiên bản, model gốc theo revision
Hugging Face, các gói Python theo bản chính xác), và status.json ghi lại ("toolchain") thứ thật sự được dùng cùng
checksum GGUF: cùng một commit code thì chạy lại ngày khác vẫn ra cùng một model. Cách nâng một phiên bản: xem
training/llm/README.md.

Chạy thử trên máy (không GPU) bằng biến môi trường: TRIPMATE_KERNEL_INPUT, TRIPMATE_KERNEL_WORK,
TRIPMATE_KERNEL_OLLAMA_MODELS, TRIPMATE_KERNEL_DEVICE=cpu, TRIPMATE_KERNEL_EVAL_LIMIT (số bản ghi mỗi tập).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request
from pathlib import Path

# package.py điền hai giá trị này khi đóng gói (đừng sửa tay).
EXPECTED_BUNDLE_ID = ""
EXPECT_ADAPTER = False

INPUT = Path(os.environ.get("TRIPMATE_KERNEL_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("TRIPMATE_KERNEL_WORK", "/kaggle/working"))
OLLAMA_MODELS = os.environ.get("TRIPMATE_KERNEL_OLLAMA_MODELS", "/tmp/ollama-models")
DEVICE = os.environ.get("TRIPMATE_KERNEL_DEVICE", "cuda")
EVAL_LIMIT = os.environ.get("TRIPMATE_KERNEL_EVAL_LIMIT")
REPO = Path("/tmp/repo")
DATA = Path("/tmp/data")
FT = Path("/tmp/ft")
MERGED = Path("/tmp/merged")
LLAMA_CPP = Path("/tmp/llama.cpp")
LLAMA_CPP_RELEASE = "b11425"
LLAMA_CPP_COMMIT = "e117148a41d8e9bedb72e4c6c3f003ab0fe7f857"
BASE_HF_MODEL = "Qwen/Qwen3-1.7B"
BASE_HF_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
BASE_OLLAMA_MODEL = "qwen3:1.7b"
TUNED_OLLAMA_MODEL = "tripmate-explainer"
F16_GGUF = Path("/tmp/tripmate-explainer-f16.gguf")
Q4_GGUF = Path("/tmp/tripmate-explainer-q4_k_m.gguf")
OLLAMA_LOG = Path("/tmp/ollama.log")
OLLAMA_VERSION = "0.40.3"
OLLAMA_INSTALLER = Path(f"/tmp/ollama-install-v{OLLAMA_VERSION}.sh")
OLLAMA_INSTALLER_URL = f"https://github.com/ollama/ollama/releases/download/v{OLLAMA_VERSION}/install.sh"
OLLAMA_INSTALLER_SHA256 = "25f64b810b947145095956533e1bdf56eacea2673c55a7e586be4515fc882c9f"
CMAKE_VERSION = "4.4.4"
TRAINING_DEPENDENCIES = (
    "transformers==4.57.6",
    "peft==0.21.2",
    "bitsandbytes==0.50.2",
    "accelerate==1.15.0",
)
GGUF_CONVERSION_DEPENDENCIES = (
    # Bản numpy có sẵn trong image Kaggle của lần chạy v4: ghim đúng bản đó để không hạ cấp numpy của torch.
    "numpy==2.5.4",
    "sentencepiece==0.2.2",
    "protobuf==4.25.8",
    "mistral-common==1.12.0",
    "transformers==4.57.6",
)
STATUS: dict[str, object] = {}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def run(command: str, cwd: Path | None = None) -> None:
    log(f"$ {command}")
    subprocess.run(command, shell=True, check=True, cwd=cwd)


def save_status() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "status.json").write_text(json.dumps(STATUS, indent=2), encoding="utf-8")


def capture(command: str) -> str:
    """stdout của một lệnh, chuỗi rỗng nếu lệnh lỗi: ghi lại phiên bản không được làm hỏng lần chạy."""
    try:
        done = subprocess.run(command, shell=True, check=False, capture_output=True, text=True)
    except OSError:
        return ""
    return done.stdout.strip()


def record(**values: object) -> None:
    """Ghi phiên bản thật của bộ công cụ vào status.json ("toolchain").

    Hằng số ở đầu file cố định phiên bản trước khi chạy; mục này ghi lại thứ thật sự được dùng, để sau này đối chiếu
    một GGUF hay một bảng điểm với đúng bộ công cụ đã tạo ra nó (xem training/llm/README.md).
    """
    toolchain = STATUS.get("toolchain")
    if not isinstance(toolchain, dict):
        toolchain = {}
        STATUS["toolchain"] = toolchain
    for key, value in values.items():
        if value in (None, "", {}):
            continue
        if key == "pythonPackages" and isinstance(value, dict):
            toolchain.setdefault(key, {}).update(value)
        else:
            toolchain[key] = value
    save_status()


def installed_versions(requirements: tuple[str, ...]) -> dict[str, str]:
    """Phiên bản thật sau khi pip cài, để thấy ngay khi pip không lấy đúng bản đã cố định."""
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as installed_version

    found = {}
    for requirement in requirements:
        name = requirement.split("==")[0]
        try:
            found[name] = installed_version(name)
        except PackageNotFoundError:
            found[name] = "missing"
    return found


def sha256(path: Path) -> str:
    """Chuỗi rỗng nếu chưa có file: ghi lại checksum không được làm hỏng lần chạy."""
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def kernel_environment() -> dict[str, str]:
    """Image Kaggle không có số phiên bản đọc được từ bên trong, nên ghi lại những gì nhận ra được: Python, hệ điều
    hành, torch và CUDA. Image được cố định bằng docker_image_pinning_type trong kernel-metadata.json (package.py)."""
    environment = {"python": platform.python_version(), "platform": platform.platform()}
    torch = capture(f"{sys.executable} -c \"import torch; print(torch.__version__, torch.version.cuda)\"")
    if torch:
        environment["torch"], _, environment["cuda"] = torch.partition(" ")
    driver = capture("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader")
    if driver:
        environment["gpu"] = driver.splitlines()[0]
    return environment


def stage(name: str, function) -> bool:
    log(f"===== {name} =====")
    started = time.time()
    try:
        function()
        STATUS[name] = {"ok": True, "seconds": round(time.time() - started)}
        return True
    except Exception as exc:  # noqa: BLE001 - ghi lại để các bước sau vẫn chạy được
        traceback.print_exc()
        STATUS[name] = {"ok": False, "seconds": round(time.time() - started), "error": repr(exc)}
        return False
    finally:
        save_status()


def find_bundle(input_root: Path) -> Path | None:
    """bundle.tar.gz, hoặc thư mục gốc của bundle khi Kaggle đã giải nén sẵn (thư mục chứa app/explanation.py)."""
    archives = sorted(input_root.rglob("bundle.tar.gz"))
    if archives:
        return archives[0]
    sources = sorted(input_root.rglob("app/explanation.py"))
    return sources[0].parents[1] if sources else None


def find_adapter(input_root: Path) -> tuple[Path, bool] | None:
    """adapter.tar.gz (archive, True), hoặc thư mục adapter khi Kaggle đã giải nén sẵn (thư mục, False).

    Kaggle giải nén adapter.tar.gz thành <dataset>/adapter/adapter/adapter_config.json và <dataset>/adapter/metrics.json.
    """
    archives = sorted(input_root.rglob("adapter.tar.gz"))
    if archives:
        return archives[0], True
    configs = sorted(path for path in input_root.rglob("adapter_config.json") if path.parent.name == "adapter")
    return (configs[0].parent, False) if configs else None


def _input_tree(root: Path, depth: int = 4) -> list[str]:
    lines: list[str] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if len(relative.parts) <= depth:
            lines.append(f"{relative.as_posix()}{'/' if path.is_dir() else ''}")
    return lines


def preflight() -> None:
    """Dừng ngay nếu kernel không thấy đúng dataset: Kaggle có thể gắn phiên bản dataset cũ khi phiên bản mới chưa xử
    lý xong, và lần chạy v3 đã vì thế mà huấn luyện lại 55 phút thay vì dùng adapter có sẵn."""
    tree = _input_tree(INPUT)
    log("input tree:\n" + "\n".join(tree[:200]))
    STATUS["input_files"] = len(tree)
    # Phiên bản đã cố định: ghi ngay từ đầu, để lần chạy lỗi giữa đường cũng để lại dấu vết đối chiếu được.
    record(
        environment=kernel_environment(),
        baseModel=BASE_HF_MODEL,
        baseModelRevision=BASE_HF_REVISION,
        llamaCppCommit=LLAMA_CPP_COMMIT,
        cmakeFallbackVersion=CMAKE_VERSION,
    )
    if find_bundle(INPUT) is None:
        raise FileNotFoundError(f"No bundle under {INPUT}")
    if EXPECT_ADAPTER and find_adapter(INPUT) is None:
        raise FileNotFoundError(f"This kernel was packaged with an adapter, but none is under {INPUT} (stale dataset?)")


def extract_bundle() -> None:
    bundle = find_bundle(INPUT)
    if bundle is None:
        raise FileNotFoundError(f"bundle.tar.gz not found under {INPUT}")
    if bundle.is_file():
        with tarfile.open(bundle) as archive:
            archive.extractall(REPO)
    else:
        shutil.copytree(bundle, REPO, dirs_exist_ok=True)
    if EXPECTED_BUNDLE_ID:
        found = (REPO / "BUNDLE_ID").read_text(encoding="utf-8").strip() if (REPO / "BUNDLE_ID").exists() else None
        if found != EXPECTED_BUNDLE_ID:
            raise RuntimeError(f"Stale dataset: bundle id {found!r}, expected {EXPECTED_BUNDLE_ID!r}")
    run(f"{sys.executable} -m pip install -q -r requirements.txt", cwd=REPO)
    for name in ("train", "eval"):
        run(
            f"{sys.executable} training/llm/build_dataset.py --input training/llm/datasets/{name}.jsonl "
            f"--output {DATA}/{name}_chat.jsonl",
            cwd=REPO,
        )


def finetune() -> None:
    requirements = " ".join(f"'{item}'" for item in TRAINING_DEPENDENCIES)
    run(f"{sys.executable} -m pip install -q {requirements}")
    # Image Kaggle có sẵn torchao cũ; peft mới thấy torchao là kiểm tra phiên bản và báo lỗi khi gộp adapter.
    # Không dùng torchao, nên gỡ đi.
    run(f"{sys.executable} -m pip uninstall -y -q torchao || true")
    record(pythonPackages=installed_versions(TRAINING_DEPENDENCIES))

    found = find_adapter(INPUT)
    if found is not None:
        # Adapter của lần chạy trước: dùng lại, không huấn luyện lại.
        source, is_archive = found
        log(f"reusing the trained adapter from {source}")
        FT.mkdir(parents=True, exist_ok=True)
        if is_archive:
            with tarfile.open(source) as archive:
                archive.extractall(FT)
        else:
            shutil.copytree(source, FT / "adapter", dirs_exist_ok=True)
            shutil.copyfile(source.parent / "metrics.json", FT / "metrics.json")
        STATUS["reused_adapter"] = str(source)
    elif EXPECT_ADAPTER:
        raise FileNotFoundError("The adapter disappeared after preflight.")
    else:
        run(
            f"CUDA_VISIBLE_DEVICES=0 {sys.executable} training/llm/finetune_qlora.py "
            f"--train {DATA}/train_chat.jsonl --eval {DATA}/eval_chat.jsonl --base-model {BASE_HF_MODEL} "
            f"--base-revision {BASE_HF_REVISION} "
            f"--output-dir {FT}",
            cwd=REPO,
        )
    # Lưu ngay vào /kaggle/working: bước gộp có lỗi thì vẫn còn adapter, không phải huấn luyện lại.
    shutil.copytree(FT / "adapter", WORK / "adapter", dirs_exist_ok=True)
    shutil.copyfile(FT / "metrics.json", WORK / "metrics.json")


def merge_adapter() -> None:
    run(
        f"{sys.executable} training/llm/finetune_qlora.py --merge-only --device {DEVICE} "
        f"--base-revision {BASE_HF_REVISION} "
        f"--base-model {BASE_HF_MODEL} --adapter-dir {FT / 'adapter'} --merged-dir {MERGED}",
        cwd=REPO,
    )


def convert_to_gguf() -> None:
    if not LLAMA_CPP.exists():
        run(
            f"git clone --depth 1 --branch {LLAMA_CPP_RELEASE} "
            f"https://github.com/ggml-org/llama.cpp {LLAMA_CPP}"
        )
    else:
        # /tmp survives while a Kaggle session is alive. Refresh an existing clone instead of silently using its old HEAD.
        run(f"git -C {LLAMA_CPP} fetch --depth 1 origin tag {LLAMA_CPP_RELEASE}")
    run(f"git -C {LLAMA_CPP} checkout --detach {LLAMA_CPP_COMMIT}")
    requirements = " ".join(f"'{item}'" for item in GGUF_CONVERSION_DEPENDENCIES)
    run(f"{sys.executable} -m pip install -q {LLAMA_CPP / 'gguf-py'} {requirements}")
    record(pythonPackages=installed_versions(GGUF_CONVERSION_DEPENDENCIES))
    run(f"{sys.executable} {LLAMA_CPP / 'convert_hf_to_gguf.py'} {MERGED} --outfile {F16_GGUF} --outtype f16")


def quantize() -> None:
    """Lượng tử hóa GGUF f16 sang Q4_K_M (cùng mức với qwen3:1.7b) bằng llama-quantize. Ollama 0.40 chỉ lượng tử hóa
    khi import safetensors ("quantize GGUF models before importing"), nên phải làm bước này trước ollama create."""
    run(f"command -v cmake || {sys.executable} -m pip install -q cmake=={CMAKE_VERSION}")
    cmake_output = capture("cmake --version")
    cmake_first_line = cmake_output.splitlines()[0] if cmake_output else ""
    cmake_version = cmake_first_line.removeprefix("cmake version ").strip()
    if not cmake_version:
        raise RuntimeError("cmake is available but its version could not be recorded")
    record(cmakeVersion=cmake_version)
    run(
        f"cmake -S {LLAMA_CPP} -B {LLAMA_CPP / 'build'} -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release "
        f"&& cmake --build {LLAMA_CPP / 'build'} --target llama-quantize -j $(nproc)"
    )
    quantizer = next(path for path in (LLAMA_CPP / "build").rglob("llama-quantize") if path.is_file())
    run(f"{quantizer} {F16_GGUF} {Q4_GGUF} Q4_K_M")
    # Checksum của đúng file được dùng để chấm và để tạo model Ollama: đối chiếu lại một lần chạy cũ.
    record(ggufSha256=sha256(Q4_GGUF), ggufF16Sha256=sha256(F16_GGUF))
    # Lưu ngay: bước tạo model Ollama có lỗi thì vẫn còn file GGUF đã lượng tử hóa.
    shutil.copyfile(Q4_GGUF, WORK / "tripmate-explainer-q4_k_m.gguf")


def _ollama_ready() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2):
            return True
    except OSError:
        return False


def _ollama_model_digest(model: str) -> str | None:
    """Digest manifest của model kéo từ ollama.com: thẻ qwen3:1.7b có thể được đẩy lại, digest thì không đổi."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=10) as response:
            tags = json.load(response)
    except OSError:
        return None
    for item in tags.get("models", []):
        if model in (item.get("name"), item.get("model")):
            return item.get("digest")
    return None


def start_ollama() -> None:
    if shutil.which("ollama") is None:
        # Bộ cài Ollama cần zstd để giải nén và lspci để nhận GPU; image Kaggle có thể chưa có.
        run("(apt-get -qq update && apt-get -qq install -y zstd pciutils) || true")
        run(f"curl -fsSL {OLLAMA_INSTALLER_URL} -o {OLLAMA_INSTALLER}")
        run(f"echo '{OLLAMA_INSTALLER_SHA256}  {OLLAMA_INSTALLER}' | sha256sum -c -")
        record(ollamaInstallerSha256=OLLAMA_INSTALLER_SHA256)
        run(f"OLLAMA_VERSION={OLLAMA_VERSION} sh {OLLAMA_INSTALLER}")
    environment = dict(os.environ, OLLAMA_HOST="127.0.0.1:11434", OLLAMA_MODELS=OLLAMA_MODELS)
    subprocess.Popen(["ollama", "serve"], env=environment, stdout=OLLAMA_LOG.open("w"), stderr=subprocess.STDOUT)
    for _ in range(60):
        if _ollama_ready():
            break
        time.sleep(2)
    else:
        raise RuntimeError("ollama serve did not start")
    run(f"ollama pull {BASE_OLLAMA_MODEL}")
    # "ollama version is 0.40.3": ghi lại bản thật, vì bộ cài có thể không còn phát hành OLLAMA_VERSION. Thẻ
    # qwen3:1.7b không cố định được, nên ghi digest manifest đã kéo về.
    words = capture("ollama --version").split()
    log(f"ollama: {' '.join(words)}")
    record(ollamaVersion=words[-1] if words else "", baseOllamaDigest=_ollama_model_digest(BASE_OLLAMA_MODEL))


def tuned_modelfile(base_modelfile: str, weights: str) -> str:
    """Modelfile của qwen3:1.7b với FROM trỏ sang trọng số mới: giữ nguyên TEMPLATE, PARAMETER và stop token."""
    lines = [f"FROM {weights}" if line.startswith("FROM ") else line for line in base_modelfile.splitlines()]
    if sum(line.startswith("FROM ") for line in lines) != 1:
        raise ValueError("The base Modelfile must have exactly one FROM line.")
    return "\n".join(lines) + "\n"


def create_tuned_model() -> None:
    base_modelfile = subprocess.run(
        ["ollama", "show", BASE_OLLAMA_MODEL, "--modelfile"], check=True, capture_output=True, text=True
    ).stdout
    Path("/tmp/Modelfile").write_text(tuned_modelfile(base_modelfile, str(Q4_GGUF)), encoding="utf-8")
    run(f"ollama create {TUNED_OLLAMA_MODEL} -f /tmp/Modelfile")
    (WORK / "Modelfile").write_text(
        tuned_modelfile(base_modelfile, "./tripmate-explainer-q4_k_m.gguf"), encoding="utf-8"
    )


EVAL_SETS = {"eval": "eval.jsonl", "unseen": "eval_unseen.jsonl"}


def evaluate(model: str, name: str) -> None:
    """Chấm trên tập đánh giá chính và tập POI chưa từng gặp (nếu có)."""
    (WORK / "eval").mkdir(exist_ok=True)
    limit = f" --limit {EVAL_LIMIT}" if EVAL_LIMIT else ""
    for label, file_name in EVAL_SETS.items():
        dataset = REPO / "training" / "llm" / "datasets" / file_name
        if not dataset.exists():
            continue
        run(
            f"{sys.executable} training/llm/evaluate_model.py --dataset {dataset} "
            f"--model {model} --ollama http://127.0.0.1:11434 --timeout 60{limit} "
            f"--output {WORK}/eval/{name}_{label}.jsonl --summary {WORK}/eval/{name}_{label}_summary.json",
            cwd=REPO,
        )


def write_report() -> None:
    rows = []
    summaries = {}
    for name in ("base", "tuned"):
        for label in EVAL_SETS:
            path = WORK / "eval" / f"{name}_{label}_summary.json"
            if path.exists():
                summaries[f"{name} ({label})"] = json.loads(path.read_text(encoding="utf-8"))
    for name, summary in summaries.items():
        for group in ("all", "vi", "en"):
            if group in summary:
                data = summary[group]
                rows.append(
                    f"| {name} | {group} | {data['records']} | {data['ok_rate']:.0%} | {data['clean_rate']:.0%} | "
                    f"{data['sentence_problem_rate']:.1%} | {data['avg_chars']} | {data['latency_ms']['p50']} | "
                    f"{data['latency_ms']['p95']} | {json.dumps(data['problem_kinds'], ensure_ascii=False)} |"
                )
    report = [
        "# Explanation model evaluation (Kaggle T4 GPU)",
        "",
        "ok = the service accepted the output; clean = ok and no rule problem in any sentence. Latency is on a T4 GPU,",
        "not on the demo machine.",
        "",
        "| Model | Lang | Records | ok | clean | Sentence problems | Avg chars | p50 ms | p95 ms | Problem kinds |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        *rows,
    ]
    (WORK / "eval" / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report), flush=True)


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    if not stage("preflight", preflight) or not stage("extract_bundle", extract_bundle):
        return
    trained = stage("finetune", finetune)
    merged = trained and stage("merge_adapter", merge_adapter)
    converted = merged and stage("convert_to_gguf", convert_to_gguf) and stage("quantize", quantize)
    if not stage("start_ollama", start_ollama):
        return
    stage("evaluate_base", lambda: evaluate(BASE_OLLAMA_MODEL, "base"))
    if converted and stage("create_tuned_model", create_tuned_model):
        stage("evaluate_tuned", lambda: evaluate(TUNED_OLLAMA_MODEL, "tuned"))
    stage("write_report", write_report)
    if OLLAMA_LOG.exists():
        shutil.copyfile(OLLAMA_LOG, WORK / "ollama.log")
    log(f"done: {json.dumps(STATUS)}")


if __name__ == "__main__":
    main()
