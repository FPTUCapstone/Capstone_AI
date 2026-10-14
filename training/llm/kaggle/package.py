"""Đóng gói code và dữ liệu thành dataset riêng tư cùng một kernel GPU riêng tư trên Kaggle.

Tạo hai thư mục:
- <out>/dataset: bundle.tar.gz (app/, training/, requirements.txt, hai tập dữ liệu), dataset-metadata.json và, khi
  có --adapter, adapter.tar.gz (adapter đã huấn luyện, để kernel không huấn luyện lại);
- <out>/kernel: run_kernel.py và kernel-metadata.json (riêng tư, GPU T4, có internet, đọc dataset ở trên).

Sau đó đẩy lên bằng Kaggle CLI (xem training/llm/README.md):
    kaggle datasets create -p <out>/dataset        # lần đầu; các lần sau: kaggle datasets version -p ... -m "..."
    kaggle kernels push -p <out>/kernel

Cách dùng:
    python training/llm/kaggle/package.py --owner <kaggle-username> --out training/llm/work/kaggle
    # Dùng lại adapter của lần chạy trước (tải bằng kaggle kernels output):
    python training/llm/kaggle/package.py --owner <kaggle-username> --out training/llm/work/kaggle \
        --adapter <output>/adapter --metrics <output>/metrics.json
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import tarfile
import time
import uuid
from pathlib import Path

DATASET_SLUG = "tripmate-ai-training-bundle"
KERNEL_SLUG = "tripmate-explainer-qlora"
BENCH_KERNEL_SLUG = "tripmate-explainer-cpu-bench"
_INCLUDE = ("app", "training", "requirements.txt")
_EXCLUDED_PARTS = {"work", "data", "outputs", "__pycache__", ".pytest_cache"}


def _keep(path: Path, root: Path) -> bool:
    return not (_EXCLUDED_PARTS & set(path.relative_to(root).parts))


def _fill_constants(source: str, bundle_id: str, expect_adapter: bool) -> str:
    """Điền EXPECTED_BUNDLE_ID và EXPECT_ADAPTER vào bản run_kernel.py được đẩy lên Kaggle."""
    replacements = {
        'EXPECTED_BUNDLE_ID = ""': f'EXPECTED_BUNDLE_ID = "{bundle_id}"',
        "EXPECT_ADAPTER = False": f"EXPECT_ADAPTER = {expect_adapter}",
    }
    for placeholder, value in replacements.items():
        if source.count(placeholder) != 1:
            raise ValueError(f"run_kernel.py must contain exactly one line {placeholder!r}")
        source = source.replace(placeholder, value)
    return source


def build(
    repo_root: Path, out_dir: Path, owner: str, adapter: Path | None = None, metrics: Path | None = None
) -> dict[str, str]:
    """adapter/metrics: adapter LoRA đã huấn luyện ở lần chạy trước. Có thì đóng thành adapter.tar.gz và kernel bỏ qua
    bước huấn luyện (chỉ gộp, chuyển GGUF, lượng tử hóa và chấm)."""
    datasets = repo_root / "training" / "llm" / "datasets"
    for name in ("train.jsonl", "eval.jsonl"):
        if not (datasets / name).is_file():
            raise FileNotFoundError(f"{datasets / name} is required before packaging")

    dataset_dir, kernel_dir = out_dir / "dataset", out_dir / "kernel"
    for folder in (dataset_dir, kernel_dir):
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)

    ids = {"dataset": f"{owner}/{DATASET_SLUG}", "kernel": f"{owner}/{KERNEL_SLUG}"}
    bundle_id = uuid.uuid4().hex
    with tarfile.open(dataset_dir / "bundle.tar.gz", "w:gz") as bundle:
        for entry in _INCLUDE:
            source = repo_root / entry
            paths = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.is_file())
            for path in paths:
                if _keep(path, repo_root):
                    bundle.add(path, arcname=path.relative_to(repo_root).as_posix())
        # Mã riêng của lần đóng gói này: kernel so với giá trị điền sẵn để phát hiện Kaggle gắn phiên bản dataset cũ.
        data = bundle_id.encode("utf-8")
        info = tarfile.TarInfo("BUNDLE_ID")
        info.size, info.mtime = len(data), int(time.time())
        bundle.addfile(info, io.BytesIO(data))

    if adapter is not None:
        with tarfile.open(dataset_dir / "adapter.tar.gz", "w:gz") as archive:
            for path in sorted(p for p in adapter.rglob("*") if p.is_file()):
                archive.add(path, arcname=f"adapter/{path.relative_to(adapter).as_posix()}")
            if metrics is not None:
                archive.add(metrics, arcname="metrics.json")

    (dataset_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {"title": "TripMate AI training bundle", "id": ids["dataset"], "licenses": [{"name": "other"}]},
            indent=2,
        ),
        encoding="utf-8",
    )

    kernel_source = (repo_root / "training" / "llm" / "kaggle" / "run_kernel.py").read_text(encoding="utf-8")
    (kernel_dir / "run_kernel.py").write_text(
        _fill_constants(kernel_source, bundle_id, expect_adapter=adapter is not None), encoding="utf-8"
    )
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": ids["kernel"],
                "title": KERNEL_SLUG,
                "code_file": "run_kernel.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": "true",
                "enable_gpu": "true",
                "enable_tpu": "false",
                "enable_internet": "true",
                "machine_shape": "NvidiaTeslaT4",
                # Giữ đúng image Kaggle của lần tạo kernel: "latest" sẽ đổi image theo thời gian và kéo theo
                # torch, CUDA, driver khác, làm lần chạy sau không còn so được với lần trước.
                "docker_image_pinning_type": "original",
                "dataset_sources": [ids["dataset"]],
                "competition_sources": [],
                "kernel_sources": [],
                "model_sources": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return ids


def build_bench_kernel(repo_root: Path, out_dir: Path, owner: str) -> dict[str, str]:
    """Kernel CPU đo tốc độ (bench_cpu.py): đọc code và dữ liệu từ dataset, model đã fine-tune từ output kernel huấn
    luyện. Không đổi dataset, nên không cần đẩy dataset lại."""
    kernel_dir = out_dir / "bench-kernel"
    if kernel_dir.exists():
        shutil.rmtree(kernel_dir)
    kernel_dir.mkdir(parents=True)
    ids = {"kernel": f"{owner}/{BENCH_KERNEL_SLUG}"}
    shutil.copyfile(repo_root / "training" / "llm" / "kaggle" / "bench_cpu.py", kernel_dir / "bench_cpu.py")
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": ids["kernel"],
                "title": BENCH_KERNEL_SLUG,
                "code_file": "bench_cpu.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": "true",
                "enable_gpu": "false",
                "enable_tpu": "false",
                # Xem build(): cố định image Kaggle của lần tạo kernel.
                "docker_image_pinning_type": "original",
                "enable_internet": "true",
                "dataset_sources": [f"{owner}/{DATASET_SLUG}"],
                "competition_sources": [],
                "kernel_sources": [f"{owner}/{KERNEL_SLUG}"],
                "model_sources": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--owner", required=True, help="Kaggle username")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--adapter", type=Path, help="Reuse this trained adapter instead of training again.")
    parser.add_argument("--metrics", type=Path, help="metrics.json of the run that trained --adapter.")
    parser.add_argument("--bench", action="store_true", help="Only build the CPU benchmark kernel (bench-kernel/).")
    args = parser.parse_args()
    if args.bench:
        print(json.dumps(build_bench_kernel(args.repo, args.out, args.owner), indent=2))
        return
    print(json.dumps(build(args.repo, args.out, args.owner, args.adapter, args.metrics), indent=2))


if __name__ == "__main__":
    main()
