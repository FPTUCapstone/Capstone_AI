"""Đóng gói code và dữ liệu để chạy trên Kaggle."""

from __future__ import annotations

import json
import tarfile

import pytest

from training.llm.kaggle import package


def _fake_repo(root):
    for path, content in {
        "app/__init__.py": "",
        "app/explanation.py": "# service",
        "requirements.txt": "fastapi\n",
        "training/__init__.py": "",
        "training/llm/evaluate_model.py": "# eval",
        "training/llm/datasets/train.jsonl": '{"id": "t"}\n',
        "training/llm/datasets/eval.jsonl": '{"id": "e"}\n',
        "training/llm/work/scratch.json": "{}",
        "training/llm/data/train.jsonl": "{}",
        "training/llm/__pycache__/x.pyc": "",
        "training/llm/kaggle/run_kernel.py": 'EXPECTED_BUNDLE_ID = ""\nEXPECT_ADAPTER = False\nprint("kernel")\n',
    }.items():
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content, encoding="utf-8")


def test_build_creates_a_private_dataset_and_a_private_gpu_kernel(tmp_path):
    repo, out = tmp_path / "repo", tmp_path / "out"
    _fake_repo(repo)

    ids = package.build(repo, out, owner="someone")

    dataset_meta = json.loads((out / "dataset" / "dataset-metadata.json").read_text(encoding="utf-8"))
    kernel_meta = json.loads((out / "kernel" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert ids == {"dataset": "someone/tripmate-ai-training-bundle", "kernel": "someone/tripmate-explainer-qlora"}
    assert dataset_meta["id"] == ids["dataset"]
    assert kernel_meta["id"] == ids["kernel"]
    assert kernel_meta["title"] == "tripmate-explainer-qlora"
    assert kernel_meta["is_private"] == "true" and kernel_meta["enable_gpu"] == "true"
    assert kernel_meta["enable_internet"] == "true" and kernel_meta["machine_shape"] == "NvidiaTeslaT4"
    # Image Kaggle cố định: nếu không, torch, CUDA và driver trôi theo thời gian.
    assert kernel_meta["docker_image_pinning_type"] == "original"
    assert kernel_meta["dataset_sources"] == [ids["dataset"]]
    assert 'print("kernel")' in (out / "kernel" / kernel_meta["code_file"]).read_text(encoding="utf-8")


def test_bundle_contains_code_and_datasets_but_no_scratch_files(tmp_path):
    repo, out = tmp_path / "repo", tmp_path / "out"
    _fake_repo(repo)

    package.build(repo, out, owner="someone")

    with tarfile.open(out / "dataset" / "bundle.tar.gz") as bundle:
        names = set(bundle.getnames())
    assert {"app/explanation.py", "requirements.txt", "training/llm/datasets/train.jsonl"} <= names
    assert "training/llm/datasets/eval.jsonl" in names
    assert not any("/work/" in name or "/data/" in name or "__pycache__" in name for name in names)


def test_a_trained_adapter_is_shipped_as_its_own_archive(tmp_path):
    repo, out, adapter = tmp_path / "repo", tmp_path / "out", tmp_path / "adapter"
    _fake_repo(repo)
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"\0")
    metrics = tmp_path / "metrics.json"
    metrics.write_text('{"train": {}}', encoding="utf-8")

    package.build(repo, out, owner="someone", adapter=adapter, metrics=metrics)

    with tarfile.open(out / "dataset" / "adapter.tar.gz") as archive:
        names = set(archive.getnames())
    assert names == {"adapter/adapter_config.json", "adapter/adapter_model.safetensors", "metrics.json"}


def test_without_an_adapter_no_adapter_archive_is_shipped(tmp_path):
    repo, out = tmp_path / "repo", tmp_path / "out"
    _fake_repo(repo)

    package.build(repo, out, owner="someone")

    assert not (out / "dataset" / "adapter.tar.gz").exists()


def test_bundle_and_kernel_share_a_bundle_id_so_the_kernel_can_detect_a_stale_dataset(tmp_path):
    repo, out = tmp_path / "repo", tmp_path / "out"
    _fake_repo(repo)
    (repo / "training/llm/kaggle/run_kernel.py").write_text(
        'EXPECTED_BUNDLE_ID = ""\nEXPECT_ADAPTER = False\nprint("kernel")\n', encoding="utf-8"
    )

    package.build(repo, out, owner="someone")

    with tarfile.open(out / "dataset" / "bundle.tar.gz") as bundle:
        bundle_id = bundle.extractfile("BUNDLE_ID").read().decode("utf-8").strip()
    kernel = (out / "kernel" / "run_kernel.py").read_text(encoding="utf-8")
    assert len(bundle_id) >= 12
    assert f'EXPECTED_BUNDLE_ID = "{bundle_id}"' in kernel
    assert "EXPECT_ADAPTER = False" in kernel


def test_two_builds_get_different_bundle_ids(tmp_path):
    repo = tmp_path / "repo"
    _fake_repo(repo)

    package.build(repo, tmp_path / "a", owner="someone")
    package.build(repo, tmp_path / "b", owner="someone")

    ids = []
    for out in (tmp_path / "a", tmp_path / "b"):
        with tarfile.open(out / "dataset" / "bundle.tar.gz") as bundle:
            ids.append(bundle.extractfile("BUNDLE_ID").read())
    assert ids[0] != ids[1]


def test_a_kernel_packaged_with_an_adapter_requires_it(tmp_path):
    repo, out, adapter = tmp_path / "repo", tmp_path / "out", tmp_path / "adapter"
    _fake_repo(repo)
    (repo / "training/llm/kaggle/run_kernel.py").write_text(
        'EXPECTED_BUNDLE_ID = ""\nEXPECT_ADAPTER = False\n', encoding="utf-8"
    )
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")

    package.build(repo, out, owner="someone", adapter=adapter)

    assert "EXPECT_ADAPTER = True" in (out / "kernel" / "run_kernel.py").read_text(encoding="utf-8")


def test_packaging_fails_when_the_kernel_constants_are_missing(tmp_path):
    repo, out = tmp_path / "repo", tmp_path / "out"
    _fake_repo(repo)
    (repo / "training/llm/kaggle/run_kernel.py").write_text("print('no constants')\n", encoding="utf-8")

    with pytest.raises(ValueError, match="EXPECTED_BUNDLE_ID"):
        package.build(repo, out, owner="someone")


def test_build_requires_both_datasets(tmp_path):
    repo, out = tmp_path / "repo", tmp_path / "out"
    _fake_repo(repo)
    (repo / "training/llm/datasets/train.jsonl").unlink()

    with pytest.raises(FileNotFoundError, match="train.jsonl"):
        package.build(repo, out, owner="someone")
