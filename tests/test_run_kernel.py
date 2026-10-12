"""Các hàm thuần của kernel Kaggle: tìm bundle/adapter theo đúng cách Kaggle trình bày dataset, và Modelfile."""

from __future__ import annotations

import pytest

from training.llm.kaggle import run_kernel


def _touch(path, content="{}"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_finds_an_adapter_that_kaggle_already_extracted(tmp_path):
    # Bố cục thật của dataset v3: Kaggle giải nén adapter.tar.gz thành adapter/adapter/... và adapter/metrics.json.
    dataset = tmp_path / "tripmate-ai-training-bundle"
    _touch(dataset / "adapter" / "adapter" / "adapter_config.json")
    _touch(dataset / "adapter" / "adapter" / "adapter_model.safetensors", "x")
    _touch(dataset / "adapter" / "metrics.json")
    _touch(dataset / "bundle" / "app" / "explanation.py", "# service")

    source, is_archive = run_kernel.find_adapter(tmp_path)

    assert not is_archive
    assert source == dataset / "adapter" / "adapter"
    assert (source.parent / "metrics.json").exists()


def test_finds_an_adapter_archive(tmp_path):
    _touch(tmp_path / "ds" / "adapter.tar.gz", "x")

    assert run_kernel.find_adapter(tmp_path) == (tmp_path / "ds" / "adapter.tar.gz", True)


def test_no_adapter_when_the_dataset_has_none(tmp_path):
    _touch(tmp_path / "ds" / "bundle" / "app" / "explanation.py", "# service")

    assert run_kernel.find_adapter(tmp_path) is None


def test_finds_the_extracted_bundle_root(tmp_path):
    _touch(tmp_path / "ds" / "bundle" / "app" / "explanation.py", "# service")

    assert run_kernel.find_bundle(tmp_path) == tmp_path / "ds" / "bundle"


def test_preflight_stops_when_an_expected_adapter_is_missing(tmp_path, monkeypatch):
    _touch(tmp_path / "ds" / "bundle" / "app" / "explanation.py", "# service")
    monkeypatch.setattr(run_kernel, "INPUT", tmp_path)
    monkeypatch.setattr(run_kernel, "EXPECT_ADAPTER", True)

    with pytest.raises(FileNotFoundError, match="stale dataset"):
        run_kernel.preflight()


def test_preflight_passes_with_the_extracted_adapter(tmp_path, monkeypatch):
    _touch(tmp_path / "ds" / "bundle" / "app" / "explanation.py", "# service")
    _touch(tmp_path / "ds" / "adapter" / "adapter" / "adapter_config.json")
    monkeypatch.setattr(run_kernel, "INPUT", tmp_path)
    monkeypatch.setattr(run_kernel, "EXPECT_ADAPTER", True)

    run_kernel.preflight()


def test_tuned_modelfile_keeps_the_template_and_replaces_only_the_weights():
    base = 'FROM /models/blobs/sha256-abc\nTEMPLATE """{{ .Prompt }}"""\nPARAMETER stop "<|im_end|>"\n'

    result = run_kernel.tuned_modelfile(base, "/tmp/tuned.gguf")

    assert result.splitlines() == ["FROM /tmp/tuned.gguf", 'TEMPLATE """{{ .Prompt }}"""', 'PARAMETER stop "<|im_end|>"']


def test_tuned_modelfile_rejects_a_modelfile_without_exactly_one_from():
    with pytest.raises(ValueError):
        run_kernel.tuned_modelfile('TEMPLATE """x"""\n', "/tmp/tuned.gguf")
