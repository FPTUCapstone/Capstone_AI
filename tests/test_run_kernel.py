"""Các hàm thuần của kernel Kaggle: tìm bundle/adapter theo đúng cách Kaggle trình bày dataset, Modelfile, và các
phiên bản được cố định để chạy lại ra đúng model cũ."""

from __future__ import annotations

import hashlib
import json
import re
import shlex

import pytest

from training.llm import finetune_qlora
from training.llm.kaggle import bench_cpu, run_kernel


@pytest.fixture(autouse=True)
def isolate_kernel_outputs(tmp_path, monkeypatch):
    """Mỗi unit test ghi provenance vào thư mục tạm, không chạm /kaggle/working của máy chạy test."""
    monkeypatch.setattr(run_kernel, "WORK", tmp_path / "work")
    monkeypatch.setattr(run_kernel, "STATUS", {})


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


def test_gguf_conversion_checks_out_the_recorded_llama_cpp_commit(tmp_path, monkeypatch):
    commands = []
    llama_cpp = tmp_path / "llama.cpp"
    monkeypatch.setattr(run_kernel, "LLAMA_CPP", llama_cpp)
    monkeypatch.setattr(run_kernel, "run", lambda command, cwd=None: commands.append(command))

    run_kernel.convert_to_gguf()

    assert run_kernel.LLAMA_CPP_RELEASE == "b11425"
    assert run_kernel.LLAMA_CPP_COMMIT == "e117148a41d8e9bedb72e4c6c3f003ab0fe7f857"
    assert commands[0] == (
        f"git clone --depth 1 --branch {run_kernel.LLAMA_CPP_RELEASE} "
        f"https://github.com/ggml-org/llama.cpp {llama_cpp}"
    )
    assert commands[1] == f"git -C {llama_cpp} checkout --detach {run_kernel.LLAMA_CPP_COMMIT}"
    assert run_kernel.GGUF_CONVERSION_DEPENDENCIES == (
        "numpy==2.5.4",
        "sentencepiece==0.2.2",
        "protobuf==4.25.8",
        "mistral-common==1.12.0",
        "transformers==4.57.6",
    )
    dependencies = " ".join(f"'{item}'" for item in run_kernel.GGUF_CONVERSION_DEPENDENCIES)
    assert commands[2] == f"{run_kernel.sys.executable} -m pip install -q {llama_cpp / 'gguf-py'} {dependencies}"


def test_gguf_conversion_refreshes_and_checks_out_an_existing_llama_cpp_clone(tmp_path, monkeypatch):
    commands = []
    llama_cpp = tmp_path / "llama.cpp"
    llama_cpp.mkdir()
    monkeypatch.setattr(run_kernel, "LLAMA_CPP", llama_cpp)
    monkeypatch.setattr(run_kernel, "run", lambda command, cwd=None: commands.append(command))

    run_kernel.convert_to_gguf()

    assert commands[:2] == [
        f"git -C {llama_cpp} fetch --depth 1 origin tag {run_kernel.LLAMA_CPP_RELEASE}",
        f"git -C {llama_cpp} checkout --detach {run_kernel.LLAMA_CPP_COMMIT}",
    ]


def test_finetune_installs_the_recorded_training_dependencies(tmp_path, monkeypatch):
    commands = []
    source = tmp_path / "input" / "adapter"
    _touch(source / "adapter_config.json")
    _touch(source.parent / "metrics.json")
    monkeypatch.setattr(run_kernel, "FT", tmp_path / "ft")
    monkeypatch.setattr(run_kernel, "WORK", tmp_path / "work")
    monkeypatch.setattr(run_kernel, "find_adapter", lambda _: (source, False))
    monkeypatch.setattr(run_kernel, "run", lambda command, cwd=None: commands.append(command))

    run_kernel.finetune()

    assert run_kernel.TRAINING_DEPENDENCIES == (
        "transformers==4.57.6",
        "peft==0.21.2",
        "bitsandbytes==0.50.2",
        "accelerate==1.15.0",
    )
    assert commands[0].endswith(" " + " ".join(f"'{item}'" for item in run_kernel.TRAINING_DEPENDENCIES))


def test_quantize_pins_the_cmake_fallback(tmp_path, monkeypatch):
    commands = []
    llama_cpp = tmp_path / "llama.cpp"
    _touch(llama_cpp / "build" / "bin" / "llama-quantize", "binary")
    monkeypatch.setattr(run_kernel, "LLAMA_CPP", llama_cpp)
    monkeypatch.setattr(run_kernel, "capture", lambda command: f"cmake version {run_kernel.CMAKE_VERSION}")
    monkeypatch.setattr(run_kernel, "run", lambda command, cwd=None: commands.append(command))
    monkeypatch.setattr(run_kernel.shutil, "copyfile", lambda source, target: None)

    run_kernel.quantize()

    assert run_kernel.CMAKE_VERSION == "4.4.4"
    assert commands[0] == (
        f"command -v cmake || {run_kernel.sys.executable} -m pip install -q cmake=={run_kernel.CMAKE_VERSION}"
    )


def test_quantize_records_the_cmake_version_that_was_actually_used(tmp_path, monkeypatch):
    llama_cpp = tmp_path / "llama.cpp"
    _touch(llama_cpp / "build" / "bin" / "llama-quantize", "binary")
    monkeypatch.setattr(run_kernel, "LLAMA_CPP", llama_cpp)
    monkeypatch.setattr(run_kernel, "capture", lambda command: "cmake version 3.31.6")
    monkeypatch.setattr(run_kernel, "run", lambda command, cwd=None: None)
    monkeypatch.setattr(run_kernel.shutil, "copyfile", lambda source, target: None)

    run_kernel.quantize()

    assert _toolchain(tmp_path / "work")["cmakeVersion"] == "3.31.6"


def _parsed_finetune_args(command: str):
    """Đọc lệnh kernel gửi cho finetune_qlora.py bằng chính parser của script đó: kernel và script không trôi khỏi nhau."""
    arguments = shlex.split(command)
    index = next(i for i, item in enumerate(arguments) if item.endswith("finetune_qlora.py"))
    return finetune_qlora.build_parser().parse_args(arguments[index + 1 :])


def _toolchain(work):
    return json.loads((work / "status.json").read_text(encoding="utf-8"))["toolchain"]


def test_every_pinned_dependency_names_an_exact_version():
    for requirement in run_kernel.TRAINING_DEPENDENCIES + run_kernel.GGUF_CONVERSION_DEPENDENCIES:
        assert re.fullmatch(r"[A-Za-z0-9_.\-]+==[A-Za-z0-9_.\-]+", requirement), requirement


def test_preflight_records_the_pinned_toolchain(tmp_path, monkeypatch):
    _touch(tmp_path / "ds" / "bundle" / "app" / "explanation.py", "# service")
    monkeypatch.setattr(run_kernel, "INPUT", tmp_path)
    monkeypatch.setattr(run_kernel, "WORK", tmp_path / "work")
    monkeypatch.setattr(run_kernel, "STATUS", {})
    monkeypatch.setattr(run_kernel, "kernel_environment", lambda: {"python": "3.12.15"})

    run_kernel.preflight()

    toolchain = _toolchain(tmp_path / "work")
    assert toolchain["baseModel"] == run_kernel.BASE_HF_MODEL
    assert toolchain["baseModelRevision"] == run_kernel.BASE_HF_REVISION
    assert toolchain["llamaCppCommit"] == run_kernel.LLAMA_CPP_COMMIT
    assert toolchain["cmakeFallbackVersion"] == run_kernel.CMAKE_VERSION
    assert "cmakeVersion" not in toolchain
    assert toolchain["environment"] == {"python": "3.12.15"}


def test_training_and_merging_pin_the_base_model_revision(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(run_kernel, "STATUS", {})
    monkeypatch.setattr(run_kernel, "WORK", tmp_path / "work")
    monkeypatch.setattr(run_kernel, "FT", tmp_path / "ft")
    monkeypatch.setattr(run_kernel, "find_adapter", lambda _: None)
    monkeypatch.setattr(run_kernel, "run", lambda command, cwd=None: commands.append(command))
    monkeypatch.setattr(run_kernel.shutil, "copytree", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_kernel.shutil, "copyfile", lambda *args, **kwargs: None)

    run_kernel.finetune()
    run_kernel.merge_adapter()

    assert run_kernel.BASE_HF_REVISION == "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    training, merging = commands[2], commands[3]
    assert _parsed_finetune_args(training).base_revision == run_kernel.BASE_HF_REVISION
    assert _parsed_finetune_args(merging).base_revision == run_kernel.BASE_HF_REVISION
    assert _toolchain(tmp_path / "work")["pythonPackages"].keys() == {"transformers", "peft", "bitsandbytes", "accelerate"}


def test_quantize_records_the_checksum_of_the_gguf_it_produced(tmp_path, monkeypatch):
    llama_cpp = tmp_path / "llama.cpp"
    _touch(llama_cpp / "build" / "bin" / "llama-quantize", "binary")
    _touch(tmp_path / "q4.gguf", "weights")
    monkeypatch.setattr(run_kernel, "LLAMA_CPP", llama_cpp)
    monkeypatch.setattr(run_kernel, "F16_GGUF", tmp_path / "f16.gguf")
    monkeypatch.setattr(run_kernel, "Q4_GGUF", tmp_path / "q4.gguf")
    monkeypatch.setattr(run_kernel, "WORK", tmp_path / "work")
    monkeypatch.setattr(run_kernel, "STATUS", {})
    monkeypatch.setattr(run_kernel, "capture", lambda command: f"cmake version {run_kernel.CMAKE_VERSION}")
    monkeypatch.setattr(run_kernel, "run", lambda command, cwd=None: None)

    run_kernel.quantize()

    toolchain = _toolchain(tmp_path / "work")
    assert toolchain["ggufSha256"] == hashlib.sha256(b"weights").hexdigest()
    assert "ggufF16Sha256" not in toolchain  # file f16 không còn sau khi lượng tử hóa thì không ghi gì
    assert (tmp_path / "work" / "tripmate-explainer-q4_k_m.gguf").read_text(encoding="utf-8") == "weights"


def test_ollama_is_installed_at_the_pinned_version_and_the_real_one_is_recorded(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(run_kernel, "STATUS", {})
    monkeypatch.setattr(run_kernel, "WORK", tmp_path / "work")
    monkeypatch.setattr(run_kernel, "OLLAMA_LOG", tmp_path / "ollama.log")
    monkeypatch.setattr(run_kernel.shutil, "which", lambda name: None)
    monkeypatch.setattr(run_kernel.subprocess, "Popen", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_kernel, "_ollama_ready", lambda: True)
    monkeypatch.setattr(run_kernel, "_ollama_model_digest", lambda model: "sha256:abc")
    monkeypatch.setattr(run_kernel, "capture", lambda command: "ollama version is 0.40.3")
    monkeypatch.setattr(run_kernel, "run", lambda command, cwd=None: commands.append(command))

    run_kernel.start_ollama()

    assert run_kernel.OLLAMA_VERSION == "0.40.3"
    download = f"curl -fsSL {run_kernel.OLLAMA_INSTALLER_URL} -o {run_kernel.OLLAMA_INSTALLER}"
    verify = f"echo '{run_kernel.OLLAMA_INSTALLER_SHA256}  {run_kernel.OLLAMA_INSTALLER}' | sha256sum -c -"
    install = f"OLLAMA_VERSION={run_kernel.OLLAMA_VERSION} sh {run_kernel.OLLAMA_INSTALLER}"
    assert commands.index(download) < commands.index(verify) < commands.index(install)
    toolchain = _toolchain(tmp_path / "work")
    assert toolchain["ollamaInstallerSha256"] == "25f64b810b947145095956533e1bdf56eacea2673c55a7e586be4515fc882c9f"
    assert toolchain["ollamaVersion"] == "0.40.3"
    assert toolchain["baseOllamaDigest"] == "sha256:abc"


def test_training_and_cpu_benchmark_use_the_same_ollama_version():
    assert run_kernel.OLLAMA_VERSION == "0.40.3"
    assert bench_cpu.OLLAMA_VERSION == run_kernel.OLLAMA_VERSION
    assert bench_cpu.OLLAMA_INSTALLER_URL == run_kernel.OLLAMA_INSTALLER_URL
    assert bench_cpu.OLLAMA_INSTALLER_SHA256 == run_kernel.OLLAMA_INSTALLER_SHA256
    assert f"/v{run_kernel.OLLAMA_VERSION}/install.sh" in run_kernel.OLLAMA_INSTALLER_URL
    assert re.fullmatch(r"[0-9a-f]{64}", run_kernel.OLLAMA_INSTALLER_SHA256)
