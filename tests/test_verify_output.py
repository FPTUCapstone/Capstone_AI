"""Verifier for reproducible Kaggle training artifacts."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from training.llm.kaggle import run_kernel, verify_output


def _valid_status() -> dict:
    packages = {}
    for requirement in run_kernel.TRAINING_DEPENDENCIES + run_kernel.GGUF_CONVERSION_DEPENDENCIES:
        name, _, version = requirement.partition("==")
        packages[name] = version
    status = {
        "toolchain": {
            "environment": {name: "recorded" for name in ("python", "platform", "torch", "cuda", "gpu")},
            "baseModel": run_kernel.BASE_HF_MODEL,
            "baseModelRevision": run_kernel.BASE_HF_REVISION,
            "llamaCppCommit": run_kernel.LLAMA_CPP_COMMIT,
            "ollamaVersion": run_kernel.OLLAMA_VERSION,
            "ollamaInstallerSha256": run_kernel.OLLAMA_INSTALLER_SHA256,
            "cmakeFallbackVersion": run_kernel.CMAKE_VERSION,
            "cmakeVersion": "recorded",
            "pythonPackages": packages,
            "ggufSha256": hashlib.sha256(b"weights").hexdigest(),
            "ggufF16Sha256": "recorded",
            "baseOllamaDigest": "recorded",
        }
    }
    status.update({stage: {"ok": True, "seconds": 1} for stage in verify_output.EXPECTED_STAGES})
    return status


def test_accepts_a_complete_reproducible_run(tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"weights")

    errors = verify_output.validate(_valid_status(), gguf)

    assert errors == []


def test_requires_exactly_the_eleven_pipeline_stages():
    status = _valid_status()
    status.pop("evaluate_tuned")
    status["surprise_stage"] = {"ok": True, "seconds": 1}

    errors = verify_output.validate(status)

    assert "missing stages: evaluate_tuned" in errors
    assert "unexpected stages: surprise_stage" in errors


def test_rejects_a_failed_stage():
    status = _valid_status()
    status["quantize"]["ok"] = False

    assert "failed stages: quantize" in verify_output.validate(status)


def test_cli_runs_directly_from_the_repository_root(tmp_path):
    status_path = tmp_path / "status.json"
    status_path.write_text(json.dumps(_valid_status()), encoding="utf-8")
    repo = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [sys.executable, "training/llm/kaggle/verify_output.py", str(status_path)],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "all 11 stages passed" in result.stdout
