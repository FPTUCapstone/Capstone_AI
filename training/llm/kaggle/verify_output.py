"""Verify a Kaggle training run against the toolchain pinned in ``run_kernel.py``.

Usage:
    python training/llm/kaggle/verify_output.py status.json [model.gguf]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from training.llm.kaggle import run_kernel

EXPECTED_STAGES = (
    "preflight",
    "extract_bundle",
    "finetune",
    "merge_adapter",
    "convert_to_gguf",
    "quantize",
    "start_ollama",
    "evaluate_base",
    "create_tuned_model",
    "evaluate_tuned",
    "write_report",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate(status: dict[str, Any], gguf: Path | None = None) -> list[str]:
    """Return every provenance or pipeline mismatch found in a run status."""
    errors: list[str] = []
    toolchain = status.get("toolchain", {})
    packages = toolchain.get("pythonPackages", {})
    expected_values = {
        "baseModel": run_kernel.BASE_HF_MODEL,
        "baseModelRevision": run_kernel.BASE_HF_REVISION,
        "llamaCppCommit": run_kernel.LLAMA_CPP_COMMIT,
        "ollamaVersion": run_kernel.OLLAMA_VERSION,
        "ollamaInstallerSha256": run_kernel.OLLAMA_INSTALLER_SHA256,
        "cmakeFallbackVersion": run_kernel.CMAKE_VERSION,
    }
    for name, expected in expected_values.items():
        if toolchain.get(name) != expected:
            errors.append(f"{name}: expected {expected!r}, got {toolchain.get(name)!r}")

    expected_packages = {}
    for requirement in run_kernel.TRAINING_DEPENDENCIES + run_kernel.GGUF_CONVERSION_DEPENDENCIES:
        name, _, version = requirement.partition("==")
        expected_packages[name] = version
    for name, expected in expected_packages.items():
        if packages.get(name) != expected:
            errors.append(f"pythonPackages.{name}: expected {expected!r}, got {packages.get(name)!r}")

    for name in ("ggufSha256", "ggufF16Sha256", "baseOllamaDigest", "cmakeVersion"):
        if not toolchain.get(name):
            errors.append(f"missing toolchain.{name}")
    environment = toolchain.get("environment", {})
    for name in ("python", "platform", "torch", "cuda", "gpu"):
        if not environment.get(name):
            errors.append(f"missing toolchain.environment.{name}")

    stages = {name for name, value in status.items() if isinstance(value, dict) and "ok" in value}
    missing = sorted(set(EXPECTED_STAGES) - stages)
    unexpected = sorted(stages - set(EXPECTED_STAGES))
    failed = sorted(name for name in stages & set(EXPECTED_STAGES) if not status[name]["ok"])
    if missing:
        errors.append(f"missing stages: {', '.join(missing)}")
    if unexpected:
        errors.append(f"unexpected stages: {', '.join(unexpected)}")
    if failed:
        errors.append(f"failed stages: {', '.join(failed)}")

    if gguf is not None:
        actual = _sha256(gguf)
        if actual != toolchain.get("ggufSha256"):
            errors.append(f"GGUF checksum: expected {toolchain.get('ggufSha256')!r}, got {actual!r}")
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("status", type=Path)
    parser.add_argument("gguf", type=Path, nargs="?")
    args = parser.parse_args(argv)
    status = json.loads(args.status.read_text(encoding="utf-8"))
    errors = validate(status, args.gguf)
    if errors:
        print("\n".join(f"ERROR: {error}" for error in errors))
        return 1
    print(f"OK: toolchain matches, all {len(EXPECTED_STAGES)} stages passed")
    if args.gguf:
        print("OK: downloaded GGUF checksum matches status.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
