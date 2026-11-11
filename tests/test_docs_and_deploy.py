"""Kiểm tra văn bản thuần (không cần PyYAML) cho tài liệu, cấu hình triển khai và CI.

Các file này không được code nào đọc khi chạy test, nên sai lệch chỉ lộ ra khi có người làm theo: khóa cấu hình
BE sai tên, image trôi phiên bản, container trùng tên với profile "ai" của BE, lệnh trong README không chạy được.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BE_AI_PROFILE_CONTAINER_NAMES = {"tripmate-ollama", "tripmate-ollama-init", "tripmate-ai"}
BARE_QWEN3_4B = re.compile(r"qwen3:4b(?![-\w])")


def _read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def _lines(relative: str) -> list[str]:
    return _read(relative).splitlines()


def _readme_section(heading_prefix: str) -> str:
    text = _read("README.md")
    start = next(m.start() for m in re.finditer(r"^#+ .*$", text, re.M) if m.group().lstrip("# ").startswith(heading_prefix))
    end = text.find("\n## ", start + 1)
    return text[start : end if end != -1 else len(text)]


def _compose_service(name: str) -> str:
    lines = _lines("docker-compose.yml")
    start = lines.index(f"  {name}:")
    block = [lines[start]]
    for line in lines[start + 1 :]:
        if re.match(r"^(  )?\S", line):  # khóa service kế tiếp hoặc khóa cấp cao nhất
            break
        block.append(line)
    return "\n".join(block)


def _requirement_lines(relative: str) -> list[str]:
    result = []
    for raw in _lines(relative):
        line = raw.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            result.append(line)
    return result


def _requirement_name(line: str) -> str:
    return re.split(r"[\[=<>~!;\s]", line, maxsplit=1)[0].lower().replace("_", "-")


# ---------- Timeout bên BE ----------


@pytest.mark.parametrize("relative", ["README.md", "scripts/benchmark.py"])
def test_docs_name_the_real_be_ranking_timeout_key(relative: str) -> None:
    text = _read(relative)

    assert "PersonalizationRanking" not in text
    assert "Personalization:ProviderTimeout" in text


def test_env_example_ties_the_embedding_timeout_to_the_be_ranking_timeout() -> None:
    lines = _lines(".env.example")
    index = next(i for i, line in enumerate(lines) if line.startswith("EMBEDDING_TIMEOUT_SECONDS="))
    comments = []
    for line in reversed(lines[:index]):
        if not line.startswith("#"):
            break
        comments.append(line)

    assert any("Personalization__ProviderTimeout" in line for line in comments)


def test_readme_ties_the_embedding_timeout_to_the_be_ranking_timeout() -> None:
    text = _read("README.md")

    assert "EMBEDDING_TIMEOUT_SECONDS" in text
    assert "Personalization__ProviderTimeout" in text


# ---------- Bảng mã lỗi ----------


def test_error_table_has_one_be_column_per_endpoint() -> None:
    header = next(line for line in _lines("README.md") if line.startswith("| Mã lỗi"))

    assert "rank-pois" in header
    assert "explain-itinerary" in header


def test_504_is_server_error_for_ranking_and_timeout_for_explanations() -> None:
    rows = [line for line in _lines("README.md") if line.startswith("| 504")]

    assert len(rows) == 1
    assert "ServerError" in rows[0]
    assert "Timeout" in rows[0]


def test_error_table_documents_body_too_large_and_model_busy() -> None:
    rows = [line for line in _lines("README.md") if line.startswith("| ")]

    assert any(row.startswith("| 413") for row in rows)
    assert any(row.startswith("| 503") and "bận" in row for row in rows)


def test_error_table_documents_invalid_model_output_as_non_retryable_422() -> None:
    rows = [line for line in _lines("README.md") if line.startswith("| ")]
    unprocessable = next(row for row in rows if row.startswith("| 422"))
    bad_gateway = next(row for row in rows if row.startswith("| 502"))

    assert "output model" in unprocessable
    assert "dự phòng ngay" in unprocessable
    assert "output model" not in bad_gateway


# ---------- Phiên bản cố định ----------


def test_compose_pins_the_ollama_image() -> None:
    text = _read("docker-compose.yml")
    images = re.findall(r"^\s*image:\s*ollama/ollama:(\S+)", text, re.M)

    assert "ollama/ollama:latest" not in text
    assert len(images) == 2
    assert all(re.fullmatch(r"\d+\.\d+\.\d+(@sha256:[0-9a-f]{64})?", tag) for tag in images), images


def test_ollama_init_skips_the_pull_when_the_model_is_already_present() -> None:
    script = _read("scripts/ollama-init.sh")
    show = script.index('if ollama show "$LLM_MODEL"')
    pull = script.index('ollama pull "$LLM_MODEL"')

    assert show < pull
    assert "exit 0" in script[show:pull]


def test_ollama_init_can_create_a_local_llm_from_a_read_only_model_mount() -> None:
    service = _compose_service("ollama-init")
    script = _read("scripts/ollama-init.sh")

    assert "LLM_MODELFILE:" in service
    assert ":/models:ro" in service
    assert "scripts/ollama-init.sh" in service
    assert 'ollama show "$LLM_MODEL"' in script
    assert 'ollama create "$LLM_MODEL"' in script
    assert 'ollama pull "$LLM_MODEL"' in script
    assert "Local LLM Modelfile not found" in script


def test_readme_documents_automatic_local_model_import() -> None:
    text = _read("README.md")

    assert "TRIPMATE_MODEL_DIR" in text
    assert "LLM_MODELFILE=/models/Modelfile" in text
    assert "docker compose up -d --build" in text
    assert '"tripmate-explainer":true' in text


def test_dockerfile_base_image_has_a_patch_version() -> None:
    froms = [line for line in _lines("Dockerfile") if line.startswith("FROM ")]

    assert froms
    for line in froms:
        assert re.match(r"FROM\s+\S+:\d+\.\d+\.\d+\S*|FROM\s+\S+@sha256:[0-9a-f]{64}", line), line


@pytest.mark.parametrize("relative", ["requirements.txt", "requirements-dev.txt"])
def test_every_requirement_is_pinned_exactly(relative: str) -> None:
    lines = _requirement_lines(relative)

    assert lines
    for line in lines:
        assert re.fullmatch(r"[A-Za-z0-9_.\-]+(\[[A-Za-z0-9_,\-]+\])?==[A-Za-z0-9_.\-]+", line), line


def test_starlette_is_pinned_because_fastapi_only_gives_a_range() -> None:
    names = {_requirement_name(line) for line in _requirement_lines("requirements.txt")}

    assert "starlette" in names


KAGGLE_KERNELS = ("training/llm/kaggle/run_kernel.py", "training/llm/kaggle/bench_cpu.py")


@pytest.mark.parametrize("relative", KAGGLE_KERNELS)
def test_the_kaggle_kernels_install_nothing_with_a_version_range(relative: str) -> None:
    # Cùng một commit chạy hai ngày khác nhau không được lấy hai bộ thư viện khác nhau.
    for line in _lines(relative):
        if "pip install" in line:
            assert ">=" not in line and "<" not in line, line


@pytest.mark.parametrize("relative", KAGGLE_KERNELS)
def test_the_kaggle_kernels_pin_and_verify_the_ollama_installer(relative: str) -> None:
    text = _read(relative)
    install_block = text[text.index('if shutil.which("ollama") is None:') :]

    assert "https://ollama.com/install.sh" not in text
    assert "OLLAMA_INSTALLER_URL" in text and "/install.sh" in text
    assert "OLLAMA_INSTALLER_SHA256" in text
    assert "sha256sum -c -" in text
    assert "OLLAMA_VERSION={OLLAMA_VERSION}" in text
    assert install_block.index("curl -fsSL") < install_block.index("sha256sum -c -")
    assert install_block.index("sha256sum -c -") < install_block.index("OLLAMA_VERSION={OLLAMA_VERSION} sh")


def test_the_training_readme_documents_the_pinned_toolchain() -> None:
    text = _read("training/llm/README.md")

    for needle in (
        "LLAMA_CPP_COMMIT",
        "BASE_HF_REVISION",
        "OLLAMA_VERSION",
        "OLLAMA_INSTALLER_SHA256",
        "CMAKE_VERSION",
        "ggufSha256",
    ):
        assert needle in text, needle
    assert "releases/download/v0.40.3/install.sh" in text
    assert "docker_image_pinning_type" in text


def test_the_training_readme_documents_verification_and_the_cpu_baseline() -> None:
    text = _read("training/llm/README.md")

    assert "kaggle/verify_output.py" in text
    assert "đúng đủ 11 bước" in text
    assert "CPU benchmark" in text and "4 vCPU" in text
    assert "c8e0328489fec78760e26692394ff473149717b2003c5a0b70f0ac93fa2ded63" in text


# ---------- Model ----------


def test_env_example_does_not_recommend_the_thinking_only_qwen3_4b() -> None:
    lines = _lines(".env.example")
    model = next(line for line in lines if line.startswith("LLM_MODEL="))

    assert not BARE_QWEN3_4B.search(model)
    # Thẻ trần qwen3:4b chỉ được nhắc trong dòng cảnh báo.
    for line in lines:
        if BARE_QWEN3_4B.search(line):
            assert "KHÔNG" in line and "think:false" in line, line
    assert any("qwen3:4b-instruct" in line and "KHÔNG" not in line for line in lines)


# ---------- CI ----------


def test_ci_token_is_read_only() -> None:
    lines = _lines(".github/workflows/ci.yml")
    index = lines.index("permissions:")  # khóa cấp cao nhất, không thụt lề

    assert lines[index + 1].strip() == "contents: read"


def test_ci_checkout_does_not_persist_credentials() -> None:
    text = _read(".github/workflows/ci.yml")

    assert "actions/checkout@" in text
    assert re.search(r"^\s+persist-credentials:\s*false\s*$", text, re.M)


# ---------- Compose chạy riêng không đụng profile "ai" của BE ----------


def test_standalone_compose_does_not_reuse_the_be_container_names() -> None:
    names = set(re.findall(r"^\s*container_name:\s*(\S+)", _read("docker-compose.yml"), re.M))

    assert not names & BE_AI_PROFILE_CONTAINER_NAMES


def test_model_volume_has_the_fixed_name_shared_with_the_be_stack() -> None:
    lines = _lines("docker-compose.yml")
    volumes = lines[lines.index("volumes:") + 1 :]

    assert "  ollama-data:" in volumes
    assert "    name: tripmate-ollama-data" in volumes


def test_ai_service_has_a_memory_limit() -> None:
    assert re.search(r"^\s+mem_limit:\s*\$\{AI_MEM_LIMIT:-\w+\}", _compose_service("ai"), re.M)


# ---------- Lệnh trong README ----------


def test_readme_shows_windows_venv_activation() -> None:
    text = _read("README.md")

    assert ".venv/Scripts/activate" in text
    assert r".venv\Scripts\Activate.ps1" in text


def test_benchmark_section_says_how_to_get_httpx() -> None:
    section = _readme_section("Đo độ trễ")

    assert "pip install httpx" in section or "requirements-dev.txt" in section
    assert "--network container:" in section


def test_benchmark_third_party_imports_are_in_requirements() -> None:
    tree = ast.parse(_read("scripts/benchmark.py"))
    modules = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.add(node.module.split(".")[0])
    third_party = {m for m in modules if m not in sys.stdlib_module_names and m != "__future__"}
    required = {_requirement_name(line) for line in _requirement_lines("requirements.txt")}

    assert third_party
    assert third_party <= required, third_party - required


# ---------- Hành vi mới được ghi lại ----------


def test_env_example_lists_the_new_settings() -> None:
    lines = _lines(".env.example")

    assert "AI_ENABLE_DOCS=false" in lines
    assert "LLM_MAX_CONCURRENCY=1" in lines
    assert any(line.startswith("AI_MEM_LIMIT=") for line in lines)


def test_readme_documents_the_new_settings_and_limits() -> None:
    text = _read("README.md")

    for needle in ("AI_ENABLE_DOCS", "LLM_MAX_CONCURRENCY", "AiExplanation__MaxConcurrency=1", "LLM_KEEP_ALIVE", "413", "1 MiB"):
        assert needle in text, needle


def test_readme_says_the_be_profile_forwards_tuning_variables_and_needs_https_off_host() -> None:
    section = _readme_section("Cùng với BE")

    assert "LLM_NUM_CTX" in section
    assert "HTTPS" in section


def test_readme_records_the_loose_vietnamese_check_as_a_known_limitation() -> None:
    # Hành vi lỏng này được hai test ghim lại; README phải nói rõ nó và cách siết sau MVP, để ai sửa cũng thấy ngay.
    section = _readme_section("Giới hạn hiện tại")

    assert "Visit Chợ Hàn for local food." in section
    assert "clean_explanation" in section
    assert "mask tên POI" in section


def test_dockerfile_healthcheck_probes_ready_endpoint() -> None:
    text = _read("Dockerfile")
    assert "HEALTHCHECK" in text
    assert "--start-period=" in text
    assert "/ready" in text
    assert "/health" not in text


def test_dockerfile_healthcheck_covers_total_startup_budget() -> None:
    from app.main import _WARMUP_TIMEOUT_SECONDS

    dockerfile = _read("Dockerfile")
    healthcheck = re.search(
        r"HEALTHCHECK --start-period=(\d+)s --interval=(\d+)s --timeout=(\d+)s --retries=(\d+)",
        dockerfile,
    )
    assert healthcheck, "Missing bounded healthcheck timing options in Dockerfile"
    start_period, interval, timeout, retries = map(int, healthcheck.groups())
    process_startup_allowance = 15
    startup_safety_margin = 15
    total_startup_budget = process_startup_allowance + _WARMUP_TIMEOUT_SECONDS + startup_safety_margin
    assert start_period >= total_startup_budget
    assert interval > timeout > 0
    assert retries > 0


def test_main_has_no_test_only_startup_budget_constants() -> None:
    source = _read("app/main.py")
    assert "_PROCESS_STARTUP_ALLOWANCE_SECONDS" not in source
    assert "_STARTUP_SAFETY_MARGIN_SECONDS" not in source
