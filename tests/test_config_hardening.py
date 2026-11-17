"""Cấu hình an toàn khi khởi động: tài liệu API tắt mặc định, chế độ ẩn danh, LLM_KEEP_ALIVE, LLM_MAX_CONCURRENCY."""

from __future__ import annotations

import dataclasses
import logging

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.fake_ollama import FakeOllama


def _client(settings: Settings, fake: FakeOllama) -> TestClient:
    http = httpx.AsyncClient(transport=fake.transport(), base_url=settings.ollama_base_url)
    return TestClient(create_app(settings, http_client=http))


# ---------- Tài liệu API (/docs, /redoc, /openapi.json) ----------


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"])
def test_docs_are_disabled_by_default(settings: Settings, fake: FakeOllama, path: str) -> None:
    assert settings.enable_docs is False

    with _client(settings, fake) as client:
        assert client.get(path).status_code == 404


def test_docs_can_be_enabled_for_local_development(settings: Settings, fake: FakeOllama) -> None:
    with _client(dataclasses.replace(settings, enable_docs=True), fake) as client:
        assert client.get("/openapi.json").status_code == 200
        assert client.get("/docs").status_code == 200


@pytest.mark.parametrize(("raw", "expected"), [(None, False), ("false", False), ("true", True), ("1", True)])
def test_enable_docs_is_read_from_ai_enable_docs(monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: bool) -> None:
    if raw is None:
        monkeypatch.delenv("AI_ENABLE_DOCS", raising=False)
    else:
        monkeypatch.setenv("AI_ENABLE_DOCS", raw)

    assert Settings.from_env().enable_docs is expected


# ---------- Chế độ ẩn danh không được âm thầm bỏ qua khóa đã cấu hình ----------


def test_anonymous_mode_with_a_key_is_rejected(settings: Settings) -> None:
    both = dataclasses.replace(settings, allow_anonymous=True)  # settings.api_key == TEST_KEY

    with pytest.raises(RuntimeError, match="AI_ALLOW_ANONYMOUS"):
        both.validate()
    with pytest.raises(RuntimeError):
        create_app(both)


def test_anonymous_mode_logs_a_warning(settings: Settings, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="tripmate_ai"):
        create_app(dataclasses.replace(settings, api_key="", allow_anonymous=True))

    assert any(r.levelno == logging.WARNING and "AI_ALLOW_ANONYMOUS" in r.getMessage() for r in caplog.records)


def test_keyed_mode_logs_no_anonymous_warning(settings: Settings, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="tripmate_ai"):
        create_app(settings)

    assert not any("AI_ALLOW_ANONYMOUS" in r.getMessage() for r in caplog.records)


# ---------- LLM_KEEP_ALIVE: số giây gửi dạng số JSON, chuỗi phải có đơn vị ----------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, -1),
        ("", -1),
        ("-1", -1),
        ("3600", 3600),
        (" 600 ", 600),
        ("30m", "30m"),
        ("1h", "1h"),
        ("1h30m", "1h30m"),
        ("-1s", "-1s"),
        ("1.5h", "1.5h"),
        ("0", "0"),
    ],
)
def test_keep_alive_numbers_become_seconds_and_durations_stay_strings(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: str | int
) -> None:
    if raw is None:
        monkeypatch.delenv("LLM_KEEP_ALIVE", raising=False)
    else:
        monkeypatch.setenv("LLM_KEEP_ALIVE", raw)

    value = Settings.from_env().llm_keep_alive

    assert value == expected
    assert type(value) is type(expected)


@pytest.mark.parametrize("raw", ["30 minutes", "inf", "nan", "1.5", "30M", "h", "abc", "--1"])
def test_invalid_keep_alive_stops_startup(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("LLM_KEEP_ALIVE", raw)

    with pytest.raises(RuntimeError, match="LLM_KEEP_ALIVE"):
        Settings.from_env()


# ---------- LLM_MAX_CONCURRENCY ----------


@pytest.mark.parametrize(("raw", "expected"), [(None, 1), ("2", 2)])
def test_llm_max_concurrency_is_read_from_env(monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: int) -> None:
    if raw is None:
        monkeypatch.delenv("LLM_MAX_CONCURRENCY", raising=False)
    else:
        monkeypatch.setenv("LLM_MAX_CONCURRENCY", raw)

    assert Settings.from_env().llm_max_concurrency == expected


@pytest.mark.parametrize("value", [0, -1])
def test_llm_max_concurrency_below_one_is_rejected(settings: Settings, value: int) -> None:
    with pytest.raises(RuntimeError, match="LLM_MAX_CONCURRENCY"):
        create_app(dataclasses.replace(settings, llm_max_concurrency=value))


# ---------- LLM_TIMEOUT_SECONDS: lời giải thích chạy nền cần 90 giây ----------


def test_llm_timeout_defaults_to_90_seconds_for_background_explanations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_TIMEOUT_SECONDS", raising=False)

    assert Settings.from_env().llm_timeout_seconds == 90.0


def test_env_example_llm_timeout_matches_the_code_default() -> None:
    from pathlib import Path

    lines = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8").splitlines()

    assert "LLM_TIMEOUT_SECONDS=90" in lines
