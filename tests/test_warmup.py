"""Nạp sẵn model khi service khởi động (giải pháp D): lần gọi đầu không phải chờ Ollama nạp model 12–32 giây trên CPU."""

from __future__ import annotations

import dataclasses
import logging

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.fake_ollama import FakeOllama


def _start(settings: Settings, fake: FakeOllama) -> tuple[TestClient, object]:
    http = httpx.AsyncClient(transport=fake.transport(), base_url=settings.ollama_base_url)
    app = create_app(settings, http_client=http)
    return TestClient(app), app


async def _finish(task) -> None:
    if task is not None:
        await task


def test_startup_loads_both_models_with_the_configured_keep_alive(settings: Settings, fake: FakeOllama) -> None:
    settings = dataclasses.replace(settings, model_warmup=True, llm_keep_alive=-1)
    client, app = _start(settings, fake)

    with client:
        client.portal.call(_finish, app.state.warmup)

    assert fake.generate_bodies == [{"model": "qwen3:1.7b", "prompt": "", "keep_alive": -1}]
    assert fake.embed_calls == 1
    assert fake.last_embed_body["model"] == "bge-m3" and fake.last_embed_body["keep_alive"] == -1


def test_startup_does_not_wait_for_the_models_to_load(settings: Settings, fake: FakeOllama) -> None:
    settings = dataclasses.replace(settings, model_warmup=True)
    client, app = _start(settings, fake)

    with client:
        # Service nhận request ngay; việc nạp model chạy nền.
        assert client.get("/health").status_code == 200
        client.portal.call(_finish, app.state.warmup)


def test_a_failed_warmup_is_logged_and_does_not_stop_the_service(
    settings: Settings, fake: FakeOllama, caplog: pytest.LogCaptureFixture
) -> None:
    settings = dataclasses.replace(settings, model_warmup=True)
    fake.fail_with = httpx.ConnectError("ollama is down")
    client, app = _start(settings, fake)

    with caplog.at_level(logging.WARNING, logger="tripmate_ai"), client:
        client.portal.call(_finish, app.state.warmup)
        assert client.get("/health").status_code == 200

    assert any("warmup" in record.getMessage() for record in caplog.records)


def test_warmup_can_be_turned_off(settings: Settings, fake: FakeOllama) -> None:
    settings = dataclasses.replace(settings, model_warmup=False)
    client, app = _start(settings, fake)

    with client:
        assert app.state.warmup is None

    assert fake.generate_bodies == [] and fake.embed_calls == 0


@pytest.mark.parametrize(("raw", "expected"), [(None, True), ("true", True), ("false", False), ("0", False)])
def test_model_warmup_is_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: bool
) -> None:
    if raw is None:
        monkeypatch.delenv("MODEL_WARMUP", raising=False)
    else:
        monkeypatch.setenv("MODEL_WARMUP", raw)

    assert Settings.from_env().model_warmup is expected
