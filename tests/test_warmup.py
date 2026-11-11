"""Nạp sẵn model khi service khởi động (giải pháp D): lần gọi đầu không phải chờ Ollama nạp model 12–32 giây trên CPU."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections.abc import Iterator
from contextlib import contextmanager

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.ollama_client import OllamaError
from tests.fake_ollama import FakeOllama


@contextmanager
def _start(settings: Settings, fake: FakeOllama) -> Iterator[tuple[TestClient, object, httpx.AsyncClient]]:
    http = httpx.AsyncClient(transport=fake.transport(), base_url=settings.ollama_base_url)
    app = create_app(settings, http_client=http)
    with TestClient(app) as client:
        try:
            yield client, app, http
        finally:
            client.portal.call(http.aclose)
    assert http.is_closed


async def _finish(task: asyncio.Task | None) -> None:
    if task is not None:
        await task


@pytest.fixture
def short_warmup_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ollama tắt suốt thời gian khởi động: warmup thử lại tới hết ngân sách. Rút ngân sách để test chạy nhanh."""
    monkeypatch.setattr("app.main._WARMUP_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr("app.main._WARMUP_RETRY_SECONDS", 0.02)


def test_start_closes_external_client_on_its_portal_loop(
    settings: Settings, fake: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = dataclasses.replace(settings, model_warmup=True)

    class LoopBoundAsyncClient(httpx.AsyncClient):
        used_loop: asyncio.AbstractEventLoop | None = None

        async def send(self, *args, **kwargs):
            self.used_loop = asyncio.get_running_loop()
            return await super().send(*args, **kwargs)

        async def aclose(self) -> None:
            assert asyncio.get_running_loop() is self.used_loop
            await super().aclose()

    monkeypatch.setattr(httpx, "AsyncClient", LoopBoundAsyncClient)

    with _start(settings, fake) as (client, app, http):
        client.portal.call(_finish, app.state.warmup)

    assert http.is_closed


def test_startup_loads_both_models_with_the_configured_keep_alive(settings: Settings, fake: FakeOllama) -> None:
    settings = dataclasses.replace(settings, model_warmup=True, llm_keep_alive=-1)
    with _start(settings, fake) as (client, app, http):
        client.portal.call(_finish, app.state.warmup)

    assert http.is_closed
    assert fake.generate_bodies == [{"model": "qwen3:1.7b", "prompt": "", "keep_alive": -1}]
    assert fake.embed_calls == 1
    assert fake.last_embed_body["model"] == "bge-m3" and fake.last_embed_body["keep_alive"] == -1


def test_startup_does_not_wait_for_the_models_to_load(settings: Settings, fake: FakeOllama) -> None:
    settings = dataclasses.replace(settings, model_warmup=True)
    with _start(settings, fake) as (client, app, http):
        # Service nhận request ngay; việc nạp model chạy nền.
        assert client.get("/health").status_code == 200
        client.portal.call(_finish, app.state.warmup)

    assert http.is_closed


def test_a_failed_warmup_is_logged_and_does_not_stop_the_service(
    settings: Settings, fake: FakeOllama, caplog: pytest.LogCaptureFixture, short_warmup_budget: None
) -> None:
    settings = dataclasses.replace(settings, model_warmup=True)
    fake.fail_with = httpx.ConnectError("ollama is down")
    with caplog.at_level(logging.WARNING, logger="tripmate_ai"):
        with _start(settings, fake) as (client, app, http):
            with pytest.raises(OllamaError):
                client.portal.call(_finish, app.state.warmup)
            assert client.get("/health").status_code == 200

    assert any("warmup" in record.getMessage() for record in caplog.records)
    assert http.is_closed


def test_warmup_can_be_turned_off(settings: Settings, fake: FakeOllama) -> None:
    settings = dataclasses.replace(settings, model_warmup=False)
    with _start(settings, fake) as (_client, app, http):
        assert app.state.warmup is None

    assert fake.generate_bodies == [] and fake.embed_calls == 0
    assert http.is_closed


@pytest.mark.parametrize(("raw", "expected"), [(None, True), ("true", True), ("false", False), ("0", False)])
def test_model_warmup_is_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: bool
) -> None:
    if raw is None:
        monkeypatch.delenv("MODEL_WARMUP", raising=False)
    else:
        monkeypatch.setenv("MODEL_WARMUP", raw)

    assert Settings.from_env().model_warmup is expected


# ---------- TDD: Cold-start readiness seam tests ----------


def test_ready_returns_503_warming_up_while_warmup_is_pending(settings: Settings, fake: FakeOllama) -> None:
    settings = dataclasses.replace(settings, model_warmup=True)
    gate = asyncio.Event()
    original_handler = fake.handler

    async def blocking_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            await gate.wait()
        return original_handler(request)

    http = httpx.AsyncClient(transport=httpx.MockTransport(blocking_handler), base_url=settings.ollama_base_url)
    app = create_app(settings, http_client=http)
    client = TestClient(app)

    with client:
        # Liveness: /health trả 200 ngay cả khi warmup đang chạy
        assert client.get("/health").status_code == 200

        # Readiness: /ready phải trả 503 warming_up khi warmup chưa xong
        ready_res = client.get("/ready")
        assert ready_res.status_code == 503
        assert ready_res.json()["status"] == "warming_up"

        client.portal.call(gate.set)
        client.portal.call(_finish, app.state.warmup)

        # Sau khi warmup xong: /ready trả 200 ready
        ready_after = client.get("/ready")
        assert ready_after.status_code == 200
        assert ready_after.json()["status"] == "ready"
        client.portal.call(http.aclose)

    assert http.is_closed


def test_ready_returns_200_ready_when_warmup_succeeded(settings: Settings, fake: FakeOllama) -> None:
    settings = dataclasses.replace(settings, model_warmup=True)
    with _start(settings, fake) as (client, app, http):
        client.portal.call(_finish, app.state.warmup)
        response = client.get("/ready")
        assert response.status_code == 200
        assert response.json()["status"] == "ready"

    assert http.is_closed


def test_ready_recovers_to_200_when_models_present_after_warmup_fault(
    settings: Settings, fake: FakeOllama, short_warmup_budget: None
) -> None:
    settings = dataclasses.replace(settings, model_warmup=True)
    original_respond = fake.respond

    def failing_respond(method: str, path: str, body: dict) -> tuple[int, dict]:
        if path == "/api/generate":
            raise httpx.ConnectError("model load failed")
        return original_respond(method, path, body)

    fake.respond = failing_respond
    with _start(settings, fake) as (client, app, http):
        with pytest.raises(OllamaError):
            client.portal.call(_finish, app.state.warmup)
        # /health vẫn 200 (liveness)
        assert client.get("/health").status_code == 200
        # /ready self-healing: khi Ollama có đủ model, /ready tự phục hồi về 200 ready
        response = client.get("/ready")
        assert response.status_code == 200
        assert response.json()["status"] == "ready"

    assert http.is_closed


def test_ready_returns_503_when_ollama_unreachable_after_warmup_fault(
    settings: Settings, fake: FakeOllama, short_warmup_budget: None
) -> None:
    settings = dataclasses.replace(settings, model_warmup=True)
    fake.fail_with = httpx.ConnectError("ollama is down")
    with _start(settings, fake) as (client, app, http):
        with pytest.raises(OllamaError):
            client.portal.call(_finish, app.state.warmup)
        # /ready báo ollama_unreachable
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json()["status"] == "ollama_unreachable"

    assert http.is_closed


def test_ready_recovers_to_200_when_models_present_after_warmup_cancelled(settings: Settings, fake: FakeOllama) -> None:
    settings = dataclasses.replace(settings, model_warmup=True)
    gate = asyncio.Event()
    warmup_started = asyncio.Event()
    original_handler = fake.handler

    async def blocking_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            warmup_started.set()
            await gate.wait()
        return original_handler(request)

    http = httpx.AsyncClient(transport=httpx.MockTransport(blocking_handler), base_url=settings.ollama_base_url)
    app = create_app(settings, http_client=http)
    client = TestClient(app)

    with client:
        async def cancel_and_wait(task: asyncio.Task) -> None:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        client.portal.call(warmup_started.wait)
        warmup_task = app.state.warmup
        client.portal.call(cancel_and_wait, warmup_task)
        assert warmup_task.done()
        assert warmup_task.cancelled()

        # /ready self-healing: dù warmup bị cancel, Ollama có đủ model -> 200 ready
        response = client.get("/ready")
        assert response.status_code == 200
        assert response.json()["status"] == "ready"
        client.portal.call(http.aclose)

    assert http.is_closed


def test_ready_returns_503_models_missing_when_catalog_lacks_model(settings: Settings, fake: FakeOllama) -> None:
    settings = dataclasses.replace(settings, model_warmup=True)
    fake.models = ["bge-m3:latest"]  # thiếu qwen3:1.7b
    with _start(settings, fake) as (client, app, http):
        client.portal.call(_finish, app.state.warmup)
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json()["status"] == "models_missing"

    assert http.is_closed


def test_ready_returns_200_when_warmup_disabled_and_models_present(settings: Settings, fake: FakeOllama) -> None:
    settings = dataclasses.replace(settings, model_warmup=False)
    with _start(settings, fake) as (client, app, http):
        assert app.state.warmup is None
        assert client.get("/health").status_code == 200
        response = client.get("/ready")
        assert response.status_code == 200
        assert response.json()["status"] == "ready"

    assert http.is_closed


# ---------- TDD: Warmup task lifecycle & cancellation tests ----------


def test_shutdown_deterministic_sequence_and_client_lifecycle(settings: Settings, fake: FakeOllama) -> None:
    """Khóa chặt chuỗi: warmup_started -> shutdown_requested -> cancellation_received -> cancellation_cleanup_completed -> client_closed."""
    settings = dataclasses.replace(settings, model_warmup=True)
    sequence: list[str] = []
    warmup_started = asyncio.Event()
    forever_gate = asyncio.Event()

    async def spy_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            sequence.append("warmup_started")
            warmup_started.set()
            try:
                await forever_gate.wait()
            except asyncio.CancelledError:
                sequence.append("cancellation_received")
                assert not custom_client.is_closed, "Client must remain open during cancellation cleanup"
                sequence.append("cancellation_cleanup_completed")
                raise
        return fake.handler(request)

    custom_client = httpx.AsyncClient(
        transport=httpx.MockTransport(spy_handler), base_url=settings.ollama_base_url
    )
    original_aclose = custom_client.aclose

    async def spy_aclose() -> None:
        sequence.append("client_closed")
        await original_aclose()

    custom_client.aclose = spy_aclose

    import unittest.mock
    with unittest.mock.patch("app.main.httpx.AsyncClient", return_value=custom_client):
        app = create_app(settings)

        with TestClient(app) as client:
            client.portal.call(warmup_started.wait)
            warmup_task = app.state.warmup
            assert warmup_task is not None
            assert not warmup_task.done()
            sequence.append("shutdown_requested")

    assert sequence == [
        "warmup_started",
        "shutdown_requested",
        "cancellation_received",
        "cancellation_cleanup_completed",
        "client_closed",
    ]
    assert warmup_task.done()
    assert warmup_task.cancelled()
    assert custom_client.is_closed


def test_shutdown_cancels_and_awaits_pending_warmup_task(
    settings: Settings, fake: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = dataclasses.replace(settings, model_warmup=True)
    gate = asyncio.Event()
    warmup_started = asyncio.Event()
    cleanup_events: list[str] = []

    async def blocking_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            warmup_started.set()
            try:
                await gate.wait()
            except asyncio.CancelledError:
                cleanup_events.append("cancelling")
                cleanup_events.append("cleanup_done")
                raise
        return fake.handler(request)

    http = httpx.AsyncClient(transport=httpx.MockTransport(blocking_handler), base_url=settings.ollama_base_url)
    monkeypatch.setattr("app.main.httpx.AsyncClient", lambda **_kwargs: http)
    app = create_app(settings)

    with TestClient(app) as client:
        client.portal.call(warmup_started.wait)
        warmup_task = app.state.warmup
        assert warmup_task is not None
        assert not warmup_task.done()

    # Lifespan shutdown phải cancel và AWAIT task hoàn thành cleanup
    assert "cleanup_done" in cleanup_events
    assert warmup_task.done()
    assert warmup_task.cancelled()
    assert http.is_closed


def test_shutdown_closes_client_only_after_warmup_task_completes(settings: Settings, fake: FakeOllama) -> None:
    settings = dataclasses.replace(settings, model_warmup=True)
    gate = asyncio.Event()
    warmup_started = asyncio.Event()
    client_was_open_during_cleanup: list[bool] = []
    internal_client_ref: list[httpx.AsyncClient] = []

    async def blocking_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            warmup_started.set()
            try:
                await gate.wait()
            except asyncio.CancelledError:
                client = internal_client_ref[0]
                client_was_open_during_cleanup.append(not client.is_closed)
                raise
        return fake.handler(request)

    custom_client = httpx.AsyncClient(transport=httpx.MockTransport(blocking_handler), base_url=settings.ollama_base_url)
    internal_client_ref.append(custom_client)

    import unittest.mock
    with unittest.mock.patch("app.main.httpx.AsyncClient", return_value=custom_client):
        app = create_app(settings)

        with TestClient(app) as client:
            client.portal.call(warmup_started.wait)
            warmup_task = app.state.warmup
            assert warmup_task is not None
            assert not warmup_task.done()

    assert client_was_open_during_cleanup == [True]
    assert custom_client.is_closed


def test_shutdown_does_not_silently_swallow_unexpected_warmup_error(
    settings: Settings, fake: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = dataclasses.replace(settings, model_warmup=True)
    warmup_started = asyncio.Event()
    custom_client = httpx.AsyncClient(transport=fake.transport(), base_url=settings.ollama_base_url)

    async def fail_during_cancellation(*_args) -> None:
        warmup_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as exc:
            raise RuntimeError("unexpected warmup cleanup failure") from exc

    monkeypatch.setattr("app.main._warm_up", fail_during_cancellation)
    monkeypatch.setattr("app.main.httpx.AsyncClient", lambda **_kwargs: custom_client)
    app = create_app(settings)

    with pytest.raises(RuntimeError, match="unexpected warmup cleanup failure"):
        with TestClient(app) as client:
            client.portal.call(warmup_started.wait)

    assert custom_client.is_closed


def test_shutdown_retrieves_expected_ollama_error_and_closes_client(
    settings: Settings, fake: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = dataclasses.replace(settings, model_warmup=True)
    warmup_started = asyncio.Event()
    custom_client = httpx.AsyncClient(transport=fake.transport(), base_url=settings.ollama_base_url)

    async def fail_during_cancellation(*_args) -> None:
        warmup_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as exc:
            raise OllamaError("expected warmup failure") from exc

    monkeypatch.setattr("app.main._warm_up", fail_during_cancellation)
    monkeypatch.setattr("app.main.httpx.AsyncClient", lambda **_kwargs: custom_client)
    app = create_app(settings)

    with TestClient(app) as client:
        client.portal.call(warmup_started.wait)
        warmup_task = app.state.warmup

    assert warmup_task.done()
    assert isinstance(warmup_task.exception(), OllamaError)
    assert custom_client.is_closed


def test_shutdown_closes_owned_client_after_settled_warmup(
    settings: Settings, fake: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = dataclasses.replace(settings, model_warmup=True)
    custom_client = httpx.AsyncClient(transport=fake.transport(), base_url=settings.ollama_base_url)
    monkeypatch.setattr("app.main.httpx.AsyncClient", lambda **_kwargs: custom_client)
    app = create_app(settings)

    with TestClient(app) as client:
        client.portal.call(_finish, app.state.warmup)

    assert custom_client.is_closed
