"""TripMate AI service: xếp hạng POI và giải thích lịch trình, chạy model mở qua Ollama."""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .config import Settings
from .explanation import ExplanationFailedError, ExplanationService
from .ollama_client import (
    OllamaClient,
    OllamaError,
    OllamaTimeoutError,
    OllamaUnavailableError,
)
from .ranking import RankingService
from .schemas import ExplanationRequest, ExplanationResponse, RankingRequest, RankingResponse

API_KEY_HEADER = "X-TripMate-Ai-Key"
# Body lớn nhất cho /v1/*. Request thật của BE (tối đa 200 ứng viên hoặc 50 mục lịch trình) chỉ vài chục KB.
MAX_BODY_BYTES = 1_048_576
logger = logging.getLogger("tripmate_ai")


def _key_matches(key: str | None, expected: str) -> bool:
    return key is not None and secrets.compare_digest(key.encode(), expected.encode())


class _BodyTooLargeError(HTTPException):
    def __init__(self) -> None:
        super().__init__(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail="Request body too large.")


class _ApiGuard:
    """ASGI middleware cho /v1/*, chạy trước khi FastAPI đọc và parse body (vốn xảy ra trước dependency):
    sai hoặc thiếu khóa thì trả 401 mà không đọc body; Content-Length lạ hoặc quá MAX_BODY_BYTES thì trả 413;
    body gửi kiểu chunked được đếm trong lúc đọc và dừng với 413 ngay khi vượt giới hạn."""

    def __init__(self, app: ASGIApp, settings: Settings) -> None:
        self.app = app
        self.settings = settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith("/v1/"):
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        if not self.settings.allow_anonymous and not _key_matches(headers.get(API_KEY_HEADER), self.settings.api_key):
            await _reject(scope, receive, send, status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key.")
            return
        length = headers.get("content-length")
        if length is not None and not (length.isascii() and length.isdigit() and int(length) <= MAX_BODY_BYTES):
            await _reject(scope, receive, send, status.HTTP_413_CONTENT_TOO_LARGE, "Request body too large.")
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > MAX_BODY_BYTES:
                    # FastAPI chuyển tiếp HTTPException phát sinh khi đọc body, nên client nhận 413 sạch.
                    raise _BodyTooLargeError()
            return message

        await self.app(scope, limited_receive, send)


async def _reject(scope: Scope, receive: Receive, send: Send, code: int, detail: str) -> None:
    await JSONResponse(status_code=code, content={"detail": detail})(scope, receive, send)


_WARMUP_TIMEOUT_SECONDS = 60.0


# Ollama chưa nhận kết nối (container còn khởi động) thì thử lại sau chừng này giây, trong ngân sách khởi động.
_WARMUP_RETRY_SECONDS = 2.0

_LOADING_DETAIL = "The model is still loading."


async def _load_with_retry(load: Callable[[float], Awaitable[object]], deadline: float) -> None:
    """Gọi `load(timeout)` với phần ngân sách còn lại; Ollama chưa sẵn sàng thì chờ rồi thử lại.
    Hết ngân sách thì ném lại lỗi Ollama cuối cùng (nếu có), để log nói rõ nguyên nhân."""
    last_error: OllamaUnavailableError | None = None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if last_error is not None:
                raise last_error
            raise TimeoutError("Model warm-up ran out of time.")
        try:
            await load(remaining)
            return
        except OllamaUnavailableError as exc:
            last_error = exc
            await asyncio.sleep(max(0.0, min(_WARMUP_RETRY_SECONDS, deadline - time.monotonic())))


async def _warm_up(ollama: OllamaClient, settings: Settings, embedding_ready: asyncio.Event) -> None:
    """Nạp sẵn model trong một ngân sách thời gian. Embedding trước, vì xếp hạng (luôn bật) cần nó; LLM sau và chỉ
    khi LLM_WARMUP bật. Lỗi ghi log và raise để /ready biết warmup không thành công.

    Endpoint trả 503 tới khi model của nó nạp xong (xem `embedding_ready` và `app.state.warmup`). Nếu để request gọi
    Ollama trong lúc nạp, nó bị hủy sau EMBEDDING_TIMEOUT_SECONDS và Ollama hủy luôn lần nạp (đo 2026-11-11 trên CPU).
    """
    started = time.perf_counter()
    deadline = time.monotonic() + _WARMUP_TIMEOUT_SECONDS
    try:
        try:
            await _load_with_retry(
                lambda timeout: ollama.embed(settings.embedding_model, ["warmup"], timeout=timeout), deadline
            )
        finally:
            # Hết ngân sách cũng mở cổng: request khi đó tự nạp model như trước, thay vì bị từ chối mãi.
            embedding_ready.set()
        if settings.llm_warmup:
            await _load_with_retry(lambda timeout: ollama.load_model(settings.llm_model, timeout=timeout), deadline)
    except asyncio.CancelledError:
        raise
    except (OllamaError, TimeoutError) as exc:
        logger.warning("model_warmup failed type=%s", type(exc).__name__)
        raise
    logger.info("model_warmup done latency_ms=%.0f", (time.perf_counter() - started) * 1000)


def create_app(settings: Settings | None = None, http_client: httpx.AsyncClient | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.validate()
    if settings.allow_anonymous:
        logger.warning("AI_ALLOW_ANONYMOUS=true: /v1/* accepts requests without an API key (local development only).")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owns_client = http_client is None
        client = http_client or httpx.AsyncClient(base_url=settings.ollama_base_url)
        ollama = OllamaClient(client, keep_alive=settings.llm_keep_alive)
        app.state.ollama = ollama
        app.state.ranking = RankingService(ollama, settings)
        app.state.explanation = ExplanationService(ollama, settings)
        # Chạy nền: service nhận request ngay, không chờ Ollama nạp model (trên CPU mất 12–32 giây).
        app.state.embedding_ready = asyncio.Event()
        if settings.model_warmup:
            app.state.warmup = asyncio.create_task(_warm_up(ollama, settings, app.state.embedding_ready))
        else:
            app.state.warmup = None
            app.state.embedding_ready.set()
        try:
            yield
        finally:
            try:
                if app.state.warmup is not None:
                    if not app.state.warmup.done():
                        app.state.warmup.cancel()
                    try:
                        await app.state.warmup
                    except asyncio.CancelledError:
                        pass
                    except (OllamaError, TimeoutError):
                        pass
            finally:
                if owns_client:
                    await client.aclose()

    docs = settings.enable_docs
    app = FastAPI(
        title="TripMate AI",
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url="/redoc" if docs else None,
        openapi_url="/openapi.json" if docs else None,
    )
    app.add_middleware(_ApiGuard, settings=settings)

    # _ApiGuard đã kiểm tra khóa; dependency này giữ lại để phòng thủ nhiều lớp.
    def require_api_key(key: Annotated[str | None, Header(alias=API_KEY_HEADER)] = None) -> None:
        if settings.allow_anonymous:
            return
        if not _key_matches(key, settings.api_key):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key.")

    @app.exception_handler(OllamaError)
    async def ollama_error_handler(_: Request, exc: OllamaError) -> JSONResponse:
        if isinstance(exc, OllamaTimeoutError):
            code, detail = status.HTTP_504_GATEWAY_TIMEOUT, "The model did not answer in time."
        elif isinstance(exc, OllamaUnavailableError):
            code, detail = status.HTTP_503_SERVICE_UNAVAILABLE, "The model runtime is unavailable."
        else:
            code, detail = status.HTTP_502_BAD_GATEWAY, "The model runtime returned an invalid response."
        logger.warning("ollama_error type=%s", type(exc).__name__)
        return JSONResponse(status_code=code, content={"detail": detail})

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready(request: Request) -> JSONResponse:
        warmup: asyncio.Task | None = getattr(request.app.state, "warmup", None)
        if warmup is not None:
            if not warmup.done():
                return JSONResponse(status_code=503, content={"status": "warming_up"})
            if not warmup.cancelled():
                _ = warmup.exception()

        try:
            models = await request.app.state.ollama.list_models()
        except OllamaError:
            return JSONResponse(status_code=503, content={"status": "ollama_unreachable"})
        present = {
            settings.embedding_model: settings.embedding_model in models,
            settings.llm_model: settings.llm_model in models,
        }
        ok = all(present.values())
        return JSONResponse(status_code=200 if ok else 503, content={"status": "ready" if ok else "models_missing", "models": present})

    @app.post("/v1/rank-pois", response_model=RankingResponse, dependencies=[Depends(require_api_key)])
    async def rank_pois(body: RankingRequest, request: Request) -> RankingResponse:
        if not request.app.state.embedding_ready.is_set():
            # Không gọi Ollama: request bị hủy giữa chừng sẽ làm Ollama bỏ lần nạp model đang chạy.
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=_LOADING_DETAIL)
        started = time.perf_counter()
        result = await request.app.state.ranking.rank(body)
        logger.info(
            "rank_pois candidates=%d tokens=%d latency_ms=%.0f",
            len(body.candidates),
            len(body.preference_tokens),
            (time.perf_counter() - started) * 1000,
        )
        return result

    @app.post("/v1/explain-itinerary", response_model=ExplanationResponse, dependencies=[Depends(require_api_key)])
    async def explain_itinerary(body: ExplanationRequest, request: Request) -> ExplanationResponse:
        warmup: asyncio.Task | None = request.app.state.warmup
        if warmup is not None and not warmup.done():
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=_LOADING_DETAIL)
        started = time.perf_counter()
        try:
            result = await request.app.state.explanation.explain(body)
        except ExplanationFailedError as exc:
            logger.warning("explain_itinerary invalid_output items=%d reason=%s", len(body.items), exc)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="The model output was invalid.",
            ) from exc
        logger.info(
            "explain_itinerary items=%d latency_ms=%.0f", len(body.items), (time.perf_counter() - started) * 1000
        )
        return result

    return app


def _build_default_app() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return create_app()


# Điểm vào cho uvicorn: `uvicorn app.main:app`. Tạo lười để import module trong test không cần biến môi trường.
def __getattr__(name: str) -> FastAPI:
    if name == "app":
        application = _build_default_app()
        globals()["app"] = application
        return application
    raise AttributeError(name)


__all__ = ["create_app", "API_KEY_HEADER", "MAX_BODY_BYTES"]
