"""FastAPI: /health, /ready, /v1/rank-pois, /v1/explain-itinerary."""
from __future__ import annotations

import hmac
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from .config import Settings
from .explanation import Explainer, ExplanationError
from .ollama_client import LlmClient, OllamaClient, OllamaError, OllamaTimeout, OllamaUnavailable
from .ranking import Ranker
from .schemas import (
    ExplainItineraryRequest,
    ExplainItineraryResponse,
    RankPoisRequest,
    RankPoisResponse,
)


def _has_model(installed: set[str], wanted: str) -> bool:
    return wanted in installed or (":" not in wanted and f"{wanted}:latest" in installed)


def create_app(settings: Settings | None = None, client: LlmClient | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    llm: LlmClient = client or OllamaClient(settings)
    ranker, explainer = Ranker(llm, settings), Explainer(llm, settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await llm.aclose()

    app = FastAPI(title="TripMate AI", version="0.1.0", lifespan=lifespan)

    def require_key(x_tripmate_ai_key: str | None = Header(default=None)) -> None:
        if not settings.api_key or not x_tripmate_ai_key or not hmac.compare_digest(
            x_tripmate_ai_key, settings.api_key
        ):
            raise HTTPException(status_code=401, detail="Invalid or missing X-TripMate-Ai-Key")

    @app.exception_handler(OllamaTimeout)
    async def _timeout(_: Request, exc: OllamaTimeout):
        return JSONResponse({"detail": str(exc)}, status_code=504)

    @app.exception_handler(OllamaUnavailable)
    async def _unavailable(_: Request, exc: OllamaUnavailable):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.exception_handler(OllamaError)
    async def _ollama(_: Request, exc: OllamaError):
        return JSONResponse({"detail": str(exc)}, status_code=502)

    @app.exception_handler(ExplanationError)
    async def _explanation(_: Request, exc: ExplanationError):
        return JSONResponse({"detail": str(exc)}, status_code=502)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        installed = await llm.list_models()
        missing = [
            m for m in (settings.embedding_model, settings.llm_model) if not _has_model(installed, m)
        ]
        if missing:
            return JSONResponse({"status": "not_ready", "missingModels": missing}, status_code=503)
        return {"status": "ready"}

    @app.post("/v1/rank-pois", response_model=RankPoisResponse, dependencies=[Depends(require_key)])
    async def rank_pois(body: RankPoisRequest) -> RankPoisResponse:
        return await ranker.rank(body)

    @app.post(
        "/v1/explain-itinerary",
        response_model=ExplainItineraryResponse,
        dependencies=[Depends(require_key)],
    )
    async def explain_itinerary(body: ExplainItineraryRequest) -> ExplainItineraryResponse:
        return await explainer.explain(body)

    return app


app = create_app()
