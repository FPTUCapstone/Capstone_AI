"""Hợp đồng JSON với BE (camelCase), khớp PoiRankingContracts và ItineraryExplanationItem bên C#."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class CamelModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


# ---- /v1/rank-pois -------------------------------------------------------

class PoiCandidate(CamelModel):
    poi_id: int
    name: str
    category_name: str | None = None
    tag_names: list[str] = Field(default_factory=list)


class RankPoisRequest(CamelModel):
    preference_tokens: list[str] = Field(default_factory=list)
    # Giới hạn cứng 200; BE thực tế gửi <= 60.
    candidates: list[PoiCandidate] = Field(max_length=200)


class RankedPoi(CamelModel):
    poi_id: int
    ai_score: float = Field(ge=0.0, le=1.0)
    reason: str | None = None


class RankPoisResponse(CamelModel):
    ranked: list[RankedPoi]


# ---- /v1/explain-itinerary ----------------------------------------------

class ItineraryItem(CamelModel):
    sequence_no: int
    poi_id: int | None = None
    poi_name: str
    category_name: str | None = None
    tag_names: list[str] = Field(default_factory=list)
    kind: Literal["visit", "rest"] = "visit"
    is_mandatory: bool = False
    planned_arrival_utc: datetime
    planned_departure_utc: datetime
    stay_duration_minutes: int = 0
    estimated_cost: float | None = None
    travel_duration_to_next_minutes: int | None = None
    csp_recommendation_reason: str | None = None


class ItineraryContext(CamelModel):
    preference_tokens: list[str] = Field(default_factory=list)
    start_at_utc: datetime | None = None
    time_zone_id: str = "Asia/Ho_Chi_Minh"
    total_duration_minutes: int | None = None


class ExplainItineraryRequest(CamelModel):
    items: list[ItineraryItem] = Field(min_length=1, max_length=100)
    context: ItineraryContext = Field(default_factory=ItineraryContext)


class ExplainedItem(CamelModel):
    sequence_no: int
    poi_id: int | None = None
    friendly_explanation: str


class ExplainItineraryResponse(CamelModel):
    items: list[ExplainedItem]
