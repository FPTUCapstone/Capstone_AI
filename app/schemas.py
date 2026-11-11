"""Hợp đồng JSON giữa TripMate BE và service AI.

Tên trường dùng camelCase giống System.Text.Json (JsonSerializerDefaults.Web) bên BE:
- Ranking  <-> PoiRankingRequest / PoiRankingResult (TripMate.Application.Features.Scheduling.Personalization)
- Explain  <-> ItineraryExplanationInput / ItineraryExplanationResult (…Scheduling.Explanation)
"""

from __future__ import annotations

from decimal import Decimal
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AwareDatetime, BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints, field_validator
from pydantic.alias_generators import to_camel

MAX_RANKING_CANDIDATES = 200
MAX_ITINERARY_ITEMS = 50
MAX_EXPLANATION_LENGTH = 500  # ItineraryItem.FriendlyExplanationMaxLength
MAX_REASON_LENGTH = 200

# BE không giới hạn số sở thích/tag: quá giới hạn thì giữ phần đầu, không trả 422 (422 làm cả lô rơi về điểm gốc).
MAX_PREFERENCE_TOKENS = 50
MAX_TAG_NAMES = 50
MAX_BEHAVIOR_POIS_PER_SIDE = 50  # PoiRankingOrchestrator.MaxBehaviorPoisPerSide bên BE

# Độ dài từng chuỗi, rộng khoảng gấp đôi giới hạn domain bên BE; vượt thì 422.
MAX_POI_NAME_LENGTH = 400  # PointOfInterest.NameMaxLength = 200
MAX_CATEGORY_NAME_LENGTH = 200  # tên danh mục: 100
MAX_TAG_NAME_LENGTH = 120  # tên tag: 60
MAX_RECOMMENDATION_REASON_LENGTH = 1000  # ItineraryItem.RecommendationReasonMaxLength = 500
MAX_PREFERENCE_TOKEN_LENGTH = 1000  # InterestTagsJson nvarchar(1000): một sở thích dài nhất ~996 ký tự
MAX_TIME_ZONE_ID_LENGTH = 64


def _keep_first(limit: int) -> BeforeValidator:
    def clip(value: Any) -> Any:
        return value[:limit] if isinstance(value, list) else value

    return BeforeValidator(clip)


TagName = Annotated[str, StringConstraints(max_length=MAX_TAG_NAME_LENGTH)]
PreferenceToken = Annotated[str, StringConstraints(max_length=MAX_PREFERENCE_TOKEN_LENGTH)]
TagNames = Annotated[list[TagName], _keep_first(MAX_TAG_NAMES)]
PreferenceTokens = Annotated[list[PreferenceToken], _keep_first(MAX_PREFERENCE_TOKENS)]


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")


# ---------- Xếp hạng POI ----------


class RankingCandidate(ApiModel):
    poi_id: int
    name: str = Field(max_length=MAX_POI_NAME_LENGTH)
    category_name: str = Field(default="", max_length=MAX_CATEGORY_NAME_LENGTH)
    tag_names: TagNames = Field(default_factory=list)


class BehaviorPoi(RankingCandidate):
    # Trọng số BE đã tính (nguồn sự kiện x suy giảm theo thời gian, đã bù trừ thích/bỏ cho cùng POI): luôn dương.
    weight: float = Field(gt=0, allow_inf_nan=False)


BehaviorPois = Annotated[list[BehaviorPoi], _keep_first(MAX_BEHAVIOR_POIS_PER_SIDE)]


class RankingBehavior(ApiModel):
    liked: BehaviorPois = Field(default_factory=list)
    disliked: BehaviorPois = Field(default_factory=list)


class RankingRequest(ApiModel):
    preference_tokens: PreferenceTokens = Field(default_factory=list)
    candidates: list[RankingCandidate] = Field(max_length=MAX_RANKING_CANDIDATES)
    # Hồ sơ hành vi (UC-10 mục 6): POI du khách đã thích/bỏ, có thể nằm ngoài danh sách ứng viên. Thiếu = như trước.
    behavior: RankingBehavior | None = None


class RankedItem(ApiModel):
    poi_id: int
    ai_score: float = Field(ge=0.0, le=1.0)
    reason: str | None = None


class RankingResponse(ApiModel):
    ranked: list[RankedItem]


# ---------- Giải thích lịch trình ----------


class ExplanationItem(ApiModel):
    sequence_no: int
    poi_id: int | None = None
    poi_name: str | None = Field(default=None, max_length=MAX_POI_NAME_LENGTH)
    category_name: str | None = Field(default=None, max_length=MAX_CATEGORY_NAME_LENGTH)
    tag_names: TagNames = Field(default_factory=list)
    kind: Literal["visit", "rest"]
    is_mandatory: bool = False
    # BE gửi DateTimeOffset nên luôn có offset; giờ không múi giờ bị từ chối thay vì hiểu theo giờ máy chủ.
    planned_arrival_utc: AwareDatetime
    planned_departure_utc: AwareDatetime
    stay_duration_minutes: int = 0
    estimated_cost: Decimal | None = None
    travel_duration_to_next_minutes: int | None = None
    csp_recommendation_reason: str = Field(default="", max_length=MAX_RECOMMENDATION_REASON_LENGTH)


class ExplanationContext(ApiModel):
    preference_tokens: PreferenceTokens = Field(default_factory=list)
    start_at_utc: AwareDatetime
    time_zone_id: str = Field(default="Asia/Ho_Chi_Minh", max_length=MAX_TIME_ZONE_ID_LENGTH)
    total_duration_minutes: int = 0

    @field_validator("time_zone_id")
    @classmethod
    def _known_time_zone(cls, value: str) -> str:
        # Đoán sai múi giờ thì giờ trong lời giải thích lệch; 422 để BE dùng câu dự phòng.
        value = value.strip()
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
            raise ValueError("timeZoneId must be an IANA time zone such as Asia/Ho_Chi_Minh") from exc
        return value


class ExplanationRequest(ApiModel):
    items: list[ExplanationItem] = Field(min_length=1, max_length=MAX_ITINERARY_ITEMS)
    context: ExplanationContext
    # Ngôn ngữ của lời giải thích. BE hiện không gửi trường này nên mặc định là tiếng Việt (TM-217).
    language: Literal["vi", "en"] = "vi"


class ExplainedItem(ApiModel):
    sequence_no: int
    poi_id: int | None
    friendly_explanation: str


class ExplanationResponse(ApiModel):
    items: list[ExplainedItem]
