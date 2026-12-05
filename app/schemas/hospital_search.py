"""Typed requests, clarification state and grounded synthetic search results."""

from datetime import date, datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Language = Literal["en", "ar"]
Entity = Literal["speciality", "provider", "plan", "network", "city", "area", "region", "hospital"]
PendingField = Entity | Literal["location", "coordinates", "radius", "top_k", "coverage service", "constraint", "ranking_mode", "origin"]
RankingMode = Literal["nearest", "semantic", "balanced"]
CoverageService = Literal["inpatient", "outpatient", "emergency"]


class SearchModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Coordinates(SearchModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


class GeographicReference(SearchModel):
    source_id: str
    name: str
    coordinates: Coordinates
    precision: str
    source_url: str
    boundary: dict | None = None
    status: str


class DeviceLocation(SearchModel):
    coordinates: Coordinates
    accuracy_m: float = Field(gt=0, le=10000)
    acquired_at: datetime
    permission: Literal[True]

    def is_current(self, now=None):
        now = now or datetime.now(timezone.utc)
        return (self.acquired_at.utcoffset() is not None
                and timedelta(0) <= now - self.acquired_at <= timedelta(minutes=10))


class SearchOptions(SearchModel):
    coordinates: Coordinates | None = None
    radius_km: float | None = Field(default=None, gt=0, le=1000)
    top_k: int | None = Field(default=None, ge=1, le=100)
    ranking_mode: RankingMode | None = None
    language: Language | None = None
    relevance_weight: float = Field(default=0.7, ge=0, le=1)
    proximity_scale_km: float = Field(default=10, gt=0, le=1000)
    as_of: date | None = None
    sql_only: bool = False


class ConversationState(SearchModel):
    selections: dict[Entity, str] = Field(default_factory=dict)
    pending: list[PendingField] = Field(default_factory=list)
    semantic_query: str | None = Field(default=None, max_length=4000)
    coordinates: Coordinates | None = None
    radius_km: float | None = Field(default=None, gt=0, le=1000)
    coverage_service: CoverageService | None = None
    no_preauthorization: bool = False
    ranking_mode: RankingMode = "semantic"
    top_k: int = Field(default=5, ge=1, le=100)
    objective: Literal["hospital_search"] | None = None
    insurance_interest: Literal["Daman"] | None = None
    insurance_required: bool = False
    stage: Literal["context", "collecting", "ready", "results"] = "context"
    next_question: str | None = None
    services: list[str] = Field(default_factory=list)
    geographic_reference: GeographicReference | None = None
    boundary_reference: GeographicReference | None = None
    location_is_hard: bool = False
    distance_origin: Literal["catalogue", "device", "explicit"] | None = None
    device_accuracy_m: float | None = None


class Clarification(SearchModel):
    field: str
    reason: Literal["missing", "ambiguous", "unknown", "invalid", "conflicting", "confirmation_required", "low_confidence"]
    question: str
    options: list[str] = Field(default_factory=list)


class QueryUnderstanding(SearchModel):
    original_query: str
    normalized_query: str | None = None
    language: Language
    intent: Literal["hospital_search", "nearest_hospital", "emergency_guidance", "unsupported"]
    extracted: dict[Entity, list[str]] = Field(default_factory=dict)
    resolved: dict[Entity, str] = Field(default_factory=dict)
    symptoms_or_services: list[str] = Field(default_factory=list)
    navigation_speciality: str | None = None
    emergency_intent: bool = False
    coordinates: Coordinates | None = None
    requested_result_count: int = 5
    maximum_distance_km: float | None = None
    coverage_service: CoverageService | None = None
    no_preauthorization: bool = False
    clarifications: list[Clarification] = Field(default_factory=list)


class CoverageEvidence(SearchModel):
    provider: str
    plan: str
    network: str | None
    status: Literal["accepted", "conditional"]
    preauthorization_required: bool | None
    coverage_notes: str | None
    exclusions: str | None
    effective_from: date | None
    effective_until: date | None
    inpatient_covered: bool | None
    outpatient_covered: bool | None
    emergency_covered: bool | None
    verification_status: str
    conditions: list[str] = Field(default_factory=list)


class HospitalResult(SearchModel):
    hospital_id: int
    hospital_name: str
    hospital_name_ar: str | None
    address: str | None
    city: str
    area: str
    matching_speciality: str | None
    coverage: CoverageEvidence | None
    straight_line_distance_km: float | None
    cosine_similarity: float | None = None
    relevance_score: float | None = None
    proximity_score: float | None = None
    ranking_score: float | None = None
    ranking_explanation: str
    best_chunk_index: int | None = None
    embedding_model: str | None = None
    model_revision: str | None = None
    source_name: str
    source_url: str
    verification_status: str


RecommendationStatus = Literal["results", "clarification", "no_results", "emergency", "unsupported"]


class RecommendationResponse(SearchModel):
    status: RecommendationStatus
    understanding: QueryUnderstanding
    state: ConversationState
    recommendations: list[HospitalResult] = Field(default_factory=list)
    conditional_coverage: list[HospitalResult] = Field(default_factory=list)
    eligible_hospital_count: int = 0
    conditional_match_count: int = 0
    message: str
    warnings: list[str] = Field(default_factory=list)
    synthetic: Literal[True] = True
    production_recommendation_eligible: Literal[False] = False


