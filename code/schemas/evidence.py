from datetime import date

from pydantic import BaseModel, Field

from engine.metrics import (
    MetricResult,
    SecondaryMetricResult,
    MetricStatus,
)


class EvidenceReference(BaseModel):
    source_id: str
    detail: str


class DeliveryEvidence(BaseModel):
    delivery_id: str
    ad_id: str
    scope_id: str
    delivery_date: date

    spend_usd: float
    impressions: int
    clicks: int

    outcome_count: int | None = None
    outcome_status: MetricStatus
    outcome_definition: str | None = None
    outcome_settles_on: date | None = None

    secondary_numerator: int | None = None
    secondary_denominator: int | None = None
    secondary_window_days: int | None = None
    secondary_settles_on: date | None = None

    secondary: SecondaryMetricResult

    evidence_refs: list[EvidenceReference] = Field(
        default_factory=list
    )


class PerformanceEvidence(BaseModel):
    ad_id: str
    scope_id: str

    delivery_ids: list[str]

    total_spend_usd: float
    confirmed_spend_usd: float

    total_impressions: int
    total_clicks: int

    confirmed_outcomes: int | None = None

    confirmed_deliveries: int
    pending_deliveries: int
    unavailable_deliveries: int

    primary: MetricResult
    secondary: SecondaryMetricResult

    ctr: float | None = None
    cpc: float | None = None
    cpm: float | None = None

    evidence_refs: list[EvidenceReference] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )
