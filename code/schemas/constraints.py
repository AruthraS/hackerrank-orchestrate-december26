from datetime import date

from pydantic import BaseModel, Field

from schemas.evidence import (
    EvidenceReference,
    PerformanceEvidence,
)


class AdLimit(BaseModel):

    limit_id: str
    scope_id: str
    ad_id: str

    max_spend_usd: float | None = None
    remaining_capacity: int | None = None

    effective_on: date
    reported_on: date

    reason: str


class AllocationCandidate(BaseModel):

    ad_id: str
    scope_id: str

    eligible: bool

    scope_eligible: bool

    scope_spend_cap_usd: float | None = None
    ad_spend_cap_usd: float | None = None
    capacity_spend_cap_usd: float | None = None

    remaining_capacity: int | None = None

    max_allocation_usd: float = 0

    outcome_per_dollar: float | None = None

    applied_limit: AdLimit | None = None

    performance: PerformanceEvidence

    rejection_reasons: list[str] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    evidence_refs: list[EvidenceReference] = Field(
        default_factory=list
    )
