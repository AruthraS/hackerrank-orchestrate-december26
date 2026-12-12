from typing import Literal

from pydantic import BaseModel, Field

from schemas.evidence import EvidenceReference


class OptimizationContext(BaseModel):

    # Request-specific contribution per outcome.
    # Excludes advertising spend.
    unit_contributions_usd: dict[str, float] = Field(
        default_factory=dict
    )

    # Ad-scope pairs whose capacity units have
    # been verified against the success event.
    verified_capacity_pairs: set[tuple[str, str]] = Field(
        default_factory=set
    )


class OptimizedAllocation(BaseModel):

    ad_id: str
    scope_id: str

    allocation_usd: float

    historical_outcome_per_dollar: float

    projected_outcomes: float

    projected_cost_per_outcome: float | None = None

    projected_net_value_usd: float | None = None

    evidence_refs: list[EvidenceReference] = Field(
        default_factory=list
    )


class OptimizationResult(BaseModel):

    case_id: str
    objective: str

    status: Literal[
        "optimal",
        "no_eligible_candidates",
        "insufficient_evidence",
        "solver_failed",
    ]

    budget_usd: float

    allocated_budget_usd: float = 0

    unallocated_budget_usd: float

    projected_outcomes: float = 0

    projected_cost_per_outcome: float | None = None

    projected_net_value_usd: float | None = None

    allocations: list[OptimizedAllocation] = Field(
        default_factory=list
    )

    excluded_candidates: list[dict] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    solver_message: str | None = None
