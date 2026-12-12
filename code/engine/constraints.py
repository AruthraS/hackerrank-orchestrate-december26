from datetime import date

from data.repository import repository

from schemas.request import MarketingRequest
from schemas.evidence import (
    PerformanceEvidence,
    EvidenceReference,
)
from schemas.constraints import (
    AdLimit,
    AllocationCandidate,
)

from engine.evidence import evidence_engine


class ConstraintEngine:

    def __init__(
        self,
        repo=repository,
        evidence=evidence_engine,
    ):
        self.repo = repo
        self.evidence = evidence

    @staticmethod
    def resolve_limits(
        records: list[dict],
        as_of: date | str,
    ) -> dict[tuple[str, str], AdLimit]:

        if isinstance(as_of, str):
            as_of = date.fromisoformat(as_of)

        resolved = {}

        for record in records:

            limit = AdLimit.model_validate(record)

            if limit.reported_on > as_of:
                continue

            if limit.effective_on > as_of:
                continue

            key = (
                limit.scope_id,
                limit.ad_id,
            )

            current = resolved.get(key)

            if current is None:
                resolved[key] = limit
                continue

            new_version = (
                limit.effective_on,
                limit.reported_on,
            )

            current_version = (
                current.effective_on,
                current.reported_on,
            )

            if new_version > current_version:
                resolved[key] = limit

            elif new_version == current_version:

                if (
                    limit.max_spend_usd
                    != current.max_spend_usd
                    or limit.remaining_capacity
                    != current.remaining_capacity
                ):
                    raise ValueError(
                        f"Conflicting approvals for {key}"
                    )

        return resolved

    @staticmethod
    def calculate_outcome_rate(
        performance: PerformanceEvidence,
    ) -> float | None:

        if performance.primary.status != "confirmed":
            return None

        if performance.confirmed_outcomes is None:
            return None

        if performance.confirmed_spend_usd <= 0:
            return None

        return (
            performance.confirmed_outcomes
            / performance.confirmed_spend_usd
        )

    def evaluate_candidate(
        self,
        request: MarketingRequest,
        performance: PerformanceEvidence,
        scope: dict,
        limit: AdLimit | None = None,
    ) -> AllocationCandidate:

        if scope["scope_id"] != performance.scope_id:
            raise ValueError("Scope mismatch")

        if scope.get("case_id") != request.case_id:
            raise ValueError("Case mismatch")

        if limit is not None and (
            limit.scope_id != performance.scope_id
            or limit.ad_id != performance.ad_id
        ):
            raise ValueError("Ad limit mismatch")

        rejection_reasons = []
        warnings = list(performance.warnings)
        refs = list(performance.evidence_refs)

        scope_eligible = scope.get("eligible") == 1

        scope_cap = scope.get("max_spend_usd")

        ad_cap = (
            limit.max_spend_usd
            if limit is not None
            else None
        )

        remaining_capacity = (
            limit.remaining_capacity
            if limit is not None
            else None
        )

        capacity_cap = None

        outcome_rate = self.calculate_outcome_rate(
            performance
        )

        # 1. Scope eligibility

        if not scope_eligible:
            rejection_reasons.append(
                "Scope is not eligible for allocation."
            )

        # 2. Primary performance evidence

        if performance.primary.status != "confirmed":
            rejection_reasons.append(
                "Primary performance evidence "
                "is not fully confirmed."
            )

        if performance.primary.value is None:
            rejection_reasons.append(
                "Primary metric is unavailable."
            )

        if outcome_rate is None or outcome_rate <= 0:
            rejection_reasons.append(
                "No supported positive outcome rate."
            )

        # 3. Secondary constraint

        if performance.secondary.status != "confirmed":
            rejection_reasons.append(
                "Secondary constraint is not confirmed."
            )

        elif performance.secondary.meets_limit is not True:
            rejection_reasons.append(
                "Secondary constraint is not satisfied."
            )

        # 4. Spending limits

        caps = [request.budget_usd]

        if scope_cap is not None:

            caps.append(scope_cap)

            if scope_cap <= 0:
                rejection_reasons.append(
                    "Scope has no spending approval."
                )

        if ad_cap is not None:

            caps.append(ad_cap)

            if ad_cap <= 0:
                rejection_reasons.append(
                    "Ad has no current spending approval."
                )

        # 5. Remaining capacity

        if remaining_capacity is not None:

            if remaining_capacity <= 0:

                capacity_cap = 0
                caps.append(0)

                rejection_reasons.append(
                    "No remaining fulfillment capacity."
                )

            else:

                # Preserve positive capacity for later
                # request-specific unit validation.
                warnings.append(
                    "Positive capacity limit requires "
                    "verification of capacity units "
                    "before outcome-based projection."
                )

        # 6. Preserve source evidence

        refs.append(
            EvidenceReference(
                source_id=scope["scope_id"],
                detail=(
                    f"Eligible: {scope_eligible}, "
                    f"scope spending cap: {scope_cap}"
                ),
            )
        )

        if limit is not None:

            refs.append(
                EvidenceReference(
                    source_id=limit.limit_id,
                    detail=(
                        f"Ad spending cap: {ad_cap}, "
                        f"remaining capacity: "
                        f"{remaining_capacity}, "
                        f"effective_on: {limit.effective_on}, "
                        f"reported_on: {limit.reported_on}, "
                        f"reason: {limit.reason}"
                    ),
                )
            )

        # 7. Final candidate status

        eligible = not rejection_reasons

        max_allocation = (
            max(0.0, min(caps))
            if eligible
            else 0.0
        )

        return AllocationCandidate(
            ad_id=performance.ad_id,
            scope_id=performance.scope_id,
            eligible=eligible,
            scope_eligible=scope_eligible,
            scope_spend_cap_usd=scope_cap,
            ad_spend_cap_usd=ad_cap,
            capacity_spend_cap_usd=capacity_cap,
            remaining_capacity=remaining_capacity,
            max_allocation_usd=max_allocation,
            outcome_per_dollar=outcome_rate,
            applied_limit=limit,
            performance=performance,
            rejection_reasons=rejection_reasons,
            warnings=warnings,
            evidence_refs=refs,
        )

    def analyze(
        self,
        request: MarketingRequest,
        performances: list[PerformanceEvidence] | None = None,
    ) -> list[AllocationCandidate]:

        cutoff = request.as_of.isoformat()

        scopes = {
            scope["scope_id"]: scope
            for scope in self.repo.get_scopes(
                request.case_id
            )
        }

        raw_limits = self.repo.get_ad_limits(
            request.case_id,
            cutoff,
        )

        limits = self.resolve_limits(
            raw_limits,
            request.as_of,
        )

        if performances is None:
            performances = self.evidence.analyze(request)

        candidates = []

        for performance in performances:

            scope = scopes.get(performance.scope_id)

            if scope is None:
                raise ValueError(
                    f"Unknown scope: {performance.scope_id}"
                )

            key = (
                performance.scope_id,
                performance.ad_id,
            )

            candidate = self.evaluate_candidate(
                request=request,
                performance=performance,
                scope=scope,
                limit=limits.get(key),
            )

            candidates.append(candidate)

        return candidates


constraint_engine = ConstraintEngine()
