import math
from collections import defaultdict
from decimal import Decimal, ROUND_DOWN

import numpy as np

from scipy.optimize import linprog

from schemas.request import MarketingRequest
from schemas.constraints import AllocationCandidate

from schemas.optimization import (
    OptimizationContext,
    OptimizedAllocation,
    OptimizationResult,
)


class BudgetOptimizer:

    SUPPORTED_OBJECTIVES = {
        "cost_per_outcome",
        "max_confirmed_outcomes",
        "net_value",
    }

    @staticmethod
    def floor_money(value: float) -> float:

        value = max(0.0, value)

        return float(
            Decimal(str(value)).quantize(
                Decimal("0.01"),
                rounding=ROUND_DOWN,
            )
        )

    @staticmethod
    def resolve_unit_contribution(
        request: MarketingRequest,
        candidate: AllocationCandidate,
        context: OptimizationContext,
    ) -> float | None:

        # Explicit request-specific contribution
        # takes precedence over generic CSV fields.
        if candidate.ad_id in context.unit_contributions_usd:

            return context.unit_contributions_usd[
                candidate.ad_id
            ]

        if request.outcome_value_usd is None:
            return None

        if request.incentive_cost_usd is None:
            return None

        return (
            request.outcome_value_usd
            - request.incentive_cost_usd
        )

    def resolve_upper_bound(
        self,
        candidate: AllocationCandidate,
        context: OptimizationContext,
    ) -> tuple[float, str | None]:

        upper_bound = candidate.max_allocation_usd

        capacity = candidate.remaining_capacity

        if capacity is None:
            return upper_bound, None

        if capacity <= 0:
            return 0.0, "No remaining capacity."

        key = (
            candidate.ad_id,
            candidate.scope_id,
        )

        if key not in context.verified_capacity_pairs:

            return (
                0.0,
                "Positive capacity units are not verified.",
            )

        rate = candidate.outcome_per_dollar

        if rate is None or rate <= 0:

            return (
                0.0,
                "Cannot calculate capacity spending cap.",
            )

        capacity_spend_cap = capacity / rate

        return (
            min(upper_bound, capacity_spend_cap),
            None,
        )

    @staticmethod
    def build_constraint_matrix(
        request: MarketingRequest,
        candidates: list[AllocationCandidate],
    ):

        n = len(candidates)

        # Global budget constraint.
        rows = [np.ones(n)]
        limits = [request.budget_usd]

        scope_indices = defaultdict(list)
        scope_caps = {}

        for i, candidate in enumerate(candidates):

            scope_id = candidate.scope_id

            scope_indices[scope_id].append(i)

            cap = candidate.scope_spend_cap_usd

            if cap is not None:

                if scope_id in scope_caps:

                    scope_caps[scope_id] = min(
                        scope_caps[scope_id],
                        cap,
                    )

                else:
                    scope_caps[scope_id] = cap

        # Shared spending cap per scope.
        for scope_id, indices in scope_indices.items():

            if scope_id not in scope_caps:
                continue

            row = np.zeros(n)

            for i in indices:
                row[i] = 1

            rows.append(row)
            limits.append(scope_caps[scope_id])

        return (
            np.asarray(rows, dtype=float),
            np.asarray(limits, dtype=float),
        )

    @staticmethod
    def validate_solution(
        allocations: list[float],
        upper_bounds: list[float],
        matrix: np.ndarray,
        limits: np.ndarray,
    ) -> None:

        tolerance = 1e-7

        x = np.asarray(allocations, dtype=float)

        if not np.all(np.isfinite(x)):
            raise ValueError("Non-finite allocation.")

        if np.any(x < -tolerance):
            raise ValueError("Negative allocation.")

        if np.any(
            x > np.asarray(upper_bounds) + tolerance
        ):
            raise ValueError(
                "Individual spending cap violated."
            )

        if np.any(matrix @ x > limits + tolerance):
            raise ValueError(
                "Budget or shared scope cap violated."
            )

    def optimize(
        self,
        request: MarketingRequest,
        candidates: list[AllocationCandidate],
        context: OptimizationContext | None = None,
    ) -> OptimizationResult:

        context = context or OptimizationContext()

        if request.objective not in self.SUPPORTED_OBJECTIVES:

            raise ValueError(
                f"Unsupported objective: {request.objective}"
            )

        result = OptimizationResult(
            case_id=request.case_id,
            objective=request.objective,
            status="no_eligible_candidates",
            budget_usd=request.budget_usd,
            unallocated_budget_usd=request.budget_usd,
        )

        active = []
        upper_bounds = []
        coefficients = []
        contributions = []

        seen = set()
        insufficient_evidence = False

        for candidate in candidates:

            key = (
                candidate.ad_id,
                candidate.scope_id,
            )

            if key in seen:
                raise ValueError(
                    f"Duplicate candidate: {key}"
                )

            seen.add(key)

            reasons = list(
                candidate.rejection_reasons
            )

            rate = candidate.outcome_per_dollar

            contribution = None
            upper_bound = 0.0
            coefficient = 0.0

            if not candidate.eligible:

                if not reasons:
                    reasons.append("Candidate is ineligible.")

            elif (
                rate is None
                or not math.isfinite(rate)
                or rate <= 0
            ):

                reasons.append(
                    "Invalid historical outcome rate."
                )

            else:

                upper_bound, warning = (
                    self.resolve_upper_bound(
                        candidate,
                        context,
                    )
                )

                if warning is not None:
                    reasons.append(warning)
                    insufficient_evidence = True

                if (
                    not math.isfinite(upper_bound)
                    or upper_bound <= 0
                ):

                    reasons.append(
                        "No positive supported spending."
                    )

                if request.objective == "net_value":

                    contribution = (
                        self.resolve_unit_contribution(
                            request,
                            candidate,
                            context,
                        )
                    )

                    if (
                        contribution is None
                        or not math.isfinite(contribution)
                    ):

                        reasons.append(
                            "Missing verified unit contribution."
                        )

                        insufficient_evidence = True

                    else:

                        coefficient = (
                            rate * contribution - 1
                        )

                        if coefficient <= 0:

                            reasons.append(
                                "No positive projected net value."
                            )

                else:

                    coefficient = rate

            if reasons:

                result.excluded_candidates.append({
                    "ad_id": candidate.ad_id,
                    "scope_id": candidate.scope_id,
                    "reasons": reasons,
                })

                continue

            active.append(candidate)
            upper_bounds.append(upper_bound)
            coefficients.append(coefficient)
            contributions.append(contribution)

        if not active:

            if insufficient_evidence:
                result.status = "insufficient_evidence"

            return result

        matrix, limits = self.build_constraint_matrix(
            request,
            active,
        )

        # linprog minimizes, so negate the
        # coefficients to maximize the objective.
        solution = linprog(
            c=-np.asarray(coefficients),
            A_ub=matrix,
            b_ub=limits,
            bounds=[
                (0, cap)
                for cap in upper_bounds
            ],
            method="highs",
        )

        result.solver_message = str(solution.message)

        if not solution.success:

            result.status = "solver_failed"

            return result

        # Round down to cents to avoid exceeding caps.
        amounts = [
            self.floor_money(float(value))
            for value in solution.x
        ]

        self.validate_solution(
            amounts,
            upper_bounds,
            matrix,
            limits,
        )

        total_net_value = 0.0

        for i, candidate in enumerate(active):

            amount = amounts[i]

            if amount <= 0:
                continue

            rate = candidate.outcome_per_dollar

            projected_outcomes = amount * rate

            projected_cpa = (
                amount / projected_outcomes
                if projected_outcomes > 0
                else None
            )

            contribution = contributions[i]

            net_value = None

            if contribution is not None:

                net_value = (
                    projected_outcomes * contribution
                    - amount
                )

                total_net_value += net_value

            allocation = OptimizedAllocation(
                ad_id=candidate.ad_id,
                scope_id=candidate.scope_id,
                allocation_usd=amount,
                historical_outcome_per_dollar=rate,
                projected_outcomes=projected_outcomes,
                projected_cost_per_outcome=projected_cpa,
                projected_net_value_usd=net_value,
                evidence_refs=candidate.evidence_refs,
            )

            result.allocations.append(allocation)

        result.allocated_budget_usd = round(
            sum(
                item.allocation_usd
                for item in result.allocations
            ),
            2,
        )

        result.unallocated_budget_usd = round(
            request.budget_usd
            - result.allocated_budget_usd,
            2,
        )

        result.projected_outcomes = sum(
            item.projected_outcomes
            for item in result.allocations
        )

        if result.projected_outcomes > 0:

            result.projected_cost_per_outcome = (
                result.allocated_budget_usd
                / result.projected_outcomes
            )

        if request.objective == "net_value":

            result.projected_net_value_usd = (
                total_net_value
            )

        result.status = "optimal"

        result.warnings.append(
            "Projected outcomes assume historical "
            "outcome rates remain constant."
        )

        if request.objective == "cost_per_outcome":

            result.warnings.append(
                "CPA baseline maximizes projected "
                "outcomes within supported spending."
            )

        if insufficient_evidence:

            result.warnings.append(
                "Some candidates were excluded because "
                "required evidence was unavailable."
            )

        return result


budget_optimizer = BudgetOptimizer()
