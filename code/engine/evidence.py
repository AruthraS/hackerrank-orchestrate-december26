from collections import defaultdict

from data.repository import repository
from engine.metrics import (
    MetricCalculator,
    MetricResult,
    SecondaryMetricResult,
)
from schemas.request import MarketingRequest
from schemas.evidence import (
    DeliveryEvidence,
    PerformanceEvidence,
    EvidenceReference,
)


class EvidenceEngine:

    def __init__(self, repo=repository):
        self.repo = repo
        self.calc = MetricCalculator()

    def extract_delivery(
        self,
        request: MarketingRequest,
        delivery: dict,
    ) -> DeliveryEvidence:

        delivery_id = delivery["delivery_id"]
        cutoff = request.as_of.isoformat()

        outcomes = self.repo.get_outcomes(
            delivery_id,
            cutoff,
        )

        secondary_reports = (
            self.repo.get_secondary_reports(
                delivery_id,
                cutoff,
            )
        )

        outcome = next(
            (
                report
                for report in outcomes
                if report["event"] == request.success_event
                and report["stage"] == "outcome"
            ),
            None,
        )

        secondary = next(
            (
                report
                for report in secondary_reports
                if report["metric"]
                == request.secondary_metric
            ),
            None,
        )

        refs = [
            EvidenceReference(
                source_id=delivery_id,
                detail=(
                    f"Spend: ${delivery['spend_usd']}, "
                    f"impressions: {delivery['impressions']}, "
                    f"clicks: {delivery['clicks']}"
                ),
            )
        ]

        outcome_count = None
        outcome_definition = None
        outcome_settles_on = None
        outcome_status = "unavailable"

        if outcome is not None:

            outcome_count = outcome["count"]
            outcome_definition = outcome.get(
                "measurement_definition"
            )
            outcome_settles_on = outcome.get(
                "settles_on"
            )

            if outcome_count is not None:
                outcome_status = "confirmed"

            elif outcome_settles_on is not None:
                outcome_status = "pending"

            refs.append(
                EvidenceReference(
                    source_id=outcome["report_id"],
                    detail=(
                        f"{request.success_event}: "
                        f"{outcome_count}, "
                        f"status: {outcome_status}"
                    ),
                )
            )

        secondary_result = self.calc.evaluate_secondary(
            name=request.secondary_metric,
            report=secondary,
            comparison=request.secondary_operator,
            limit=request.secondary_limit_pct,
        )

        if secondary is not None:

            refs.append(
                EvidenceReference(
                    source_id=secondary["report_id"],
                    detail=(
                        f"{request.secondary_metric}: "
                        f"{secondary['numerator']}/"
                        f"{secondary['denominator']}, "
                        f"status: {secondary_result.status}, "
                        f"window_days: {secondary['window_days']}, "
                        f"reported_on: {secondary['reported_on']}, "
                        f"settles_on: {secondary.get('settles_on')}"
                    ),
                )
            )

        return DeliveryEvidence(
            delivery_id=delivery_id,
            ad_id=delivery["ad_id"],
            scope_id=delivery["scope_id"],
            delivery_date=delivery["delivery_date"],
            spend_usd=delivery["spend_usd"],
            impressions=delivery["impressions"],
            clicks=delivery["clicks"],
            outcome_count=outcome_count,
            outcome_status=outcome_status,
            outcome_definition=outcome_definition,
            outcome_settles_on=outcome_settles_on,
            secondary_numerator=(
                secondary["numerator"]
                if secondary is not None else None
            ),
            secondary_denominator=(
                secondary["denominator"]
                if secondary is not None else None
            ),
            secondary_window_days=(
                secondary["window_days"]
                if secondary is not None else None
            ),
            secondary_settles_on=(
                secondary.get("settles_on")
                if secondary is not None else None
            ),
            secondary=secondary_result,
            evidence_refs=refs,
        )

    def calculate_primary(
        self,
        request: MarketingRequest,
        spend: float,
        outcomes: int | None,
        status: str,
    ) -> MetricResult:

        value = None
        unit = "USD"

        if request.objective == "cost_per_outcome":

            value = self.calc.cost_per_outcome(
                spend,
                outcomes,
            )

            unit = "USD/outcome"

        elif request.objective == "net_value":

            value = self.calc.net_value(
                spend=spend,
                outcomes=outcomes,
                outcome_value=request.outcome_value_usd,
                incentive_cost=request.incentive_cost_usd,
            )

        elif request.objective == "max_confirmed_outcomes":

            value = outcomes
            unit = "count"

        else:
            raise ValueError(
                f"Unsupported objective: {request.objective}"
            )

        if value is None and status == "confirmed":
            status = "unavailable"

        return MetricResult(
            name=request.objective,
            value=value,
            unit=unit,
            status=status,
        )

    def aggregate_secondary(
        self,
        request: MarketingRequest,
        deliveries: list[DeliveryEvidence],
    ) -> SecondaryMetricResult:

        confirmed = [
            d for d in deliveries
            if d.secondary.status == "confirmed"
        ]

        windows = {
            d.secondary_window_days
            for d in confirmed
        }

        value = None

        if not confirmed:

            status = (
                "pending"
                if any(
                    d.secondary.status == "pending"
                    for d in deliveries
                )
                else "unavailable"
            )

        elif len(windows) != 1 or None in windows:

            status = "unavailable"

        else:

            numerator = sum(
                d.secondary_numerator
                for d in confirmed
            )

            denominator = sum(
                d.secondary_denominator
                for d in confirmed
            )

            value = self.calc.secondary_rate(
                numerator,
                denominator,
            )

            if value is None:
                status = "unavailable"

            elif len(confirmed) != len(deliveries):
                status = "partial_window"

            else:
                status = "confirmed"

        return SecondaryMetricResult(
            name=request.secondary_metric,
            value=value,
            unit="percent",
            status=status,
            operator=request.secondary_operator,
            limit=request.secondary_limit_pct,
            meets_limit=(
                self.calc.check_limit(
                    value,
                    request.secondary_operator,
                    request.secondary_limit_pct,
                )
                if status == "confirmed"
                else None
            ),
        )

    def aggregate_group(
        self,
        request: MarketingRequest,
        deliveries: list[DeliveryEvidence],
    ) -> PerformanceEvidence:

        if not deliveries:
            raise ValueError("Empty delivery group")

        keys = {
            (d.ad_id, d.scope_id)
            for d in deliveries
        }

        if len(keys) != 1:
            raise ValueError(
                "Cannot aggregate different ads or scopes"
            )

        ad_id, scope_id = next(iter(keys))

        confirmed = [
            d for d in deliveries
            if d.outcome_status == "confirmed"
        ]

        pending = [
            d for d in deliveries
            if d.outcome_status == "pending"
        ]

        unavailable = [
            d for d in deliveries
            if d.outcome_status == "unavailable"
        ]

        total_spend = sum(
            d.spend_usd for d in deliveries
        )

        confirmed_spend = sum(
            d.spend_usd for d in confirmed
        )

        impressions = sum(
            d.impressions for d in deliveries
        )

        clicks = sum(
            d.clicks for d in deliveries
        )

        definitions = {
            d.outcome_definition
            for d in confirmed
        }

        warnings = []

        compatible = (
            len(confirmed) <= 1
            or (
                len(definitions) == 1
                and None not in definitions
            )
        )

        if not compatible:

            outcomes = None
            status = "unavailable"

            warnings.append(
                "Outcome measurement definitions "
                "are incompatible or missing."
            )

        elif not confirmed:

            outcomes = None

            status = (
                "pending"
                if pending else "unavailable"
            )

        else:

            outcomes = sum(
                d.outcome_count for d in confirmed
            )

            status = (
                "confirmed"
                if len(confirmed) == len(deliveries)
                else "partial_window"
            )

        primary = self.calculate_primary(
            request,
            confirmed_spend,
            outcomes,
            status,
        )

        secondary = self.aggregate_secondary(
            request,
            deliveries,
        )

        if pending:
            warnings.append(
                "Pending outcomes excluded from "
                "confirmed performance calculations."
            )

        if secondary.status != "confirmed":
            warnings.append(
                "Secondary constraint cannot be "
                "fully verified."
            )

        if (
            request.objective == "net_value"
            and primary.value is None
        ):
            warnings.append(
                "Net-value calculation requires "
                "verified contribution terms."
            )

        refs = [
            ref
            for delivery in deliveries
            for ref in delivery.evidence_refs
        ]

        return PerformanceEvidence(
            ad_id=ad_id,
            scope_id=scope_id,
            delivery_ids=[
                d.delivery_id for d in deliveries
            ],
            total_spend_usd=total_spend,
            confirmed_spend_usd=confirmed_spend,
            total_impressions=impressions,
            total_clicks=clicks,
            confirmed_outcomes=outcomes,
            confirmed_deliveries=len(confirmed),
            pending_deliveries=len(pending),
            unavailable_deliveries=len(unavailable),
            primary=primary,
            secondary=secondary,
            ctr=self.calc.ctr(clicks, impressions),
            cpc=self.calc.cpc(total_spend, clicks),
            cpm=self.calc.cpm(
                total_spend,
                impressions,
            ),
            evidence_refs=refs,
            warnings=warnings,
        )

    def analyze(
        self,
        request: MarketingRequest,
    ) -> list[PerformanceEvidence]:

        deliveries = self.repo.get_deliveries(
            request.case_id,
            request.as_of.isoformat(),
        )

        groups = defaultdict(list)

        for delivery in deliveries:

            if delivery.get("ad_source") != "campaign":
                continue

            evidence = self.extract_delivery(
                request,
                delivery,
            )

            key = (
                evidence.ad_id,
                evidence.scope_id,
            )

            groups[key].append(evidence)

        return [
            self.aggregate_group(request, group)
            for group in groups.values()
        ]


evidence_engine = EvidenceEngine()
