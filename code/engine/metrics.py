
import operator
from typing import Literal

from pydantic import BaseModel


MetricStatus = Literal[
    "confirmed",
    "pending",
    "unavailable",
    "partial_window",
    "projected",
]


class MetricResult(BaseModel):
    name: str
    value: float | None
    unit: str
    status: MetricStatus


class SecondaryMetricResult(MetricResult):
    operator: str
    limit: float
    meets_limit: bool | None


class MetricCalculator:

    OPERATORS = {
        "<=": operator.le,
        ">=": operator.ge,
        "<": operator.lt,
        ">": operator.gt,
        "=": operator.eq,
        "==": operator.eq,
    }

    @staticmethod
    def safe_divide(
        numerator: float | None,
        denominator: float | None,
    ) -> float | None:

        if numerator is None:
            return None

        if denominator is None or denominator == 0:
            return None

        return numerator / denominator

    @classmethod
    def ctr(cls, clicks, impressions):
        value = cls.safe_divide(clicks, impressions)
        return value * 100 if value is not None else None

    @classmethod
    def cpc(cls, spend, clicks):
        return cls.safe_divide(spend, clicks)

    @classmethod
    def cpm(cls, spend, impressions):
        value = cls.safe_divide(spend, impressions)
        return value * 1000 if value is not None else None

    @classmethod
    def conversion_rate(cls, outcomes, clicks):
        value = cls.safe_divide(outcomes, clicks)
        return value * 100 if value is not None else None

    @classmethod
    def cost_per_outcome(cls, spend, outcomes):
        return cls.safe_divide(spend, outcomes)

    @classmethod
    def outcome_rate(cls, outcomes, spend):
        return cls.safe_divide(outcomes, spend)

    @staticmethod
    def net_value(
        spend: float,
        outcomes: int | None,
        outcome_value: float | None,
        incentive_cost: float | None = None,
    ) -> float | None:

        if outcomes is None or outcome_value is None:
            return None

        if incentive_cost is None:
            return None

        return (
            outcomes * (outcome_value - incentive_cost)
            - spend
        )

    @classmethod
    def secondary_rate(cls, numerator, denominator):
        value = cls.safe_divide(numerator, denominator)
        return value * 100 if value is not None else None

    @classmethod
    def check_limit(
        cls,
        value: float | None,
        comparison: str,
        limit: float,
    ) -> bool | None:

        if comparison not in cls.OPERATORS:
            raise ValueError(
                f"Unsupported operator: {comparison}"
            )

        if value is None:
            return None

        return cls.OPERATORS[comparison](value, limit)

    @classmethod
    def evaluate_secondary(
        cls,
        name: str,
        report: dict | None,
        comparison: str,
        limit: float,
    ) -> SecondaryMetricResult:

        value = None

        if report is None:
            status = "unavailable"

        elif report.get("numerator") is None:
            status = "pending"

        else:
            value = cls.secondary_rate(
                report.get("numerator"),
                report.get("denominator"),
            )

            status = (
                "confirmed"
                if value is not None
                else "unavailable"
            )

        return SecondaryMetricResult(
            name=name,
            value=value,
            unit="percent",
            status=status,
            operator=comparison,
            limit=limit,
            meets_limit=cls.check_limit(
                value,
                comparison,
                limit,
            ),
        )
