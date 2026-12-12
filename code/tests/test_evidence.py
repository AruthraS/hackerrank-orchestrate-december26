
import pytest

from data.request_loader import RequestLoader
from engine.evidence import EvidenceEngine
from engine.metrics import MetricCalculator
from schemas.evidence import DeliveryEvidence


engine = EvidenceEngine()
loader = RequestLoader()


def make_delivery(
    delivery_id,
    spend,
    outcomes,
    numerator,
    denominator,
    status="confirmed",
):

    secondary = MetricCalculator.evaluate_secondary(
        name="seven_day_uninstall_rate",
        report={
            "numerator": numerator,
            "denominator": denominator,
        },
        comparison="<=",
        limit=10,
    )

    return DeliveryEvidence(
        delivery_id=delivery_id,
        ad_id="ad_test",
        scope_id="scope_test",
        delivery_date="2026-06-01",
        spend_usd=spend,
        impressions=1000,
        clicks=100,
        outcome_count=outcomes,
        outcome_status=status,
        outcome_definition="Fulfilled first app order",
        secondary_numerator=numerator,
        secondary_denominator=denominator,
        secondary_window_days=7,
        secondary=secondary,
    )


def test_pooled_cost_per_outcome():

    request = loader.get_request(
        "case_01", sample=True
    )

    deliveries = [
        make_delivery("d1", 60, 10, 2, 20),
        make_delivery("d2", 90, 30, 1, 30),
    ]

    result = engine.aggregate_group(
        request,
        deliveries,
    )

    assert result.total_spend_usd == 150
    assert result.confirmed_outcomes == 40
    assert result.primary.value == 3.75
    assert result.primary.status == "confirmed"


def test_pooled_secondary_rate():

    request = loader.get_request(
        "case_01", sample=True
    )

    deliveries = [
        make_delivery("d1", 60, 10, 2, 20),
        make_delivery("d2", 90, 30, 1, 30),
    ]

    result = engine.aggregate_group(
        request,
        deliveries,
    )

    assert result.secondary.value == 6
    assert result.secondary.meets_limit is True


def test_pending_outcome_excluded():

    request = loader.get_request(
        "case_01", sample=True
    )

    deliveries = [
        make_delivery("d1", 60, 10, 2, 20),
        make_delivery(
            "d2", 90, None, None, 30, "pending"
        ),
    ]

    result = engine.aggregate_group(
        request,
        deliveries,
    )

    assert result.total_spend_usd == 150
    assert result.confirmed_spend_usd == 60
    assert result.confirmed_outcomes == 10
    assert result.primary.value == 6
    assert result.primary.status == "partial_window"
    assert result.secondary.meets_limit is None


def test_all_pending():

    request = loader.get_request(
        "case_01", sample=True
    )

    deliveries = [
        make_delivery(
            "d1", 60, None, None, 20, "pending"
        ),
    ]

    result = engine.aggregate_group(
        request,
        deliveries,
    )

    assert result.confirmed_outcomes is None
    assert result.primary.value is None
    assert result.primary.status == "pending"


def test_incompatible_measurement_definitions():

    request = loader.get_request(
        "case_01", sample=True
    )

    first = make_delivery("d1", 60, 10, 2, 20)
    second = make_delivery("d2", 90, 30, 1, 30)

    second.outcome_definition = "App installs"

    result = engine.aggregate_group(
        request,
        [first, second],
    )

    assert result.primary.value is None
    assert result.primary.status == "unavailable"


def test_incompatible_secondary_windows():

    request = loader.get_request(
        "case_01", sample=True
    )

    first = make_delivery("d1", 60, 10, 2, 20)
    second = make_delivery("d2", 90, 30, 1, 30)

    second.secondary_window_days = 14

    result = engine.aggregate_group(
        request,
        [first, second],
    )

    assert result.secondary.value is None
    assert result.secondary.meets_limit is None


def test_starbucks_real_dataset():

    request = loader.get_request(
        "case_01", sample=True
    )

    results = engine.analyze(request)

    assert len(results) >= 4

    seattle_video = next(
        item for item in results
        if item.ad_id == "ad_13"
        and item.scope_id == "scope_29"
    )

    assert seattle_video.primary.value == pytest.approx(6)
    assert seattle_video.secondary.value == pytest.approx(
        100 / 30
    )
    assert seattle_video.secondary.meets_limit is True


def test_max_confirmed_outcomes():

    request = loader.get_request(
        "case_01", sample=True
    ).model_copy(
        update={"objective": "max_confirmed_outcomes"}
    )

    result = engine.calculate_primary(
        request, 100, 20, "confirmed"
    )

    assert result.value == 20
    assert result.unit == "count"


def test_net_value_objective():

    request = loader.get_request(
        "case_01", sample=True
    ).model_copy(
        update={
            "objective": "net_value",
            "outcome_value_usd": 25,
            "incentive_cost_usd": 5,
        }
    )

    result = engine.calculate_primary(
        request, 100, 10, "confirmed"
    )

    assert result.value == 100
    assert result.status == "confirmed"
