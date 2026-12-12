import pytest

from data.request_loader import RequestLoader
from engine.constraints import ConstraintEngine
from schemas.constraints import AdLimit


engine = ConstraintEngine()
loader = RequestLoader()


def make_limit(
    limit_id="limit_1",
    spend=100,
    capacity=None,
    effective="2026-06-01",
    reported="2026-06-01",
):

    return {
        "limit_id": limit_id,
        "scope_id": "scope_110",
        "ad_id": "ad_12",
        "max_spend_usd": spend,
        "remaining_capacity": capacity,
        "effective_on": effective,
        "reported_on": reported,
        "reason": "Test operations approval",
    }


@pytest.fixture(scope="module")
def request_data():

    return loader.get_request(
        "case_01",
        sample=True,
    )


@pytest.fixture(scope="module")
def performance(request_data):

    results = engine.evidence.analyze(request_data)

    return next(
        item for item in results
        if item.ad_id == "ad_12"
        and item.scope_id == "scope_110"
    )


@pytest.fixture
def scope():

    return {
        "scope_id": "scope_110",
        "case_id": "case_01",
        "eligible": 1,
        "max_spend_usd": 70,
    }


def test_latest_approval():

    records = [
        make_limit("old", 150),
        make_limit(
            "new", 55,
            effective="2026-06-05",
            reported="2026-06-05",
        ),
    ]

    result = engine.resolve_limits(
        records, "2026-06-05"
    )

    selected = result[("scope_110", "ad_12")]

    assert selected.limit_id == "new"
    assert selected.max_spend_usd == 55


def test_future_effective_approval():

    records = [
        make_limit("current", 0, 0),
        make_limit(
            "future", 150,
            effective="2026-06-10",
            reported="2026-06-04",
        ),
    ]

    result = engine.resolve_limits(
        records, "2026-06-05"
    )

    assert result[
        ("scope_110", "ad_12")
    ].max_spend_usd == 0


def test_future_reported_approval():

    records = [
        make_limit("current", 55),
        make_limit(
            "future", 150,
            effective="2026-06-04",
            reported="2026-06-06",
        ),
    ]

    result = engine.resolve_limits(
        records, "2026-06-05"
    )

    assert result[
        ("scope_110", "ad_12")
    ].max_spend_usd == 55


def test_reopened_approval():

    records = [
        make_limit("closed", 0, 0),
        make_limit(
            "reopened", 150,
            effective="2026-06-10",
            reported="2026-06-06",
        ),
    ]

    result = engine.resolve_limits(
        records, "2026-06-10"
    )

    selected = result[("scope_110", "ad_12")]

    assert selected.max_spend_usd == 150
    assert selected.remaining_capacity is None


def test_no_applicable_approval():

    records = [
        make_limit(
            effective="2026-06-10",
            reported="2026-06-10",
        )
    ]

    assert engine.resolve_limits(
        records, "2026-06-05"
    ) == {}


def test_conflicting_approvals():

    records = [
        make_limit("first", 50),
        make_limit("second", 100),
    ]

    with pytest.raises(ValueError):
        engine.resolve_limits(
            records, "2026-06-05"
        )


def test_eligible_scope(
    request_data, performance, scope
):

    result = engine.evaluate_candidate(
        request_data, performance, scope
    )

    assert result.eligible is True
    assert result.max_allocation_usd == 70


def test_ineligible_scope(
    request_data, performance, scope
):

    scope["eligible"] = 0

    result = engine.evaluate_candidate(
        request_data, performance, scope
    )

    assert result.eligible is False
    assert result.max_allocation_usd == 0


def test_ad_spend_cap(
    request_data, performance, scope
):

    limit = AdLimit.model_validate(
        make_limit(spend=55)
    )

    result = engine.evaluate_candidate(
        request_data, performance, scope, limit
    )

    assert result.eligible is True
    assert result.max_allocation_usd == 55


def test_scope_spend_cap(
    request_data, performance, scope
):

    limit = AdLimit.model_validate(
        make_limit(spend=150)
    )

    result = engine.evaluate_candidate(
        request_data, performance, scope, limit
    )

    assert result.max_allocation_usd == 70


def test_zero_spending_approval(
    request_data, performance, scope
):

    limit = AdLimit.model_validate(
        make_limit(spend=0)
    )

    result = engine.evaluate_candidate(
        request_data, performance, scope, limit
    )

    assert result.eligible is False
    assert result.max_allocation_usd == 0


def test_zero_capacity(
    request_data, performance, scope
):

    limit = AdLimit.model_validate(
        make_limit(spend=100, capacity=0)
    )

    result = engine.evaluate_candidate(
        request_data, performance, scope, limit
    )

    assert result.eligible is False
    assert result.max_allocation_usd == 0


def test_positive_capacity_preserved(
    request_data, performance, scope
):

    limit = AdLimit.model_validate(
        make_limit(spend=55, capacity=12)
    )

    result = engine.evaluate_candidate(
        request_data, performance, scope, limit
    )

    assert result.remaining_capacity == 12
    assert result.capacity_spend_cap_usd is None
    assert result.max_allocation_usd == 55
    assert any(
        "capacity units" in warning
        for warning in result.warnings
    )


def test_failed_secondary_constraint(
    request_data, performance, scope
):

    modified = performance.model_copy(deep=True)

    modified.secondary.value = 12
    modified.secondary.meets_limit = False

    result = engine.evaluate_candidate(
        request_data, modified, scope
    )

    assert result.eligible is False
    assert result.max_allocation_usd == 0


def test_pending_secondary_constraint(
    request_data, performance, scope
):

    modified = performance.model_copy(deep=True)

    modified.secondary.status = "pending"
    modified.secondary.value = None
    modified.secondary.meets_limit = None

    result = engine.evaluate_candidate(
        request_data, modified, scope
    )

    assert result.eligible is False
    assert result.max_allocation_usd == 0


def test_missing_primary_evidence(
    request_data, performance, scope
):

    modified = performance.model_copy(deep=True)

    modified.primary.status = "unavailable"
    modified.primary.value = None

    result = engine.evaluate_candidate(
        request_data, modified, scope
    )

    assert result.eligible is False


def test_budget_ceiling(
    request_data, performance, scope
):

    modified = request_data.model_copy(
        update={"budget_usd": 30}
    )

    result = engine.evaluate_candidate(
        modified, performance, scope
    )

    assert result.max_allocation_usd == 30


def test_outcome_rate(performance):

    result = engine.calculate_outcome_rate(
        performance
    )

    assert result == pytest.approx(8 / 72)


def test_starbucks_real_constraints(request_data):

    candidates = engine.analyze(request_data)

    results = {
        (item.ad_id, item.scope_id): item
        for item in candidates
    }

    assert len(results) == 4

    boston_video = results[
        ("ad_13", "scope_110")
    ]

    boston_text = results[
        ("ad_12", "scope_110")
    ]

    seattle_video = results[
        ("ad_13", "scope_29")
    ]

    seattle_text = results[
        ("ad_12", "scope_29")
    ]

    assert boston_video.eligible is False

    assert boston_text.eligible is True
    assert boston_text.max_allocation_usd == 55
    assert boston_text.remaining_capacity == 12
    assert boston_text.applied_limit.limit_id == "ad-limit_01"

    assert seattle_video.eligible is True
    assert seattle_video.max_allocation_usd == 110

    assert seattle_text.eligible is False

    total_supported = sum(
        item.max_allocation_usd
        for item in candidates
        if item.eligible
    )

    assert total_supported == 165
