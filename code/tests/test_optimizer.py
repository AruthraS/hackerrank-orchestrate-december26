
import pytest

from data.request_loader import RequestLoader

from engine.constraints import constraint_engine
from engine.optimizer import BudgetOptimizer

from schemas.optimization import OptimizationContext


optimizer = BudgetOptimizer()
loader = RequestLoader()


@pytest.fixture(scope="module")
def request_data():

    return loader.get_request(
        "case_01",
        sample=True,
    )


@pytest.fixture(scope="module")
def candidates(request_data):

    return constraint_engine.analyze(request_data)


@pytest.fixture
def context():

    # Explicit test assumption:
    # Boston capacity is measured in qualifying orders.
    return OptimizationContext(
        verified_capacity_pairs={
            ("ad_12", "scope_110"),
        }
    )


@pytest.fixture
def seattle_candidate(candidates):

    return next(
        item.model_copy(deep=True)
        for item in candidates
        if item.ad_id == "ad_13"
        and item.scope_id == "scope_29"
    )


def test_starbucks_real_optimization(
    request_data, candidates, context
):

    result = optimizer.optimize(
        request_data,
        candidates,
        context,
    )

    assert result.status == "optimal"

    allocations = {
        (item.ad_id, item.scope_id): item.allocation_usd
        for item in result.allocations
    }

    assert allocations == {
        ("ad_12", "scope_110"): 55,
        ("ad_13", "scope_29"): 110,
    }

    assert result.allocated_budget_usd == 165
    assert result.unallocated_budget_usd == 15

    assert result.projected_outcomes == pytest.approx(
        55 / 9 + 110 / 6
    )


def test_projected_cpa(
    request_data, candidates, context
):

    result = optimizer.optimize(
        request_data,
        candidates,
        context,
    )

    assert result.projected_cost_per_outcome == (
        pytest.approx(6.75)
    )


def test_total_budget_constraint(
    request_data, candidates, context
):

    request = request_data.model_copy(
        update={"budget_usd": 100}
    )

    result = optimizer.optimize(
        request,
        candidates,
        context,
    )

    assert result.allocated_budget_usd == 100
    assert result.unallocated_budget_usd == 0


def test_prefer_higher_outcome_rate(
    request_data, candidates, context
):

    request = request_data.model_copy(
        update={"budget_usd": 100}
    )

    result = optimizer.optimize(
        request,
        candidates,
        context,
    )

    assert len(result.allocations) == 1

    assert result.allocations[0].ad_id == "ad_13"
    assert result.allocations[0].scope_id == "scope_29"


def test_shared_scope_cap(
    request_data, seattle_candidate
):

    first = seattle_candidate

    second = first.model_copy(
        deep=True,
        update={
            "ad_id": "ad_test",
            "outcome_per_dollar": 0.1,
        },
    )

    result = optimizer.optimize(
        request_data,
        [first, second],
    )

    assert result.allocated_budget_usd == 110


def test_shared_scope_with_individual_caps(
    request_data, seattle_candidate
):

    first = seattle_candidate

    first.max_allocation_usd = 60

    second = first.model_copy(
        deep=True,
        update={
            "ad_id": "ad_test",
            "outcome_per_dollar": 0.1,
        },
    )

    result = optimizer.optimize(
        request_data,
        [first, second],
    )

    allocations = {
        item.ad_id: item.allocation_usd
        for item in result.allocations
    }

    assert allocations["ad_13"] == 60
    assert allocations["ad_test"] == 50

    assert result.allocated_budget_usd == 110


def test_verified_capacity(
    request_data, seattle_candidate
):

    candidate = seattle_candidate

    candidate.remaining_capacity = 5

    context = OptimizationContext(
        verified_capacity_pairs={
            (candidate.ad_id, candidate.scope_id),
        }
    )

    result = optimizer.optimize(
        request_data,
        [candidate],
        context,
    )

    assert result.allocated_budget_usd == 30
    assert result.projected_outcomes == pytest.approx(5)


def test_unverified_capacity(
    request_data, seattle_candidate
):

    candidate = seattle_candidate

    candidate.remaining_capacity = 5

    result = optimizer.optimize(
        request_data,
        [candidate],
    )

    assert result.status == "insufficient_evidence"
    assert result.allocated_budget_usd == 0


def test_no_eligible_candidates(
    request_data, candidates
):

    rejected = [
        item for item in candidates
        if not item.eligible
    ]

    result = optimizer.optimize(
        request_data,
        rejected,
    )

    assert result.status == "no_eligible_candidates"
    assert result.allocated_budget_usd == 0
    assert result.unallocated_budget_usd == 180


def test_empty_candidates(request_data):

    result = optimizer.optimize(
        request_data,
        [],
    )

    assert result.status == "no_eligible_candidates"
    assert result.unallocated_budget_usd == 180


def test_max_confirmed_outcomes(
    request_data, candidates, context
):

    request = request_data.model_copy(
        update={
            "objective": "max_confirmed_outcomes",
        }
    )

    result = optimizer.optimize(
        request,
        candidates,
        context,
    )

    assert result.allocated_budget_usd == 165

    assert result.projected_outcomes == pytest.approx(
        55 / 9 + 110 / 6
    )


def test_positive_net_value(
    request_data, seattle_candidate
):

    request = request_data.model_copy(
        update={
            "objective": "net_value",
            "outcome_value_usd": 25,
            "incentive_cost_usd": 5,
        }
    )

    result = optimizer.optimize(
        request,
        [seattle_candidate],
    )

    assert result.allocated_budget_usd == 110

    assert result.projected_net_value_usd == (
        pytest.approx((110 / 6) * 20 - 110)
    )


def test_negative_net_value(
    request_data, seattle_candidate
):

    request = request_data.model_copy(
        update={
            "objective": "net_value",
            "outcome_value_usd": 5,
            "incentive_cost_usd": 2,
        }
    )

    result = optimizer.optimize(
        request,
        [seattle_candidate],
    )

    assert result.allocated_budget_usd == 0
    assert result.unallocated_budget_usd == 180


def test_missing_net_value_terms(
    request_data, seattle_candidate
):

    request = request_data.model_copy(
        update={"objective": "net_value"}
    )

    result = optimizer.optimize(
        request,
        [seattle_candidate],
    )

    assert result.status == "insufficient_evidence"
    assert result.allocated_budget_usd == 0


def test_explicit_unit_contribution(
    request_data, seattle_candidate
):

    request = request_data.model_copy(
        update={"objective": "net_value"}
    )

    context = OptimizationContext(
        unit_contributions_usd={
            "ad_13": 25,
        }
    )

    result = optimizer.optimize(
        request,
        [seattle_candidate],
        context,
    )

    assert result.allocated_budget_usd == 110

    assert result.projected_net_value_usd == (
        pytest.approx((110 / 6) * 25 - 110)
    )


def test_duplicate_candidates(
    request_data, seattle_candidate
):

    with pytest.raises(ValueError):

        optimizer.optimize(
            request_data,
            [
                seattle_candidate,
                seattle_candidate,
            ],
        )


def test_rounding_does_not_exceed_cap(
    request_data, seattle_candidate
):

    seattle_candidate.max_allocation_usd = 55.127

    result = optimizer.optimize(
        request_data,
        [seattle_candidate],
    )

    assert result.allocated_budget_usd == 55.12


def test_zero_budget(
    request_data, candidates, context
):

    request = request_data.model_copy(
        update={"budget_usd": 0}
    )

    result = optimizer.optimize(
        request,
        candidates,
        context,
    )

    assert result.allocated_budget_usd == 0
    assert result.unallocated_budget_usd == 0


def test_unsupported_objective(request_data):

    request = request_data.model_copy(
        update={"objective": "unsupported"}
    )

    with pytest.raises(ValueError):

        optimizer.optimize(request, [])
