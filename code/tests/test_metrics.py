
import pytest

from engine.metrics import MetricCalculator


calc = MetricCalculator()


def test_ctr():
    assert calc.ctr(168, 6400) == pytest.approx(2.625)


def test_cpc():
    assert calc.cpc(72, 168) == pytest.approx(3 / 7)


def test_cpm():
    assert calc.cpm(72, 6400) == pytest.approx(11.25)


def test_cost_per_outcome():
    assert calc.cost_per_outcome(72, 12) == 6


def test_zero_outcomes():
    assert calc.cost_per_outcome(72, 0) is None


def test_missing_outcomes():
    assert calc.cost_per_outcome(72, None) is None


def test_conversion_rate():
    assert calc.conversion_rate(12, 168) == pytest.approx(
        7.142857
    )


def test_secondary_rate():
    assert calc.secondary_rate(3, 25) == 12


def test_failed_secondary_limit():
    assert calc.check_limit(12, "<=", 10) is False


def test_passed_secondary_limit():
    assert calc.check_limit(4, "<=", 10) is True


def test_unknown_secondary_limit():
    assert calc.check_limit(None, "<=", 10) is None


def test_net_value():
    assert calc.net_value(100, 10, 25, 5) == 100


def test_confirmed_secondary_report():

    result = calc.evaluate_secondary(
        name="seven_day_uninstall_rate",
        report={
            "numerator": 3,
            "denominator": 25,
        },
        comparison="<=",
        limit=10,
    )

    assert result.value == 12
    assert result.status == "confirmed"
    assert result.meets_limit is False


def test_pending_secondary_report():

    result = calc.evaluate_secondary(
        name="seven_day_uninstall_rate",
        report={
            "numerator": None,
            "denominator": 30,
        },
        comparison="<=",
        limit=10,
    )

    assert result.value is None
    assert result.status == "pending"
    assert result.meets_limit is None


def test_missing_secondary_report():

    result = calc.evaluate_secondary(
        name="seven_day_uninstall_rate",
        report=None,
        comparison="<=",
        limit=10,
    )

    assert result.status == "unavailable"


def test_measured_zero():

    result = calc.evaluate_secondary(
        name="seven_day_uninstall_rate",
        report={
            "numerator": 0,
            "denominator": 25,
        },
        comparison="<=",
        limit=10,
    )

    assert result.value == 0
    assert result.status == "confirmed"
    assert result.meets_limit is True

def test_minimum_secondary_limit():
    assert calc.check_limit(95, ">=", 90) is True


def test_failed_minimum_secondary_limit():
    assert calc.check_limit(85, ">=", 90) is False


def test_equal_secondary_limit():
    assert calc.check_limit(10, "<=", 10) is True
    assert calc.check_limit(90, ">=", 90) is True


def test_zero_denominator():
    assert calc.secondary_rate(0, 0) is None


def test_missing_denominator():
    assert calc.secondary_rate(3, None) is None


def test_negative_net_value():
    assert calc.net_value(100, 2, 25, 5) == -60


def test_missing_outcome_value():
    assert calc.net_value(100, 10, None, 5) is None


def test_missing_incentive_cost():
    assert calc.net_value(100, 10, 25, None) is None


def test_minimum_secondary_limit():
    assert calc.check_limit(95, ">=", 90) is True


def test_failed_minimum_secondary_limit():
    assert calc.check_limit(85, ">=", 90) is False


def test_equal_secondary_limit():
    assert calc.check_limit(10, "<=", 10) is True
    assert calc.check_limit(90, ">=", 90) is True


def test_zero_denominator():
    assert calc.secondary_rate(0, 0) is None


def test_missing_denominator():
    assert calc.secondary_rate(3, None) is None


def test_negative_net_value():
    assert calc.net_value(100, 2, 25, 5) == -60


def test_missing_outcome_value():
    assert calc.net_value(100, 10, None, 5) is None


def test_missing_incentive_cost():
    assert calc.net_value(100, 10, 25, None) is None
