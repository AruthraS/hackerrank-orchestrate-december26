import json

from types import SimpleNamespace

import pytest

from models.usage_tracker import UsageTracker
from schemas.usage import TokenUsage

from evaluation.usage_report import (
    generate_usage_report,
)


@pytest.fixture
def tracker(tmp_path):

    pricing_path = tmp_path / "pricing.json"

    # Synthetic pricing for tests only.
    pricing_path.write_text(
        json.dumps({
            "google": {
                "test-model": {
                    "input_per_million_usd": 1,
                    "output_per_million_usd": 2,
                    "cached_input_per_million_usd": 0.25,
                    "reasoning_per_million_usd": 2,
                }
            }
        }),
        encoding="utf-8",
    )

    return UsageTracker(
        output_path=tmp_path / "usage.jsonl",
        pricing_path=pricing_path,
        run_id="test-run",
    )


@pytest.fixture
def tokens():

    return TokenUsage(
        input_tokens=1000,
        output_tokens=500,
        total_tokens=1500,
    )


def record_success(
    tracker,
    tokens,
    case_id="case_01",
    model="test-model",
    task="planner",
    attempt=1,
):

    return tracker.record_success(
        case_id=case_id,
        task=task,
        provider="google",
        model=model,
        tokens=tokens,
        latency_ms=100,
        attempt=attempt,
    )


def test_google_usage_extraction():

    response = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=105,
            candidates_token_count=68,
            total_token_count=173,
        )
    )

    usage = UsageTracker.extract_google_usage(
        response
    )

    assert usage.input_tokens == 105
    assert usage.output_tokens == 68
    assert usage.total_tokens == 173


def test_missing_usage_metadata():

    response = SimpleNamespace(
        usage_metadata=None
    )

    assert (
        UsageTracker.extract_google_usage(response)
        is None
    )


def test_basic_cost(tracker, tokens):

    cost = tracker.calculate_cost(
        "google",
        "test-model",
        tokens,
    )

    assert cost == pytest.approx(0.002)


def test_cached_token_cost(tracker):

    tokens = TokenUsage(
        input_tokens=1000,
        cached_input_tokens=400,
        output_tokens=500,
        total_tokens=1500,
    )

    cost = tracker.calculate_cost(
        "google",
        "test-model",
        tokens,
    )

    assert cost == pytest.approx(0.0017)


def test_reasoning_token_cost(tracker):

    tokens = TokenUsage(
        input_tokens=1000,
        output_tokens=500,
        reasoning_tokens=200,
        total_tokens=1700,
    )

    cost = tracker.calculate_cost(
        "google",
        "test-model",
        tokens,
    )

    assert cost == pytest.approx(0.0024)


def test_unknown_model_cost(tracker, tokens):

    assert tracker.calculate_cost(
        "google",
        "unknown-model",
        tokens,
    ) is None


def test_unknown_usage_cost(tracker):

    assert tracker.calculate_cost(
        "google",
        "test-model",
        None,
    ) is None


def test_invalid_cached_token_count(tracker):

    tokens = TokenUsage(
        input_tokens=100,
        cached_input_tokens=200,
    )

    assert tracker.calculate_cost(
        "google",
        "test-model",
        tokens,
    ) is None


def test_successful_call(tracker, tokens):

    record = record_success(
        tracker,
        tokens,
    )

    assert record.status == "success"
    assert record.estimated_cost_usd == pytest.approx(
        0.002
    )

    assert len(tracker.records) == 1


def test_failed_call(tracker):

    record = tracker.record_failure(
        case_id="case_01",
        task="planner",
        provider="google",
        model="test-model",
        error=TimeoutError("Request timed out"),
        latency_ms=1000,
    )

    assert record.status == "failed"
    assert record.error_type == "TimeoutError"
    assert record.tokens is None
    assert record.estimated_cost_usd is None


def test_local_cache_hit(tracker):

    tracker.record_cache_hit(
        case_id="case_01",
        task="creative_analysis",
        provider="google",
        model="test-model",
    )

    summary = tracker.get_summary()

    assert summary.cache_hits == 1
    assert summary.api_calls == 0
    assert summary.total_tokens == 0
    assert summary.estimated_total_cost_usd == 0


def test_persistence(tracker, tokens):

    record = record_success(
        tracker,
        tokens,
    )

    loaded = UsageTracker.load_records(
        tracker.output_path
    )

    assert len(loaded) == 1
    assert loaded[0].record_id == record.record_id


def test_run_isolation(tracker, tokens):

    record_success(tracker, tokens)

    second_tracker = UsageTracker(
        output_path=tracker.output_path,
        run_id="second-run",
    )

    record_success(
        second_tracker,
        tokens,
    )

    records = UsageTracker.load_records(
        tracker.output_path,
        run_id="test-run",
    )

    assert len(records) == 1
    assert records[0].run_id == "test-run"


def test_summary(tracker, tokens):

    record_success(tracker, tokens)

    record_success(
        tracker,
        tokens,
        case_id="case_02",
    )

    summary = tracker.get_summary()

    assert summary.api_calls == 2
    assert summary.successful_calls == 2
    assert summary.unique_cases == 2
    assert summary.input_tokens == 2000
    assert summary.output_tokens == 1000
    assert summary.total_tokens == 3000

    assert summary.estimated_total_cost_usd == (
        pytest.approx(0.004)
    )


def test_unknown_total_cost(tracker, tokens):

    record_success(tracker, tokens)

    record_success(
        tracker,
        tokens,
        model="unknown-model",
    )

    summary = tracker.get_summary()

    assert summary.unknown_cost_calls == 1
    assert summary.known_cost_usd == pytest.approx(
        0.002
    )

    assert summary.estimated_total_cost_usd is None


def test_group_by_case(tracker, tokens):

    record_success(tracker, tokens)

    record_success(
        tracker,
        tokens,
        case_id="case_02",
    )

    groups = tracker.group_by(
        tracker.records,
        "case_id",
    )

    assert set(groups) == {
        "case_01",
        "case_02",
    }

    assert groups["case_01"].total_tokens == 1500


def test_group_by_model(tracker, tokens):

    record_success(tracker, tokens)

    groups = tracker.group_by(
        tracker.records,
        "model",
    )

    assert "google/test-model" in groups


def test_retry_count(tracker, tokens):

    record_success(
        tracker,
        tokens,
        attempt=2,
    )

    assert tracker.get_summary().retry_calls == 1


def test_model_name_normalization(tracker, tokens):

    record = record_success(
        tracker,
        tokens,
        model="models/test-model",
    )

    assert record.model == "test-model"

    assert record.estimated_cost_usd == pytest.approx(
        0.002
    )


def test_usage_report(tracker, tokens, tmp_path):

    record_success(tracker, tokens)

    path = generate_usage_report(
        records=tracker.records,
        output_path=tmp_path / "usage_report.md",
        run_id=tracker.run_id,
    )

    assert path.exists()

    content = path.read_text(
        encoding="utf-8"
    )

    assert "# Model Usage Report" in content
    assert "## Usage by Model" in content
    assert "## Usage by Case" in content
    assert "google/test-model" in content
    assert "case_01" in content
    assert "1500" in content
    assert "$0.00200000" in content
