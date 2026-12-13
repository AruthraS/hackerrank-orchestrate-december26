import asyncio

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from google.genai import errors
from pydantic import BaseModel

from models.llm import LLMClient
from models.usage_tracker import UsageTracker

from models.exceptions import (
    LLMConfigurationError,
    LLMRequestError,
    LLMRetryExhaustedError,
)


class TestResponse(BaseModel):

    __test__ = False

    objective: str
    outcomes: int


def make_response(
    text='{"objective":"cost_per_outcome","outcomes":15}',
):

    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=50,
            total_token_count=150,
        ),
    )


def make_api_error(code):

    return errors.ClientError(
        code,
        {
            "error": {
                "code": code,
                "message": "Test API error",
                "status": "TEST_ERROR",
            }
        },
    )


@pytest.fixture
def tracker(tmp_path):

    return UsageTracker(
        output_path=tmp_path / "usage.jsonl",
        run_id="test-run",
    )


@pytest.fixture
def mock_client():

    return SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                generate_content=AsyncMock(
                    return_value=make_response()
                )
            )
        )
    )


@pytest.fixture
def llm(tracker, mock_client):

    return LLMClient(
        usage_tracker=tracker,
        model="test-model",
        max_retries=2,
        max_concurrent_requests=2,
        base_delay=0,
        max_delay=0,
        client=mock_client,
    )


async def generate(llm, **kwargs):

    params = {
        "case_id": "case_01",
        "task": "planner",
        "prompt": "Analyze this marketing request.",
        "response_schema": TestResponse,
    }

    params.update(kwargs)

    return await llm.generate_structured(
        **params
    )


@pytest.mark.asyncio
async def test_structured_response(llm):

    result = await generate(llm)

    assert isinstance(result, TestResponse)
    assert result.objective == "cost_per_outcome"
    assert result.outcomes == 15


@pytest.mark.asyncio
async def test_success_usage_tracking(
    llm,
    tracker,
):

    await generate(llm)

    summary = tracker.get_summary()

    assert summary.api_calls == 1
    assert summary.successful_calls == 1
    assert summary.total_tokens == 150


@pytest.mark.asyncio
async def test_model_override(
    llm,
    mock_client,
):

    await generate(
        llm,
        model="alternate-model",
    )

    call = (
        mock_client.aio.models
        .generate_content.call_args
    )

    assert call.kwargs["model"] == (
        "alternate-model"
    )


@pytest.mark.asyncio
async def test_system_instruction(
    llm,
    mock_client,
):

    await generate(
        llm,
        system_instruction="Never invent evidence.",
    )

    call = (
        mock_client.aio.models
        .generate_content.call_args
    )

    assert (
        call.kwargs["config"].system_instruction
        == "Never invent evidence."
    )


@pytest.mark.asyncio
async def test_timeout_retry(
    llm,
    mock_client,
    tracker,
):

    mock_client.aio.models.generate_content.side_effect = [
        TimeoutError("Timed out"),
        make_response(),
    ]

    result = await generate(llm)

    assert result.outcomes == 15

    summary = tracker.get_summary()

    assert summary.api_calls == 2
    assert summary.failed_calls == 1
    assert summary.successful_calls == 1
    assert summary.retry_calls == 1


@pytest.mark.asyncio
async def test_rate_limit_retry(
    llm,
    mock_client,
):

    mock_client.aio.models.generate_content.side_effect = [
        make_api_error(429),
        make_response(),
    ]

    result = await generate(llm)

    assert result.outcomes == 15


@pytest.mark.asyncio
async def test_server_error_retry(
    llm,
    mock_client,
):

    mock_client.aio.models.generate_content.side_effect = [
        make_api_error(503),
        make_response(),
    ]

    result = await generate(llm)

    assert result.outcomes == 15


@pytest.mark.asyncio
async def test_model_not_found_no_retry(
    llm,
    mock_client,
    tracker,
):

    mock_client.aio.models.generate_content.side_effect = (
        make_api_error(404)
    )

    with pytest.raises(LLMRequestError):

        await generate(llm)

    assert (
        mock_client.aio.models
        .generate_content.call_count == 1
    )

    assert tracker.get_summary().failed_calls == 1


@pytest.mark.asyncio
async def test_authentication_no_retry(
    llm,
    mock_client,
):

    mock_client.aio.models.generate_content.side_effect = (
        make_api_error(401)
    )

    with pytest.raises(LLMRequestError):

        await generate(llm)

    assert (
        mock_client.aio.models
        .generate_content.call_count == 1
    )


@pytest.mark.asyncio
async def test_invalid_json_retry(
    llm,
    mock_client,
    tracker,
):

    mock_client.aio.models.generate_content.side_effect = [
        make_response("invalid json"),
        make_response(),
    ]

    result = await generate(llm)

    assert result.outcomes == 15

    summary = tracker.get_summary()

    assert summary.api_calls == 2
    assert summary.failed_calls == 1
    assert summary.total_tokens == 300


@pytest.mark.asyncio
async def test_schema_validation_retry(
    llm,
    mock_client,
):

    mock_client.aio.models.generate_content.side_effect = [
        make_response('{"objective":"test"}'),
        make_response(),
    ]

    result = await generate(llm)

    assert result.outcomes == 15


@pytest.mark.asyncio
async def test_empty_response_retry(
    llm,
    mock_client,
):

    mock_client.aio.models.generate_content.side_effect = [
        make_response(None),
        make_response(),
    ]

    result = await generate(llm)

    assert result.outcomes == 15


@pytest.mark.asyncio
async def test_retry_exhaustion(
    llm,
    mock_client,
    tracker,
):

    mock_client.aio.models.generate_content.side_effect = (
        TimeoutError("Timed out")
    )

    with pytest.raises(LLMRetryExhaustedError):

        await generate(llm)

    summary = tracker.get_summary()

    assert summary.api_calls == 3
    assert summary.failed_calls == 3
    assert summary.retry_calls == 2


@pytest.mark.asyncio
async def test_empty_prompt(
    llm,
    tracker,
):

    with pytest.raises(LLMConfigurationError):

        await generate(
            llm,
            prompt="   ",
        )

    assert tracker.get_summary().api_calls == 0


@pytest.mark.asyncio
async def test_concurrency_limit(
    llm,
    mock_client,
    tracker,
):

    active = 0
    peak = 0

    async def delayed_response(**kwargs):

        nonlocal active, peak

        active += 1

        peak = max(peak, active)

        try:

            await asyncio.sleep(0.01)

            return make_response()

        finally:

            active -= 1

    mock_client.aio.models.generate_content.side_effect = (
        delayed_response
    )

    results = await asyncio.gather(
        *[
            generate(
                llm,
                case_id=f"case_{index}",
            )
            for index in range(6)
        ]
    )

    assert len(results) == 6
    assert peak == 2

    assert tracker.get_summary().api_calls == 6


def test_invalid_retry_configuration(
    tracker,
    mock_client,
):

    with pytest.raises(LLMConfigurationError):

        LLMClient(
            usage_tracker=tracker,
            max_retries=-1,
            client=mock_client,
        )


def test_invalid_concurrency(
    tracker,
    mock_client,
):

    with pytest.raises(LLMConfigurationError):

        LLMClient(
            usage_tracker=tracker,
            max_concurrent_requests=0,
            client=mock_client,
        )


def test_retry_delay_bounds(
    tracker,
    mock_client,
):

    client = LLMClient(
        usage_tracker=tracker,
        base_delay=1,
        max_delay=5,
        client=mock_client,
    )

    assert 1 <= client.calculate_retry_delay(1) <= 1.25

    assert 2 <= client.calculate_retry_delay(2) <= 2.5

    assert client.calculate_retry_delay(10) == 5
