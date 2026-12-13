import asyncio

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pydantic import BaseModel

from data.cache import ResponseCache

from models.llm import LLMClient
from models.cached_llm import CachedLLMClient
from models.usage_tracker import UsageTracker
from models.exceptions import LLMRetryExhaustedError


class SampleResponse(BaseModel):

    objective: str
    outcomes: int


def make_response():

    return SimpleNamespace(
        text=(
            '{"objective":"cost_per_outcome",'
            '"outcomes":15}'
        ),
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=50,
            total_token_count=150,
        ),
    )


@pytest.fixture
def tracker(tmp_path):

    return UsageTracker(
        output_path=tmp_path / "usage.jsonl",
        run_id="test-run",
    )


@pytest.fixture
def cache(tmp_path):

    return ResponseCache(
        tmp_path / "cache.sqlite"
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
def cached_llm(
    tracker,
    cache,
    mock_client,
):

    llm = LLMClient(
        usage_tracker=tracker,
        model="test-model",
        max_retries=0,
        max_concurrent_requests=5,
        base_delay=0,
        max_delay=0,
        client=mock_client,
    )

    return CachedLLMClient(
        llm=llm,
        cache=cache,
    )


async def generate(cached_llm, **kwargs):

    params = {
        "case_id": "case_01",
        "task": "planner",
        "prompt": "Analyze campaign.",
        "response_schema": SampleResponse,
    }

    params.update(kwargs)

    return await cached_llm.generate_structured(
        **params
    )


@pytest.mark.asyncio
async def test_first_request_cache_miss(
    cached_llm,
    tracker,
    cache,
):

    result = await generate(cached_llm)

    assert result.outcomes == 15

    assert tracker.get_summary().api_calls == 1

    assert cache.count() == 1


@pytest.mark.asyncio
async def test_second_request_cache_hit(
    cached_llm,
    tracker,
):

    first = await generate(cached_llm)

    second = await generate(cached_llm)

    assert first == second

    summary = tracker.get_summary()

    assert summary.api_calls == 1

    assert summary.cache_hits == 1

    assert summary.total_tokens == 150


@pytest.mark.asyncio
async def test_different_prompt_cache_miss(
    cached_llm,
    tracker,
):

    await generate(cached_llm)

    await generate(
        cached_llm,
        prompt="Analyze another campaign.",
    )

    assert tracker.get_summary().api_calls == 2


@pytest.mark.asyncio
async def test_different_model_cache_miss(
    cached_llm,
    tracker,
):

    await generate(cached_llm)

    await generate(
        cached_llm,
        model="another-model",
    )

    assert tracker.get_summary().api_calls == 2


@pytest.mark.asyncio
async def test_cache_shared_across_cases(
    cached_llm,
    tracker,
):

    await generate(
        cached_llm,
        case_id="case_01",
    )

    await generate(
        cached_llm,
        case_id="case_02",
    )

    summary = tracker.get_summary()

    assert summary.api_calls == 1

    assert summary.cache_hits == 1

    assert summary.unique_cases == 2


@pytest.mark.asyncio
async def test_disable_cache(
    cached_llm,
    tracker,
    cache,
):

    cached_llm.enabled = False

    await generate(cached_llm)

    await generate(cached_llm)

    assert tracker.get_summary().api_calls == 2

    assert cache.count() == 0


@pytest.mark.asyncio
async def test_bypass_cache(
    cached_llm,
    tracker,
):

    await generate(cached_llm)

    await generate(
        cached_llm,
        use_cache=False,
    )

    assert tracker.get_summary().api_calls == 2


@pytest.mark.asyncio
async def test_failed_response_not_cached(
    cached_llm,
    mock_client,
    cache,
):

    mock_client.aio.models.generate_content.side_effect = (
        TimeoutError("Timed out")
    )

    with pytest.raises(LLMRetryExhaustedError):

        await generate(cached_llm)

    assert cache.count() == 0


@pytest.mark.asyncio
async def test_concurrent_duplicate_requests(
    cached_llm,
    mock_client,
    tracker,
):

    async def delayed_response(**kwargs):

        await asyncio.sleep(0.02)

        return make_response()

    mock_client.aio.models.generate_content.side_effect = (
        delayed_response
    )

    results = await asyncio.gather(
        *[
            generate(
                cached_llm,
                case_id=f"case_{index}",
            )
            for index in range(5)
        ]
    )

    assert len(results) == 5

    summary = tracker.get_summary()

    assert summary.api_calls == 1

    assert summary.cache_hits == 4

    assert summary.total_tokens == 150


@pytest.mark.asyncio
async def test_lock_cleanup(cached_llm):

    await generate(cached_llm)

    assert cached_llm._locks == {}


@pytest.mark.asyncio
async def test_persistent_cache_reuse(
    cached_llm,
    tracker,
    cache,
):

    await generate(cached_llm)

    reopened_cache = ResponseCache(
        cache.db_path
    )

    second_client = CachedLLMClient(
        llm=cached_llm.llm,
        cache=reopened_cache,
    )

    await generate(second_client)

    summary = tracker.get_summary()

    assert summary.api_calls == 1

    assert summary.cache_hits == 1


@pytest.mark.asyncio
async def test_cache_hit_attribution(
    cached_llm,
    tracker,
):

    await generate(
        cached_llm,
        case_id="case_01",
    )

    await generate(
        cached_llm,
        case_id="case_02",
    )

    record = tracker.records[-1]

    assert record.case_id == "case_02"

    assert record.status == "cache_hit"

    assert record.estimated_cost_usd == 0
