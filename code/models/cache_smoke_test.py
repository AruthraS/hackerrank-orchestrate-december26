
import asyncio

from pathlib import Path

from pydantic import BaseModel

from config import settings

from data.cache import ResponseCache
from data.request_loader import RequestLoader

from models.llm import LLMClient
from models.cached_llm import CachedLLMClient
from models.usage_tracker import UsageTracker


class RequestInterpretation(BaseModel):

    case_id: str

    objective: str

    budget_usd: float

    success_event: str


async def main():

    code_dir = Path(__file__).resolve().parents[1]

    tracker = UsageTracker(
        output_path=(
            code_dir
            / "traces"
            / "development_usage.jsonl"
        ),
        pricing_path=(
            code_dir
            / "models"
            / "pricing.json"
        ),
    )

    cache = ResponseCache(
        code_dir
        / ".cache"
        / "smoke_test_cache.sqlite"
    )

    # Clear only the smoke-test namespace.
    # Ensures the first request is a cache miss.
    cache.clear("cache_smoke_test")

    request = RequestLoader().get_request(
        "case_01",
        sample=True,
    )

    prompt = f"""
    Extract the requested fields from the
    following marketing request.

    Preserve identifiers and values exactly.

    {request.model_dump_json(indent=2)}
    """

    async with LLMClient(
        usage_tracker=tracker,
        model=settings.reasoning_model,
    ) as llm:

        cached_llm = CachedLLMClient(
            llm=llm,
            cache=cache,
        )

        params = {
            "case_id": request.case_id,
            "task": "cache_smoke_test",
            "prompt": prompt,
            "response_schema": RequestInterpretation,
        }

        print("\nFIRST REQUEST")
        print("=" * 60)

        first = await cached_llm.generate_structured(
            **params
        )

        print(first.model_dump_json(indent=2))

        print("\nSECOND REQUEST")
        print("=" * 60)

        second = await cached_llm.generate_structured(
            **params
        )

        print(second.model_dump_json(indent=2))

    summary = tracker.get_summary()

    print("\nUSAGE SUMMARY")
    print("=" * 60)

    print(summary.model_dump_json(indent=2))

    assert first == second

    assert first.case_id == request.case_id

    assert first.objective == request.objective

    assert first.budget_usd == request.budget_usd

    assert first.success_event == request.success_event

    assert summary.successful_calls == 1

    assert summary.cache_hits == 1

    assert cache.count("cache_smoke_test") == 1

    print("\nCACHE SMOKE TEST PASSED")


if __name__ == "__main__":

    asyncio.run(main())
