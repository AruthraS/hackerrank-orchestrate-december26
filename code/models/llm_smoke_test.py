
import asyncio

from pathlib import Path

from pydantic import BaseModel

from config import settings

from data.request_loader import RequestLoader

from models.llm import LLMClient
from models.usage_tracker import UsageTracker

from evaluation.usage_report import (
    generate_usage_report,
)


class RequestInterpretation(BaseModel):

    case_id: str

    objective: str

    budget_usd: float

    success_event: str

    secondary_metric: str

    secondary_limit_pct: float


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

    loader = RequestLoader()

    request = loader.get_request(
        "case_01",
        sample=True,
    )

    prompt = f"""
    Extract the requested fields from this
    marketing request.

    Preserve all identifiers and numerical values
    exactly as provided.

    Do not invent missing information.

    MARKETING REQUEST:

    {request.model_dump_json(indent=2)}
    """

    try:

        async with LLMClient(
            usage_tracker=tracker,
            model=settings.reasoning_model,
        ) as llm:

            result = await llm.generate_structured(
                case_id=request.case_id,
                task="request_interpretation_test",
                prompt=prompt,
                response_schema=RequestInterpretation,
            )

            print("\nSTRUCTURED RESPONSE")
            print("=" * 70)

            print(
                result.model_dump_json(indent=2)
            )

            assert result.case_id == request.case_id

            assert result.objective == request.objective

            assert result.budget_usd == request.budget_usd

            assert result.success_event == request.success_event

            assert (
                result.secondary_metric
                == request.secondary_metric
            )

            assert (
                result.secondary_limit_pct
                == request.secondary_limit_pct
            )

            print("\nLLM SMOKE TEST PASSED")

    finally:

        print("\nUSAGE SUMMARY")
        print("=" * 70)

        print(
            tracker.get_summary()
            .model_dump_json(indent=2)
        )

        report_path = generate_usage_report(
            records=tracker.records,
            output_path=(
                code_dir
                / "evaluation"
                / "development_usage_report.md"
            ),
            run_id=tracker.run_id,
        )

        print(f"\nUsage report: {report_path}")


if __name__ == "__main__":

    asyncio.run(main())
