import json

from pathlib import Path
from time import perf_counter

from google import genai
from google.genai import types

from pydantic import BaseModel

from config import settings
from models.usage_tracker import UsageTracker
from evaluation.usage_report import generate_usage_report


class MarketingAnalysis(BaseModel):

    objective: str
    historical_spend_usd: float
    confirmed_outcomes: int
    secondary_metric: str
    secondary_limit_pct: float


def main():

    # 1. Validate API key

    if not settings.google_api_key:
        raise RuntimeError("GOOGLE_API_KEY is missing.")

    # 2. Resolve project paths

    code_dir = Path(__file__).resolve().parents[1]

    # 3. Initialize usage tracker

    tracker = UsageTracker(
        output_path=(
            code_dir / "traces" / "development_usage.jsonl"
        ),
        pricing_path=(
            code_dir / "models" / "pricing.json"
        ),
    )

    # 4. Initialize Gemini client

    client = genai.Client(
        api_key=settings.google_api_key
    )

    try:

        # 5. Prepare prompt

        prompt = """
        Extract structured information from
        the following marketing report.

        The objective is to minimize the cost
        per fulfilled app order.

        Historical spending was $90 and
        generated 15 confirmed fulfilled orders.

        The seven-day uninstall rate must
        not exceed 10%.

        Use cost_per_outcome as the objective.
        Use seven_day_uninstall_rate as the
        secondary metric.

        Do not invent missing information.
        """

        # 6. Start API timer

        started = perf_counter()

        # 7. Execute API call

        try:

            response = client.models.generate_content(
                model=settings.reasoning_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema=MarketingAnalysis,
                ),
            )

        except Exception as error:

            # 8A. Record failed API call

            tracker.record_failure(
                case_id="smoke_test",
                task="structured_response_test",
                provider="google",
                model=settings.reasoning_model,
                error=error,
                latency_ms=(
                    perf_counter() - started
                ) * 1000,
            )

            raise

        # 8B. Record successful API call

        tracker.record_success(
            case_id="smoke_test",
            task="structured_response_test",
            provider="google",
            model=settings.reasoning_model,
            tokens=tracker.extract_google_usage(
                response
            ),
            latency_ms=(
                perf_counter() - started
            ) * 1000,
        )

        # 9. Validate model response

        if not response.text:
            raise RuntimeError(
                "Model returned an empty response."
            )

        analysis = MarketingAnalysis.model_validate_json(
            response.text
        )

        print("\nMODEL RESPONSE")
        print("=" * 60)

        print(json.dumps(
            analysis.model_dump(),
            indent=2,
        ))

        # 10. Display raw provider usage metadata

        print("\nUSAGE METADATA")
        print("=" * 60)

        usage = response.usage_metadata

        if usage is not None:
            print(usage.model_dump_json(indent=2))
        else:
            print("Usage metadata unavailable.")

        # 11. Verify response correctness

        assert analysis.objective == "cost_per_outcome"
        assert analysis.historical_spend_usd == 90
        assert analysis.confirmed_outcomes == 15
        assert analysis.secondary_limit_pct == 10

        assert (
            analysis.secondary_metric
            == "seven_day_uninstall_rate"
        )

        print("\nSMOKE TEST PASSED")

        # 12. Generate aggregated usage summary

        print("\nUSAGE SUMMARY")
        print("=" * 60)

        summary = tracker.get_summary()

        print(
            summary.model_dump_json(indent=2)
        )

        # 13. Generate Markdown report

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

    finally:

        # 14. Release API client resources

        client.close()


if __name__ == "__main__":
    main()
