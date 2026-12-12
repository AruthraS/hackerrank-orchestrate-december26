import json

from google import genai
from google.genai import types

from pydantic import BaseModel

from config import settings


class MarketingAnalysis(BaseModel):

    objective: str
    historical_spend_usd: float
    confirmed_outcomes: int
    secondary_metric: str
    secondary_limit_pct: float


def main():

    if not settings.google_api_key:

        raise RuntimeError(
            "GOOGLE_API_KEY is missing."
        )

    client = genai.Client(
        api_key=settings.google_api_key
    )

    try:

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

        response = client.models.generate_content(
            model=settings.reasoning_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json",
                response_schema=MarketingAnalysis,
            ),
        )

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

        print("\nUSAGE METADATA")
        print("=" * 60)

        usage = response.usage_metadata

        if usage is not None:

            print(
                usage.model_dump_json(indent=2)
            )

        else:

            print("Usage metadata unavailable.")

        assert analysis.objective == "cost_per_outcome"
        assert analysis.historical_spend_usd == 90
        assert analysis.confirmed_outcomes == 15
        assert analysis.secondary_limit_pct == 10

        assert (
            analysis.secondary_metric
            == "seven_day_uninstall_rate"
        )

        print("\nSMOKE TEST PASSED")

    finally:

        client.close()


if __name__ == "__main__":
    main()
