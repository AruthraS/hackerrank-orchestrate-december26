from engine.constraints import constraint_engine

from schemas.request import MarketingRequest
from schemas.evidence import PerformanceEvidence


class EligibilityTool:

    def __init__(self, engine=constraint_engine):
        self.engine = engine

    def run(
        self,
        request: MarketingRequest,
        performances: list[PerformanceEvidence] | None = None,
    ) -> list[dict]:

        candidates = self.engine.analyze(
            request,
            performances,
        )

        return [
            candidate.model_dump(mode="json")
            for candidate in candidates
        ]


eligibility_tool = EligibilityTool()
