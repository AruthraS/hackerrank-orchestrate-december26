from engine.evidence import evidence_engine
from schemas.request import MarketingRequest


class PerformanceTool:

    def __init__(self, engine=evidence_engine):
        self.engine = engine

    def run(self, request: MarketingRequest) -> list[dict]:

        evidence = self.engine.analyze(request)

        return [
            item.model_dump(mode="json")
            for item in evidence
        ]


performance_tool = PerformanceTool()
