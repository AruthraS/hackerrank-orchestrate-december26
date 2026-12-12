
from pathlib import Path

import pandas as pd

from config import settings
from schemas.request import MarketingRequest


class RequestLoader:

    @staticmethod
    def load(
        path: Path,
    ) -> list[MarketingRequest]:

        df = pd.read_csv(path)

        # Convert pandas NaN values to Python None.
        df = df.astype(object).where(pd.notna(df), None)

        return [
            MarketingRequest.model_validate(record)
            for record in df.to_dict(orient="records")
        ]

    def load_all(self) -> list[MarketingRequest]:
        return self.load(settings.requests_path)

    def load_samples(self) -> list[MarketingRequest]:
        return self.load(settings.sample_requests_path)

    def get_request(
        self,
        case_id: str,
        sample: bool = False,
    ) -> MarketingRequest:

        requests = (
            self.load_samples()
            if sample
            else self.load_all()
        )

        for request in requests:
            if request.case_id == case_id:
                return request

        raise ValueError(f"Unknown case_id: {case_id}")
