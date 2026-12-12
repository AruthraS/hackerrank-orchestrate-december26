from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class MarketingRequest(BaseModel):
    case_id: str
    campaign_id: str
    question: str

    as_of: date
    decision_deadline: date

    budget_usd: float = Field(ge=0)

    objective: str
    success_event: str

    outcome_value_usd: float | None = None
    incentive_cost_usd: float | None = None

    secondary_metric: str
    secondary_operator: Literal["<=", ">=", "<", ">", "=", "=="]
    secondary_limit_pct: float
