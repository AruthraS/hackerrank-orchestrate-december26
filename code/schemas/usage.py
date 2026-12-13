from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class TokenUsage(BaseModel):

    input_tokens: int = Field(default=0, ge=0)

    output_tokens: int = Field(default=0, ge=0)

    reasoning_tokens: int = Field(default=0, ge=0)

    cached_input_tokens: int = Field(default=0, ge=0)

    tool_use_tokens: int = Field(default=0, ge=0)

    total_tokens: int = Field(default=0, ge=0)


class ModelPricing(BaseModel):

    input_per_million_usd: float = Field(ge=0)

    output_per_million_usd: float = Field(ge=0)

    cached_input_per_million_usd: float | None = Field(
        default=None,
        ge=0,
    )

    reasoning_per_million_usd: float | None = Field(
        default=None,
        ge=0,
    )


class UsageRecord(BaseModel):

    record_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    run_id: str

    case_id: str

    task: str

    provider: str

    model: str

    status: Literal[
        "success",
        "failed",
        "cache_hit",
    ]

    attempt: int = Field(default=1, ge=1)

    latency_ms: float = Field(default=0, ge=0)

    tokens: TokenUsage | None = None

    estimated_cost_usd: float | None = None

    error_type: str | None = None


class UsageSummary(BaseModel):

    total_records: int = 0

    api_calls: int = 0

    successful_calls: int = 0

    failed_calls: int = 0

    cache_hits: int = 0

    retry_calls: int = 0

    unique_cases: int = 0

    input_tokens: int = 0

    output_tokens: int = 0

    reasoning_tokens: int = 0

    cached_input_tokens: int = 0

    tool_use_tokens: int = 0

    total_tokens: int = 0

    known_cost_usd: float = 0

    unknown_cost_calls: int = 0

    missing_usage_calls: int = 0

    estimated_total_cost_usd: float | None = None

    total_latency_ms: float = 0

    average_latency_ms: float = 0
