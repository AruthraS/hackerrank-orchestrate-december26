import json

from collections import defaultdict
from pathlib import Path
from threading import RLock
from uuid import uuid4

from schemas.usage import (
    ModelPricing,
    TokenUsage,
    UsageRecord,
    UsageSummary,
)


class UsageTracker:

    def __init__(
        self,
        output_path: Path,
        pricing_path: Path | None = None,
        run_id: str | None = None,
    ):

        self.output_path = Path(output_path)

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.run_id = run_id or str(uuid4())

        self._lock = RLock()

        self._records: list[UsageRecord] = []

        self.pricing = self.load_pricing(
            pricing_path
        )

    @staticmethod
    def load_pricing(
        pricing_path: Path | None,
    ) -> dict:

        if pricing_path is None:
            return {}

        path = Path(pricing_path)

        if not path.exists():
            return {}

        raw = json.loads(
            path.read_text(encoding="utf-8")
        )

        return {
            provider: {
                model: ModelPricing.model_validate(data)
                for model, data in models.items()
            }
            for provider, models in raw.items()
        }

    @staticmethod
    def normalize_model(model: str) -> str:

        return model.removeprefix("models/")

    @staticmethod
    def extract_google_usage(
        response,
    ) -> TokenUsage | None:

        metadata = getattr(
            response,
            "usage_metadata",
            None,
        )

        if metadata is None:
            return None

        def count(name):

            return int(
                getattr(metadata, name, None) or 0
            )

        return TokenUsage(
            input_tokens=count(
                "prompt_token_count"
            ),
            output_tokens=count(
                "candidates_token_count"
            ),
            reasoning_tokens=count(
                "thoughts_token_count"
            ),
            cached_input_tokens=count(
                "cached_content_token_count"
            ),
            tool_use_tokens=count(
                "tool_use_prompt_token_count"
            ),
            total_tokens=count(
                "total_token_count"
            ),
        )

    def calculate_cost(
        self,
        provider: str,
        model: str,
        tokens: TokenUsage | None,
    ) -> float | None:

        if tokens is None:
            return None

        model = self.normalize_model(model)

        pricing = self.pricing.get(
            provider, {}
        ).get(model)

        if pricing is None:
            return None

        if (
            tokens.cached_input_tokens
            > tokens.input_tokens
        ):
            return None

        # Do not estimate tool-token costs without
        # verified provider-specific billing rules.
        if tokens.tool_use_tokens > 0:
            return None

        uncached_tokens = (
            tokens.input_tokens
            - tokens.cached_input_tokens
        )

        cost = (
            uncached_tokens
            * pricing.input_per_million_usd
        )

        if tokens.cached_input_tokens > 0:

            if (
                pricing.cached_input_per_million_usd
                is None
            ):
                return None

            cost += (
                tokens.cached_input_tokens
                * pricing.cached_input_per_million_usd
            )

        cost += (
            tokens.output_tokens
            * pricing.output_per_million_usd
        )

        if tokens.reasoning_tokens > 0:

            if (
                pricing.reasoning_per_million_usd
                is None
            ):
                return None

            cost += (
                tokens.reasoning_tokens
                * pricing.reasoning_per_million_usd
            )

        return cost / 1_000_000

    def append(
        self,
        record: UsageRecord,
    ) -> UsageRecord:

        if record.run_id != self.run_id:
            raise ValueError("Run ID mismatch.")

        with self._lock:

            with self.output_path.open(
                "a",
                encoding="utf-8",
            ) as file:

                file.write(
                    record.model_dump_json() + "\n"
                )

            self._records.append(record)

        return record

    def record_success(
        self,
        *,
        case_id: str,
        task: str,
        provider: str,
        model: str,
        tokens: TokenUsage | None,
        latency_ms: float,
        attempt: int = 1,
    ) -> UsageRecord:

        record = UsageRecord(
            run_id=self.run_id,
            case_id=case_id,
            task=task,
            provider=provider,
            model=self.normalize_model(model),
            status="success",
            attempt=attempt,
            latency_ms=latency_ms,
            tokens=tokens,
            estimated_cost_usd=self.calculate_cost(
                provider,
                model,
                tokens,
            ),
        )

        return self.append(record)

    def record_failure(
        self,
        *,
        case_id: str,
        task: str,
        provider: str,
        model: str,
        error: Exception,
        latency_ms: float,
        attempt: int = 1,
        tokens: TokenUsage | None = None,
    ) -> UsageRecord:

        record = UsageRecord(
            run_id=self.run_id,
            case_id=case_id,
            task=task,
            provider=provider,
            model=self.normalize_model(model),
            status="failed",
            attempt=attempt,
            latency_ms=latency_ms,
            tokens=tokens,
            estimated_cost_usd=self.calculate_cost(
                provider,
                model,
                tokens,
            ),
            error_type=type(error).__name__,
        )

        return self.append(record)

    def record_cache_hit(
        self,
        *,
        case_id: str,
        task: str,
        provider: str,
        model: str,
    ) -> UsageRecord:

        record = UsageRecord(
            run_id=self.run_id,
            case_id=case_id,
            task=task,
            provider=provider,
            model=self.normalize_model(model),
            status="cache_hit",
            tokens=TokenUsage(),
            estimated_cost_usd=0.0,
        )

        return self.append(record)

    @property
    def records(self) -> list[UsageRecord]:

        with self._lock:
            return list(self._records)

    @staticmethod
    def load_records(
        path: Path,
        run_id: str | None = None,
    ) -> list[UsageRecord]:

        path = Path(path)

        if not path.exists():
            return []

        records = []

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:

            for line in file:

                if not line.strip():
                    continue

                record = UsageRecord.model_validate_json(
                    line
                )

                if (
                    run_id is None
                    or record.run_id == run_id
                ):
                    records.append(record)

        return records

    @staticmethod
    def summarize(
        records: list[UsageRecord],
    ) -> UsageSummary:

        summary = UsageSummary()

        summary.total_records = len(records)

        summary.unique_cases = len({
            record.case_id
            for record in records
        })

        for record in records:

            if record.status == "cache_hit":

                summary.cache_hits += 1

                continue

            summary.api_calls += 1

            summary.total_latency_ms += (
                record.latency_ms
            )

            if record.attempt > 1:
                summary.retry_calls += 1

            if record.status == "success":

                summary.successful_calls += 1

            else:

                summary.failed_calls += 1

            if record.tokens is None:

                summary.missing_usage_calls += 1

            else:

                tokens = record.tokens

                summary.input_tokens += (
                    tokens.input_tokens
                )

                summary.output_tokens += (
                    tokens.output_tokens
                )

                summary.reasoning_tokens += (
                    tokens.reasoning_tokens
                )

                summary.cached_input_tokens += (
                    tokens.cached_input_tokens
                )

                summary.tool_use_tokens += (
                    tokens.tool_use_tokens
                )

                summary.total_tokens += (
                    tokens.total_tokens
                )

            if record.estimated_cost_usd is None:

                summary.unknown_cost_calls += 1

            else:

                summary.known_cost_usd += (
                    record.estimated_cost_usd
                )

        if summary.api_calls > 0:

            summary.average_latency_ms = (
                summary.total_latency_ms
                / summary.api_calls
            )

        if summary.unknown_cost_calls == 0:

            summary.estimated_total_cost_usd = (
                summary.known_cost_usd
            )

        return summary

    def get_summary(self) -> UsageSummary:

        return self.summarize(self.records)

    @classmethod
    def group_by(
        cls,
        records: list[UsageRecord],
        field: str,
    ) -> dict[str, UsageSummary]:

        if field not in {
            "case_id",
            "task",
            "provider",
            "model",
        }:
            raise ValueError(
                f"Unsupported grouping: {field}"
            )

        groups = defaultdict(list)

        for record in records:

            key = getattr(record, field)

            if field == "model":

                key = (
                    f"{record.provider}/{record.model}"
                )

            groups[key].append(record)

        return {
            key: cls.summarize(items)
            for key, items in sorted(groups.items())
        }
