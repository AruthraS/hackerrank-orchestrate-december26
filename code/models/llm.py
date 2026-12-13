import asyncio
import random

from time import perf_counter
from typing import TypeVar

import httpx

from google import genai
from google.genai import types, errors

from pydantic import BaseModel, ValidationError

from config import settings

from models.usage_tracker import UsageTracker

from models.exceptions import (
    LLMConfigurationError,
    LLMResponseError,
    LLMRequestError,
    LLMRetryExhaustedError,
)


T = TypeVar("T", bound=BaseModel)


class LLMClient:

    RETRYABLE_STATUS_CODES = {
        408,
        429,
        500,
        502,
        503,
        504,
    }

    def __init__(
        self,
        usage_tracker: UsageTracker,
        model: str | None = None,
        api_key: str | None = None,
        max_retries: int | None = None,
        max_concurrent_requests: int | None = None,
        base_delay: float = 1.0,
        max_delay: float = 30.0,
        client=None,
    ):

        self.usage_tracker = usage_tracker

        self.provider = "google"

        self.model = (
            model or settings.reasoning_model
        )

        self.max_retries = (
            settings.max_retries
            if max_retries is None
            else max_retries
        )

        concurrency = (
            settings.max_concurrent_requests
            if max_concurrent_requests is None
            else max_concurrent_requests
        )

        if self.max_retries < 0:

            raise LLMConfigurationError(
                "max_retries cannot be negative."
            )

        if concurrency < 1:

            raise LLMConfigurationError(
                "Concurrency must be at least one."
            )

        if base_delay < 0 or max_delay < base_delay:

            raise LLMConfigurationError(
                "Invalid retry delay configuration."
            )

        self.base_delay = base_delay

        self.max_delay = max_delay

        self.semaphore = asyncio.Semaphore(
            concurrency
        )

        self._owns_client = client is None

        if client is not None:

            # Dependency injection for unit tests.
            self.client = client

        else:

            key = api_key or settings.google_api_key

            if not key:

                raise LLMConfigurationError(
                    "GOOGLE_API_KEY is missing."
                )

            self.client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(
                    timeout=60_000,
                    retry_options=types.HttpRetryOptions(
                        attempts=1,
                    ),
                ),
            )

        self.async_client = self.client.aio

    @classmethod
    def is_retryable(
        cls,
        error: Exception,
    ) -> bool:

        if isinstance(
            error,
            (
                TimeoutError,
                ConnectionError,
                httpx.TransportError,
                LLMResponseError,
                ValidationError,
            ),
        ):
            return True

        if isinstance(error, errors.APIError):

            return (
                error.code
                in cls.RETRYABLE_STATUS_CODES
            )

        return False

    def calculate_retry_delay(
        self,
        attempt: int,
    ) -> float:

        delay = min(
            self.max_delay,
            self.base_delay * (2 ** (attempt - 1)),
        )

        # Jitter avoids synchronized retries.
        return min(
            self.max_delay,
            delay + random.uniform(0, delay * 0.25),
        )

    async def generate_structured(
        self,
        *,
        case_id: str,
        task: str,
        prompt: str,
        response_schema: type[T],
        model: str | None = None,
        temperature: float = 0.0,
        system_instruction: str | None = None,
    ) -> T:

        selected_model = model or self.model

        if not prompt.strip():

            raise LLMConfigurationError(
                "Prompt cannot be empty."
            )

        config = types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=response_schema,
            system_instruction=system_instruction,
        )

        # max_retries=3 means:
        # one initial attempt + three retries.
        max_attempts = self.max_retries + 1

        for attempt in range(1, max_attempts + 1):

            response = None

            # Only active API requests occupy a slot.
            # Retry backoff happens outside the semaphore.
            async with self.semaphore:

                started = perf_counter()

                try:

                    response = (
                        await self.async_client.models
                        .generate_content(
                            model=selected_model,
                            contents=prompt,
                            config=config,
                        )
                    )

                except Exception as error:

                    latency_ms = (
                        perf_counter() - started
                    ) * 1000

                    api_error = error

                else:

                    latency_ms = (
                        perf_counter() - started
                    ) * 1000

                    api_error = None

            if api_error is not None:

                self.usage_tracker.record_failure(
                    case_id=case_id,
                    task=task,
                    provider=self.provider,
                    model=selected_model,
                    error=api_error,
                    latency_ms=latency_ms,
                    attempt=attempt,
                )

                failure = api_error

            else:

                tokens = (
                    self.usage_tracker
                    .extract_google_usage(response)
                )

                try:

                    if not response.text:

                        raise LLMResponseError(
                            "Model returned an empty response."
                        )

                    result = (
                        response_schema.model_validate_json(
                            response.text
                        )
                    )

                except (
                    ValidationError,
                    LLMResponseError,
                ) as error:

                    # The API generated tokens even
                    # though its response was invalid.
                    self.usage_tracker.record_failure(
                        case_id=case_id,
                        task=task,
                        provider=self.provider,
                        model=selected_model,
                        error=error,
                        latency_ms=latency_ms,
                        attempt=attempt,
                        tokens=tokens,
                    )

                    failure = error

                else:

                    self.usage_tracker.record_success(
                        case_id=case_id,
                        task=task,
                        provider=self.provider,
                        model=selected_model,
                        tokens=tokens,
                        latency_ms=latency_ms,
                        attempt=attempt,
                    )

                    return result

            if not self.is_retryable(failure):

                raise LLMRequestError(
                    f"Non-retryable model failure: "
                    f"{type(failure).__name__}"
                ) from failure

            if attempt == max_attempts:

                raise LLMRetryExhaustedError(
                    f"Model request failed after "
                    f"{max_attempts} attempts."
                ) from failure

            delay = self.calculate_retry_delay(
                attempt
            )

            await asyncio.sleep(delay)

        raise LLMRetryExhaustedError(
            "Model request did not complete."
        )

    async def aclose(self):

        if self._owns_client:

            try:

                await self.async_client.aclose()

            finally:

                self.client.close()

    async def __aenter__(self):

        return self

    async def __aexit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        await self.aclose()
