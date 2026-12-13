class LLMError(Exception):
    """Base exception for LLM operations."""


class LLMConfigurationError(LLMError):
    """Invalid model or client configuration."""


class LLMResponseError(LLMError):
    """Empty or invalid structured model response."""


class LLMRequestError(LLMError):
    """Non-retryable API request failure."""


class LLMRetryExhaustedError(LLMError):
    """All configured API attempts have failed."""
