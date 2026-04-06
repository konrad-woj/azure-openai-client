"""Shared exceptions for the GPT API tools layer."""

from __future__ import annotations

from typing import Any


class MaxTokensExceededError(Exception):
    """Raised when the model's response is truncated because max_tokens was reached."""

    def __init__(self, message: str, max_tokens: int | None = None, attempts: int = 1):
        self.max_tokens = max_tokens
        self.attempts = attempts
        super().__init__(message)


class ContentFilterError(Exception):
    """Raised when Azure content filter blocks a structured output response.

    Carries the raw content_filter_results from the API choice so callers can
    format the error message themselves (e.g. via
    create_error_message_from_content_filter_result_dict).
    """

    def __init__(self, content_filter_results: Any):
        self.content_filter_results = content_filter_results
        super().__init__("Response blocked by Azure content filter.")


class ModelRefusalError(Exception):
    """Raised when the model refuses to produce a structured output response.

    Carries the refusal string from choice.message.refusal.
    """

    def __init__(self, refusal: str):
        self.refusal = refusal
        super().__init__(f"Model refused to respond: {refusal}")


class MalformedResponseError(Exception):
    """Raised when the API returns an unexpected response type instead of a ChatCompletion.

    Azure Front Door can occasionally return HTTP 200 with a non-JSON body (e.g. an
    HTML error page during a service blip).  The openai SDK then falls back to
    ``response.text`` — a plain ``str``.  This error is transient and retryable.
    """

    def __init__(self, response: Any):
        self.response = response
        super().__init__(
            f"Unexpected API response type {type(response).__name__!r} — expected ChatCompletion. Value: {response!r}"
        )
