"""Async Azure OpenAI client with rate limiting and error handling.

Usage (single free-form call):
    from azure_openai_client import llm
    result = await llm().chat(deployment="gpt-4.1", messages=[...])

Usage (single structured call):
    from azure_openai_client import llm
    result = await llm().parse(
        deployment="gpt-4o",
        messages=[...],
        response_format=MyPydanticModel,
    )
    # result is already a MyPydanticModel instance

Usage (batch structured):
    from azure_openai_client import llm
    results = await llm().batch_parse(
        [{"deployment": ..., "messages": [...]}, ...],
        response_format=MyPydanticModel,
    )

Configuration (environment variables):
    AZURE_ENDPOINT         — Azure OpenAI endpoint URL (required)
    OPENAI_API_KEY         — Azure OpenAI API key (required)
    OPENAI_API_VERSION     — API version, e.g. "2025-01-01-preview" (required)
    DOMAIN_SYSTEM_PROMPT   — System prompt prepended to every request (optional)
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import random
from typing import Any, TypeVar

from logger import get_logger
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncAzureOpenAI,
    AuthenticationError,
    BadRequestError,
    RateLimitError,
)
from openai.types.chat import ChatCompletion
from pydantic import BaseModel

from azure_openai_client.exceptions import (
    ContentFilterError,
    MalformedResponseError,
    MaxTokensExceededError,
    ModelRefusalError,
)
from azure_openai_client.models import ChatRequest, ParseRequest

T = TypeVar("T", bound=BaseModel)

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Configuration read from environment variables
# ---------------------------------------------------------------------------

_AZURE_ENDPOINT: str = os.environ.get("AZURE_ENDPOINT", "")
_OPENAI_API_KEY: str = os.environ.get("OPENAI_API_KEY", "")
_OPENAI_API_VERSION: str = os.environ.get("OPENAI_API_VERSION", "")
_DOMAIN_SYSTEM_PROMPT: str = os.environ.get("DOMAIN_SYSTEM_PROMPT", "")


# TODO: Move pricing to yaml?
_PRICE_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "o4-mini": (1.10, 4.40),
    "gpt-5": (10.00, 30.00),
    "gpt-5-mini": (2.00, 8.00),
    "gpt-5-nano": (0.50, 2.00),
}


class AsyncAzureOpenAIClient:
    """Async client for Azure OpenAI.

    Features:
    - Concurrency control via asyncio.Semaphore to respect Azure quotas.
    - Automatic retries with exponential backoff and jitter for transient API errors.
    - Specialized handling for max_tokens truncation: retries with incrementally higher temperature.
    - Structured output parsing with beta.chat.completions.parse and error handling for content filter and model refusal.
    """

    DEFAULT_CONCURRENCY: int = 50

    _instance: AsyncAzureOpenAIClient | None = None

    def __init__(
        self,
        max_concurrency: int = DEFAULT_CONCURRENCY,
        *,
        timeout: float = 300.0,
        max_retries: int = 6,
        retry_base_delay: float = 1.0,
        retry_jitter: float = 0.1,
        max_tokens_retries: int = 2,
        temperature_increment: float = 0.1,
        max_temperature: float = 1.2,
    ) -> None:
        """
        Init the client with concurrency and retry settings.

        Args:
            max_concurrency: Max simultaneous API calls; adjust based on your Azure quota and workload.
            timeout: HTTP timeout in seconds for each API call. Increase for reasoning models or large outputs.
            max_retries: Max attempts for transient API errors (e.g. network issues, rate limits).
            retry_base_delay: Base delay in seconds for retry backoff (doubles each attempt).
            retry_jitter: Percentage jitter to prevent thundering herd (e.g. 0.1 for ±10%).
            max_tokens_retries: Max attempts for MAX_TOKENS error which sometimes is triggered by
                infinite loops of generated content. Only applies to chat() method, not parse(), since
                truncated structured output cannot be recovered by adjusting temperature.
            temperature_increment: Amount to increase temperature on each max_tokens retry to encourage
                different token selection to fix the generation loop.
            max_temperature: Upper bound for temperature when retrying after max_tokens truncation.
        """
        self._max_concurrency = max_concurrency
        self._semaphores: dict[int, asyncio.Semaphore] = {}
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay
        self._retry_jitter = retry_jitter
        self._max_tokens_retries = max_tokens_retries
        self._temperature_increment = temperature_increment
        self._max_temperature = max_temperature
        self._client = AsyncAzureOpenAI(
            azure_endpoint=_AZURE_ENDPOINT,
            api_key=_OPENAI_API_KEY,
            api_version=_OPENAI_API_VERSION,
            max_retries=0,  # Retries are handled manually
            timeout=timeout,
        )

    @classmethod
    def get_instance(
        cls,
        max_concurrency: int = DEFAULT_CONCURRENCY,
        *,
        timeout: float = 300.0,
    ) -> AsyncAzureOpenAIClient:
        if cls._instance is None:
            cls._instance = cls(max_concurrency, timeout=timeout)
        else:
            if max_concurrency != cls.DEFAULT_CONCURRENCY:
                log.warning(
                    "Singleton already created; max_concurrency ignored.",
                    max_concurrency=max_concurrency,
                )
        return cls._instance

    def _get_semaphore(self) -> asyncio.Semaphore:
        """Return the Semaphore for the currently running event loop.

        Each event loop gets its own Semaphore so that the singleton can be
        safely shared across Streamlit user sessions, which each run in a
        separate thread with a separate event loop.  asyncio.Semaphore in
        Python 3.10 lazily binds to the first loop that contends it, so
        reusing one Semaphore across loops causes RuntimeError.
        """
        loop_id = id(asyncio.get_running_loop())
        if loop_id not in self._semaphores:
            self._semaphores[loop_id] = asyncio.Semaphore(self._max_concurrency)
        return self._semaphores[loop_id]

    @staticmethod
    def _prepend_domain_system_prompt(
        messages: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        if any(m.get("role") == "system" for m in messages):
            return messages
        return [{"role": "system", "content": _DOMAIN_SYSTEM_PROMPT}, *list(messages)]

    async def chat(
        self,
        deployment: str,
        messages: list[dict[str, str]],
        **kwargs: Any,
    ) -> ChatCompletion:
        """Single chat completion, semaphore-guarded with automatic retry.

        Args:
            deployment: Deployment name
            messages: List of messages sent by the chat

        Returns:
            ChatCompletion response from the API

        Raises:
            MalformedResponseError: Azure returned a non-JSON response (e.g. HTML error page).
            ContentFilterError: Azure content filter blocked the response.
            MaxTokensExceededError: Output was truncated (finish_reason='length').
        """
        messages = self._prepend_domain_system_prompt(messages)
        current_temperature: float | None = kwargs.get("temperature")

        for attempt in range(self._max_tokens_retries + 1):
            async with self._get_semaphore():
                response = await self._with_retry(
                    self._validated_call(self._client.chat.completions.create),
                    model=deployment,
                    messages=messages,
                    **kwargs,
                )
            self._log_usage(response, deployment)

            if not self._is_length_truncated(response):
                return response

            current_temperature = self._handle_length_truncation(kwargs, current_temperature, attempt, deployment)
            kwargs["temperature"] = current_temperature

        raise RuntimeError(  # pragma: no cover
            "Unreachable: max-tokens retry loop exhausted without returning or raising"
        )

    async def batch(self, requests: list[ChatRequest]) -> list[ChatCompletion | BaseException]:
        """Run many chat completions concurrently, preserving input order.

        Args:
            requests: List of Chat Requests where deployment and messages keys are required,
                and all other keys forwarded as kwargs to :meth:`chat`.

        Returns:
            List of ChatCompletion responses or exceptions, in input order.
        """
        tasks = [
            self.chat(
                deployment=r["deployment"],
                messages=r["messages"],
                **{k: v for k, v in r.items() if k not in ("deployment", "messages")},
            )
            for r in requests
        ]
        # TODO: Add token cost aggregation.
        return list(await asyncio.gather(*tasks, return_exceptions=True))

    async def parse(
        self,
        deployment: str,
        messages: list[dict[str, str]],
        response_format: type[T],
        **kwargs: Any,
    ) -> T:
        """Structured output call — returns a validated Pydantic instance.

        Args:
            deployment: Azure OpenAI deployment name.
            messages: Conversation messages.
            response_format: Pydantic model class that defines the expected schema.
            **kwargs: Additional parameters forwarded to the API
                      (e.g. ``temperature``, ``max_completion_tokens``, ``seed``).

        Returns:
            A validated instance of ``response_format``.

        Raises:
            MalformedResponseError: Azure returned a non-JSON response (e.g. HTML error page).
            ContentFilterError: Azure content filter blocked the response.
            MaxTokensExceededError: Output was truncated (finish_reason='length').
            ModelRefusalError: Model refused to produce a structured response.
            ValueError: Unexpected finish_reason returned by the API.
        """
        messages = self._prepend_domain_system_prompt(messages)
        async with self._get_semaphore():
            chat = await self._with_retry(
                self._validated_call(self._client.beta.chat.completions.parse),
                model=deployment,
                messages=messages,
                response_format=response_format,
                **kwargs,
            )
        self._log_usage(chat, deployment)
        self._check_parse_result(chat.choices[0])
        return chat.choices[0].message.parsed

    async def batch_parse(
        self,
        requests: list[ParseRequest],
        response_format: type[T],
    ) -> list[T | BaseException]:
        """Run many structured parse calls concurrently, preserving input order.

        Args:
            requests: List of dicts with required ``deployment`` and ``messages`` keys;
                      all other keys forwarded as kwargs to :meth:`parse`.
            response_format: Pydantic model class shared by all requests.

        Returns:
            List of ``response_format`` instances or exceptions, in input order.
        """
        tasks = [
            self.parse(
                deployment=r["deployment"],
                messages=r["messages"],
                response_format=response_format,
                **{k: v for k, v in r.items() if k not in ("deployment", "messages")},
            )
            for r in requests
        ]
        return list(await asyncio.gather(*tasks, return_exceptions=True))

    async def embed(self, text: str, deployment: str) -> list[float]:
        """Return the embedding vector for *text*.

        Args:
            text: Input text to embed.
            deployment: Azure OpenAI embedding deployment name.

        Returns:
            Embedding vector as a list of floats.
        """
        async with self._get_semaphore():
            response = await self._with_retry(
                self._client.embeddings.create,
                input=text,
                model=deployment,
            )
        return response.data[0].embedding

    async def close(self) -> None:
        await self._client.close()
        AsyncAzureOpenAIClient._instance = None

    async def __aenter__(self) -> AsyncAzureOpenAIClient:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    def _validated_call(self, fn: Any) -> Any:
        """Wrap an API coroutine function to raise MalformedResponseError on non-ChatCompletion results.

        Azure Front Door can occasionally return HTTP 200 with a non-JSON body (e.g. an
        HTML error page during a service blip).  The openai SDK then falls back to
        ``response.text`` — a plain ``str`` — instead of a ``ChatCompletion``.  Raising
        ``MalformedResponseError`` from inside the wrapper means ``_with_retry`` treats
        it as a retryable transient error, identical to a connection failure.
        """

        async def _call(**kw: Any) -> Any:
            result = await fn(**kw)
            if not hasattr(result, "choices"):
                raise MalformedResponseError(result)
            return result

        return _call

    @staticmethod
    def _is_length_truncated(response: ChatCompletion) -> bool:
        """Return True when the model hit the token limit (finish_reason='length')."""
        return bool(response.choices and response.choices[0].finish_reason == "length")

    @staticmethod
    def _is_content_filter_error(e: BadRequestError) -> bool:
        """Return True when *e* is an Azure content-filter rejection.

        Azure nests the error code as ``body["error"]["code"]`` rather than at the
        top level ``body["code"]`` that the openai SDK exposes via
        ``BadRequestError.code``.  Both layouts are checked so the guard works
        regardless of which format the endpoint returns.
        """
        if getattr(e, "code", None) == "content_filter":
            return True
        body = getattr(e, "body", None)
        if isinstance(body, dict):
            error = body.get("error", {})
            if isinstance(error, dict) and error.get("code") == "content_filter":
                return True
        return False

    def _handle_length_truncation(
        self,
        kwargs: dict[str, Any],
        current_temperature: float | None,
        attempt: int,
        deployment: str,
    ) -> float:
        """Return incremented temperature for the next retry, or raise MaxTokensExceededError."""
        max_tokens = kwargs.get("max_tokens") or kwargs.get("max_completion_tokens")

        if attempt < self._max_tokens_retries and current_temperature is not None:
            new_temp = min(current_temperature + self._temperature_increment, self._max_temperature)
            log.warning(
                "Response truncated (finish_reason='length', max_tokens=%s, deployment=%s). "
                "Retrying with temperature=%.2f [attempt %d/%d].",
                max_tokens,
                deployment,
                new_temp,
                attempt + 1,
                self._max_tokens_retries,
            )
            return new_temp

        temp_note = f" with temperature up to {current_temperature:.2f}" if current_temperature is not None else ""
        log.error(
            "Response still truncated after %d attempt(s), max_tokens=%s, deployment=%s. "
            "Consider increasing max_tokens.",
            attempt + 1,
            max_tokens,
            deployment,
        )
        raise MaxTokensExceededError(
            f"Model response truncated (finish_reason='length'): output hit the max_tokens limit "
            f"(max_tokens={max_tokens}). Still incomplete after {attempt + 1} attempt(s)"
            f"{temp_note}. Consider increasing the max_tokens parameter.",
            max_tokens=max_tokens,
            attempts=attempt + 1,
        )

    @staticmethod
    def _check_parse_result(choice: Any) -> None:
        """Validate finish_reason and refusal on a structured output choice.

        Raises:
            ContentFilterError: ``finish_reason='content_filter'``.
            MaxTokensExceededError: ``finish_reason='length'``.
            ModelRefusalError: ``finish_reason='stop'`` but ``message.refusal`` is set.
            ValueError: Any other unexpected finish_reason.
        """
        reason = choice.finish_reason.lower()
        if reason == "content_filter":
            raise ContentFilterError(getattr(choice, "content_filter_results", None))
        if reason == "length":
            raise MaxTokensExceededError(
                "Structured output truncated (finish_reason='length'). Increase max_completion_tokens.",
                max_tokens=None,
                attempts=1,
            )
        if reason != "stop":
            raise ValueError(f"Unexpected finish_reason from structured output: {choice.finish_reason!r}")
        if getattr(choice.message, "refusal", None):
            raise ModelRefusalError(choice.message.refusal)

    async def _with_retry(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Call ``fn`` with automatic retry for transient API errors."""
        for attempt in range(self._max_retries):
            try:
                return await fn(*args, **kwargs)
            except asyncio.CancelledError:
                raise
            except BadRequestError as e:
                e_str = str(e)
                # Some models reject legacy or unsupported parameters.  Apply all
                # applicable fixes in one pass, then retry with a single continue.
                fixed = False
                # Some newer models (e.g. GPT-5-mini) require ``max_completion_tokens``
                # instead of the legacy ``max_tokens``.
                if (
                    "max_tokens" in kwargs
                    and "max_completion_tokens" not in kwargs
                    and "max_tokens" in e_str
                    and "max_completion_tokens" in e_str
                ):
                    log.info("Model rejected 'max_tokens'; retrying with 'max_completion_tokens'.")
                    kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
                    fixed = True
                # Some newer models (e.g. GPT-5-mini) only accept the default temperature
                # and reject any explicit value.
                if "temperature" in kwargs and "temperature" in e_str and "unsupported_value" in e_str:
                    log.info(
                        "Model rejected 'temperature=%s'; retrying without it.",
                        kwargs["temperature"],
                    )
                    del kwargs["temperature"]
                    fixed = True
                if fixed:
                    continue
                if self._is_content_filter_error(e):
                    body = getattr(e, "body", None)
                    results = (
                        body.get("error", {}).get("innererror", {}).get("content_filter_result")
                        if isinstance(body, dict)
                        else None
                    )
                    raise ContentFilterError(results) from e
                delay = self._retry_delay_or_raise(e, attempt)
                log.warning(
                    "Retrying in %.2fs [attempt %d/%d] after %s: %s",
                    delay,
                    attempt + 1,
                    self._max_retries,
                    type(e).__name__,
                    e,
                )
                await asyncio.sleep(delay)
            except Exception as e:
                delay = self._retry_delay_or_raise(e, attempt)
                log.warning(
                    "Retrying in %.2fs [attempt %d/%d] after %s: %s",
                    delay,
                    attempt + 1,
                    self._max_retries,
                    type(e).__name__,
                    e,
                )
                await asyncio.sleep(delay)

        raise RuntimeError(  # pragma: no cover
            "Unreachable: retry loop exhausted without returning or raising"
        )

    def _retry_delay_or_raise(self, e: Exception, attempt: int) -> float:
        """Return retry delay (seconds) for retryable errors; raise for non-retryable ones."""
        is_last = attempt == self._max_retries - 1

        if isinstance(e, (AuthenticationError, BadRequestError)):
            log.error("Non-retryable error (%s): %s", type(e).__name__, e)
            raise e

        if isinstance(e, RateLimitError):
            if is_last:
                log.error(
                    "Rate limit retries exhausted after %d attempts: %s",
                    self._max_retries,
                    e,
                )
                raise e
            return self._rate_limit_delay(e, attempt)

        if isinstance(e, (APIConnectionError, APITimeoutError, MalformedResponseError)):
            if is_last:
                log.error("%s after %d attempts: %s", type(e).__name__, self._max_retries, e)
                raise e
            return self._backoff_delay(attempt)

        if isinstance(e, APIStatusError):
            if e.status_code in {500, 502, 503, 504}:
                if not is_last:
                    return self._backoff_delay(attempt)
                log.error(
                    "Retryable HTTP %d still failing after %d attempts: %s",
                    e.status_code,
                    self._max_retries,
                    e,
                )
                raise e
            log.error("Non-retryable HTTP %d: %s", e.status_code, e)
            raise e

        raise e  # unknown exception — propagate immediately

    @staticmethod
    def _log_usage(response: Any, deployment: str) -> None:
        """Log token usage and estimated USD cost for a completed request."""
        usage = getattr(response, "usage", None)
        if usage is None:
            return

        prompt_tokens = usage.prompt_tokens or 0
        completion_tokens = usage.completion_tokens or 0
        total_tokens = usage.total_tokens or 0

        reasoning_tokens: int = 0
        with contextlib.suppress(AttributeError):
            reasoning_tokens = usage.completion_tokens_details.reasoning_tokens or 0

        model_name: str = getattr(response, "model", "") or deployment
        extras: dict[str, Any] = {}
        if reasoning_tokens:
            extras["reasoning_tokens"] = reasoning_tokens
        for key, (price_in, price_out) in sorted(_PRICE_PER_1M.items(), key=lambda x: -len(x[0])):
            if key in model_name.lower():
                cost = (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000
                extras["estimated_cost_usd"] = f"${cost:.6f}"
                break

        log.info(
            "usage",
            deployment=deployment,
            model=model_name,
            prompt=prompt_tokens,
            completion=completion_tokens,
            total=total_tokens,
            **extras,
        )

    def _rate_limit_delay(self, e: RateLimitError, attempt: int) -> float:
        """Respect Retry-After header when present; fall back to exponential backoff."""
        retry_after: float | None = None
        with contextlib.suppress(AttributeError, TypeError, ValueError):
            raw = e.response.headers.get("retry-after") or e.response.headers.get("x-ratelimit-reset-requests")
            if raw is not None:
                retry_after = float(raw)
        backoff = self._backoff_delay(attempt)
        return max(backoff, retry_after) if retry_after is not None else backoff

    def _backoff_delay(self, attempt: int) -> float:
        """Exponential backoff with ±jitter to prevent thundering herd."""
        base = self._retry_base_delay * (2**attempt)
        jitter = base * self._retry_jitter * (2 * random.random() - 1)
        return max(0.0, base + jitter)


def llm() -> AsyncAzureOpenAIClient:
    """Return the shared AsyncAzureOpenAIClient singleton, creating it on first call."""
    return AsyncAzureOpenAIClient.get_instance()
