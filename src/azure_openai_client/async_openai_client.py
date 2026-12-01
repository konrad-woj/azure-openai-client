"""Async Azure OpenAI client with rate limiting and error handling.

Usage (single free-form call):
    from azure_openai_client import AsyncAzureOpenAIClient
    client = AsyncAzureOpenAIClient()
    result = await client.chat(deployment="gpt-4.1", messages=[...])

Usage (single structured call):
    from azure_openai_client import AsyncAzureOpenAIClient
    client = AsyncAzureOpenAIClient()
    result = await client.parse(
        deployment="gpt-4o",
        messages=[...],
        response_format=MyPydanticModel,
    )
    # result is already a MyPydanticModel instance

Usage (batch structured):
    from azure_openai_client import AsyncAzureOpenAIClient
    client = AsyncAzureOpenAIClient()
    results = await client.batch_parse(
        [{"deployment": ..., "messages": [...]}, ...],
        response_format=MyPydanticModel,
    )

Usage (context manager — recommended for services):
    async with AsyncAzureOpenAIClient() as client:
        result = await client.chat(deployment="gpt-4.1", messages=[...])

Usage (Microsoft Foundry / Azure OpenAI v1 API, explicit configuration):
    client = AsyncAzureOpenAIClient(
        azure_endpoint="https://my-resource.services.ai.azure.com/openai/v1/",
        api_key="...",
    )

Configuration (constructor arguments take precedence over environment variables):
    AZURE_OPENAI_ENDPOINT      — endpoint URL (required), see "Endpoint kinds" below
    AZURE_OPENAI_API_KEY      — API key / inference key (required, unless using AAD)
    AZURE_OPENAI_API_VERSION  — API version, e.g. "2025-01-01-preview" (classic endpoints only)
    DOMAIN_SYSTEM_PROMPT      — System prompt prepended to every request (optional)
    AZURE_USE_AAD             — Set to "true" to use Entra ID token auth (optional)

    Deprecated fallbacks (used when the AZURE_OPENAI_* variables above are unset):
    AZURE_ENDPOINT         — legacy alias for AZURE_OPENAI_ENDPOINT
    OPENAI_API_KEY         — legacy alias for AZURE_OPENAI_API_KEY
    OPENAI_API_VERSION     — legacy alias for AZURE_OPENAI_API_VERSION

Endpoint kinds (detected from the endpoint URL):
    Classic Azure OpenAI ("https://<res>.openai.azure.com/") uses AsyncAzureOpenAI and requires api_version.
    v1 API / Microsoft Foundry (path ends with "/openai/v1") uses AsyncOpenAI and ignores api_version.
    Legacy Foundry Serverless (host ends with ".models.ai.azure.com" or ".inference.ai.azure.com")
    uses AsyncOpenAI with key auth only; parse() is not supported there.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import random
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any, Literal, TypeVar, overload

from logger import get_logger
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncAzureOpenAI,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    RateLimitError,
)
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.completion_usage import CompletionUsage
from pydantic import BaseModel

from azure_openai_client.exceptions import (
    ContentFilterError,
    MalformedResponseError,
    MaxTokensExceededError,
    ModelRefusalError,
)
from azure_openai_client.models import ChatRequest, ParseRequest

if TYPE_CHECKING:
    from azure.identity.aio import DefaultAzureCredential

T = TypeVar("T", bound=BaseModel)

log = get_logger(__name__)

_LEGACY_SERVERLESS_HOST_SUFFIXES = (".models.ai.azure.com", ".inference.ai.azure.com")
_V1_PATH_SUFFIX = "/openai/v1"
_CLASSIC_AAD_SCOPE = "https://cognitiveservices.azure.com/.default"
_V1_AAD_SCOPE = "https://ai.azure.com/.default"


class AsyncAzureOpenAIClient:
    """Async client for Azure OpenAI.

    Features:
    - Concurrency control via asyncio.Semaphore to respect Azure quotas.
    - Automatic retries with exponential backoff and jitter for transient API errors.
    - Specialized handling for max_tokens truncation: retries with incrementally higher temperature.
    - Structured output parsing with beta.chat.completions.parse and error handling for content filter and model refusal.
    """

    DEFAULT_CONCURRENCY: int = 50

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
        frequency_penalty_increment: float = 0.3,
        max_frequency_penalty: float = 1.0,
        domain_system_prompt: str | None = None,
        azure_endpoint: str | None = None,
        api_key: str | None = None,
        api_version: str | None = None,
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
                infinite loops of generated content. Applies to both chat() and parse() — each retry
                is a fresh call with adjusted generation parameters to break the loop.
            temperature_increment: Amount to increase temperature on each max_tokens retry.
                Used when temperature is present in the request kwargs.
            max_temperature: Upper bound for temperature when retrying after max_tokens truncation.
            frequency_penalty_increment: Amount to increase frequency_penalty on each max_tokens retry.
                Used as fallback when temperature is absent (e.g. reasoning models that reject it).
            max_frequency_penalty: Upper bound for frequency_penalty when retrying after max_tokens truncation.
            domain_system_prompt: System prompt prepended to every request that lacks one. When omitted,
                falls back to the DOMAIN_SYSTEM_PROMPT environment variable.
            azure_endpoint: Endpoint URL; its shape selects classic, v1 (Foundry) or legacy serverless mode.
                When omitted, falls back to AZURE_OPENAI_ENDPOINT.
            api_key: API key. When omitted, falls back to AZURE_OPENAI_API_KEY.
            api_version: API version for classic endpoints. When omitted, falls back to AZURE_OPENAI_API_VERSION.

        Raises:
            ValueError: No endpoint is configured, or a classic endpoint has no api_version.
        """
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay
        self._retry_jitter = retry_jitter
        self._max_tokens_retries = max_tokens_retries
        self._temperature_increment = temperature_increment
        self._max_temperature = max_temperature
        self._frequency_penalty_increment = frequency_penalty_increment
        self._max_frequency_penalty = max_frequency_penalty
        self._domain_system_prompt: str = (
            domain_system_prompt if domain_system_prompt is not None else os.environ.get("DOMAIN_SYSTEM_PROMPT", "")
        )
        # TODO: remove the AZURE_ENDPOINT / OPENAI_API_KEY / OPENAI_API_VERSION fallbacks once all dependents migrate.
        self._client, self._is_legacy_serverless, self._credential = self._build_client(
            endpoint=azure_endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT") or os.environ.get("AZURE_ENDPOINT", ""),
            api_key=api_key or os.environ.get("AZURE_OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY", ""),
            api_version=api_version
            or os.environ.get("AZURE_OPENAI_API_VERSION")
            or os.environ.get("OPENAI_API_VERSION", ""),
            use_aad=os.environ.get("AZURE_USE_AAD", "").lower() == "true",
            timeout=timeout,
        )

    @staticmethod
    def _build_client(
        *,
        endpoint: str,
        api_key: str,
        api_version: str,
        use_aad: bool,
        timeout: float,
    ) -> tuple[AsyncAzureOpenAI | AsyncOpenAI, bool, DefaultAzureCredential | None]:
        """Construct the underlying OpenAI HTTP client for the endpoint kind.

        Returns a (client, is_legacy_serverless, credential) tuple; credential is the AAD
        credential to close alongside the client (None unless AAD auth is in use).
        """
        if not endpoint:
            raise ValueError("No endpoint configured: pass azure_endpoint= or set AZURE_OPENAI_ENDPOINT.")
        normalized_endpoint = endpoint.rstrip("/")

        if normalized_endpoint.endswith(_LEGACY_SERVERLESS_HOST_SUFFIXES):
            client = AsyncOpenAI(base_url=normalized_endpoint + "/v1", api_key=api_key, max_retries=0, timeout=timeout)
            return client, True, None

        is_v1 = normalized_endpoint.endswith(_V1_PATH_SUFFIX)
        if not is_v1 and not api_version:
            raise ValueError(
                "No api_version configured for a classic Azure OpenAI endpoint: pass api_version= or set "
                f"AZURE_OPENAI_API_VERSION, or use the v1 API by ending the endpoint with '{_V1_PATH_SUFFIX}/'."
            )

        credential: DefaultAzureCredential | None = None
        token_provider = None
        if use_aad:
            from azure.identity.aio import (  # type: ignore[import-untyped]
                DefaultAzureCredential,
                get_bearer_token_provider,
            )

            credential = DefaultAzureCredential()
            token_provider = get_bearer_token_provider(credential, _V1_AAD_SCOPE if is_v1 else _CLASSIC_AAD_SCOPE)

        if is_v1:
            client = AsyncOpenAI(
                base_url=normalized_endpoint + "/",
                api_key=token_provider or api_key,  # AsyncOpenAI refreshes tokens when given an async provider
                max_retries=0,
                timeout=timeout,
            )
            return client, False, credential

        auth_kwargs: dict[str, Any] = (
            {"azure_ad_token_provider": token_provider} if token_provider else {"api_key": api_key}
        )
        client = AsyncAzureOpenAI(
            azure_endpoint=endpoint,
            api_version=api_version,
            max_retries=0,
            timeout=timeout,
            **auth_kwargs,
        )
        return client, False, credential

    def _prepend_domain_system_prompt(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not self._domain_system_prompt:
            return messages
        if any(m.get("role") == "system" for m in messages):
            return messages
        return [{"role": "system", "content": self._domain_system_prompt}, *messages]

    async def chat(
        self,
        deployment: str,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> ChatCompletion:
        """Single chat completion, semaphore-guarded with automatic retry.

        Args:
            deployment: Azure OpenAI deployment name.
            messages: Conversation messages.
            **kwargs: Additional parameters forwarded to the API
                      (e.g. ``temperature``, ``max_completion_tokens``, ``seed``).

        Returns:
            ChatCompletion response from the API.

        Raises:
            MalformedResponseError: Azure returned a non-JSON response (e.g. HTML error page).
            ContentFilterError: Azure content filter blocked the response.
            MaxTokensExceededError: Output was truncated (finish_reason='length').
        """
        messages = self._prepend_domain_system_prompt(messages)
        current_temperature: float | None = kwargs.get("temperature")

        for attempt in range(self._max_tokens_retries + 1):
            async with self._semaphore:
                response = await self._with_retry(
                    self._validated_call(self._client.chat.completions.create),
                    model=deployment,
                    messages=messages,
                    **kwargs,
                )

            if not self._is_length_truncated(response):
                if self._is_content_filter_response(response):
                    results = getattr(response.choices[0], "content_filter_results", None)
                    log.warning("content_filter_blocked", deployment=deployment)
                    raise ContentFilterError(results)
                return response

            current_temperature = self._handle_length_truncation(kwargs, current_temperature, attempt, deployment)

        raise RuntimeError(  # pragma: no cover
            "Unreachable: max-tokens retry loop exhausted without returning or raising"
        )

    async def stream_chat(
        self,
        deployment: str,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> AsyncGenerator[ChatCompletionChunk]:
        """Stream chat completion tokens as they arrive.

        The semaphore is acquired before the first chunk and released after the
        last one, so concurrent-stream count is bounded by ``max_concurrency``.
        Transient errors on the initial connection are retried using the same
        policy as :meth:`chat`; errors that occur mid-stream propagate immediately.

        If you may stop iterating early, wrap the call in ``contextlib.aclosing`` so the
        HTTP response and semaphore slot are released immediately rather than at garbage
        collection::

            async with contextlib.aclosing(client.stream_chat(deployment, messages)) as stream:
                async for chunk in stream:
                    ...

        Unlike :meth:`chat`, there is no max-tokens temperature retry — the caller
        has already started consuming tokens, so restarting would produce
        duplicates. :exc:`MaxTokensExceededError` and :exc:`ContentFilterError`
        are raised *after* all chunks have been yielded, based on the
        ``finish_reason`` of the final chunk.

        Args:
            deployment: Azure OpenAI deployment name.
            messages: Conversation messages.
            **kwargs: Additional parameters forwarded to the API
                      (e.g. ``temperature``, ``max_completion_tokens``, ``stop``).

        Yields:
            :class:`~openai.types.chat.ChatCompletionChunk` objects as they arrive.

        Raises:
            ContentFilterError: Azure content filter blocked the response
                (raised after all chunks are consumed).
            MaxTokensExceededError: Output was truncated (raised after all chunks
                are consumed).
        """
        messages = self._prepend_domain_system_prompt(messages)

        async with self._semaphore:
            stream = await self._with_retry(
                self._client.chat.completions.create,
                model=deployment,
                messages=messages,
                stream=True,
                **kwargs,
            )
            finish_reason: str | None = None
            async with stream:
                async for chunk in stream:
                    if chunk.choices and chunk.choices[0].finish_reason:
                        finish_reason = chunk.choices[0].finish_reason
                    yield chunk

        if finish_reason == "content_filter":
            log.warning("content_filter_blocked", deployment=deployment)
            raise ContentFilterError(None)
        if finish_reason == "length":
            max_tokens = kwargs.get("max_tokens") or kwargs.get("max_completion_tokens")
            raise MaxTokensExceededError(
                f"Streaming response truncated (finish_reason='length'). "
                f"Increase max_completion_tokens (current: {max_tokens}).",
                max_tokens=max_tokens,
                attempts=1,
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

    @overload
    async def parse(
        self,
        deployment: str,
        messages: list[dict[str, Any]],
        response_format: type[T],
        *,
        include_usage: Literal[False] = False,
        **kwargs: Any,
    ) -> T: ...

    @overload
    async def parse(
        self,
        deployment: str,
        messages: list[dict[str, Any]],
        response_format: type[T],
        *,
        include_usage: Literal[True],
        **kwargs: Any,
    ) -> tuple[T, CompletionUsage | None]: ...

    async def parse(
        self,
        deployment: str,
        messages: list[dict[str, Any]],
        response_format: type[T],
        *,
        include_usage: bool = False,
        **kwargs: Any,
    ) -> T | tuple[T, CompletionUsage | None]:
        """Structured output call — returns a validated Pydantic instance.

        Args:
            deployment: Azure OpenAI deployment name.
            messages: Conversation messages.
            response_format: Pydantic model class that defines the expected schema.
            include_usage: When True, returns a ``(parsed, usage)`` tuple instead of just
                the parsed instance.
            **kwargs: Additional parameters forwarded to the API
                      (e.g. ``temperature``, ``max_completion_tokens``, ``seed``).

        Returns:
            A validated instance of ``response_format``, or a ``(parsed, usage)`` tuple
            when ``include_usage`` is True.

        Raises:
            NotImplementedError: Called against a legacy Foundry Serverless endpoint (use chat() instead).
            MalformedResponseError: Azure returned a non-JSON response (e.g. HTML error page).
            ContentFilterError: Azure content filter blocked the response.
            MaxTokensExceededError: Output was truncated (finish_reason='length').
            ModelRefusalError: Model refused to produce a structured response.
            ValueError: Unexpected finish_reason returned by the API.
        """
        if self._is_legacy_serverless:
            raise NotImplementedError(
                "parse() is not supported on legacy Foundry Serverless endpoints. Use a v1 endpoint "
                "(https://<resource>.services.ai.azure.com/openai/v1/) or chat() with "
                "response_format={'type': 'json_object'} and parse the content manually."
            )
        messages = self._prepend_domain_system_prompt(messages)
        current_temperature: float | None = kwargs.get("temperature")

        for attempt in range(self._max_tokens_retries + 1):
            async with self._semaphore:
                chat = await self._with_retry(
                    self._validated_call(self._client.chat.completions.parse),
                    model=deployment,
                    messages=messages,
                    response_format=response_format,
                    **kwargs,
                )

            if not self._is_length_truncated(chat):
                self._check_parse_result(chat.choices[0])
                parsed = chat.choices[0].message.parsed
                return (parsed, chat.usage) if include_usage else parsed

            current_temperature = self._handle_length_truncation(kwargs, current_temperature, attempt, deployment)

        raise RuntimeError(  # pragma: no cover
            "Unreachable: max-tokens retry loop exhausted without returning or raising"
        )

    @overload
    async def batch_parse(
        self,
        requests: list[ParseRequest],
        response_format: type[T],
        *,
        include_usage: Literal[False] = False,
    ) -> list[T | BaseException]: ...

    @overload
    async def batch_parse(
        self,
        requests: list[ParseRequest],
        response_format: type[T],
        *,
        include_usage: Literal[True],
    ) -> list[tuple[T, CompletionUsage | None] | BaseException]: ...

    async def batch_parse(
        self,
        requests: list[ParseRequest],
        response_format: type[T],
        *,
        include_usage: bool = False,
    ) -> list[T | BaseException] | list[tuple[T, CompletionUsage | None] | BaseException]:
        """Run many structured parse calls concurrently, preserving input order.

        Args:
            requests: List of dicts with required ``deployment`` and ``messages`` keys;
                      all other keys forwarded as kwargs to :meth:`parse`.
            response_format: Pydantic model class shared by all requests.
            include_usage: When True, each result is a ``(parsed, usage)`` tuple instead
                of just the parsed instance.

        Returns:
            List of ``response_format`` instances (or ``(parsed, usage)`` tuples when
            ``include_usage`` is True) or exceptions, in input order.
        """
        tasks = [
            self.parse(
                deployment=r["deployment"],
                messages=r["messages"],
                response_format=response_format,
                include_usage=include_usage,
                **{k: v for k, v in r.items() if k not in ("deployment", "messages", "include_usage")},
            )
            for r in requests
        ]
        return list(await asyncio.gather(*tasks, return_exceptions=True))  # type: ignore[return-value]

    async def embed(self, text: str, deployment: str) -> list[float]:
        """Return the embedding vector for *text*.

        Args:
            text: Input text to embed.
            deployment: Azure OpenAI embedding deployment name.

        Returns:
            Embedding vector as a list of floats.
        """
        async with self._semaphore:
            response = await self._with_retry(
                self._client.embeddings.create,
                input=text,
                model=deployment,
            )
        return response.data[0].embedding

    async def batch_embed(self, texts: list[str], deployment: str) -> list[list[float]]:
        """Return embedding vectors for a list of texts in a single API call.

        Args:
            texts: Input texts to embed.
            deployment: Azure OpenAI / Foundry embedding deployment name.

        Returns:
            List of embedding vectors, one per input text, in input order.
        """
        async with self._semaphore:
            response = await self._with_retry(
                self._client.embeddings.create,
                input=texts,
                model=deployment,
            )
        return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]

    async def close(self) -> None:
        await self._client.close()
        if self._credential is not None:
            await self._credential.close()

    async def __aenter__(self) -> AsyncAzureOpenAIClient:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    @staticmethod
    def _validated_call(fn: Any) -> Any:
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
    def _is_content_filter_response(response: ChatCompletion) -> bool:
        """Return True when Azure blocked the response via content filter (finish_reason='content_filter')."""
        return bool(response.choices and response.choices[0].finish_reason == "content_filter")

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
    ) -> float | None:
        """Adjust generation kwargs in place for the next retry, or raise MaxTokensExceededError.

        Uses temperature when present; falls back to frequency_penalty for reasoning models
        or any call made without an explicit temperature. Returns the updated temperature
        (or None when using the frequency_penalty strategy) so the caller can track it.
        """
        max_tokens = kwargs.get("max_tokens") or kwargs.get("max_completion_tokens")
        use_temperature = current_temperature is not None

        if attempt < self._max_tokens_retries:
            if use_temperature:
                new_temp = min(current_temperature + self._temperature_increment, self._max_temperature)
                log.warning(
                    "response_truncated",
                    max_tokens=max_tokens,
                    deployment=deployment,
                    strategy="temperature",
                    new_temperature=new_temp,
                    attempt=attempt + 1,
                    max_attempts=self._max_tokens_retries,
                )
                kwargs["temperature"] = new_temp
                return new_temp
            else:
                current_penalty = kwargs.get("frequency_penalty", 0.0)
                new_penalty = min(current_penalty + self._frequency_penalty_increment, self._max_frequency_penalty)
                log.warning(
                    "response_truncated",
                    max_tokens=max_tokens,
                    deployment=deployment,
                    strategy="frequency_penalty",
                    new_frequency_penalty=new_penalty,
                    attempt=attempt + 1,
                    max_attempts=self._max_tokens_retries,
                )
                kwargs["frequency_penalty"] = new_penalty
                return None

        if use_temperature:
            note = f" with temperature up to {current_temperature:.2f}"
        else:
            note = f" with frequency_penalty up to {kwargs.get('frequency_penalty', 0.0):.2f}"
        log.error(
            "response_still_truncated",
            attempts=attempt + 1,
            max_tokens=max_tokens,
            deployment=deployment,
            temperature=current_temperature,
            frequency_penalty=kwargs.get("frequency_penalty"),
        )
        raise MaxTokensExceededError(
            f"Model response truncated (finish_reason='length'): output hit the max_tokens limit "
            f"(max_tokens={max_tokens}). Still incomplete after {attempt + 1} attempt(s)"
            f"{note}. Consider increasing the max_tokens parameter.",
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
            log.warning("content_filter_blocked")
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

    async def _with_retry(self, fn: Any, **kwargs: Any) -> Any:
        """Call ``fn`` with automatic retry for transient API errors."""
        attempt = 0
        while attempt < self._max_retries:
            try:
                return await fn(**kwargs)
            except asyncio.CancelledError:
                raise
            except BadRequestError as e:
                e_str = str(e)
                # Some models reject legacy or unsupported parameters.  Apply all
                # applicable fixes in one pass, then retry with a single continue.
                # Note: continue here does NOT increment attempt, so a kwargs fix
                # never consumes a retry slot (including on the final attempt).
                fixed = False
                # Some newer models (e.g. GPT-5-mini) require ``max_completion_tokens``
                # instead of the legacy ``max_tokens``.
                if (
                    "max_tokens" in kwargs
                    and "max_completion_tokens" not in kwargs
                    and "max_tokens" in e_str
                    and "max_completion_tokens" in e_str
                ):
                    log.info("model_rejected_max_tokens")
                    kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
                    fixed = True
                # Some newer models (e.g. GPT-5-mini) only accept the default temperature
                # and reject any explicit value.
                if "temperature" in kwargs and "temperature" in e_str and "unsupported_value" in e_str:
                    log.info("model_rejected_temperature", temperature=kwargs["temperature"])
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
                    log.warning("content_filter_blocked")
                    raise ContentFilterError(results) from e
                self._retry_delay_or_raise(e, attempt)  # always raises for BadRequestError
            except Exception as e:
                delay = self._retry_delay_or_raise(e, attempt)
                log.warning(
                    "retrying",
                    delay=delay,
                    attempt=attempt + 1,
                    max_retries=self._max_retries,
                    error_type=type(e).__name__,
                    error=str(e),
                )
                await asyncio.sleep(delay)
                attempt += 1

        raise RuntimeError(  # pragma: no cover
            "Unreachable: retry loop exhausted without returning or raising"
        )

    def _retry_delay_or_raise(self, e: Exception, attempt: int) -> float:
        """Return retry delay (seconds) for retryable errors; raise for non-retryable ones."""
        is_last = attempt == self._max_retries - 1

        if isinstance(e, (AuthenticationError, BadRequestError)):
            log.error("non_retryable_error", error_type=type(e).__name__, error=str(e))
            raise e

        if isinstance(e, RateLimitError):
            if is_last:
                log.error("rate_limit_retries_exhausted", attempts=self._max_retries, error=str(e))
                raise e
            return self._rate_limit_delay(e, attempt)

        if isinstance(e, (APIConnectionError, APITimeoutError, MalformedResponseError)):
            if is_last:
                log.error("retries_exhausted", error_type=type(e).__name__, attempts=self._max_retries, error=str(e))
                raise e
            return self._backoff_delay(attempt)

        if isinstance(e, APIStatusError):
            if e.status_code in {500, 502, 503, 504}:
                if not is_last:
                    return self._backoff_delay(attempt)
                log.error(
                    "retryable_http_error_exhausted",
                    status_code=e.status_code,
                    attempts=self._max_retries,
                    error=str(e),
                )
                raise e
            log.error("non_retryable_http_error", status_code=e.status_code, error=str(e))
            raise e

        raise e  # unknown exception — propagate immediately

    def _rate_limit_delay(self, e: RateLimitError, attempt: int) -> float:
        """Respect Retry-After header when present; fall back to exponential backoff."""
        retry_after: float | None = None
        with contextlib.suppress(AttributeError, TypeError, ValueError):
            raw = e.response.headers.get("retry-after")
            if raw is not None:
                retry_after = float(raw)
        backoff = self._backoff_delay(attempt)
        return max(backoff, retry_after) if retry_after is not None else backoff

    def _backoff_delay(self, attempt: int) -> float:
        """Exponential backoff with ±jitter to prevent thundering herd."""
        base = self._retry_base_delay * (2**attempt)
        jitter = base * self._retry_jitter * (2 * random.random() - 1)
        return max(0.0, base + jitter)
