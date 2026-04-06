"""Unit tests for AsyncAzureOpenAIClient.

Stubs and patching are handled in conftest.py so this file contains only
plain imports and test logic.
"""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    RateLimitError,
)
from pydantic import BaseModel
from structlog.testing import capture_logs

import azure_openai_client.async_openai_client as _module
from azure_openai_client.async_openai_client import AsyncAzureOpenAIClient
from azure_openai_client.exceptions import (
    ContentFilterError,
    MalformedResponseError,
    MaxTokensExceededError,
    ModelRefusalError,
)

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_api_status_error(status_code: int) -> APIStatusError:
    response = MagicMock()
    response.status_code = status_code
    response.headers.get = lambda *_: None
    return APIStatusError(message=f"HTTP {status_code}", response=response, body=None)


@pytest.fixture(autouse=True)
def reset_singleton():
    """Prevent singleton state from leaking between tests."""
    original_instance = AsyncAzureOpenAIClient._instance
    AsyncAzureOpenAIClient._instance = None
    yield
    AsyncAzureOpenAIClient._instance = original_instance


# ---------------------------------------------------------------------------
# Static / pure-logic tests
# ---------------------------------------------------------------------------


class TestIsLengthTruncated:
    def test_empty_choices_returns_false(self):
        r = MagicMock()
        r.choices = []
        assert AsyncAzureOpenAIClient._is_length_truncated(r) is False

    def test_finish_reason_length_returns_true(self):
        r = MagicMock()
        r.choices = [MagicMock(finish_reason="length")]
        assert AsyncAzureOpenAIClient._is_length_truncated(r) is True

    def test_finish_reason_stop_returns_false(self):
        r = MagicMock()
        r.choices = [MagicMock(finish_reason="stop")]
        assert AsyncAzureOpenAIClient._is_length_truncated(r) is False


class TestBackoffDelay:
    @pytest.fixture
    def client(self):
        with patch("openai.AsyncAzureOpenAI"):
            return AsyncAzureOpenAIClient()

    def test_increases_exponentially(self, client):
        # Pin random so jitter is zero — isolates the exponential growth.
        with patch("azure_openai_client.async_openai_client.random.random", return_value=0.5):
            delays = [client._backoff_delay(i) for i in range(5)]
        for i in range(1, len(delays)):
            assert delays[i] > delays[i - 1]

    def test_first_attempt_near_base(self, client):
        delay = client._backoff_delay(0)
        base = client._retry_base_delay
        jitter = client._retry_jitter
        assert base * (1 - jitter) <= delay <= base * (1 + jitter)

    def test_never_negative(self, client):
        for attempt in range(client._max_retries):
            assert client._backoff_delay(attempt) >= 0.0


class TestRateLimitDelay:
    @pytest.fixture
    def client(self):
        with patch("openai.AsyncAzureOpenAI"):
            return AsyncAzureOpenAIClient()

    @staticmethod
    def _make_exc(retry_after: str | None = None, xratelimit: str | None = None) -> MagicMock:
        # No spec: RateLimitError restricts attribute access on the mock's .response
        exc = MagicMock()
        headers: dict[str, str] = {}
        if retry_after is not None:
            headers["retry-after"] = retry_after
        if xratelimit is not None:
            headers["x-ratelimit-reset-requests"] = xratelimit
        exc.response.headers.get = lambda key, *_: headers.get(key)
        return exc

    def test_uses_retry_after_header_when_larger(self, client):
        exc = self._make_exc(retry_after="60")
        delay = client._rate_limit_delay(exc, attempt=0)
        assert delay == 60.0

    def test_uses_xratelimit_header_as_fallback(self, client):
        exc = self._make_exc(xratelimit="45")
        delay = client._rate_limit_delay(exc, attempt=0)
        assert delay == 45.0

    def test_falls_back_to_backoff_when_no_header(self, client):
        exc = self._make_exc()
        with patch("azure_openai_client.async_openai_client.random.random", return_value=0.5):
            expected = client._backoff_delay(0)
            delay = client._rate_limit_delay(exc, attempt=0)
        assert delay == expected


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------


class TestSingleton:
    def test_get_instance_returns_same_object(self):
        with patch("openai.AsyncAzureOpenAI"):
            a = AsyncAzureOpenAIClient.get_instance()
            b = AsyncAzureOpenAIClient.get_instance()
        assert a is b

    def test_get_instance_warns_when_concurrency_ignored(self):
        with patch("openai.AsyncAzureOpenAI"):
            AsyncAzureOpenAIClient.get_instance()
            with capture_logs() as logs:
                AsyncAzureOpenAIClient.get_instance(max_concurrency=99)

        assert len(logs) == 1
        assert logs[0]["log_level"] == "warning"
        assert logs[0]["max_concurrency"] == 99

    @pytest.mark.asyncio
    async def test_close_resets_singleton(self, client_and_mock):
        client, mock_inner = client_and_mock
        AsyncAzureOpenAIClient._instance = client
        mock_inner.close = AsyncMock()

        await client.close()

        assert AsyncAzureOpenAIClient._instance is None


# ---------------------------------------------------------------------------
# Semaphore per-loop isolation
# ---------------------------------------------------------------------------


class TestSemaphorePerLoop:
    """Regression test for RuntimeError: '<asyncio.locks.Semaphore> is bound to
    a different event loop' when the singleton client is shared across multiple
    Streamlit user sessions (threads with separate event loops)."""

    def _make_contending_client(self) -> AsyncAzureOpenAIClient:
        """Client with max_concurrency=1 whose API mock yields mid-call.

        The asyncio.sleep(0) inside the mock forces the event loop to switch
        to the second task while the first is still holding the semaphore,
        guaranteeing true contention (semaphore value hits 0) and triggering
        _get_loop() inside asyncio.Semaphore so that _loop gets bound.
        Without this yield, AsyncMock returns instantly and both gather tasks
        run sequentially — the semaphore is never actually contended.
        """
        mock_inner = MagicMock()
        fake_response = MagicMock(usage=None)
        fake_response.choices = [MagicMock(finish_reason="stop")]

        async def yielding_response(*_, **__):
            await asyncio.sleep(0)  # yield so second task tries to acquire while first holds
            return fake_response

        mock_inner.chat.completions.create = yielding_response
        with patch(
            "azure_openai_client.async_openai_client.AsyncAzureOpenAI",
            return_value=mock_inner,
        ):
            return AsyncAzureOpenAIClient(max_concurrency=1)

    def test_concurrent_threads_do_not_raise(self):
        """Realistic Streamlit simulation: two user sessions running in separate
        threads with separate open event loops, both contending the semaphore
        at the same time.

        Unlike the sequential test above, here both loops are alive and both
        threads run concurrently — the exact topology that caused the production
        error.  Any RuntimeError from either thread is collected and re-raised.
        """
        client = self._make_contending_client()
        errors: list[Exception] = []

        async def contend():
            msg = [{"role": "user", "content": "hi"}]
            await asyncio.gather(
                client.chat("dep", msg),
                client.chat("dep", msg),
            )

        def run_session():
            """Mimics a Streamlit worker thread: create loop, set it, run, close."""
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(contend())
            except Exception as e:
                errors.append(e)
            finally:
                loop.close()

        t1 = threading.Thread(target=run_session)
        t2 = threading.Thread(target=run_session)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert errors == [], f"RuntimeError raised in worker thread(s): {errors}"


# ---------------------------------------------------------------------------
# chat() — retry behaviour
# ---------------------------------------------------------------------------


class TestChat:
    @pytest.mark.asyncio
    async def test_success_on_first_try(self, client_and_mock):
        client, mock_inner = client_and_mock
        fake_response = MagicMock(usage=None)
        mock_inner.chat.completions.create.return_value = fake_response

        result = await client.chat("gpt-4.1-mini", [{"role": "user", "content": "hi"}])
        assert result is fake_response
        mock_inner.chat.completions.create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_auth_error_raises_without_retry(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.create.side_effect = AuthenticationError(
            message="bad key", response=MagicMock(), body=None
        )

        with pytest.raises(AuthenticationError):
            await client.chat("gpt-4.1-mini", [])

        assert mock_inner.chat.completions.create.await_count == 1

    @pytest.mark.asyncio
    async def test_bad_request_raises_without_retry(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.create.side_effect = BadRequestError(
            message="invalid", response=MagicMock(), body=None
        )

        with pytest.raises(BadRequestError):
            await client.chat("gpt-4.1-mini", [])

        assert mock_inner.chat.completions.create.await_count == 1

    @pytest.mark.asyncio
    async def test_content_filter_bad_request_raises_content_filter_error(self, client_and_mock):
        """Azure content-filter BadRequestError (nested body format) is converted to ContentFilterError."""
        client, mock_inner = client_and_mock
        cf_results = {"hate": {"filtered": True, "severity": "high"}}
        mock_inner.chat.completions.create.side_effect = BadRequestError(
            message="The response was filtered due to the prompt triggering Azure OpenAI's content management policy.",
            response=MagicMock(),
            body={
                "error": {
                    "code": "content_filter",
                    "message": "...",
                    "innererror": {"content_filter_result": cf_results},
                }
            },
        )

        with pytest.raises(ContentFilterError) as exc_info:
            await client.chat("gpt-4.1-mini", [])

        assert exc_info.value.content_filter_results == cf_results
        assert mock_inner.chat.completions.create.await_count == 1

    @pytest.mark.asyncio
    async def test_rate_limit_retries_then_raises(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_response = MagicMock()
        mock_response.headers.get.return_value = None
        exc = RateLimitError(message="429", response=mock_response, body=None)
        mock_inner.chat.completions.create.side_effect = exc

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(RateLimitError):
                await client.chat("gpt-4.1-mini", [])

        assert mock_inner.chat.completions.create.await_count == client._max_retries

    @pytest.mark.asyncio
    async def test_network_error_retries_then_raises(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.create.side_effect = APITimeoutError(request=MagicMock())

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(APITimeoutError):
                await client.chat("gpt-4.1-mini", [])

        assert mock_inner.chat.completions.create.await_count == client._max_retries

    @pytest.mark.asyncio
    async def test_retryable_api_status_error_retries_then_raises(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.create.side_effect = _make_api_status_error(500)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(APIStatusError):
                await client.chat("gpt-4.1-mini", [])

        assert mock_inner.chat.completions.create.await_count == client._max_retries

    @pytest.mark.asyncio
    async def test_non_retryable_api_status_error_raises_immediately(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.create.side_effect = _make_api_status_error(404)

        with pytest.raises(APIStatusError) as exc_info:
            await client.chat("gpt-4.1-mini", [])

        assert exc_info.value.status_code == 404
        assert mock_inner.chat.completions.create.await_count == 1

    @pytest.mark.asyncio
    async def test_cancelled_error_propagates_immediately(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.create.side_effect = asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await client.chat("gpt-4.1-mini", [])

        assert mock_inner.chat.completions.create.await_count == 1

    @pytest.mark.asyncio
    async def test_connection_error_retries_then_raises(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.create.side_effect = APIConnectionError(request=MagicMock())

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(APIConnectionError):
                await client.chat("gpt-4.1-mini", [])

        assert mock_inner.chat.completions.create.await_count == client._max_retries

    @pytest.mark.asyncio
    async def test_unknown_exception_propagates_without_retry(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.create.side_effect = ValueError("unexpected")

        with pytest.raises(ValueError):
            await client.chat("gpt-4.1-mini", [])

        assert mock_inner.chat.completions.create.await_count == 1

    @pytest.mark.asyncio
    async def test_succeeds_after_transient_failure(self, client_and_mock):
        client, mock_inner = client_and_mock
        fake_response = MagicMock(usage=None)
        mock_inner.chat.completions.create.side_effect = [
            APITimeoutError(request=MagicMock()),
            fake_response,
        ]

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await client.chat("gpt-4.1-mini", [])

        assert result is fake_response
        assert mock_inner.chat.completions.create.await_count == 2

    @pytest.mark.asyncio
    async def test_malformed_response_retries_then_raises(self, client_and_mock):
        """Azure Front Door can return HTTP 200 with an HTML body; the openai SDK
        then falls back to ``response.text`` (a plain ``str``).  ``chat()`` must
        raise MalformedResponseError (not return the string), and the error must
        be retried with backoff — just like connection errors — before finally
        raising after all attempts are exhausted."""
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.create.return_value = "<html>Service Unavailable</html>"

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(MalformedResponseError):
                await client.chat("gpt-4.1-mini", [{"role": "user", "content": "hi"}])

        assert mock_inner.chat.completions.create.await_count == client._max_retries

    @pytest.mark.asyncio
    async def test_malformed_response_recovers_on_retry(self, client_and_mock):
        """If Azure returns a malformed response once but then recovers, chat() succeeds."""
        client, mock_inner = client_and_mock
        good_response = MagicMock(usage=None)
        good_response.choices = [MagicMock(finish_reason="stop")]
        mock_inner.chat.completions.create.side_effect = [
            "<html>Service Unavailable</html>",
            good_response,
        ]

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await client.chat("gpt-4.1-mini", [{"role": "user", "content": "hi"}])

        assert result is good_response
        assert mock_inner.chat.completions.create.await_count == 2


# ---------------------------------------------------------------------------
# Max-tokens retry (finish_reason == "length")
# ---------------------------------------------------------------------------


def _truncated_response(usage=None):
    """Response whose finish_reason is 'length'."""
    r = MagicMock(usage=usage)
    r.choices = [MagicMock(finish_reason="length")]
    return r


def _ok_response():
    """Normal response that is not truncated."""
    r = MagicMock(usage=None)
    r.choices = [MagicMock(finish_reason="stop")]
    return r


class TestMaxTokensRetry:
    @pytest.mark.asyncio
    async def test_raises_max_tokens_exceeded_when_no_temperature(self, client_and_mock):
        """Without a temperature kwarg there is nothing to bump — should raise immediately."""
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.create.return_value = _truncated_response()

        with pytest.raises(MaxTokensExceededError):
            await client.chat("gpt-4.1-mini", [], max_tokens=10)

        # Only one attempt — no retry possible without a temperature to increment.
        assert mock_inner.chat.completions.create.await_count == 1

    @pytest.mark.asyncio
    async def test_retries_with_higher_temperature_then_succeeds(self, client_and_mock):
        """Each length-truncated response raises temperature; a clean response ends the loop."""
        client, mock_inner = client_and_mock
        ok = _ok_response()
        mock_inner.chat.completions.create.side_effect = [_truncated_response(), ok]
        initial_temp = 0.5

        result = await client.chat("gpt-4.1-mini", [], temperature=initial_temp, max_tokens=50)

        assert result is ok
        assert mock_inner.chat.completions.create.await_count == 2
        # Second call must have received a higher temperature.
        _, second_call_kwargs = mock_inner.chat.completions.create.call_args_list[1]
        assert second_call_kwargs["temperature"] == pytest.approx(initial_temp + client._temperature_increment)

    @pytest.mark.asyncio
    async def test_raises_after_all_retries_exhausted(self, client_and_mock):
        """If every attempt is truncated, MaxTokensExceededError is raised with attempt count."""
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.create.return_value = _truncated_response()

        with pytest.raises(MaxTokensExceededError) as exc_info:
            await client.chat("gpt-4.1-mini", [], temperature=0.7, max_tokens=10)

        assert exc_info.value.attempts == client._max_tokens_retries + 1
        assert mock_inner.chat.completions.create.await_count == client._max_tokens_retries + 1

    @pytest.mark.asyncio
    async def test_temperature_does_not_exceed_max(self, client_and_mock):
        """Temperature is capped at MAX_TEMPERATURE regardless of how many retries occur."""
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.create.return_value = _truncated_response()
        initial_temp = client._max_temperature - 0.05  # one increment would exceed the cap

        with pytest.raises(MaxTokensExceededError):
            await client.chat("gpt-4.1-mini", [], temperature=initial_temp, max_tokens=10)

        for call in mock_inner.chat.completions.create.call_args_list:
            assert call.kwargs["temperature"] <= client._max_temperature


# ---------------------------------------------------------------------------
# batch()
# ---------------------------------------------------------------------------


class TestBatch:
    @pytest.mark.asyncio
    async def test_preserves_order(self, client_and_mock):
        client, mock_inner = client_and_mock
        responses = [MagicMock(usage=None) for _ in range(3)]
        mock_inner.chat.completions.create.side_effect = responses

        results = await client.batch(
            [
                {
                    "deployment": "gpt-4.1-mini",
                    "messages": [{"role": "user", "content": str(i)}],
                }
                for i in range(3)
            ]
        )

        assert results == responses

    @pytest.mark.asyncio
    async def test_captures_exceptions_instead_of_raising(self, client_and_mock):
        client, mock_inner = client_and_mock
        ok_response = MagicMock(usage=None)
        mock_inner.chat.completions.create.side_effect = [
            AuthenticationError(message="bad", response=MagicMock(), body=None),
            ok_response,
        ]

        results = await client.batch(
            [
                {"deployment": "gpt-4.1-mini", "messages": []},
                {"deployment": "gpt-4.1-mini", "messages": []},
            ]
        )

        assert isinstance(results[0], AuthenticationError)
        assert results[1] is ok_response

    @pytest.mark.asyncio
    async def test_preserves_order_with_mixed_success_and_failure(self, client_and_mock):
        """Order is preserved when exceptions are interleaved with successes."""
        client, mock_inner = client_and_mock
        ok_a = MagicMock(usage=None)
        ok_c = MagicMock(usage=None)
        mock_inner.chat.completions.create.side_effect = [
            ok_a,
            AuthenticationError(message="bad", response=MagicMock(), body=None),
            ok_c,
        ]

        results = await client.batch([{"deployment": "gpt-4.1-mini", "messages": []} for _ in range(3)])

        assert results[0] is ok_a
        assert isinstance(results[1], AuthenticationError)
        assert results[2] is ok_c


# ---------------------------------------------------------------------------
# _log_usage()
# ---------------------------------------------------------------------------


class TestLogUsage:
    def test_logs_cost_for_known_model(self):
        response = MagicMock()
        response.model = "gpt-4.1-mini"
        response.usage.prompt_tokens = 1_000
        response.usage.completion_tokens = 500
        response.usage.total_tokens = 1_500
        response.usage.completion_tokens_details.reasoning_tokens = 0

        with capture_logs() as logs:
            AsyncAzureOpenAIClient._log_usage(response, "my-deployment")

        assert len(logs) == 1
        assert logs[0]["prompt"] == 1_000
        assert logs[0]["completion"] == 500
        assert "estimated_cost_usd" in logs[0]

    def test_skips_logging_when_no_usage(self):
        response = MagicMock()
        response.usage = None

        with capture_logs() as logs:
            AsyncAzureOpenAIClient._log_usage(response, "my-deployment")

        assert logs == []

    def test_skips_cost_for_unknown_model(self):
        response = MagicMock()
        response.model = "some-custom-deployment"
        response.usage.prompt_tokens = 100
        response.usage.completion_tokens = 50
        response.usage.total_tokens = 150
        response.usage.completion_tokens_details.reasoning_tokens = 0

        with capture_logs() as logs:
            AsyncAzureOpenAIClient._log_usage(response, "some-custom-deployment")

        assert logs[0]["prompt"] == 100
        assert "estimated_cost_usd" not in logs[0]

    def test_logs_reasoning_tokens_for_o_series(self):
        response = MagicMock()
        response.model = "o4-mini"
        response.usage.prompt_tokens = 100
        response.usage.completion_tokens = 50
        response.usage.total_tokens = 150
        response.usage.completion_tokens_details.reasoning_tokens = 30

        with capture_logs() as logs:
            AsyncAzureOpenAIClient._log_usage(response, "o4-mini-deployment")

        assert logs[0]["reasoning_tokens"] == 30


# ---------------------------------------------------------------------------
# TestRateLimitDelay — additional edge case
# ---------------------------------------------------------------------------


class TestRateLimitDelayBothHeaders:
    def test_prefers_retry_after_when_both_headers_present(self):
        # retry-after=30, x-ratelimit-reset-requests=60 — code uses `or` so
        # retry-after is read first; raw="30" → retry_after=30.0; max(backoff≈1s, 30)=30.
        exc = MagicMock()
        headers = {"retry-after": "30", "x-ratelimit-reset-requests": "60"}
        exc.response.headers.get = lambda key, *_: headers.get(key)
        with patch("openai.AsyncAzureOpenAI"):
            client = AsyncAzureOpenAIClient()
        delay = client._rate_limit_delay(exc, attempt=0)
        assert delay == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# llm() factory function
# ---------------------------------------------------------------------------


class TestLlmFactory:
    def test_returns_singleton(self):
        with patch("openai.AsyncAzureOpenAI"):
            a = _module.llm()
            b = _module.llm()
        assert a is b

    def test_returns_async_azure_openai_client_instance(self):
        with patch("openai.AsyncAzureOpenAI"):
            instance = _module.llm()
        assert isinstance(instance, AsyncAzureOpenAIClient)


# ---------------------------------------------------------------------------
# Context manager and close()
# ---------------------------------------------------------------------------


class TestContextManager:
    @pytest.mark.asyncio
    async def test_aenter_returns_self(self, client_and_mock):
        client, _ = client_and_mock
        result = await client.__aenter__()
        assert result is client

    @pytest.mark.asyncio
    async def test_aexit_calls_close(self, client_and_mock):
        client, _ = client_and_mock
        with patch.object(client, "close", new_callable=AsyncMock) as mock_close:
            async with client:
                pass
        mock_close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_close_calls_inner_client_close(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.close = AsyncMock()
        await client.close()
        mock_inner.close.assert_awaited_once()


# ---------------------------------------------------------------------------
# Helpers shared by parse tests
# ---------------------------------------------------------------------------


class _Schema(BaseModel):
    value: str


def _parse_choice(
    finish_reason: str = "stop",
    parsed: _Schema | None = None,
    refusal: str | None = None,
    content_filter_results: dict | None = None,
) -> MagicMock:
    """Build a mock ParsedChoice for use in _check_parse_result / parse tests."""
    choice = MagicMock()
    choice.finish_reason = finish_reason
    choice.message.parsed = parsed or _Schema(value="ok")
    choice.message.refusal = refusal
    if content_filter_results is not None:
        choice.content_filter_results = content_filter_results
    else:
        del choice.content_filter_results  # ensure getattr fallback returns None
    return choice


def _parse_response(choice: MagicMock | None = None) -> MagicMock:
    """Wrap a choice in a mock ParsedChatCompletion."""
    resp = MagicMock(usage=None)
    resp.choices = [choice or _parse_choice()]
    return resp


# ---------------------------------------------------------------------------
# _check_parse_result() — static method
# ---------------------------------------------------------------------------


class TestCheckParseResult:
    def test_stop_with_no_refusal_passes(self):
        AsyncAzureOpenAIClient._check_parse_result(_parse_choice(finish_reason="stop"))

    def test_content_filter_raises_content_filter_error(self):
        results = {"hate": {"filtered": True}}
        choice = _parse_choice(finish_reason="content_filter", content_filter_results=results)
        choice.content_filter_results = results
        with pytest.raises(ContentFilterError) as exc_info:
            AsyncAzureOpenAIClient._check_parse_result(choice)
        assert exc_info.value.content_filter_results is results

    def test_length_raises_max_tokens_exceeded_error(self):
        with pytest.raises(MaxTokensExceededError):
            AsyncAzureOpenAIClient._check_parse_result(_parse_choice(finish_reason="length"))

    def test_refusal_raises_model_refusal_error(self):
        choice = _parse_choice(finish_reason="stop", refusal="I cannot help with that.")
        with pytest.raises(ModelRefusalError) as exc_info:
            AsyncAzureOpenAIClient._check_parse_result(choice)
        assert "I cannot help with that." in exc_info.value.refusal

    def test_unknown_finish_reason_raises_value_error(self):
        with pytest.raises(ValueError, match="Unexpected finish_reason"):
            AsyncAzureOpenAIClient._check_parse_result(_parse_choice(finish_reason="weird"))

    def test_content_filter_missing_results_attribute_does_not_crash(self):
        """content_filter_results may be absent on non-Azure responses — getattr fallback."""
        choice = MagicMock()
        choice.finish_reason = "content_filter"
        del choice.content_filter_results
        with pytest.raises(ContentFilterError) as exc:
            AsyncAzureOpenAIClient._check_parse_result(choice)
        assert exc.value.content_filter_results is None


# ---------------------------------------------------------------------------
# parse()
# ---------------------------------------------------------------------------


class TestParse:
    @pytest.mark.asyncio
    async def test_success_returns_parsed_model(self, client_and_mock):
        client, mock_inner = client_and_mock
        expected = _Schema(value="hello")
        mock_inner.beta.chat.completions.parse.return_value = _parse_response(_parse_choice(parsed=expected))

        result = await client.parse("gpt-4o", [{"role": "user", "content": "hi"}], _Schema)

        assert result is expected
        mock_inner.beta.chat.completions.parse.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_content_filter_raises_content_filter_error(self, client_and_mock):
        client, mock_inner = client_and_mock
        cf_results = {"hate": {"filtered": True}}
        choice = _parse_choice(finish_reason="content_filter")
        choice.content_filter_results = cf_results
        mock_inner.beta.chat.completions.parse.return_value = _parse_response(choice)

        with pytest.raises(ContentFilterError) as exc_info:
            await client.parse("gpt-4o", [], _Schema)

        assert exc_info.value.content_filter_results is cf_results
        assert mock_inner.beta.chat.completions.parse.await_count == 1

    @pytest.mark.asyncio
    async def test_length_raises_immediately_without_retry(self, client_and_mock):
        """parse() must NOT retry on length — truncated JSON cannot be recovered."""
        client, mock_inner = client_and_mock
        mock_inner.beta.chat.completions.parse.return_value = _parse_response(_parse_choice(finish_reason="length"))

        with pytest.raises(MaxTokensExceededError):
            await client.parse("gpt-4o", [], _Schema)

        assert mock_inner.beta.chat.completions.parse.await_count == 1

    @pytest.mark.asyncio
    async def test_refusal_raises_model_refusal_error(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.beta.chat.completions.parse.return_value = _parse_response(
            _parse_choice(finish_reason="stop", refusal="I cannot do that.")
        )

        with pytest.raises(ModelRefusalError) as exc_info:
            await client.parse("gpt-4o", [], _Schema)

        assert "I cannot do that." in exc_info.value.refusal

    @pytest.mark.asyncio
    async def test_unknown_finish_reason_raises_value_error(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.beta.chat.completions.parse.return_value = _parse_response(
            _parse_choice(finish_reason="weird_reason")
        )

        with pytest.raises(ValueError, match="Unexpected finish_reason"):
            await client.parse("gpt-4o", [], _Schema)

    @pytest.mark.asyncio
    async def test_api_errors_retry_same_as_chat(self, client_and_mock):
        """Transient API errors go through _with_retry identically to chat()."""
        client, mock_inner = client_and_mock
        ok = _parse_response(_parse_choice())
        mock_inner.beta.chat.completions.parse.side_effect = [
            APITimeoutError(request=MagicMock()),
            ok,
        ]

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await client.parse("gpt-4o", [], _Schema)

        assert result is ok.choices[0].message.parsed
        assert mock_inner.beta.chat.completions.parse.await_count == 2

    @pytest.mark.asyncio
    async def test_auth_error_raises_without_retry(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.beta.chat.completions.parse.side_effect = AuthenticationError(
            message="bad key", response=MagicMock(), body=None
        )

        with pytest.raises(AuthenticationError):
            await client.parse("gpt-4o", [], _Schema)

        assert mock_inner.beta.chat.completions.parse.await_count == 1

    @pytest.mark.asyncio
    async def test_logs_usage_on_success(self, client_and_mock):
        client, mock_inner = client_and_mock
        resp = _parse_response(_parse_choice())
        resp.usage = MagicMock()
        resp.usage.prompt_tokens = 10
        resp.usage.completion_tokens = 5
        resp.usage.total_tokens = 15
        resp.usage.completion_tokens_details.reasoning_tokens = 0
        resp.model = "gpt-4o"
        mock_inner.beta.chat.completions.parse.return_value = resp

        with patch.object(AsyncAzureOpenAIClient, "_log_usage") as mock_log:
            await client.parse("gpt-4o-deployment", [], _Schema)

        mock_log.assert_called_once_with(resp, "gpt-4o-deployment")

    @pytest.mark.asyncio
    async def test_kwargs_forwarded_to_api(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.beta.chat.completions.parse.return_value = _parse_response(_parse_choice())

        await client.parse("gpt-4o", [], _Schema, temperature=0.2, seed=42)

        _, call_kwargs = mock_inner.beta.chat.completions.parse.call_args
        assert call_kwargs["temperature"] == 0.2
        assert call_kwargs["seed"] == 42

    @pytest.mark.asyncio
    async def test_malformed_response_retries_then_raises(self, client_and_mock):
        """Azure Front Door can return an HTML page for parse() too — must retry and raise."""
        client, mock_inner = client_and_mock
        mock_inner.beta.chat.completions.parse.return_value = "<html>Service Unavailable</html>"

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(MalformedResponseError):
                await client.parse("gpt-4o", [], _Schema)

        assert mock_inner.beta.chat.completions.parse.await_count == client._max_retries

    @pytest.mark.asyncio
    async def test_malformed_response_recovers_on_retry(self, client_and_mock):
        """parse() succeeds when a malformed response is followed by a valid one."""
        client, mock_inner = client_and_mock
        expected = _Schema(value="ok")
        mock_inner.beta.chat.completions.parse.side_effect = [
            "<html>Service Unavailable</html>",
            _parse_response(_parse_choice(parsed=expected)),
        ]

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await client.parse("gpt-4o", [], _Schema)

        assert result is expected
        assert mock_inner.beta.chat.completions.parse.await_count == 2


# ---------------------------------------------------------------------------
# batch_parse()
# ---------------------------------------------------------------------------


class TestBatchParse:
    @pytest.mark.asyncio
    async def test_preserves_order(self, client_and_mock):
        client, mock_inner = client_and_mock
        items = [_Schema(value=str(i)) for i in range(3)]
        mock_inner.beta.chat.completions.parse.side_effect = [
            _parse_response(_parse_choice(parsed=item)) for item in items
        ]

        results = await client.batch_parse(
            [
                {
                    "deployment": "gpt-4o",
                    "messages": [{"role": "user", "content": str(i)}],
                }
                for i in range(3)
            ],
            response_format=_Schema,
        )

        assert results == items

    @pytest.mark.asyncio
    async def test_captures_exceptions_in_place(self, client_and_mock):
        client, mock_inner = client_and_mock
        ok = _Schema(value="fine")
        mock_inner.beta.chat.completions.parse.side_effect = [
            AuthenticationError(message="bad", response=MagicMock(), body=None),
            _parse_response(_parse_choice(parsed=ok)),
        ]

        results = await client.batch_parse(
            [
                {"deployment": "gpt-4o", "messages": []},
                {"deployment": "gpt-4o", "messages": []},
            ],
            response_format=_Schema,
        )

        assert isinstance(results[0], AuthenticationError)
        assert results[1] is ok

    @pytest.mark.asyncio
    async def test_content_filter_captured_in_place(self, client_and_mock):
        """ContentFilterError from a single item should not abort the whole batch."""
        client, mock_inner = client_and_mock
        ok = _Schema(value="fine")
        cf_choice = _parse_choice(finish_reason="content_filter")
        cf_choice.content_filter_results = {}
        mock_inner.beta.chat.completions.parse.side_effect = [
            _parse_response(cf_choice),
            _parse_response(_parse_choice(parsed=ok)),
        ]

        results = await client.batch_parse(
            [
                {"deployment": "gpt-4o", "messages": []},
                {"deployment": "gpt-4o", "messages": []},
            ],
            response_format=_Schema,
        )

        assert isinstance(results[0], ContentFilterError)
        assert results[1] is ok
