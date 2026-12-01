"""Unit tests for AsyncAzureOpenAIClient.

Stubs and patching are handled in conftest.py so this file contains only plain imports and test logic.
"""

from __future__ import annotations

import asyncio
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


# ---------------------------------------------------------------------------
# Environment variable configuration
# ---------------------------------------------------------------------------


class TestEnvVarConfiguration:
    def test_prefers_azure_openai_prefixed_vars(self, monkeypatch):
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://new.example.com")
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "new-key")
        monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")
        monkeypatch.setenv("AZURE_ENDPOINT", "https://legacy.example.com")
        monkeypatch.setenv("OPENAI_API_KEY", "legacy-key")
        monkeypatch.setenv("OPENAI_API_VERSION", "2024-01-01-preview")

        with patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI") as mock_ctor:
            AsyncAzureOpenAIClient()

        _, call_kwargs = mock_ctor.call_args
        assert call_kwargs["azure_endpoint"] == "https://new.example.com"
        assert call_kwargs["api_key"] == "new-key"
        assert call_kwargs["api_version"] == "2025-01-01-preview"

    def test_falls_back_to_legacy_vars(self, monkeypatch):
        monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
        monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("AZURE_OPENAI_API_VERSION", raising=False)
        monkeypatch.setenv("AZURE_ENDPOINT", "https://legacy.example.com")
        monkeypatch.setenv("OPENAI_API_KEY", "legacy-key")
        monkeypatch.setenv("OPENAI_API_VERSION", "2024-01-01-preview")

        with patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI") as mock_ctor:
            AsyncAzureOpenAIClient()

        _, call_kwargs = mock_ctor.call_args
        assert call_kwargs["azure_endpoint"] == "https://legacy.example.com"
        assert call_kwargs["api_key"] == "legacy-key"
        assert call_kwargs["api_version"] == "2024-01-01-preview"

    @pytest.mark.parametrize(
        "endpoint",
        [
            "https://my-llama-deployment.eastus.models.ai.azure.com",
            "https://my-cohere-deployment.eastus.inference.ai.azure.com",
        ],
    )
    def test_foundry_serverless_endpoint_uses_async_openai(self, monkeypatch, endpoint):
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", endpoint)
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "inference-key")
        monkeypatch.delenv("AZURE_OPENAI_API_VERSION", raising=False)

        with patch("azure_openai_client.async_openai_client.AsyncOpenAI") as mock_ctor:
            client = AsyncAzureOpenAIClient()

        _, call_kwargs = mock_ctor.call_args
        assert call_kwargs["base_url"] == endpoint + "/v1"
        assert call_kwargs["api_key"] == "inference-key"
        assert client._is_legacy_serverless is True

    def test_non_foundry_endpoint_uses_async_azure_openai(self, monkeypatch):
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://my-resource.openai.azure.com")
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "api-key")
        monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")

        with patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI") as mock_ctor:
            client = AsyncAzureOpenAIClient()

        assert mock_ctor.called
        assert client._is_legacy_serverless is False

    def test_aad_auth_uses_bearer_token_provider_instead_of_api_key(self, monkeypatch):
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://my-resource.openai.azure.com")
        monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")
        monkeypatch.setenv("AZURE_USE_AAD", "true")
        monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)

        with (
            patch("azure.identity.aio.DefaultAzureCredential") as mock_credential,
            patch("azure.identity.aio.get_bearer_token_provider", return_value="token-provider") as mock_provider,
            patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI") as mock_ctor,
        ):
            client = AsyncAzureOpenAIClient()

        mock_provider.assert_called_once_with(
            mock_credential.return_value, "https://cognitiveservices.azure.com/.default"
        )
        _, call_kwargs = mock_ctor.call_args
        assert call_kwargs["azure_ad_token_provider"] == "token-provider"
        assert "api_key" not in call_kwargs
        assert client._is_legacy_serverless is False
        assert client._credential is mock_credential.return_value

    def test_foundry_endpoint_takes_precedence_over_aad(self, monkeypatch):
        """A Foundry Serverless endpoint must win even if AZURE_USE_AAD=true is also set —
        AAD/DefaultAzureCredential should never be constructed in that case."""
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://my-llama.eastus.models.ai.azure.com")
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "inference-key")
        monkeypatch.setenv("AZURE_USE_AAD", "true")

        with (
            patch("azure.identity.aio.DefaultAzureCredential") as mock_credential,
            patch("azure_openai_client.async_openai_client.AsyncOpenAI"),
        ):
            client = AsyncAzureOpenAIClient()

        assert client._is_legacy_serverless is True
        assert client._credential is None
        mock_credential.assert_not_called()

    @pytest.mark.asyncio
    async def test_close_also_closes_aad_credential(self, monkeypatch):
        """The AAD credential's async session must be released alongside the HTTP client, or it leaks."""
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://my-resource.openai.azure.com")
        monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")
        monkeypatch.setenv("AZURE_USE_AAD", "true")
        monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)

        with (
            patch("azure.identity.aio.DefaultAzureCredential") as mock_credential_ctor,
            patch("azure.identity.aio.get_bearer_token_provider", return_value="token-provider"),
            patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI") as mock_ctor,
        ):
            mock_credential_ctor.return_value.close = AsyncMock()
            mock_ctor.return_value.close = AsyncMock()
            client = AsyncAzureOpenAIClient()
            await client.close()

        mock_ctor.return_value.close.assert_awaited_once()
        mock_credential_ctor.return_value.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_close_without_aad_does_not_touch_credential(self, monkeypatch):
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://my-resource.openai.azure.com")
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "api-key")
        monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")
        monkeypatch.delenv("AZURE_USE_AAD", raising=False)

        with patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI") as mock_ctor:
            mock_ctor.return_value.close = AsyncMock()
            client = AsyncAzureOpenAIClient()
            assert client._credential is None
            await client.close()

        mock_ctor.return_value.close.assert_awaited_once()


class TestV1Endpoint:
    @pytest.mark.parametrize(
        "endpoint",
        [
            "https://my-resource.openai.azure.com/openai/v1/",
            "https://my-resource.services.ai.azure.com/openai/v1",
        ],
    )
    def test_v1_endpoint_uses_async_openai_without_api_version(self, monkeypatch, endpoint):
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", endpoint)
        monkeypatch.delenv("AZURE_OPENAI_API_VERSION")

        with (
            patch("azure_openai_client.async_openai_client.AsyncOpenAI") as mock_openai_ctor,
            patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI") as mock_azure_ctor,
        ):
            client = AsyncAzureOpenAIClient()

        mock_azure_ctor.assert_not_called()
        _, call_kwargs = mock_openai_ctor.call_args
        assert call_kwargs["base_url"] == endpoint.rstrip("/") + "/"
        assert call_kwargs["api_key"] == "test-key"
        assert "api_version" not in call_kwargs
        assert client._is_legacy_serverless is False

    @pytest.mark.asyncio
    async def test_v1_endpoint_with_aad_passes_token_provider_as_api_key(self, monkeypatch):
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://my-resource.services.ai.azure.com/openai/v1/")
        monkeypatch.setenv("AZURE_USE_AAD", "true")
        monkeypatch.delenv("AZURE_OPENAI_API_KEY")

        with (
            patch("azure.identity.aio.DefaultAzureCredential") as mock_credential_ctor,
            patch("azure.identity.aio.get_bearer_token_provider", return_value="token-provider") as mock_provider,
            patch("azure_openai_client.async_openai_client.AsyncOpenAI") as mock_ctor,
        ):
            mock_credential_ctor.return_value.close = AsyncMock()
            mock_ctor.return_value.close = AsyncMock()
            client = AsyncAzureOpenAIClient()
            await client.close()

        mock_provider.assert_called_once_with(mock_credential_ctor.return_value, "https://ai.azure.com/.default")
        _, call_kwargs = mock_ctor.call_args
        assert call_kwargs["api_key"] == "token-provider"
        mock_credential_ctor.return_value.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_parse_is_supported_on_v1_endpoint(self, monkeypatch):
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://my-resource.services.ai.azure.com/openai/v1/")
        mock_inner = MagicMock()
        mock_inner.chat.completions.parse = AsyncMock(return_value=_parse_response(_parse_choice()))

        with patch("azure_openai_client.async_openai_client.AsyncOpenAI", return_value=mock_inner):
            client = AsyncAzureOpenAIClient()

        result = await client.parse("gpt-4.1", [{"role": "user", "content": "hi"}], _Schema)

        assert isinstance(result, _Schema)


class TestMissingConfiguration:
    def test_classic_endpoint_without_api_version_raises(self, monkeypatch):
        monkeypatch.delenv("AZURE_OPENAI_API_VERSION")
        with pytest.raises(ValueError, match="api_version"):
            AsyncAzureOpenAIClient()

    def test_no_endpoint_raises(self, monkeypatch):
        monkeypatch.delenv("AZURE_OPENAI_ENDPOINT")
        with pytest.raises(ValueError, match="endpoint"):
            AsyncAzureOpenAIClient()


class TestConstructorOverrides:
    def test_arguments_override_env_vars(self):
        with patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI") as mock_ctor:
            AsyncAzureOpenAIClient(
                azure_endpoint="https://other.openai.azure.com/",
                api_key="arg-key",
                api_version="2024-10-21",
            )

        _, call_kwargs = mock_ctor.call_args
        assert call_kwargs["azure_endpoint"] == "https://other.openai.azure.com/"
        assert call_kwargs["api_key"] == "arg-key"
        assert call_kwargs["api_version"] == "2024-10-21"

    def test_partial_override_keeps_env_for_the_rest(self):
        with patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI") as mock_ctor:
            AsyncAzureOpenAIClient(api_key="arg-key")

        _, call_kwargs = mock_ctor.call_args
        assert call_kwargs["azure_endpoint"] == "https://test-resource.openai.azure.com/"
        assert call_kwargs["api_key"] == "arg-key"
        assert call_kwargs["api_version"] == "2025-01-01-preview"

    def test_endpoint_argument_drives_routing(self):
        """A v1 endpoint passed as an argument must switch to AsyncOpenAI, not bypass detection."""
        with patch("azure_openai_client.async_openai_client.AsyncOpenAI") as mock_ctor:
            AsyncAzureOpenAIClient(azure_endpoint="https://other.services.ai.azure.com/openai/v1/")

        _, call_kwargs = mock_ctor.call_args
        assert call_kwargs["base_url"] == "https://other.services.ai.azure.com/openai/v1/"


# ---------------------------------------------------------------------------
# Static / pure-logic tests
# ---------------------------------------------------------------------------


class TestPrependDomainSystemPrompt:
    @pytest.fixture
    def client_with_prompt(self):
        with patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI"):
            return AsyncAzureOpenAIClient(domain_system_prompt="Be concise.")

    @pytest.fixture
    def client_no_prompt(self):
        with patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI"):
            return AsyncAzureOpenAIClient(domain_system_prompt="")

    def test_prepends_when_no_system_message(self, client_with_prompt):
        messages = [{"role": "user", "content": "hello"}]
        result = client_with_prompt._prepend_domain_system_prompt(messages)
        assert result[0] == {"role": "system", "content": "Be concise."}
        assert result[1] == messages[0]

    def test_no_op_when_system_message_already_exists(self, client_with_prompt):
        messages = [
            {"role": "system", "content": "Custom prompt."},
            {"role": "user", "content": "hello"},
        ]
        result = client_with_prompt._prepend_domain_system_prompt(messages)
        assert result is messages

    def test_no_op_when_prompt_is_empty(self, client_no_prompt):
        messages = [{"role": "user", "content": "hello"}]
        result = client_no_prompt._prepend_domain_system_prompt(messages)
        assert result is messages

    def test_does_not_mutate_original_list(self, client_with_prompt):
        original = [{"role": "user", "content": "hello"}]
        result = client_with_prompt._prepend_domain_system_prompt(original)
        assert result is not original
        assert len(original) == 1

    @pytest.mark.asyncio
    async def test_system_prompt_injected_into_chat_call(self, client_with_prompt):
        mock_inner = MagicMock()
        mock_inner.chat.completions.create = AsyncMock(return_value=MagicMock(usage=None))
        client_with_prompt._client = mock_inner

        await client_with_prompt.chat("gpt-4.1-mini", [{"role": "user", "content": "hi"}])

        _, call_kwargs = mock_inner.chat.completions.create.call_args
        assert call_kwargs["messages"][0] == {"role": "system", "content": "Be concise."}


class TestIsContentFilterResponse:
    def test_content_filter_finish_reason_returns_true(self):
        r = MagicMock()
        r.choices = [MagicMock(finish_reason="content_filter")]
        assert AsyncAzureOpenAIClient._is_content_filter_response(r) is True

    def test_stop_finish_reason_returns_false(self):
        r = MagicMock()
        r.choices = [MagicMock(finish_reason="stop")]
        assert AsyncAzureOpenAIClient._is_content_filter_response(r) is False

    def test_empty_choices_returns_false(self):
        r = MagicMock()
        r.choices = []
        assert AsyncAzureOpenAIClient._is_content_filter_response(r) is False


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
        with patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI"):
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

    def test_never_negative(self):
        """With jitter magnitude exceeding the base delay, the raw base+jitter sum goes negative
        and must be clamped — a jitter <= 1.0 config can never actually exercise that clamp."""
        with patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI"):
            client = AsyncAzureOpenAIClient(retry_jitter=2.0)

        with patch("azure_openai_client.async_openai_client.random.random", return_value=0.0):
            assert client._backoff_delay(0) == 0.0


class TestRateLimitDelay:
    @pytest.fixture
    def client(self):
        with patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI"):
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

    def test_ignores_xratelimit_reset_header(self, client):
        """x-ratelimit-reset-requests is a quota-reset time, not a retry hint — only retry-after counts."""
        exc = self._make_exc(xratelimit="45")
        with patch("azure_openai_client.async_openai_client.random.random", return_value=0.5):
            expected = client._backoff_delay(0)
            delay = client._rate_limit_delay(exc, attempt=0)
        assert delay == expected

    def test_falls_back_to_backoff_when_no_header(self, client):
        exc = self._make_exc()
        with patch("azure_openai_client.async_openai_client.random.random", return_value=0.5):
            expected = client._backoff_delay(0)
            delay = client._rate_limit_delay(exc, attempt=0)
        assert delay == expected

    def test_backoff_wins_when_retry_after_header_is_smaller(self, client):
        """max(backoff, retry_after) must not collapse to just 'return retry_after' — at a high
        attempt count the exponential backoff can exceed a small server-supplied header value."""
        exc = self._make_exc(retry_after="1")
        with patch("azure_openai_client.async_openai_client.random.random", return_value=0.5):
            expected_backoff = client._backoff_delay(attempt=10)
            delay = client._rate_limit_delay(exc, attempt=10)
        assert expected_backoff > 1.0
        assert delay == expected_backoff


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
    async def test_content_filter_response_raises_content_filter_error(self, client_and_mock):
        """chat() must raise ContentFilterError when finish_reason='content_filter' in the response."""
        client, mock_inner = client_and_mock
        cf_results = {"sexual": {"filtered": True, "severity": "high"}}
        response = MagicMock(usage=None)
        response.choices = [MagicMock(finish_reason="content_filter", content_filter_results=cf_results)]
        mock_inner.chat.completions.create.return_value = response

        with pytest.raises(ContentFilterError) as exc_info:
            await client.chat("gpt-4.1-mini", [{"role": "user", "content": "hi"}])

        assert exc_info.value.content_filter_results is cf_results
        assert mock_inner.chat.completions.create.await_count == 1

    @pytest.mark.asyncio
    async def test_content_filter_response_without_results_attribute(self, client_and_mock):
        """content_filter_results may be absent on some Azure responses — getattr fallback must not crash."""
        client, mock_inner = client_and_mock
        response = MagicMock(usage=None)
        choice = MagicMock(finish_reason="content_filter")
        del choice.content_filter_results
        response.choices = [choice]
        mock_inner.chat.completions.create.return_value = response

        with pytest.raises(ContentFilterError) as exc_info:
            await client.chat("gpt-4.1-mini", [])

        assert exc_info.value.content_filter_results is None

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
    async def test_retries_with_frequency_penalty_when_no_temperature(self, client_and_mock):
        """Without temperature, each retry increments frequency_penalty instead."""
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.create.return_value = _truncated_response()

        with pytest.raises(MaxTokensExceededError) as exc_info:
            await client.chat("gpt-4.1-mini", [], max_tokens=10)

        assert exc_info.value.attempts == client._max_tokens_retries + 1
        assert mock_inner.chat.completions.create.await_count == client._max_tokens_retries + 1
        # Each call after the first must receive a higher frequency_penalty.
        penalties = [kw.get("frequency_penalty", 0.0) for _, kw in mock_inner.chat.completions.create.call_args_list]
        assert penalties[0] == 0.0
        for i in range(1, len(penalties)):
            assert penalties[i] > penalties[i - 1]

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


class TestEmbed:
    @pytest.mark.asyncio
    async def test_returns_embedding_vector(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.embeddings = MagicMock()
        mock_inner.embeddings.create = AsyncMock(return_value=MagicMock(data=[MagicMock(embedding=[0.1, 0.2, 0.3])]))

        result = await client.embed("hello", deployment="text-embedding-3-small")

        assert result == [0.1, 0.2, 0.3]
        mock_inner.embeddings.create.assert_awaited_once_with(input="hello", model="text-embedding-3-small")

    @pytest.mark.asyncio
    async def test_semaphore_is_acquired(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.embeddings = MagicMock()
        mock_inner.embeddings.create = AsyncMock(return_value=MagicMock(data=[MagicMock(embedding=[0.5])]))

        mock_sem = AsyncMock()
        mock_sem.__aenter__ = AsyncMock(return_value=None)
        mock_sem.__aexit__ = AsyncMock(return_value=False)
        client._semaphore = mock_sem

        await client.embed("test", deployment="text-embedding-3-small")
        mock_sem.__aenter__.assert_awaited_once()


class TestBatchEmbed:
    @pytest.mark.asyncio
    async def test_returns_vectors_in_input_order_regardless_of_response_order(self, client_and_mock):
        """The API may return embeddings out of order; batch_embed must re-sort by .index."""
        client, mock_inner = client_and_mock
        mock_inner.embeddings = MagicMock()
        mock_inner.embeddings.create = AsyncMock(
            return_value=MagicMock(
                data=[
                    MagicMock(index=1, embedding=[0.2]),
                    MagicMock(index=0, embedding=[0.1]),
                ]
            )
        )

        result = await client.batch_embed(["first", "second"], deployment="text-embedding-3-small")

        assert result == [[0.1], [0.2]]
        mock_inner.embeddings.create.assert_awaited_once_with(input=["first", "second"], model="text-embedding-3-small")


class TestParseFoundryGuard:
    @pytest.mark.asyncio
    async def test_parse_raises_not_implemented_on_foundry_serverless(self, monkeypatch):
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://my-llama.eastus.models.ai.azure.com")
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "inference-key")

        with patch("azure_openai_client.async_openai_client.AsyncOpenAI"):
            client = AsyncAzureOpenAIClient()

        with pytest.raises(NotImplementedError):
            await client.parse("some-deployment", [], _Schema)

    @pytest.mark.asyncio
    async def test_batch_parse_captures_not_implemented_in_place_on_foundry_serverless(self, monkeypatch):
        """batch_parse() wraps every parse() call in gather(return_exceptions=True) — the Foundry
        guard's NotImplementedError must show up captured in the results list like any other
        exception, not escape and abort the whole batch."""
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://my-llama.eastus.models.ai.azure.com")
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "inference-key")

        with patch("azure_openai_client.async_openai_client.AsyncOpenAI"):
            client = AsyncAzureOpenAIClient()

        results = await client.batch_parse(
            [{"deployment": "some-deployment", "messages": []}],
            response_format=_Schema,
        )

        assert isinstance(results[0], NotImplementedError)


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
        mock_inner.chat.completions.parse.return_value = _parse_response(_parse_choice(parsed=expected))

        result = await client.parse("gpt-4o", [{"role": "user", "content": "hi"}], _Schema)

        assert result is expected
        mock_inner.chat.completions.parse.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_content_filter_raises_content_filter_error(self, client_and_mock):
        client, mock_inner = client_and_mock
        cf_results = {"hate": {"filtered": True}}
        choice = _parse_choice(finish_reason="content_filter")
        choice.content_filter_results = cf_results
        mock_inner.chat.completions.parse.return_value = _parse_response(choice)

        with pytest.raises(ContentFilterError) as exc_info:
            await client.parse("gpt-4o", [], _Schema)

        assert exc_info.value.content_filter_results is cf_results
        assert mock_inner.chat.completions.parse.await_count == 1

    @pytest.mark.asyncio
    async def test_retries_with_frequency_penalty_when_no_temperature(self, client_and_mock):
        """Without temperature, each retry increments frequency_penalty instead."""
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.parse.return_value = _parse_response(_parse_choice(finish_reason="length"))

        with pytest.raises(MaxTokensExceededError) as exc_info:
            await client.parse("gpt-4o", [], _Schema)

        assert exc_info.value.attempts == client._max_tokens_retries + 1
        assert mock_inner.chat.completions.parse.await_count == client._max_tokens_retries + 1
        penalties = [kw.get("frequency_penalty", 0.0) for _, kw in mock_inner.chat.completions.parse.call_args_list]
        assert penalties[0] == 0.0
        for i in range(1, len(penalties)):
            assert penalties[i] > penalties[i - 1]

    @pytest.mark.asyncio
    async def test_retries_with_higher_temperature_then_succeeds(self, client_and_mock):
        """A truncated response is retried with higher temperature; a complete response ends the loop."""
        client, mock_inner = client_and_mock
        expected = _Schema(value="ok")
        mock_inner.chat.completions.parse.side_effect = [
            _parse_response(_parse_choice(finish_reason="length")),
            _parse_response(_parse_choice(parsed=expected)),
        ]
        initial_temp = 0.5

        result = await client.parse("gpt-4o", [], _Schema, temperature=initial_temp)

        assert result is expected
        assert mock_inner.chat.completions.parse.await_count == 2
        _, second_call_kwargs = mock_inner.chat.completions.parse.call_args_list[1]
        assert second_call_kwargs["temperature"] == pytest.approx(initial_temp + client._temperature_increment)

    @pytest.mark.asyncio
    async def test_raises_after_all_retries_exhausted(self, client_and_mock):
        """If every attempt is truncated, MaxTokensExceededError is raised with the attempt count."""
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.parse.return_value = _parse_response(_parse_choice(finish_reason="length"))

        with pytest.raises(MaxTokensExceededError) as exc_info:
            await client.parse("gpt-4o", [], _Schema, temperature=0.7)

        assert exc_info.value.attempts == client._max_tokens_retries + 1
        assert mock_inner.chat.completions.parse.await_count == client._max_tokens_retries + 1

    @pytest.mark.asyncio
    async def test_refusal_raises_model_refusal_error(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.parse.return_value = _parse_response(
            _parse_choice(finish_reason="stop", refusal="I cannot do that.")
        )

        with pytest.raises(ModelRefusalError) as exc_info:
            await client.parse("gpt-4o", [], _Schema)

        assert "I cannot do that." in exc_info.value.refusal

    @pytest.mark.asyncio
    async def test_unknown_finish_reason_raises_value_error(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.parse.return_value = _parse_response(_parse_choice(finish_reason="weird_reason"))

        with pytest.raises(ValueError, match="Unexpected finish_reason"):
            await client.parse("gpt-4o", [], _Schema)

    @pytest.mark.asyncio
    async def test_api_errors_retry_same_as_chat(self, client_and_mock):
        """Transient API errors go through _with_retry identically to chat()."""
        client, mock_inner = client_and_mock
        ok = _parse_response(_parse_choice())
        mock_inner.chat.completions.parse.side_effect = [
            APITimeoutError(request=MagicMock()),
            ok,
        ]

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await client.parse("gpt-4o", [], _Schema)

        assert result is ok.choices[0].message.parsed
        assert mock_inner.chat.completions.parse.await_count == 2

    @pytest.mark.asyncio
    async def test_auth_error_raises_without_retry(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.parse.side_effect = AuthenticationError(
            message="bad key", response=MagicMock(), body=None
        )

        with pytest.raises(AuthenticationError):
            await client.parse("gpt-4o", [], _Schema)

        assert mock_inner.chat.completions.parse.await_count == 1

    @pytest.mark.asyncio
    async def test_kwargs_forwarded_to_api(self, client_and_mock):
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.parse.return_value = _parse_response(_parse_choice())

        await client.parse("gpt-4o", [], _Schema, temperature=0.2, seed=42)

        _, call_kwargs = mock_inner.chat.completions.parse.call_args
        assert call_kwargs["temperature"] == 0.2
        assert call_kwargs["seed"] == 42

    @pytest.mark.asyncio
    async def test_malformed_response_retries_then_raises(self, client_and_mock):
        """Azure Front Door can return an HTML page for parse() too — must retry and raise."""
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.parse.return_value = "<html>Service Unavailable</html>"

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(MalformedResponseError):
                await client.parse("gpt-4o", [], _Schema)

        assert mock_inner.chat.completions.parse.await_count == client._max_retries

    @pytest.mark.asyncio
    async def test_malformed_response_recovers_on_retry(self, client_and_mock):
        """parse() succeeds when a malformed response is followed by a valid one."""
        client, mock_inner = client_and_mock
        expected = _Schema(value="ok")
        mock_inner.chat.completions.parse.side_effect = [
            "<html>Service Unavailable</html>",
            _parse_response(_parse_choice(parsed=expected)),
        ]

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await client.parse("gpt-4o", [], _Schema)

        assert result is expected
        assert mock_inner.chat.completions.parse.await_count == 2

    @pytest.mark.asyncio
    async def test_include_usage_returns_parsed_and_usage_tuple(self, client_and_mock):
        client, mock_inner = client_and_mock
        expected = _Schema(value="hello")
        usage = MagicMock()
        response = _parse_response(_parse_choice(parsed=expected))
        response.usage = usage
        mock_inner.chat.completions.parse.return_value = response

        result = await client.parse("gpt-4o", [], _Schema, include_usage=True)

        assert result == (expected, usage)

    @pytest.mark.asyncio
    async def test_include_usage_false_returns_parsed_only(self, client_and_mock):
        client, mock_inner = client_and_mock
        expected = _Schema(value="hello")
        response = _parse_response(_parse_choice(parsed=expected))
        response.usage = MagicMock()
        mock_inner.chat.completions.parse.return_value = response

        result = await client.parse("gpt-4o", [], _Schema)

        assert result is expected

    @pytest.mark.asyncio
    async def test_include_usage_with_missing_usage_returns_none(self, client_and_mock):
        client, mock_inner = client_and_mock
        expected = _Schema(value="hello")
        mock_inner.chat.completions.parse.return_value = _parse_response(_parse_choice(parsed=expected))

        result = await client.parse("gpt-4o", [], _Schema, include_usage=True)

        assert result == (expected, None)


# ---------------------------------------------------------------------------
# batch_parse()
# ---------------------------------------------------------------------------


class TestBatchParse:
    @pytest.mark.asyncio
    async def test_preserves_order(self, client_and_mock):
        client, mock_inner = client_and_mock
        items = [_Schema(value=str(i)) for i in range(3)]
        mock_inner.chat.completions.parse.side_effect = [_parse_response(_parse_choice(parsed=item)) for item in items]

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
        mock_inner.chat.completions.parse.side_effect = [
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
        mock_inner.chat.completions.parse.side_effect = [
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

    @pytest.mark.asyncio
    async def test_include_usage_returns_tuples(self, client_and_mock):
        client, mock_inner = client_and_mock
        item = _Schema(value="ok")
        usage = MagicMock()
        response = _parse_response(_parse_choice(parsed=item))
        response.usage = usage
        mock_inner.chat.completions.parse.return_value = response

        results = await client.batch_parse(
            [{"deployment": "gpt-4o", "messages": []}],
            response_format=_Schema,
            include_usage=True,
        )

        assert results == [(item, usage)]

    @pytest.mark.asyncio
    async def test_include_usage_still_captures_exceptions_in_place(self, client_and_mock):
        client, mock_inner = client_and_mock
        item = _Schema(value="ok")
        mock_inner.chat.completions.parse.side_effect = [
            AuthenticationError(message="bad", response=MagicMock(), body=None),
            _parse_response(_parse_choice(parsed=item)),
        ]

        results = await client.batch_parse(
            [{"deployment": "gpt-4o", "messages": []}, {"deployment": "gpt-4o", "messages": []}],
            response_format=_Schema,
            include_usage=True,
        )

        assert isinstance(results[0], AuthenticationError)
        assert results[1] == (item, None)

    @pytest.mark.asyncio
    async def test_per_request_include_usage_key_does_not_collide_with_batch_flag(self, client_and_mock):
        """A stray 'include_usage' key inside a request dict must not raise a duplicate-kwarg TypeError."""
        client, mock_inner = client_and_mock
        mock_inner.chat.completions.parse.return_value = _parse_response(_parse_choice())

        results = await client.batch_parse(
            [{"deployment": "gpt-4o", "messages": [], "include_usage": True}],
            response_format=_Schema,
        )

        assert results[0] == _Schema(value="ok")
