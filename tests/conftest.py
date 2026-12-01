"""Configure shared pytest fixtures for the Azure OpenAI client tests."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from azure_openai_client.async_openai_client import AsyncAzureOpenAIClient

_CONFIG_ENV_VARS = (
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_API_VERSION",
    "AZURE_ENDPOINT",
    "OPENAI_API_KEY",
    "OPENAI_API_VERSION",
    "AZURE_USE_AAD",
    "DOMAIN_SYSTEM_PROMPT",
)


@pytest.fixture(autouse=True)
def classic_endpoint_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate tests from the shell env and default to a valid classic Azure OpenAI configuration."""
    for env_var in _CONFIG_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://test-resource.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")


@pytest.fixture
def client_and_mock() -> tuple[AsyncAzureOpenAIClient, MagicMock]:
    """Return a fresh AsyncAzureOpenAIClient with a mocked inner _client."""
    mock_inner = MagicMock()
    mock_inner.chat.completions.create = AsyncMock()
    mock_inner.chat.completions.parse = AsyncMock()
    with patch(
        "azure_openai_client.async_openai_client.AsyncAzureOpenAI",
        return_value=mock_inner,
    ):
        client = AsyncAzureOpenAIClient(max_concurrency=10)
    return client, mock_inner
