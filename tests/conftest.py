"""Configure shared pytest fixtures for the Azure OpenAI client tests."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from azure_openai_client.async_openai_client import AsyncAzureOpenAIClient


@pytest.fixture
def client_and_mock() -> tuple[AsyncAzureOpenAIClient, MagicMock]:
    """Return a fresh AsyncAzureOpenAIClient with a mocked inner _client."""
    mock_inner = MagicMock()
    mock_inner.chat.completions.create = AsyncMock()
    mock_inner.beta.chat.completions.parse = AsyncMock()
    with patch(
        "azure_openai_client.async_openai_client.AsyncAzureOpenAI",
        return_value=mock_inner,
    ):
        client = AsyncAzureOpenAIClient(max_concurrency=10)
    return client, mock_inner
