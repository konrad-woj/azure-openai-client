"""Configure the test environment before any test module is imported.

utils/config.py runs Azure/OpenAI side-effects at module level, so we stub it
out in sys.modules before the module under test is imported.  We also patch
AsyncAzureOpenAI so no real HTTP client is instantiated during import.
"""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# Stub utils.config before anything else can import it.
class _ConfigModule(ModuleType):
    AZURE_ENDPOINT: str
    OPENAI_API_KEY: str
    OPENAI_API_VERSION: str
    DOMAIN_SYSTEM_PROMPT: str


_config_stub = _ConfigModule("utils.config")
_config_stub.AZURE_ENDPOINT = "https://fake.openai.azure.com/"
_config_stub.OPENAI_API_KEY = "fake-key"
_config_stub.OPENAI_API_VERSION = "2024-02-01"
_config_stub.DOMAIN_SYSTEM_PROMPT = "You are a helpful assistant."
sys.modules.setdefault("utils.config", _config_stub)

# Import the module under test while AsyncAzureOpenAI is patched so the
# constructor never tries to open a real connection.
with patch("openai.AsyncAzureOpenAI", autospec=False):
    from azure_openai_client.async_openai_client import (
        AsyncAzureOpenAIClient,
    )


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
