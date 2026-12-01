from azure_openai_client.async_openai_client import AsyncAzureOpenAIClient
from azure_openai_client.exceptions import (
    ContentFilterError,
    MalformedResponseError,
    MaxTokensExceededError,
    ModelRefusalError,
)
from azure_openai_client.models import ChatRequest, ParseRequest

__all__ = [
    "AsyncAzureOpenAIClient",
    "ChatRequest",
    "ContentFilterError",
    "MalformedResponseError",
    "MaxTokensExceededError",
    "ModelRefusalError",
    "ParseRequest",
]

try:
    from azure_openai_client.langchain_adapter import AzureOpenAILangChainAdapter

    __all__ += ["AzureOpenAILangChainAdapter"]
except ModuleNotFoundError:
    pass
