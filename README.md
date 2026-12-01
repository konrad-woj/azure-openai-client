# Async AzureOpenAI wrapper with extensive error handling for production use

> TL;DR: A production-grade async client for Azure OpenAI with automatic retries, concurrency control, structured output support, and a drop-in LangGraph/LangChain adapter.

## TOC

- [Features](#features)
- [Installation](#installation)
- [Configuration](#configuration)
  - [Endpoint kinds](#endpoint-kinds)
- [Usage](#usage)
  - [Getting Started](#getting-started)
  - [Examples](#examples)
  - [API Reference](#api-reference)
  - [Guardrails](#guardrails)
- [Microsoft Foundry](#microsoft-foundry)
- [LangGraph adapter](#langgraph-adapter)
- [Development](#development)
- [License](#license)
- [Contributing](#contributing)

## Features

- **Automatic retries** with exponential backoff and jitter for transient failures
- **Concurrency control** via semaphore to respect Azure quotas
- **Structured output** — parse responses directly into Pydantic models
- **Max tokens recovery** — retries with temperature increment when responses are truncated
- **Batch execution** — concurrent requests with per-item exception capture
- **Streaming** — token streaming with the same retry policy on connect
- **Embeddings** — generate embedding vectors (single and batch)
- **Microsoft Foundry** — works with classic Azure OpenAI, the v1 API (`/openai/v1/`, incl. Foundry models such as DeepSeek or Grok), and legacy Foundry Serverless endpoints, detected from the endpoint URL
- **Entra ID (AAD) auth** — keyless auth with automatic token refresh
- **LangGraph integration** — drop-in `AzureChatOpenAI` replacement that preserves all retry and error-handling behaviour

## Installation

```bash
uv add azure-openai-client
```

For LangGraph / LangChain support:

```bash
uv add "azure-openai-client[langgraph]"
```

For Entra ID (AAD) authentication:

```bash
uv add "azure-openai-client[foundry]"
```

Requires Python >=3.13.

## Configuration

Set the following environment variables before using the client:

| Variable                    | Description                                                    | Required                      |
|-----------------------------|----------------------------------------------------------------|-------------------------------|
| `AZURE_OPENAI_ENDPOINT`     | Endpoint URL — see [Endpoint kinds](#endpoint-kinds)           | Yes                           |
| `AZURE_OPENAI_API_KEY`      | API key / inference key                                        | Yes (unless using AAD)        |
| `AZURE_OPENAI_API_VERSION`  | API version (e.g. `2025-01-01-preview`)                        | Classic endpoints only        |
| `DOMAIN_SYSTEM_PROMPT`      | System prompt prepended to every request                       | No                            |
| `AZURE_USE_AAD`             | Set to `true` to use Entra ID token auth instead of an API key | No (not on legacy serverless) |

Deprecated fallbacks (used when the `AZURE_OPENAI_*` variables above are unset): `AZURE_ENDPOINT`, `OPENAI_API_KEY`, `OPENAI_API_VERSION`.

To target a different resource per client, pass `azure_endpoint`, `api_key` and `api_version` to the constructor; they take precedence over the environment variables and go through the same endpoint detection:

```python
other_client = AsyncAzureOpenAIClient(azure_endpoint="https://other-resource.openai.azure.com/", api_key="...")
```

The constructor raises `ValueError` when no endpoint is configured, or when a classic endpoint has no `api_version`.

### Endpoint kinds

| Endpoint                   | Example                                                                                       | `api_version` | AAD scope                                      | `parse()` |
|----------------------------|-----------------------------------------------------------------------------------------------|---------------|------------------------------------------------|-----------|
| Classic Azure OpenAI       | `https://<res>.openai.azure.com/`                                                             | Required      | `https://cognitiveservices.azure.com/.default` | Yes       |
| v1 API / Microsoft Foundry | `https://<res>.openai.azure.com/openai/v1/`, `https://<res>.services.ai.azure.com/openai/v1/` | Not used      | `https://ai.azure.com/.default`                | Yes       |
| Legacy Foundry Serverless  | `https://<x>.<region>.models.ai.azure.com`, `https://<x>.<region>.inference.ai.azure.com`     | Not used      | Not supported (key only)                       | No        |

The v1 API is Microsoft's recommended path for new projects: no API version to track, and the same chat completions call also serves Foundry models from other providers (e.g. DeepSeek, Grok).

## Usage

### Getting Started

```python
from azure_openai_client import AsyncAzureOpenAIClient

client = AsyncAzureOpenAIClient()
result = await client.chat(
    deployment="gpt-4.1",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(result.choices[0].message.content)
```

### Examples

#### Structured output (Pydantic model)

```python
from pydantic import BaseModel
from azure_openai_client import AsyncAzureOpenAIClient


class Summary(BaseModel):
    title: str
    bullets: list[str]


client = AsyncAzureOpenAIClient()
result = await client.parse(
    deployment="gpt-4o",
    messages=[{"role": "user", "content": "Summarize the French Revolution."}],
    response_format=Summary,
)
# result is a validated Summary instance
print(result.title)

# Pass include_usage=True to also get the CompletionUsage (token counts, cache breakdown):
result, usage = await client.parse(
    deployment="gpt-4o",
    messages=[{"role": "user", "content": "Summarize the French Revolution."}],
    response_format=Summary,
    include_usage=True,
)
```

#### Batch chat completions

```python
from azure_openai_client import AsyncAzureOpenAIClient

client = AsyncAzureOpenAIClient()
requests = [
    {"deployment": "gpt-4o-mini", "messages": [{"role": "user", "content": f"Question {i}"}]} for i in range(10)
]

results = await client.batch(requests)
# Exceptions are captured in-place; order is preserved
for r in results:
    if isinstance(r, BaseException):
        print(f"Failed: {r}")
    else:
        print(r.choices[0].message.content)
```

#### Batch structured output

```python
from pydantic import BaseModel
from azure_openai_client import AsyncAzureOpenAIClient


class Summary(BaseModel):
    title: str
    bullets: list[str]


client = AsyncAzureOpenAIClient()
results = await client.batch_parse(
    [{"deployment": "gpt-4.1", "messages": [...]} for _ in range(5)],
    response_format=Summary,
)
# Pass include_usage=True for a list of (Summary, CompletionUsage | None) tuples instead.
```

#### Embeddings

```python
from azure_openai_client import AsyncAzureOpenAIClient

client = AsyncAzureOpenAIClient()

# Single text
vector = await client.embed(text="some text", deployment="text-embedding-3-large")

# Batch (efficient — one API call, order preserved)
vectors = await client.batch_embed(
    texts=["first document", "second document", "third document"],
    deployment="text-embedding-3-large",
)
```

#### Context manager (recommended for services)

```python
from azure_openai_client import AsyncAzureOpenAIClient

async with AsyncAzureOpenAIClient() as client:
    result = await client.chat(deployment="gpt-4o", messages=[...])
```

#### Streaming

```python
import contextlib

# aclosing() releases the HTTP connection and concurrency slot immediately if you stop early.
async with contextlib.aclosing(client.stream_chat(deployment="gpt-4o", messages=[...])) as chunks:
    async for chunk in chunks:
        if chunk.choices and chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="")
```

`ContentFilterError` and `MaxTokensExceededError` are raised after the last chunk; there is no max-tokens retry while streaming.

### API Reference

#### Client configuration

```python
from azure_openai_client import AsyncAzureOpenAIClient

client = AsyncAzureOpenAIClient(
    max_concurrency=50,  # max concurrent requests (default: 50)
    timeout=300.0,  # request timeout in seconds (default: 300)
    max_retries=6,  # max retry attempts (default: 6)
    retry_base_delay=1.0,  # base delay for exponential backoff (default: 1.0)
    retry_jitter=0.1,  # random jitter added to delay (default: 0.1)
    max_tokens_retries=2,  # retries when response is truncated (default: 2)
    temperature_increment=0.1,  # temperature bump per truncation retry (default: 0.1)
    max_temperature=1.2,  # temperature ceiling (default: 1.2)
    domain_system_prompt=None,  # override DOMAIN_SYSTEM_PROMPT env var (default: None)
    azure_endpoint=None,  # override AZURE_OPENAI_ENDPOINT (default: None)
    api_key=None,  # override AZURE_OPENAI_API_KEY (default: None)
    api_version=None,  # override AZURE_OPENAI_API_VERSION (default: None)
)
```

### Guardrails

```python
from azure_openai_client.exceptions import (
    ContentFilterError,
    MaxTokensExceededError,
    ModelRefusalError,
    MalformedResponseError,
)

try:
    result = await client.chat(deployment="gpt-4o", messages=[...])
except ContentFilterError as e:
    print("Blocked by content filter:", e.content_filter_results)
except MaxTokensExceededError as e:
    print(f"Truncated after {e.attempts} attempts, max_tokens={e.max_tokens}")
except ModelRefusalError as e:
    print("Model refused:", e.refusal)
except MalformedResponseError as e:
    print("Unexpected response format:", e.response)
```

#### Retry behaviour

| Error type              | Retried                             |
|--------------------------|-------------------------------------|
| `AuthenticationError`    | No                                  |
| `BadRequestError` (4xx)  | No (unless auto-fixable params)     |
| `CancelledError`         | No                                  |
| `APIConnectionError`     | Yes                                 |
| `APITimeoutError`        | Yes                                 |
| `RateLimitError`         | Yes (respects `Retry-After` header) |
| `APIStatusError` 5xx     | Yes                                 |
| Malformed HTML response  | Yes                                 |

> **Note:** Some newer models (e.g. GPT-5-mini) reject `max_tokens` or explicit `temperature` values. The client detects these errors and automatically retries with the corrected parameters without consuming a retry slot.

## Microsoft Foundry

### v1 API (recommended)

End the endpoint with `/openai/v1/`; no `api_version` is needed and `parse()` works as usual. Use the resource endpoint (`https://<res>.services.ai.azure.com/openai/v1/`), not the Foundry *project* endpoint (`.../api/projects/<project>`):

```python
from azure_openai_client import AsyncAzureOpenAIClient

client = AsyncAzureOpenAIClient(azure_endpoint="https://my-resource.services.ai.azure.com/openai/v1/", api_key="...")
result = await client.chat(
    deployment="DeepSeek-V3.1",  # any chat model deployed on the Foundry resource
    messages=[{"role": "user", "content": "Explain quantum entanglement simply."}],
)
```

For keyless auth, install the `foundry` extra, grant the identity the **Cognitive Services OpenAI User** role and set `AZURE_USE_AAD=true`; tokens are refreshed automatically.

### Legacy Foundry Serverless (open models)

When `AZURE_OPENAI_ENDPOINT` contains `.models.ai.azure.com` or `.inference.ai.azure.com` the client automatically switches to the correct HTTP client (no `api_version`, key auth). Microsoft is retiring these endpoints in favour of the v1 API above.

#### Chat with an open model (Llama 3.3)

```python
import os

os.environ["AZURE_OPENAI_ENDPOINT"] = "https://my-llama-deployment.eastus.models.ai.azure.com"
os.environ["AZURE_OPENAI_API_KEY"] = "<inference key>"
# AZURE_OPENAI_API_VERSION is not used for Foundry Serverless

from azure_openai_client import AsyncAzureOpenAIClient

client = AsyncAzureOpenAIClient()
result = await client.chat(
    deployment="azureml-meta-llama-3-3-70b-instruct",
    messages=[{"role": "user", "content": "Explain quantum entanglement simply."}],
)
print(result.choices[0].message.content)
```

#### Embeddings with an open model (Cohere Embed v3)

```python
import os

os.environ["AZURE_OPENAI_ENDPOINT"] = "https://my-cohere-deployment.eastus.models.ai.azure.com"
os.environ["AZURE_OPENAI_API_KEY"] = "<inference key>"

from azure_openai_client import AsyncAzureOpenAIClient

client = AsyncAzureOpenAIClient()

# Single text
vector = await client.embed(
    text="Azure AI Foundry makes open models easy.",
    deployment="cohere-embed-v3-english",
)

# Batch (one API call, order preserved)
vectors = await client.batch_embed(
    texts=["first document", "second document", "third document"],
    deployment="cohere-embed-v3-english",
)
```

> **Note:** `parse()` and `with_structured_output(PydanticModel)` are **not supported** on legacy Foundry Serverless endpoints. Use a v1 endpoint, or `chat()` with `response_format={"type": "json_object"}` and parse the content manually.

## LangGraph adapter

`AzureOpenAILangChainAdapter` wraps the client as a LangChain `BaseChatModel`, making it a drop-in replacement for `AzureChatOpenAI` in any LangGraph agent. All custom behaviour — retries, semaphore, content-filter extraction, max-tokens recovery — runs transparently inside the adapter.

### Basic usage

```python
from azure_openai_client import AsyncAzureOpenAIClient, AzureOpenAILangChainAdapter

llm = AzureOpenAILangChainAdapter(
    client=AsyncAzureOpenAIClient(),
    deployment="gpt-4.1",
    model_name="gpt-4.1",
)

response = await llm.ainvoke([{"role": "user", "content": "Hello!"}])
print(response.content)
```

### Tool calling

```python
from langchain_core.tools import tool


@tool
def get_weather(city: str) -> str:
    """Return the current weather for a city."""
    return f"Sunny in {city}"


llm_with_tools = llm.bind_tools([get_weather])
```

### Structured output

```python
from pydantic import BaseModel


class Sentiment(BaseModel):
    label: str
    score: float


result = await llm.with_structured_output(Sentiment).ainvoke([{"role": "user", "content": "The product is great!"}])
# result is a validated Sentiment instance
print(result.label, result.score)
```

### Inside a LangGraph agent

```python
from typing import Annotated, TypedDict
from langchain_core.messages import HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode


class State(TypedDict):
    messages: Annotated[list, add_messages]


llm = AzureOpenAILangChainAdapter(client=AsyncAzureOpenAIClient(), deployment="gpt-4.1")
llm_with_tools = llm.bind_tools([get_weather])


async def llm_node(state: State):
    return {"messages": [await llm_with_tools.ainvoke(state["messages"])]}


def route(state: State):
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END


graph = StateGraph(State)
graph.add_node("llm", llm_node)
graph.add_node("tools", ToolNode([get_weather]))
graph.set_entry_point("llm")
graph.add_conditional_edges("llm", route)
graph.add_edge("tools", "llm")

result = await graph.compile().ainvoke({"messages": [HumanMessage("Weather in Warsaw?")]})
print(result["messages"][-1].content)
```

## Development

```bash
# Install dependencies
uv sync

# Run tests
uv run pytest

# Lint and format
uv run task precommits
```

## License

MIT

## Contributing

Issues and pull requests are welcome.
