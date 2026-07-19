# Async AzureOpenAI wrapper with extensive error handling for production use

A production-grade async client for Azure OpenAI with automatic retries, concurrency control, and structured output support.

## Features

- **Automatic retries** with exponential backoff and jitter for transient failures
- **Concurrency control** via semaphore to respect Azure quotas
- **Structured output** — parse responses directly into Pydantic models
- **Max tokens recovery** — retries with temperature increment when responses are truncated
- **Batch execution** — concurrent requests with per-item exception capture
- **Embeddings** — generate embedding vectors

## Installation

```bash
pip install azure-openai-client
```

For LangGraph / LangChain support:

```bash
pip install "azure-openai-client[langgraph]"
```

Requires Python >=3.13.

## Configuration

Set the following environment variables before using the client:

| Variable                     | Description                              | Required |
|-------------------------------|------------------------------------------|----------|
| `AZURE_OPENAI_ENDPOINT`      | Azure OpenAI endpoint URL                | Yes      |
| `AZURE_OPENAI_API_KEY`      | Azure OpenAI API key                     | Yes      |
| `AZURE_OPENAI_API_VERSION`  | API version (e.g. `2025-01-01-preview`)  | Yes      |
| `DOMAIN_SYSTEM_PROMPT`       | System prompt prepended to every request | No       |

Deprecated fallbacks (used when the variables above are unset): `AZURE_ENDPOINT`, `OPENAI_API_KEY`, `OPENAI_API_VERSION`.

## Usage

### Single chat completion

```python
from azure_openai_client import AsyncAzureOpenAIClient

client = AsyncAzureOpenAIClient()
result = await client.chat(
    deployment="gpt-4.1",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(result.choices[0].message.content)
```

### Structured output (Pydantic model)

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
```

### Batch chat completions

```python
from azure_openai_client import AsyncAzureOpenAIClient

client = AsyncAzureOpenAIClient()
requests = [
    {"deployment": "gpt-4o-mini", "messages": [{"role": "user", "content": f"Question {i}"}]}
    for i in range(10)
]

results = await client.batch(requests)
# Exceptions are captured in-place; order is preserved
for r in results:
    if isinstance(r, BaseException):
        print(f"Failed: {r}")
    else:
        print(r.choices[0].message.content)
```

### Batch structured output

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
```

### Embeddings

```python
from azure_openai_client import AsyncAzureOpenAIClient

client = AsyncAzureOpenAIClient()
vector = await client.embed(text="some text", deployment="text-embedding-3-large")
```

### Context manager (recommended for services)

```python
from azure_openai_client import AsyncAzureOpenAIClient

async with AsyncAzureOpenAIClient() as client:
    result = await client.chat(deployment="gpt-4o", messages=[...])
```

## Client configuration

```python
from azure_openai_client import AsyncAzureOpenAIClient

client = AsyncAzureOpenAIClient(
    max_concurrency=50,        # max concurrent requests (default: 50)
    timeout=300.0,             # request timeout in seconds (default: 300)
    max_retries=6,             # max retry attempts (default: 6)
    retry_base_delay=1.0,      # base delay for exponential backoff (default: 1.0)
    retry_jitter=0.1,          # random jitter added to delay (default: 0.1)
    max_tokens_retries=2,      # retries when response is truncated (default: 2)
    temperature_increment=0.1, # temperature bump per truncation retry (default: 0.1)
    max_temperature=1.2,       # temperature ceiling (default: 1.2)
    domain_system_prompt=None, # override DOMAIN_SYSTEM_PROMPT env var (default: None)
)
```

## Error handling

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

### Retry behaviour

| Error type              | Retried                             |
|-------------------------|-------------------------------------|
| `AuthenticationError`   | No                                  |
| `BadRequestError` (4xx) | No (unless auto-fixable params)     |
| `CancelledError`        | No                                  |
| `APIConnectionError`    | Yes                                 |
| `APITimeoutError`       | Yes                                 |
| `RateLimitError`        | Yes (respects `Retry-After` header) |
| `APIStatusError` 5xx    | Yes                                 |
| Malformed HTML response | Yes                                 |

> **Note:** Some newer models (e.g. GPT-5-mini) reject `max_tokens` or explicit `temperature` values. The client detects these errors and automatically retries with the corrected parameters without consuming a retry slot.

## LangGraph adapter

`AzureOpenAILangChainAdapter` wraps the client as a LangChain `BaseChatModel`, making it a drop-in replacement for `AzureChatOpenAI` in any LangGraph agent. All custom behaviour — retries, semaphore, content-filter extraction, max-tokens recovery — runs transparently inside the adapter.

### Basic usage

```python
from azure_openai_client import AsyncAzureOpenAIClient, AzureOpenAILangChainAdapter

llm = AzureOpenAILangChainAdapter(
    client=AsyncAzureOpenAIClient.get_instance(),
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

result = await llm.with_structured_output(Sentiment).ainvoke([
    {"role": "user", "content": "The product is great!"}
])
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

llm = AzureOpenAILangChainAdapter(client=AsyncAzureOpenAIClient.get_instance(), deployment="gpt-4.1")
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
pytest

# Lint and format
uv run task precommits
```

## License

MIT