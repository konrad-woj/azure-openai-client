# Async AzureOpenAI wrapper with extensive error handling for production use

A production-grade async client for Azure OpenAI with automatic retries, concurrency control, structured output support, and cost tracking.

## Features

- **Automatic retries** with exponential backoff and jitter for transient failures
- **Concurrency control** via semaphore (supports multi-threaded runtimes like Streamlit)
- **Structured output** — parse responses directly into Pydantic models
- **Max tokens recovery** — retries with temperature increment when responses are truncated
- **Batch execution** — concurrent requests with per-item exception capture
- **Cost estimation** — logs estimated USD cost per request for known models
- **Singleton factory** — shared client instance with `llm()`

## Installation

```bash
pip install azure-openai-client
```

Requires Python >=3.12.

## Configuration

Set the following environment variables before using the client:

| Variable               | Description                              | Required |
|------------------------|------------------------------------------|----------|
| `AZURE_ENDPOINT`       | Azure OpenAI endpoint URL                | Yes      |
| `OPENAI_API_KEY`       | Azure OpenAI API key                     | Yes      |
| `OPENAI_API_VERSION`   | API version (e.g. `2025-01-01-preview`)  | Yes      |
| `DOMAIN_SYSTEM_PROMPT` | System prompt prepended to every request | No       |

## Usage

### Single chat completion

```python
from azure_openai_client import llm

result = await llm().chat(
    deployment="gpt-4.1",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(result.choices[0].message.content)
```

### Structured output (Pydantic model)

```python
from pydantic import BaseModel
from azure_openai_client import llm

class Summary(BaseModel):
    title: str
    bullets: list[str]

result = await llm().parse(
    deployment="gpt-4o",
    messages=[{"role": "user", "content": "Summarize the French Revolution."}],
    response_format=Summary,
)
# result is a validated Summary instance
print(result.title)
```

### Batch chat completions

```python
from azure_openai_client import llm

requests = [
    {"deployment": "gpt-4o-mini", "messages": [{"role": "user", "content": f"Question {i}"}]}
    for i in range(10)
]

results = await llm().batch(requests)
# Exceptions are captured in-place; order is preserved
for r in results:
    if isinstance(r, BaseException):
        print(f"Failed: {r}")
    else:
        print(r.choices[0].message.content)
```

### Batch structured output

```python
from azure_openai_client import llm

results = await llm().batch_parse(
    [{"deployment": "gpt-4.1", "messages": [...]} for _ in range(5)],
    response_format=Summary,
)
```

### Embeddings

```python
vector = await llm().embed(text="some text", deployment="text-embedding-3-large")
```

### Context manager

```python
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
    result = await llm().chat(deployment="gpt-4o", messages=[...])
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
| `BadRequestError` (4xx) | No                                  |
| `CancelledError`        | No                                  |
| `APIConnectionError`    | Yes                                 |
| `APITimeoutError`       | Yes                                 |
| `RateLimitError`        | Yes (respects `Retry-After` header) |
| `APIStatusError` 5xx    | Yes                                 |
| Malformed HTML response | Yes                                 |

## Supported models and pricing

Cost estimation is logged per request for the following models:

| Model          | Input (per 1M tokens) | Output (per 1M tokens) |
|----------------|-----------------------|------------------------|
| `gpt-4o`       | $2.50                 | $10.00                 |
| `gpt-4o-mini`  | $0.15                 | $0.60                  |
| `gpt-4.1`      | $2.00                 | $8.00                  |
| `gpt-4.1-mini` | $0.40                 | $1.60                  |
| `gpt-4.1-nano` | $0.10                 | $0.40                  |
| `o4-mini`      | $1.10                 | $4.40                  |
| `gpt-5`        | $10.00                | $30.00                 |
| `gpt-5-mini`   | $2.00                 | $8.00                  |
| `gpt-5-nano`   | $0.50                 | $2.00                  |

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