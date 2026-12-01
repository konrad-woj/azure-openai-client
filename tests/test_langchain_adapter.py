"""Integration tests for AzureOpenAILangChainAdapter inside LangGraph.

Every test exercises a scenario a LangGraph agent would encounter and
confirms either the right result or the right exception emerges — including
the custom error types (ContentFilterError, MaxTokensExceededError,
ModelRefusalError) and retry/concurrency behaviours that AsyncAzureOpenAIClient
provides but native LangChain clients do not.

Run with:  uv sync --extra langgraph && pytest tests/test_langchain_adapter.py
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Annotated, TypedDict
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("langchain_core", reason="install with: uv sync --extra langgraph")
pytest.importorskip("langgraph", reason="install with: uv sync --extra langgraph")

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from openai import APIConnectionError, BadRequestError
from openai.types.completion_usage import CompletionTokensDetails, CompletionUsage, PromptTokensDetails
from pydantic import BaseModel

from azure_openai_client.async_openai_client import AsyncAzureOpenAIClient
from azure_openai_client.exceptions import (
    ContentFilterError,
    MaxTokensExceededError,
    ModelRefusalError,
)
from azure_openai_client.langchain_adapter import AzureOpenAILangChainAdapter, _usage_to_metadata

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class State(TypedDict):
    messages: Annotated[list, add_messages]


def _make_completion(
    content: str | None = "hello",
    tool_calls: list | None = None,
    finish_reason: str = "stop",
) -> MagicMock:
    """Minimal ChatCompletion-like mock that satisfies _validated_call and _log_usage."""
    completion = MagicMock()
    completion.id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    completion.model = "gpt-4.1"
    choice = MagicMock()
    choice.finish_reason = finish_reason
    choice.message.content = content
    choice.message.tool_calls = tool_calls
    completion.choices = [choice]
    completion.usage.prompt_tokens = 10
    completion.usage.completion_tokens = 5
    completion.usage.total_tokens = 15
    return completion


def _make_parse_result(
    finish_reason: str = "stop", parsed=None, refusal: str | None = None, usage: MagicMock | None = None
) -> MagicMock:
    result = MagicMock()
    choice = MagicMock(finish_reason=finish_reason)
    choice.message.parsed = parsed
    choice.message.refusal = refusal
    result.choices = [choice]
    result.usage = usage
    return result


def _make_api_tool_call(call_id: str = "call_1", name: str = "add", arguments: str = '{"a": 1, "b": 2}') -> MagicMock:
    tc = MagicMock()
    tc.id = call_id
    tc.type = "function"
    tc.function.name = name
    tc.function.arguments = arguments
    return tc


def _make_content_filter_bad_request() -> BadRequestError:
    """BadRequestError using Azure's nested content_filter body format."""
    response = MagicMock()
    response.status_code = 400
    body = {
        "error": {
            "code": "content_filter",
            "innererror": {"content_filter_result": {"hate": {"filtered": True, "severity": "high"}}},
        }
    }
    return BadRequestError(message="content filter", response=response, body=body)


# ---------------------------------------------------------------------------
# Fixtures — uses a real AsyncAzureOpenAIClient so the full error-handling
# pipeline runs; only the inner AsyncAzureOpenAI HTTP layer is mocked.
# ---------------------------------------------------------------------------


@pytest.fixture
def inner_mock() -> MagicMock:
    m = MagicMock()
    m.chat.completions.create = AsyncMock(return_value=_make_completion())
    m.chat.completions.parse = AsyncMock(return_value=_make_parse_result())
    return m


@pytest.fixture
def real_client(inner_mock: MagicMock) -> AsyncAzureOpenAIClient:
    with patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI", return_value=inner_mock):
        return AsyncAzureOpenAIClient(max_concurrency=5, max_retries=3)


@pytest.fixture
def adapter(real_client: AsyncAzureOpenAIClient) -> AzureOpenAILangChainAdapter:
    return AzureOpenAILangChainAdapter(client=real_client, deployment="gpt-4.1", model_name="gpt-4.1")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestUsageToMetadataContract:
    """Exercises _usage_to_metadata with real openai SDK objects instead of MagicMock.

    A MagicMock accepts any attribute name, so it can't catch a future openai SDK version
    renaming or dropping a token-breakdown field the way these real Pydantic instances can.
    """

    def test_fully_populated_usage_maps_every_currently_supported_field(self):
        usage = CompletionUsage(
            prompt_tokens=100,
            completion_tokens=220,
            total_tokens=320,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=80),
            completion_tokens_details=CompletionTokensDetails(reasoning_tokens=200),
        )

        assert _usage_to_metadata(usage) == {
            "input_tokens": 100,
            "output_tokens": 220,
            "total_tokens": 320,
            "input_token_details": {"cache_read": 80},
            "output_token_details": {"reasoning": 200},
        }

    def test_usage_without_details_omits_breakdown_keys(self):
        """Real CompletionUsage responses may omit *_tokens_details entirely; no breakdown key
        should be added in that case."""
        usage = CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)

        assert _usage_to_metadata(usage) == {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
        }

    def test_none_usage_returns_none(self):
        assert _usage_to_metadata(None) is None


class TestAdapterInLangGraph:
    async def test_basic_completion_in_graph(self, adapter, inner_mock):
        """Normal response flows from Azure through the adapter to the graph state."""
        inner_mock.chat.completions.create.return_value = _make_completion("Hello from Azure!")

        async def llm_node(state: State):
            return {"messages": [await adapter.ainvoke(state["messages"])]}

        g = StateGraph(State)
        g.add_node("llm", llm_node)
        g.set_entry_point("llm")
        g.add_edge("llm", END)

        result = await g.compile().ainvoke({"messages": [HumanMessage("hi")]})
        assert result["messages"][-1].content == "Hello from Azure!"

    async def test_tool_calling_agent_loop(self, adapter, inner_mock):
        """AIMessage.tool_calls drives ToolNode routing; second LLM call receives the tool result."""

        @tool
        def add(a: int, b: int) -> int:
            """Add two numbers."""
            return a + b

        inner_mock.chat.completions.create.side_effect = [
            _make_completion(content=None, finish_reason="tool_calls", tool_calls=[_make_api_tool_call()]),
            _make_completion("The answer is 3"),
        ]

        llm = adapter.bind_tools([add])

        async def llm_node(state: State):
            return {"messages": [await llm.ainvoke(state["messages"])]}

        def route(state: State) -> str:
            return "tools" if getattr(state["messages"][-1], "tool_calls", None) else END

        g = StateGraph(State)
        g.add_node("llm", llm_node)
        g.add_node("tools", ToolNode([add]))
        g.set_entry_point("llm")
        g.add_conditional_edges("llm", route)
        g.add_edge("tools", "llm")

        result = await g.compile().ainvoke({"messages": [HumanMessage("What is 1 + 2?")]})

        assert inner_mock.chat.completions.create.call_count == 2
        assert result["messages"][-1].content == "The answer is 3"
        # ToolMessage must appear in history so the second LLM call sees the tool result.
        assert any(isinstance(m, ToolMessage) for m in result["messages"])

    async def test_structured_output_returns_typed_pydantic_instance(self, adapter, inner_mock):
        """with_structured_output routes through client.parse() and returns a typed object."""

        class Sentiment(BaseModel):
            label: str
            score: float

        inner_mock.chat.completions.parse.return_value = _make_parse_result(
            parsed=Sentiment(label="positive", score=0.9)
        )

        result = await adapter.with_structured_output(Sentiment).ainvoke([HumanMessage("Great product!")])

        assert isinstance(result, Sentiment)
        assert result.label == "positive"

    async def test_structured_output_populates_usage_metadata(self, adapter, inner_mock):
        """The AIMessage produced for structured output carries usage_metadata (for cost tracking)."""

        class Sentiment(BaseModel):
            label: str

        parse_result = _make_parse_result(parsed=Sentiment(label="positive"))
        parse_result.usage = MagicMock(prompt_tokens=20, completion_tokens=4, total_tokens=24)
        parse_result.usage.prompt_tokens_details.cached_tokens = 8
        inner_mock.chat.completions.parse.return_value = parse_result

        result = await adapter._agenerate([HumanMessage("Great product!")], response_format=Sentiment)

        ai_message = result.generations[0].message
        assert ai_message.usage_metadata is not None
        assert ai_message.usage_metadata["input_tokens"] == 20
        assert ai_message.usage_metadata["output_tokens"] == 4
        assert ai_message.usage_metadata["total_tokens"] == 24
        assert ai_message.usage_metadata["input_token_details"]["cache_read"] == 8

    async def test_structured_output_populates_reasoning_tokens(self, adapter, inner_mock):
        """usage_metadata must surface completion_tokens_details.reasoning_tokens (e.g. o-series/GPT-5 models)."""

        class Sentiment(BaseModel):
            label: str

        parse_result = _make_parse_result(parsed=Sentiment(label="positive"))
        parse_result.usage = MagicMock(prompt_tokens=100, completion_tokens=220, total_tokens=320)
        parse_result.usage.prompt_tokens_details.cached_tokens = None
        parse_result.usage.completion_tokens_details.reasoning_tokens = 200
        inner_mock.chat.completions.parse.return_value = parse_result

        result = await adapter._agenerate([HumanMessage("Great product!")], response_format=Sentiment)

        ai_message = result.generations[0].message
        assert "input_token_details" not in ai_message.usage_metadata
        assert ai_message.usage_metadata["output_token_details"]["reasoning"] == 200

    async def test_structured_output_usage_metadata_none_when_usage_missing(self, adapter, inner_mock):
        class Sentiment(BaseModel):
            label: str

        parse_result = _make_parse_result(parsed=Sentiment(label="positive"))
        parse_result.usage = None
        inner_mock.chat.completions.parse.return_value = parse_result

        result = await adapter._agenerate([HumanMessage("Great product!")], response_format=Sentiment)

        assert result.generations[0].message.usage_metadata is None

    async def test_structured_output_with_bound_include_usage_kwarg_does_not_raise(self, adapter, inner_mock):
        """A caller-bound 'include_usage' kwarg must not collide with the internal include_usage=True call."""

        class Sentiment(BaseModel):
            label: str

        inner_mock.chat.completions.parse.return_value = _make_parse_result(parsed=Sentiment(label="positive"))

        bound = adapter.bind(include_usage=True)
        result = await bound.with_structured_output(Sentiment).ainvoke([HumanMessage("Great product!")])

        assert isinstance(result, Sentiment)
        assert result.label == "positive"

    async def test_plain_chat_with_bound_include_usage_kwarg_does_not_leak_to_api_call(self, adapter, inner_mock):
        """A caller-bound 'include_usage' kwarg must be stripped before client.chat(), not just before parse() —
        client.chat() forwards **kwargs straight to the Azure API, which rejects an unknown parameter."""
        inner_mock.chat.completions.create.return_value = _make_completion("Hello from Azure!")

        bound = adapter.bind(include_usage=True)
        result = await bound.ainvoke([HumanMessage("hi")])

        assert result.content == "Hello from Azure!"
        assert "include_usage" not in inner_mock.chat.completions.create.call_args.kwargs

    async def test_content_filter_error_propagates_through_graph(self, adapter, inner_mock):
        """Azure's nested content_filter error becomes ContentFilterError with filter results attached."""
        inner_mock.chat.completions.create.side_effect = _make_content_filter_bad_request()

        async def llm_node(state: State):
            return {"messages": [await adapter.ainvoke(state["messages"])]}

        g = StateGraph(State)
        g.add_node("llm", llm_node)
        g.set_entry_point("llm")
        g.add_edge("llm", END)

        with pytest.raises(ContentFilterError) as exc_info:
            await g.compile().ainvoke({"messages": [HumanMessage("bad prompt")]})

        assert exc_info.value.content_filter_results is not None

    async def test_max_tokens_error_propagates_from_chat(self, adapter, inner_mock):
        """finish_reason='length' (no temperature kwarg) raises MaxTokensExceededError after retry loop."""
        inner_mock.chat.completions.create.return_value = _make_completion(finish_reason="length")

        async def llm_node(state: State):
            return {"messages": [await adapter.ainvoke(state["messages"])]}

        g = StateGraph(State)
        g.add_node("llm", llm_node)
        g.set_entry_point("llm")
        g.add_edge("llm", END)

        with pytest.raises(MaxTokensExceededError):
            await g.compile().ainvoke({"messages": [HumanMessage("write a book")]})

    async def test_max_tokens_error_propagates_from_structured_output(self, adapter, inner_mock):
        """parse() with finish_reason='length' becomes MaxTokensExceededError through with_structured_output."""

        class Answer(BaseModel):
            value: int

        inner_mock.chat.completions.parse.return_value = _make_parse_result(finish_reason="length")

        with pytest.raises(MaxTokensExceededError):
            await adapter.with_structured_output(Answer).ainvoke([HumanMessage("write a book")])

    async def test_model_refusal_propagates_from_structured_output(self, adapter, inner_mock):
        """Model refusal in parse() becomes ModelRefusalError with the refusal text attached."""

        class Answer(BaseModel):
            value: int

        inner_mock.chat.completions.parse.return_value = _make_parse_result(refusal="I cannot help with that")

        with pytest.raises(ModelRefusalError) as exc_info:
            await adapter.with_structured_output(Answer).ainvoke([HumanMessage("bad request")])

        assert "I cannot help with that" in str(exc_info.value)

    async def test_transient_error_retried_transparently(self, adapter, inner_mock):
        """APIConnectionError is retried inside the client; the graph sees only the final success."""
        inner_mock.chat.completions.create.side_effect = [
            APIConnectionError(request=MagicMock()),
            _make_completion("recovered after retry"),
        ]

        async def llm_node(state: State):
            return {"messages": [await adapter.ainvoke(state["messages"])]}

        g = StateGraph(State)
        g.add_node("llm", llm_node)
        g.set_entry_point("llm")
        g.add_edge("llm", END)

        result = await g.compile().ainvoke({"messages": [HumanMessage("hi")]})

        assert result["messages"][-1].content == "recovered after retry"
        assert inner_mock.chat.completions.create.call_count == 2

    async def test_semaphore_caps_concurrent_calls_across_parallel_graph_branches(self):
        """Per-event-loop semaphore is respected even when graph branches run concurrently."""
        concurrent = 0
        peak = 0

        async def tracked_create(**kwargs):
            nonlocal concurrent, peak
            concurrent += 1
            peak = max(peak, concurrent)
            await asyncio.sleep(0.05)
            concurrent -= 1
            return _make_completion()

        inner = MagicMock()
        inner.chat.completions.create = tracked_create
        inner.chat.completions.parse = AsyncMock()

        with patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI", return_value=inner):
            client = AsyncAzureOpenAIClient(max_concurrency=2, max_retries=1)

        limited = AzureOpenAILangChainAdapter(client=client, deployment="gpt-4.1", model_name="gpt-4.1")

        await asyncio.gather(*[limited.ainvoke([HumanMessage("q")]) for _ in range(6)])

        assert peak <= 2
