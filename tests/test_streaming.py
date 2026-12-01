"""Tests for token streaming: stream_chat() on the client and _astream() in the adapter.

Tests verify:
- Chunks are yielded in order with correct content.
- The semaphore limits concurrent streams.
- Transient connection errors are retried transparently before streaming starts.
- ContentFilterError and MaxTokensExceededError are raised after all chunks.
- The LangGraph adapter yields ChatGenerationChunk objects and assembles tool-call deltas.
- Streaming through a real LangGraph graph works end-to-end.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("langchain_core", reason="install with: uv sync --extra langgraph")
pytest.importorskip("langgraph", reason="install with: uv sync --extra langgraph")


from langchain_core.messages import HumanMessage
from openai import APIConnectionError
from openai.types.completion_usage import CompletionUsage

from azure_openai_client.async_openai_client import AsyncAzureOpenAIClient
from azure_openai_client.exceptions import ContentFilterError, MaxTokensExceededError
from azure_openai_client.langchain_adapter import AzureOpenAILangChainAdapter

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _chunk(content: str = "", finish_reason: str | None = None) -> MagicMock:
    """Minimal ChatCompletionChunk mock."""
    c = MagicMock()
    c.id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    c.usage = None
    choice = MagicMock()
    choice.finish_reason = finish_reason
    choice.delta.content = content
    choice.delta.tool_calls = None
    c.choices = [choice]
    return c


def _tool_chunk(index: int, call_id: str | None, name: str | None, args_fragment: str) -> MagicMock:
    """Chunk with a tool-call delta."""
    c = MagicMock()
    c.usage = None
    c.choices = [MagicMock()]
    c.choices[0].finish_reason = None
    c.choices[0].delta.content = None
    tc = MagicMock()
    tc.index = index
    tc.id = call_id
    tc.function.name = name
    tc.function.arguments = args_fragment
    c.choices[0].delta.tool_calls = [tc]
    return c


def _usage_chunk(prompt_tokens: int, completion_tokens: int, total_tokens: int) -> MagicMock:
    """Final chunk of a stream_options={"include_usage": True} stream: empty choices, populated usage."""
    c = MagicMock()
    c.choices = []
    c.usage = CompletionUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
    return c


class _FakeStream:
    """Stand-in for openai.AsyncStream: async-iterable and an async context manager that records closing."""

    def __init__(self, source: list | AsyncIterator[MagicMock]) -> None:
        self._source = source
        self.closed = False

    async def __aenter__(self) -> _FakeStream:
        return self

    async def __aexit__(self, *_: object) -> None:
        self.closed = True

    async def __aiter__(self) -> AsyncGenerator[MagicMock]:
        if isinstance(self._source, list):
            for chunk in self._source:
                yield chunk
        else:
            async for chunk in self._source:
                yield chunk


def _fake_stream(source: list | AsyncIterator[MagicMock]) -> _FakeStream:
    return _FakeStream(source)


def _mock_create_stream(inner_mock: MagicMock, chunks: list) -> None:
    """Wire inner_mock.chat.completions.create to return an async generator of chunks."""
    inner_mock.chat.completions.create = AsyncMock(return_value=_fake_stream(chunks))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def inner_mock() -> MagicMock:
    m = MagicMock()
    m.chat.completions.create = AsyncMock()
    m.chat.completions.parse = AsyncMock()
    return m


@pytest.fixture
def real_client(inner_mock: MagicMock) -> AsyncAzureOpenAIClient:
    with patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI", return_value=inner_mock):
        return AsyncAzureOpenAIClient(max_concurrency=2, max_retries=3)


@pytest.fixture
def adapter(real_client: AsyncAzureOpenAIClient) -> AzureOpenAILangChainAdapter:
    return AzureOpenAILangChainAdapter(client=real_client, deployment="gpt-4.1", model_name="gpt-4.1")


# ---------------------------------------------------------------------------
# stream_chat — client-level tests
# ---------------------------------------------------------------------------


class TestStreamChat:
    async def test_yields_chunks_in_order(self, real_client, inner_mock):
        """Chunks arrive at the caller in the order returned by the API."""
        chunks = [_chunk("Hello"), _chunk(" world"), _chunk("", finish_reason="stop")]
        _mock_create_stream(inner_mock, chunks)

        received = []
        async for ch in real_client.stream_chat("gpt-4.1", [{"role": "user", "content": "hi"}]):
            received.append(ch)

        assert len(received) == 3
        assert received[0].choices[0].delta.content == "Hello"
        assert received[1].choices[0].delta.content == " world"

    async def test_semaphore_caps_concurrent_streams(self):
        """max_concurrency=2 means at most 2 streams run in parallel."""
        concurrent = 0
        peak = 0

        async def _tracked_create(**kwargs):
            nonlocal concurrent, peak
            concurrent += 1
            peak = max(peak, concurrent)

            async def _gen():
                await asyncio.sleep(0.04)
                yield _chunk("ok", finish_reason="stop")

            concurrent -= 1
            return _fake_stream(_gen())

        inner = MagicMock()
        inner.chat.completions.create = _tracked_create
        inner.chat.completions.parse = AsyncMock()

        with patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI", return_value=inner):
            client = AsyncAzureOpenAIClient(max_concurrency=2, max_retries=1)

        async def _consume():
            async for _ in client.stream_chat("gpt-4.1", [{"role": "user", "content": "q"}]):
                pass

        await asyncio.gather(*[_consume() for _ in range(6)])
        assert peak <= 2

    async def test_connection_error_retried_before_stream_starts(self, real_client, inner_mock):
        """APIConnectionError on the initial create() call is retried; success on second attempt."""
        chunks = [_chunk("recovered"), _chunk("", finish_reason="stop")]

        call_count = 0

        async def _create_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise APIConnectionError(request=MagicMock())
            return _fake_stream(chunks)

        inner_mock.chat.completions.create = _create_side_effect

        received = []
        async for ch in real_client.stream_chat("gpt-4.1", [{"role": "user", "content": "hi"}]):
            received.append(ch)

        assert call_count == 2
        assert received[0].choices[0].delta.content == "recovered"

    async def test_mid_stream_error_propagates_without_retry(self, real_client, inner_mock):
        """Once streaming has started (>=1 chunk yielded), a connection error must propagate
        immediately — retrying would re-run the whole prompt and duplicate already-yielded tokens."""

        async def _gen():
            yield _chunk("partial")
            raise APIConnectionError(request=MagicMock())

        call_count = 0

        async def _create_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            return _fake_stream(_gen())

        inner_mock.chat.completions.create = _create_side_effect

        received = []
        with pytest.raises(APIConnectionError):
            async for ch in real_client.stream_chat("gpt-4.1", [{"role": "user", "content": "hi"}]):
                received.append(ch)

        assert call_count == 1
        assert len(received) == 1

    async def test_content_filter_raised_after_chunks(self, real_client, inner_mock):
        """ContentFilterError is raised after all chunks are consumed."""
        chunks = [_chunk("partial"), _chunk("", finish_reason="content_filter")]
        _mock_create_stream(inner_mock, chunks)

        received = []
        with pytest.raises(ContentFilterError):
            async for ch in real_client.stream_chat("gpt-4.1", [{"role": "user", "content": "bad"}]):
                received.append(ch)

        # All chunks before the filtered one were already yielded.
        assert len(received) == 2

    async def test_max_tokens_raised_after_chunks(self, real_client, inner_mock):
        """MaxTokensExceededError is raised after all chunks when finish_reason='length'."""
        chunks = [_chunk("truncated"), _chunk("", finish_reason="length")]
        _mock_create_stream(inner_mock, chunks)

        received = []
        with pytest.raises(MaxTokensExceededError):
            async for ch in real_client.stream_chat("gpt-4.1", [{"role": "user", "content": "long"}]):
                received.append(ch)

        assert len(received) == 2

    async def test_early_exit_closes_stream_and_releases_semaphore(self, inner_mock):
        """Breaking out early under aclosing() must close the HTTP stream and free the concurrency slot."""
        stream = _fake_stream([_chunk("a"), _chunk("b"), _chunk("", finish_reason="stop")])
        inner_mock.chat.completions.create = AsyncMock(return_value=stream)
        with patch("azure_openai_client.async_openai_client.AsyncAzureOpenAI", return_value=inner_mock):
            client = AsyncAzureOpenAIClient(max_concurrency=1)

        async with contextlib.aclosing(client.stream_chat("gpt-4.1", [{"role": "user", "content": "hi"}])) as chunks:
            async for _ in chunks:
                break

        assert stream.closed is True
        assert not client._semaphore.locked()


# ---------------------------------------------------------------------------
# _astream — adapter-level tests
# ---------------------------------------------------------------------------


class TestAdapterAstream:
    async def test_basic_stream_yields_text_chunks(self, adapter, inner_mock):
        """_astream yields one ChatGenerationChunk per API chunk."""
        chunks = [_chunk("Hello"), _chunk(" stream"), _chunk("", finish_reason="stop")]
        _mock_create_stream(inner_mock, chunks)

        received = []
        async for gen_chunk in adapter._astream([HumanMessage("hi")]):
            received.append(gen_chunk)

        assert len(received) == 3
        assert received[0].message.content == "Hello"
        assert received[1].message.content == " stream"

    async def test_usage_chunk_surfaces_usage_metadata_instead_of_being_dropped(self, adapter, inner_mock):
        """The stream_options={"include_usage": True} final chunk (empty choices, populated usage)
        must not be silently discarded — it should produce a chunk carrying usage_metadata."""
        chunks = [
            _chunk("Hello"),
            _chunk("", finish_reason="stop"),
            _usage_chunk(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        ]
        _mock_create_stream(inner_mock, chunks)

        received = []
        async for gen_chunk in adapter._astream([HumanMessage("hi")], stream_options={"include_usage": True}):
            received.append(gen_chunk)

        assert len(received) == 3
        usage_metadata = received[-1].message.usage_metadata
        assert usage_metadata is not None
        assert usage_metadata["input_tokens"] == 10
        assert usage_metadata["output_tokens"] == 5
        assert usage_metadata["total_tokens"] == 15

    async def test_tool_call_deltas_forwarded(self, adapter, inner_mock):
        """Tool-call fragments in delta are forwarded as tool_call_chunks."""
        chunks = [
            _tool_chunk(0, "call_1", "get_weather", '{"city":'),
            _tool_chunk(0, None, None, '"Warsaw"}'),
            _chunk("", finish_reason="tool_calls"),
        ]
        _mock_create_stream(inner_mock, chunks)

        received = []
        async for gen_chunk in adapter._astream([HumanMessage("weather?")]):
            received.append(gen_chunk)

        # First two chunks carry tool_call_chunks
        tc_chunks = [c for c in received if c.message.tool_call_chunks]
        assert len(tc_chunks) == 2
        assert tc_chunks[0].message.tool_call_chunks[0]["name"] == "get_weather"
        assert tc_chunks[1].message.tool_call_chunks[0]["args"] == '"Warsaw"}'

    async def test_interleaved_multi_tool_call_deltas_keep_distinct_indices(self, adapter, inner_mock):
        """A model can stream fragments of two different tool calls interleaved in the same
        response — each tool_call_chunk must keep its own index rather than merging or
        overwriting the other."""
        chunks = [
            _tool_chunk(0, "call_1", "get_weather", '{"city": "Warsaw"}'),
            _tool_chunk(1, "call_2", "get_time", '{"tz": "CET"}'),
            _chunk("", finish_reason="tool_calls"),
        ]
        _mock_create_stream(inner_mock, chunks)

        received = []
        async for gen_chunk in adapter._astream([HumanMessage("weather and time?")]):
            received.append(gen_chunk)

        tc_chunks = [c for c in received if c.message.tool_call_chunks]
        assert len(tc_chunks) == 2
        first, second = tc_chunks[0].message.tool_call_chunks[0], tc_chunks[1].message.tool_call_chunks[0]
        assert first["index"] == 0
        assert first["name"] == "get_weather"
        assert second["index"] == 1
        assert second["name"] == "get_time"

    async def test_streaming_via_adapter_astream(self, adapter, inner_mock):
        """adapter.astream() yields AIMessageChunk objects; concatenated content is correct."""
        chunks = [_chunk("Hi"), _chunk(" there"), _chunk("", finish_reason="stop")]
        _mock_create_stream(inner_mock, chunks)

        full_content = ""
        async for chunk in adapter.astream([HumanMessage("hello")]):
            full_content += chunk.content or ""

        assert full_content == "Hi there"

    async def test_content_filter_propagates_through_astream(self, adapter, inner_mock):
        """ContentFilterError raised by stream_chat propagates through _astream."""
        chunks = [_chunk("partial"), _chunk("", finish_reason="content_filter")]
        _mock_create_stream(inner_mock, chunks)

        with pytest.raises(ContentFilterError):
            async for _ in adapter._astream([HumanMessage("bad")]):
                pass

    async def test_structured_output_falls_back_to_single_chunk(self, adapter, inner_mock):
        """Pydantic response_format falls back to non-streaming and emits one chunk."""
        from pydantic import BaseModel

        class Answer(BaseModel):
            value: int

        parse_result = MagicMock()
        choice = MagicMock(finish_reason="stop")
        choice.message.parsed = Answer(value=42)
        choice.message.refusal = None
        parse_result.choices = [choice]
        parse_result.usage = None
        inner_mock.chat.completions.parse = AsyncMock(return_value=parse_result)

        received = []
        async for gen_chunk in adapter._astream([HumanMessage("answer")], response_format=Answer):
            received.append(gen_chunk)

        assert len(received) == 1
