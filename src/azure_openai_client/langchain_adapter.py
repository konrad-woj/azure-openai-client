"""LangChain BaseChatModel adapter for AsyncAzureOpenAIClient.

Wraps the custom client so it can be used directly in LangGraph agents while
preserving all custom behaviour: per-event-loop semaphore, 429 Retry-After
handling, Azure HTML-200 malformed response retry, max-tokens temperature
retry, Azure nested content-filter extraction, and parameter fixup.

Usage:
    from azure_openai_client import AsyncAzureOpenAIClient, AzureOpenAILangChainAdapter

    llm = AzureOpenAILangChainAdapter(
        client=AsyncAzureOpenAIClient(),
        deployment="gpt-4.1",
        model_name="gpt-4.1",
    )

    # Drop-in replacement for AzureChatOpenAI in any LangGraph graph.
    # Tools:
    llm_with_tools = llm.bind_tools([my_tool])

    # Structured output via parse():
    llm_structured = llm.with_structured_output(MyPydanticModel)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any, cast

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ChatMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.ai import InputTokenDetails, OutputTokenDetails, UsageMetadata
from langchain_core.messages.tool import ToolCallChunk
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_core.utils.function_calling import convert_to_openai_tool
from openai.types.chat import ChatCompletion
from openai.types.completion_usage import CompletionUsage
from pydantic import BaseModel as PydanticBaseModel
from pydantic import ConfigDict, Field


def _lc_messages_to_openai(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Convert LangChain messages to the OpenAI wire format.

    Handles all role types including ToolMessage (tool_call_id) and AIMessage
    with tool_calls — both are required for agent loops to work correctly.
    Content may be a plain string or a list of content-part dicts (multimodal);
    both are passed through unchanged since the OpenAI API accepts either form.
    """
    result: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, SystemMessage):
            result.append({"role": "system", "content": message.content})
        elif isinstance(message, HumanMessage):
            result.append({"role": "user", "content": message.content})
        elif isinstance(message, AIMessage):
            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": message.content if message.content is not None else "",
            }
            if message.tool_calls:
                # OpenAI requires content=null when tool_calls are present.
                assistant_message["content"] = None
                assistant_message["tool_calls"] = [
                    {
                        "id": tool_call["id"],
                        "type": "function",
                        "function": {
                            "name": tool_call["name"],
                            "arguments": json.dumps(tool_call["args"]),
                        },
                    }
                    for tool_call in message.tool_calls
                ]
            result.append(assistant_message)
        elif isinstance(message, ToolMessage):
            # OpenAI requires string content; coerce structured tool output (list/dict) and None.
            if isinstance(message.content, (list, dict)):
                content = json.dumps(message.content)
            else:
                content = message.content or ""
            result.append({"role": "tool", "tool_call_id": message.tool_call_id, "content": content})
        elif isinstance(message, ChatMessage):
            result.append({"role": message.role, "content": message.content})
        else:
            raise ValueError(f"Unsupported LangChain message type: {type(message).__name__!r}")
    return result


def _usage_to_metadata(usage: CompletionUsage | None) -> UsageMetadata | None:
    """Convert an OpenAI CompletionUsage into LangChain's UsageMetadata, including cache and reasoning breakdown."""
    if usage is None:
        return None

    metadata = UsageMetadata(
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
    )

    prompt_details = usage.prompt_tokens_details
    cached_tokens = prompt_details.cached_tokens if prompt_details else None
    if cached_tokens is not None:
        metadata["input_token_details"] = InputTokenDetails(cache_read=cached_tokens)

    completion_details = usage.completion_tokens_details
    reasoning_tokens = completion_details.reasoning_tokens if completion_details else None
    if reasoning_tokens is not None:
        metadata["output_token_details"] = OutputTokenDetails(reasoning=reasoning_tokens)

    return metadata


def _openai_response_to_chat_result(response: ChatCompletion) -> ChatResult:
    """Convert an OpenAI ChatCompletion to a LangChain ChatResult.

    Populates tool_calls, usage_metadata, and response_metadata so that
    LangGraph's ToolNode, LangSmith tracing, and token-cost callbacks all work.
    """
    choice = response.choices[0]
    response_message = choice.message

    tool_calls: list[dict[str, Any]] = []
    invalid_tool_calls: list[dict[str, Any]] = []
    for tool_call in response_message.tool_calls or []:
        if tool_call.type != "function":
            continue
        try:
            tool_calls.append(
                {
                    "id": tool_call.id,
                    "name": tool_call.function.name,
                    "args": json.loads(tool_call.function.arguments),
                    "type": "tool_call",
                }
            )
        except json.JSONDecodeError as exc:
            # Malformed arguments — surface via invalid_tool_calls so the
            # graph can handle them rather than crashing silently.
            invalid_tool_calls.append(
                {
                    "id": tool_call.id,
                    "name": tool_call.function.name,
                    "args": tool_call.function.arguments,
                    "error": str(exc),
                    "type": "invalid_tool_call",
                }
            )

    usage_metadata = _usage_to_metadata(response.usage)

    ai_message = AIMessage(
        id=response.id,
        content=response_message.content or "",
        tool_calls=tool_calls,
        invalid_tool_calls=invalid_tool_calls,
        usage_metadata=usage_metadata,
        response_metadata={
            "finish_reason": choice.finish_reason,
            "model": response.model,
            "id": response.id,
        },
    )
    return ChatResult(generations=[ChatGeneration(message=ai_message)])


class AzureOpenAILangChainAdapter(BaseChatModel):
    """LangChain BaseChatModel that delegates to AsyncAzureOpenAIClient.

    All custom error handling, retry logic, and the per-event-loop semaphore
    live inside the wrapped client and are invoked transparently.  This class
    is purely a translation layer between the LangChain message/result API and
    the client's chat() / parse() methods.

    Args:
        client: AsyncAzureOpenAIClient instance.
        deployment: Azure OpenAI deployment name used for every call.
        model_name: Human-readable model name surfaced in LangSmith traces.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # excluded=True prevents Pydantic from trying to serialize the client.
    client: Any = Field(exclude=True)
    deployment: str
    model_name: str = ""

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Sync entry point required by BaseChatModel.

        Creates a fresh event loop via asyncio.run().  In practice LangGraph
        always takes the async path (ainvoke → _agenerate), so this is mainly
        for direct synchronous callers such as unit tests.
        """
        return asyncio.run(self._agenerate(messages, stop=stop, **kwargs))

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        openai_messages = _lc_messages_to_openai(messages)

        if stop:
            kwargs["stop"] = stop

        # Pop response_format before inspecting so it is never forwarded
        # accidentally if we decide to route to parse().
        response_format = kwargs.pop("response_format", None)
        # include_usage is always True for this internal call — drop any caller-bound value
        # (e.g. via .bind(include_usage=...)) so it can't collide with the explicit kwarg below.
        kwargs.pop("include_usage", None)

        if isinstance(response_format, type) and issubclass(response_format, PydanticBaseModel):
            # Delegate to parse() which adds structured-output-specific error
            # handling (MaxTokensExceededError, ModelRefusalError, etc.).
            parsed, usage = await self.client.parse(
                self.deployment, openai_messages, response_format, include_usage=True, **kwargs
            )
            # Store the parsed instance in additional_kwargs so the output
            # parser in with_structured_output() can extract it.
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            additional_kwargs={"parsed": parsed},
                            usage_metadata=_usage_to_metadata(usage),
                        )
                    )
                ]
            )

        if response_format is not None:
            # Dict response_format (e.g. {"type": "json_object"}) — pass through.
            kwargs["response_format"] = response_format

        response = await self.client.chat(self.deployment, openai_messages, **kwargs)
        return _openai_response_to_chat_result(response)

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        """Stream tokens from the model, one chunk at a time.

        Structured output (Pydantic ``response_format``) does not support
        streaming; that path falls back to a single non-streaming call and
        yields one chunk containing the full content.

        Tool call deltas are forwarded as ``tool_call_chunks`` so LangGraph's
        ``ToolNode`` can assemble them into ``AIMessage.tool_calls``.
        """
        openai_messages = _lc_messages_to_openai(messages)
        if stop:
            kwargs["stop"] = stop

        response_format = kwargs.pop("response_format", None)

        if isinstance(response_format, type) and issubclass(response_format, PydanticBaseModel):
            # parse() does not support streaming; emit the full response as one chunk.
            result = await self._agenerate(
                messages, stop=stop, run_manager=run_manager, response_format=response_format, **kwargs
            )
            structured_message = cast(AIMessage, result.generations[0].message)
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=structured_message.content or "",
                    additional_kwargs=structured_message.additional_kwargs,
                    usage_metadata=structured_message.usage_metadata,
                )
            )
            return

        if response_format is not None:
            kwargs["response_format"] = response_format

        # aclosing releases the client's semaphore slot promptly if LangChain stops consuming early.
        async with contextlib.aclosing(
            self.client.stream_chat(self.deployment, openai_messages, **kwargs)
        ) as completion_chunks:
            async for completion_chunk in completion_chunks:
                # The final chunk of a stream_options={"include_usage": True} stream carries usage
                # with an empty choices list — surface it instead of dropping it on the floor.
                usage_metadata = _usage_to_metadata(completion_chunk.usage) if completion_chunk.usage else None
                if not completion_chunk.choices and usage_metadata is None:
                    continue

                delta = completion_chunk.choices[0].delta if completion_chunk.choices else None
                content = (delta.content or "") if delta else ""

                tool_call_chunks: list[ToolCallChunk] = []
                for tool_call_delta in (delta.tool_calls if delta else None) or []:
                    function_delta = tool_call_delta.function
                    tool_call_chunks.append(
                        {
                            "index": tool_call_delta.index,
                            "id": getattr(tool_call_delta, "id", None),
                            "name": getattr(function_delta, "name", None) if function_delta else None,
                            "args": (getattr(function_delta, "arguments", "") or "") if function_delta else "",
                            "type": "tool_call_chunk",
                        }
                    )

                generation_chunk = ChatGenerationChunk(
                    message=AIMessageChunk(
                        content=content, tool_call_chunks=tool_call_chunks, usage_metadata=usage_metadata
                    )
                )
                if run_manager:
                    await run_manager.on_llm_new_token(content, chunk=generation_chunk)
                yield generation_chunk

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Bind tools and return a new runnable with them pre-attached.

        tool_choice accepts OpenAI values ("auto", "none", "required"), a tool
        name string (converted to {"type": "function", "function": {"name": ...}}),
        or a raw OpenAI tool-choice dict.
        """
        openai_tools = [convert_to_openai_tool(tool) for tool in tools]
        bound: dict[str, Any] = {"tools": openai_tools}
        if tool_choice is not None:
            bound["tool_choice"] = _normalise_tool_choice(tool_choice)
        return self.bind(**bound, **kwargs)

    def with_structured_output(
        self,
        schema: type[PydanticBaseModel] | dict[str, Any],
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Return a runnable that yields a parsed instance of schema.

        For Pydantic models the call is routed through client.parse(), which
        means MaxTokensExceededError, ModelRefusalError, and ContentFilterError
        are raised with full detail rather than being swallowed.

        For dict schemas, the dict is forwarded as the OpenAI ``response_format``
        parameter unchanged (e.g. ``{"type": "json_object"}`` or
        ``{"type": "json_schema", "json_schema": {...}}``) and the content is parsed
        with JsonOutputParser. Callers must pass a valid OpenAI response_format dict.

        Args:
            schema: Pydantic model class or an OpenAI response_format dict.
            include_raw: When True, returns {"raw": AIMessage, "parsed": T}.
        """
        llm = self.bind(response_format=schema)
        if isinstance(schema, type) and issubclass(schema, PydanticBaseModel):
            # _agenerate stores the parsed instance in additional_kwargs["parsed"].
            output_parser = RunnableLambda(lambda message: cast(AIMessage, message).additional_kwargs["parsed"])
        else:
            output_parser = JsonOutputParser()

        if include_raw:
            # Run llm once; fan out to raw (passthrough) and parsed (output_parser).
            return llm | RunnableParallel(raw=RunnablePassthrough(), parsed=output_parser)

        return llm | output_parser

    @property
    def _llm_type(self) -> str:
        return "azure-openai-custom"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"deployment": self.deployment, "model_name": self.model_name}


def _normalise_tool_choice(tool_choice: str | dict[str, Any]) -> str | dict[str, Any]:
    """Map LangChain tool_choice conventions to OpenAI's format."""
    if isinstance(tool_choice, dict):
        return tool_choice
    # LangChain uses "any" as an alias for OpenAI's "required".
    if tool_choice == "any":
        return "required"
    # A bare tool name means "force exactly this tool".
    if tool_choice not in ("auto", "none", "required"):
        return {"type": "function", "function": {"name": tool_choice}}
    return tool_choice
