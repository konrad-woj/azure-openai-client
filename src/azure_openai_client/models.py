from typing import TypedDict


class _ChatRequestRequired(TypedDict):
    deployment: str
    messages: list[dict[str, str]]


class ChatRequest(_ChatRequestRequired, total=False):
    """Batch chat request. Required keys: deployment, messages. Additional keys forwarded to OpenAI."""


class ParseRequest(_ChatRequestRequired, total=False):
    """Batch parse request. Required keys: deployment, messages. Additional keys forwarded to OpenAI.

    All items in a batch_parse() call must share the same response_format schema.
    """
