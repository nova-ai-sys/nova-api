"""Reading text out of LangChain messages, in one place.

A reasoning model, Anthropic, or an MCP tool call sets ``content`` to a list
of typed blocks (``thinking``, ``tool_use``, ``text``) rather than a string.
Stringifying that list leaks a Python repr into chat titles, the streamed
answer and the memory extractor; slicing or ``.strip()``-ing it raises. Every
place that wants the words a person would read goes through here.
"""

from __future__ import annotations

from typing import Iterable

from langchain_core.messages import AIMessage, BaseMessage


def content_to_text(content: object) -> str:
    """Only the ``text`` blocks of a message's ``content``, as one string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type", "text") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts).strip()
    return "" if content is None else str(content)


def last_ai_text(messages: Iterable[BaseMessage]) -> str:
    """The text of the last AI message that has any.

    An AI message holding only a tool call has no text and is skipped, so the
    answer is the reply the user saw, not the step before it.
    """
    for msg in reversed(list(messages)):
        if isinstance(msg, AIMessage):
            text = content_to_text(msg.content)
            if text:
                return text
    return ""
