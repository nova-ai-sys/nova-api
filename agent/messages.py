"""Reading text out of LangChain messages, in one place.

A reasoning model, Anthropic, or an MCP tool call sets ``content`` to a list
of typed blocks (``thinking``, ``tool_use``, ``text``) rather than a string.
Stringifying that list leaks a Python repr into chat titles, the streamed
answer and the memory extractor; slicing or ``.strip()``-ing it raises. Every
place that wants the words a person would read goes through here.
"""

from __future__ import annotations

import re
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
            text = answer_text(msg.content)
            if text:
                return text
    return ""


# ── Reasoning, kept out of the answer ─────────────────────────────────
#
# A thinking model (qwen3, deepseek-r1, gpt-oss ...) writes its reasoning
# before the answer. Ollama hands it over in one of three shapes, depending on
# the model's template and on whether NOVA asked it to think:
#
# a. separately: ``additional_kwargs["reasoning_content"]`` (``reasoning=True``);
# b. inside the text, between ``<think>`` and ``</think>``;
# c. inside the text with only the closing tag: a template that opens
#    ``<think>`` itself in the prompt (qwen3:4b, a thinking-only model) leaves
#    the model's output starting mid-thought, so ``</think>`` arrives with no
#    opening tag and everything before it is reasoning.
#
# The answer a person reads, every summary, title and JSON parse goes through
# :func:`split_reasoning`; the reasoning itself is kept on the message under
# :data:`REASONING_KEY`, where the chat shows it folded away.

#: Where a message keeps the reasoning that was taken out of its text.
REASONING_KEY = "nova_reasoning"

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def split_reasoning(text: str) -> tuple[str, str]:
    """``(reasoning, answer)`` of a model's text; reasoning is ``""`` if there is none.

    Handles a complete ``<think>…</think>`` block, a leaked ``</think>`` with
    no opening tag (everything before the last one is reasoning) and an
    opening tag that never closed (a reply cut short while still thinking:
    everything after it is reasoning).
    """
    if not text or ("<think>" not in text and "</think>" not in text):
        return "", text
    parts: list[str] = []
    close = text.rfind(THINK_CLOSE)
    leaked = text[:close] if close != -1 and THINK_OPEN not in text[:close] else None
    if leaked is not None:
        parts.append(leaked)
        rest = text[close + len(THINK_CLOSE):]
    else:
        rest = text

    def take(match: re.Match[str]) -> str:
        parts.append(match.group(1))
        return ""

    rest = _THINK_BLOCK.sub(take, rest)
    # Whatever is left of a leaked closing tag, after complete blocks.
    close = rest.rfind(THINK_CLOSE)
    if close != -1:
        parts.append(rest[:close])
        rest = rest[close + len(THINK_CLOSE):]
    opened = rest.find(THINK_OPEN)
    if opened != -1:
        parts.append(rest[opened + len(THINK_OPEN):])
        rest = rest[:opened]
    reasoning = "\n\n".join(p.strip() for p in parts if p.strip())
    return reasoning, rest.strip()


def answer_text(content: object) -> str:
    """The words of a model's reply without its reasoning (see :func:`split_reasoning`)."""
    return split_reasoning(content_to_text(content))[1]


def message_reasoning(msg: BaseMessage) -> str:
    """The reasoning kept on ``msg``, plus any still left inside its text."""
    kwargs = getattr(msg, "additional_kwargs", None) or {}
    parts = [
        str(kwargs.get(REASONING_KEY) or ""),
        str(kwargs.get("reasoning_content") or ""),
        split_reasoning(content_to_text(msg.content))[0],
    ]
    return "\n\n".join(p.strip() for p in parts if p and p.strip())


def separate_reasoning(msg: AIMessage) -> AIMessage:
    """Move the reasoning out of ``msg``'s text into :data:`REASONING_KEY`, in place.

    ``reasoning_content`` is moved too: left there, langchain-ollama would send
    it back to the model with every later turn as ``thinking``, spending the
    context window on old thoughts.
    """
    kwargs = msg.additional_kwargs
    reasoning = message_reasoning(msg)
    if isinstance(msg.content, str):
        msg.content = split_reasoning(msg.content)[1]
    kwargs.pop("reasoning_content", None)
    if reasoning:
        kwargs[REASONING_KEY] = reasoning
    else:
        kwargs.pop(REASONING_KEY, None)
    return msg
