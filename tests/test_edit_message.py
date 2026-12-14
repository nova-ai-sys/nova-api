"""Editing a message replaces it and what followed, instead of adding to the chat."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from api.routes import _rewind
from api.schemas import ChatRequest

_HISTORY = [
    HumanMessage(content="one"),
    AIMessage(content="", tool_calls=[{"name": "x", "args": {}, "id": "1"}]),
    ToolMessage(content="r", tool_call_id="1", name="x"),
    AIMessage(content="first answer"),
    HumanMessage(content="two"),
    AIMessage(content="second answer"),
]


def test_a_new_message_keeps_the_whole_history():
    assert _rewind(_HISTORY, None) == _HISTORY


def test_editing_drops_the_message_and_what_followed():
    assert _rewind(_HISTORY, 1) == _HISTORY[:4]
    assert _rewind(_HISTORY, 0) == []


def test_a_position_the_chat_does_not_have_changes_nothing():
    assert _rewind(_HISTORY, 7) == _HISTORY


def test_the_request_carries_the_position():
    assert ChatRequest(message="hi", edit_from=1).edit_from == 1
    assert ChatRequest(message="hi").edit_from is None
