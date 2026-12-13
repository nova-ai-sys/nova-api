"""Message text extraction, and one turn at a time per chat."""

from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException
from langchain_core.messages import AIMessage, HumanMessage

from agent.messages import content_to_text, last_ai_text


def test_structured_content_keeps_only_text_blocks():
    content = [
        {"type": "thinking", "thinking": "hmm"},
        {"type": "text", "text": "Hello "},
        {"type": "tool_use", "name": "x"},
        "world",
    ]
    assert content_to_text(content) == "Hello world"


def test_last_ai_text_skips_tool_call_only_messages():
    messages = [
        HumanMessage(content="hi"),
        AIMessage(content="The answer is 4."),
        AIMessage(content=[{"type": "tool_use", "name": "calculator"}]),
    ]
    assert last_ai_text(messages) == "The answer is 4."
    assert last_ai_text([HumanMessage(content="hi")]) == ""


@pytest.mark.asyncio
async def test_second_turn_on_a_busy_session_is_refused():
    from api import routes

    running = asyncio.get_running_loop().create_future()
    busy = {"is_generating": True, "active_task": running}
    with pytest.raises(HTTPException) as exc:
        routes._refuse_if_generating(busy)
    assert exc.value.status_code == 409

    running.set_result(None)  # finished: a new turn may start
    routes._refuse_if_generating(busy)
    routes._refuse_if_generating({"is_generating": False, "active_task": None})
