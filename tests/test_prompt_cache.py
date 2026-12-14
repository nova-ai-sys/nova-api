"""The prompt is laid out so Ollama's KV cache survives from one turn to the next.

Ollama reuses a model's cache up to the first token that differs from the
previous request, and chat templates put the tool schemas right after the
first system message. Measured on qwen3:4b-instruct: ~5 s to read a 5k-token
prompt, 0.03 s when its start is unchanged.
"""

from __future__ import annotations

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent import llm as llm_mod
from agent import nodes


class Recorder:
    """A model that records what it was sent and answers ``ok``."""

    def __init__(self, replies=None):
        self.sent: list[list] = []
        self.tools: list[list[str]] = []
        self.replies = list(replies or [])

    def bind_tools(self, tools):
        self.tools.append([t.name for t in tools])
        return self

    async def ainvoke(self, messages, *args, **kwargs):
        self.sent.append(list(messages))
        return self.replies.pop(0) if self.replies else AIMessage(content="ok")


@pytest.fixture
def recorder(monkeypatch):
    model = Recorder()
    monkeypatch.setattr(llm_mod, "llm", model)
    minutes = iter(range(100))
    # A different minute on every call: the worst case for the old layout.
    monkeypatch.setattr(nodes, "_now_block", lambda: f"\n\n## Now\nminute {next(minutes)}")
    return model


@pytest.mark.asyncio
async def test_the_first_message_is_the_same_on_every_turn(recorder):
    first = await nodes.agent_node({"messages": [HumanMessage(content="hola")]}, {})
    history = [HumanMessage(content="hola"), *first["messages"], HumanMessage(content="¿y mañana?")]
    await nodes.agent_node({"messages": history}, {})

    one, two = recorder.sent
    assert isinstance(one[0], SystemMessage) and one[0].content == two[0].content == nodes.SYSTEM_PROMPT
    assert "minute" not in one[0].content
    assert recorder.tools[0] == recorder.tools[1]  # same tools, same order
    # The changing part sits right before the latest user message.
    assert one[-2].content.startswith(nodes.TURN_CONTEXT_HEADER) and "minute 0" in one[-2].content
    assert two[-2].content.startswith(nodes.TURN_CONTEXT_HEADER) and "minute 1" in two[-2].content
    assert two[-1].content == "¿y mañana?"


@pytest.mark.asyncio
async def test_turn_two_rereads_only_what_follows_the_cached_history(recorder):
    """What differs from turn 1's request (prompt + reply) is what Ollama re-reads."""
    first = await nodes.agent_node({"messages": [HumanMessage(content="hola")]}, {})
    history = [HumanMessage(content="hola"), *first["messages"], HumanMessage(content="¿qué tal?")]
    await nodes.agent_node({"messages": history}, {})

    one = recorder.sent[0] + first["messages"]  # Ollama caches the reply it wrote too
    two = recorder.sent[1]
    same = 0
    while same < min(len(one), len(two)) and one[same].content == two[same].content:
        same += 1
    assert same == 1  # instructions (and the tool schemas after them) are reused
    assert [m.content for m in two[same:]][1:] == ["ok", two[-2].content, "¿qué tal?"]


@pytest.mark.asyncio
async def test_the_turn_context_stays_fixed_through_the_tool_loop(recorder):
    state = {"messages": [HumanMessage(content="¿qué hora es?")]}
    first = await nodes.agent_node(state, {})
    call = AIMessage(content="", tool_calls=[{"name": "get_current_datetime", "args": {}, "id": "c1"}])
    loop_state = {
        **first,
        "messages": [*state["messages"], call, ToolMessage(content="12:00", tool_call_id="c1")],
    }
    await nodes.agent_node(loop_state, {})
    one, two = recorder.sent
    assert one[-2].content == two[-4].content  # the same context, minute and all
    assert two[: len(one)] == one  # the second call extends the first


@pytest.mark.asyncio
async def test_the_write_up_never_runs_on_the_turns_light_model(monkeypatch):
    """Scheduled from a light turn, it would replace the chat's prompt in Ollama's cache."""
    from agent import routing
    from brain import writer

    seen = []

    async def remember(session_id, messages, project=None, **_kwargs):
        seen.append(routing.current_route.get())

    monkeypatch.setattr(writer, "WRITE_DELAY", 0)
    monkeypatch.setattr(writer, "remember_conversation", remember)
    token = routing.current_route.set(routing.TurnRoute("light", "simple", "light", "heavy"))
    try:
        writer.schedule("s", [])
        await asyncio.sleep(0.01)
    finally:
        routing.current_route.reset(token)
    assert seen == [None]  # no route: background work gets the heavy model
