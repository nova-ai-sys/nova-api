"""Reasoning is never part of the answer.

A thinking model's reasoning reaches NOVA in three shapes (see
``agent.messages``); each is split off the reply, kept on the message and
streamed as ``reasoning`` events instead of ``token`` events.
"""

from __future__ import annotations

import asyncio
import uuid

import pytest
from langchain_core.messages import AIMessage

from agent.messages import (
    REASONING_KEY,
    answer_text,
    last_ai_text,
    message_reasoning,
    separate_reasoning,
    split_reasoning,
)


# ── split_reasoning ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text, reasoning, answer",
    [
        ("Hola, ¿qué tal?", "", "Hola, ¿qué tal?"),
        ("", "", ""),
        ("<think>The user greets.</think>\n\n¡Hola!", "The user greets.", "¡Hola!"),
        ("<think>\n\n</think>\n\n¡Hola!", "", "¡Hola!"),
        # A template that opens <think> itself: only the closing tag arrives.
        (
            "Okay, the user said hola.\n\nI should answer in Spanish.\n</think>\n\n¡Hola! Todo bien.",
            "Okay, the user said hola.\n\nI should answer in Spanish.",
            "¡Hola! Todo bien.",
        ),
        # Cut short while still thinking: nothing to show as an answer.
        ("<think>Let me count the r's", "Let me count the r's", ""),
        ("Intro <think>hidden</think> end", "hidden", "Intro  end"),
    ],
)
def test_split_reasoning(text, reasoning, answer):
    assert split_reasoning(text) == (reasoning, answer)


def test_answer_text_reads_content_blocks():
    blocks = [{"type": "thinking", "thinking": "x"}, {"type": "text", "text": "r</think>Hi"}]
    assert answer_text(blocks) == "Hi"


def test_separate_reasoning_moves_every_shape_to_one_key():
    msg = AIMessage(
        content="leaked</think>Answer",
        additional_kwargs={"reasoning_content": "separate"},
    )
    separate_reasoning(msg)
    assert msg.content == "Answer"
    assert "reasoning_content" not in msg.additional_kwargs  # never sent back as `thinking`
    assert msg.additional_kwargs[REASONING_KEY] == "separate\n\nleaked"
    assert message_reasoning(msg) == "separate\n\nleaked"


def test_separate_reasoning_leaves_a_plain_reply_alone():
    msg = separate_reasoning(AIMessage(content="Hola"))
    assert msg.content == "Hola" and REASONING_KEY not in msg.additional_kwargs


def test_last_ai_text_is_the_answer_only():
    assert last_ai_text([AIMessage(content="thinking…</think>\nHola")]) == "Hola"


# ── Streaming: reasoning travels as `reasoning`, never as `token` ────


from langchain_core.messages import AIMessageChunk  # noqa: E402
from langchain_core.outputs import ChatGenerationChunk  # noqa: E402

from agent import llm as llm_mod  # noqa: E402
from api import routes  # noqa: E402


async def _stream(tokens, *, model="m", reasoning=None, traits=None, end=True, separate=()):
    """Feed ``tokens`` through one model call of the handler; return its events."""
    if traits is not None:
        llm_mod._model_traits[model] = traits
    queue: asyncio.Queue = asyncio.Queue()
    handler = routes._TokenStreamHandler(queue)
    run = uuid.uuid4()
    await handler.on_chat_model_start(
        {}, [], run_id=run, invocation_params={"model": model, "reasoning": reasoning}
    )
    for text in separate:
        chunk = ChatGenerationChunk(
            message=AIMessageChunk(content="", additional_kwargs={"reasoning_content": text})
        )
        await handler.on_llm_new_token("", chunk=chunk, run_id=run)
    for token in tokens:
        await handler.on_llm_new_token(token, run_id=run)
    if end:
        await handler.on_llm_end(None, run_id=run)
    events = []
    while not queue.empty():
        events.append(queue.get_nowait())
    return handler, events


def _shown(events):
    """What the client ends up with: (answer, reasoning), applying resets."""
    answer = reasoning = ""
    for event in events:
        if event["type"] == "token":
            answer += event["content"]
        elif event["type"] == "reasoning":
            reasoning += event["content"]
        elif event["type"] == "reset":
            answer, reasoning = event["content"], event["reasoning"]
    return answer, reasoning


FORCED = llm_mod.ModelTraits(thinking=True, forces_thinking=True)
HYBRID = llm_mod.ModelTraits(thinking=True, forces_thinking=False)


@pytest.mark.asyncio
async def test_separate_reasoning_content_is_streamed_as_reasoning():
    handler, events = await _stream(["¡Hola!"], reasoning=True, traits=FORCED, separate=["The user ", "greets."])
    assert [e["type"] for e in events] == ["reasoning", "reasoning", "token"]
    assert _shown(events) == ("¡Hola!", "The user greets.")
    assert handler.reasoning_text == "The user greets." and handler.partial_text == "¡Hola!"
    assert handler.reasoning_seconds is not None


@pytest.mark.asyncio
async def test_a_think_block_split_across_tokens_never_reaches_the_answer():
    tokens = ["<th", "ink>Let me", " think.</thi", "nk>\n\n", "Hola", " amigo"]
    handler, events = await _stream(tokens)
    assert all("think" not in e["content"] for e in events if e["type"] == "token")
    assert _shown(events) == ("Hola amigo", "Let me think.")


@pytest.mark.asyncio
async def test_a_forced_thinking_model_streams_everything_before_the_lone_close_tag_as_reasoning():
    # qwen3:4b asked not to think: no <think>, reasoning first, then </think>.
    tokens = ["Okay, the user", " said hola.\n", "</", "think>", "\n\n¡Hola!", " ¿Qué tal?"]
    handler, events = await _stream(tokens, reasoning=False, traits=FORCED)
    assert [e for e in events if e["type"] == "token"][0]["content"] == "¡Hola!"
    assert not [e for e in events if e["type"] == "reset"]
    assert _shown(events) == ("¡Hola! ¿Qué tal?", "Okay, the user said hola.\n")


@pytest.mark.asyncio
async def test_text_held_as_possible_reasoning_becomes_the_answer_if_no_close_tag_comes():
    handler, events = await _stream(["Hola", ", buenas"], reasoning=False, traits=FORCED)
    assert not [e for e in events if e["type"] == "token"]
    assert events[-1]["type"] == "reset"
    assert _shown(events) == ("Hola, buenas", "")
    assert handler.partial_text == "Hola, buenas" and handler.reasoning_seconds is None


@pytest.mark.asyncio
async def test_a_model_asked_not_to_think_streams_its_answer_at_once():
    # A hybrid template honours think:false: the first words are the answer.
    _, events = await _stream(["Hola", " amigo"], reasoning=False, traits=HYBRID)
    assert [e["type"] for e in events] == ["token", "token"]


@pytest.mark.asyncio
async def test_a_late_leaked_close_tag_moves_the_shown_text_to_the_reasoning():
    _, events = await _stream(["Thinking aloud", "</think>", "Respuesta"], traits=HYBRID, reasoning=False)
    assert any(e["type"] == "reset" for e in events)
    assert _shown(events) == ("Respuesta", "Thinking aloud")


@pytest.mark.asyncio
async def test_a_cancelled_turn_settles_what_was_pending():
    handler, _ = await _stream(["Hola amig", "o <"], end=False)
    await handler.settle()
    assert handler.partial_text == "Hola amigo <"


# ── What NOVA asks Ollama for ────────────────────────────────────────


def test_traits_come_from_capabilities_and_template():
    forced_tpl = '{{- if and (ne .Role "assistant") $last }}<|im_start|>assistant\n<think>\n{{ end }}\n{{- end }}'
    hybrid_tpl = "{%- if enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}\n{%- endif %}"
    assert llm_mod._traits_from_show({"capabilities": ["thinking"], "template": forced_tpl}) == FORCED
    assert llm_mod._traits_from_show({"capabilities": ["thinking"], "template": hybrid_tpl}) == HYBRID
    assert llm_mod._traits_from_show({"capabilities": ["completion"], "template": forced_tpl}).thinking is False


@pytest.mark.parametrize(
    "configured, traits, expected",
    [
        (False, None, False),  # unknown model: as configured
        (True, llm_mod.ModelTraits(), None),  # no thinking: never send think (Ollama rejects true)
        (False, FORCED, True),  # thinks anyway: let Ollama hand the reasoning over separately
        (False, HYBRID, False),
        (None, HYBRID, True),
        (True, HYBRID, True),
    ],
)
def test_reasoning_for(monkeypatch, configured, traits, expected):
    monkeypatch.setattr(llm_mod, "REASONING", configured)
    if traits is not None:
        llm_mod._model_traits["m"] = traits
    assert llm_mod.reasoning_for("m") is expected


def test_get_llm_rebuilds_a_client_once_traits_call_for_another_think(monkeypatch):
    class Client:
        def __init__(self, name, reasoning):
            self.name, self.reasoning = name, reasoning

    monkeypatch.setattr(llm_mod, "PROVIDER", "ollama")
    monkeypatch.setattr(llm_mod, "REASONING", False)
    monkeypatch.setattr(llm_mod, "MODEL_NAME", "qwen3:4b")
    monkeypatch.setattr(llm_mod, "llm", Client("qwen3:4b", False))
    monkeypatch.setattr(llm_mod, "_routed_llms", {})
    monkeypatch.setattr(llm_mod, "_build_ollama_model", lambda name: Client(name, llm_mod.reasoning_for(name)))
    assert llm_mod.get_llm() is llm_mod.llm  # nothing known yet
    llm_mod._model_traits["qwen3:4b"] = FORCED
    client = llm_mod.get_llm()
    assert client is not llm_mod.llm and client.reasoning is True
    assert llm_mod.get_llm() is client


@pytest.mark.asyncio
async def test_learning_traits_asks_once_per_model(monkeypatch):
    asked = []

    async def fetch(name):
        asked.append(name)
        return HYBRID

    monkeypatch.setattr(llm_mod, "PROVIDER", "ollama")
    monkeypatch.setattr(llm_mod, "_fetch_model_traits", fetch)
    await llm_mod.learn_model_traits("a", "a", "")
    await llm_mod.learn_model_traits("a", "b")
    assert asked == ["a", "b"]


# ── The stored reply, the history and the done event ─────────────────


@pytest.mark.asyncio
async def test_a_reply_is_stored_without_its_reasoning_and_shown_with_it(monkeypatch):
    from api import routes

    class Thinker:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, *args, **kwargs):
            return AIMessage(content="Okay, a greeting.\n</think>\n\n¡Hola!")

    monkeypatch.setattr(llm_mod, "llm", Thinker())
    buffer: asyncio.Queue = asyncio.Queue()
    from langchain_core.messages import HumanMessage

    await routes._run_langgraph_task("r-1", {"messages": [HumanMessage(content="hola")]}, buffer)
    events = []
    while not buffer.empty():
        event = buffer.get_nowait()
        if event is routes._STREAM_END:
            break
        events.append(event)
    done = [e for e in events if e["type"] == "done"][0]
    assert done["response"] == "¡Hola!" and done["reasoning"] == "Okay, a greeting."

    stored = routes._sessions["r-1"]["messages"][-1]
    assert stored.content == "¡Hola!" and stored.additional_kwargs[REASONING_KEY] == "Okay, a greeting."
    data = routes._serialize_message(stored)
    assert data["reasoning"] == "Okay, a greeting."
    assert routes._deserialize_message(data).additional_kwargs[REASONING_KEY] == "Okay, a greeting."

    history = await routes.get_history("r-1")
    reply = history.messages[-1]
    assert (reply.content, reply.reasoning) == ("¡Hola!", "Okay, a greeting.")


@pytest.mark.asyncio
async def test_history_splits_a_reply_saved_before_the_split(monkeypatch):
    from langchain_core.messages import HumanMessage

    from api import routes

    routes._sessions["old"] = {
        "messages": [HumanMessage(content="hola"), AIMessage(content="hmm</think>Hola")],
    }
    reply = (await routes.get_history("old")).messages[-1]
    assert (reply.content, reply.reasoning) == ("Hola", "hmm")


# ── Everything else that reads model text ────────────────────────────


@pytest.mark.asyncio
async def test_the_planner_reads_json_after_leaked_reasoning():
    from langchain_core.exceptions import OutputParserException

    from nova_a2a import planner

    class Model:
        def with_structured_output(self, schema):
            return self

        async def ainvoke(self, prompt):
            raise OutputParserException(
                "bad", llm_output='Let me plan.</think>{"tasks": [{"id": "T1", "skill": "web.research", "goal": "x"}]}'
            )

    plan = await planner._ask_for_plan(Model(), "p")
    assert [t.id for t in plan.tasks] == ["T1"]


@pytest.mark.asyncio
async def test_the_title_is_the_answer_only(monkeypatch):
    from api import routes
    from api.schemas import TitleRequest

    class Titler:
        async def ainvoke(self, messages, *args, **kwargs):
            return AIMessage(content="The user wants a title.</think>\nSaludo inicial")

    monkeypatch.setattr(llm_mod, "llm", Titler())
    assert (await routes.generate_title(TitleRequest(message="hola"))).title == "Saludo inicial"


@pytest.mark.asyncio
async def test_the_write_up_parses_json_after_reasoning():
    from brain import writer

    assert writer._parse(answer_text('thinking {not json}</think>{"title": "T"}')) == {"title": "T"}
