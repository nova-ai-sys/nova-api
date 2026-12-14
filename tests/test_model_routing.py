"""Automatic model routing: the rules, the settings, and the model each turn gets.

No model is loaded: every client here is a fake that records its model name.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agent import llm, routing
from agent.routing import TurnRoute, choose_model

LIGHT, HEAVY = "qwen3:4b", "qwen3:14b"


# ── The decision function ────────────────────────────────────────────

@pytest.mark.parametrize(
    "message",
    [
        "hola",
        "¿Qué hora es?",
        "¿Qué día es el próximo jueves?",
        "Recuérdame mañana a las 10 llamar al dentista",
        "Crea una rutina para cada lunes a las 8",
        "¿Cuál es la capital de Australia?",
        "¿Cómo funciona un arcoíris?",
        "Comparte el enlace conmigo",
        "gracias!",
        "Hi there",
        "What time is it in Tokyo?",
        "Remind me tomorrow at 9 to buy milk",
        "How tall is the Eiffel Tower?",
        "ok then",
        "Translate 'good morning' to Spanish",
    ],
)
def test_simple_messages_go_to_the_light_model(message):
    assert choose_model(message) == ("light", "simple")


@pytest.mark.parametrize(
    "message, reason",
    [
        ("Analiza este texto", "keyword:analiz"),
        ("Haz un análisis de ventas", "keyword:analisis"),
        ("Compara React con Vue", "keyword:compara"),
        ("Escribe un informe del trimestre", "keyword:informe"),
        ("Hazme un plan de estudio", "keyword:plan de"),
        ("Resume el documento", "keyword:resum"),
        ("Tengo un error en mi código", "keyword:codigo"),
        ("Ayúdame a depurar esto", "keyword:depur"),
        ("Busca el vuelo y luego reserva el hotel", "multi_step"),
        ("Primero mira mi correo, luego mi calendario", "multi_step"),
        ("Analyse these numbers", "keyword:analy"),
        ("Compare both offers", "keyword:compare"),
        ("Write a report on the meeting", "keyword:report"),
        ("Summarise the attached notes", "keyword:summar"),
        ("Help me debug this", "keyword:debug"),
        ("Write a Python function", "keyword:function"),
        ("Check my mail and then draft a reply", "multi_step"),
        ("Do this:\n1. book a room\n2. email Ana", "multi_step"),
        ("```\nprint(1)\n```", "code"),
        ("why does this fail?\nimport os\nos.listdir()", "code"),
        ("x" * 401, "long"),
        ("Traduce al inglés: " + "una frase bastante larga " * 7, "keyword:traduc"),
    ],
)
def test_heavy_messages_go_to_the_heavy_model(message, reason):
    assert choose_model(message) == ("heavy", reason)


def test_context_sends_a_short_message_to_the_heavy_model():
    assert choose_model("hola", has_attachments=True) == ("heavy", "attachments")
    assert choose_model("[Attached files]\n--- a.md ---\nhi\n\n[Message]\nok") == ("heavy", "attachments")
    assert choose_model("hola", in_project=True) == ("heavy", "project")
    assert choose_model("y el viernes?", previous_orchestrated=True) == ("heavy", "follow_up")
    assert choose_model("hola", history_len=40) == ("heavy", "long_chat")
    assert choose_model("hola", history_len=39) == ("light", "simple")


def test_escalation_moves_a_light_turn_once():
    route = TurnRoute("light", "simple", LIGHT, HEAVY)
    assert route.escalate("error") is True
    assert (route.route, route.model, route.reason) == ("heavy", HEAVY, "escalated:error")
    assert route.escalate("plan") is False  # already heavy
    assert route.reason == "escalated:error"


# ── Settings ─────────────────────────────────────────────────────────

@pytest.fixture
def ollama(monkeypatch):
    """Ollama provider with routing on; the model list is empty unless set."""
    monkeypatch.setattr(llm, "PROVIDER", "ollama")
    monkeypatch.setattr(llm, "MODEL_NAME", HEAVY)
    monkeypatch.setattr(llm, "ROUTING_ENABLED", True)
    installed: list[dict] = []

    async def models():
        return installed

    monkeypatch.setattr(llm, "list_ollama_models", models)
    return installed


@pytest.mark.asyncio
async def test_settings_round_trip(ollama, monkeypatch):
    from api import routes
    from api.schemas import SettingsUpdate

    monkeypatch.setattr(llm, "llm", llm.llm)  # restored after the test
    monkeypatch.setattr(llm, "ROUTING_ENABLED", False)
    response = await routes.update_settings(
        SettingsUpdate(routing_enabled=True, light_model="qwen3:1.7b", heavy_model="gpt-oss:20b")
    )
    assert (response.routing_enabled, response.light_model, response.heavy_model) == (
        True, "qwen3:1.7b", "gpt-oss:20b"
    )
    saved = json.loads(llm._SETTINGS_PATH.read_text())
    assert saved["routing_enabled"] is True
    assert saved["light_model"] == "qwen3:1.7b"

    # Read back from the file, as at the next start.
    monkeypatch.setattr(llm, "ROUTING_ENABLED", False)
    monkeypatch.setattr(llm, "LIGHT_MODEL", "")
    llm._load_persisted_settings()
    got = await routes.get_settings_endpoint()
    assert (got.routing_enabled, got.light_model, got.heavy_model) == (True, "qwen3:1.7b", "gpt-oss:20b")


@pytest.mark.asyncio
async def test_defaults_when_the_light_model_is_not_installed(ollama):
    from api import routes

    got = await routes.get_settings_endpoint()
    assert got.routing_enabled is True
    assert got.light_model == ""  # qwen3:4b is not installed
    assert got.heavy_model == HEAVY  # the current model

    # A simple turn then runs on the heavy model rather than failing.
    route = await routes._route_turn("hola", [])
    assert (route.route, route.model, route.reason) == ("heavy", HEAVY, "no_light_model")

    ollama.append({"name": "qwen3:4b"})
    assert (await routes.get_settings_endpoint()).light_model == "qwen3:4b"
    route = await routes._route_turn("hola", [])
    assert (route.route, route.model) == ("light", LIGHT)


@pytest.mark.asyncio
async def test_routing_is_off_by_default_and_ignored_for_cloud_providers(ollama, monkeypatch):
    from api import routes

    monkeypatch.setattr(llm, "LIGHT_MODEL", LIGHT)
    monkeypatch.setattr(llm, "ROUTING_ENABLED", False)
    assert await routes._route_turn("hola", []) is None

    monkeypatch.setattr(llm, "ROUTING_ENABLED", True)
    monkeypatch.setattr(llm, "PROVIDER", "anthropic")
    assert await routes._route_turn("hola", []) is None
    # Even a turn that carries a light route gets the one cloud model.
    main = object()
    monkeypatch.setattr(llm, "llm", main)
    token = routing.current_route.set(TurnRoute("light", "simple", LIGHT, HEAVY))
    try:
        assert llm.get_llm() is main
        assert llm.active_model_name() == HEAVY  # MODEL_NAME
    finally:
        routing.current_route.reset(token)


@pytest.mark.asyncio
async def test_project_and_orchestrated_follow_up_are_heavy(ollama, monkeypatch):
    from api import routes
    from brain.service import current_project

    monkeypatch.setattr(llm, "LIGHT_MODEL", LIGHT)
    token = current_project.set("tesis")
    try:
        assert (await routes._route_turn("hola", [])).reason == "project"
    finally:
        current_project.reset(token)

    orchestrated = AIMessage(content="hecho")
    orchestrated.additional_kwargs[routes._RUN_KEY] = {"plan": [{"id": "t1"}]}
    history = [HumanMessage(content="a y b"), orchestrated]
    assert (await routes._route_turn("y el viernes?", history)).reason == "follow_up"


# ── The model each turn gets ─────────────────────────────────────────


class FakeLLM:
    """A chat model that answers with its own name; it never loads anything."""

    calls: list[tuple[str, str]] = []

    def __init__(self, name: str, fail: bool = False):
        self.name, self.fail = name, fail

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages, *args, **kwargs):
        # Yield a few times so concurrent turns interleave.
        for _ in range(3):
            await asyncio.sleep(0)
        question = next(m.content for m in reversed(messages) if isinstance(m, HumanMessage))
        FakeLLM.calls.append((self.name, question))
        if self.fail:
            raise RuntimeError(f"model '{self.name}' not found")
        return AIMessage(content=f"{self.name} says hi")


@pytest.fixture
def models(ollama, monkeypatch):
    """Routing with a light and a heavy fake; returns the names built per turn."""
    monkeypatch.setattr(llm, "LIGHT_MODEL", LIGHT)
    monkeypatch.setattr(llm, "llm", FakeLLM(HEAVY))
    monkeypatch.setattr(llm, "_routed_llms", {})
    built: list[str] = []
    failing: set[str] = set()

    def factory(name):
        built.append(name)
        return FakeLLM(name, fail=name in failing)

    monkeypatch.setattr(llm, "_build_ollama_model", factory)
    FakeLLM.calls = []
    return SimpleNamespace(built=built, failing=failing)


async def _turn(session_id: str, message: str) -> list[dict]:
    """Run one chat turn through the real orchestrator graph; return its events."""
    from api import routes

    route = await routes._route_turn(message, [])
    buffer: asyncio.Queue = asyncio.Queue()
    # A task of its own, as chat_stream runs it.
    await asyncio.create_task(
        routes._run_langgraph_task(
            session_id, {"messages": [HumanMessage(content=message)]}, buffer, route
        )
    )
    events = []
    while not buffer.empty():
        event = buffer.get_nowait()
        if event is routes._STREAM_END:
            break
        events.append(event)
    return events


@pytest.mark.asyncio
async def test_the_chosen_model_reaches_the_llm_factory(models):
    from api import routes

    done = [e for e in await _turn("light-1", "hola") if e["type"] == "done"][0]
    assert done["model"] == LIGHT and done["route_reason"] == "simple"
    assert models.built == [LIGHT]
    assert FakeLLM.calls == [(LIGHT, "hola")]

    done = [e for e in await _turn("heavy-1", "Compara estas dos ofertas") if e["type"] == "done"][0]
    assert done["model"] == HEAVY and done["route_reason"] == "keyword:compara"
    assert FakeLLM.calls[-1] == (HEAVY, "Compara estas dos ofertas")

    # Recorded on the message, and shown in the history.
    history = await routes.get_history("light-1")
    reply = history.messages[-1]
    assert (reply.model, reply.route_reason) == (LIGHT, "simple")
    # The turn's route does not leak into the caller's context.
    assert routing.current_route.get() is None


@pytest.mark.asyncio
async def test_concurrent_turns_keep_their_own_model(models):
    messages = {f"s{i}": ("hola" if i % 2 else "Analiza mis gastos") for i in range(6)}
    results = await asyncio.gather(*(_turn(sid, text) for sid, text in messages.items()))
    for (sid, text), events in zip(messages.items(), results):
        done = [e for e in events if e["type"] == "done"][0]
        expected = LIGHT if text == "hola" else HEAVY
        assert done["model"] == expected, sid
    assert {name for name, text in FakeLLM.calls if text == "hola"} == {LIGHT}
    assert {name for name, text in FakeLLM.calls if text != "hola"} == {HEAVY}


@pytest.mark.asyncio
async def test_a_failing_light_model_escalates_to_the_heavy_one(models):
    models.failing.add(LIGHT)
    events = await _turn("esc-1", "hola")
    done = [e for e in events if e["type"] == "done"][0]
    assert not [e for e in events if e["type"] == "error"]
    assert done["response"] == f"{HEAVY} says hi"
    assert (done["model"], done["route_reason"]) == (HEAVY, "escalated:error")
    assert [name for name, _ in FakeLLM.calls] == [LIGHT, HEAVY]


@pytest.mark.asyncio
async def test_a_failing_heavy_model_is_not_retried(models, monkeypatch):
    monkeypatch.setattr(llm, "llm", FakeLLM(HEAVY, fail=True))
    events = await _turn("esc-2", "Analiza esto")
    assert [e for e in events if e["type"] == "error"]
    assert [name for name, _ in FakeLLM.calls] == [HEAVY]


@pytest.mark.asyncio
async def test_a_multi_agent_plan_escalates_the_turn(models, monkeypatch):
    from agent import orchestrator

    async def plan(*args, **kwargs):
        return ["task-1", "task-2"]

    async def agents():
        return ["agent"]

    monkeypatch.setattr(orchestrator, "worth_planning", lambda request: True)
    monkeypatch.setattr(orchestrator, "available_agents", agents)
    monkeypatch.setattr(orchestrator, "build_plan", plan)

    # A light turn the planner does see (any reason but "simple", which skips
    # it) moves to the heavy model when the plan needs several agents.
    route = TurnRoute("light", "manual", LIGHT, HEAVY)
    token = routing.current_route.set(route)
    try:
        await orchestrator.planner_node({"messages": [HumanMessage(content="correo y calendario")]})
        assert (route.model, route.reason) == (HEAVY, "escalated:plan")
        assert llm.get_llm() is llm.llm  # the workers and the merge get the heavy model
    finally:
        routing.current_route.reset(token)


@pytest.mark.asyncio
async def test_a_simple_light_turn_never_calls_the_planner(models, monkeypatch):
    from agent import orchestrator

    async def plan(*args, **kwargs):
        raise AssertionError("the planner must not run on a simple light turn")

    monkeypatch.setattr(orchestrator, "worth_planning", lambda request: True)
    monkeypatch.setattr(orchestrator, "build_plan", plan)
    route = TurnRoute("light", "simple", LIGHT, HEAVY)
    token = routing.current_route.set(route)
    try:
        # The comma used to make this look like two jobs: a planner call first.
        update = await orchestrator.planner_node({"messages": [HumanMessage(content="hola, que tal?")]})
        assert update["plan"] == [] and route.model == LIGHT
    finally:
        routing.current_route.reset(token)


@pytest.mark.asyncio
async def test_routines_and_a2a_use_the_heavy_model(models, monkeypatch):
    from agent import graph
    from api import routes

    seen: list[str] = []

    class Graph:
        async def ainvoke(self, state, *args, **kwargs):
            seen.append(llm.active_model_name())
            return {**state, "messages": state["messages"] + [AIMessage(content="ok")]}

    monkeypatch.setattr(graph, "get_compiled_graph", lambda: Graph())
    monkeypatch.setattr(routes, "get_orchestrator_graph", lambda: Graph())
    # Even from inside a light turn's context.
    token = routing.current_route.set(TurnRoute("light", "simple", LIGHT, HEAVY))
    try:
        await graph.run_agent_once("resumen diario")
        assert routing.current_route.get().model == LIGHT  # left as it was
    finally:
        routing.current_route.reset(token)

    async def a2a():
        return await routes.run_turn_for_a2a("peer-1", "hola")

    await asyncio.create_task(a2a())
    assert seen == [HEAVY, HEAVY]


@pytest.mark.asyncio
async def test_a_simple_turn_makes_exactly_one_model_call(models):
    """Before: planner (the comma looked like a second job) + agent = 2 calls."""
    events = await _turn("one-call", "hola, que tal?")
    done = [e for e in events if e["type"] == "done"][0]
    assert (done["model"], done["route_reason"]) == (LIGHT, "simple")
    assert FakeLLM.calls == [(LIGHT, "hola, que tal?")]


@pytest.mark.asyncio
async def test_a_title_with_routing_on_calls_no_model(models):
    from api import routes
    from api.schemas import TitleRequest

    title = await routes.generate_title(TitleRequest(message="hola, que tal?"))
    assert title.title == "hola, que tal?" and FakeLLM.calls == []
