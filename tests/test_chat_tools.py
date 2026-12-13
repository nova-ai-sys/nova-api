"""The cards NOVA shows in a chat: connect an account, create an automation.

No model and no provider is called: the tools are invoked directly.
"""

from __future__ import annotations

import httpx
import pytest
import pytest_asyncio

import scheduler
from agent import actions, chat_tools
from api.main import create_app
from connections import credentials, crypto, store
from connections.prompt import build_services_block
from connections.store import ServiceConnection
from scheduler.manager import SchedulerManager

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture(autouse=True)
async def chat(tmp_path, monkeypatch):
    from cryptography.fernet import Fernet

    monkeypatch.setenv("NOVA_ENCRYPTION_KEY", Fernet.generate_key().decode())
    for name in ("GOOGLE", "MICROSOFT", "GITHUB"):
        for var in (f"{name}_CLIENT_ID", f"{name}_CLIENT_SECRET", f"NOVA_{name}_CLIENT_ID"):
            monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(crypto, "_fernet", None)
    await store.init_connections_db()
    actions.current_session.set("chat-1")
    actions.current_origin.set("chat")
    yield
    monkeypatch.setattr(crypto, "_fernet", None)


@pytest_asyncio.fixture
async def manager(monkeypatch):
    instance = SchedulerManager()
    await instance.start()
    monkeypatch.setattr(scheduler, "_instance", instance)
    yield instance
    instance.shutdown()


@pytest_asyncio.fixture
async def client():
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


def pending() -> list[dict]:
    return actions.list_actions(session_id="chat-1")


async def connect(provider: str, email: str = "me@example.com") -> None:
    await store.save_connection(
        ServiceConnection(provider=provider, account_email=email, access_token="token-123")
    )


# ── Connecting an account ────────────────────────────────────────────


async def test_a_service_that_can_be_signed_into_gets_a_card(monkeypatch):
    monkeypatch.setenv("NOVA_MICROSOFT_CLIENT_ID", "public-client")
    reply = await chat_tools.connect_service.ainvoke({"service": "Outlook"})
    assert reply.startswith("CONNECT_CARD_SHOWN")
    (action,) = pending()
    assert action["tool"] == "connect_service"
    assert action["args"] == {"provider": "microsoft", "label": "Microsoft", "sign_in": "pkce"}
    # Asking again does not stack a second card.
    await chat_tools.connect_service.ainvoke({"service": "microsoft"})
    assert len(pending()) == 1


async def test_a_service_nobody_set_up_gets_a_card_that_leads_to_the_setup():
    reply = await chat_tools.connect_service.ainvoke({"service": "google"})
    assert reply.startswith("SETUP_CARD_SHOWN") and "one-time setup" in reply
    (action,) = pending()
    assert action["args"] == {"provider": "google", "label": "Google", "sign_in": "setup_required"}


async def test_a_connected_service_needs_no_card():
    await credentials.save_credentials("google", "id", "secret")
    await connect("google")
    reply = await chat_tools.connect_service.ainvoke({"service": "gmail"})
    assert reply.startswith("ALREADY_CONNECTED") and "me@example.com" in reply
    assert pending() == []


async def test_an_unknown_service_is_refused():
    reply = await chat_tools.connect_service.ainvoke({"service": "dropbox"})
    assert reply.startswith("UNKNOWN_SERVICE") and pending() == []


async def test_confirming_the_card_checks_the_connection_really_exists(client, monkeypatch):
    monkeypatch.setenv("NOVA_MICROSOFT_CLIENT_ID", "public-client")
    monkeypatch.setattr("agent.graph.reload_service_tools", _noop)
    await chat_tools.connect_service.ainvoke({"service": "microsoft"})
    (action,) = pending()

    listed = (await client.get("/api/v1/actions", params={"session_id": "chat-1"})).json()
    assert listed["actions"][0]["kind"] == "connect"

    # The card says "done" but nobody signed in: not believed.
    early = (await client.post(f"/api/v1/actions/{action['id']}/confirm")).json()
    assert early["status"] == "failed" and "still not connected" in early["result"]

    await chat_tools.connect_service.ainvoke({"service": "microsoft"})
    (again,) = pending()
    await connect("microsoft", "me@outlook.com")
    done = (await client.post(f"/api/v1/actions/{again['id']}/confirm")).json()
    assert done["status"] == "done" and "Connected as me@outlook.com" in done["result"]

    from api import routes

    note = routes._get_session("chat-1")["messages"][-1].content
    assert "signed in with Microsoft" in note and "carry on" in note


async def _noop() -> int:
    return 0


async def test_the_prompt_sends_the_model_to_the_card_not_to_the_panel(monkeypatch):
    monkeypatch.setenv("NOVA_MICROSOFT_CLIENT_ID", "public-client")
    block = await build_services_block()
    assert "Microsoft: NOT CONNECTED" in block
    assert "call connect_service" in block
    assert "Never ask the user for passwords" in block


# ── Automations ──────────────────────────────────────────────────────


async def test_an_automation_is_proposed_and_nothing_is_created(manager):
    reply = await chat_tools.create_automation.ainvoke(
        {"task": "review my invoices", "when": "every Monday at 8"}
    )
    assert reply.startswith("AUTOMATION_CARD_SHOWN") and "nothing has been created" in reply
    (action,) = pending()
    assert action["tool"] == "create_automation"
    assert action["args"]["prompt"] == "review my invoices"
    assert action["args"]["schedule"] == {"kind": "weekly", "time": "08:00", "days": [0]}
    assert "Monday" in action["args"]["human"] and action["args"]["timezone"]
    assert await manager.store.list_tasks() == []


async def test_a_spanish_request_is_understood_and_described_in_spanish(manager):
    await chat_tools.create_automation.ainvoke(
        {"task": "resume mi correo", "when": "cada día laborable a las 9"}
    )
    (action,) = pending()
    assert action["args"]["schedule"] == {"kind": "weekly", "time": "09:00", "days": [0, 1, 2, 3, 4]}
    assert "9:00" in action["args"]["human"] or "09:00" in action["args"]["human"]


async def test_confirming_creates_exactly_what_the_card_showed(manager, client):
    await chat_tools.create_automation.ainvoke(
        {"task": "review my invoices", "when": "every Monday at 8"}
    )
    (action,) = pending()
    listed = (await client.get("/api/v1/actions", params={"session_id": "chat-1"})).json()
    assert listed["actions"][0]["kind"] == "automation"

    done = (await client.post(f"/api/v1/actions/{action['id']}/confirm")).json()
    assert done["status"] == "done" and done["result"].startswith("Created: ")
    (task,) = await manager.store.list_tasks()
    assert task.prompt == "review my invoices"
    assert task.schedule == {"kind": "weekly", "time": "08:00", "days": [0]}
    assert task.enabled is True


async def test_cancelling_creates_nothing(manager, client):
    await chat_tools.create_automation.ainvoke({"task": "call Ana", "when": "every day at 10"})
    (action,) = pending()
    cancelled = (await client.post(f"/api/v1/actions/{action['id']}/cancel")).json()
    assert cancelled["status"] == "cancelled"
    assert await manager.store.list_tasks() == []
    from api import routes

    assert "nothing was created" in routes._get_session("chat-1")["messages"][-1].content
    # The interface is told what happened, so it can say so in the user's language.
    history = (await client.get("/api/v1/chat/history/chat-1")).json()
    assert history["messages"][-1]["note"] == {"kind": "automation", "status": "cancelled", "name": "Call Ana"}


async def test_a_schedule_that_is_not_understood_asks_again(manager, monkeypatch):
    monkeypatch.setattr("scheduler.interpret._get_llm", lambda: None)
    reply = await chat_tools.create_automation.ainvoke({"task": "check the server", "when": "sometimes"})
    assert reply.startswith("NOT_UNDERSTOOD") and pending() == []


async def test_the_schedule_may_arrive_inside_the_task(manager):
    await chat_tools.create_automation.ainvoke(
        {"task": "every Friday at 9 check the invoices", "when": ""}
    )
    (action,) = pending()
    assert action["args"]["schedule"]["kind"] == "weekly"


async def test_the_cards_still_ask_when_the_safety_gate_is_off(manager, monkeypatch):
    monkeypatch.setenv("NOVA_CONFIRM_ACTIONS", "off")
    await chat_tools.create_automation.ainvoke({"task": "call Ana", "when": "every day at 10"})
    assert len(pending()) == 1 and await manager.store.list_tasks() == []


async def test_listing_automations(manager):
    assert "no automations" in await chat_tools.list_automations.ainvoke({})
    from scheduler.schedule import Schedule

    await manager.create_task(name="Invoices", prompt="Check the invoices", schedule=Schedule(kind="daily", time="08:00"))
    listing = await chat_tools.list_automations.ainvoke({})
    assert "Invoices (on): Check the invoices" in listing and "next run" in listing


# ── Only in a chat ───────────────────────────────────────────────────


@pytest.mark.parametrize("origin", ["automation", "a2a"])
async def test_outside_a_chat_the_tools_do_nothing(manager, monkeypatch, origin):
    monkeypatch.setenv("NOVA_MICROSOFT_CLIENT_ID", "public-client")
    actions.current_origin.set(origin)
    for reply in (
        await chat_tools.connect_service.ainvoke({"service": "microsoft"}),
        await chat_tools.create_automation.ainvoke({"task": "call Ana", "when": "every day at 10"}),
        await chat_tools.list_automations.ainvoke({}),
    ):
        assert reply.startswith("NOT_AVAILABLE_HERE")
    assert actions.list_actions(session_id="chat-1") == []


@pytest.mark.parametrize("origin, offered", [("chat", True), ("automation", False), ("a2a", False)])
async def test_the_model_is_only_offered_them_in_a_chat(monkeypatch, origin, offered):
    from langchain_core.messages import AIMessage, HumanMessage

    from agent import nodes

    seen: list[set[str]] = []

    class FakeLLM:
        def bind_tools(self, tools):
            seen.append({t.name for t in tools})
            return self

        async def ainvoke(self, messages, *args, **kwargs):
            return AIMessage(content="ok")

    monkeypatch.setattr(nodes, "get_llm", lambda: FakeLLM())
    actions.current_origin.set(origin)
    await nodes.agent_node({"messages": [HumanMessage(content="hi")], "iteration_count": 0}, {})
    assert (chat_tools.CHAT_ONLY <= seen[0]) is offered
    assert "calculator" in seen[0]
