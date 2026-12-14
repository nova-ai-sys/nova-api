"""Service tools that act wait for the user's confirmation."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from agent import actions
from nova_mcp.builtin import _to_langchain_tool

calls: list[dict] = []


async def demo_send_email(to: str, subject: str, body: str, cc: str = "") -> str:
    """Send an email.

    Args:
        to: Recipient address.
        subject: Subject line.
        body: Message body.
        cc: Copy recipients.
    """
    calls.append({"to": to, "subject": subject, "body": body, "cc": cc})
    return f"sent to {to}"


async def demo_list_emails(max_results: int = 10) -> str:
    """List emails.

    Args:
        max_results: How many.
    """
    return "inbox"


@pytest.fixture(autouse=True)
def _reset():
    calls.clear()
    actions._registry.clear()


@pytest.mark.parametrize("name,expected", [
    ("google_send_email", True),
    ("microsoft_delete_calendar_event", True),
    ("google_append_sheet_rows", True),
    ("github_comment_issue", True),
    ("github_create_repository", True),
    ("google_list_emails", False),
    ("github_get_issue", False),
    ("microsoft_list_files", False),
])
def test_which_tools_need_confirmation(name, expected):
    assert actions.needs_confirmation(name) is expected


@pytest.mark.asyncio
async def test_acting_tool_records_instead_of_acting():
    tool = _to_langchain_tool(demo_send_email)
    actions.current_session.set("s1")
    out = await tool.ainvoke({"to": "a@b.c", "subject": "Hi", "body": "Hello"})

    assert calls == []
    assert out.startswith("ACTION_PENDING_CONFIRMATION")
    [pending] = actions.list_actions(session_id="s1")
    assert pending["tool"] == "demo_send_email"
    assert pending["args"] == {"to": "a@b.c", "subject": "Hi", "body": "Hello", "cc": ""}


@pytest.mark.asyncio
async def test_schema_the_model_sees_is_unchanged():
    tool = _to_langchain_tool(demo_send_email)
    assert set(tool.args) == {"to", "subject", "body", "cc"}
    assert "Recipient address" in str(tool.args["to"])


@pytest.mark.asyncio
async def test_reading_tool_is_not_gated():
    tool = _to_langchain_tool(demo_list_emails)
    assert await tool.ainvoke({}) == "inbox"
    assert actions.list_actions() == []


@pytest.mark.asyncio
async def test_confirm_runs_the_stored_call_exactly_once():
    tool = _to_langchain_tool(demo_send_email)
    await tool.ainvoke({"to": "a@b.c", "subject": "Hi", "body": "Hello"})
    [pending] = actions.list_actions()

    done = await actions.confirm(pending["id"])
    assert done["status"] == "done"
    assert done["result"] == "sent to a@b.c"
    assert len(calls) == 1
    with pytest.raises(ValueError):
        await actions.confirm(pending["id"])
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_cancel_runs_nothing():
    tool = _to_langchain_tool(demo_send_email)
    await tool.ainvoke({"to": "a@b.c", "subject": "Hi", "body": "Hello"})
    [pending] = actions.list_actions()
    assert actions.cancel(pending["id"])["status"] == "cancelled"
    assert calls == []
    with pytest.raises(ValueError):
        await actions.confirm(pending["id"])


@pytest.mark.asyncio
async def test_gate_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("NOVA_CONFIRM_ACTIONS", "off")
    tool = _to_langchain_tool(demo_send_email)
    assert await tool.ainvoke({"to": "a@b.c", "subject": "Hi", "body": "x"}) == "sent to a@b.c"


def test_api_confirm_flow_notes_the_outcome_in_the_session():
    from api import routes
    from api.main import create_app

    actions._registry["demo_send_email"] = demo_send_email
    actions.current_session.set("sess")
    action = actions.record("demo_send_email", {"to": "a@b.c", "subject": "s", "body": "b", "cc": ""})

    client = TestClient(create_app())
    listed = client.get("/api/v1/actions", params={"session_id": "sess"}).json()
    assert [a["id"] for a in listed["actions"]] == [action["id"]]

    resp = client.post(f"/api/v1/actions/{action['id']}/confirm")
    assert resp.status_code == 200 and resp.json()["status"] == "done"
    assert client.post(f"/api/v1/actions/{action['id']}/confirm").status_code == 409
    assert client.post("/api/v1/actions/nope/cancel").status_code == 404

    last = routes._get_session("sess")["messages"][-1]
    assert "confirmed by the user" in last.content
