"""Inbound A2A needs a bearer token; outbound calls carry the peer's token."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import create_app

TASK = {
    "jsonrpc": "2.0",
    "id": "1",
    "method": "message/send",
    "params": {"message": {"role": "user", "parts": [{"kind": "text", "text": "hi"}]}},
}


@pytest.fixture
def client(monkeypatch):
    async def answer(session_id, text):
        return "hello"

    monkeypatch.setattr("api.routes.run_turn_for_a2a", answer)
    return TestClient(create_app())


def test_inbound_a2a_is_off_without_a_token(client, monkeypatch):
    monkeypatch.delenv("NOVA_A2A_TOKEN", raising=False)
    r = client.post("/a2a", json=TASK, headers={"Authorization": "Bearer anything"})
    assert r.status_code == 403 and "NOVA_A2A_TOKEN" in r.json()["detail"]


@pytest.mark.parametrize("header", [None, "Bearer wrong", "Basic s3cret-token", "s3cret-token"])
def test_a_missing_or_wrong_token_is_refused(client, monkeypatch, header):
    monkeypatch.setenv("NOVA_A2A_TOKEN", "s3cret-token")
    headers = {"Authorization": header} if header else {}
    r = client.post("/a2a", json=TASK, headers=headers)
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"


def test_the_right_token_gets_an_answer(client, monkeypatch):
    monkeypatch.setenv("NOVA_A2A_TOKEN", "s3cret-token")
    r = client.post("/a2a", json=TASK, headers={"Authorization": "Bearer s3cret-token"})
    assert r.status_code == 200
    assert r.json()["result"]["parts"][0]["text"] == "hello"


def test_the_card_stays_public(client, monkeypatch):
    monkeypatch.delenv("NOVA_A2A_TOKEN", raising=False)
    assert client.get("/.well-known/agent-card.json").status_code == 200


@pytest.mark.asyncio
async def test_outbound_calls_send_the_token_configured_for_that_peer(monkeypatch):
    from nova_a2a import client as a2a_client

    monkeypatch.setenv(
        "NOVA_A2A_PEER_TOKENS",
        "https://acme.example=tok-acme==, http://other.example:8001=tok-other",
    )
    sent: list[dict] = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"result": {"parts": [{"kind": "text", "text": "ok"}]}}

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, json, headers):
            sent.append({"url": url, "headers": headers})
            return Response()

    import httpx

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    assert await a2a_client.send_message("https://acme.example/a2a", "hi") == "ok"
    assert await a2a_client.send_message("http://other.example:8001/a2a", "hi") == "ok"
    assert await a2a_client.send_message("https://unknown.example/a2a", "hi") == "ok"
    assert sent[0]["headers"] == {"Authorization": "Bearer tok-acme=="}
    assert sent[1]["headers"] == {"Authorization": "Bearer tok-other"}
    assert sent[2]["headers"] == {}


@pytest.fixture
def local_client(monkeypatch):
    async def answer(session_id, text):
        return "hello"

    monkeypatch.setattr("api.routes.run_turn_for_a2a", answer)
    return TestClient(create_app(), base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))


def test_a_program_on_this_computer_needs_no_token(local_client, monkeypatch):
    monkeypatch.delenv("NOVA_A2A_TOKEN", raising=False)
    r = local_client.post("/a2a", json=TASK)
    assert r.status_code == 200
    assert r.json()["result"]["parts"][0]["text"] == "hello"


@pytest.mark.parametrize(
    "headers",
    [
        {"X-Forwarded-For": "203.0.113.7"},
        {"CF-Connecting-IP": "203.0.113.7"},
        {"Host": "nova.example.com"},
    ],
)
def test_a_relayed_request_is_not_this_computer(local_client, monkeypatch, headers):
    monkeypatch.delenv("NOVA_A2A_TOKEN", raising=False)
    r = local_client.post("/a2a", json=TASK, headers=headers)
    assert r.status_code in (400, 403, 421)


def test_a_local_program_with_a_wrong_token_is_still_refused(local_client, monkeypatch):
    monkeypatch.setenv("NOVA_A2A_TOKEN", "s3cret-token")
    assert local_client.post("/a2a", json=TASK).status_code == 200
    r = local_client.post("/a2a", json=TASK, headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401
