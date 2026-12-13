"""What may reach the API: origins (CORS) and session ids that become file names."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import create_app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("NOVA_CORS_ORIGINS", "https://nova.example.org, *")
    return TestClient(create_app())


def _preflight(client, origin):
    return client.options(
        "/health",
        headers={"Origin": origin, "Access-Control-Request-Method": "GET"},
    )


@pytest.mark.parametrize("origin", [
    "http://localhost:5173",
    "http://127.0.0.1:8000",
    "http://192.168.1.34:5173",
    "http://10.0.0.7:5173",
    "http://172.20.1.2",
    "http://macbook.local:5173",
    "https://nova.example.org",
])
def test_allowed_origins(client, origin):
    resp = _preflight(client, origin)
    assert resp.headers.get("access-control-allow-origin") == origin


@pytest.mark.parametrize("origin", [
    "https://evil.example.com",
    "http://192.168.1.34.evil.com",
    "http://172.32.0.1",
    "null",
])
def test_other_origins_are_refused(client, origin):
    resp = _preflight(client, origin)
    assert "access-control-allow-origin" not in resp.headers


@pytest.mark.parametrize("session_id", ["../settings", "../../etc/x", "a/b", "a.b", ""])
def test_session_ids_that_could_escape_the_folder_are_refused(client, session_id):
    resp = client.post("/api/v1/chat", json={"message": "hi", "session_id": session_id})
    assert resp.status_code == 422


def test_history_endpoint_refuses_a_bad_id(client):
    assert client.get("/api/v1/chat/history/a..b").status_code == 400


def test_session_path_guard():
    from api import routes

    with pytest.raises(ValueError):
        routes._session_path("../../x")
    assert routes._session_path("a2a:abc-123").name == "a2a:abc-123.json"
