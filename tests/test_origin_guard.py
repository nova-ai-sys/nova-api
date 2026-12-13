"""The API answers only to its own interface: no DNS rebinding, no cross-site writes."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.origin_guard import MAX_BODY_BYTES, host_allowed, origin_allowed


@pytest.fixture
def client():
    return TestClient(create_app())


@pytest.mark.parametrize("host", [
    "localhost", "127.0.0.1", "::1", "192.168.1.20", "10.0.0.4", "172.20.1.1",
    "nova.local", "api", "testserver",
])
def test_this_machine_and_the_home_network_are_allowed(host):
    assert host_allowed(host)


@pytest.mark.parametrize("host", ["evil.example", "8.8.8.8", "", "localhost.evil.example", "127.0.0.1.nip.io"])
def test_other_hosts_are_not(host):
    assert not host_allowed(host)


def test_a_configured_public_address_is_allowed(monkeypatch):
    monkeypatch.setenv("NOVA_PUBLIC_URL", "https://nova.example.org")
    monkeypatch.setenv("NOVA_CORS_ORIGINS", "https://a.example.com, https://b.example.com:8443")
    assert host_allowed("nova.example.org") and host_allowed("b.example.com")
    assert not host_allowed("c.example.com")


def test_a_rebound_host_is_refused(client):
    r = client.get("/health", headers={"Host": "rebind.evil.example:8000"})
    assert r.status_code == 421
    assert client.get("/health", headers={"Host": "localhost:8000"}).status_code == 200
    assert client.get("/health", headers={"Host": "[::1]:8000"}).status_code == 200
    assert client.get("/health", headers={"Host": "192.168.1.5:8000"}).status_code == 200


def test_a_cross_site_write_is_refused_and_a_local_one_is_not(client):
    evil = client.post("/api/v1/brain/reindex", headers={"Origin": "https://evil.example"})
    assert evil.status_code == 403
    assert client.post("/api/v1/brain/reviews/scan", headers={"Origin": "null"}).status_code == 403
    local = client.post("/api/v1/connections/nope/authorize", headers={"Origin": "http://localhost:5173"})
    assert local.status_code not in (403, 421)
    no_origin = client.post("/api/v1/connections/nope/authorize")
    assert no_origin.status_code not in (403, 421)


def test_reading_is_left_to_cors(client):
    assert client.get("/health", headers={"Origin": "https://evil.example"}).status_code == 200


def test_a_page_served_from_the_address_it_calls_may_write():
    assert origin_allowed("https://nova.example.org", "nova.example.org")
    assert not origin_allowed("https://evil.example", "nova.example.org")
    assert not origin_allowed("file://", "localhost")


def test_an_oversized_body_is_refused_before_it_is_read(client):
    r = client.post(
        "/api/v1/projects/x/documents",
        headers={"Content-Length": str(MAX_BODY_BYTES + 1)},
        content=b"",
    )
    assert r.status_code == 413
