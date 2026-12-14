"""Disconnecting revokes at the provider first (best effort), then deletes locally.

Every provider call is a fake: nothing here reaches Google or GitHub.
"""

from __future__ import annotations

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

from api import routes_connections
from connections import credentials, crypto, revoke, store
from connections.store import ServiceConnection


@pytest_asyncio.fixture
async def api(tmp_path, monkeypatch):
    from cryptography.fernet import Fernet

    monkeypatch.setenv("CONNECTIONS_DB_PATH", str(tmp_path / "connections.db"))
    monkeypatch.setenv("NOVA_ENCRYPTION_KEY", Fernet.generate_key().decode())
    for provider in ("GOOGLE", "MICROSOFT", "GITHUB"):
        for name in (f"{provider}_CLIENT_ID", f"{provider}_CLIENT_SECRET",
                     f"NOVA_{provider}_CLIENT_ID", f"NOVA_{provider}_CLIENT_SECRET"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(crypto, "_fernet", None)

    async def no_rebind() -> None:
        return None

    monkeypatch.setattr(routes_connections, "_rebind_service_tools", no_rebind)
    await store.init_connections_db()

    app = FastAPI()
    app.include_router(routes_connections.router)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


class FakeProvider:
    """Stands in for httpx.AsyncClient inside connections.revoke."""

    def __init__(self, status: int = 200, error: Exception | None = None):
        self.status = status
        self.error = error
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.timeout = kwargs.get("timeout")
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def _answer(self, **call):
        self.calls.append(call)
        if self.error:
            raise self.error
        return httpx.Response(self.status)

    async def post(self, url, data=None, headers=None):
        return await self._answer(method="POST", url=url, data=data)

    async def request(self, method, url, auth=None, json=None, headers=None):
        return await self._answer(method=method, url=url, auth=auth, json=json)


def fake_provider(monkeypatch, **kwargs) -> FakeProvider:
    fake = FakeProvider(**kwargs)
    monkeypatch.setattr(revoke.httpx, "AsyncClient", fake)
    return fake


async def connect(provider: str, **fields) -> None:
    await store.save_connection(ServiceConnection(provider=provider, **fields))


@pytest.mark.asyncio
async def test_google_is_revoked_at_google_then_deleted(api, monkeypatch):
    fake = fake_provider(monkeypatch, status=200)
    await connect("google", access_token="ya29.access", refresh_token="1//refresh")

    body = (await api.delete("/api/v1/connections/google")).json()

    assert body["disconnected"] is True and body["revoked"] is True
    assert body["revocation"] == "revoked"
    assert fake.calls == [{"method": "POST", "url": revoke.GOOGLE_REVOKE_URL, "data": {"token": "1//refresh"}}]
    assert fake.timeout == revoke.REVOKE_TIMEOUT_SECONDS
    assert await store.get_connection("google") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs", [{"status": 400}, {"error": httpx.ConnectTimeout("slow")}])
async def test_a_failed_revocation_still_deletes_locally_and_says_so(api, monkeypatch, kwargs):
    fake_provider(monkeypatch, **kwargs)
    await connect("google", access_token="ya29.access")

    body = (await api.delete("/api/v1/connections/google")).json()

    assert body["disconnected"] is True and body["revoked"] is False
    assert body["revocation"] == "failed"
    assert body["manage_url"] == "https://myaccount.google.com/permissions"
    assert await store.get_connection("google") is None


@pytest.mark.asyncio
async def test_microsoft_cannot_be_revoked_from_here(api, monkeypatch):
    fake = fake_provider(monkeypatch)
    await connect("microsoft", access_token="eyJ.access", refresh_token="M.refresh")

    body = (await api.delete("/api/v1/connections/microsoft")).json()

    assert fake.calls == []
    assert body["disconnected"] is True and body["revoked"] is False
    assert body["revocation"] == "unsupported" and body["manage_url"]


@pytest.mark.asyncio
async def test_github_with_the_users_own_app_revokes_the_grant(api, monkeypatch):
    fake = fake_provider(monkeypatch, status=204)
    await credentials.save_credentials("github", "Iv1.own", "own-secret")
    await connect("github", access_token="ghu_token", client_id="Iv1.own")

    body = (await api.delete("/api/v1/connections/github")).json()

    assert body["revoked"] is True
    call = fake.calls[0]
    assert call["method"] == "DELETE"
    assert call["url"] == "https://api.github.com/applications/Iv1.own/grant"
    assert call["auth"] == ("Iv1.own", "own-secret")
    assert call["json"] == {"access_token": "ghu_token"}


@pytest.mark.asyncio
async def test_github_through_the_built_in_client_has_no_secret_to_revoke_with(api, monkeypatch):
    monkeypatch.setenv("NOVA_GITHUB_CLIENT_ID", "gh-public")
    fake = fake_provider(monkeypatch)
    await connect("github", access_token="ghu_token", client_id="gh-public")

    body = (await api.delete("/api/v1/connections/github")).json()

    assert fake.calls == []
    assert body["disconnected"] is True and body["revocation"] == "unsupported"
    assert body["manage_url"] == "https://github.com/settings/apps/authorizations"


@pytest.mark.asyncio
async def test_nothing_connected_means_nothing_to_revoke(api, monkeypatch):
    fake = fake_provider(monkeypatch)
    body = (await api.delete("/api/v1/connections/google")).json()
    assert fake.calls == [] and body["disconnected"] is False and body["revocation"] == "none"


@pytest.mark.asyncio
async def test_revocation_never_logs_a_token(api, monkeypatch):
    fake_provider(monkeypatch, error=httpx.ConnectError("refused ya29.access"))
    logged: list[str] = []

    class Recorder:
        def __getattr__(self, _level):
            return lambda event, **fields: logged.append(f"{event} {fields}")

    monkeypatch.setattr(revoke, "logger", Recorder())
    await connect("google", access_token="ya29.access", refresh_token="1//refresh")
    await api.delete("/api/v1/connections/google")
    joined = "\n".join(logged)
    assert logged and "ya29.access" not in joined and "1//refresh" not in joined
