"""Tests for one-click sign-in: PKCE public clients and the GitHub device flow.

Every provider call is faked -- nothing here reaches Google, Microsoft or
GitHub.  ``FakeHttp`` stands in for ``httpx.AsyncClient`` and records each
request, so the tests can assert on exactly what would have gone out (above
all: that no client secret does when there is none).
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import re
from urllib.parse import parse_qs, urlparse

import aiosqlite
import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

from api import routes_connections
from connections import credentials, crypto, device, oauth, store
from connections.oauth import OAuthError, build_authorize_url, consume_state, exchange_code
from connections.store import ServiceConnection

GITHUB_TOKEN_URL = "https://github.com/login/oauth/access_token"
GITHUB_DEVICE_URL = "https://github.com/login/device/code"


class FakeResponse:
    def __init__(self, payload, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.text = "<raw body that must never be surfaced>"

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("error", request=None, response=None)


class FakeHttp:
    """Scripted replacement for ``httpx.AsyncClient``.

    ``responses`` maps a URL to a list of answers handed out in order (the
    last one repeats).  An answer may be a payload, a ``FakeResponse`` or an
    exception to raise.
    """

    def __init__(self, responses: dict):
        self.responses = {url: list(answers) for url, answers in responses.items()}
        self.requests: list[dict] = []

    def __call__(self, *args, **kwargs):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def _answer(self, method: str, url: str, **kwargs):
        self.requests.append({"method": method, "url": url, **kwargs})
        queue = self.responses.get(url)
        if not queue:
            raise AssertionError(f"unexpected HTTP call: {method} {url}")
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, FakeResponse) else FakeResponse(answer)

    async def post(self, url, data=None, headers=None):
        return self._answer("POST", url, data=dict(data or {}), headers=headers)

    async def get(self, url, headers=None):
        return self._answer("GET", url, headers=headers)

    def posts_to(self, url: str) -> list[dict]:
        return [r["data"] for r in self.requests if r["method"] == "POST" and r["url"] == url]


@pytest.fixture
def fake_http(monkeypatch):
    """Install a ``FakeHttp`` for both flows and return a function to script it."""

    def install(responses: dict) -> FakeHttp:
        fake = FakeHttp(responses)
        monkeypatch.setattr(oauth.httpx, "AsyncClient", fake)
        monkeypatch.setattr(device.httpx, "AsyncClient", fake)
        return fake

    return install


@pytest_asyncio.fixture
async def signin_env(tmp_path, monkeypatch):
    """A fresh install: empty database, known key, no credentials anywhere."""
    from cryptography.fernet import Fernet

    monkeypatch.setenv("CONNECTIONS_DB_PATH", str(tmp_path / "connections.db"))
    monkeypatch.setenv("NOVA_ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.setenv("NOVA_PUBLIC_URL", "http://localhost:5173")
    for provider in ("GOOGLE", "MICROSOFT", "GITHUB"):
        for name in (
            f"{provider}_CLIENT_ID",
            f"{provider}_CLIENT_SECRET",
            f"NOVA_{provider}_CLIENT_ID",
            f"NOVA_{provider}_CLIENT_SECRET",
        ):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("MICROSOFT_TENANT_ID", raising=False)
    monkeypatch.delenv("NOVA_GITHUB_APP_SLUG", raising=False)
    monkeypatch.setattr(crypto, "_fernet", None)
    monkeypatch.setattr(oauth, "_pending", {})
    monkeypatch.setattr(device, "_flows", {})

    # Rebinding the agent's tools would import the whole agent graph.
    async def no_rebind() -> None:
        return None

    monkeypatch.setattr(routes_connections, "_rebind_service_tools", no_rebind)

    await store.init_connections_db()
    yield
    for flow in list(device._flows.values()):
        if flow.task is not None and not flow.task.done():
            flow.task.cancel()
    monkeypatch.setattr(crypto, "_fernet", None)


@pytest_asyncio.fixture
async def api(signin_env):
    """An HTTP client bound to just the connections router."""
    app = FastAPI()
    app.include_router(routes_connections.router)
    transport = httpx.ASGITransport(app=app)
    # Constructed before any test swaps ``httpx.AsyncClient`` for the fake.
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.fixture
def instant_sleep(monkeypatch):
    """Make the device poller's waits immediate, recording what it asked for."""
    waits: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(seconds: float) -> None:
        waits.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(device, "_sleep", fake_sleep)
    return waits


async def _wait_for_flow(provider: str = "github") -> None:
    """Let the background poller run to completion."""
    flow = device._flows.get((provider, store.LOCAL_USER_ID))
    if flow is not None and flow.task is not None:
        await asyncio.wait_for(asyncio.shield(flow.task), timeout=5)


def _query(url: str) -> dict:
    return {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}


# ── sign_in and precedence ───────────────────────────────────

@pytest.mark.asyncio
async def test_fresh_install_without_builtin_ids_requires_setup(api):
    body = (await api.get("/api/v1/connections")).json()

    assert {c["provider"]: c["sign_in"] for c in body["connections"]} == {
        "google": "setup_required",
        "microsoft": "setup_required",
        "github": "setup_required",
    }
    assert all(c["configured"] is False for c in body["connections"])


@pytest.mark.asyncio
async def test_builtin_ids_report_pkce_and_device(api, monkeypatch):
    monkeypatch.setenv("NOVA_GOOGLE_CLIENT_ID", "g-public")
    monkeypatch.setenv("NOVA_MICROSOFT_CLIENT_ID", "m-public")
    monkeypatch.setenv("NOVA_GITHUB_CLIENT_ID", "gh-public")

    body = (await api.get("/api/v1/connections")).json()
    by_provider = {c["provider"]: c for c in body["connections"]}

    assert by_provider["google"]["sign_in"] == "pkce"
    assert by_provider["microsoft"]["sign_in"] == "pkce"
    assert by_provider["github"]["sign_in"] == "device"
    assert by_provider["github"]["configured"] is True
    assert by_provider["github"]["credentials_source"] == "builtin"


def test_repository_ships_no_client_secret():
    """Built-in clients carry an id at most -- there is no secret constant."""
    from connections import providers

    assert not [name for name in dir(providers) if "SECRET" in name.upper()]
    # Microsoft public clients must never be able to pick a secret up.
    assert providers.MICROSOFT.public_client_secret_env == ""
    assert providers.GITHUB.public_client_secret_env == ""


@pytest.mark.asyncio
async def test_user_supplied_credentials_take_precedence(signin_env, monkeypatch):
    monkeypatch.setenv("NOVA_GOOGLE_CLIENT_ID", "g-public")

    builtin = await credentials.get_credentials("google")
    assert (builtin.client_id, builtin.source, builtin.is_public) == ("g-public", "builtin", True)

    monkeypatch.setenv("GOOGLE_CLIENT_ID", "env-id")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "env-secret")
    assert (await credentials.get_credentials("google")).source == "environment"

    await credentials.save_credentials("google", "db-id", "db-secret")
    own = await credentials.get_credentials("google")
    assert (own.client_id, own.source, own.is_public) == ("db-id", "database", False)


@pytest.mark.asyncio
async def test_own_github_app_keeps_the_redirect_flow(api, monkeypatch):
    """A registered GitHub App wins over the built-in device client."""
    monkeypatch.setenv("NOVA_GITHUB_CLIENT_ID", "gh-public")
    await credentials.save_credentials("github", "own-app", "own-secret")

    body = (await api.get("/api/v1/connections")).json()
    github = next(c for c in body["connections"] if c["provider"] == "github")
    assert github["sign_in"] == "pkce"
    assert github["credentials_source"] == "database"

    assert (await api.post("/api/v1/connections/github/device")).status_code == 409
    authorised = await api.post("/api/v1/connections/github/authorize")
    assert _query(authorised.json()["authorize_url"])["client_id"] == "own-app"


@pytest.mark.asyncio
async def test_builtin_microsoft_honours_tenant_override(signin_env, monkeypatch):
    monkeypatch.setenv("NOVA_MICROSOFT_CLIENT_ID", "m-public")
    assert (await credentials.get_credentials("microsoft")).tenant_id == "common"

    monkeypatch.setenv("MICROSOFT_TENANT_ID", "contoso.onmicrosoft.com")
    url, _ = await build_authorize_url("microsoft")
    assert url.startswith("https://login.microsoftonline.com/contoso.onmicrosoft.com/")


# ── PKCE ─────────────────────────────────────────────────────

def test_code_challenge_matches_rfc7636_test_vector():
    # RFC 7636, appendix B.
    verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    assert oauth.code_challenge_for(verifier) == "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"


def test_code_verifier_is_valid_and_unique():
    verifiers = {oauth.generate_code_verifier() for _ in range(50)}

    assert len(verifiers) == 50
    for verifier in verifiers:
        assert re.fullmatch(r"[A-Za-z0-9\-._~]{43,128}", verifier)


@pytest.mark.asyncio
async def test_authorize_url_carries_s256_challenge_not_the_verifier(signin_env, monkeypatch):
    monkeypatch.setenv("NOVA_GOOGLE_CLIENT_ID", "g-public")

    url, state = await build_authorize_url("google")
    params = _query(url)
    pending = oauth._pending[state]

    assert params["client_id"] == "g-public"
    assert params["code_challenge_method"] == "S256"
    expected = base64.urlsafe_b64encode(
        hashlib.sha256(pending.code_verifier.encode()).digest()
    ).rstrip(b"=").decode()
    assert params["code_challenge"] == expected
    # The verifier stays server-side; neither it nor any secret is in the URL.
    assert pending.code_verifier not in url
    assert "client_secret" not in params
    assert params["redirect_uri"] == "http://localhost:5173/api/v1/connections/google/callback"


@pytest.mark.asyncio
async def test_each_flow_gets_its_own_verifier_and_state(signin_env, monkeypatch):
    monkeypatch.setenv("NOVA_GOOGLE_CLIENT_ID", "g-public")

    _, first = await build_authorize_url("google")
    _, second = await build_authorize_url("google")

    assert first != second
    assert oauth._pending[first].code_verifier != oauth._pending[second].code_verifier


@pytest.mark.asyncio
async def test_authorize_response_never_exposes_the_verifier(api, monkeypatch):
    monkeypatch.setenv("NOVA_MICROSOFT_CLIENT_ID", "m-public")

    resp = await api.post("/api/v1/connections/microsoft/authorize")
    (pending,) = oauth._pending.values()

    assert resp.status_code == 200
    assert resp.json()["authorize_url"].startswith(
        "https://login.microsoftonline.com/common/oauth2/v2.0/authorize?"
    )
    assert pending.code_verifier not in resp.text


@pytest.mark.asyncio
async def test_redirect_uri_is_never_taken_from_the_request(api, monkeypatch):
    monkeypatch.setenv("NOVA_GOOGLE_CLIENT_ID", "g-public")

    resp = await api.post(
        "/api/v1/connections/google/authorize",
        params={"redirect_uri": "https://evil.example/cb", "lang": "en"},
        headers={"Host": "evil.example", "X-Forwarded-Host": "evil.example"},
    )

    assert _query(resp.json()["authorize_url"])["redirect_uri"] == (
        "http://localhost:5173/api/v1/connections/google/callback"
    )


@pytest.mark.asyncio
async def test_authorize_without_any_client_is_rejected(api):
    resp = await api.post("/api/v1/connections/google/authorize")

    assert resp.status_code == 400
    assert "not set up" in resp.json()["detail"]


# ── Callback: state and code exchange ────────────────────────

@pytest.mark.asyncio
async def test_public_client_exchange_sends_verifier_and_no_secret(api, fake_http, monkeypatch):
    monkeypatch.setenv("NOVA_MICROSOFT_CLIENT_ID", "m-public")
    token_url = "https://login.microsoftonline.com/common/oauth2/v2.0/token"
    http = fake_http(
        {
            token_url: [{"access_token": "at-1", "refresh_token": "rt-1", "expires_in": 3600}],
            "https://graph.microsoft.com/v1.0/me": [
                {"mail": "user@example.com", "displayName": "Example User"}
            ],
        }
    )

    url, state = await build_authorize_url("microsoft")
    verifier = oauth._pending[state].code_verifier
    resp = await api.get(
        "/api/v1/connections/microsoft/callback", params={"code": "the-code", "state": state}
    )

    assert resp.status_code == 200
    assert "ok: true" in resp.text
    (sent,) = http.posts_to(token_url)
    assert sent == {
        "client_id": "m-public",
        "code": "the-code",
        "grant_type": "authorization_code",
        "redirect_uri": "http://localhost:5173/api/v1/connections/microsoft/callback",
        "code_verifier": verifier,
    }
    assert "client_secret" not in sent
    # The verifier that went out hashes to the challenge in the URL.
    assert oauth.code_challenge_for(sent["code_verifier"]) == _query(url)["code_challenge"]

    conn = await store.get_connection("microsoft")
    assert (conn.access_token, conn.refresh_token, conn.client_id) == ("at-1", "rt-1", "m-public")
    # Tokens never appear on the page the popup lands on.
    assert "at-1" not in resp.text and "rt-1" not in resp.text


@pytest.mark.asyncio
async def test_google_optional_desktop_secret_is_sent_only_when_configured(
    signin_env, fake_http, monkeypatch
):
    monkeypatch.setenv("NOVA_GOOGLE_CLIENT_ID", "g-public")
    token_url = "https://oauth2.googleapis.com/token"
    http = fake_http(
        {
            token_url: [{"access_token": "at", "expires_in": 3600}],
            "https://openidconnect.googleapis.com/v1/userinfo": [{"email": "u@example.com"}],
        }
    )

    _, state = await build_authorize_url("google")
    pending = consume_state(state)
    await exchange_code(
        "google", "c1", code_verifier=pending.code_verifier, client_id=pending.client_id
    )
    assert "client_secret" not in http.posts_to(token_url)[0]

    monkeypatch.setenv("NOVA_GOOGLE_CLIENT_SECRET", "desktop-not-confidential")
    _, state = await build_authorize_url("google")
    pending = consume_state(state)
    await exchange_code(
        "google", "c2", code_verifier=pending.code_verifier, client_id=pending.client_id
    )
    second = http.posts_to(token_url)[1]
    assert second["client_secret"] == "desktop-not-confidential"
    assert second["code_verifier"] == pending.code_verifier


@pytest.mark.asyncio
async def test_confidential_client_still_sends_its_secret_with_pkce(
    signin_env, fake_http, monkeypatch
):
    """Bring-your-own-app keeps working: the secret goes out, PKCE on top."""
    await credentials.save_credentials("google", "own-id", "own-secret")
    token_url = "https://oauth2.googleapis.com/token"
    http = fake_http(
        {
            token_url: [{"access_token": "at", "refresh_token": "rt", "expires_in": 3600}],
            "https://openidconnect.googleapis.com/v1/userinfo": [{"email": "u@example.com"}],
        }
    )

    _, state = await build_authorize_url("google")
    pending = consume_state(state)
    conn = await exchange_code(
        "google", "c", code_verifier=pending.code_verifier, client_id=pending.client_id
    )

    (sent,) = http.posts_to(token_url)
    assert sent["client_id"] == "own-id"
    assert sent["client_secret"] == "own-secret"
    assert sent["code_verifier"] == pending.code_verifier
    assert conn.client_id == "own-id"


@pytest.mark.asyncio
async def test_public_client_exchange_refuses_to_run_without_a_verifier(
    signin_env, fake_http, monkeypatch
):
    monkeypatch.setenv("NOVA_MICROSOFT_CLIENT_ID", "m-public")
    http = fake_http({})

    with pytest.raises(OAuthError, match="PKCE"):
        await exchange_code("microsoft", "code", client_id="m-public")
    assert http.requests == []


@pytest.mark.asyncio
async def test_callback_with_unknown_state_is_rejected(api, fake_http, monkeypatch):
    monkeypatch.setenv("NOVA_GOOGLE_CLIENT_ID", "g-public")
    http = fake_http({})
    _, state = await build_authorize_url("google")

    resp = await api.get(
        "/api/v1/connections/google/callback",
        params={"code": "attacker-code", "state": state[:-1] + ("A" if state[-1] != "A" else "B")},
    )

    assert "ok: false" in resp.text
    assert http.requests == []  # the code was never sent anywhere
    assert await store.get_connection("google") is None


@pytest.mark.asyncio
async def test_callback_state_cannot_be_replayed(api, fake_http, monkeypatch):
    monkeypatch.setenv("NOVA_GOOGLE_CLIENT_ID", "g-public")
    token_url = "https://oauth2.googleapis.com/token"
    http = fake_http(
        {
            token_url: [{"access_token": "at", "expires_in": 3600}],
            "https://openidconnect.googleapis.com/v1/userinfo": [{"email": "u@example.com"}],
        }
    )
    _, state = await build_authorize_url("google")

    first = await api.get(
        "/api/v1/connections/google/callback", params={"code": "c", "state": state}
    )
    replay = await api.get(
        "/api/v1/connections/google/callback", params={"code": "c", "state": state}
    )

    assert "ok: true" in first.text
    assert "ok: false" in replay.text
    assert len(http.posts_to(token_url)) == 1


@pytest.mark.asyncio
async def test_state_is_bound_to_its_provider(api, fake_http, monkeypatch):
    """A state issued for Google cannot complete a Microsoft callback."""
    monkeypatch.setenv("NOVA_GOOGLE_CLIENT_ID", "g-public")
    monkeypatch.setenv("NOVA_MICROSOFT_CLIENT_ID", "m-public")
    http = fake_http({})
    _, state = await build_authorize_url("google")

    resp = await api.get(
        "/api/v1/connections/microsoft/callback", params={"code": "c", "state": state}
    )

    assert "ok: false" in resp.text
    assert http.requests == []
    # ...and it is spent: it cannot be retried against the right provider.
    assert consume_state(state) is None


@pytest.mark.asyncio
async def test_state_expires(signin_env, monkeypatch):
    monkeypatch.setenv("NOVA_GOOGLE_CLIENT_ID", "g-public")
    _, state = await build_authorize_url("google")

    oauth._pending[state].created_at -= oauth._STATE_TTL_SECONDS + 1

    assert consume_state(state) is None


@pytest.mark.asyncio
async def test_provider_error_on_callback_spends_the_state(api, monkeypatch):
    monkeypatch.setenv("NOVA_GOOGLE_CLIENT_ID", "g-public")
    _, state = await build_authorize_url("google")

    resp = await api.get(
        "/api/v1/connections/google/callback",
        params={"error": "access_denied", "error_description": "<script>x</script>", "state": state},
    )

    assert "ok: false" in resp.text
    assert "<script>x</script>" not in resp.text  # escaped, never reflected raw
    assert consume_state(state) is None


def test_state_comparison_is_constant_time(monkeypatch):
    """Lookups go through ``hmac.compare_digest``, not a dict hit or ``==``."""
    monkeypatch.setattr(oauth, "_pending", {})
    calls: list[tuple] = []
    real = oauth.hmac.compare_digest

    def spy(a, b):
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(oauth.hmac, "compare_digest", spy)
    state = oauth.issue_state("google")
    other = oauth.issue_state("google")

    assert consume_state("x" * len(state)) is None
    assert len(calls) == 2  # every pending value is compared, no early exit
    assert consume_state(state) is not None
    assert consume_state("") is None
    assert consume_state("ñ-not-ascii") is None
    assert other in oauth._pending


def test_pending_states_are_bounded(monkeypatch):
    monkeypatch.setattr(oauth, "_pending", {})
    first = oauth.issue_state("google")
    for _ in range(oauth._MAX_PENDING + 5):
        oauth.issue_state("google")

    assert len(oauth._pending) == oauth._MAX_PENDING
    assert consume_state(first) is None


@pytest.mark.asyncio
async def test_token_error_does_not_surface_the_raw_body(signin_env, fake_http, monkeypatch):
    monkeypatch.setenv("NOVA_MICROSOFT_CLIENT_ID", "m-public")
    fake_http(
        {
            "https://login.microsoftonline.com/common/oauth2/v2.0/token": [
                FakeResponse({"unexpected": "shape"}, status_code=500)
            ]
        }
    )

    with pytest.raises(OAuthError) as raised:
        await exchange_code("microsoft", "c", code_verifier="v" * 43, client_id="m-public")
    assert "raw body" not in str(raised.value)
    assert "HTTP 500" in str(raised.value)


# ── Refresh ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_refresh_for_public_client_sends_no_secret(signin_env, fake_http, monkeypatch):
    monkeypatch.setenv("NOVA_MICROSOFT_CLIENT_ID", "m-public")
    token_url = "https://login.microsoftonline.com/common/oauth2/v2.0/token"
    http = fake_http(
        {token_url: [{"access_token": "at-2", "refresh_token": "rt-2", "expires_in": 3600}]}
    )
    await store.save_connection(
        ServiceConnection(
            provider="microsoft",
            access_token="at-1",
            refresh_token="rt-1",
            expires_at=0,
            client_id="m-public",
        )
    )

    assert await store.get_access_token("microsoft") == "at-2"

    (sent,) = http.posts_to(token_url)
    assert sent == {
        "client_id": "m-public",
        "refresh_token": "rt-1",
        "grant_type": "refresh_token",
    }
    conn = await store.get_connection("microsoft")
    assert (conn.access_token, conn.refresh_token) == ("at-2", "rt-2")  # rotated token kept


@pytest.mark.asyncio
async def test_refresh_uses_the_client_that_issued_the_tokens(signin_env, fake_http, monkeypatch):
    """Registering one's own app later must not break a built-in connection."""
    monkeypatch.setenv("NOVA_GOOGLE_CLIENT_ID", "g-public")
    token_url = "https://oauth2.googleapis.com/token"
    http = fake_http({token_url: [{"access_token": "fresh", "expires_in": 3600}]})
    await store.save_connection(
        ServiceConnection(
            provider="google",
            access_token="old",
            refresh_token="rt",
            expires_at=0,
            client_id="g-public",
        )
    )
    await credentials.save_credentials("google", "own-id", "own-secret")

    assert await store.get_access_token("google") == "fresh"

    (sent,) = http.posts_to(token_url)
    assert sent["client_id"] == "g-public"
    assert "client_secret" not in sent


@pytest.mark.asyncio
async def test_existing_connection_keeps_refreshing_after_the_update(
    signin_env, fake_http, monkeypatch
):
    """A database from before this change: no ``client_id`` column at all."""
    db_path = store.get_db_path()
    async with aiosqlite.connect(db_path) as db:
        await db.execute("DROP TABLE service_connections")
        await db.execute(
            """
            CREATE TABLE service_connections (
                user_id TEXT NOT NULL, provider TEXT NOT NULL,
                account_email TEXT, account_name TEXT,
                access_token TEXT NOT NULL, refresh_token TEXT,
                expires_at REAL, scopes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, provider)
            )
            """
        )
        await db.execute(
            "INSERT INTO service_connections "
            "(user_id, provider, account_email, access_token, refresh_token, expires_at) "
            "VALUES ('local', 'google', 'old@example.com', ?, ?, 0)",
            (crypto.encrypt("legacy-access"), crypto.encrypt("legacy-refresh")),
        )
        await db.commit()
    store._migrated.discard(db_path)
    await credentials.save_credentials("google", "own-id", "own-secret")
    # A built-in id appearing with the update must not hijack the old connection.
    monkeypatch.setenv("NOVA_GOOGLE_CLIENT_ID", "g-public")

    # Readable before the migration has run (standalone MCP servers)...
    legacy = await store.get_connection("google")
    assert (legacy.access_token, legacy.client_id) == ("legacy-access", None)

    # ...and migrated in place by the next start-up, keeping the row.
    await store.init_connections_db()
    token_url = "https://oauth2.googleapis.com/token"
    http = fake_http({token_url: [{"access_token": "renewed", "expires_in": 3600}]})

    assert await store.get_access_token("google") == "renewed"

    (sent,) = http.posts_to(token_url)
    assert (sent["client_id"], sent["client_secret"]) == ("own-id", "own-secret")
    conn = await store.get_connection("google")
    assert conn.account_email == "old@example.com"
    assert conn.refresh_token == "legacy-refresh"
    assert conn.client_id == "own-id"  # recorded from now on


@pytest.mark.asyncio
async def test_refresh_gives_up_when_the_issuing_client_is_gone(signin_env, fake_http):
    http = fake_http({})
    await store.save_connection(
        ServiceConnection(
            provider="google",
            access_token="old",
            refresh_token="rt",
            expires_at=0,
            client_id="no-longer-configured",
        )
    )

    assert await store.get_access_token("google") is None
    assert http.requests == []


@pytest.mark.asyncio
async def test_clearing_own_credentials_keeps_builtin_connections(api, monkeypatch):
    monkeypatch.setenv("NOVA_GOOGLE_CLIENT_ID", "g-public")
    await credentials.save_credentials("google", "own-id", "own-secret")
    await store.save_connection(
        ServiceConnection(provider="google", access_token="t", client_id="g-public")
    )

    resp = await api.delete("/api/v1/connections/google/credentials")

    assert resp.json() == {"provider": "google", "deleted": True, "connections_dropped": 0}
    assert await store.get_connection("google") is not None


@pytest.mark.asyncio
async def test_clearing_own_credentials_drops_the_connections_they_issued(api):
    await credentials.save_credentials("google", "own-id", "own-secret")
    await store.save_connection(
        ServiceConnection(provider="google", access_token="t", client_id="own-id")
    )
    await store.save_connection(ServiceConnection(provider="github", access_token="t"))

    resp = await api.delete("/api/v1/connections/google/credentials")

    assert resp.json()["connections_dropped"] == 1
    assert await store.get_connection("google") is None
    assert await store.get_connection("github") is not None


# ── GitHub device flow ───────────────────────────────────────

_DEVICE_CODE = {
    "device_code": "dc-secret-3584d83530557fdd1f46af8289938c8ef79f9dc5",
    "user_code": "WDJB-MJHT",
    "verification_uri": "https://github.com/login/device",
    "expires_in": 900,
    "interval": 5,
}
_GITHUB_USER = {"https://api.github.com/user": [{"login": "octocat", "email": None}]}


@pytest.mark.asyncio
async def test_device_flow_happy_path(api, fake_http, instant_sleep, monkeypatch):
    monkeypatch.setenv("NOVA_GITHUB_CLIENT_ID", "gh-public")
    http = fake_http(
        {
            GITHUB_DEVICE_URL: [_DEVICE_CODE],
            GITHUB_TOKEN_URL: [
                {"error": "authorization_pending"},
                {"error": "authorization_pending"},
                {"access_token": "gho_token", "token_type": "bearer", "scope": "repo,read:user"},
            ],
            **_GITHUB_USER,
        }
    )

    started = await api.post("/api/v1/connections/github/device")

    assert started.status_code == 200
    assert started.json() == {
        "user_code": "WDJB-MJHT",
        "verification_uri": "https://github.com/login/device",
        "expires_in": 900,
        "interval": 5,
    }
    # The device code is the secret half: it never reaches the UI.
    assert _DEVICE_CODE["device_code"] not in started.text
    assert (await api.get("/api/v1/connections/github/device/status")).json()["status"] in (
        "pending",
        "connected",
    )

    await _wait_for_flow()

    status = await api.get("/api/v1/connections/github/device/status")
    assert status.json() == {"status": "connected", "error": None}
    assert _DEVICE_CODE["device_code"] not in status.text

    assert http.posts_to(GITHUB_DEVICE_URL) == [
        {"client_id": "gh-public", "scope": "repo read:user user:email"}
    ]
    polls = http.posts_to(GITHUB_TOKEN_URL)
    assert len(polls) == 3
    assert all(
        poll
        == {
            "client_id": "gh-public",
            "device_code": _DEVICE_CODE["device_code"],
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
        }
        for poll in polls
    )
    assert instant_sleep == [5, 5, 5]  # waited the stated interval before every poll

    conn = await store.get_connection("github")
    assert (conn.access_token, conn.account_name, conn.client_id) == (
        "gho_token",
        "octocat",
        "gh-public",
    )
    assert conn.scopes == "repo read:user"
    # Nothing secret outlives the flow in memory.
    assert device._flows[("github", "local")].device_code is None

    listed = (await api.get("/api/v1/connections")).json()["connections"]
    assert next(c for c in listed if c["provider"] == "github")["connected"] is True


@pytest.mark.asyncio
async def test_device_flow_slows_down_when_asked(api, fake_http, instant_sleep, monkeypatch):
    monkeypatch.setenv("NOVA_GITHUB_CLIENT_ID", "gh-public")
    fake_http(
        {
            GITHUB_DEVICE_URL: [_DEVICE_CODE],
            GITHUB_TOKEN_URL: [
                {"error": "slow_down", "interval": 12},
                {"error": "slow_down"},  # no interval named: back off by the standard step
                {"error": "authorization_pending"},
                {"access_token": "gho_token", "scope": ""},
            ],
            **_GITHUB_USER,
        }
    )

    await api.post("/api/v1/connections/github/device")
    await _wait_for_flow()

    assert instant_sleep == [5, 12, 17, 17]
    assert (await api.get("/api/v1/connections/github/device/status")).json()["status"] == (
        "connected"
    )


@pytest.mark.asyncio
async def test_device_flow_reports_expired_token(api, fake_http, instant_sleep, monkeypatch):
    monkeypatch.setenv("NOVA_GITHUB_CLIENT_ID", "gh-public")
    http = fake_http(
        {
            GITHUB_DEVICE_URL: [_DEVICE_CODE],
            GITHUB_TOKEN_URL: [{"error": "authorization_pending"}, {"error": "expired_token"}],
        }
    )

    await api.post("/api/v1/connections/github/device")
    await _wait_for_flow()

    assert (await api.get("/api/v1/connections/github/device/status")).json()["status"] == (
        "expired"
    )
    assert len(http.posts_to(GITHUB_TOKEN_URL)) == 2  # polling stopped
    assert await store.get_connection("github") is None


@pytest.mark.asyncio
async def test_device_flow_expires_on_its_own_deadline(api, fake_http, instant_sleep, monkeypatch):
    """Even if GitHub never says so, polling stops when the code runs out."""
    monkeypatch.setenv("NOVA_GITHUB_CLIENT_ID", "gh-public")
    http = fake_http(
        {
            GITHUB_DEVICE_URL: [{**_DEVICE_CODE, "expires_in": 1}],
            GITHUB_TOKEN_URL: [{"error": "authorization_pending"}],
        }
    )

    await api.post("/api/v1/connections/github/device")
    device._flows[("github", "local")].expires_at = 0
    await _wait_for_flow()

    assert device.get_device_status("github").status == "expired"
    assert http.posts_to(GITHUB_TOKEN_URL) == []


@pytest.mark.asyncio
async def test_device_flow_reports_denied(api, fake_http, instant_sleep, monkeypatch):
    monkeypatch.setenv("NOVA_GITHUB_CLIENT_ID", "gh-public")
    fake_http(
        {
            GITHUB_DEVICE_URL: [_DEVICE_CODE],
            GITHUB_TOKEN_URL: [{"error": "access_denied"}],
        }
    )

    await api.post("/api/v1/connections/github/device")
    await _wait_for_flow()

    assert (await api.get("/api/v1/connections/github/device/status")).json() == {
        "status": "denied",
        "error": None,
    }
    assert await store.get_connection("github") is None


@pytest.mark.asyncio
async def test_device_flow_survives_a_network_blip(api, fake_http, instant_sleep, monkeypatch):
    monkeypatch.setenv("NOVA_GITHUB_CLIENT_ID", "gh-public")
    fake_http(
        {
            GITHUB_DEVICE_URL: [_DEVICE_CODE],
            GITHUB_TOKEN_URL: [
                httpx.ConnectError("boom"),
                {"access_token": "gho_token", "scope": "repo"},
            ],
            **_GITHUB_USER,
        }
    )

    await api.post("/api/v1/connections/github/device")
    await _wait_for_flow()

    assert device.get_device_status("github").status == "connected"


@pytest.mark.asyncio
async def test_device_flow_unexpected_error_ends_as_expired_with_reason(
    api, fake_http, instant_sleep, monkeypatch
):
    monkeypatch.setenv("NOVA_GITHUB_CLIENT_ID", "gh-public")
    fake_http(
        {
            GITHUB_DEVICE_URL: [_DEVICE_CODE],
            GITHUB_TOKEN_URL: [{"error": "incorrect_device_code"}],
        }
    )

    await api.post("/api/v1/connections/github/device")
    await _wait_for_flow()

    assert (await api.get("/api/v1/connections/github/device/status")).json() == {
        "status": "expired",
        "error": "incorrect_device_code",
    }


@pytest.mark.asyncio
async def test_device_status_without_a_flow_is_expired(api):
    resp = await api.get("/api/v1/connections/github/device/status")

    assert resp.json() == {"status": "expired", "error": None}


@pytest.mark.asyncio
async def test_device_flow_requires_a_builtin_client(api, fake_http):
    http = fake_http({})

    resp = await api.post("/api/v1/connections/github/device")

    assert resp.status_code == 400
    assert http.requests == []


@pytest.mark.asyncio
async def test_device_start_failure_is_reported_without_the_body(api, fake_http, monkeypatch):
    monkeypatch.setenv("NOVA_GITHUB_CLIENT_ID", "gh-public")
    fake_http({GITHUB_DEVICE_URL: [{"error": "device_flow_disabled"}]})

    resp = await api.post("/api/v1/connections/github/device")

    assert resp.status_code == 502
    assert "device_flow_disabled" in resp.json()["detail"]
    assert device._flows == {}


@pytest.mark.asyncio
async def test_device_flow_rejects_a_foreign_verification_address(api, fake_http, monkeypatch):
    """The UI opens what we return, so it must be GitHub's own page."""
    monkeypatch.setenv("NOVA_GITHUB_CLIENT_ID", "gh-public")
    fake_http(
        {GITHUB_DEVICE_URL: [{**_DEVICE_CODE, "verification_uri": "https://evil.example/device"}]}
    )

    resp = await api.post("/api/v1/connections/github/device")

    assert resp.status_code == 502
    assert device._flows == {}


@pytest.mark.asyncio
async def test_restarting_the_device_flow_abandons_the_previous_code(
    api, fake_http, monkeypatch
):
    monkeypatch.setenv("NOVA_GITHUB_CLIENT_ID", "gh-public")
    fake_http(
        {
            GITHUB_DEVICE_URL: [_DEVICE_CODE, {**_DEVICE_CODE, "device_code": "dc-second"}],
            GITHUB_TOKEN_URL: [{"error": "authorization_pending"}],
        }
    )
    # Real sleeps here: both pollers are parked for the whole test.
    await api.post("/api/v1/connections/github/device")
    first = device._flows[("github", "local")]
    await api.post("/api/v1/connections/github/device")
    second = device._flows[("github", "local")]
    await asyncio.sleep(0)

    assert first is not second
    assert first.device_code is None
    assert first.task.cancelled() or first.task.done()
    assert second.device_code == "dc-second"


@pytest.mark.asyncio
async def test_disconnect_cancels_a_pending_device_flow(api, fake_http, monkeypatch):
    monkeypatch.setenv("NOVA_GITHUB_CLIENT_ID", "gh-public")
    fake_http(
        {GITHUB_DEVICE_URL: [_DEVICE_CODE], GITHUB_TOKEN_URL: [{"error": "authorization_pending"}]}
    )
    await api.post("/api/v1/connections/github/device")
    flow = device._flows[("github", "local")]

    await api.delete("/api/v1/connections/github")
    await asyncio.sleep(0)

    assert flow.task.cancelled() or flow.task.done()
    assert flow.device_code is None
    assert (await api.get("/api/v1/connections/github/device/status")).json()["status"] == (
        "expired"
    )


@pytest.mark.asyncio
async def test_authorize_is_refused_for_a_device_provider(api, monkeypatch):
    monkeypatch.setenv("NOVA_GITHUB_CLIENT_ID", "gh-public")

    resp = await api.post("/api/v1/connections/github/authorize")

    assert resp.status_code == 409
    with pytest.raises(OAuthError, match="device code"):
        await build_authorize_url("github")


@pytest.mark.asyncio
async def test_device_flow_keeps_secrets_out_of_the_logs(
    api, fake_http, instant_sleep, monkeypatch
):
    """Neither the device code nor any token is handed to the logger."""
    monkeypatch.setenv("NOVA_GITHUB_CLIENT_ID", "gh-public")
    logged: list[str] = []

    class Recorder:
        def __getattr__(self, _level):
            return lambda event, **fields: logged.append(f"{event} {fields}")

    for module in (device, oauth, store, routes_connections):
        monkeypatch.setattr(module, "logger", Recorder())
    fake_http(
        {
            GITHUB_DEVICE_URL: [_DEVICE_CODE],
            GITHUB_TOKEN_URL: [
                {"error": "authorization_pending"},
                {"access_token": "gho_token", "refresh_token": "ghr_refresh", "scope": "repo"},
            ],
            **_GITHUB_USER,
        }
    )

    await api.post("/api/v1/connections/github/device")
    await _wait_for_flow()

    assert logged  # the flow did log its milestones
    joined = "\n".join(logged)
    for secret in (_DEVICE_CODE["device_code"], "gho_token", "ghr_refresh"):
        assert secret not in joined


@pytest.mark.asyncio
async def test_disconnect_ignores_the_case_of_the_provider_name(api):
    resp = await api.delete("/api/v1/connections/GitHub")
    assert resp.status_code == 200
    assert resp.json()["provider"] == "github"
