"""OAuth 2.0 authorisation-code flow helpers, with PKCE.

NOVA runs on the user's own computer, so it signs in as a *public* client:
there is nowhere to keep a client secret that the user (or anyone with a
copy of the code) could not read.  What stands in for the secret is PKCE
(RFC 7636): every authorisation request carries the hash of a random
verifier that never leaves this process, and the code is only redeemable
together with that verifier.  An intercepted code is worthless on its own.

A user-supplied application that does have a secret keeps sending it -- PKCE
is added on top, not instead.

Flow:

1. ``build_authorize_url`` -- the UI opens this in a popup.
2. The provider redirects back to ``/api/v1/connections/{provider}/callback``.
3. ``consume_state`` -- the callback proves it belongs to a flow started here.
4. ``exchange_code`` -- swaps the code (plus verifier) for tokens and
   identifies the account.
5. ``refresh_access_token`` -- called from the store when a token expires.

The redirect URI is always derived from configuration
(:attr:`OAuthProvider.redirect_uri`), never from a request.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass
from typing import Dict
from urllib.parse import urlencode

import httpx
import structlog

from connections.credentials import (
    ProviderCredentials,
    get_credentials,
    get_credentials_for_client,
    sign_in_method,
)
from connections.providers import OAuthProvider, get_provider, resolve_url
from connections.store import LOCAL_USER_ID, ServiceConnection

logger = structlog.stdlib.get_logger(__name__)

#: How long an unused ``state`` value stays valid.
_STATE_TTL_SECONDS = 600

#: Upper bound on in-flight authorisations.  Nothing legitimate comes close;
#: it only stops a runaway caller from growing the table without limit.
_MAX_PENDING = 64

_HTTP_TIMEOUT = 15


class OAuthError(Exception):
    """Raised when a provider rejects an authorization or token request."""


@dataclass
class _PendingAuth:
    """A state token issued for an in-flight authorization request."""

    provider: str
    user_id: str
    created_at: float
    #: UI language, so the popup's result page matches the rest of the app.
    lang: str = "en"
    #: PKCE verifier whose challenge went out with the authorisation request.
    #: Kept here, server-side, and handed over only at the token exchange.
    code_verifier: str | None = None
    #: Client the flow was started with, so the code is redeemed by the same
    #: client even if the configured credentials change in between.
    client_id: str | None = None


# In-process store of pending ``state`` values.  The API runs as a single
# process, so a dict is sufficient; a restart simply invalidates in-flight
# authorizations, which the user can retry.
_pending: Dict[str, _PendingAuth] = {}


def _prune_pending() -> None:
    """Drop state tokens that have outlived their TTL."""
    now = time.time()
    for state in [s for s, p in _pending.items() if now - p.created_at > _STATE_TTL_SECONDS]:
        _pending.pop(state, None)


def generate_code_verifier() -> str:
    """Return a fresh PKCE verifier (RFC 7636 §4.1: 43-128 unreserved chars)."""
    return secrets.token_urlsafe(64)


def code_challenge_for(verifier: str) -> str:
    """Return the S256 challenge of a verifier (RFC 7636 §4.2)."""
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def issue_state(
    provider_id: str,
    user_id: str = LOCAL_USER_ID,
    lang: str = "en",
    *,
    code_verifier: str | None = None,
    client_id: str | None = None,
) -> str:
    """Register and return a fresh single-use ``state`` value."""
    _prune_pending()
    # Oldest first out: dicts keep insertion order.
    while len(_pending) >= _MAX_PENDING:
        _pending.pop(next(iter(_pending)), None)

    state = secrets.token_urlsafe(32)
    _pending[state] = _PendingAuth(
        provider_id, user_id, time.time(), lang, code_verifier, client_id
    )
    return state


async def _require_credentials(provider: OAuthProvider) -> ProviderCredentials:
    """Return the provider's app credentials or explain what is missing."""
    creds = await get_credentials(provider.id)
    if creds is None:
        raise OAuthError(
            f"{provider.label} is not set up yet — this copy of NOVA has no "
            f"built-in sign-in for it, so register an application and save "
            f"its client id and secret first"
        )
    return creds


async def build_authorize_url(
    provider_id: str, user_id: str = LOCAL_USER_ID, lang: str = "en"
) -> tuple[str, str]:
    """Build the provider's authorization URL and register its ``state``.

    Args:
        provider_id: One of the ids in :data:`connections.providers.PROVIDERS`.
        user_id: NOVA user the resulting connection will belong to.
        lang: UI language, carried through so the callback page matches it.

    Returns:
        A ``(authorize_url, state)`` tuple.

    Raises:
        OAuthError: If the provider is unknown or has not been set up.
    """
    provider = get_provider(provider_id)
    if provider is None:
        raise OAuthError(f"Unknown provider: {provider_id}")

    creds = await _require_credentials(provider)
    if sign_in_method(provider.id, creds) == "device":
        raise OAuthError(
            f"{provider.label} signs in with a device code, not a redirect"
        )

    verifier = generate_code_verifier()
    state = issue_state(
        provider.id, user_id, lang, code_verifier=verifier, client_id=creds.client_id
    )

    params = {
        "client_id": creds.client_id,
        "redirect_uri": provider.redirect_uri,
        "response_type": "code",
        "state": state,
        "code_challenge": code_challenge_for(verifier),
        "code_challenge_method": "S256",
        **provider.extra_authorize_params,
    }
    # GitHub Apps derive access from their configured permissions and reject
    # an empty ``scope``; every other provider requires one.
    if provider.scopes:
        params["scope"] = provider.scope_string

    base = resolve_url(provider.authorize_url, creds.tenant_id)
    return f"{base}?{urlencode(params)}", state


def consume_state(state: str) -> _PendingAuth | None:
    """Validate and single-use consume a ``state`` value from a callback.

    Every pending value is compared in constant time, so how long a wrong
    guess takes says nothing about how close it was.  The entry is removed
    before it is returned: a replayed callback finds nothing.
    """
    _prune_pending()
    if not state:
        return None

    candidate = state.encode("utf-8", "surrogatepass")
    matched: str | None = None
    for known in list(_pending):
        if hmac.compare_digest(known.encode("ascii"), candidate):
            matched = known
    return _pending.pop(matched, None) if matched is not None else None


def _client_auth(creds: ProviderCredentials) -> dict:
    """Client authentication fields for a token request.

    A public client identifies itself by id alone.  Sending an empty or
    made-up secret is not harmless: Microsoft rejects the request outright.
    """
    fields = {"client_id": creds.client_id}
    if not creds.is_public:
        fields["client_secret"] = creds.client_secret
    return fields


async def _post_token_request(
    provider: OAuthProvider, creds: ProviderCredentials, data: dict
) -> dict:
    """POST to the provider's token endpoint and return the parsed payload."""
    headers = {"Accept": "application/json"}
    url = resolve_url(provider.token_url, creds.tenant_id)
    async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
        resp = await client.post(url, data=data, headers=headers)

    try:
        payload = resp.json()
    except ValueError:
        raise OAuthError(f"{provider.label} returned a non-JSON token response")

    if not isinstance(payload, dict):
        raise OAuthError(f"{provider.label} returned an unexpected token response")

    # GitHub answers 200 with an ``error`` field instead of a 4xx status.
    if resp.status_code >= 400 or "error" in payload:
        # Only the provider's own error fields are surfaced -- never the raw
        # body, which on an unexpected response could hold anything.
        detail = (
            payload.get("error_description")
            or payload.get("error")
            or f"HTTP {resp.status_code}"
        )
        raise OAuthError(f"{provider.label} token request failed: {detail}")

    return payload


async def _fetch_account_info(provider: OAuthProvider, access_token: str) -> tuple[str | None, str | None]:
    """Return ``(email, display_name)`` for the account that granted access."""
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
    }
    try:
        async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
            resp = await client.get(provider.userinfo_url, headers=headers)
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        # Identity is cosmetic -- never fail the connection because of it.
        logger.warning("could not fetch account info", provider=provider.id, error=str(exc))
        return None, None

    if provider.id == "google":
        return data.get("email"), data.get("name")
    if provider.id == "microsoft":
        return data.get("mail") or data.get("userPrincipalName"), data.get("displayName")
    if provider.id == "github":
        return data.get("email"), data.get("name") or data.get("login")
    return None, None


def _expires_at(payload: dict) -> float | None:
    """Convert a token payload's ``expires_in`` into an absolute timestamp."""
    expires_in = payload.get("expires_in")
    if expires_in is None:
        return None
    try:
        return time.time() + float(expires_in)
    except (TypeError, ValueError):
        return None


async def identify_account(
    provider: OAuthProvider, access_token: str
) -> tuple[str | None, str | None]:
    """Public name of :func:`_fetch_account_info`, shared with the device flow."""
    return await _fetch_account_info(provider, access_token)


def connection_from_token_payload(
    provider: OAuthProvider,
    payload: dict,
    *,
    user_id: str,
    client_id: str,
    email: str | None,
    name: str | None,
) -> ServiceConnection:
    """Build the connection to persist from a successful token response."""
    return ServiceConnection(
        provider=provider.id,
        user_id=user_id,
        account_email=email,
        account_name=name,
        access_token=payload["access_token"],
        refresh_token=payload.get("refresh_token"),
        expires_at=_expires_at(payload),
        scopes=payload.get("scope") or provider.scope_string,
        client_id=client_id,
    )


async def exchange_code(
    provider_id: str,
    code: str,
    user_id: str = LOCAL_USER_ID,
    *,
    code_verifier: str | None = None,
    client_id: str | None = None,
) -> ServiceConnection:
    """Exchange an authorization code for tokens and identify the account.

    Args:
        provider_id: Provider the code came from.
        code: The ``code`` query parameter from the callback.
        user_id: NOVA user the connection belongs to.
        code_verifier: PKCE verifier issued with the authorisation request
            (from the consumed ``state``).
        client_id: Client the authorisation request was made with; the code
            is only redeemable by that same client.

    Returns:
        A populated :class:`ServiceConnection` ready to be persisted.

    Raises:
        OAuthError: If the provider rejects the exchange.
    """
    provider = get_provider(provider_id)
    if provider is None:
        raise OAuthError(f"Unknown provider: {provider_id}")

    if client_id is None:
        creds = await _require_credentials(provider)
    else:
        creds = await get_credentials_for_client(provider.id, client_id)
        if creds is None:
            raise OAuthError(
                f"{provider.label} sign-in settings changed while signing in — "
                f"please try connecting again"
            )

    if creds.is_public and not code_verifier:
        # Without a secret the verifier is the only thing tying the code to
        # this process; never redeem a code for a public client without it.
        raise OAuthError(f"{provider.label} sign-in is missing its PKCE verifier")

    data = {
        **_client_auth(creds),
        "code": code,
        "grant_type": "authorization_code",
        "redirect_uri": provider.redirect_uri,
    }
    if code_verifier:
        data["code_verifier"] = code_verifier

    payload = await _post_token_request(provider, creds, data)

    access_token = payload.get("access_token")
    if not access_token:
        raise OAuthError(f"{provider.label} did not return an access token")

    email, name = await _fetch_account_info(provider, access_token)

    return connection_from_token_payload(
        provider,
        payload,
        user_id=user_id,
        client_id=creds.client_id,
        email=email,
        name=name,
    )


async def refresh_access_token(
    provider_id: str, conn: ServiceConnection
) -> ServiceConnection | None:
    """Renew an expired access token using the stored refresh token.

    Returns the updated connection, or ``None`` when the provider does not
    support refreshing (the user must re-authorize).  A public client sends
    no secret: the refresh token alone is the credential.

    Raises:
        OAuthError: If the provider rejects the refresh request.
    """
    provider = get_provider(provider_id)
    if provider is None or not provider.supports_refresh or not conn.refresh_token:
        return None

    # The refresh token only works with the client that issued it, which is
    # not necessarily the one preferred today.
    creds = await get_credentials_for_client(provider.id, conn.client_id)
    if creds is None:
        raise OAuthError(
            f"{provider.label} can no longer be refreshed: the application it "
            f"was connected through is not configured any more"
        )

    payload = await _post_token_request(
        provider,
        creds,
        {
            **_client_auth(creds),
            "refresh_token": conn.refresh_token,
            "grant_type": "refresh_token",
        },
    )

    access_token = payload.get("access_token")
    if not access_token:
        raise OAuthError(f"{provider.label} refresh did not return an access token")

    logger.info("access token refreshed", provider=provider.id)

    conn.access_token = access_token
    # Providers may rotate the refresh token; keep the old one when they don't.
    conn.refresh_token = payload.get("refresh_token") or conn.refresh_token
    conn.expires_at = _expires_at(payload)
    conn.client_id = creds.client_id
    return conn
