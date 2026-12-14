"""OAuth *application* credentials for each provider.

These identify the application NOVA signs in as -- not the per-user tokens
(those live in :mod:`connections.store`).

Three sources are supported, in priority order:

1. the ``provider_credentials`` table, filled in from the setup wizard in the
   UI (client secrets encrypted at rest);
2. the ``*_CLIENT_ID`` / ``*_CLIENT_SECRET`` environment variables;
3. NOVA's built-in *public* client (``NOVA_*_CLIENT_ID`` or the constant in
   :mod:`connections.providers`), which has no secret at all.

The first two are the "bring your own OAuth app" path and win whenever they
are present, so an operator who registered an application keeps using it.
The third is what makes a fresh install work with a single sign-in.

A stored connection remembers which client issued its tokens, because a
refresh token is only honoured by that same client:
:func:`get_credentials_for_client` finds it again even after the preferred
source has changed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List

import aiosqlite
import structlog

from connections.crypto import decrypt, encrypt
from connections.providers import OAuthProvider, get_provider
from connections.store import get_db_path

logger = structlog.stdlib.get_logger(__name__)


@dataclass
class ProviderCredentials:
    """Registered OAuth application credentials for one provider."""

    provider: str
    client_id: str
    client_secret: str
    #: Provider-specific extras, e.g. ``{"tenant_id": "common"}`` for Microsoft
    #: or ``{"app_slug": "nova-agent"}`` for a GitHub App.
    extra: Dict[str, Any] = field(default_factory=dict)
    #: Where the values came from: ``"database"``, ``"environment"`` or
    #: ``"builtin"`` (NOVA's own public client).
    source: str = "database"

    @property
    def is_public(self) -> bool:
        """True for a public client, which must never send a client secret."""
        return not self.client_secret

    @property
    def tenant_id(self) -> str:
        """Azure AD tenant to authenticate against (Microsoft only)."""
        return str(self.extra.get("tenant_id") or "common")


def _from_environment(provider: OAuthProvider) -> ProviderCredentials | None:
    """Read credentials from environment variables, if both are present."""
    client_id = os.getenv(provider.client_id_env)
    client_secret = os.getenv(provider.client_secret_env)
    if not client_id or not client_secret:
        return None

    extra: Dict[str, Any] = {}
    if provider.id == "microsoft":
        extra["tenant_id"] = os.getenv("MICROSOFT_TENANT_ID", "common")

    return ProviderCredentials(
        provider=provider.id,
        client_id=client_id,
        client_secret=client_secret,
        extra=extra,
        source="environment",
    )


def _builtin(provider: OAuthProvider) -> ProviderCredentials | None:
    """NOVA's own public client for a provider, if one is registered."""
    client_id = provider.public_client_id
    if not client_id:
        return None

    extra: Dict[str, Any] = {}
    if provider.id == "microsoft":
        extra["tenant_id"] = os.getenv("MICROSOFT_TENANT_ID", "common")
    if provider.id == "github":
        # Only meaningful when the built-in client is a GitHub App: lets the
        # GitHub tools point the user at the page where it is installed.
        slug = os.getenv("NOVA_GITHUB_APP_SLUG", "").strip()
        if slug:
            extra["app_slug"] = slug

    return ProviderCredentials(
        provider=provider.id,
        client_id=client_id,
        # Empty for Microsoft and GitHub by construction; for Google only the
        # optional, non-confidential "Desktop app" secret from the environment.
        client_secret=provider.public_client_secret,
        extra=extra,
        source="builtin",
    )


async def _from_database(provider: OAuthProvider) -> ProviderCredentials | None:
    """Read the credentials registered from the setup wizard, if readable."""
    async with aiosqlite.connect(get_db_path()) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT * FROM provider_credentials WHERE provider = ?",
            (provider.id,),
        ) as cursor:
            row = await cursor.fetchone()

    if row is None:
        return None

    secret = decrypt(row["client_secret"])
    if secret is None:
        # Key rotated: the stored row is unusable, fall back to the next source.
        logger.warning("stored client secret is unreadable", provider=provider.id)
        return None

    try:
        extra = json.loads(row["extra"]) if row["extra"] else {}
    except json.JSONDecodeError:
        extra = {}

    return ProviderCredentials(
        provider=provider.id,
        client_id=row["client_id"],
        client_secret=secret,
        extra=extra,
        source="database",
    )


async def _candidates(provider: OAuthProvider) -> List[ProviderCredentials]:
    """Every usable set of credentials for a provider, preferred first."""
    found = [
        await _from_database(provider),
        _from_environment(provider),
        _builtin(provider),
    ]
    return [creds for creds in found if creds is not None]


async def get_credentials(provider_id: str) -> ProviderCredentials | None:
    """Return the preferred OAuth app credentials for a provider, or ``None``.

    User-supplied credentials win over the built-in public client, and among
    those database rows win over environment variables so that credentials
    registered from the setup wizard take effect without a restart.
    """
    provider = get_provider(provider_id)
    if provider is None:
        return None

    candidates = await _candidates(provider)
    return candidates[0] if candidates else None


async def get_credentials_for_client(
    provider_id: str, client_id: str | None
) -> ProviderCredentials | None:
    """Return the credentials of the client that issued a connection's tokens.

    A refresh token (and an authorisation code) is bound to the client it was
    issued to, so the preferred source is not necessarily the right one: a
    user who signed in through the built-in client and later registered their
    own application still needs the built-in client to refresh.

    ``client_id`` is ``None`` for connections stored before the client was
    recorded; those could only have come from user-supplied credentials, which
    is exactly what the preferred source resolves to for them.

    Returns ``None`` when the issuing client is no longer configured -- the
    connection cannot be refreshed and the user has to sign in again.
    """
    provider = get_provider(provider_id)
    if provider is None:
        return None

    candidates = await _candidates(provider)
    if client_id is None:
        return candidates[0] if candidates else None

    for creds in candidates:
        if creds.client_id == client_id:
            return creds
    return None


def sign_in_method(provider_id: str, creds: ProviderCredentials | None) -> str:
    """How the UI should start a sign-in with the given credentials.

    - ``"setup_required"`` -- nothing to sign in with: no built-in client and
      no user-supplied application;
    - ``"device"`` -- GitHub through NOVA's built-in client (device flow);
    - ``"pkce"`` -- everything else: open the authorisation URL in a popup.
      That includes a user-supplied application, GitHub's among them, which
      keeps using the redirect flow it was registered for.
    """
    if creds is None:
        return "setup_required"
    provider = get_provider(provider_id)
    if provider is not None and provider.device_code_url and creds.source == "builtin":
        return "device"
    return "pkce"


async def save_credentials(
    provider_id: str,
    client_id: str,
    client_secret: str,
    extra: Dict[str, Any] | None = None,
) -> None:
    """Persist OAuth app credentials, encrypting the secret."""
    async with aiosqlite.connect(get_db_path()) as db:
        await db.execute(
            """
            INSERT INTO provider_credentials
                (provider, client_id, client_secret, extra, updated_at)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(provider) DO UPDATE SET
                client_id     = excluded.client_id,
                client_secret = excluded.client_secret,
                extra         = excluded.extra,
                updated_at    = CURRENT_TIMESTAMP
            """,
            (
                provider_id,
                client_id,
                encrypt(client_secret),
                json.dumps(extra) if extra else None,
            ),
        )
        await db.commit()

    logger.info("provider credentials saved", provider=provider_id)


async def delete_credentials(provider_id: str) -> bool:
    """Remove stored credentials.  Returns True when a row was deleted."""
    async with aiosqlite.connect(get_db_path()) as db:
        cursor = await db.execute(
            "DELETE FROM provider_credentials WHERE provider = ?",
            (provider_id,),
        )
        await db.commit()
        return cursor.rowcount > 0
