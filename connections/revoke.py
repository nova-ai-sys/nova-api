"""Revoke a connection at the provider when the user disconnects it.

Deleting the tokens on this machine is not the same as withdrawing NOVA's
access: the grant stays on the provider's side until it expires or the user
removes it there. So a disconnect first asks the provider to revoke it, best
effort and within a few seconds, and the local tokens are deleted whatever
happens. The result says whether the provider confirmed, so the interface
can send the user to the provider's permissions page when it did not.

- **Google** revokes a token (and with it the whole grant) at
  ``https://oauth2.googleapis.com/revoke``.
- **GitHub** revokes a grant at ``DELETE /applications/{client_id}/grant``,
  authenticated with the app's client ID *and secret*. That works for an app
  the user registered themselves; NOVA's built-in client signs in with the
  device flow and has no secret, so there it cannot be done from here.
- **Microsoft** has no endpoint that revokes a delegated grant with the
  token alone: the user removes the app from their account's permissions.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx
import structlog

from connections.store import ServiceConnection

logger = structlog.stdlib.get_logger(__name__)

#: A disconnect never waits longer than this on the provider.
REVOKE_TIMEOUT_SECONDS = 5.0

GOOGLE_REVOKE_URL = "https://oauth2.googleapis.com/revoke"
GITHUB_GRANT_URL = "https://api.github.com/applications/{client_id}/grant"

#: Where the user can see and remove NOVA's access themselves.
PERMISSIONS_PAGES = {
    "google": "https://myaccount.google.com/permissions",
    "microsoft": "https://account.live.com/consent/Manage",
    "github": "https://github.com/settings/apps/authorizations",
}


@dataclass
class Revocation:
    #: The provider confirmed the grant is gone.
    revoked: bool
    #: "revoked", "failed" (tried, did not work), "unsupported" (cannot be
    #: done from here) or "none" (there was nothing to revoke).
    status: str
    manage_url: str = ""


async def _google(conn: ServiceConnection) -> bool:
    # Revoking the refresh token ends the grant, access tokens included.
    token = conn.refresh_token or conn.access_token
    if not token:
        return False
    async with httpx.AsyncClient(timeout=REVOKE_TIMEOUT_SECONDS) as client:
        response = await client.post(
            GOOGLE_REVOKE_URL,
            data={"token": token},
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
    return response.status_code == 200


async def _github(conn: ServiceConnection) -> bool | None:
    """``None`` when there is no client secret to authenticate with."""
    from connections.credentials import get_credentials_for_client

    creds = await get_credentials_for_client("github", conn.client_id)
    if creds is None or not creds.client_secret or not conn.access_token:
        return None
    async with httpx.AsyncClient(timeout=REVOKE_TIMEOUT_SECONDS) as client:
        response = await client.request(
            "DELETE",
            GITHUB_GRANT_URL.format(client_id=creds.client_id),
            auth=(creds.client_id, creds.client_secret),
            json={"access_token": conn.access_token},
            headers={
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
    return response.status_code == 204


async def revoke(conn: ServiceConnection | None) -> Revocation:
    """Ask the provider to revoke ``conn``. Never raises; never logs a token."""
    if conn is None:
        return Revocation(revoked=False, status="none")
    manage_url = PERMISSIONS_PAGES.get(conn.provider, "")
    try:
        if conn.provider == "google":
            done: bool | None = await _google(conn)
        elif conn.provider == "github":
            done = await _github(conn)
        else:
            done = None  # Microsoft: no revocation endpoint for this grant
    except Exception as exc:
        logger.warning("revocation failed", provider=conn.provider, error=type(exc).__name__)
        done = False

    if done is None:
        logger.info("revocation not possible from NOVA", provider=conn.provider)
        return Revocation(revoked=False, status="unsupported", manage_url=manage_url)
    if not done:
        logger.warning("provider did not confirm the revocation", provider=conn.provider)
        return Revocation(revoked=False, status="failed", manage_url=manage_url)
    logger.info("access revoked at the provider", provider=conn.provider)
    return Revocation(revoked=True, status="revoked", manage_url=manage_url)
