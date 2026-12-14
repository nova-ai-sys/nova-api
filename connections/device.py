"""OAuth 2.0 device authorisation flow (RFC 8628), used for GitHub.

GitHub cannot run PKCE without a client secret the way Google and Microsoft
can, but it offers the device flow, which needs only the client id: NOVA asks
for a short code, the user types it at github.com on any device, and NOVA
polls until GitHub hands over the token.

Two values come back from GitHub and they are treated very differently:

- the **user code** is meant to be shown -- the user types it on GitHub;
- the **device code** is the secret half.  Whoever holds it collects the
  token once the user approves, so it stays in this process: it is never
  returned to the UI, never logged and dropped as soon as the flow ends.

Polling therefore happens here, in a background task, and the UI only asks
:func:`get_device_status` how it is going.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Dict

import httpx
import structlog

from connections.credentials import get_credentials, sign_in_method
from connections.oauth import (
    OAuthError,
    connection_from_token_payload,
    identify_account,
)
from connections.providers import GITHUB_DEVICE_SCOPES, OAuthProvider, get_provider
from connections.store import LOCAL_USER_ID, save_connection

logger = structlog.stdlib.get_logger(__name__)

DEVICE_GRANT_TYPE = "urn:ietf:params:oauth:grant-type:device_code"

PENDING = "pending"
CONNECTED = "connected"
EXPIRED = "expired"
DENIED = "denied"

_HTTP_TIMEOUT = 15

#: Polling interval when the provider does not state one (RFC 8628 §3.2).
_DEFAULT_INTERVAL = 5
#: Added to the interval on ``slow_down`` when the provider names no new one
#: (RFC 8628 §3.5).
_SLOW_DOWN_STEP = 5
#: Never poll faster than this, whatever the provider answers.
_MIN_INTERVAL = 1
#: Ceilings on provider-supplied numbers, so a bad answer cannot park a task
#: for hours.
_MAX_INTERVAL = 60
_MAX_LIFETIME = 1800
_DEFAULT_LIFETIME = 900

#: How long a finished flow's outcome stays readable by the status endpoint.
_RESULT_TTL_SECONDS = 900

# Indirection so tests can run a whole flow without waiting.
_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep


class DeviceFlowError(Exception):
    """Raised when a device flow cannot be started."""


@dataclass
class _DeviceFlow:
    """One device authorisation, from the code request to its outcome."""

    provider: str
    user_id: str
    client_id: str
    #: The secret half of the flow.  Cleared the moment polling ends.
    device_code: str | None
    interval: float
    expires_at: float
    status: str = PENDING
    #: Short, non-sensitive reason when the flow ended without connecting.
    error: str | None = None
    finished_at: float | None = None
    task: asyncio.Task | None = field(default=None, repr=False)

    def finish(self, status: str, error: str | None = None) -> None:
        """Record the outcome and forget the device code."""
        self.status = status
        self.error = error
        self.device_code = None
        self.finished_at = time.time()


@dataclass(frozen=True)
class DeviceAuthorisation:
    """What the UI needs to send the user off to approve the sign-in."""

    user_code: str
    verification_uri: str
    expires_in: int
    interval: int


@dataclass(frozen=True)
class DeviceStatus:
    """Outcome of the current device flow, as shown to the UI."""

    status: str
    error: str | None = None


# One flow per (provider, user).  In-process for the same reason the pending
# ``state`` values are: the API is a single process and a restart merely
# means signing in again.
_flows: Dict[tuple[str, str], _DeviceFlow] = {}


def _prune_flows() -> None:
    """Forget outcomes nobody has asked about for a while."""
    now = time.time()
    for key, flow in list(_flows.items()):
        if flow.finished_at is not None and now - flow.finished_at > _RESULT_TTL_SECONDS:
            _flows.pop(key, None)


def _bounded(value: object, default: float, low: float, high: float) -> float:
    """Read a provider-supplied number, falling back and clamping."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        number = default
    return max(low, min(high, number))


async def _post_form(url: str, data: dict) -> dict:
    """POST a form to GitHub and return the JSON object it answers with."""
    async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
        resp = await client.post(url, data=data, headers={"Accept": "application/json"})
    try:
        payload = resp.json()
    except ValueError:
        raise OAuthError(f"non-JSON response (HTTP {resp.status_code})")
    if not isinstance(payload, dict):
        raise OAuthError("unexpected response")
    return payload


def cancel_device_flow(provider_id: str, user_id: str = LOCAL_USER_ID) -> None:
    """Stop polling for a provider and forget its flow, if there is one."""
    flow = _flows.pop((provider_id, user_id), None)
    if flow is None:
        return
    flow.device_code = None
    if flow.task is not None and not flow.task.done():
        flow.task.cancel()


async def start_device_flow(
    provider_id: str,
    user_id: str = LOCAL_USER_ID,
    on_connected: Callable[[], Awaitable[None]] | None = None,
) -> DeviceAuthorisation:
    """Ask the provider for a device code and start polling in the background.

    Starting again replaces any flow still in progress: its code is abandoned
    and only the newest one can complete.

    Args:
        provider_id: Provider to sign in to (only GitHub supports this).
        user_id: NOVA user the resulting connection will belong to.
        on_connected: Awaited once the connection has been stored.

    Raises:
        DeviceFlowError: If the provider has no device flow here, or refuses
            to issue a code.
    """
    provider = get_provider(provider_id)
    if provider is None or not provider.device_code_url:
        raise DeviceFlowError(f"{provider_id} does not support the device flow")

    creds = await get_credentials(provider.id)
    if sign_in_method(provider.id, creds) != "device" or creds is None:
        raise DeviceFlowError(
            f"{provider.label} is not set up for device sign-in on this copy of NOVA"
        )

    data = {"client_id": creds.client_id}
    if GITHUB_DEVICE_SCOPES:
        data["scope"] = " ".join(GITHUB_DEVICE_SCOPES)

    try:
        payload = await _post_form(provider.device_code_url, data)
    except (httpx.HTTPError, OAuthError) as exc:
        logger.warning("device code request failed", provider=provider.id, error=type(exc).__name__)
        raise DeviceFlowError(f"Could not reach {provider.label} to start the sign-in")

    device_code = payload.get("device_code")
    user_code = payload.get("user_code")
    verification_uri = payload.get("verification_uri")
    if not device_code or not user_code or not verification_uri:
        # Typically ``device_flow_disabled`` or an unknown client id.  Only the
        # error *code* is repeated, never the body.
        reason = str(payload.get("error") or "no device code returned")[:80]
        logger.warning("device code refused", provider=provider.id, reason=reason)
        raise DeviceFlowError(f"{provider.label} refused to start the sign-in: {reason}")

    # The page the user is sent to must be the provider's own, over HTTPS --
    # the UI opens whatever is returned here.
    if not str(verification_uri).startswith("https://github.com/"):
        raise DeviceFlowError(f"{provider.label} returned an unexpected verification address")

    interval = _bounded(payload.get("interval"), _DEFAULT_INTERVAL, _MIN_INTERVAL, _MAX_INTERVAL)
    lifetime = _bounded(payload.get("expires_in"), _DEFAULT_LIFETIME, 1, _MAX_LIFETIME)

    _prune_flows()
    cancel_device_flow(provider.id, user_id)

    flow = _DeviceFlow(
        provider=provider.id,
        user_id=user_id,
        client_id=creds.client_id,
        device_code=str(device_code),
        interval=interval,
        expires_at=time.time() + lifetime,
    )
    _flows[(provider.id, user_id)] = flow
    flow.task = asyncio.create_task(_poll(provider, flow, on_connected))

    logger.info("device flow started", provider=provider.id)

    return DeviceAuthorisation(
        user_code=str(user_code),
        verification_uri=str(verification_uri),
        expires_in=int(lifetime),
        interval=int(interval),
    )


def get_device_status(provider_id: str, user_id: str = LOCAL_USER_ID) -> DeviceStatus:
    """Return how the current device flow is going.

    With no flow on record the answer is ``expired``: there is nothing left
    to wait for and the UI should offer to start again.
    """
    _prune_flows()
    flow = _flows.get((provider_id, user_id))
    if flow is None:
        return DeviceStatus(EXPIRED)
    return DeviceStatus(flow.status, flow.error)


async def _poll(
    provider: OAuthProvider,
    flow: _DeviceFlow,
    on_connected: Callable[[], Awaitable[None]] | None,
) -> None:
    """Poll the token endpoint until the user decides or the code expires."""
    try:
        while flow.status == PENDING:
            await _sleep(flow.interval)

            if flow.device_code is None:
                return  # cancelled or replaced while sleeping
            if time.time() >= flow.expires_at:
                flow.finish(EXPIRED)
                return

            try:
                payload = await _post_form(
                    provider.token_url,
                    {
                        "client_id": flow.client_id,
                        "device_code": flow.device_code,
                        "grant_type": DEVICE_GRANT_TYPE,
                    },
                )
            except (httpx.HTTPError, OAuthError) as exc:
                # A blip must not end the sign-in; the expiry bounds the loop.
                logger.warning(
                    "device token poll failed", provider=provider.id, error=type(exc).__name__
                )
                continue

            error = payload.get("error")
            if error == "authorization_pending":
                continue
            if error == "slow_down":
                # Honour the new interval when GitHub names one, otherwise
                # back off by the step the specification prescribes.
                # It never shrinks, and never grows past the ceiling.
                requested = _bounded(
                    payload.get("interval"),
                    flow.interval + _SLOW_DOWN_STEP,
                    _MIN_INTERVAL,
                    _MAX_INTERVAL,
                )
                flow.interval = min(
                    _MAX_INTERVAL, max(requested, flow.interval + _MIN_INTERVAL)
                )
                continue
            if error == "expired_token":
                flow.finish(EXPIRED)
                return
            if error == "access_denied":
                flow.finish(DENIED)
                return
            if error or not payload.get("access_token"):
                reason = str(error or "no access token returned")[:80]
                logger.error("device flow failed", provider=provider.id, reason=reason)
                flow.finish(EXPIRED, reason)
                return

            email, name = await identify_account(provider, payload["access_token"])
            conn = connection_from_token_payload(
                provider,
                payload,
                user_id=flow.user_id,
                client_id=flow.client_id,
                email=email,
                name=name,
            )
            # GitHub lists granted scopes comma-separated; the store keeps
            # them space-delimited like every other provider's.
            conn.scopes = " ".join(str(payload.get("scope") or "").replace(",", " ").split())
            await save_connection(conn)
            flow.finish(CONNECTED)
            logger.info("device flow connected", provider=provider.id)

            if on_connected is not None:
                try:
                    await on_connected()
                except Exception as exc:
                    logger.warning("post-connect hook failed", error=type(exc).__name__)
            return
    except asyncio.CancelledError:
        flow.device_code = None
        raise
    except Exception as exc:
        # Storage or anything unforeseen: end the flow rather than leave the
        # UI waiting on a task that is gone.
        logger.error("device flow crashed", provider=provider.id, error=type(exc).__name__)
        flow.finish(EXPIRED, "internal error")
