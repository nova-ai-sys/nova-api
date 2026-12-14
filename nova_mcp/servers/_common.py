"""Shared plumbing for the provider MCP servers.

Centralises three things every provider tool needs:

- resolving (and transparently refreshing) the user's access token;
- issuing authenticated JSON requests;
- turning failures into text the agent can relay to the user, since MCP tools
  must never raise into the agent loop.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone, tzinfo
from typing import Any, Dict, Iterable, Sequence
from zoneinfo import ZoneInfo

import httpx
import structlog

from connections import get_access_token
from connections.providers import get_provider

logger = structlog.stdlib.get_logger(__name__)

_HTTP_TIMEOUT = 30


class ServiceError(Exception):
    """A failure already phrased for the agent to relay to the user."""


def not_connected_message(provider_id: str) -> str:
    """Instruction returned when the user has not connected a service.

    Phrased as a directive because it is consumed by the LLM, not shown
    verbatim: the agent must relay the reason in the user's own language
    instead of retrying or inventing a result.
    """
    provider = get_provider(provider_id)
    label = provider.label if provider else provider_id
    return (
        f"NOT_CONNECTED: The user is not signed in to {label}, so this action "
        f"cannot be performed. Do not retry and do not invent a result. Tell "
        f"the user — in their own language — that you cannot do this because "
        f"their {label} account is not connected, and that they can connect it "
        f"from the connections panel in the sidebar."
    )


async def require_token(provider_id: str) -> str:
    """Return a usable access token for the *current* user.

    The acting user comes from :mod:`connections.context`, set per request by
    the chat endpoints — this is what keeps one user's tool calls out of
    another user's mailbox on a shared deployment.

    Raises:
        ServiceError: When this user has not connected the service.
    """
    from connections.context import get_current_user

    token = await get_access_token(provider_id, get_current_user())
    if not token:
        raise ServiceError(not_connected_message(provider_id))
    return token


async def call_api(
    provider_id: str,
    method: str,
    url: str,
    *,
    params: Dict[str, Any] | None = None,
    json: Any | None = None,
    extra_headers: Dict[str, str] | None = None,
) -> Any:
    """Make an authenticated request and return the decoded JSON body.

    Args:
        provider_id: Connection whose access token authorizes the call.
        method: HTTP verb.
        url: Absolute endpoint URL.
        params: Query-string parameters.
        json: JSON request body.
        extra_headers: Provider-specific headers (e.g. GitHub's ``Accept``).

    Returns:
        The parsed JSON body, or ``None`` for empty responses.

    Raises:
        ServiceError: For any failure, already phrased for the user.
    """
    token = await require_token(provider_id)
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    if extra_headers:
        headers.update(extra_headers)

    try:
        async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
            resp = await client.request(
                method, url, params=params, json=json, headers=headers
            )
    except httpx.RequestError as exc:
        raise ServiceError(f"Could not reach the {provider_id} API: {exc}") from exc

    if resp.status_code == 401:
        # The token was accepted by our store but rejected upstream — most
        # often a revoked grant, which the user fixes by reconnecting.
        raise ServiceError(
            f"AUTH_EXPIRED: {provider_id} rejected the stored credentials. Tell "
            f"the user their {provider_id} session is no longer valid and that "
            f"they need to reconnect the service from the connections panel."
        )
    if resp.status_code == 403:
        raise ServiceError(
            f"PERMISSION_DENIED: {provider_id} refused this action. The connected "
            f"account may lack permission, or the required scope was not granted. "
            f"Details: {_error_detail(resp)}"
        )
    if resp.status_code == 404:
        raise ServiceError(f"NOT_FOUND: {_error_detail(resp)}")
    if resp.status_code >= 400:
        raise ServiceError(
            f"The {provider_id} API returned {resp.status_code}: {_error_detail(resp)}"
        )

    if not resp.content:
        return None
    try:
        return resp.json()
    except ValueError:
        return None


def _error_detail(resp: httpx.Response) -> str:
    """Extract a human-readable message from an error response."""
    try:
        data = resp.json()
    except ValueError:
        return resp.text[:300]

    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error)
        if isinstance(error, str):
            return str(data.get("error_description") or error)
        if "message" in data:
            return str(data["message"])
    return str(data)[:300]


# ── Output formatting ────────────────────────────────────────

def bullet_list(items: Iterable[str], empty: str) -> str:
    """Render results as a bullet list, or a message when there are none."""
    rendered = [f"- {item}" for item in items]
    return "\n".join(rendered) if rendered else empty


def event_result(action: str, title: str, event_id: str, url: str) -> str:
    """Phrase a calendar mutation so the agent answers with a link, not an id.

    Both are returned on purpose: the URL is what the user should see, while
    the id is what ``*_update_calendar_event`` and ``*_delete_calendar_event``
    need later in the same conversation. The wording is directive because this
    string is read by the LLM, never shown verbatim.
    """
    label = title or "the event"
    if not url:
        return f"Event '{label}' {action}. No web link was returned. id={event_id}"
    return (
        f"Event '{label}' {action}. Show the user the Markdown link "
        f"[{label}]({url}) so they can open it in one click. Never print the "
        f"raw id — it is only for your own follow-up tool calls: id={event_id}"
    )


#: Appended to an empty listing. Without it a small model reads "nothing
#: matched" as "the task could not be done" and reports a failure — which is
#: how an empty inbox used to show up as a broken Mail agent.
EMPTY_IS_SUCCESS = (
    " This is a complete, successful result, not an error: tell the user "
    "plainly that there are none."
)

#: Header of the block that carries ids for follow-up tool calls. Kept apart
#: from the visible lines so the model has nothing to copy into its answer.
IDS_HEADER = (
    "Ids for your own follow-up tool calls only — never show them to the user:"
)


@dataclass(frozen=True)
class Item:
    """One listed thing: the line the user may see, and its id for tools."""

    line: str
    label: str = ""
    ref: str = ""


def item_list(items: Sequence[Item], empty: str) -> str:
    """Render items as a Markdown list, with their ids set apart below it.

    Each visible line leads with a Markdown link, so the model writes links
    because that is what it was given. The ids the update/read/delete tools
    need stay available, in a separate block the line itself never repeats.
    """
    if not items:
        return empty
    lines = [f"- {item.line}" for item in items]
    refs = [f"- {item.label}: {item.ref}" for item in items if item.ref]
    if refs:
        lines += ["", IDS_HEADER, *refs]
    return "\n".join(lines)


def md_link(title: str, url: str) -> str:
    """A Markdown link, or the bare title when there is no URL."""
    label = " ".join((title or "").split()) or "(untitled)"
    # Brackets in a title would end the link text early.
    label = label.replace("[", "(").replace("]", ")")
    if not url:
        return label
    return f"[{label}]({url.replace(' ', '%20').replace(')', '%29')})"


async def account_email(provider_id: str) -> str:
    """The address of the connected account, or ``""`` when unknown."""
    from connections import get_connection
    from connections.context import get_current_user

    try:
        connection = await get_connection(provider_id, get_current_user())
    except Exception:
        return ""
    return (connection.account_email or "") if connection else ""


# ── Dates in the user's time zone ────────────────────────────

_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def user_timezone() -> tzinfo:
    """The user's time zone. NOVA runs on the user's machine, so it is the machine's."""
    try:
        import tzlocal

        return ZoneInfo(tzlocal.get_localzone_name())
    except Exception:
        return datetime.now().astimezone().tzinfo or timezone.utc


def parse_datetime(value: str, zone_name: str = "") -> datetime | None:
    """Parse an ISO-8601 / RFC 3339 timestamp from a provider.

    Accepts a trailing ``Z`` and Graph's seven fractional digits, which
    ``fromisoformat`` rejects. A naive value takes ``zone_name`` (Graph sends
    the zone alongside the time), else UTC.
    """
    if not value:
        return None
    text = value.strip().replace("Z", "+00:00")
    text = re.sub(r"(\.\d{6})\d+", r"\1", text)
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is None:
        try:
            moment = moment.replace(tzinfo=ZoneInfo(zone_name) if zone_name else timezone.utc)
        except Exception:
            moment = moment.replace(tzinfo=timezone.utc)
    return moment


def human_date(day: date) -> str:
    """``Thu 17 Dec 2026`` — unambiguous for the model to translate."""
    return f"{_WEEKDAYS[day.weekday()]} {day.day} {_MONTHS[day.month - 1]} {day.year}"


def human_datetime(moment: datetime | None, tz: tzinfo | None = None) -> str:
    """``Thu 17 Dec 2026, 21:45`` in the user's time zone."""
    if moment is None:
        return "?"
    local = moment.astimezone(tz or user_timezone())
    return f"{human_date(local.date())}, {local:%H:%M}"


def human_span(start: datetime | None, end: datetime | None, tz: tzinfo | None = None) -> str:
    """A start time, with the end time appended when it falls on the same day."""
    text = human_datetime(start, tz)
    if start is None or end is None:
        return text
    zone = tz or user_timezone()
    local_start, local_end = start.astimezone(zone), end.astimezone(zone)
    if local_end.date() == local_start.date() and local_end > local_start:
        return f"{text}–{local_end:%H:%M}"
    return text


def rfc3339_bound(value: str, tz: tzinfo | None = None, *, end: bool = False) -> str:
    """Make a model-supplied bound acceptable to a calendar API.

    A bare date becomes the start (or, for an upper bound, the end) of that day
    in the user's time zone, and a time without an offset is read in that zone
    too. Both used to reach the API as-is and come back as a 400.
    """
    text = (value or "").strip()
    if not text:
        return ""
    zone = tz or user_timezone()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        day = date.fromisoformat(text)
        if end:
            day += timedelta(days=1)
        return datetime(day.year, day.month, day.day, tzinfo=zone).isoformat()
    moment = parse_datetime(text)
    if moment is None:
        return text
    if not re.search(r"(Z|[+-]\d{2}:?\d{2})$", text.strip()):
        moment = moment.replace(tzinfo=zone)
    return moment.isoformat()


def start_of_days_ago(days: int, tz: tzinfo | None = None, now: datetime | None = None) -> datetime:
    """Midnight, in the user's zone, ``days`` whole days before today.

    "The last 3 days" on a Monday morning means Friday, Saturday and Sunday as
    well as today — not "since 10:00 on Friday", which is what a rolling
    72-hour window would give.
    """
    zone = tz or user_timezone()
    today = (now or datetime.now(zone)).astimezone(zone).date() - timedelta(days=max(days, 0))
    return datetime(today.year, today.month, today.day, tzinfo=zone)


def truncate(text: str | None, limit: int = 200) -> str:
    """Collapse whitespace and cut long text so results stay token-cheap."""
    if not text:
        return ""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"
