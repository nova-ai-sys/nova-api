"""MCP server exposing the user's Microsoft account to the agent.

Covers Outlook mail, Calendar and OneDrive through Microsoft Graph, using the
connection established from NOVA's connections panel.

Run standalone::

    uv run python -m nova_mcp.servers.microsoft
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any, Dict

import structlog
from fastmcp import FastMCP

from nova_mcp.servers._common import (
    EMPTY_IS_SUCCESS,
    Item,
    ServiceError,
    call_api,
    event_result,
    human_date,
    human_datetime,
    human_span,
    item_list,
    md_link,
    parse_datetime,
    rfc3339_bound,
    start_of_days_ago,
    truncate,
)

logger = structlog.stdlib.get_logger(__name__)

PROVIDER = "microsoft"

_GRAPH = "https://graph.microsoft.com/v1.0"


def _recipients(addresses: str) -> list[dict]:
    """Turn a comma-separated address list into Graph recipient objects."""
    return [
        {"emailAddress": {"address": a.strip()}}
        for a in addresses.split(",")
        if a.strip()
    ]


# ── Outlook mail ─────────────────────────────────────────────

def format_outlook_message(msg: Dict[str, Any], tz: tzinfo | None = None) -> Item:
    """One Outlook message as a linked line plus its id. ``webLink`` opens it in Outlook on the web."""
    subject = msg.get("subject") or "(no subject)"
    sender = ((msg.get("from") or {}).get("emailAddress") or {})
    who = sender.get("name") or sender.get("address") or "?"
    if sender.get("name") and sender.get("address"):
        who = f"{sender['name']} <{sender['address']}>"
    unread = "" if msg.get("isRead", True) else " · unread"
    when = human_datetime(parse_datetime(msg.get("receivedDateTime", "")), tz)
    line = f"{md_link(subject, msg.get('webLink', ''))} — from {who} — {when}{unread}"
    preview = truncate(msg.get("bodyPreview"), 120)
    if preview:
        line += f" — {preview}"
    return Item(line=line, label=subject, ref=str(msg.get("id", "")))


async def microsoft_list_emails(
    max_results: int = 10,
    search: str = "",
    unread_only: bool = False,
    newer_than_days: int = 0,
) -> str:
    """List emails from the user's Outlook mailbox, newest first, each with a link to open it.

    Args:
        max_results: How many messages to return (1-25).
        search: Optional free-text search over the mailbox, e.g. "invoice".
        unread_only: True to return only unread messages.
        newer_than_days: Only messages from the last N days (whole days in the user's time zone, today included), e.g. 3 for "the last 3 days". 0 for no date limit.
    """
    top = max(1, min(max_results, 25))
    params: Dict[str, Any] = {
        "$select": "id,subject,from,receivedDateTime,bodyPreview,isRead,webLink",
    }
    since = start_of_days_ago(newer_than_days) if newer_than_days and newer_than_days > 0 else None
    filters = []
    if since is not None:
        filters.append(
            f"receivedDateTime ge {since.astimezone(timezone.utc):%Y-%m-%dT%H:%M:%SZ}"
        )
    if unread_only:
        filters.append("isRead eq false")
    if search:
        # Graph refuses $search together with $filter or $orderby, so the
        # filters are applied here instead, over a wider page.
        params["$search"] = f'"{search}"'
        params["$top"] = 25 if filters else top
    else:
        params["$top"] = top
        # With $orderby, Graph rejects a $filter that does not start with the
        # ordered property ("InefficientFilter"), hence the open lower bound.
        params["$orderby"] = "receivedDateTime desc"
        if filters and since is None:
            filters.insert(0, "receivedDateTime ge 1900-01-01T00:00:00Z")
        if filters:
            params["$filter"] = " and ".join(filters)

    try:
        data = await call_api(PROVIDER, "GET", f"{_GRAPH}/me/messages", params=params)
    except ServiceError as exc:
        return str(exc)

    messages = (data or {}).get("value", [])
    if search:
        if unread_only:
            messages = [m for m in messages if not m.get("isRead", True)]
        if since is not None:
            messages = [
                m for m in messages
                if (parse_datetime(m.get("receivedDateTime", "")) or since) >= since
            ]
        messages = messages[:top]

    items = [format_outlook_message(msg) for msg in messages]
    return item_list(items, f"No emails matched.{EMPTY_IS_SUCCESS}")


async def microsoft_get_email(message_id: str) -> str:
    """Read the full body of one Outlook message.

    Args:
        message_id: Message id from the ids block of ``microsoft_list_emails``.
    """
    try:
        msg = await call_api(
            PROVIDER,
            "GET",
            f"{_GRAPH}/me/messages/{message_id}",
            params={"$select": "subject,from,toRecipients,receivedDateTime,body"},
        )
    except ServiceError as exc:
        return str(exc)

    sender = (msg.get("from") or {}).get("emailAddress", {}).get("address", "?")
    to = ", ".join(
        r.get("emailAddress", {}).get("address", "?")
        for r in msg.get("toRecipients", [])
    )
    body = (msg.get("body") or {}).get("content", "")

    return (
        f"From: {sender}\n"
        f"To: {to or '?'}\n"
        f"Date: {msg.get('receivedDateTime', '?')}\n"
        f"Subject: {msg.get('subject', '(no subject)')}\n\n"
        f"{truncate(body, 4000)}"
    )


async def microsoft_send_email(to: str, subject: str, body: str, cc: str = "") -> str:
    """Send an email from the user's Outlook account.

    Args:
        to: Recipient address, or several separated by commas.
        subject: Subject line.
        body: Plain-text message body.
        cc: Optional carbon-copy addresses, comma separated.
    """
    message: Dict[str, Any] = {
        "subject": subject,
        "body": {"contentType": "Text", "content": body},
        "toRecipients": _recipients(to),
    }
    if cc:
        message["ccRecipients"] = _recipients(cc)

    try:
        await call_api(
            PROVIDER,
            "POST",
            f"{_GRAPH}/me/sendMail",
            json={"message": message, "saveToSentItems": True},
        )
    except ServiceError as exc:
        return str(exc)

    return f"Email sent to {to}."


# ── Calendar ─────────────────────────────────────────────────

def format_outlook_event(event: Dict[str, Any], tz: tzinfo | None = None) -> Item:
    """One Outlook event as a linked line plus its id. ``webLink`` opens it in Outlook on the web."""
    title = event.get("subject") or "(no title)"
    start, end = event.get("start") or {}, event.get("end") or {}
    begins = parse_datetime(start.get("dateTime", ""), start.get("timeZone", ""))
    if event.get("isAllDay") and begins is not None:
        when = f"{human_date(begins.date())} (all day)"
    else:
        when = human_span(begins, parse_datetime(end.get("dateTime", ""), end.get("timeZone", "")), tz)
    line = f"{md_link(title, event.get('webLink', ''))} — {when}"
    location = (event.get("location") or {}).get("displayName")
    if location:
        line += f" · {truncate(location, 80)}"
    return Item(line=line, label=title, ref=str(event.get("id", "")))


async def microsoft_list_calendar_events(
    max_results: int = 10, start: str = "", end: str = ""
) -> str:
    """List events from the user's Outlook calendar, each with a link to open it.

    Args:
        max_results: How many events to return (1-25).
        start: Optional lower bound: ISO-8601 such as "2026-08-02T00:00:00+02:00", or a date such as "2026-08-02" for the start of that day in the user's time zone. Defaults to now.
        end: Optional upper bound: ISO-8601, or a date for the end of that day. Defaults to 30 days ahead.
    """
    now = datetime.now(timezone.utc)
    params = {
        "startDateTime": rfc3339_bound(start) or now.isoformat(),
        "endDateTime": rfc3339_bound(end, end=True) or (now + timedelta(days=30)).isoformat(),
        "$top": max(1, min(max_results, 25)),
        "$orderby": "start/dateTime",
        "$select": "id,subject,start,end,location,organizer,isAllDay,webLink",
    }

    try:
        data = await call_api(
            PROVIDER, "GET", f"{_GRAPH}/me/calendarView", params=params
        )
    except ServiceError as exc:
        return str(exc)

    items = [format_outlook_event(event) for event in (data or {}).get("value", [])]
    return item_list(items, f"No events in this range.{EMPTY_IS_SUCCESS}")


async def microsoft_create_calendar_event(
    subject: str,
    start: str,
    end: str,
    body: str = "",
    location: str = "",
    attendees: str = "",
    timezone_name: str = "UTC",
) -> str:
    """Create an event in the user's Outlook calendar.

    Args:
        subject: Event title.
        start: Start time in ISO-8601, e.g. "2026-08-05T10:00:00".
        end: End time in ISO-8601.
        body: Optional longer description.
        location: Optional location.
        attendees: Optional guest emails, comma separated.
        timezone_name: IANA time zone the start/end times are expressed in.
    """
    payload: Dict[str, Any] = {
        "subject": subject,
        "start": {"dateTime": start, "timeZone": timezone_name},
        "end": {"dateTime": end, "timeZone": timezone_name},
    }
    if body:
        payload["body"] = {"contentType": "Text", "content": body}
    if location:
        payload["location"] = {"displayName": location}
    if attendees:
        payload["attendees"] = [
            {"emailAddress": {"address": a.strip()}, "type": "required"}
            for a in attendees.split(",")
            if a.strip()
        ]

    try:
        event = await call_api(PROVIDER, "POST", f"{_GRAPH}/me/events", json=payload)
    except ServiceError as exc:
        return str(exc)

    event = event or {}
    return event_result(
        "created", subject, event.get("id", ""), event.get("webLink", "")
    )


async def microsoft_update_calendar_event(
    event_id: str,
    subject: str = "",
    start: str = "",
    end: str = "",
    location: str = "",
    timezone_name: str = "UTC",
) -> str:
    """Change an existing event in the user's Outlook calendar.

    Only the fields you pass are modified; leave the rest empty to keep them.
    Call microsoft_list_calendar_events first to find the event id.

    Args:
        event_id: Id of the event, from the ids block of microsoft_list_calendar_events.
        subject: New title, if it should change.
        start: New start time in ISO-8601, if it should change.
        end: New end time in ISO-8601, if it should change.
        location: New location, if it should change.
        timezone_name: IANA time zone the new start/end times are expressed in.
    """
    patch: Dict[str, Any] = {}
    if subject:
        patch["subject"] = subject
    if start:
        patch["start"] = {"dateTime": start, "timeZone": timezone_name}
    if end:
        patch["end"] = {"dateTime": end, "timeZone": timezone_name}
    if location:
        patch["location"] = {"displayName": location}

    if not patch:
        return "Nothing to change — provide at least one field to update."

    try:
        event = await call_api(
            PROVIDER, "PATCH", f"{_GRAPH}/me/events/{event_id}", json=patch
        )
    except ServiceError as exc:
        return str(exc)

    event = event or {}
    return event_result(
        "updated",
        subject or event.get("subject", ""),
        event.get("id", event_id),
        event.get("webLink", ""),
    )


async def microsoft_delete_calendar_event(event_id: str) -> str:
    """Delete an event from the user's Outlook calendar.

    Call microsoft_list_calendar_events first to find the event id.

    Args:
        event_id: Id of the event, from the ids block of microsoft_list_calendar_events.
    """
    try:
        await call_api(PROVIDER, "DELETE", f"{_GRAPH}/me/events/{event_id}")
    except ServiceError as exc:
        return str(exc)

    return f"Event {event_id} deleted."


# ── OneDrive ─────────────────────────────────────────────────

async def microsoft_list_files(folder_path: str = "", max_results: int = 20) -> str:
    """List files and folders in the user's OneDrive.

    Args:
        folder_path: Folder to list, e.g. "Documents/Reports". Empty for root.
        max_results: How many entries to return (1-50).
    """
    if folder_path:
        url = f"{_GRAPH}/me/drive/root:/{folder_path.strip('/')}:/children"
    else:
        url = f"{_GRAPH}/me/drive/root/children"

    try:
        data = await call_api(
            PROVIDER,
            "GET",
            url,
            params={"$top": max(1, min(max_results, 50))},
        )
    except ServiceError as exc:
        return str(exc)

    items = []
    for item in (data or {}).get("value", []):
        kind = "folder" if "folder" in item else "file"
        size = item.get("size", 0)
        modified = human_datetime(parse_datetime(item.get("lastModifiedDateTime", "")))
        items.append(
            Item(
                line=(
                    f"{md_link(item.get('name', '?'), item.get('webUrl', ''))} — "
                    f"{kind}, {size} bytes — modified {modified}"
                ),
                label=item.get("name", "?"),
                ref=str(item.get("id", "")),
            )
        )
    return item_list(items, f"This folder is empty.{EMPTY_IS_SUCCESS}")


# ── MCP server ───────────────────────────────────────────────

TOOLS = [
    microsoft_list_emails,
    microsoft_get_email,
    microsoft_send_email,
    microsoft_list_calendar_events,
    microsoft_create_calendar_event,
    microsoft_update_calendar_event,
    microsoft_delete_calendar_event,
    microsoft_list_files,
]

mcp = FastMCP(
    name="nova-microsoft",
    instructions=(
        "Outlook mail, Calendar and OneDrive for the Microsoft account "
        "connected to NOVA."
    ),
)

for _fn in TOOLS:
    mcp.tool()(_fn)


if __name__ == "__main__":
    transport = os.getenv("MCP_TRANSPORT", "stdio")
    logger.info("starting NOVA Microsoft MCP server", transport=transport)
    mcp.run(transport="sse" if transport == "http" else "stdio")
