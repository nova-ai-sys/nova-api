"""MCP server exposing the user's Google account to the agent.

Covers Gmail, Calendar, Drive, Sheets and Docs through the connection
established from NOVA's connections panel.

Run standalone::

    uv run python -m nova_mcp.servers.google
"""

from __future__ import annotations

import base64
import html
import os
import re
from datetime import date, datetime, timezone, tzinfo
from email.message import EmailMessage
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List
from urllib.parse import quote

import structlog
from fastmcp import FastMCP

from nova_mcp.servers._common import (
    EMPTY_IS_SUCCESS,
    Item,
    ServiceError,
    account_email,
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
    user_timezone,
)

logger = structlog.stdlib.get_logger(__name__)

PROVIDER = "google"

_GMAIL = "https://gmail.googleapis.com/gmail/v1/users/me"
_CALENDAR = "https://www.googleapis.com/calendar/v3"
_DRIVE = "https://www.googleapis.com/drive/v3"
_SHEETS = "https://sheets.googleapis.com/v4/spreadsheets"
_DOCS = "https://docs.googleapis.com/v1/documents"


# ── Gmail ────────────────────────────────────────────────────

#: Gmail reads a date-only ``after:2026/12/11`` as midnight Pacific time, not
#: the user's midnight, and models write it with dashes as often as slashes.
#: Rewriting it to epoch seconds pins it to the user's own day.
_GMAIL_DATE = re.compile(
    r"\b(after|before|newer|older):(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b", re.IGNORECASE
)


def build_gmail_query(
    query: str = "",
    unread_only: bool = False,
    newer_than_days: int = 0,
    *,
    tz: tzinfo | None = None,
    now: datetime | None = None,
) -> str:
    """Assemble the Gmail search for a listing, in the user's time zone."""
    zone = tz or user_timezone()

    def to_epoch(match: re.Match) -> str:
        operator = match.group(1).lower()
        operator = {"newer": "after", "older": "before"}.get(operator, operator)
        year, month, day = (int(match.group(i)) for i in (2, 3, 4))
        try:
            midnight = datetime(year, month, day, tzinfo=zone)
        except ValueError:
            return match.group(0)
        return f"{operator}:{int(midnight.timestamp())}"

    parts = [_GMAIL_DATE.sub(to_epoch, (query or "").strip())] if (query or "").strip() else []
    if unread_only and not re.search(r"\b(is|label):unread\b", query or "", re.IGNORECASE):
        parts.append("is:unread")
    if newer_than_days and newer_than_days > 0:
        since = start_of_days_ago(newer_than_days, zone, now)
        parts.append(f"after:{int(since.timestamp())}")
    return " ".join(parts)


def gmail_link(message_id: str, account: str = "") -> str:
    """Web link that opens one message in Gmail, in the right signed-in account.

    ``authuser`` takes the address, so the link opens in the connected account
    even when the browser is signed in to several.
    """
    base = "https://mail.google.com/mail/"
    if account:
        base += f"?authuser={quote(account, safe='')}"
    return f"{base}#all/{message_id}"


def format_gmail_message(
    detail: Dict[str, Any], account: str = "", tz: tzinfo | None = None
) -> Item:
    """One Gmail message as a linked line plus its ids."""
    message_id = str(detail.get("id", ""))
    headers = {
        h["name"]: h["value"] for h in (detail.get("payload") or {}).get("headers", [])
    }
    subject = headers.get("Subject") or "(no subject)"
    when = "?"
    if detail.get("internalDate"):
        when = human_datetime(
            datetime.fromtimestamp(int(detail["internalDate"]) / 1000, timezone.utc), tz
        )
    elif headers.get("Date"):
        try:
            when = human_datetime(parsedate_to_datetime(headers["Date"]), tz)
        except (TypeError, ValueError):
            when = headers["Date"]
    unread = " · unread" if "UNREAD" in (detail.get("labelIds") or []) else ""
    snippet = truncate(html.unescape(detail.get("snippet") or ""), 120)
    line = (
        f"{md_link(subject, gmail_link(message_id, account) if message_id else '')} — "
        f"from {headers.get('From', '?')} — {when}{unread}"
    )
    if snippet:
        line += f" — {snippet}"
    ref = message_id
    if detail.get("threadId") and detail.get("threadId") != message_id:
        ref += f" (thread {detail['threadId']})"
    return Item(line=line, label=subject, ref=ref)


async def google_list_emails(
    max_results: int = 10,
    query: str = "",
    unread_only: bool = False,
    newer_than_days: int = 0,
) -> str:
    """List emails from the user's Gmail, newest first, each with a link to open it.

    Args:
        max_results: How many messages to return (1-25).
        query: Optional Gmail search such as 'from:ana@x.com' or 'subject:invoice'. Leave empty for the newest messages.
        unread_only: True to return only unread messages.
        newer_than_days: Only messages from the last N days (whole days in the user's time zone, today included), e.g. 3 for "the last 3 days". 0 for no date limit.
    """
    try:
        search = build_gmail_query(query, unread_only, newer_than_days)
        params: Dict[str, Any] = {"maxResults": max(1, min(max_results, 25))}
        if search:
            params["q"] = search
        listing = await call_api(PROVIDER, "GET", f"{_GMAIL}/messages", params=params)

        ids = [m["id"] for m in (listing or {}).get("messages", [])]
        if not ids:
            searched = f" (search: {search})" if search else ""
            return f"No emails matched{searched}.{EMPTY_IS_SUCCESS}"

        account = await account_email(PROVIDER)
        items: List[Item] = []
        for message_id in ids:
            detail = await call_api(
                PROVIDER,
                "GET",
                f"{_GMAIL}/messages/{message_id}",
                params={
                    "format": "metadata",
                    "metadataHeaders": ["From", "Subject", "Date"],
                },
            )
            items.append(format_gmail_message({"id": message_id, **(detail or {})}, account))
        return item_list(items, "No emails matched.")
    except ServiceError as exc:
        return str(exc)


async def google_get_email(message_id: str) -> str:
    """Read the full body of one Gmail message.

    Args:
        message_id: Message id from the ids block of ``google_list_emails``.
    """
    try:
        detail = await call_api(
            PROVIDER, "GET", f"{_GMAIL}/messages/{message_id}", params={"format": "full"}
        )
    except ServiceError as exc:
        return str(exc)

    payload = (detail or {}).get("payload", {})
    headers = {h["name"]: h["value"] for h in payload.get("headers", [])}
    body = _extract_plain_body(payload) or detail.get("snippet", "")

    return (
        f"From: {headers.get('From', '?')}\n"
        f"To: {headers.get('To', '?')}\n"
        f"Date: {headers.get('Date', '?')}\n"
        f"Subject: {headers.get('Subject', '(no subject)')}\n\n"
        f"{truncate(body, 4000)}"
    )


def _extract_plain_body(payload: Dict[str, Any]) -> str:
    """Walk a Gmail MIME tree and return the first text/plain part."""
    if payload.get("mimeType") == "text/plain":
        data = payload.get("body", {}).get("data")
        if data:
            return base64.urlsafe_b64decode(data + "==").decode("utf-8", "replace")

    for part in payload.get("parts", []) or []:
        found = _extract_plain_body(part)
        if found:
            return found
    return ""


async def google_send_email(to: str, subject: str, body: str, cc: str = "") -> str:
    """Send an email from the user's Gmail account.

    Args:
        to: Recipient address, or several separated by commas.
        subject: Subject line.
        body: Plain-text message body.
        cc: Optional carbon-copy addresses, comma separated.
    """
    message = EmailMessage()
    message["To"] = to
    message["Subject"] = subject
    if cc:
        message["Cc"] = cc
    message.set_content(body)

    raw = base64.urlsafe_b64encode(message.as_bytes()).decode()

    try:
        sent = await call_api(
            PROVIDER, "POST", f"{_GMAIL}/messages/send", json={"raw": raw}
        )
    except ServiceError as exc:
        return str(exc)

    return f"Email sent to {to} (id {sent.get('id', '?')})."


# ── Calendar ─────────────────────────────────────────────────

def format_google_event(event: Dict[str, Any], tz: tzinfo | None = None) -> Item:
    """One Google Calendar event as a linked line plus its id.

    ``htmlLink`` is the event's page in Google Calendar — what the user should
    click — and the id is what update/delete need.
    """
    title = event.get("summary") or "(no title)"
    start, end = event.get("start") or {}, event.get("end") or {}
    if start.get("dateTime"):
        when = human_span(
            parse_datetime(start["dateTime"], start.get("timeZone", "")),
            parse_datetime(end.get("dateTime", ""), end.get("timeZone", "")),
            tz,
        )
    elif start.get("date"):
        when = f"{human_date(date.fromisoformat(start['date']))} (all day)"
    else:
        when = "?"
    line = f"{md_link(title, event.get('htmlLink', ''))} — {when}"
    if event.get("location"):
        line += f" · {truncate(event['location'], 80)}"
    return Item(line=line, label=title, ref=str(event.get("id", "")))


async def google_list_calendar_events(
    max_results: int = 10, time_min: str = "", time_max: str = ""
) -> str:
    """List events from the user's primary Google Calendar, each with a link to open it.

    Args:
        max_results: How many events to return (1-25).
        time_min: Optional lower bound: RFC3339 such as "2026-08-02T00:00:00+02:00", or a date such as "2026-08-02" for the start of that day in the user's time zone. Defaults to now.
        time_max: Optional upper bound: RFC3339, or a date such as "2026-08-09" for the end of that day.
    """
    params: Dict[str, Any] = {
        "maxResults": max(1, min(max_results, 25)),
        "singleEvents": "true",
        "orderBy": "startTime",
        "timeMin": rfc3339_bound(time_min) or datetime.now(timezone.utc).isoformat(),
    }
    if time_max:
        params["timeMax"] = rfc3339_bound(time_max, end=True)

    try:
        data = await call_api(
            PROVIDER, "GET", f"{_CALENDAR}/calendars/primary/events", params=params
        )
    except ServiceError as exc:
        return str(exc)

    items = [format_google_event(event) for event in (data or {}).get("items", [])]
    return item_list(items, f"No events in this range.{EMPTY_IS_SUCCESS}")


async def google_create_calendar_event(
    summary: str,
    start: str,
    end: str,
    description: str = "",
    location: str = "",
    attendees: str = "",
) -> str:
    """Create an event in the user's primary Google Calendar.

    Args:
        summary: Event title.
        start: Start time in RFC3339, e.g. "2026-08-05T10:00:00+02:00".
        end: End time in RFC3339.
        description: Optional longer description.
        location: Optional location.
        attendees: Optional guest emails, comma separated.
    """
    body: Dict[str, Any] = {
        "summary": summary,
        "start": {"dateTime": start},
        "end": {"dateTime": end},
    }
    if description:
        body["description"] = description
    if location:
        body["location"] = location
    if attendees:
        body["attendees"] = [
            {"email": a.strip()} for a in attendees.split(",") if a.strip()
        ]

    try:
        event = await call_api(
            PROVIDER, "POST", f"{_CALENDAR}/calendars/primary/events", json=body
        )
    except ServiceError as exc:
        return str(exc)

    event = event or {}
    return event_result(
        "created", summary, event.get("id", ""), event.get("htmlLink", "")
    )


async def google_update_calendar_event(
    event_id: str,
    summary: str = "",
    start: str = "",
    end: str = "",
    description: str = "",
    location: str = "",
) -> str:
    """Change an existing event in the user's primary Google Calendar.

    Only the fields you pass are modified; leave the rest empty to keep them.
    Call google_list_calendar_events first to find the event id.

    Args:
        event_id: Id of the event, from the ids block of google_list_calendar_events.
        summary: New title, if it should change.
        start: New start time in RFC3339, if it should change.
        end: New end time in RFC3339, if it should change.
        description: New description, if it should change.
        location: New location, if it should change.
    """
    patch: Dict[str, Any] = {}
    if summary:
        patch["summary"] = summary
    if start:
        patch["start"] = {"dateTime": start}
    if end:
        patch["end"] = {"dateTime": end}
    if description:
        patch["description"] = description
    if location:
        patch["location"] = location

    if not patch:
        return "Nothing to change — provide at least one field to update."

    try:
        event = await call_api(
            PROVIDER,
            "PATCH",
            f"{_CALENDAR}/calendars/primary/events/{event_id}",
            json=patch,
        )
    except ServiceError as exc:
        return str(exc)

    event = event or {}
    return event_result(
        "updated",
        summary or event.get("summary", ""),
        event.get("id", event_id),
        event.get("htmlLink", ""),
    )


async def google_delete_calendar_event(event_id: str) -> str:
    """Delete an event from the user's primary Google Calendar.

    Call google_list_calendar_events first to find the event id. Deleting one
    occurrence of a recurring event requires that occurrence's own id.

    Args:
        event_id: Id of the event, from the ids block of google_list_calendar_events.
    """
    try:
        await call_api(
            PROVIDER, "DELETE", f"{_CALENDAR}/calendars/primary/events/{event_id}"
        )
    except ServiceError as exc:
        return str(exc)

    return f"Event {event_id} deleted."


# ── Drive, Sheets and Docs ───────────────────────────────────

async def google_list_drive_files(query: str = "", max_results: int = 15) -> str:
    """List files in the user's Google Drive.

    Args:
        query: Optional Drive query, e.g. "name contains 'budget'" or
            "mimeType='application/vnd.google-apps.spreadsheet'".
        max_results: How many files to return (1-50).
    """
    params: Dict[str, Any] = {
        "pageSize": max(1, min(max_results, 50)),
        "fields": "files(id,name,mimeType,modifiedTime,webViewLink)",
        "orderBy": "modifiedTime desc",
    }
    if query:
        params["q"] = query

    try:
        data = await call_api(PROVIDER, "GET", f"{_DRIVE}/files", params=params)
    except ServiceError as exc:
        return str(exc)

    items = []
    for f in (data or {}).get("files", []):
        kind = (f.get("mimeType") or "?").split(".")[-1].split("/")[-1]
        modified = human_datetime(parse_datetime(f.get("modifiedTime", "")))
        items.append(
            Item(
                line=f"{md_link(f.get('name', '?'), f.get('webViewLink', ''))} — {kind} — modified {modified}",
                label=f.get("name", "?"),
                ref=str(f.get("id", "")),
            )
        )
    return item_list(items, f"No files matched.{EMPTY_IS_SUCCESS}")


async def google_create_spreadsheet(title: str, sheet_name: str = "Sheet1") -> str:
    """Create a new Google Sheets spreadsheet.

    Args:
        title: Name of the spreadsheet.
        sheet_name: Name of its first tab.
    """
    body = {
        "properties": {"title": title},
        "sheets": [{"properties": {"title": sheet_name}}],
    }
    try:
        sheet = await call_api(PROVIDER, "POST", _SHEETS, json=body)
    except ServiceError as exc:
        return str(exc)

    return (
        f"Spreadsheet '{title}' created (id {sheet.get('spreadsheetId')}): "
        f"{sheet.get('spreadsheetUrl', '')}"
    )


async def google_append_sheet_rows(
    spreadsheet_id: str, rows: str, sheet_name: str = "Sheet1"
) -> str:
    """Append rows to an existing Google Sheets spreadsheet.

    Args:
        spreadsheet_id: Id of the target spreadsheet.
        rows: Rows to append, one per line, with cells separated by a pipe character. For example a line reading 'Coffee|3.50' appends two cells.
        sheet_name: Tab to append to.
    """
    values = [line.split("|") for line in rows.splitlines() if line.strip()]
    if not values:
        return "No rows to append — provide at least one line."

    try:
        result = await call_api(
            PROVIDER,
            "POST",
            f"{_SHEETS}/{spreadsheet_id}/values/{sheet_name}:append",
            params={"valueInputOption": "USER_ENTERED"},
            json={"values": values},
        )
    except ServiceError as exc:
        return str(exc)

    updated = (result or {}).get("updates", {}).get("updatedRows", len(values))
    return f"Appended {updated} row(s) to '{sheet_name}'."


async def google_create_document(title: str, content: str = "") -> str:
    """Create a new Google Docs document.

    Args:
        title: Document title.
        content: Optional initial body text.
    """
    try:
        doc = await call_api(PROVIDER, "POST", _DOCS, json={"title": title})
        document_id = doc.get("documentId")

        if content and document_id:
            await call_api(
                PROVIDER,
                "POST",
                f"{_DOCS}/{document_id}:batchUpdate",
                json={
                    "requests": [
                        {"insertText": {"location": {"index": 1}, "text": content}}
                    ]
                },
            )
    except ServiceError as exc:
        return str(exc)

    return (
        f"Document '{title}' created: "
        f"https://docs.google.com/document/d/{document_id}/edit"
    )


# ── MCP server ───────────────────────────────────────────────

#: Single source of truth — registered with FastMCP below and bridged into
#: LangChain tools by :mod:`nova_mcp.builtin`.
TOOLS = [
    google_list_emails,
    google_get_email,
    google_send_email,
    google_list_calendar_events,
    google_create_calendar_event,
    google_update_calendar_event,
    google_delete_calendar_event,
    google_list_drive_files,
    google_create_spreadsheet,
    google_append_sheet_rows,
    google_create_document,
]

mcp = FastMCP(
    name="nova-google",
    instructions=(
        "Gmail, Calendar, Drive, Sheets and Docs for the Google account "
        "connected to NOVA."
    ),
)

for _fn in TOOLS:
    mcp.tool()(_fn)


if __name__ == "__main__":
    transport = os.getenv("MCP_TRANSPORT", "stdio")
    logger.info("starting NOVA Google MCP server", transport=transport)
    mcp.run(transport="sse" if transport == "http" else "stdio")
