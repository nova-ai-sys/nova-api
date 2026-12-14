"""What the listing tools hand the model: linked items, ids set apart, local dates.

Every provider call is faked with the provider's documented response shape;
nothing here reaches Google, Microsoft or GitHub.
"""

from __future__ import annotations

import re
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from nova_mcp.servers import _common, github, google, microsoft

MADRID = ZoneInfo("Europe/Madrid")


@pytest.fixture(autouse=True)
def madrid(monkeypatch):
    """The owner's zone, pinned so the expectations do not depend on the machine."""
    monkeypatch.setattr(_common, "user_timezone", lambda: MADRID)
    monkeypatch.setattr(google, "user_timezone", lambda: MADRID)


def _fake_api(responses):
    """A ``call_api`` stand-in answering by URL suffix, recording every call."""
    calls = []

    async def call_api(provider, method, url, *, params=None, json=None, extra_headers=None):
        calls.append({"method": method, "url": url, "params": params or {}})
        for suffix, body in responses:
            if url.endswith(suffix):
                return body(params or {}) if callable(body) else body
        raise AssertionError(f"unexpected call to {url}")

    return call_api, calls


def _visible(text: str) -> str:
    """The text a reader sees: no ids block, and link targets removed."""
    shown = text.split(_common.IDS_HEADER)[0]
    return re.sub(r"\]\([^)]*\)", "]", shown)


# ── Gmail query building ─────────────────────────────────────────────


def test_last_three_days_starts_at_local_midnight_three_days_back():
    now = datetime(2026, 12, 14, 10, 30, tzinfo=MADRID)

    query = google.build_gmail_query("", unread_only=True, newer_than_days=3, tz=MADRID, now=now)

    since = int(datetime(2026, 12, 11, 0, 0, tzinfo=MADRID).timestamp())
    assert query == f"is:unread after:{since}"


def test_last_three_days_uses_the_users_day_not_utcs():
    """Just after midnight in Madrid it is still the previous day in UTC."""
    now = datetime(2026, 12, 14, 0, 30, tzinfo=MADRID)

    query = google.build_gmail_query("", newer_than_days=3, tz=MADRID, now=now)

    assert query == f"after:{int(datetime(2026, 12, 11, tzinfo=MADRID).timestamp())}"


@pytest.mark.parametrize("written", ["after:2026/12/11", "after:2026-12-11", "newer:2026-12-11"])
def test_a_date_written_by_the_model_is_pinned_to_the_users_midnight(written):
    """Gmail reads a bare date as Pacific midnight; epoch seconds are unambiguous."""
    query = google.build_gmail_query(f"is:unread {written}", tz=MADRID)

    assert query == f"is:unread after:{int(datetime(2026, 12, 11, tzinfo=MADRID).timestamp())}"


def test_unread_is_not_added_twice():
    assert google.build_gmail_query("is:unread from:ana@x.com", unread_only=True, tz=MADRID) == (
        "is:unread from:ana@x.com"
    )


def test_no_filters_means_no_query():
    assert google.build_gmail_query("", tz=MADRID) == ""


# ── Gmail listing ────────────────────────────────────────────────────


_GMAIL_MESSAGE = {
    "id": "1a27284610e7e9f3",
    "threadId": "1a27284610e7e9f0",
    "labelIds": ["UNREAD", "INBOX"],
    "snippet": "Se ha iniciado sesi&oacute;n en tu cuenta",
    # 14 Dec 2026 03:06:47 GMT
    "internalDate": str(int(datetime(2026, 12, 14, 3, 6, 47, tzinfo=ZoneInfo("UTC")).timestamp() * 1000)),
    "payload": {
        "headers": [
            {"name": "From", "value": "Google <no-reply@accounts.google.com>"},
            {"name": "Subject", "value": "Alerta de seguridad"},
            {"name": "Date", "value": "Mon, 14 Dec 2026 03:06:47 GMT"},
        ]
    },
}


@pytest.mark.asyncio
async def test_gmail_lists_each_message_as_a_link_without_its_id(monkeypatch):
    fake, calls = _fake_api(
        [
            ("/messages", {"messages": [{"id": "1a27284610e7e9f3", "threadId": "1a27284610e7e9f0"}]}),
            ("/messages/1a27284610e7e9f3", _GMAIL_MESSAGE),
        ]
    )
    monkeypatch.setattr(google, "call_api", fake)

    async def account(_provider):
        return "owner@example.com"

    monkeypatch.setattr(google, "account_email", account)

    result = await google.google_list_emails(unread_only=True, newer_than_days=3)

    link = "https://mail.google.com/mail/?authuser=owner%40example.com#all/1a27284610e7e9f3"
    assert f"[Alerta de seguridad]({link})" in result
    # Shown in the user's zone: 03:06 GMT is 04:06 in Madrid.
    assert "Mon 14 Dec 2026, 04:06" in result
    assert "unread" in result
    assert "Se ha iniciado sesión" in result
    visible = _visible(result)
    assert "1a27284610e7e9f3" not in visible
    assert "GMT" not in visible
    # Still available for google_get_email.
    assert "1a27284610e7e9f3 (thread 1a27284610e7e9f0)" in result.split(_common.IDS_HEADER)[1]
    # The query was built by the tool, not by the model.
    assert calls[0]["params"]["q"].startswith("is:unread after:")


@pytest.mark.asyncio
async def test_an_empty_mailbox_is_reported_as_a_successful_result(monkeypatch):
    fake, _ = _fake_api([("/messages", {"resultSizeEstimate": 0})])
    monkeypatch.setattr(google, "call_api", fake)

    result = await google.google_list_emails(unread_only=True, newer_than_days=3)

    assert result.startswith("No emails matched")
    assert "not an error" in result


def test_gmail_link_without_a_known_account():
    assert google.gmail_link("abc") == "https://mail.google.com/mail/#all/abc"


# ── Google Calendar ──────────────────────────────────────────────────


_GOOGLE_EVENT = {
    "kind": "calendar#event",
    "id": "fo5j0rlcguok46rt8ec30cnho8",
    "htmlLink": "https://www.google.com/calendar/event?eid=Zm81ajBybGNn",
    "summary": "Avengers: Doomsday",
    "location": "Cinema",
    "start": {"dateTime": "2026-12-17T21:45:00+01:00", "timeZone": "Europe/Madrid"},
    "end": {"dateTime": "2026-12-18T00:30:00+01:00", "timeZone": "Europe/Madrid"},
}


@pytest.mark.asyncio
async def test_calendar_lists_each_event_as_its_html_link(monkeypatch):
    fake, calls = _fake_api(
        [
            (
                "/calendars/primary/events",
                {"items": [_GOOGLE_EVENT, {"id": "allday1", "summary": "Holiday", "htmlLink": "https://cal/h", "start": {"date": "2026-12-18"}, "end": {"date": "2026-12-19"}}]},
            )
        ]
    )
    monkeypatch.setattr(google, "call_api", fake)

    result = await google.google_list_calendar_events(time_min="2026-12-14", time_max="2026-12-20")

    assert (
        "- [Avengers: Doomsday](https://www.google.com/calendar/event?eid=Zm81ajBybGNn)"
        " — Thu 17 Dec 2026, 21:45 · Cinema"
    ) in result
    assert "- [Holiday](https://cal/h) — Fri 18 Dec 2026 (all day)" in result
    assert "fo5j0rlcguok46rt8ec30cnho8" not in _visible(result)
    assert "Avengers: Doomsday: fo5j0rlcguok46rt8ec30cnho8" in result
    # Bare dates became the user's day bounds, which the API accepts.
    assert calls[0]["params"]["timeMin"] == "2026-12-14T00:00:00+01:00"
    assert calls[0]["params"]["timeMax"] == "2026-12-21T00:00:00+01:00"


@pytest.mark.asyncio
async def test_an_empty_calendar_range_is_a_result(monkeypatch):
    fake, _ = _fake_api([("/calendars/primary/events", {"items": []})])
    monkeypatch.setattr(google, "call_api", fake)

    result = await google.google_list_calendar_events()

    assert result.startswith("No events") and "not an error" in result


def test_same_day_events_show_their_end_time():
    item = google.format_google_event(
        {**_GOOGLE_EVENT, "end": {"dateTime": "2026-12-17T23:00:00+01:00"}}, MADRID
    )
    assert "Thu 17 Dec 2026, 21:45–23:00" in item.line


# ── Drive ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_drive_files_link_to_their_web_view(monkeypatch):
    fake, _ = _fake_api(
        [
            (
                "/files",
                {"files": [{"id": "1AbC", "name": "Budget", "mimeType": "application/vnd.google-apps.spreadsheet", "modifiedTime": "2026-12-10T09:00:00.000Z", "webViewLink": "https://docs.google.com/spreadsheets/d/1AbC/edit"}]},
            )
        ]
    )
    monkeypatch.setattr(google, "call_api", fake)

    result = await google.google_list_drive_files()

    assert "[Budget](https://docs.google.com/spreadsheets/d/1AbC/edit) — spreadsheet — modified Thu 10 Dec 2026, 10:00" in result
    assert "1AbC" not in _visible(result).replace("/d/1AbC/", "")


# ── Microsoft ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_outlook_messages_link_to_their_web_link(monkeypatch):
    fake, calls = _fake_api(
        [
            (
                "/me/messages",
                {"value": [{"id": "AAMkAGI2", "subject": "Factura", "isRead": False, "receivedDateTime": "2026-12-13T08:15:00Z", "bodyPreview": "Adjunto la factura", "webLink": "https://outlook.office365.com/owa/?ItemID=AAMkAGI2&exvsurl=1&viewmodel=ReadMessageItem", "from": {"emailAddress": {"name": "Ana", "address": "ana@x.com"}}}]},
            )
        ]
    )
    monkeypatch.setattr(microsoft, "call_api", fake)

    result = await microsoft.microsoft_list_emails(unread_only=True, newer_than_days=3)

    assert result.startswith(
        "- [Factura](https://outlook.office365.com/owa/?ItemID=AAMkAGI2&exvsurl=1&viewmodel=ReadMessageItem)"
        " — from Ana <ana@x.com> — Sun 13 Dec 2026, 09:15 · unread"
    )
    assert "AAMkAGI2" not in _visible(result)
    params = calls[0]["params"]
    assert "webLink" in params["$select"]
    # Ordered property first, or Graph answers InefficientFilter.
    assert params["$filter"].startswith("receivedDateTime ge ")
    assert "isRead eq false" in params["$filter"]


@pytest.mark.asyncio
async def test_outlook_events_link_to_their_web_link(monkeypatch):
    fake, calls = _fake_api(
        [
            (
                "/me/calendarView",
                {"value": [{"id": "AAMkEvt", "subject": "Dentist", "isAllDay": False, "webLink": "https://outlook.office365.com/owa/?itemid=AAMkEvt&exvsurl=1&path=/calendar/item", "start": {"dateTime": "2026-12-15T09:00:00.0000000", "timeZone": "UTC"}, "end": {"dateTime": "2026-12-15T09:30:00.0000000", "timeZone": "UTC"}, "location": {"displayName": "Clinic"}}]},
            )
        ]
    )
    monkeypatch.setattr(microsoft, "call_api", fake)

    result = await microsoft.microsoft_list_calendar_events()

    assert "- [Dentist](https://outlook.office365.com/owa/?itemid=AAMkEvt&exvsurl=1&path=/calendar/item) — Tue 15 Dec 2026, 10:00–10:30 · Clinic" in result
    assert "webLink" in calls[0]["params"]["$select"]


@pytest.mark.asyncio
async def test_onedrive_files_link_to_their_web_url(monkeypatch):
    fake, _ = _fake_api(
        [("/me/drive/root/children", {"value": [{"id": "01X", "name": "CV.pdf", "size": 10, "file": {}, "lastModifiedDateTime": "2026-12-01T12:00:00Z", "webUrl": "https://onedrive.live.com/?id=01X"}]})]
    )
    monkeypatch.setattr(microsoft, "call_api", fake)

    result = await microsoft.microsoft_list_files()

    assert "[CV.pdf](https://onedrive.live.com/?id=01X)" in result


# ── GitHub ───────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_github_issues_and_pulls_lead_with_their_html_url(monkeypatch):
    async def fake_get(url, params=None):
        if url.endswith("/issues"):
            return [{"number": 12, "title": "Crash on start", "state": "open", "labels": [], "html_url": "https://github.com/o/r/issues/12"}]
        return [{"number": 7, "title": "Fix", "head": {"ref": "fix"}, "base": {"ref": "main"}, "user": {"login": "dev"}, "html_url": "https://github.com/o/r/pull/7"}]

    monkeypatch.setattr(github, "_get", fake_get)

    assert "[#12 Crash on start](https://github.com/o/r/issues/12) (open)" in await github.github_list_issues("o/r")
    assert "[#7 Fix](https://github.com/o/r/pull/7)" in await github.github_list_pull_requests("o/r")


# ── Helpers ──────────────────────────────────────────────────────────


def test_md_link_keeps_brackets_from_breaking_the_link():
    assert _common.md_link("[URGENT] pay", "https://x/y") == "[(URGENT) pay](https://x/y)"
    assert _common.md_link("No link", "") == "No link"


def test_parse_datetime_reads_graph_and_google_shapes():
    assert _common.parse_datetime("2026-12-15T09:00:00.0000000", "UTC") == datetime(
        2026, 12, 15, 9, tzinfo=ZoneInfo("UTC")
    )
    assert _common.parse_datetime("2026-12-10T09:00:00.000Z").utcoffset().total_seconds() == 0
    assert _common.parse_datetime("not a date") is None
