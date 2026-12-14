"""Browsing the user's Google Drive, for adding documents to a project.

Read-only: these calls list the places a person keeps files (My Drive, what
was shared with them, starred and recent files, and each shared drive), the
contents of a folder a page at a time, and download one file. They are made
on the user's own request with the token of their own connection, so no
confirmation is asked: nothing in the drive changes.

Every request asks for items in shared drives too (``supportsAllDrives`` and
``includeItemsFromAllDrives``); inside a shared drive the request is scoped
to it (``corpora=drive`` with its ``driveId``). Google answers a burst of
requests with 429, or 403 with a rate-limit reason: those are retried after
a growing wait, so a folder of hundreds of files gets through.
"""

from __future__ import annotations

import asyncio
import random
import re
from dataclasses import dataclass
from typing import Any

import httpx
import structlog

from brain.documents import _GOOGLE_EXPORT, _MIME, ALLOWED, MAX_FILE_SIZE, UnsupportedDocument, extension

logger = structlog.stdlib.get_logger(__name__)

DRIVE_API = "https://www.googleapis.com/drive/v3"
FOLDER = "application/vnd.google-apps.folder"
SHORTCUT = "application/vnd.google-apps.shortcut"
TIMEOUT = 60
#: Items per page when the interface browses; a folder import asks for the maximum.
PAGE_SIZE = 50
WALK_PAGE_SIZE = 1000
#: Shared drives listed at most; nobody scrolls past this many.
MAX_SHARED_DRIVES = 300
#: How far up a folder's path is followed for its breadcrumbs.
MAX_PATH_DEPTH = 20
#: Tries after the first for a request Google turned down for its rate.
RETRIES = 5
MAX_WAIT = 32.0

FILE_FIELDS = (
    "id,name,mimeType,modifiedTime,size,iconLink,webViewLink,driveId,parents,"
    "owners(displayName),shortcutDetails(targetId,targetMimeType)"
)

#: Place ids the interface sends; a shared drive is ``drive:<its id>``.
MY_DRIVE = "my-drive"
SHARED_WITH_ME = "shared-with-me"
STARRED = "starred"
RECENT = "recent"
_FIXED_PLACES = (MY_DRIVE, SHARED_WITH_ME, STARRED, RECENT)

_ID = re.compile(r"[A-Za-z0-9_\-]{1,200}")
_READABLE_MIMES = set(_GOOGLE_EXPORT) | set(_MIME.values())

#: Tests swap these: a fake transport for Google, a wait that does not wait.
_transport: httpx.AsyncBaseTransport | None = None
_sleep = asyncio.sleep


class BadRequest(UnsupportedDocument):
    """A place, folder or page the API was asked for that cannot be one."""


def valid_id(value: str | None) -> bool:
    return bool(value) and bool(_ID.fullmatch(value or "")) and bool(re.search(r"[A-Za-z0-9]", value or ""))


def _check_id(value: str, what: str = "id") -> str:
    if not valid_id(value):
        raise BadRequest(f"That {what} is not valid.")
    return value


def client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=True, transport=_transport)


async def token() -> str:
    from nova_mcp.servers._common import require_token

    return await require_token("google")


# ── Requests with patience ──────────────────────────────────────────


def _rate_limited(resp: httpx.Response) -> bool:
    if resp.status_code in (429, 500, 502, 503, 504):
        return True
    if resp.status_code != 403:
        return False
    try:
        errors = resp.json().get("error", {}).get("errors", [])
    except Exception:  # noqa: BLE001 - a body that is not JSON is not a rate limit
        return False
    return any(e.get("reason") in ("rateLimitExceeded", "userRateLimitExceeded") for e in errors if isinstance(e, dict))


def _wait(attempt: int, resp: httpx.Response) -> float:
    after = resp.headers.get("Retry-After", "")
    if after.isdigit():
        return min(float(after), MAX_WAIT)
    return min(2.0**attempt + random.random(), MAX_WAIT)


async def get(http: httpx.AsyncClient, access: str, url: str, params: dict[str, Any] | None = None) -> httpx.Response:
    """GET from Google, retrying a rate-limited answer; raises for any other error."""
    for attempt in range(RETRIES + 1):
        resp = await http.get(url, headers={"Authorization": f"Bearer {access}"}, params=params)
        if attempt < RETRIES and _rate_limited(resp):
            wait = _wait(attempt, resp)
            logger.info("drive rate limited, waiting", status=resp.status_code, wait=round(wait, 1))
            await _sleep(wait)
            continue
        resp.raise_for_status()
        return resp
    raise AssertionError("unreachable")  # pragma: no cover


def error_reason(exc: BaseException) -> str:
    """A short word for why one file could not be read, for the import's summary."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        try:
            reasons = {e.get("reason") for e in exc.response.json().get("error", {}).get("errors", [])}
        except Exception:  # noqa: BLE001
            reasons = set()
        if "exportSizeLimitExceeded" in reasons:
            return "too_large"
        if code in (401, 403):
            return "access"
        if code == 404:
            return "not_found"
        return "service"
    if isinstance(exc, httpx.HTTPError):
        return "network"
    if isinstance(exc, UnsupportedDocument):
        text = str(exc)
        if "too large" in text or "larger than" in text:
            return "too_large"
        if "no text" in text:
            return "no_text"
        return "unreadable"
    return "failed"


# ── Items ───────────────────────────────────────────────────────────


def category(mime: str, name: str) -> str:
    """What kind of thing a file NOVA cannot read is, so the summary can say so."""
    mime = (mime or "").lower()
    if mime.startswith("video/"):
        return "video"
    if mime.startswith("image/") or mime == "application/vnd.google-apps.drawing":
        return "image"
    if mime.startswith("audio/"):
        return "audio"
    if mime in ("application/zip", "application/x-zip-compressed", "application/x-7z-compressed", "application/x-rar-compressed"):
        return "archive"
    return "other"


def readable(mime: str, name: str) -> bool:
    """NOVA can read this file, exported first if it is a Google Doc, Sheet or Slides."""
    if mime in _GOOGLE_EXPORT:
        return True
    if mime.startswith("application/vnd.google-apps."):
        return False
    return mime in _READABLE_MIMES or extension(name) in ALLOWED


@dataclass
class Item:
    """One entry of a folder, shortcuts already followed to what they point at."""

    id: str
    name: str
    mime: str
    modified: str | None
    size: int
    url: str | None
    drive_id: str | None
    owner: str | None
    icon: str | None
    #: The shortcut's own id, when this item was reached through one.
    via: str | None = None

    @property
    def folder(self) -> bool:
        return self.mime == FOLDER

    @property
    def supported(self) -> bool:
        return self.folder or readable(self.mime, self.name)

    def view(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "mime": self.mime,
            "folder": self.folder,
            "supported": self.supported,
            "modified": self.modified,
            "size": self.size or None,
            "owner": self.owner,
            "icon_link": self.icon,
            "url": self.url,
            "drive_id": self.drive_id,
            "shortcut": self.via is not None,
        }


def _size(value: Any) -> int:
    try:
        return max(int(value or 0), 0)
    except (TypeError, ValueError):
        return 0


def item(raw: dict[str, Any]) -> Item | None:
    """An :class:`Item` from a Drive ``File`` resource, or ``None`` if it has no usable id."""
    file_id, mime = raw.get("id"), raw.get("mimeType") or ""
    via = None
    if mime == SHORTCUT:
        details = raw.get("shortcutDetails") or {}
        via, file_id, mime = file_id, details.get("targetId"), details.get("targetMimeType") or ""
    if not isinstance(file_id, str) or not valid_id(file_id):
        return None
    owners = raw.get("owners") or []
    owner = owners[0].get("displayName") if owners and isinstance(owners[0], dict) else None
    return Item(
        id=file_id,
        name=str(raw.get("name") or "Untitled")[:300],
        mime=str(mime),
        modified=raw.get("modifiedTime"),
        size=_size(raw.get("size")),
        url=raw.get("webViewLink"),
        drive_id=raw.get("driveId"),
        owner=owner,
        icon=raw.get("iconLink"),
        via=via,
    )


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("'", "\\'")


# ── Places ──────────────────────────────────────────────────────────


async def places() -> list[dict[str, Any]]:
    """My Drive, Shared with me, Starred, Recent, then each shared drive by name."""
    access = await token()
    found: list[dict[str, Any]] = [
        {"id": MY_DRIVE, "kind": "my_drive", "name": None},
        {"id": SHARED_WITH_ME, "kind": "shared_with_me", "name": None},
        {"id": STARRED, "kind": "starred", "name": None},
        {"id": RECENT, "kind": "recent", "name": None},
    ]
    drives: list[dict[str, Any]] = []
    page: str | None = None
    async with client() as http:
        while len(drives) < MAX_SHARED_DRIVES:
            params: dict[str, Any] = {"pageSize": 100, "fields": "nextPageToken,drives(id,name)"}
            if page:
                params["pageToken"] = page
            body = (await get(http, access, f"{DRIVE_API}/drives", params)).json()
            for drive in body.get("drives", []):
                if isinstance(drive, dict) and valid_id(drive.get("id")):
                    drives.append({"id": f"drive:{drive['id']}", "kind": "shared_drive", "name": str(drive.get("name") or "")})
            page = body.get("nextPageToken")
            if not page:
                break
    drives.sort(key=lambda d: d["name"].casefold())
    return found + drives[:MAX_SHARED_DRIVES]


def shared_drive_of(place: str) -> str | None:
    if place.startswith("drive:"):
        return _check_id(place.removeprefix("drive:"), "shared drive")
    if place not in _FIXED_PLACES:
        raise BadRequest("That place is not one NOVA knows.")
    return None


def _scope(params: dict[str, Any], drive_id: str | None) -> dict[str, Any]:
    params.update({"supportsAllDrives": "true", "includeItemsFromAllDrives": "true"})
    if drive_id:
        params.update({"corpora": "drive", "driveId": drive_id})
    else:
        params["corpora"] = "user"
    return params


def _browse_query(place: str, folder: str | None, drive_id: str | None, search: str) -> tuple[str, str]:
    """The Drive ``q`` and ``orderBy`` for a place, a folder in it, or a search there."""
    conditions = ["trashed = false"]
    order = "folder,name_natural"
    if search:
        conditions.append(f"name contains '{_escape(search)}'")
        order = "folder,modifiedTime desc"
    if folder:
        conditions.append(f"'{folder}' in parents")
    elif drive_id:
        if not search:
            conditions.append(f"'{drive_id}' in parents")
    elif place == MY_DRIVE:
        conditions.append("'me' in owners" if search else "'root' in parents")
    elif place == SHARED_WITH_ME:
        conditions.append("sharedWithMe = true")
        if not search:
            order = "folder,sharedWithMeTime desc"
    elif place == STARRED:
        conditions.append("starred = true")
    elif place == RECENT:
        conditions.append(f"mimeType != '{FOLDER}'")
        order = "viewedByMeTime desc"
    # A search inside a folder looks at that folder only: Drive cannot search below one.
    return " and ".join(conditions), order


async def browse(
    place: str,
    folder: str | None = None,
    search: str = "",
    page_token: str | None = None,
    with_path: bool = False,
) -> dict[str, Any]:
    """One page of a place or of a folder in it: folders first, then files by name."""
    drive_id = shared_drive_of(place)
    if folder:
        _check_id(folder, "folder")
    search = search.strip()[:200]
    if page_token is not None and (not page_token or len(page_token) > 2000):
        raise BadRequest("That page is not valid.")
    q, order = _browse_query(place, folder, drive_id, search)
    params = _scope(
        {"q": q, "orderBy": order, "pageSize": PAGE_SIZE, "fields": f"nextPageToken,incompleteSearch,files({FILE_FIELDS})"},
        drive_id,
    )
    if page_token:
        params["pageToken"] = page_token
    access = await token()
    async with client() as http:
        body = (await get(http, access, f"{DRIVE_API}/files", params)).json()
        trail = await path(http, access, place, folder) if (with_path and folder) else None
    items = [i for i in (item(raw) for raw in body.get("files", []) if isinstance(raw, dict)) if i is not None]
    # Drive orders a page; a shortcut to a folder sorts as a file there. Folders first, always.
    items.sort(key=lambda i: not i.folder)
    return {
        "items": [i.view() for i in items],
        "next_page_token": body.get("nextPageToken"),
        "incomplete": bool(body.get("incompleteSearch")),
        "path": trail,
    }


async def path(http: httpx.AsyncClient, access: str, place: str, folder: str) -> list[dict[str, str]]:
    """The folders from the place down to ``folder``, for breadcrumbs.

    The root of My Drive and of a shared drive is the place itself, so it is
    left out. A folder shared with the user may sit under folders they cannot
    see: the path starts at the highest one they can.
    """
    drive_id = shared_drive_of(place)
    trail: list[dict[str, str]] = []
    current: str | None = folder
    while current and len(trail) < MAX_PATH_DEPTH:
        if current == drive_id:
            break
        try:
            resp = await get(
                http, access, f"{DRIVE_API}/files/{current}",
                {"fields": "id,name,parents,driveId", "supportsAllDrives": "true"},
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (403, 404) and trail:
                break
            raise
        meta = resp.json()
        parents = meta.get("parents") or []
        if not parents and place in (MY_DRIVE, STARRED, RECENT) and not meta.get("driveId") and trail:
            break  # the root of My Drive
        trail.append({"id": str(meta.get("id") or current), "name": str(meta.get("name") or "")})
        current = parents[0] if parents and valid_id(parents[0]) else None
    trail.reverse()
    return trail


# ── Reading files and folders ───────────────────────────────────────


async def metadata(http: httpx.AsyncClient, access: str, file_id: str) -> Item:
    _check_id(file_id)
    resp = await get(http, access, f"{DRIVE_API}/files/{file_id}", {"fields": FILE_FIELDS, "supportsAllDrives": "true"})
    found = item(resp.json())
    if found is None:
        raise BadRequest("Drive answered with a file NOVA could not use.")
    if found.via is not None:
        # A shortcut: what counts is the file it points at (its date, its size).
        return await metadata(http, access, found.id)
    return found


async def children(http: httpx.AsyncClient, access: str, folder: Item) -> list[Item]:
    """Everything directly in ``folder``, every page of it."""
    found: list[Item] = []
    page: str | None = None
    while True:
        params = _scope(
            {
                "q": f"'{folder.id}' in parents and trashed = false",
                "pageSize": WALK_PAGE_SIZE,
                "fields": f"nextPageToken,files({FILE_FIELDS})",
            },
            folder.drive_id,
        )
        if not folder.drive_id:
            # Not in a shared drive: the folder may still be someone else's, shared with the user.
            params.pop("corpora")
        if page:
            params["pageToken"] = page
        body = (await get(http, access, f"{DRIVE_API}/files", params)).json()
        found += [i for i in (item(raw) for raw in body.get("files", []) if isinstance(raw, dict)) if i is not None]
        page = body.get("nextPageToken")
        if not page:
            return found


async def download(http: httpx.AsyncClient, access: str, file: Item) -> tuple[str, bytes]:
    """The file's name as NOVA keeps it and its bytes; Google's own formats are exported."""
    export = _GOOGLE_EXPORT.get(file.mime)
    if export:
        resp = await get(http, access, f"{DRIVE_API}/files/{file.id}/export", {"mimeType": export[1]})
        name = file.name if file.name.lower().endswith(f".{export[0]}") else f"{file.name}.{export[0]}"
        return name, resp.content
    if file.size > MAX_FILE_SIZE:
        raise UnsupportedDocument(f"'{file.name}' is too large.")
    resp = await get(http, access, f"{DRIVE_API}/files/{file.id}", {"alt": "media", "supportsAllDrives": "true"})
    return file.name, resp.content
