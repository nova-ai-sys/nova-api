"""Documents of a project: read once, kept as text, never as a copy.

A file the user adds -- from their computer, Google Drive or OneDrive -- is
read, its text is extracted, and that text becomes a note in the project's
area of the brain (``projects/<slug>/documents/``). The original is not
stored: NOVA keeps what the document says, plus where it came from. Because
documents are notes, they are searched, shown in the graph and editable like
everything else, and there is no separate knowledge base.
"""

from __future__ import annotations

import asyncio
import csv
import io
import re
import zipfile
from urllib.parse import quote
from typing import Any

import httpx
import structlog

from brain.scrub import scrub
from brain.note import Note, NoteType
from brain.projects import Project, slugify
from brain.service import get_index, get_vault
from brain.vault import NoteNotFound

logger = structlog.stdlib.get_logger(__name__)

MAX_FILE_SIZE = 50 * 1024 * 1024
#: Extracted text beyond this is cut; a note is not a place for a whole archive.
MAX_TEXT_CHARS = 1_500_000
_MAX_ROWS_PER_SHEET = 5000
#: Columns read from a sheet. A stray formatted cell far to the right would
#: otherwise make every row sixteen thousand cells wide.
_MAX_COLUMNS = 200
_MAX_PDF_PAGES = 2000
#: Word, Excel and PowerPoint files are zip archives. These bound what one
#: may unpack to, so a small upload cannot expand into gigabytes.
_MAX_UNPACKED = 200 * 1024 * 1024
_MAX_UNPACK_RATIO = 150
_MAX_ARCHIVE_ENTRIES = 5000

ALLOWED = {"pdf", "txt", "md", "docx", "xlsx", "csv", "pptx"}

_MIME = {
    "pdf": "application/pdf",
    "txt": "text/plain",
    "md": "text/markdown",
    "csv": "text/csv",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}

#: Google's own formats cannot be downloaded; they are exported as these.
_GOOGLE_EXPORT = {
    "application/vnd.google-apps.document": ("docx", _MIME["docx"]),
    "application/vnd.google-apps.spreadsheet": ("xlsx", _MIME["xlsx"]),
    "application/vnd.google-apps.presentation": ("pptx", _MIME["pptx"]),
}


class UnsupportedDocument(ValueError):
    """A file NOVA cannot read."""


def extension(name: str) -> str:
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


# ── Text extraction ──────────────────────────────────────────────────


def _cell(value: Any) -> str:
    return "" if value is None else str(value).replace("|", "\\|").replace("\n", " ").strip()


def _table(rows: list[list[Any]]) -> str:
    rows = [r for r in rows if any(_cell(c) for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    lines = []
    for i, row in enumerate(rows):
        cells = [_cell(c) for c in row] + [""] * (width - len(row))
        lines.append("| " + " | ".join(cells) + " |")
        if i == 0:
            lines.append("|" + " --- |" * width)
    return "\n".join(lines)


def _check_archive(name: str, data: bytes) -> None:
    """Refuse an Office file that would unpack to an unreasonable size."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
    except zipfile.BadZipFile:
        raise UnsupportedDocument(f"'{name}' is not a valid file of its kind.") from None
    unpacked = sum(entry.file_size for entry in entries)
    if (
        len(entries) > _MAX_ARCHIVE_ENTRIES
        or unpacked > _MAX_UNPACKED
        or unpacked > max(len(data), 1) * _MAX_UNPACK_RATIO and unpacked > 20 * 1024 * 1024
    ):
        raise UnsupportedDocument(f"'{name}' is too large once opened.")


def _pdf(data: bytes) -> str:
    import pymupdf

    pages: list[tuple[int, str]] = []
    size = 0
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for n, page in enumerate(doc, start=1):
            if n > _MAX_PDF_PAGES or size > MAX_TEXT_CHARS:
                break
            text = page.get_text().strip()
            size += len(text)
            pages.append((n, text))
    return "\n\n".join(f"## Page {n}\n\n{text}" for n, text in pages if text)


def _docx(data: bytes) -> str:
    import docx

    document = docx.Document(io.BytesIO(data))
    parts: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = (paragraph.style.name or "").lower() if paragraph.style is not None else ""
        level = re.search(r"heading (\d)", style)
        if level:
            parts.append("#" * min(int(level.group(1)) + 1, 6) + " " + text)
        elif "list" in style:
            parts.append(f"- {text}")
        else:
            parts.append(text)
    for table in document.tables:
        parts.append(_table([[c.text for c in row.cells] for row in table.rows]))
    return "\n\n".join(p for p in parts if p)


def _xlsx(data: bytes) -> str:
    import openpyxl

    book = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    parts: list[str] = []
    for sheet in book.worksheets:
        rows = []
        width = 0  # one past the last column that holds anything, in any row
        for i, row in enumerate(sheet.iter_rows(values_only=True, max_col=_MAX_COLUMNS)):
            if i >= _MAX_ROWS_PER_SHEET:
                break
            cells = list(row)
            for position in range(len(cells) - 1, width - 1, -1):
                if cells[position] is not None:
                    width = position + 1
                    break
            rows.append(cells)
        rows = [r[:width] for r in rows]
        table = _table(rows)
        if table:
            parts.append(f"## {sheet.title}\n\n{table}")
    book.close()
    return "\n\n".join(parts)


def _pptx(data: bytes) -> str:
    from pptx import Presentation

    deck = Presentation(io.BytesIO(data))
    parts: list[str] = []
    for n, slide in enumerate(deck.slides, start=1):
        texts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                texts += [p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()]
            if getattr(shape, "has_table", False) and shape.has_table:
                texts.append(_table([[c.text for c in row.cells] for row in shape.table.rows]))
        notes = ""
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = slide.notes_slide.notes_text_frame.text.strip()
        if texts or notes:
            body = "\n\n".join(texts)
            if notes:
                body += f"\n\n*Speaker notes:* {notes}"
            parts.append(f"## Slide {n}\n\n{body}")
    return "\n\n".join(parts)


def _csv(data: bytes) -> str:
    text = data.decode("utf-8-sig", errors="replace")
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = [row for _, row in zip(range(_MAX_ROWS_PER_SHEET), csv.reader(io.StringIO(text), dialect))]
    return _table(rows)


def extract_text(name: str, data: bytes) -> str:
    """The text of a file as Markdown, or raise :class:`UnsupportedDocument`."""
    ext = extension(name)
    if ext not in ALLOWED:
        raise UnsupportedDocument(
            f"'{ext or name}' files are not supported. Supported: {', '.join(sorted(ALLOWED))}."
        )
    try:
        if ext in ("docx", "xlsx", "pptx"):
            _check_archive(name, data)
        if ext == "pdf":
            text = _pdf(data)
        elif ext == "docx":
            text = _docx(data)
        elif ext == "xlsx":
            text = _xlsx(data)
        elif ext == "pptx":
            text = _pptx(data)
        elif ext == "csv":
            text = _csv(data)
        else:
            text = data.decode("utf-8-sig", errors="replace")
    except UnsupportedDocument:
        raise
    except Exception as exc:
        raise UnsupportedDocument(f"'{name}' could not be read: {exc}") from exc
    text = text.strip()
    if not text:
        raise UnsupportedDocument(
            f"'{name}' has no text NOVA can read (a scanned PDF needs OCR first)."
        )
    return text[:MAX_TEXT_CHARS]


# ── Notes ────────────────────────────────────────────────────────────


def _number(value: Any) -> int:
    """A count from front matter, which a person may have edited into anything."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    try:
        return max(int(value), 0)
    except (ValueError, OverflowError):
        return 0


def _word(value: Any) -> str:
    if isinstance(value, bool) or value is None or isinstance(value, (list, dict, set, tuple, bytes)):
        return ""
    return str(value)[:2000]


def _as_document(note: Note, project: Project) -> dict[str, Any]:
    meta = note.meta
    return {
        "id": note.id,
        "project_id": project.id,
        "name": note.title,
        "kind": _word(meta.get("kind")) or "upload",
        "mime": _word(meta.get("mime")),
        "size": _number(meta.get("size")),
        "chunks": _number(meta.get("chunks")),
        "note_path": note.path,
        "source_url": _word(meta.get("source_url")) or None,
        # Where in the drive it came from ("Marketing › 2026"), for a folder import.
        "source_path": _word(meta.get("source_path")) or None,
        "status": "ready",
        "added_at": _word(meta.get("created")),
    }


def list_documents(project: Project) -> list[dict[str, Any]]:
    vault = get_vault()
    documents = [
        _as_document(note, project)
        for note in vault.notes(project=project.slug)
        if note.type is NoteType.DOCUMENT
    ]
    return sorted(documents, key=lambda d: d["added_at"], reverse=True)


def count_documents(slug: str) -> int:
    """How many documents a project has, by where they are filed: no note is read."""
    prefix = f"projects/{slug}/documents/"
    return sum(1 for path in get_vault().paths(project=slug) if path.startswith(prefix))


def documents_by_source(project: Project, kind: str) -> dict[str, Note]:
    """The project's documents from one drive, by the drive's id for the file."""
    found: dict[str, Note] = {}
    for note in get_vault().notes(project=project.slug):
        if note.type is NoteType.DOCUMENT and _word(note.meta.get("kind")) == kind:
            source_id = _word(note.meta.get("source_id"))
            if source_id:
                found.setdefault(source_id, note)
    return found


async def add_document(
    project: Project,
    name: str,
    data: bytes,
    kind: str = "upload",
    source_url: str | None = None,
    source_id: str | None = None,
    *,
    extra_meta: dict[str, Any] | None = None,
    replace: Note | None = None,
    sync: bool = True,
) -> dict[str, Any]:
    """Read ``data`` and keep its text as a note in the project. The bytes are dropped.

    ``replace`` is the note of an earlier copy of the same file (a Drive file
    that changed since): it is rewritten in place and keeps its id. ``sync``
    off leaves the brain's index to the caller, which syncs once for many.
    """
    if len(data) > MAX_FILE_SIZE:
        raise UnsupportedDocument(f"'{name}' is larger than {MAX_FILE_SIZE // (1024 * 1024)} MB.")
    # Parsing is slow, pure CPU: in a thread, so chats keep streaming.
    text = await asyncio.to_thread(extract_text, name, data)
    from brain.index import chunk_text

    vault = get_vault()
    meta: dict[str, Any] = {
        "title": name,
        "kind": kind,
        "mime": _MIME.get(extension(name), ""),
        "size": len(data),
        "chunks": len(chunk_text(text)),
    }
    if source_url:
        meta["source_url"] = source_url
    if source_id:
        meta["source_id"] = source_id
    for key, value in (extra_meta or {}).items():
        if value is not None:
            meta[key] = value
    body = f"# {name}\n\n{scrub(text)}\n"
    if replace is not None and vault.exists(replace.path):
        current = vault.read(replace.path)
        # Its id, its creation date and anything the user added stay.
        current.meta.update(meta)
        current.body = body
        note = vault.write(current.stamp(NoteType.DOCUMENT, origin=kind))
    else:
        stem = slugify(name.rsplit(".", 1)[0])
        path = f"projects/{project.slug}/documents/{stem}.md"
        n = 2
        while vault.exists(path):
            path = f"projects/{project.slug}/documents/{stem}-{n}.md"
            n += 1
        note = vault.write(Note(path=path, body=body, meta=meta).stamp(NoteType.DOCUMENT, origin=kind))
    if sync:
        try:
            await get_index().sync()
        except Exception:
            logger.warning("brain sync after adding a document failed", exc_info=True)
    logger.info("document added", project=project.slug, name=name, chars=len(text), updated=replace is not None)
    return _as_document(note, project)


async def delete_document(project: Project, document_id: str) -> bool:
    deleted, _ = await delete_documents(project, [document_id])
    return bool(deleted)


async def delete_documents(project: Project, document_ids: list[str]) -> tuple[list[str], list[str]]:
    """Delete documents of ``project`` -- each is its note in the brain -- and sync once.

    Only the project's own document notes can match, so an id from another
    project, or of a note that is not a document, deletes nothing and is
    reported as failed. Returns ``(deleted, failed)`` in the order asked.
    """
    wanted = list(dict.fromkeys(document_ids))
    vault = get_vault()
    paths = {
        note.id: note.path
        for note in vault.notes(project=project.slug)
        if note.type is NoteType.DOCUMENT and note.id in wanted
    }
    deleted: list[str] = []
    failed: list[str] = []
    for document_id in wanted:
        path = paths.get(document_id)
        if path is None:
            failed.append(document_id)
            continue
        try:
            vault.delete(path)
        except NoteNotFound:
            failed.append(document_id)
            continue
        deleted.append(document_id)
    if deleted:
        await get_index().sync()
        logger.info("documents deleted", project=project.slug, count=len(deleted))
    return deleted, failed


# ── Drive and OneDrive ───────────────────────────────────────────────

_DRIVE = "https://www.googleapis.com/drive/v3"
_GRAPH = "https://graph.microsoft.com/v1.0"
_TIMEOUT = 60


async def _token(provider: str) -> str:
    from nova_mcp.servers._common import require_token

    return await require_token(provider)


async def list_remote_files(provider: str, query: str = "") -> list[dict[str, Any]]:
    """Files in the user's Drive or OneDrive that NOVA can read."""
    token = await _token(provider)
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        if provider == "google":
            wanted = list(_GOOGLE_EXPORT) + [_MIME[e] for e in sorted(ALLOWED)]
            q = "trashed = false and (" + " or ".join(f"mimeType = '{m}'" for m in wanted) + ")"
            if query.strip():
                safe = query.strip().replace("\\", "\\\\").replace("'", "\\'")
                q += f" and name contains '{safe}'"
            resp = await client.get(
                f"{_DRIVE}/files",
                headers=headers,
                params={
                    "q": q,
                    "pageSize": 30,
                    "orderBy": "modifiedTime desc",
                    "fields": "files(id,name,mimeType,modifiedTime,webViewLink)",
                },
            )
            resp.raise_for_status()
            return [
                {"id": f["id"], "name": f.get("name", ""), "mime": f.get("mimeType", ""),
                 "modified": f.get("modifiedTime"), "url": f.get("webViewLink")}
                for f in resp.json().get("files", [])
            ]
        if provider == "microsoft":
            if query.strip():
                # Quoted whole: the text sits in the URL's path, where a "/"
                # or "?" would otherwise turn it into a different request.
                safe = quote(query.strip().replace("'", "''"), safe="")
                url = f"{_GRAPH}/me/drive/root/search(q='{safe}')"
            else:
                url = f"{_GRAPH}/me/drive/recent"
            resp = await client.get(url, headers=headers, params={"$top": 30})
            resp.raise_for_status()
            return [
                {"id": f["id"], "name": f.get("name", ""),
                 "mime": (f.get("file") or {}).get("mimeType", ""),
                 "modified": f.get("lastModifiedDateTime"), "url": f.get("webUrl")}
                for f in resp.json().get("value", [])
                if "file" in f and extension(f.get("name", "")) in ALLOWED
            ]
    raise UnsupportedDocument(f"'{provider}' has no files NOVA can browse.")


async def add_remote_document(project: Project, provider: str, file_id: str) -> dict[str, Any]:
    """Read a Drive or OneDrive file into the project."""
    if not re.fullmatch(r"[A-Za-z0-9_!.\-]{1,200}", file_id or "") or not re.search(r"[A-Za-z0-9]", file_id):
        raise UnsupportedDocument("That file id is not valid.")
    token = await _token(provider)
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(timeout=_TIMEOUT, follow_redirects=True) as client:
        if provider == "google":
            info = await client.get(
                f"{_DRIVE}/files/{file_id}", headers=headers,
                params={"fields": "id,name,mimeType,size,webViewLink"},
            )
            info.raise_for_status()
            meta = info.json()
            name, url = meta.get("name", "document"), meta.get("webViewLink")
            export = _GOOGLE_EXPORT.get(meta.get("mimeType", ""))
            if export:
                name = f"{name}.{export[0]}"
                resp = await client.get(
                    f"{_DRIVE}/files/{file_id}/export", headers=headers,
                    params={"mimeType": export[1]},
                )
            else:
                if int(meta.get("size") or 0) > MAX_FILE_SIZE:
                    raise UnsupportedDocument(f"'{name}' is too large.")
                resp = await client.get(
                    f"{_DRIVE}/files/{file_id}", headers=headers, params={"alt": "media"}
                )
            kind = "drive"
        elif provider == "microsoft":
            info = await client.get(f"{_GRAPH}/me/drive/items/{file_id}", headers=headers)
            info.raise_for_status()
            meta = info.json()
            name, url = meta.get("name", "document"), meta.get("webUrl")
            if int(meta.get("size") or 0) > MAX_FILE_SIZE:
                raise UnsupportedDocument(f"'{name}' is too large.")
            resp = await client.get(f"{_GRAPH}/me/drive/items/{file_id}/content", headers=headers)
            kind = "onedrive"
        else:
            raise UnsupportedDocument(f"'{provider}' is not a file provider.")
        resp.raise_for_status()
        data = resp.content
    return await add_document(project, name, data, kind=kind, source_url=url, source_id=file_id)
