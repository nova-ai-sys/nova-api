"""Documents of a project: read once, kept as text, never as a copy.

A file the user adds -- from their computer, Google Drive or OneDrive -- is
read, its text is extracted, and that text becomes a note in the project's
area of the brain (``projects/<slug>/documents/``). The original is not
stored: NOVA keeps what the document says, plus where it came from. Because
documents are notes, they are searched, shown in the graph and editable like
everything else, and there is no separate knowledge base.
"""

from __future__ import annotations

import csv
import io
import re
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


def _pdf(data: bytes) -> str:
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as doc:
        pages = [(n, page.get_text().strip()) for n, page in enumerate(doc, start=1)]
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
        for i, row in enumerate(sheet.iter_rows(values_only=True)):
            if i >= _MAX_ROWS_PER_SHEET:
                break
            rows.append(list(row))
        while rows and rows[0] and all(c is None for c in (r[-1] for r in rows if r)):
            rows = [r[:-1] for r in rows]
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


def _as_document(note: Note, project: Project) -> dict[str, Any]:
    meta = note.meta
    return {
        "id": note.id,
        "project_id": project.id,
        "name": str(meta.get("title") or note.title),
        "kind": str(meta.get("kind") or "upload"),
        "mime": str(meta.get("mime") or ""),
        "size": int(meta.get("size") or 0),
        "chunks": int(meta.get("chunks") or 0),
        "note_path": note.path,
        "source_url": meta.get("source_url"),
        "status": "ready",
        "added_at": str(meta.get("created") or ""),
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
    return sum(1 for n in get_vault().notes(project=slug) if n.type is NoteType.DOCUMENT)


async def add_document(
    project: Project,
    name: str,
    data: bytes,
    kind: str = "upload",
    source_url: str | None = None,
    source_id: str | None = None,
) -> dict[str, Any]:
    """Read ``data`` and keep its text as a note in the project. The bytes are dropped."""
    if len(data) > MAX_FILE_SIZE:
        raise UnsupportedDocument(f"'{name}' is larger than {MAX_FILE_SIZE // (1024 * 1024)} MB.")
    text = extract_text(name, data)
    from brain.index import chunk_text

    vault = get_vault()
    stem = slugify(name.rsplit(".", 1)[0])
    path = f"projects/{project.slug}/documents/{stem}.md"
    n = 2
    while vault.exists(path):
        path = f"projects/{project.slug}/documents/{stem}-{n}.md"
        n += 1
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
    note = vault.write(
        Note(path=path, body=f"# {name}\n\n{scrub(text)}\n", meta=meta).stamp(NoteType.DOCUMENT, origin=kind)
    )
    try:
        await get_index().sync()
    except Exception:
        logger.warning("brain sync after adding a document failed", exc_info=True)
    logger.info("document added", project=project.slug, name=name, chars=len(text))
    return _as_document(note, project)


async def delete_document(project: Project, document_id: str) -> bool:
    vault = get_vault()
    for note in vault.notes(project=project.slug):
        if note.type is NoteType.DOCUMENT and note.id == document_id:
            try:
                vault.delete(note.path)
            except NoteNotFound:
                return False
            await get_index().sync()
            return True
    return False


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
                safe = query.strip().replace("'", "''")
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
    if not re.fullmatch(r"[A-Za-z0-9_!.\-]{1,200}", file_id or ""):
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
