"""Move the memory NOVA had before the brain into the brain. Runs once.

Before the brain, memory was three SQLite tables: ``facts``, ``episodes`` and
``documents`` (with the files copied to ``data/uploads`` and their chunks in a
Chroma collection). Each row becomes a note, the tables are dropped, and the
next start finds nothing to do. A table is only dropped after every row from
it was written, so an interrupted run is simply repeated.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import structlog

from brain import documents, projects
from brain.note import Note, NoteType
from brain.scrub import scrub
from brain.service import get_vault
from brain.vault import PROFILE, NoteConflict
from brain.writer import LEARNT_HEADING, _append_lines, _norm
from memory.database import get_db

logger = structlog.stdlib.get_logger(__name__)

_UPLOADS_DIR = Path("data") / "uploads"
MIGRATED_PROJECT = "General"


async def _tables(db) -> set[str]:
    cursor = await db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    return {row["name"] for row in await cursor.fetchall()}


async def _migrate_facts(db) -> int:
    cursor = await db.execute("SELECT key, value FROM facts ORDER BY updated_at")
    rows = await cursor.fetchall()
    if not rows:
        return 0
    vault = get_vault()
    note = vault.read(PROFILE)
    known = {_norm(line) for line in note.body.splitlines()}
    lines = []
    for row in rows:
        line = scrub(f"{str(row['key']).replace('_', ' ')}: {row['value']}")
        if _norm(line) not in known:
            lines.append(line)
    if lines:
        note.body = _append_lines(note.body, LEARNT_HEADING, lines)
        vault.write(note.stamp(NoteType.PROFILE))
    return len(rows)


async def _migrate_episodes(db) -> int:
    cursor = await db.execute(
        "SELECT session_id, summary, key_topics, created_at FROM episodes ORDER BY created_at"
    )
    rows = await cursor.fetchall()
    vault = get_vault()
    for row in rows:
        session_id = str(row["session_id"])
        date = str(row["created_at"] or "")[:10] or "undated"
        safe = "".join(c if c.isalnum() or c in "_-" else "-" for c in session_id)[:60]
        path = f"conversations/{date[:4]}/{date[5:7] or '00'}/{date}-{safe}.md"
        try:
            topics = json.loads(row["key_topics"] or "[]")
        except json.JSONDecodeError:
            topics = []
        title = ", ".join(str(t) for t in topics[:3]) or "Conversation"
        body = [f"# {title}", "", scrub(str(row["summary"]))]
        if topics:
            body += ["", "## Topics", ""] + [f"- {t}" for t in topics]
        note = Note(path=path, body="\n".join(body) + "\n", meta={"title": title})
        note.meta["created"] = str(row["created_at"] or "")
        try:
            vault.write(note.stamp(NoteType.CONVERSATION, origin=session_id))
        except NoteConflict:
            continue  # written by an earlier, interrupted run
    return len(rows)


def _chunks_from_old_index(document_id: str) -> str:
    """The text of a document from the old Chroma collection, if its file is gone."""
    try:
        import chromadb

        persist = os.getenv("CHROMA_PERSIST_DIR", os.path.join("data", "chroma"))
        if not Path(persist).exists():
            return ""
        collection = chromadb.PersistentClient(path=persist).get_collection("nova_documents")
        data = collection.get(where={"document_id": document_id}, include=["documents", "metadatas"])
    except Exception:
        return ""
    pairs = sorted(
        zip(data.get("metadatas") or [], data.get("documents") or []),
        key=lambda p: (p[0] or {}).get("chunk_index", 0),
    )
    return "\n\n".join(text for _, text in pairs)


async def _migrate_documents(db) -> int:
    cursor = await db.execute(
        "SELECT id, name, file_type FROM documents WHERE status = 'ready' ORDER BY created_at"
    )
    rows = await cursor.fetchall()
    if not rows:
        return 0
    project = next((p for p in await projects.list_projects() if p.name == MIGRATED_PROJECT), None)
    if project is None:
        project = await projects.create_project(MIGRATED_PROJECT)
    already = {d["name"] for d in documents.list_documents(project)}
    for row in rows:
        name = str(row["name"])
        if name in already:
            continue
        upload = _UPLOADS_DIR / f"{row['id']}.{row['file_type']}"
        try:
            if upload.is_file():
                await documents.add_document(project, name, upload.read_bytes())
                continue
        except documents.UnsupportedDocument:
            pass
        text = _chunks_from_old_index(str(row["id"]))
        if text:
            stem = name.rsplit(".", 1)[0]
            await documents.add_document(project, f"{stem}.md", text.encode("utf-8"))
        else:
            logger.warning("document could not be migrated", name=name)
    return len(rows)


async def run() -> dict[str, int]:
    """Migrate whatever is left of the old memory. Safe to call on every start."""
    done: dict[str, int] = {}
    db = await get_db()
    try:
        tables = await _tables(db)
        for table, migrate in (
            ("facts", _migrate_facts),
            ("episodes", _migrate_episodes),
            ("documents", _migrate_documents),
        ):
            if table not in tables:
                continue
            done[table] = await migrate(db)
            await db.execute(f"DROP TABLE {table}")
            await db.commit()
    finally:
        await db.close()
    if done:
        logger.info("old memory moved into the brain", **done)
    return done
