"""Projects: what used to be folders, now with their own area in the brain.

A project is a row here (id, name, slug, colour) plus a folder in the vault,
``projects/<slug>/``, holding its notes, its documents and ``project.md`` with
the instructions that apply to its chats. Which project a chat belongs to is
also kept here. This is application state, so it lives in SQLite.
"""

from __future__ import annotations

import re
import shutil
import unicodedata
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import aiosqlite

from brain.note import Note, NoteType
from brain.paths import brain_root, resolve_in_brain
from brain.service import get_vault
from brain.vault import NoteNotFound
from memory.database import get_db as _connect, get_db_path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id         TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    slug       TEXT NOT NULL UNIQUE,
    color      TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS session_projects (
    session_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE
);
"""


class ProjectNotFound(LookupError):
    """No project with that id."""


@dataclass
class Project:
    id: str
    name: str
    slug: str
    color: str | None
    created_at: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def slugify(name: str) -> str:
    """A folder name for ``name``: lower-case ASCII words joined by hyphens."""
    folded = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", folded.lower()).strip("-")
    return slug[:60] or "project"


_ready: set[str] = set()


async def get_db():
    """A connection with this module's tables in place.

    The tables are created on first use for each database file, so nothing
    depends on the API's start-up having run (tests, scripts, the evals).
    """
    db = await _connect()
    path = get_db_path()
    if path not in _ready:
        await db.executescript(_SCHEMA)
        await db.commit()
        _ready.add(path)
    return db


async def init() -> None:
    db = await get_db()
    await db.close()


def _row(row) -> Project:
    return Project(row["id"], row["name"], row["slug"], row["color"], row["created_at"])


async def list_projects() -> list[Project]:
    db = await get_db()
    try:
        cursor = await db.execute("SELECT * FROM projects ORDER BY created_at")
        return [_row(r) for r in await cursor.fetchall()]
    finally:
        await db.close()


async def get_project(project_id: str) -> Project:
    db = await get_db()
    try:
        cursor = await db.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
        row = await cursor.fetchone()
    finally:
        await db.close()
    if row is None:
        raise ProjectNotFound(project_id)
    return _row(row)


def _project_note(slug: str) -> str:
    return f"projects/{slug}/project.md"


async def create_project(name: str, color: str | None = None) -> Project:
    name = name.strip()
    db = await get_db()
    try:
        cursor = await db.execute("SELECT slug FROM projects")
        taken = {r["slug"] for r in await cursor.fetchall()}
        base = slug = slugify(name)
        n = 2
        while slug in taken or resolve_in_brain(f"projects/{slug}").exists():
            slug = f"{base}-{n}"
            n += 1
        project = Project(
            id=str(uuid.uuid4()),
            name=name,
            slug=slug,
            color=color,
            created_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        )
        try:
            await db.execute(
                "INSERT INTO projects (id, name, slug, color, created_at) VALUES (?, ?, ?, ?, ?)",
                (project.id, project.name, project.slug, project.color, project.created_at),
            )
        except aiosqlite.IntegrityError:
            # Two requests chose the same slug at the same moment.
            project.slug = slug = f"{slug}-{project.id[:6]}"
            await db.execute(
                "INSERT INTO projects (id, name, slug, color, created_at) VALUES (?, ?, ?, ?, ?)",
                (project.id, project.name, project.slug, project.color, project.created_at),
            )
        await db.commit()
    finally:
        await db.close()
    get_vault().write(
        Note(path=_project_note(slug), body=f"# {name}\n", meta={"title": name}).stamp(
            NoteType.PROJECT
        )
    )
    return project


async def update_project(
    project_id: str, name: str | None = None, color: str | None = None
) -> Project:
    project = await get_project(project_id)
    renamed = name is not None and bool(name.strip()) and name.strip() != project.name
    if name is not None and name.strip():
        project.name = name.strip()
    if color is not None:
        project.color = color or None
    db = await get_db()
    try:
        await db.execute(
            "UPDATE projects SET name = ?, color = ? WHERE id = ?",
            (project.name, project.color, project.id),
        )
        await db.commit()
    finally:
        await db.close()
    if renamed:
        # The project's note carries its name: the brain would keep the old one.
        set_instructions(project, get_instructions(project.slug))
    return project


async def delete_project(project_id: str, forget: bool = False) -> None:
    """Delete the project; with ``forget``, its area of the brain as well."""
    project = await get_project(project_id)
    db = await get_db()
    try:
        await db.execute("DELETE FROM session_projects WHERE project_id = ?", (project_id,))
        await db.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        await db.commit()
    finally:
        await db.close()
    if forget:
        # The folder itself, by its own name. If it is a link to somewhere
        # else, only the link goes: what it points to is not this project's.
        folder = brain_root() / "projects" / project.slug
        if folder.is_symlink():
            folder.unlink(missing_ok=True)
        elif folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)


# ── Instructions (kept in the brain, so they can be edited anywhere) ──


def get_instructions(slug: str) -> str:
    try:
        body = get_vault().read(_project_note(slug)).body
    except NoteNotFound:
        return ""
    lines = body.strip().splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    return "\n".join(lines).strip()


def set_instructions(project: Project, text: str) -> None:
    vault = get_vault()
    path = _project_note(project.slug)
    try:
        note = vault.read(path)
    except NoteNotFound:
        note = Note(path=path, meta={"title": project.name})
    note.meta["title"] = project.name
    note.body = f"# {project.name}\n\n{text.strip()}\n" if text.strip() else f"# {project.name}\n"
    vault.write(note.stamp(NoteType.PROJECT))


# ── Which project a chat belongs to ──────────────────────────────────


async def set_session_project(session_id: str, project_id: str | None) -> None:
    if project_id is not None:
        await get_project(project_id)
    db = await get_db()
    try:
        if project_id is None:
            await db.execute("DELETE FROM session_projects WHERE session_id = ?", (session_id,))
        else:
            await db.execute(
                "INSERT INTO session_projects (session_id, project_id) VALUES (?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET project_id = excluded.project_id",
                (session_id, project_id),
            )
        await db.commit()
    finally:
        await db.close()


async def session_project(session_id: str) -> Project | None:
    db = await get_db()
    try:
        cursor = await db.execute(
            "SELECT p.* FROM projects p JOIN session_projects s ON s.project_id = p.id "
            "WHERE s.session_id = ?",
            (session_id,),
        )
        row = await cursor.fetchone()
    finally:
        await db.close()
    return _row(row) if row else None


async def session_project_ids() -> dict[str, str]:
    db = await get_db()
    try:
        cursor = await db.execute("SELECT session_id, project_id FROM session_projects")
        return {r["session_id"]: r["project_id"] for r in await cursor.fetchall()}
    finally:
        await db.close()
