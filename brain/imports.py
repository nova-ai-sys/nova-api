"""Importing many Drive files, and whole folders, into a project in the background.

The user picks files and folders in the Drive browser; one job reads them
all. A folder is opened recursively, down to :data:`MAX_DEPTH` levels below
it, and at most :data:`MAX_FILES` files are read per job: the summary says
when either limit was reached, and what was skipped and why (a video is not
a document; a file unchanged since the last import is not read twice).

A file already in the project (same Drive id) is updated in place when it
changed in Drive and skipped when it did not, so importing a folder again --
"Sync again" -- brings only what is new or changed. Each document remembers
the folders it came from ("Marketing › 2026"), and each imported folder is
remembered as linked to the project for that next sync.

Files are read a few at a time, a failure on one does not stop the others,
and the brain's index is synced once at the end, not after every file.
Progress goes out on the event stream (``{"type": "import", ...}``) and can
be read from the job; a job can be cancelled while it runs.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx
import structlog

from brain import documents, drive
from brain.note import Note
from brain.projects import Project
from brain.service import get_index
from memory.database import get_db as _connect, get_db_path

logger = structlog.stdlib.get_logger(__name__)

#: Folders nested deeper than this below a chosen folder are not opened.
MAX_DEPTH = 5
#: Files read per job, at most; the rest are counted, not read.
MAX_FILES = 500
#: Files downloaded and read at the same time.
CONCURRENCY = 3
#: Failures listed by name in a summary; the count covers the rest.
MAX_LISTED_FAILURES = 50
#: Finished jobs kept per project, so a page opened later still sees the summary.
KEEP_FINISHED = 10
#: At most this many progress events a second, besides the ones that change the phase.
_EVENTS_PER_SECOND = 4

SEPARATOR = " › "

#: A job in these may still be cancelled; "saving" is the last step, after which it is finished.
ACTIVE = ("listing", "importing")


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class ImportJob:
    id: str
    project_id: str
    provider: str
    label: str = ""
    status: str = "listing"
    #: Files seen in the selection, readable or not.
    found: int = 0
    #: Files that will be read (readable, within the limit).
    total: int = 0
    done: int = 0
    imported: int = 0
    updated: int = 0
    skipped: dict[str, int] = field(default_factory=dict)
    failed: int = 0
    failures: list[dict[str, str]] = field(default_factory=list)
    current: str | None = None
    capped: bool = False
    #: Folders not opened because they sit deeper than MAX_DEPTH.
    too_deep: int = 0
    folders: list[dict[str, str]] = field(default_factory=list)
    error: str | None = None
    started_at: str = field(default_factory=_now)
    finished_at: str | None = None
    cancel_requested: bool = False
    link: bool = True
    _last_event: float = 0.0

    @property
    def active(self) -> bool:
        return self.status in ACTIVE

    @property
    def running(self) -> bool:
        return self.active or self.status == "saving"

    def skip(self, reason: str, n: int = 1) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + n

    def fail(self, name: str, reason: str) -> None:
        self.failed += 1
        if len(self.failures) < MAX_LISTED_FAILURES:
            self.failures.append({"name": name, "reason": reason})

    def view(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project_id": self.project_id,
            "provider": self.provider,
            "label": self.label,
            "status": self.status,
            "found": self.found,
            "total": self.total,
            "done": self.done,
            "imported": self.imported,
            "updated": self.updated,
            "skipped": dict(self.skipped),
            "skipped_total": sum(self.skipped.values()),
            "failed": self.failed,
            "failures": list(self.failures),
            "current": self.current,
            "capped": self.capped,
            "too_deep": self.too_deep,
            "limits": {"max_depth": MAX_DEPTH, "max_files": MAX_FILES},
            "folders": list(self.folders),
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


_jobs: dict[str, ImportJob] = {}
_tasks: dict[str, asyncio.Task[None]] = {}


def _publish(job: ImportJob, force: bool = False) -> None:
    now = time.monotonic()
    if not force and now - job._last_event < 1 / _EVENTS_PER_SECOND:
        return
    job._last_event = now
    try:
        from api.events import publish

        publish({"type": "import", "job": job.view()})
    except Exception:  # noqa: BLE001 - progress is a courtesy; the job goes on
        logger.debug("import event not published", exc_info=True)


def jobs_of(project_id: str) -> list[ImportJob]:
    return sorted((j for j in _jobs.values() if j.project_id == project_id), key=lambda j: j.started_at, reverse=True)


def get_job(project_id: str, job_id: str) -> ImportJob | None:
    job = _jobs.get(job_id)
    return job if job is not None and job.project_id == project_id else None


def cancel(project_id: str, job_id: str) -> ImportJob | None:
    job = get_job(project_id, job_id)
    if job is None:
        return None
    if job.active:
        job.cancel_requested = True
        task = _tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
    return job


def _forget_old(project_id: str) -> None:
    finished = [j for j in jobs_of(project_id) if not j.running]
    for job in finished[KEEP_FINISHED:]:
        _jobs.pop(job.id, None)


def start(project: Project, selection: list[str], label: str = "", *, link: bool = True) -> ImportJob:
    """Begin importing the files and folders ``selection`` names; returns at once with the job.

    The caller checks first that Google is connected, so a missing
    connection is an answer to the request, not a failed job. ``link`` off
    (a sync of folders already linked) does not link a folder again that the
    user unlinked while the sync ran.
    """
    selection = list(dict.fromkeys(selection))
    if not selection:
        raise drive.BadRequest("Nothing was chosen.")
    for chosen in selection:
        if not drive.valid_id(chosen):
            raise drive.BadRequest("That file id is not valid.")
    job = ImportJob(id=uuid.uuid4().hex, project_id=project.id, provider="google", label=label[:200], link=link)
    _jobs[job.id] = job
    _forget_old(project.id)
    _tasks[job.id] = asyncio.create_task(_run(job, project, selection))
    _tasks[job.id].add_done_callback(lambda _t, jid=job.id: _tasks.pop(jid, None))
    _publish(job, force=True)
    return job


# ── The job ─────────────────────────────────────────────────────────


@dataclass
class _Planned:
    file: drive.Item
    #: The folders it sits in, from the chosen folder down ("Marketing › 2026").
    folder_path: str | None
    folder_id: str | None


async def _run(job: ImportJob, project: Project, selection: list[str]) -> None:
    outcome, error = "done", None
    try:
        access = await drive.token()
        async with drive.client() as http:
            planned = await _plan(job, http, access, selection)
            if not job.label and len(planned) == 1:
                job.label = planned[0].file.name
            job.status = "importing"
            job.total = len(planned)
            _publish(job, force=True)
            existing = await asyncio.to_thread(documents.documents_by_source, project, "drive")
            await _import_all(job, http, access, project, planned, existing)
    except asyncio.CancelledError:
        outcome = "cancelled"
    except Exception as exc:  # noqa: BLE001 - the job reports it; nothing above to catch it
        outcome = "failed"
        error = "not_connected" if _not_connected(exc) else drive.error_reason(exc)
        logger.warning("drive import failed", project=project.slug, error=type(exc).__name__)
    # Saving: no longer cancellable, and not finished until the index knows the new notes.
    job.status, job.current = "saving", None
    _publish(job, force=True)
    try:
        if job.imported or job.updated:
            # One sync for the whole import, as the bulk delete does.
            try:
                await get_index().sync()
            except Exception:  # noqa: BLE001
                logger.warning("brain sync after an import failed", exc_info=True)
        if outcome == "done":
            try:
                await _link_folders(project, job)
            except Exception:  # noqa: BLE001
                logger.warning("linking imported folders failed", exc_info=True)
    finally:
        job.status, job.error = outcome, error
        job.finished_at = _now()
        _publish(job, force=True)
        logger.info(
            "drive import finished", project=project.slug, status=job.status, imported=job.imported,
            updated=job.updated, skipped=sum(job.skipped.values()), failed=job.failed,
        )


def _not_connected(exc: Exception) -> bool:
    from nova_mcp.servers._common import ServiceError

    if isinstance(exc, ServiceError):
        return True
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 401


async def _plan(job: ImportJob, http: httpx.AsyncClient, access: str, selection: list[str]) -> list[_Planned]:
    """Every file to read: the files chosen, and what the folders chosen hold, within the limits."""
    planned: list[_Planned] = []
    seen_files: set[str] = set()
    seen_folders: set[str] = set()

    def take(file: drive.Item, folder_path: str | None, folder_id: str | None) -> None:
        if file.id in seen_files:
            return
        seen_files.add(file.id)
        job.found += 1
        if not drive.readable(file.mime, file.name):
            job.skip(drive.category(file.mime, file.name))
            return
        if len(planned) >= MAX_FILES:
            job.capped = True
            job.skip("limit")
            return
        planned.append(_Planned(file, folder_path, folder_id))

    for chosen in selection:
        if job.cancel_requested:
            raise asyncio.CancelledError
        try:
            top = await drive.metadata(http, access, chosen)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (401,):
                raise
            job.found += 1
            job.fail(chosen, drive.error_reason(exc))
            continue
        if not top.folder:
            take(top, None, None)
            continue
        job.folders.append({"id": top.id, "name": top.name, "drive_id": top.drive_id or ""})
        if not job.label and len(selection) == 1:
            job.label = top.name
        queue: list[tuple[drive.Item, list[str], int]] = [(top, [top.name], 0)]
        while queue:
            if job.cancel_requested:
                raise asyncio.CancelledError
            folder, names, depth = queue.pop(0)
            if folder.id in seen_folders:
                continue
            seen_folders.add(folder.id)
            job.current = SEPARATOR.join(names)
            _publish(job)
            try:
                inside = await drive.children(http, access, folder)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 401:
                    raise
                job.fail(SEPARATOR.join(names), drive.error_reason(exc))
                continue
            for entry in sorted(inside, key=lambda i: (not i.folder, i.name.casefold())):
                if entry.folder:
                    if depth + 1 > MAX_DEPTH:
                        job.too_deep += 1
                    else:
                        queue.append((entry, [*names, entry.name], depth + 1))
                else:
                    take(entry, SEPARATOR.join(names), top.id)
    job.current = None
    return planned


async def _import_all(
    job: ImportJob,
    http: httpx.AsyncClient,
    access: str,
    project: Project,
    planned: list[_Planned],
    existing: dict[str, Note],
) -> None:
    queue: asyncio.Queue[_Planned] = asyncio.Queue()
    for entry in planned:
        queue.put_nowait(entry)

    async def worker() -> None:
        while not job.cancel_requested:
            try:
                entry = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            await _import_one(job, http, access, project, entry, existing)
            job.done += 1
            _publish(job)

    workers = [asyncio.create_task(worker()) for _ in range(min(CONCURRENCY, max(len(planned), 1)))]
    try:
        await asyncio.gather(*workers)
    except asyncio.CancelledError:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        raise
    if job.cancel_requested:
        raise asyncio.CancelledError


async def _import_one(
    job: ImportJob,
    http: httpx.AsyncClient,
    access: str,
    project: Project,
    entry: _Planned,
    existing: dict[str, Note],
) -> bool:
    """Read one file into the project; ``True`` when a note was written."""
    file = entry.file
    before = existing.get(file.id)
    if before is not None and file.modified and documents._word(before.meta.get("source_modified")) == file.modified:
        job.skip("unchanged")
        return False
    if file.size > documents.MAX_FILE_SIZE:
        job.skip("too_large")
        return False
    job.current = file.name
    try:
        name, data = await drive.download(http, access, file)
        await documents.add_document(
            project, name, data, kind="drive", source_url=file.url, source_id=file.id,
            extra_meta={
                "source_modified": file.modified,
                "source_path": entry.folder_path,
                "source_folder_id": entry.folder_id,
            },
            replace=before,
            sync=False,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - one file failing does not stop the rest
        reason = drive.error_reason(exc)
        if reason in ("no_text", "too_large"):
            job.skip(reason)
        else:
            job.fail(file.name, reason)
        return False
    if before is not None:
        job.updated += 1
    else:
        job.imported += 1
    return True


# ── Folders linked to a project ─────────────────────────────────────

_SCHEMA = """
CREATE TABLE IF NOT EXISTS project_drive_folders (
    project_id     TEXT NOT NULL,
    provider       TEXT NOT NULL,
    folder_id      TEXT NOT NULL,
    name           TEXT NOT NULL,
    drive_id       TEXT,
    linked_at      TEXT NOT NULL,
    last_synced_at TEXT,
    PRIMARY KEY (project_id, provider, folder_id)
);
"""
_ready: set[str] = set()


async def _db():
    db = await _connect()
    path = get_db_path()
    if path not in _ready:
        await db.executescript(_SCHEMA)
        await db.commit()
        _ready.add(path)
    return db


async def _link_folders(project: Project, job: ImportJob) -> None:
    if not job.folders:
        return
    now = _now()
    db = await _db()
    try:
        for folder in job.folders:
            if not job.link:
                await db.execute(
                    "UPDATE project_drive_folders SET name = ?, last_synced_at = ? "
                    "WHERE project_id = ? AND provider = ? AND folder_id = ?",
                    (folder["name"], now, project.id, job.provider, folder["id"]),
                )
                continue
            await db.execute(
                """INSERT INTO project_drive_folders (project_id, provider, folder_id, name, drive_id, linked_at, last_synced_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (project_id, provider, folder_id)
                   DO UPDATE SET name = excluded.name, last_synced_at = excluded.last_synced_at""",
                (project.id, job.provider, folder["id"], folder["name"], folder.get("drive_id") or None, now, now),
            )
        await db.commit()
    finally:
        await db.close()


async def linked_folders(project_id: str) -> list[dict[str, Any]]:
    db = await _db()
    try:
        cursor = await db.execute(
            "SELECT * FROM project_drive_folders WHERE project_id = ? ORDER BY name COLLATE NOCASE", (project_id,)
        )
        return [
            {"id": r["folder_id"], "provider": r["provider"], "name": r["name"], "drive_id": r["drive_id"],
             "linked_at": r["linked_at"], "last_synced_at": r["last_synced_at"]}
            for r in await cursor.fetchall()
        ]
    finally:
        await db.close()


async def unlink_folder(project_id: str, folder_id: str) -> bool:
    db = await _db()
    try:
        cursor = await db.execute(
            "DELETE FROM project_drive_folders WHERE project_id = ? AND folder_id = ?", (project_id, folder_id)
        )
        await db.commit()
        return cursor.rowcount > 0
    finally:
        await db.close()


async def sync_again(project: Project, folder_ids: list[str] | None = None) -> ImportJob | None:
    """Import the project's linked folders again: new and changed files only. ``None`` if none is linked."""
    linked = [f for f in await linked_folders(project.id) if folder_ids is None or f["id"] in folder_ids]
    if not linked:
        return None
    return start(project, [f["id"] for f in linked], label=linked[0]["name"] if len(linked) == 1 else "", link=False)


async def forget_project(project_id: str) -> None:
    """A deleted project's linked folders go with it."""
    db = await _db()
    try:
        await db.execute("DELETE FROM project_drive_folders WHERE project_id = ?", (project_id,))
        await db.commit()
    finally:
        await db.close()
