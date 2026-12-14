"""SQLite store for scheduled task metadata and execution logs.

Separate from the memory database -- uses ``data/nova_scheduler.db``.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import aiosqlite
import structlog

from scheduler.models import ScheduledTask, TaskExecution

logger = structlog.stdlib.get_logger(__name__)

_DEFAULT_DB_PATH = os.path.join("data", "nova_scheduler.db")


def get_db_path() -> str:
    """Where the database lives, read at call time.

    Read once at import, the path was fixed before the tests (or a settings
    change) could point it elsewhere, so every test shared the first one's file.
    """
    return os.getenv("SCHEDULER_DB_PATH", _DEFAULT_DB_PATH)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS scheduled_tasks (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    prompt        TEXT NOT NULL,
    trigger_type  TEXT NOT NULL,
    trigger_args  TEXT NOT NULL,
    enabled       INTEGER DEFAULT 1,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_run_at   TIMESTAMP,
    next_run_at   TIMESTAMP,
    schedule      TEXT,
    timezone      TEXT
);

CREATE TABLE IF NOT EXISTS task_executions (
    id               TEXT PRIMARY KEY,
    task_id          TEXT NOT NULL,
    started_at       TIMESTAMP NOT NULL,
    finished_at      TIMESTAMP,
    duration_seconds REAL,
    status           TEXT NOT NULL DEFAULT 'running',
    result_summary   TEXT,
    error            TEXT,
    tokens_used      INTEGER,
    result_text      TEXT,
    read_at          TIMESTAMP,
    inbox_hidden_at  TIMESTAMP,
    FOREIGN KEY (task_id) REFERENCES scheduled_tasks(id) ON DELETE CASCADE
);
"""

# Columns added after the first release. CREATE TABLE IF NOT EXISTS leaves an
# existing table as it is, so databases from before get them one by one.
_ADDED_TASK_COLUMNS = {"schedule": "TEXT", "timezone": "TEXT"}
# The inbox: the whole answer (``result_summary`` stays cut at 2000 characters
# for the run log), when it was read, and when it was removed from the inbox.
_ADDED_EXECUTION_COLUMNS = {"result_text": "TEXT", "read_at": "TIMESTAMP", "inbox_hidden_at": "TIMESTAMP"}

#: Runs that reach the inbox: finished ones the user has not removed from it.
_INBOX_WHERE = "e.status != 'running' AND e.inbox_hidden_at IS NULL"


class SchedulerStore:
    """Async CRUD for scheduled tasks and execution logs."""

    async def init_db(self) -> None:
        """Create tables if they don't exist."""
        path = get_db_path()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(path) as db:
            await db.execute("PRAGMA journal_mode=WAL;")
            await db.execute("PRAGMA foreign_keys=ON;")
            await db.executescript(_SCHEMA_SQL)
            cursor = await db.execute("PRAGMA table_info(scheduled_tasks)")
            existing = {row[1] for row in await cursor.fetchall()}
            for column, kind in _ADDED_TASK_COLUMNS.items():
                if column not in existing:
                    await db.execute(f"ALTER TABLE scheduled_tasks ADD COLUMN {column} {kind}")
            cursor = await db.execute("PRAGMA table_info(task_executions)")
            existing = {row[1] for row in await cursor.fetchall()}
            for column, kind in _ADDED_EXECUTION_COLUMNS.items():
                if column not in existing:
                    await db.execute(f"ALTER TABLE task_executions ADD COLUMN {column} {kind}")
            if "read_at" not in existing:
                # Runs from before the inbox existed are old news: they arrive
                # read, so the first start does not greet the user with a
                # badge counting every run there ever was.
                await db.execute(
                    "UPDATE task_executions SET read_at = COALESCE(finished_at, started_at) "
                    "WHERE status != 'running'"
                )
            await db.commit()
        logger.info("scheduler database initialized", path=path)

    async def _get_db(self) -> aiosqlite.Connection:
        db = await aiosqlite.connect(get_db_path())
        db.row_factory = aiosqlite.Row
        await db.execute("PRAGMA foreign_keys=ON;")
        return db

    # ── Scheduled Tasks CRUD ─────────────────────────────────────

    async def create_task(self, task: ScheduledTask) -> ScheduledTask:
        db = await self._get_db()
        try:
            await db.execute(
                """INSERT INTO scheduled_tasks
                   (id, name, prompt, trigger_type, trigger_args, enabled,
                    schedule, timezone)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (task.id, task.name, task.prompt, task.trigger_type,
                 json.dumps(task.trigger_args), int(task.enabled),
                 json.dumps(task.schedule) if task.schedule is not None else None,
                 task.timezone),
            )
            await db.commit()
            return task
        finally:
            await db.close()

    async def get_task(self, task_id: str) -> Optional[ScheduledTask]:
        db = await self._get_db()
        try:
            cursor = await db.execute(
                "SELECT * FROM scheduled_tasks WHERE id = ?", (task_id,)
            )
            row = await cursor.fetchone()
            return self._row_to_task(row) if row else None
        finally:
            await db.close()

    async def list_tasks(self) -> list[ScheduledTask]:
        db = await self._get_db()
        try:
            cursor = await db.execute(
                "SELECT * FROM scheduled_tasks ORDER BY created_at DESC"
            )
            rows = await cursor.fetchall()
            return [self._row_to_task(r) for r in rows]
        finally:
            await db.close()

    async def update_task(self, task_id: str, **fields) -> Optional[ScheduledTask]:
        db = await self._get_db()
        try:
            sets: list[str] = []
            vals: list = []
            for k, v in fields.items():
                if k == "trigger_args":
                    v = json.dumps(v)
                elif k == "schedule":
                    v = json.dumps(v) if v is not None else None
                elif k == "enabled":
                    v = int(v)
                sets.append(f"{k} = ?")
                vals.append(v)
            sets.append("updated_at = CURRENT_TIMESTAMP")
            vals.append(task_id)

            await db.execute(
                f"UPDATE scheduled_tasks SET {', '.join(sets)} WHERE id = ?",
                vals,
            )
            await db.commit()
            return await self.get_task(task_id)
        finally:
            await db.close()

    async def delete_task(self, task_id: str) -> bool:
        db = await self._get_db()
        try:
            cursor = await db.execute(
                "DELETE FROM scheduled_tasks WHERE id = ?", (task_id,)
            )
            await db.commit()
            return cursor.rowcount > 0
        finally:
            await db.close()

    async def fail_unfinished_executions(self, reason: str) -> int:
        """Close runs still marked "running" from a process that is gone.

        Without this a run cut short by closing NOVA stays "running" for ever
        in the history. Returns how many were closed.
        """
        db = await self._get_db()
        try:
            cursor = await db.execute(
                """UPDATE task_executions
                   SET status = 'error', error = ?, finished_at = ?
                   WHERE status = 'running'""",
                (reason, datetime.now().astimezone().isoformat()),
            )
            await db.commit()
            return cursor.rowcount
        finally:
            await db.close()

    async def update_last_run(self, task_id: str, ts: datetime) -> None:
        db = await self._get_db()
        try:
            await db.execute(
                "UPDATE scheduled_tasks SET last_run_at = ? WHERE id = ?",
                (ts.isoformat(), task_id),
            )
            await db.commit()
        finally:
            await db.close()

    # ── Task Executions ──────────────────────────────────────────

    async def save_execution(self, execution: TaskExecution) -> None:
        db = await self._get_db()
        try:
            await db.execute(
                """INSERT INTO task_executions
                   (id, task_id, started_at, finished_at, duration_seconds,
                    status, result_summary, error, tokens_used, result_text, read_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (execution.id, execution.task_id,
                 execution.started_at.isoformat(),
                 execution.finished_at.isoformat() if execution.finished_at else None,
                 execution.duration_seconds, execution.status,
                 execution.result_summary, execution.error, execution.tokens_used,
                 execution.result_text,
                 execution.read_at.isoformat() if execution.read_at else None),
            )
            await db.commit()
        finally:
            await db.close()

    async def update_execution(self, exec_id: str, **fields) -> None:
        db = await self._get_db()
        try:
            sets = []
            vals = []
            for k, v in fields.items():
                if isinstance(v, datetime):
                    v = v.isoformat()
                sets.append(f"{k} = ?")
                vals.append(v)
            vals.append(exec_id)
            await db.execute(
                f"UPDATE task_executions SET {', '.join(sets)} WHERE id = ?",
                vals,
            )
            await db.commit()
        finally:
            await db.close()

    async def get_task_logs(
        self, task_id: str, limit: int = 20, offset: int = 0,
        status: Optional[str] = None,
    ) -> list[TaskExecution]:
        db = await self._get_db()
        try:
            if status:
                cursor = await db.execute(
                    """SELECT * FROM task_executions
                       WHERE task_id = ? AND status = ?
                       ORDER BY started_at DESC LIMIT ? OFFSET ?""",
                    (task_id, status, limit, offset),
                )
            else:
                cursor = await db.execute(
                    """SELECT * FROM task_executions
                       WHERE task_id = ?
                       ORDER BY started_at DESC LIMIT ? OFFSET ?""",
                    (task_id, limit, offset),
                )
            rows = await cursor.fetchall()
            return [self._row_to_execution(r) for r in rows]
        finally:
            await db.close()

    # ── Inbox ────────────────────────────────────────────────────

    async def list_inbox(self, limit: int = 30, offset: int = 0) -> list[dict]:
        """Finished runs still in the inbox, newest first, with the task's name."""
        db = await self._get_db()
        try:
            cursor = await db.execute(
                f"""SELECT e.*, t.name AS task_name FROM task_executions e
                    LEFT JOIN scheduled_tasks t ON t.id = e.task_id
                    WHERE {_INBOX_WHERE}
                    ORDER BY COALESCE(e.finished_at, e.started_at) DESC, e.id DESC
                    LIMIT ? OFFSET ?""",
                (limit, offset),
            )
            rows = await cursor.fetchall()
            return [
                {"execution": self._row_to_execution(r), "task_name": r["task_name"]}
                for r in rows
            ]
        finally:
            await db.close()

    async def get_inbox_item(self, exec_id: str) -> Optional[dict]:
        db = await self._get_db()
        try:
            cursor = await db.execute(
                f"""SELECT e.*, t.name AS task_name FROM task_executions e
                    LEFT JOIN scheduled_tasks t ON t.id = e.task_id
                    WHERE e.id = ? AND {_INBOX_WHERE}""",
                (exec_id,),
            )
            row = await cursor.fetchone()
            return {"execution": self._row_to_execution(row), "task_name": row["task_name"]} if row else None
        finally:
            await db.close()

    async def count_inbox(self, unread_only: bool = False) -> int:
        db = await self._get_db()
        try:
            extra = " AND e.read_at IS NULL" if unread_only else ""
            cursor = await db.execute(
                f"SELECT COUNT(*) FROM task_executions e WHERE {_INBOX_WHERE}{extra}"
            )
            return (await cursor.fetchone())[0]
        finally:
            await db.close()

    async def mark_inbox_read(self, exec_id: Optional[str] = None) -> int:
        """Mark one inbox item read (or all, without ``exec_id``); how many changed."""
        db = await self._get_db()
        try:
            now = datetime.now().astimezone().isoformat()
            if exec_id is None:
                cursor = await db.execute(
                    f"UPDATE task_executions SET read_at = ? WHERE id IN "
                    f"(SELECT e.id FROM task_executions e WHERE {_INBOX_WHERE} AND e.read_at IS NULL)",
                    (now,),
                )
            else:
                cursor = await db.execute(
                    "UPDATE task_executions SET read_at = COALESCE(read_at, ?) WHERE id = ?",
                    (now, exec_id),
                )
            await db.commit()
            return cursor.rowcount
        finally:
            await db.close()

    async def hide_from_inbox(self, exec_id: str) -> None:
        """Take a run out of the inbox; the routine's own run log keeps it."""
        db = await self._get_db()
        try:
            now = datetime.now().astimezone().isoformat()
            await db.execute(
                "UPDATE task_executions SET inbox_hidden_at = ?, read_at = COALESCE(read_at, ?) WHERE id = ?",
                (now, now, exec_id),
            )
            await db.commit()
        finally:
            await db.close()

    # ── Helpers ──────────────────────────────────────────────────

    @staticmethod
    def _row_to_task(row) -> ScheduledTask:
        def _ts(val):
            if isinstance(val, str):
                try:
                    return datetime.fromisoformat(val)
                except ValueError:
                    return None
            return val

        return ScheduledTask(
            id=row["id"],
            name=row["name"],
            prompt=row["prompt"],
            trigger_type=row["trigger_type"],
            trigger_args=json.loads(row["trigger_args"]),
            enabled=bool(row["enabled"]),
            created_at=_ts(row["created_at"]),
            updated_at=_ts(row["updated_at"]),
            last_run_at=_ts(row["last_run_at"]),
            next_run_at=_ts(row["next_run_at"]),
            schedule=json.loads(row["schedule"]) if row["schedule"] else None,
            timezone=row["timezone"],
        )

    @staticmethod
    def _row_to_execution(row) -> TaskExecution:
        def _ts(val):
            if isinstance(val, str):
                try:
                    return datetime.fromisoformat(val)
                except ValueError:
                    return None
            return val

        return TaskExecution(
            id=row["id"],
            task_id=row["task_id"],
            started_at=_ts(row["started_at"]) or datetime.now(),
            finished_at=_ts(row["finished_at"]),
            duration_seconds=row["duration_seconds"],
            status=row["status"],
            result_summary=row["result_summary"],
            error=row["error"],
            tokens_used=row["tokens_used"],
            result_text=row["result_text"],
            read_at=_ts(row["read_at"]),
        )
