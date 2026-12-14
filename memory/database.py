"""Async SQLite database initialization and connection helpers.

Opens ``data/nova_memory.db``, which holds application state that does not
belong in the brain: projects, which project a chat is in, and reviews.  Call ``init_db()`` once
at application startup (from ``api/main.py`` lifespan).

All write operations use WAL mode for better async concurrency.
"""

from __future__ import annotations

import os
from pathlib import Path

import aiosqlite
import structlog

logger = structlog.stdlib.get_logger(__name__)

# Default database path -- overridable via env var
_DEFAULT_DB_PATH = os.path.join("data", "nova_memory.db")
#: Set by ``init_db(path)``; otherwise the environment is read at call time,
#: so a test that redirects ``MEMORY_DB_PATH`` is never handed the real file.
_db_path: str | None = None

#: Tables are created by the modules that own them (``brain.projects``,
#: ``brain.review``). The ``facts``, ``episodes`` and ``documents`` tables of
#: earlier versions are moved into the brain by ``brain.migrate`` and dropped.
_SCHEMA_SQL = ""


async def init_db(db_path: str | None = None) -> None:
    """Create the memory database and tables if they don't exist.

    Parameters
    ----------
    db_path:
        Override the default database path.  When *None* the value from
        ``MEMORY_DB_PATH`` env-var (or ``data/nova_memory.db``) is used.
    """
    global _db_path
    if db_path is not None:
        _db_path = db_path

    path = get_db_path()
    # Ensure the parent directory exists
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    async with aiosqlite.connect(path) as db:
        await db.execute("PRAGMA journal_mode=WAL;")
        if _SCHEMA_SQL:
            await db.executescript(_SCHEMA_SQL)
        await db.commit()

    logger.info("memory database initialized", path=path)


async def get_db() -> aiosqlite.Connection:
    """Return an open aiosqlite connection to the memory database.

    Callers are responsible for closing the connection (prefer
    ``async with get_db() as db:`` pattern).
    """
    path = get_db_path()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = await aiosqlite.connect(path)
    await db.execute("PRAGMA foreign_keys = ON;")
    db.row_factory = aiosqlite.Row
    return db


def get_db_path() -> str:
    """Return the current database file path (useful for tests)."""
    return _db_path or os.getenv("MEMORY_DB_PATH", _DEFAULT_DB_PATH)
