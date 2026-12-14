"""Application state in SQLite, and the brain built on top of it.

What NOVA remembers lives in the brain (see :mod:`brain`), as Markdown notes.
This package keeps the small database for what is not knowledge -- projects,
reviews -- and the keyword search the brain's index uses.
"""

from __future__ import annotations

import structlog

logger = structlog.stdlib.get_logger(__name__)


async def init_memory() -> None:
    """Open the database, lay out the brain and migrate any older memory.

    Called from the API lifespan (and by the evals).
    """
    from brain import migrate, projects, review
    from brain.service import get_vault
    from memory.database import init_db

    await init_db()
    await projects.init()
    await review.init()
    get_vault()
    try:
        await migrate.run()
    except Exception:
        logger.exception("moving the old memory into the brain failed")


__all__ = ["init_memory"]
