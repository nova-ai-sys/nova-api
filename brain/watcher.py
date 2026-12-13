"""Pick up notes changed outside NOVA -- in Obsidian or any editor.

Watches the vault and re-syncs the index shortly after the files settle. Sync
tools and editors write in bursts, so changes are debounced rather than
indexed one by one.
"""

from __future__ import annotations

import asyncio

import structlog

from brain.paths import brain_root
from brain.service import get_index

logger = structlog.stdlib.get_logger(__name__)

_DEBOUNCE_MS = 1200
_task: asyncio.Task | None = None


def _is_note(_change, path: str) -> bool:
    relative = path[len(str(brain_root())):]
    return path.endswith(".md") and "/." not in relative


async def _watch() -> None:
    from watchfiles import awatch

    try:
        await get_index().sync()
    except Exception:
        logger.warning("initial brain sync failed", exc_info=True)
    try:
        async for _changes in awatch(
            brain_root(), watch_filter=_is_note, debounce=_DEBOUNCE_MS, recursive=True
        ):
            try:
                await get_index().sync()
            except Exception:
                logger.warning("brain sync failed", exc_info=True)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.warning("brain watcher stopped", exc_info=True)


def start() -> None:
    """Start watching the vault (idempotent). Call from the API lifespan."""
    global _task
    if _task is None or _task.done():
        _task = asyncio.get_running_loop().create_task(_watch(), name="brain-watcher")


async def stop() -> None:
    global _task
    if _task is not None:
        _task.cancel()
        try:
            await _task
        except (asyncio.CancelledError, Exception):
            pass
        _task = None
