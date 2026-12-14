"""In-process events for the interface: something happened, the open tabs hear it.

One small publish/subscribe hub. Every open interface subscribes through
``GET /api/v1/events`` and gets its own bounded queue; ``publish`` never waits.
A subscriber that stops reading (a tab asleep, a stalled connection) fills its
queue and is dropped: its stream ends and the browser reconnects, instead of
the scheduler slowing down for it.
"""

from __future__ import annotations

import asyncio
from typing import Any

import structlog

logger = structlog.stdlib.get_logger(__name__)

#: Events a subscriber may fall behind by before it is dropped.
QUEUE_SIZE = 64

#: Put in a dropped subscriber's queue so its stream knows to end.
_CLOSED: dict[str, Any] = {"type": "__closed__"}


class EventBus:
    def __init__(self, queue_size: int = QUEUE_SIZE) -> None:
        self._queue_size = queue_size
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        # One extra slot so the closing marker always fits.
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._queue_size + 1)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(queue)

    def publish(self, event: dict[str, Any]) -> None:
        """Hand ``event`` to every subscriber without ever waiting for one."""
        for queue in list(self._subscribers):
            if queue.qsize() >= self._queue_size:
                self._subscribers.discard(queue)
                queue.put_nowait(_CLOSED)
                logger.info("event subscriber dropped: too slow")
                continue
            queue.put_nowait(event)


def is_closed(event: dict[str, Any]) -> bool:
    return event is _CLOSED


bus = EventBus()


def publish(event: dict[str, Any]) -> None:
    bus.publish(event)
