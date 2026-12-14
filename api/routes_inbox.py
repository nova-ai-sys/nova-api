"""The inbox, where routine results arrive, and the interface's event stream.

A routine runs with nobody watching; its answer used to sit in the routine's
run log, cut at 2000 characters, where nobody would look. The inbox lists every
finished run, newest first, with the whole answer and whether it has been read.
Removing an item only hides it here: the routine's own run log keeps the run.

``GET /events`` is a Server-Sent Events stream the interface keeps open to hear
when a new result arrives (and a ping now and then so proxies keep it alive).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from api import events

router = APIRouter(prefix="/api/v1", tags=["inbox"])

#: Seconds between pings on an idle event stream.
PING_SECONDS = 20.0


class InboxItem(BaseModel):
    id: str
    task_id: str
    task_name: str
    status: str  # success | error
    started_at: str
    finished_at: str | None
    text: str
    read: bool


class InboxListResponse(BaseModel):
    items: list[InboxItem]
    total: int
    unread: int


def _store():
    from scheduler import get_scheduler

    return get_scheduler().store


def _to_item(entry: dict[str, Any], lang: str) -> InboxItem:
    from scheduler.history import explain_failure

    exe = entry["execution"]
    succeeded = exe.status == "success"
    return InboxItem(
        id=exe.id,
        task_id=exe.task_id,
        task_name=entry["task_name"] or "",
        status="success" if succeeded else "error",
        started_at=exe.started_at.isoformat(),
        finished_at=exe.finished_at.isoformat() if exe.finished_at else None,
        # The whole answer; runs from before the inbox only kept the cut one.
        # A failure gets the short readable reason; the raw error stays in the log.
        text=(exe.result_text or exe.result_summary or "") if succeeded else explain_failure(exe.error, lang),
        read=exe.read_at is not None,
    )


@router.get("/inbox", response_model=InboxListResponse)
async def list_inbox(
    limit: int = Query(default=30, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    lang: str = Query(default="en"),
) -> InboxListResponse:
    store = _store()
    entries = await store.list_inbox(limit=limit, offset=offset)
    return InboxListResponse(
        items=[_to_item(e, lang) for e in entries],
        total=await store.count_inbox(),
        unread=await store.count_inbox(unread_only=True),
    )


@router.get("/inbox/unread-count")
async def inbox_unread_count() -> dict[str, int]:
    return {"count": await _store().count_inbox(unread_only=True)}


@router.post("/inbox/read-all")
async def inbox_read_all() -> dict[str, int]:
    return {"updated": await _store().mark_inbox_read()}


@router.post("/inbox/{exec_id}/read")
async def inbox_read(exec_id: str) -> dict[str, bool]:
    store = _store()
    if await store.get_inbox_item(exec_id) is None:
        raise HTTPException(status_code=404, detail="Not in the inbox")
    await store.mark_inbox_read(exec_id)
    return {"read": True}


@router.delete("/inbox/{exec_id}")
async def inbox_delete(exec_id: str) -> dict[str, bool]:
    store = _store()
    if await store.get_inbox_item(exec_id) is None:
        raise HTTPException(status_code=404, detail="Not in the inbox")
    await store.hide_from_inbox(exec_id)
    return {"deleted": True}


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


async def _stream(request: Request) -> AsyncIterator[str]:
    queue = events.bus.subscribe()
    try:
        # Sent at once, so the browser knows the stream is open.
        yield _sse({"type": "ping"})
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=PING_SECONDS)
            except asyncio.TimeoutError:
                if await request.is_disconnected():
                    return
                yield _sse({"type": "ping"})
                continue
            if events.is_closed(event):
                return  # dropped for falling behind; the browser reconnects
            yield _sse(event)
    finally:
        events.bus.unsubscribe(queue)


@router.get("/events")
async def event_stream(request: Request) -> StreamingResponse:
    return StreamingResponse(
        _stream(request),
        media_type="text/event-stream",
        # X-Accel-Buffering: a proxy in front (nginx in the container image)
        # must pass each event on as it comes, not when its buffer fills.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )
