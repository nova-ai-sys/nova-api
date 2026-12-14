"""The brain over HTTP: notes, the link graph, search and the review panel.

This is what the graph view, the Markdown editor and Personalisation in the
interface talk to. Every path is confined to the vault by :mod:`brain.paths`;
a write that would overwrite a file changed since it was read answers 409.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

import structlog
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from brain import review
from brain.note import Note, NoteType
from brain.paths import OutsideBrain, brain_root, relative_path, resolve_in_brain
from brain.service import get_index, get_vault
from brain.vault import NoteConflict, NoteNotFound

logger = structlog.stdlib.get_logger(__name__)

router = APIRouter(prefix="/api/v1/brain", tags=["brain"])

_MAX_NOTE_CHARS = 2_000_000


class NoteWrite(BaseModel):
    path: str = Field(..., min_length=4, max_length=400)
    body: str = Field("", max_length=_MAX_NOTE_CHARS)
    meta: Optional[dict[str, Any]] = None
    #: The token returned when the note was read; omitted to create a note.
    mtime: Optional[str] = None


class NoteRename(BaseModel):
    path: str = Field(..., min_length=4, max_length=400)
    new_path: str = Field(..., min_length=4, max_length=400)


class ReviewResolve(BaseModel):
    comment: str = Field(..., min_length=1, max_length=4000)


def _summary(note: Note) -> dict[str, Any]:
    return {
        "path": note.path,
        "title": note.title,
        "type": note.type.value,
        "project": note.project,
        "updated": str(note.meta["updated"]) if note.meta.get("updated") else None,
    }


def _plain(value: Any, depth: int = 0) -> Any:
    """``value`` as something JSON can carry, whatever a note's YAML held."""
    if isinstance(value, (str, int, float, bool, type(None))):
        if isinstance(value, float) and value != value or value in (float("inf"), float("-inf")):
            return str(value)
        return value[:4000] if isinstance(value, str) else value
    if depth >= 4:
        return "…"
    if isinstance(value, dict):
        return {str(k)[:200]: _plain(v, depth + 1) for k, v in list(value.items())[:100]}
    if isinstance(value, (list, tuple, set)):
        return [_plain(v, depth + 1) for v in list(value)[:100]]
    if isinstance(value, bytes):
        return "(binary)"
    return str(value)[:4000]


def _full(note: Note) -> dict[str, Any]:
    return {
        **_summary(note),
        "meta": _plain(note.meta),
        "body": note.body,
        "mtime": str(note.mtime_ns or ""),
    }


#: Notes NOVA always reads; they can be edited but not moved or removed.
_PROTECTED = {"profile.md", "instructions.md"}


def _is_protected(path: str) -> bool:
    """Whether ``path`` names a protected note, however it is spelt.

    ``./profile.md``, ``memories/../profile.md`` and, on a file system that
    ignores case, ``Profile.md`` are all the same file.
    """
    try:
        return relative_path(resolve_in_brain(path)).lower() in _PROTECTED
    except (OutsideBrain, ValueError):
        return False


def _guard(exc: Exception) -> HTTPException:
    if isinstance(exc, OutsideBrain):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, NoteNotFound):
        return HTTPException(status_code=404, detail="Note not found")
    if isinstance(exc, NoteConflict):
        return HTTPException(
            status_code=409,
            detail="The note changed on disk since it was opened. Reload it and try again.",
        )
    if isinstance(exc, (OSError, UnicodeError)):
        return HTTPException(status_code=400, detail="That is not a usable note path")
    raise exc


async def _sync() -> None:
    try:
        await get_index().sync()
    except Exception:
        logger.warning("brain sync failed", exc_info=True)


# ── Notes ─────────────────────────────────────────────────────────


@router.get("/status")
async def status() -> dict[str, Any]:
    try:
        vault = get_vault()
        return {"path": str(brain_root()), "notes": sum(1 for _ in vault.paths()), "available": True}
    except Exception as exc:
        return {"path": "", "notes": 0, "available": False, "detail": str(exc)}


@router.get("/notes")
async def list_notes(
    project: Optional[str] = Query(None, max_length=80),
    type: Optional[str] = Query(None, max_length=20),
) -> dict[str, Any]:
    def collect() -> list[dict[str, Any]]:
        notes = get_vault().notes(project=project)
        return [_summary(n) for n in notes if not type or n.type.value == type]

    try:
        # Reads every note: off the event loop, so a large vault does not
        # freeze a chat that is streaming.
        return {"notes": await asyncio.to_thread(collect)}
    except (OutsideBrain, OSError, UnicodeError) as exc:
        raise _guard(exc)


@router.get("/note")
async def read_note(path: str = Query(..., max_length=400)) -> dict[str, Any]:
    try:
        return _full(get_vault().read(path))
    except (OutsideBrain, NoteNotFound, OSError, UnicodeError) as exc:
        raise _guard(exc)


@router.put("/note")
async def write_note(request: NoteWrite) -> dict[str, Any]:
    vault = get_vault()
    try:
        if request.mtime:
            note = vault.read(request.path)
            try:
                seen = int(request.mtime)
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid mtime") from None
            if note.mtime_ns != seen:
                raise NoteConflict(request.path)
        else:
            note = Note(path=request.path)
        # The user's own words are saved as written. Redaction is for text
        # NOVA writes itself: applied here it ate ordinary prose and code.
        note.body = request.body
        if request.meta is not None:
            # Identity and dates are NOVA's; everything else is the user's.
            kept = {k: note.meta[k] for k in ("id", "created") if k in note.meta}
            note.meta = {**request.meta, **kept}
        if "type" not in note.meta:
            note.meta["type"] = _type_for(request.path).value
        saved = vault.write(note.stamp())
    except (OutsideBrain, NoteNotFound, NoteConflict, OSError, UnicodeError) as exc:
        raise _guard(exc)
    await _sync()
    return _full(saved)


def _type_for(path: str) -> NoteType:
    """What a note created at ``path`` is, from the area it is in."""
    parts = path.split("/")
    area = parts[2] if parts[0] == "projects" and len(parts) > 3 else parts[0]
    return {
        "memories": NoteType.MEMORY,
        "conversations": NoteType.CONVERSATION,
        "documents": NoteType.DOCUMENT,
        "context": NoteType.CONTEXT,
        "reviews": NoteType.RESOLUTION,
    }.get(area, NoteType.NOTE)


@router.post("/note/rename")
async def rename_note(request: NoteRename) -> dict[str, Any]:
    if _is_protected(request.path) or _is_protected(request.new_path):
        raise HTTPException(status_code=400, detail="This note cannot be renamed")
    try:
        note = get_vault().rename(request.path, request.new_path)
    except (OutsideBrain, NoteNotFound, NoteConflict, OSError, UnicodeError) as exc:
        raise _guard(exc)
    await _sync()
    return _full(note)


@router.delete("/note")
async def delete_note(path: str = Query(..., max_length=400)) -> dict[str, bool]:
    if _is_protected(path):
        raise HTTPException(status_code=400, detail="This note cannot be deleted")
    try:
        get_vault().delete(path)
    except (OutsideBrain, NoteNotFound, OSError, UnicodeError) as exc:
        raise _guard(exc)
    await _sync()
    return {"deleted": True}


# ── Graph and search ──────────────────────────────────────────────


@router.get("/graph")
async def graph(project: Optional[str] = Query(None, max_length=80)) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(get_vault().graph, project)
    except (OutsideBrain, OSError, UnicodeError) as exc:
        raise _guard(exc)


@router.get("/search")
async def search(
    q: str = Query(..., min_length=1, max_length=500),
    project: Optional[str] = Query(None, max_length=80),
    limit: int = Query(10, ge=1, le=50),
) -> dict[str, Any]:
    hits = await get_index().search(q, k=limit, project=project, include_always_on=True)
    seen: set[str] = set()
    results = []
    for rank, hit in enumerate(hits):
        if hit["path"] in seen:
            continue
        seen.add(hit["path"])
        results.append({
            "path": hit["path"],
            "title": hit["title"],
            "snippet": " ".join(hit["content"].split())[:280],
            "score": round(1.0 / (rank + 1), 3),
        })
    return {"results": results}


@router.post("/reindex")
async def reindex() -> dict[str, int]:
    result = await get_index().rebuild()
    return {"notes": result["notes"]}


# ── Review panel ──────────────────────────────────────────────────


@router.get("/reviews")
async def reviews(status: Optional[str] = Query(None, pattern="^(open|resolved|dismissed)$")) -> dict[str, Any]:
    return {"reviews": await review.list_reviews(status), "open": await review.count_open()}


@router.get("/reviews/scan")
async def scan_status() -> dict[str, bool]:
    """Whether a check of the whole brain is under way."""
    return {"running": review.is_scanning()}


@router.post("/reviews/scan")
async def scan_reviews() -> dict[str, bool]:
    return {"started": review.start_scan()}


@router.post("/reviews/recheck")
async def recheck_reviews() -> dict[str, int]:
    """Check the open items again under the current rules ("Check again").

    Sets aside the ones that are not contradictions between two lasting
    facts, settles the ones a newer fact replaces, and keeps the rest. Runs
    only when the user asks.
    """
    return await review.recheck()


@router.post("/reviews/{review_id}/resolve")
async def resolve_review(review_id: str, request: ReviewResolve) -> dict[str, Any]:
    result = await review.resolve(review_id, request.comment)
    if result is None:
        raise HTTPException(status_code=404, detail="Review not found")
    return result


@router.post("/reviews/{review_id}/dismiss")
async def dismiss_review(review_id: str) -> dict[str, Any]:
    result = await review.dismiss(review_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Review not found")
    return result
