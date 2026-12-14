"""Projects and their documents over HTTP.

Projects replace the folders the interface used to keep in the browser. A
project's documents are notes in its area of the brain; adding one reads the
file and keeps its text, never a copy of the file.
"""

from __future__ import annotations

import asyncio
from typing import Annotated, Any, Optional

import httpx
import structlog
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from brain import documents, drive, imports, projects
from brain.projects import Project, ProjectNotFound

logger = structlog.stdlib.get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["projects"])

_SESSION_ID = r"^[A-Za-z0-9_:-]{1,160}$"
# A named colour from the interface palette ("green", "teal") or a hex value.
_COLOR = r"^(#[0-9a-fA-F]{6}|[a-z]{3,12})$"


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    color: Optional[str] = Field(None, pattern=_COLOR)


class ProjectUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=80)
    color: Optional[str] = Field(None, pattern=_COLOR)
    instructions: Optional[str] = Field(None, max_length=20000)


class SessionProject(BaseModel):
    project_id: Optional[str] = Field(None, max_length=64)


# Enough for any project a person keeps; the interface sends larger selections in parts.
MAX_BULK_DELETE = 200


class DocumentIds(BaseModel):
    ids: list[Annotated[str, Field(min_length=1, max_length=200)]] = Field(..., min_length=1, max_length=MAX_BULK_DELETE)


#: Items one import may name; a folder among them counts once, whatever it holds.
MAX_IMPORT_ITEMS = 200


class ImportRequest(BaseModel):
    provider: str = Field("google", pattern="^google$")
    ids: list[Annotated[str, Field(min_length=1, max_length=200)]] = Field(..., min_length=1, max_length=MAX_IMPORT_ITEMS)
    #: What the progress row is called ("Marketing"); the API names it when absent.
    label: Optional[str] = Field(None, max_length=200)


class SyncRequest(BaseModel):
    #: Linked folders to sync; all of them when absent.
    ids: Optional[list[Annotated[str, Field(min_length=1, max_length=200)]]] = Field(None, max_length=MAX_IMPORT_ITEMS)


class RemoteDocument(BaseModel):
    provider: str = Field(..., pattern="^(google|microsoft)$")
    file_id: str = Field(..., min_length=1, max_length=200)


async def _project(project_id: str) -> Project:
    try:
        return await projects.get_project(project_id)
    except ProjectNotFound:
        raise HTTPException(status_code=404, detail="Project not found") from None


async def _view(project: Project, chat_counts: dict[str, int] | None = None) -> dict[str, Any]:
    if chat_counts is None:
        chat_counts = _count((await projects.session_project_ids()).values())
    return {
        **project.as_dict(),
        "instructions": projects.get_instructions(project.slug),
        "chat_count": chat_counts.get(project.id, 0),
        "document_count": documents.count_documents(project.slug),
    }


def _count(values) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


# ── Projects ──────────────────────────────────────────────────────


@router.get("/projects")
async def list_projects() -> dict[str, Any]:
    counts = _count((await projects.session_project_ids()).values())
    return {"projects": [await _view(p, counts) for p in await projects.list_projects()]}


@router.post("/projects")
async def create_project(request: ProjectCreate) -> dict[str, Any]:
    if not request.name.strip():
        raise HTTPException(status_code=422, detail="A project needs a name")
    return await _view(await projects.create_project(request.name, request.color))


@router.patch("/projects/{project_id}")
async def update_project(project_id: str, request: ProjectUpdate) -> dict[str, Any]:
    await _project(project_id)
    project = await projects.update_project(project_id, request.name, request.color)
    if request.instructions is not None:
        projects.set_instructions(project, request.instructions)
    return await _view(project)


@router.delete("/projects/{project_id}")
async def delete_project(project_id: str, forget: bool = Query(False)) -> dict[str, bool]:
    await _project(project_id)
    await projects.delete_project(project_id, forget=forget)
    await imports.forget_project(project_id)
    if forget:
        from brain.service import get_index

        try:
            await get_index().sync()
        except Exception:
            logger.warning("brain sync after deleting a project failed", exc_info=True)
    return {"deleted": True}


@router.put("/chat/history/{session_id}/project")
async def move_session(session_id: str, request: SessionProject) -> dict[str, Any]:
    import re

    if not re.fullmatch(_SESSION_ID, session_id):
        raise HTTPException(status_code=400, detail="Invalid session id")
    try:
        await projects.set_session_project(session_id, request.project_id)
    except ProjectNotFound:
        raise HTTPException(status_code=404, detail="Project not found") from None
    return {"session_id": session_id, "project_id": request.project_id}


# ── Documents ─────────────────────────────────────────────────────


@router.get("/projects/{project_id}/documents")
async def list_documents(project_id: str) -> dict[str, Any]:
    project = await _project(project_id)
    # Reads the project's notes: off the event loop.
    return {"documents": await asyncio.to_thread(documents.list_documents, project)}


@router.post("/projects/{project_id}/documents")
async def upload_document(project_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    project = await _project(project_id)
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    if documents.extension(file.filename) not in documents.ALLOWED:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported: {', '.join(sorted(documents.ALLOWED))}",
        )
    data = await file.read(documents.MAX_FILE_SIZE + 1)
    if len(data) > documents.MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File too large (50 MB at most)")
    try:
        # The bytes exist only in this request; what is kept is the text.
        return await documents.add_document(project, file.filename, data)
    except documents.UnsupportedDocument as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


def _remote_error(exc: Exception) -> HTTPException:
    from nova_mcp.servers._common import ServiceError

    if isinstance(exc, documents.UnsupportedDocument):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, ServiceError):
        return HTTPException(status_code=409, detail="That service is not connected. Sign in from Connections.")
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code in (401, 403):
            return HTTPException(status_code=409, detail="The service refused access. Sign in again from Connections.")
        if code == 404:
            return HTTPException(status_code=404, detail="File not found")
    if isinstance(exc, httpx.HTTPError):
        return HTTPException(status_code=502, detail="The service could not be reached")
    logger.warning("remote document request failed", error=type(exc).__name__)
    return HTTPException(status_code=502, detail="The service gave an answer NOVA could not use")


@router.post("/projects/{project_id}/documents/remote")
async def add_remote_document(project_id: str, request: RemoteDocument) -> dict[str, Any]:
    project = await _project(project_id)
    try:
        return await documents.add_remote_document(project, request.provider, request.file_id)
    except Exception as exc:
        raise _remote_error(exc) from None


@router.get("/connections/{provider}/files")
async def remote_files(provider: str, q: str = Query("", max_length=200)) -> dict[str, Any]:
    if provider not in ("google", "microsoft"):
        raise HTTPException(status_code=404, detail="That service has no files")
    try:
        return {"files": await documents.list_remote_files(provider, q)}
    except Exception as exc:
        raise _remote_error(exc) from None


@router.post("/projects/{project_id}/documents/delete")
async def delete_documents(project_id: str, request: DocumentIds) -> dict[str, list[str]]:
    """Delete several documents at once; the brain index syncs once, not per document."""
    project = await _project(project_id)
    deleted, failed = await documents.delete_documents(project, request.ids)
    return {"deleted": deleted, "failed": failed}


@router.delete("/projects/{project_id}/documents/{document_id}")
async def delete_document(project_id: str, document_id: str) -> dict[str, bool]:
    project = await _project(project_id)
    if not await documents.delete_document(project, document_id):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": True}


# ── Google Drive: browse, and import files and whole folders ──────


@router.get("/connections/google/places")
async def drive_places() -> dict[str, Any]:
    """My Drive, Shared with me, Starred, Recent and each shared drive."""
    try:
        return {"places": await drive.places()}
    except Exception as exc:
        raise _remote_error(exc) from None


@router.get("/connections/google/browse")
async def drive_browse(
    place: str = Query(drive.MY_DRIVE, max_length=220),
    folder: Optional[str] = Query(None, max_length=200),
    q: str = Query("", max_length=200),
    page_token: Optional[str] = Query(None, max_length=2000),
    with_path: bool = Query(False),
) -> dict[str, Any]:
    """One page of a place or of a folder in it, folders first; ``q`` searches by name."""
    try:
        return await drive.browse(place, folder or None, q, page_token or None, with_path)
    except Exception as exc:
        raise _remote_error(exc) from None


def _job_or_404(project_id: str, job_id: str) -> imports.ImportJob:
    job = imports.get_job(project_id, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Import not found")
    return job


async def _require_google() -> None:
    try:
        await drive.token()
    except Exception as exc:
        raise _remote_error(exc) from None


@router.post("/projects/{project_id}/imports", status_code=202)
async def start_import(project_id: str, request: ImportRequest) -> dict[str, Any]:
    """Read the chosen Drive files, and everything in the chosen folders, in the background."""
    project = await _project(project_id)
    await _require_google()
    try:
        job = imports.start(project, request.ids, label=request.label or "")
    except documents.UnsupportedDocument as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return job.view()


@router.get("/projects/{project_id}/imports")
async def list_imports(project_id: str) -> dict[str, Any]:
    await _project(project_id)
    return {"imports": [job.view() for job in imports.jobs_of(project_id)]}


@router.get("/projects/{project_id}/imports/{job_id}")
async def get_import(project_id: str, job_id: str) -> dict[str, Any]:
    return _job_or_404(project_id, job_id).view()


@router.post("/projects/{project_id}/imports/{job_id}/cancel")
async def cancel_import(project_id: str, job_id: str) -> dict[str, Any]:
    _job_or_404(project_id, job_id)
    job = imports.cancel(project_id, job_id)
    assert job is not None
    return job.view()


@router.get("/projects/{project_id}/linked-folders")
async def linked_folders(project_id: str) -> dict[str, Any]:
    await _project(project_id)
    return {"folders": await imports.linked_folders(project_id)}


@router.post("/projects/{project_id}/linked-folders/sync", status_code=202)
async def sync_linked_folders(project_id: str, request: SyncRequest) -> dict[str, Any]:
    """Import the linked folders again: what is new or changed in Drive since."""
    project = await _project(project_id)
    await _require_google()
    job = await imports.sync_again(project, request.ids)
    if job is None:
        raise HTTPException(status_code=404, detail="No linked folder to sync")
    return job.view()


@router.delete("/projects/{project_id}/linked-folders/{folder_id}")
async def unlink_folder(project_id: str, folder_id: str) -> dict[str, bool]:
    """Stop syncing a folder; the documents it brought stay."""
    await _project(project_id)
    if not await imports.unlink_folder(project_id, folder_id):
        raise HTTPException(status_code=404, detail="Folder not linked")
    return {"unlinked": True}
