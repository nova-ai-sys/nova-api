"""Pending actions: list them, confirm them, cancel them (see agent.actions)."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from agent import actions

router = APIRouter(prefix="/api/v1/actions", tags=["actions"])


class ActionResponse(BaseModel):
    id: str
    tool: str
    args: dict[str, Any]
    session_id: str | None
    origin: str
    status: Literal["pending", "running", "done", "failed", "cancelled", "expired"]
    created_at: str
    resolved_at: str | None
    result: str | None


class ActionListResponse(BaseModel):
    actions: list[ActionResponse]


@router.get("", response_model=ActionListResponse)
async def list_pending_actions(
    session_id: str | None = Query(None),
    status: str | None = Query("pending"),
) -> ActionListResponse:
    items = actions.list_actions(session_id=session_id, status=status or None)
    return ActionListResponse(actions=[ActionResponse(**a) for a in items])


def _note_in_session(action: dict) -> None:
    """Tell the model, on its next turn, what became of the action."""
    session_id = action.get("session_id")
    if not session_id:
        return
    from api import routes

    session = routes._get_session(session_id)
    if action["status"] == "done":
        text = f"Done: {action['tool']} was confirmed by the user and executed.\n\n{action['result']}"
    elif action["status"] == "cancelled":
        text = f"Cancelled: the user did not confirm {action['tool']}; nothing was done."
    else:
        text = f"Failed: {action['tool']} was confirmed but did not succeed: {action['result']}"
    session.setdefault("messages", []).append(AIMessage(content=text))
    routes._persist_session(session_id, session)


@router.post("/{action_id}/confirm", response_model=ActionResponse)
async def confirm_action(action_id: str) -> ActionResponse:
    try:
        action = await actions.confirm(action_id)
    except KeyError:
        raise HTTPException(404, "No such action")
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    _note_in_session(action)
    return ActionResponse(**action)


@router.post("/{action_id}/cancel", response_model=ActionResponse)
async def cancel_action(action_id: str) -> ActionResponse:
    try:
        action = actions.cancel(action_id)
    except KeyError:
        raise HTTPException(404, "No such action")
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    _note_in_session(action)
    return ActionResponse(**action)
