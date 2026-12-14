"""Pending actions: list them, confirm them, cancel them (see agent.actions)."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from agent import actions, chat_tools

router = APIRouter(prefix="/api/v1/actions", tags=["actions"])


class ActionResponse(BaseModel):
    id: str
    tool: str
    args: dict[str, Any]
    session_id: str | None
    origin: str
    #: What to draw: "connect" (sign in to a service), "automation" (create
    #: this automation?) or "action" (a plain confirmation).
    kind: str = "action"
    status: Literal["pending", "running", "done", "failed", "cancelled", "expired"]
    created_at: str
    resolved_at: str | None
    result: str | None


def _response(action: dict) -> ActionResponse:
    return ActionResponse(**action, kind=chat_tools.KINDS.get(action["tool"], "action"))


class ActionListResponse(BaseModel):
    actions: list[ActionResponse]


@router.get("", response_model=ActionListResponse)
async def list_pending_actions(
    session_id: str | None = Query(None),
    status: str | None = Query("pending"),
) -> ActionListResponse:
    items = actions.list_actions(session_id=session_id, status=status or None)
    return ActionListResponse(actions=[_response(a) for a in items])


def _note_in_session(action: dict) -> None:
    """Tell the model, on its next turn, what became of the action."""
    session_id = action.get("session_id")
    if not session_id:
        return
    from api import routes

    session = routes._get_session(session_id)
    kind = chat_tools.KINDS.get(action["tool"])
    label = action["args"].get("label") or action["args"].get("provider")
    if kind == "connect" and action["status"] == "done":
        text = (
            f"The user has just signed in with {label} from the card. {action['result']} "
            f"If they asked for something that needed it, carry on with that now."
        )
    elif kind == "connect" and action["status"] == "cancelled":
        text = f"The user chose not to connect {label} for now; nothing was connected."
    elif kind == "automation" and action["status"] == "done":
        text = f"The user confirmed the automation on the card and it now exists. {action['result']}"
    elif kind == "automation" and action["status"] == "cancelled":
        text = "The user cancelled the automation on the card; nothing was created."
    elif action["status"] == "done":
        text = f"Done: {action['tool']} was confirmed by the user and executed.\n\n{action['result']}"
    elif action["status"] == "cancelled":
        text = f"Cancelled: the user did not confirm {action['tool']}; nothing was done."
    else:
        text = f"Failed: {action['tool']} was confirmed but did not succeed: {action['result']}"
    # The text above is for the model. The interface shows the user this
    # instead, in their language.
    note = {
        "kind": kind or "action",
        "status": action["status"],
        "name": action["args"].get("name") or label or "",
    }
    session.setdefault("messages", []).append(
        AIMessage(content=text, additional_kwargs={routes._NOTE_KEY: note})
    )
    routes._persist_session(session_id, session)


async def _rewrite_note(action: dict) -> None:
    """Write the chat up again, so its note says what became of the action.

    The note may have been written while the card still waited: without
    this it would keep saying the action was only proposed.
    """
    session_id = action.get("session_id")
    if not session_id:
        return
    from api import routes

    try:
        await routes._trigger_memory_extraction(session_id, routes._get_session(session_id))
    except Exception:  # noqa: BLE001 - the brain is never in the way of an action
        pass


@router.post("/{action_id}/confirm", response_model=ActionResponse)
async def confirm_action(action_id: str) -> ActionResponse:
    try:
        action = await actions.confirm(action_id)
    except KeyError:
        raise HTTPException(404, "No such action")
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    _note_in_session(action)
    await _rewrite_note(action)
    return _response(action)


@router.post("/{action_id}/cancel", response_model=ActionResponse)
async def cancel_action(action_id: str) -> ActionResponse:
    try:
        action = actions.cancel(action_id)
    except KeyError:
        raise HTTPException(404, "No such action")
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    _note_in_session(action)
    await _rewrite_note(action)
    return _response(action)
