"""Actions that wait for the user's say-so before they happen.

A service tool that changes something outside NOVA -- sends an email, creates
or deletes an event, opens an issue -- does not run when the model calls it.
The call is recorded as a *pending action* with its exact arguments, the model
is told that nothing has happened yet, and the UI shows a card the user
confirms or cancels. Confirming runs the stored call, not a fresh one from the
model, so what is executed is exactly what the user read.

The reason is prompt injection: the agent reads web pages, documents and
emails written by other people, and any of them can carry instructions. A
gate the model cannot pass on its own keeps those instructions from sending
anything in the user's name.

``NOVA_CONFIRM_ACTIONS=off`` turns the gate off.
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import json
import os
import re
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

import structlog

logger = structlog.stdlib.get_logger(__name__)

#: Verbs in a service tool's name that mean it changes something.
_ACTING_VERBS = re.compile(r"_(send|create|update|delete|append|comment)_|_(send|create|update|delete|append|comment)$")

#: How long an unanswered action stays confirmable.
_EXPIRY = timedelta(hours=24)

#: The chat session the current turn belongs to, and who started it:
#: "chat", "automation" or "a2a". Set by whoever starts a turn.
current_session: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "nova_current_session", default=None
)
current_origin: contextvars.ContextVar[str] = contextvars.ContextVar(
    "nova_current_origin", default="chat"
)

#: What the user wrote in the turn under way, attachments included, for the
#: tools that act on it (saving an attached file to memory).
current_message: contextvars.ContextVar[str] = contextvars.ContextVar(
    "nova_current_message", default=""
)

_PENDING_REPLY = (
    "ACTION_PENDING_CONFIRMATION: nothing has been done yet. The user now sees "
    "a card with exactly these details and a Confirm button. Tell them, in "
    "their own language and in one or two sentences, what will happen when "
    "they confirm. Do not call this tool again for the same action and do not "
    "say it is done."
)

_Fn = Callable[..., Awaitable[str]]
_registry: dict[str, _Fn] = {}
_lock = threading.Lock()


def gate_enabled() -> bool:
    return os.getenv("NOVA_CONFIRM_ACTIONS", "on").strip().lower() not in {"off", "0", "false", "no"}


def needs_confirmation(tool_name: str) -> bool:
    return bool(_ACTING_VERBS.search(tool_name))


def _store_path() -> Path:
    return Path(os.getenv("ACTIONS_PATH", "data/pending_actions.json"))


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _load() -> dict[str, dict]:
    path = _store_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("pending actions file unreadable, starting empty", path=str(path))
        return {}


def _save(actions: dict[str, dict]) -> None:
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(actions, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _expire(actions: dict[str, dict]) -> bool:
    """Mark stale pending actions expired; say whether anything changed."""
    cutoff = (_now() - _EXPIRY).isoformat()
    changed = False
    for action in actions.values():
        if action["status"] == "pending" and action["created_at"] < cutoff:
            action["status"] = "expired"
            changed = True
    return changed


def record(tool: str, args: dict[str, Any]) -> dict:
    """Store a pending action for the current turn and return it."""
    action = {
        "id": uuid.uuid4().hex[:12],
        "tool": tool,
        "args": args,
        "session_id": current_session.get(),
        "origin": current_origin.get(),
        "status": "pending",
        "created_at": _now().isoformat(),
        "resolved_at": None,
        "result": None,
    }
    with _lock:
        actions = _load()
        actions[action["id"]] = action
        _save(actions)
    logger.info("action awaiting confirmation", tool=tool, action_id=action["id"])
    return action


def list_actions(session_id: str | None = None, status: str | None = "pending") -> list[dict]:
    with _lock:
        actions = _load()
        if _expire(actions):
            _save(actions)
    items = [
        a for a in actions.values()
        if (session_id is None or a["session_id"] == session_id)
        and (status is None or a["status"] == status)
    ]
    return sorted(items, key=lambda a: a["created_at"])


def get_action(action_id: str) -> dict | None:
    with _lock:
        actions = _load()
        _expire(actions)
    return actions.get(action_id)


def _resolve(action_id: str, status: str, result: str | None) -> dict:
    with _lock:
        actions = _load()
        action = actions[action_id]
        action.update(status=status, result=result, resolved_at=_now().isoformat())
        _save(actions)
    return action


def _claim(action_id: str) -> dict:
    """Move a pending action to "running", so a double click runs it once."""
    with _lock:
        actions = _load()
        _expire(actions)
        action = actions.get(action_id)
        if action is None:
            raise KeyError(action_id)
        if action["status"] != "pending":
            raise ValueError(f"action is {action['status']}, not pending")
        action["status"] = "running"
        _save(actions)
    return action


async def confirm(action_id: str) -> dict:
    """Run a pending action with its stored arguments."""
    action = _claim(action_id)
    fn = _registry.get(action["tool"])
    if fn is None:
        # The cards that ask the user a question in the chat (connect an
        # account, create an automation) are confirmed here too.
        from agent import chat_tools

        fn = chat_tools.CONFIRMERS.get(action["tool"])
    if fn is None:
        return _resolve(action_id, "failed", f"The tool {action['tool']} is no longer available.")
    try:
        result = await fn(**action["args"])
    except Exception as exc:
        logger.exception("confirmed action failed", tool=action["tool"])
        return _resolve(action_id, "failed", f"{type(exc).__name__}: {exc}")
    logger.info("confirmed action executed", tool=action["tool"], action_id=action_id)
    return _resolve(action_id, "done", str(result))


def cancel(action_id: str) -> dict:
    with _lock:
        actions = _load()
        action = actions.get(action_id)
        if action is None:
            raise KeyError(action_id)
        if action["status"] != "pending":
            raise ValueError(f"action is {action['status']}, not pending")
    return _resolve(action_id, "cancelled", None)


def register(name: str, fn: _Fn) -> None:
    """Make ``fn`` what confirming a pending ``name`` action runs."""
    _registry[name] = fn


def defer(name: str, args: dict[str, Any]) -> str:
    """Record a pending ``name`` action and return what the model is told."""
    action = record(name, args)
    return f"{_PENDING_REPLY}\n[action id: {action['id']}]"


def gated(fn: _Fn) -> _Fn:
    """Wrap a service function so calling it records a pending action.

    The wrapper keeps ``fn``'s name, docstring and signature, so the tool the
    model sees is unchanged. ``fn`` itself is kept for :func:`confirm`.
    """
    if not (gate_enabled() and needs_confirmation(fn.__name__)):
        return fn
    _registry[fn.__name__] = fn
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> str:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return defer(fn.__name__, dict(bound.arguments))

    return wrapper
