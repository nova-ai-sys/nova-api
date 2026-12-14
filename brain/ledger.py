"""What NOVA actually did in a conversation, from its tool log.

The write-up of a chat used to read only the words: "I'll add it to your
calendar" became "the event will be added", whether or not the call was ever
made, confirmed or cancelled. The ledger is the record of what happened
instead, built from the tool calls in the session and the outcome of each
action that waited for the user's confirmation (``agent.actions``).

An entry is a plain dict:

* ``tool`` -- the tool's name;
* ``args`` -- its arguments (empty when only the name is known);
* ``kind`` -- ``"action"`` (changes something outside NOVA) or ``"lookup"``;
* ``status`` -- ``done``, ``failed``, ``pending``, ``running``, ``cancelled``
  or ``expired``;
* ``result`` -- a short excerpt of what the tool returned;
* ``action_id`` -- for confirmed actions, the id in the actions store.

Entries are collected when a turn ends and *resolved* when the note is
written: an action the user confirmed in between is recorded as done.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

#: The text a gated tool returns instead of running (``agent.actions``).
PENDING_MARKER = "ACTION_PENDING_CONFIRMATION"
_ACTION_ID = re.compile(r"\[action id: ([0-9a-f]+)\]")
#: The key ``api.routes`` stamps an orchestrated turn's plan and results under.
_RUN_KEY = "nova_run"

_MAX_ENTRIES = 30
_MAX_RESULT = 300
_MAX_ARG = 120

#: Tool results that say the call did not do its job.
_FAILED = re.compile(
    r"^\s*(error|failed|failure|exception|NOT_EXECUTED|TOOL_DOES_NOT_EXIST)\b",
    re.IGNORECASE,
)


def _acting(tool: str) -> bool:
    from agent.actions import needs_confirmation

    if needs_confirmation(tool):
        return True
    try:
        from agent.chat_tools import KINDS
    except Exception:  # noqa: BLE001 - optional
        return False
    return tool in KINDS


def _text(content: Any) -> str:
    from agent.messages import content_to_text

    return " ".join(content_to_text(content).split())


def _outcome(result: str, error: bool = False) -> str:
    if result.startswith(PENDING_MARKER):
        return "pending"
    if error or _FAILED.search(result):
        return "failed"
    return "done"


def _entry(tool: str, args: Any, result: str, status: str, action_id: str | None = None) -> dict:
    return {
        "tool": tool or "unknown",
        "args": args if isinstance(args, dict) else {},
        "kind": "action" if _acting(tool) else "lookup",
        "status": status,
        "result": "" if status == "pending" else result[:_MAX_RESULT],
        "action_id": action_id,
    }


def from_messages(messages: Iterable[Any]) -> list[dict]:
    """The tool calls a session's messages record, each with its outcome.

    Reads both shapes a turn leaves behind: the single agent's tool-call
    messages and their ``ToolMessage`` replies, and an orchestrated turn's
    tasks (stamped on its answer), whose workers list the tools they ran.
    """
    from langchain_core.messages import AIMessage, ToolMessage

    calls: dict[str, tuple[str, dict]] = {}
    entries: list[dict] = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            for call in getattr(msg, "tool_calls", None) or []:
                calls[str(call.get("id") or "")] = (str(call.get("name") or ""), call.get("args") or {})
            run = (msg.additional_kwargs or {}).get(_RUN_KEY)
            if isinstance(run, dict):
                for task in run.get("results") or []:
                    if not isinstance(task, dict):
                        continue
                    for tool in task.get("tools") or []:
                        if not isinstance(tool, dict):
                            continue
                        result = " ".join(str(tool.get("result") or "").split())
                        entries.append(_entry(str(tool.get("name") or ""), {}, result, _outcome(result)))
        elif isinstance(msg, ToolMessage):
            name, args = calls.get(str(getattr(msg, "tool_call_id", "") or ""), ("", {}))
            name = getattr(msg, "name", None) or name
            result = _text(msg.content)
            status = _outcome(result, getattr(msg, "status", None) == "error")
            match = _ACTION_ID.search(result)
            entries.append(_entry(name, args, result, status, match.group(1) if match else None))
    return entries[-_MAX_ENTRIES:]


def resolve(entries: list[dict], session_id: str | None) -> list[dict]:
    """``entries`` with every confirmable action's current outcome.

    The actions store is the authority on those: a card the user confirmed
    after the turn ended is done, one they dismissed is cancelled. Actions
    the store holds for the session that the messages do not show (an
    orchestrated worker's call, whose id was cut from its short result) are
    added; a pending call in the messages with no record left is dropped,
    since nothing can be said about it.
    """
    stored: list[dict] = []
    if session_id:
        try:
            from agent.actions import list_actions

            stored = list_actions(session_id=session_id, status=None)
        except Exception:  # noqa: BLE001 - the ledger is best effort
            stored = []
    by_id = {a["id"]: a for a in stored}
    used: set[str] = set()
    out: list[dict] = []
    for entry in entries:
        action = by_id.get(entry.get("action_id") or "")
        if entry["status"] == "pending" and action is None:
            # An orchestrated call: its id was cut off. The first unclaimed
            # stored action of the same tool is the one.
            action = next(
                (a for a in stored if a["tool"] == entry["tool"] and a["id"] not in used), None
            )
            if action is None:
                continue
        if action is not None:
            used.add(action["id"])
            entry = {
                **entry,
                "args": action.get("args") or entry["args"],
                "kind": "action",
                "status": action["status"],
                "result": " ".join(str(action.get("result") or "").split())[:_MAX_RESULT],
                "action_id": action["id"],
            }
        out.append(entry)
    for action in stored:
        if action["id"] not in used:
            out.append(_entry(action["tool"], action.get("args"), " ".join(
                str(action.get("result") or "").split()), action["status"], action["id"]))
            out[-1]["kind"] = "action"
    return out[-_MAX_ENTRIES:]


_STATUS_TEXT = {
    "done": "DONE: it was executed and succeeded",
    "failed": "FAILED: it was attempted and did not succeed, so nothing changed",
    "pending": "NOT DONE: waiting for the user's confirmation; nothing has happened yet",
    "running": "IN PROGRESS: confirmed by the user, the result is not known yet",
    "cancelled": "NOT DONE: the user cancelled it; nothing was done",
    "expired": "NOT DONE: the user never confirmed it; nothing was done",
}


def _args(args: dict) -> str:
    parts = []
    for key, value in list(args.items())[:8]:
        if value in (None, "", [], {}):
            continue
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        parts.append(f"{key}={' '.join(str(text).split())[:_MAX_ARG]!r}")
    return ", ".join(parts)


def render(entries: list[dict]) -> str:
    """The ledger as text for the writer's prompt."""
    actions = [e for e in entries if e["kind"] == "action"]
    lookups = [e for e in entries if e["kind"] == "lookup"]
    lines: list[str] = []
    if actions:
        lines.append("Actions (things that change something outside NOVA):")
        for e in actions:
            line = f"- {e['tool']}({_args(e['args'])}) -> {_STATUS_TEXT.get(e['status'], e['status'])}"
            if e["result"] and e["status"] in ("done", "failed"):
                line += f". Result: {e['result']}"
            lines.append(line)
    else:
        lines.append("Actions: none. NOVA did not create, send, change or delete anything.")
    if lookups:
        lines.append("Lookups (tools that only read; their results are verified information):")
        for e in lookups:
            line = f"- {e['tool']}({_args(e['args'])})"
            line += f" -> {e['result']}" if e["status"] == "done" else " -> failed"
            lines.append(line)
    else:
        lines.append("Lookups: none. Nothing was looked up with a tool or on the web.")
    return "\n".join(lines)


# ── The "Actions" section of a conversation note ─────────────────────
#
# Written from the ledger, not by the model, so it can only say what
# happened. Worded in the user's language (English or Spanish).

_VERB = re.compile(r"(?:^|_)(send|create|update|delete|append|comment)(?:_|$)")
_LABEL_KEYS = ("summary", "title", "name", "subject", "label", "provider", "query")
_WHEN_KEYS = ("start", "start_time", "start_datetime", "when", "date", "due", "schedule")
_TARGET_KEYS = ("to", "recipient", "recipients", "repo", "calendar_id")

_WORDS = {
    "en": {
        "verbs": {"send": "Sent", "create": "Created", "update": "Updated", "delete": "Deleted",
                  "append": "Added to", "comment": "Commented on", "": "Ran"},
        "proposed": {"send": "send", "create": "create", "update": "update", "delete": "delete",
                     "append": "add to", "comment": "comment on", "": "run"},
        "done": "{verb} {what}",
        "failed": "Tried to {proposed} {what}; it failed, nothing changed",
        "cancelled": "Proposed to {proposed} {what}; the user cancelled it, it was not done",
        "expired": "Proposed to {proposed} {what}; it was never confirmed, it was not done",
        "pending": "Proposed to {proposed} {what}; waiting for the user's confirmation, not done yet",
        "running": "Started to {proposed} {what} after the user confirmed it",
        "on": "on {when}",
        "to": "to {target}",
    },
    "es": {
        "verbs": {"send": "Envió", "create": "Creó", "update": "Actualizó", "delete": "Eliminó",
                  "append": "Añadió a", "comment": "Comentó en", "": "Ejecutó"},
        "proposed": {"send": "enviar", "create": "crear", "update": "actualizar", "delete": "eliminar",
                     "append": "añadir a", "comment": "comentar en", "": "ejecutar"},
        "done": "{verb} {what}",
        "failed": "Intentó {proposed} {what}; falló y no cambió nada",
        "cancelled": "Propuso {proposed} {what}; el usuario lo canceló y no se hizo",
        "expired": "Propuso {proposed} {what}; no se confirmó y no se llegó a hacer",
        "pending": "Propuso {proposed} {what}; espera la confirmación del usuario, aún no se ha hecho",
        "running": "Empezó a {proposed} {what} tras la confirmación del usuario",
        "on": "el {when}",
        "to": "a {target}",
    },
}

_SPANISH = re.compile(
    r"(?i)\b(que|qué|de|el|la|los|las|por|para|con|una?|mi|mis|hoy|mañana|está|cómo|"
    r"puedes|quiero|añade|crea|calendario|gracias|hola|evento|correo)\b|[ñáéíóú¿¡]"
)
_ENGLISH = re.compile(
    r"(?i)\b(the|and|what|is|are|my|me|please|can|you|today|tomorrow|add|create|"
    r"calendar|thanks|hello|event|email|with|for)\b"
)


def language(messages: Iterable[dict]) -> str:
    """``"es"`` or ``"en"``: the language the user writes in, by a word count."""
    text = " ".join(m.get("content", "") for m in messages if m.get("role") == "user")
    return "es" if len(_SPANISH.findall(text)) > len(_ENGLISH.findall(text)) else "en"


def _first(args: dict, keys: tuple[str, ...]) -> str:
    for key in keys:
        value = args.get(key)
        if isinstance(value, dict):
            value = value.get("dateTime") or value.get("date") or ""
        if isinstance(value, list):
            value = ", ".join(str(v) for v in value[:3])
        if value not in (None, ""):
            return " ".join(str(value).split())[:_MAX_ARG]
    return ""


def describe(entry: dict, lang: str = "en") -> str:
    """One past-tense line for an action entry."""
    words = _WORDS.get(lang, _WORDS["en"])
    match = _VERB.search(entry["tool"])
    verb = match.group(1) if match else ""
    label = _first(entry["args"], _LABEL_KEYS)
    what = f"«{label}»" if label else ""
    what = f"{what} ({entry['tool']})".strip()
    when = _first(entry["args"], _WHEN_KEYS)
    if when:
        what += " " + words["on"].format(when=when)
    target = _first(entry["args"], _TARGET_KEYS)
    if target and verb == "send":
        what += " " + words["to"].format(target=target)
    template = words.get(entry["status"], words["pending"])
    return template.format(verb=words["verbs"][verb], proposed=words["proposed"][verb], what=what)


def action_lines(entries: list[dict], lang: str = "en") -> list[str]:
    """The note's record of the actions, one line each, oldest first."""
    seen: set[str] = set()
    lines = []
    for entry in entries:
        if entry["kind"] != "action":
            continue
        line = describe(entry, lang)
        if line not in seen:
            seen.add(line)
            lines.append(line)
    return lines
