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
* ``action_id`` -- for confirmed actions, the id in the actions store;
* ``link`` -- the web link of what the action made or changed, when its
  result had one (read before the result is cut short).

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


#: A web link in a tool result: the Markdown link service tools write, or a
#: provider's own field when a result is raw JSON.
_MD_LINK = re.compile(r"\[[^\]\n]*\]\((https?://[^)\s]+)\)")
_JSON_LINK = re.compile(r'"(?:htmlLink|webViewLink|webLink|webUrl|html_url)"\s*:\s*"(https?://[^"\s]+)"')


def find_link(result: str) -> str:
    """The first web link in a tool result, or ``""``."""
    match = _MD_LINK.search(result or "") or _JSON_LINK.search(result or "")
    return match.group(1) if match else ""


def _entry(tool: str, args: Any, result: str, status: str, action_id: str | None = None) -> dict:
    return {
        "tool": tool or "unknown",
        "args": args if isinstance(args, dict) else {},
        "kind": "action" if _acting(tool) else "lookup",
        "status": status,
        "result": "" if status == "pending" else result[:_MAX_RESULT],
        "action_id": action_id,
        "link": "" if status == "pending" else find_link(result),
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
                "link": find_link(str(action.get("result") or "")) or entry.get("link", ""),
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
        "in": "in {service}",
        "via": "via {service}",
        "days": ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"),
        "months": ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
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
        "in": "en {service}",
        "via": "por {service}",
        "days": ("lun", "mar", "mié", "jue", "vie", "sáb", "dom"),
        "months": ("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"),
    },
}

#: The service an action happened in, named as the chat's tool activity
#: names it (``nova-frontend/src/lib/toolActivity.ts``: ``PROVIDERS``,
#: ``OBJECTS`` and the ``tool.svc.*`` strings). Keep the two in step.
_PROVIDERS = {
    "google": ("Google", {"event": "Google Calendar", "email": "Gmail", "file": "Google Drive",
                          "document": "Google Docs", "spreadsheet": "Google Sheets",
                          "rows": "Google Sheets"}),
    "gmail": ("Gmail", {}),
    "microsoft": ("Microsoft", {"event": "Outlook Calendar", "email": "Outlook", "file": "OneDrive",
                                "document": "OneDrive", "spreadsheet": "OneDrive"}),
    "outlook": ("Outlook", {"event": "Outlook Calendar"}),
    "onedrive": ("OneDrive", {}),
    "github": ("GitHub", {}),
}
_OBJECTS = {
    **dict.fromkeys(("event", "events", "calendar", "meeting", "meetings"), "event"),
    **dict.fromkeys(("email", "emails", "mail", "mails", "inbox"), "email"),
    **dict.fromkeys(("file", "files", "drive", "folder", "folders"), "file"),
    **dict.fromkeys(("document", "documents", "doc", "docs"), "document"),
    **dict.fromkeys(("spreadsheet", "spreadsheets", "sheet", "sheets"), "spreadsheet"),
    **dict.fromkeys(("rows", "row"), "rows"),
}
#: The one name that is translated in the app's Spanish strings.
_SERVICE_ES = {"Outlook Calendar": "Calendario de Outlook"}
_NOT_A_SERVICE = {"mcp", "tool", "tools", "nova", "agent", "the", "my", "all", "user", "unknown", "web"}


def service_name(tool: str, lang: str = "en") -> str:
    """``google_create_calendar_event`` -> ``Google Calendar``; ``""`` for NOVA's own tools."""
    rest, external = tool, ""
    parts = [p for p in tool.split("__") if p]
    if len(parts) > 1:
        # An MCP server's tool: ``server__tool``.
        server = [w for w in re.split(r"[^a-z0-9]+", " ".join(parts[:-1]).lower())
                  if w and w not in _NOT_A_SERVICE]
        rest = parts[-1]
        if len(server) == 1 and server[0] in _PROVIDERS:
            rest = f"{server[0]}_{rest}"
        elif server:
            external = " ".join(w.capitalize() for w in server)
    words = [w for w in re.split(r"[^a-z0-9]+", rest.lower()) if w]
    if words and words[0] in _PROVIDERS:
        base, by = _PROVIDERS[words[0]]
        kinds = [_OBJECTS[w] for w in words if w in _OBJECTS]
        name = (by.get(kinds[-1]) if kinds else None) or base
        return _SERVICE_ES.get(name, name) if lang == "es" else name
    return external


def _user_tz():
    """The user's time zone: the machine's, as the service tools use it."""
    from nova_mcp.servers._common import user_timezone

    return user_timezone()


def _human_when(value: str, args: dict, words: dict) -> str:
    """``2026-12-17T21:45`` -> ``Thu 17 Dec 2026, 21:45`` in the user's zone.

    A time without an offset is taken as the user's local time (or the zone
    the call named), which is how the model writes them. Anything that is not
    a date is kept as written.
    """
    from datetime import date, datetime
    from zoneinfo import ZoneInfo

    text = value.strip()
    zone = _user_tz()
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            moment, with_time = datetime.combine(date.fromisoformat(text), datetime.min.time()), False
        else:
            moment = datetime.fromisoformat(re.sub(r"(\.\d{6})\d+", r"\1", text.replace("Z", "+00:00")))
            with_time = True
            if moment.tzinfo is None:
                named = str(args.get("timezone") or args.get("time_zone") or args.get("timeZone") or "")
                try:
                    moment = moment.replace(tzinfo=ZoneInfo(named) if named else zone)
                except Exception:  # noqa: BLE001 - an unknown zone name
                    moment = moment.replace(tzinfo=zone)
            moment = moment.astimezone(zone)
    except (ValueError, TypeError):
        return text
    day = f"{words['days'][moment.weekday()]} {moment.day} {words['months'][moment.month - 1]} {moment.year}"
    return f"{day}, {moment:%H:%M}" if with_time else day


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
    """One past-tense line for an action entry, as a person would write it.

    ``Created «Cine» in Google Calendar on Thu 17 Dec 2026, 21:45``: the
    service instead of the tool's id, the date in the user's language and
    time zone, and the title as a link when the result had one.
    """
    words = _WORDS.get(lang, _WORDS["en"])
    match = _VERB.search(entry["tool"])
    verb = match.group(1) if match else ""
    label = _first(entry["args"], _LABEL_KEYS)
    link = entry.get("link") or find_link(entry.get("result") or "")
    if label and link:
        what = "[" + label.replace("[", "(").replace("]", ")") + "](" + link.replace(")", "%29") + ")"
    elif label:
        what = f"«{label}»"
    else:
        what = ""
    service = service_name(entry["tool"], lang)
    if service:
        what = f"{what} " + words["via" if verb == "send" else "in"].format(service=service)
    elif not what:
        what = entry["tool"]
    if link and not label:
        what += f" ({link})"
    what = what.strip()
    when = _first(entry["args"], _WHEN_KEYS)
    if when:
        what += " " + words["on"].format(when=_human_when(when, entry["args"], words))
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
