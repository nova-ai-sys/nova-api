"""Tools that ask the user something through a card in the chat.

Two things NOVA should not decide alone while chatting:

- **connecting an account**: when the user asks for something in a service
  that is not connected, NOVA offers a card that signs them in there and then,
  instead of sending them off to a settings panel;
- **creating an automation**: NOVA shows what it understood -- what to do and
  when -- and creates nothing until the user confirms.

Both are *questions to the user*, recorded as pending actions (see
``agent.actions``) so the UI shows them as cards. They are not the safety gate
that ``NOVA_CONFIRM_ACTIONS`` switches off: with the gate off these still ask.

These tools belong to a conversation with a person. An automation running at
night or another agent calling NOVA has nobody to ask, so they are neither
offered nor answered there.
"""

from __future__ import annotations

from typing import Any

import structlog
from langchain_core.tools import tool

from agent import actions

logger = structlog.stdlib.get_logger(__name__)

#: Tool names, also the ``tool`` of the pending actions they record.
CONNECT = "connect_service"
AUTOMATION = "create_automation"
LIST_AUTOMATIONS = "list_automations"
CHAT_ONLY = frozenset({CONNECT, AUTOMATION, LIST_AUTOMATIONS})

#: What the UI should draw for an action; anything else is a plain confirmation.
KINDS = {CONNECT: "connect", AUTOMATION: "automation"}

_NOT_IN_CHAT = (
    "NOT_AVAILABLE_HERE: this can only be done while chatting with the user, "
    "because it needs their answer. Carry on without it."
)

_ALIASES = {
    "google": "google", "gmail": "google", "drive": "google", "google drive": "google",
    "google calendar": "google", "sheets": "google", "docs": "google",
    "microsoft": "microsoft", "outlook": "microsoft", "onedrive": "microsoft",
    "office": "microsoft", "office 365": "microsoft", "microsoft 365": "microsoft", "teams": "microsoft",
    "github": "github",
}


def in_chat() -> bool:
    """Whether the current turn is a person chatting (not an automation or A2A)."""
    return actions.current_origin.get() == "chat"


def _pending(tool_name: str, match: dict[str, Any]) -> dict | None:
    """A card already waiting in this chat for the same thing, if any."""
    session = actions.current_session.get()
    for action in actions.list_actions(session_id=session, status="pending"):
        if action["tool"] == tool_name and all(action["args"].get(k) == v for k, v in match.items()):
            return action
    return None


# ── Connecting an account ────────────────────────────────────────────


async def _connection_state(provider_id: str) -> tuple[str, str | None]:
    """``(sign_in, account)``: how to sign in, and who is signed in already."""
    from connections.context import get_current_user
    from connections.credentials import get_credentials, sign_in_method
    from connections.store import get_connection

    creds = await get_credentials(provider_id)
    conn = await get_connection(provider_id, get_current_user())
    account = None
    if conn and conn.access_token:
        account = conn.account_email or conn.account_name or "your account"
    return sign_in_method(provider_id, creds), account


@tool
async def connect_service(service: str) -> str:
    """Offer the user a card to connect one of their accounts, right in the chat.

    Call this when the user asks for something that needs a service marked
    NOT CONNECTED or NOT AVAILABLE (their email, calendar, files,
    repositories). A card exists only if this tool says so: never mention a
    card without calling it.

    Args:
        service: "google", "microsoft" or "github".
    """
    from connections.providers import PROVIDERS

    if not in_chat():
        return _NOT_IN_CHAT
    provider_id = _ALIASES.get(service.strip().lower())
    if provider_id is None or provider_id not in PROVIDERS:
        return (
            f"UNKNOWN_SERVICE: '{service}' is not a service NOVA can connect. "
            f"The choices are google, microsoft and github."
        )
    label = PROVIDERS[provider_id].label
    sign_in, account = await _connection_state(provider_id)
    if account:
        return f"ALREADY_CONNECTED: {label} is connected as {account}. Use its tools directly."
    action = _pending(CONNECT, {"provider": provider_id}) or actions.record(
        CONNECT, {"provider": provider_id, "label": label, "sign_in": sign_in}
    )
    if sign_in == "setup_required":
        # Nothing to sign in with yet: the card takes them to the one-time
        # setup instead of offering a button that could not work.
        return (
            f"SETUP_CARD_SHOWN: {label} cannot be signed into from the chat yet, "
            f"because this NOVA needs a one-time setup for {label} first. The "
            f"user now sees a card that takes them to the Connections page to "
            f"do it. Tell them that in one or two sentences, in their own "
            f"language. Nothing is connected and what they asked for has not "
            f"been done. Do not call any other tool now.\n"
            f"[action id: {action['id']}]"
        )
    return (
        f"CONNECT_CARD_SHOWN: the user now sees a card with a button to sign in "
        f"with {label}. Nothing is connected yet and what they asked for has not "
        f"been done. Tell them so in one sentence, in their own language: once "
        f"they have signed in, you can carry on. Do not call any other tool now.\n"
        f"[action id: {action['id']}]"
    )


async def _confirm_connection(provider: str, label: str = "", sign_in: str = "") -> str:
    """Runs when the card reports the sign-in is done: check, do not trust."""
    _, account = await _connection_state(provider)
    if not account:
        raise RuntimeError(f"{label or provider} is still not connected")
    try:
        from agent.graph import reload_service_tools

        await reload_service_tools()
    except Exception:  # the connection stands; the tools load on the next reload
        logger.warning("could not reload service tools after connecting", exc_info=True)
    return f"Connected as {account}. The {label or provider} tools are available now."


# ── Automations ──────────────────────────────────────────────────────


@tool
async def create_automation(task: str, when: str) -> str:
    """Propose an automation: something NOVA does by itself on a schedule.

    Call this when the user asks for something to happen later or regularly
    ("every Monday at 8 summarise my inbox", "remind me tomorrow at 10 to call
    Ana"). Nothing is created by this call: the user sees a card with what you
    understood and confirms or cancels it there.

    Args:
        task: What NOVA should do each time, in the user's own words and
            language, without the schedule ("summarise my inbox"). Keep a
            reminder a reminder: "remind me to call Ana", not "call Ana".
        when: The schedule exactly as the user said it ("every Monday at 8",
            "mañana a las 10", "cada día laborable a las 9").
    """
    from scheduler.interpret import InterpretError, interpret
    from scheduler.phrases import make_name
    from scheduler.schedule import ScheduleError, local_timezone_name

    if not in_chat():
        return _NOT_IN_CHAT
    task = " ".join((task or "").split())
    when = " ".join((when or "").split())
    if not task:
        return "MISSING_TASK: ask the user what NOVA should do each time."
    zone = local_timezone_name()
    try:
        # The schedule is read from ``when`` alone; if the model left it empty
        # or put everything in ``task``, the whole sentence is tried.
        understood = await interpret(when or task, zone)
    except (InterpretError, ScheduleError) as first:
        try:
            understood = await interpret(f"{when} {task}".strip(), zone)
        except (InterpretError, ScheduleError):
            return (
                f"NOT_UNDERSTOOD: {first} Ask the user, in their own language, "
                f"when it should run. Nothing was created and no card was shown."
            )
    args = {
        "name": make_name(task) or task[:60],
        "prompt": task,
        "schedule": understood["schedule"],
        "human": understood["human"],
        "timezone": zone,
    }
    action = _pending(AUTOMATION, {"prompt": task, "schedule": args["schedule"]}) or actions.record(
        AUTOMATION, args
    )
    return (
        f"AUTOMATION_CARD_SHOWN: nothing has been created yet. The user now sees "
        f"a card that says NOVA will \"{task}\" — {understood['human']} — with "
        f"Create and Cancel buttons. Tell them in one sentence, in their own "
        f"language, what you understood and that they can confirm it on the "
        f"card. Do not say it is created and do not call this tool again.\n"
        f"[action id: {action['id']}]"
    )


async def _confirm_automation(
    name: str, prompt: str, schedule: dict[str, Any], human: str = "", timezone: str | None = None
) -> str:
    """Runs when the user presses Create: make exactly what the card showed."""
    from scheduler import get_scheduler
    from scheduler.schedule import Schedule

    manager = get_scheduler()
    created = await manager.create_task(
        name=name, prompt=prompt, schedule=Schedule(**schedule), timezone=timezone
    )
    described = manager.describe_task(created)
    upcoming = described.get("next_run")
    return f"Created: {name} — {human or described.get('human', '')}" + (
        f", next run {upcoming}" if upcoming else ""
    )


@tool
async def list_automations() -> str:
    """List the automations the user has: what each does, when, and if it is on."""
    from scheduler import get_scheduler

    if not in_chat():
        return _NOT_IN_CHAT
    manager = get_scheduler()
    tasks = await manager.store.list_tasks()
    if not tasks:
        return "The user has no automations."
    lines = []
    for item in tasks:
        described = manager.describe_task(item)
        state = "on" if item.enabled else "off"
        upcoming = described.get("next_run")
        lines.append(
            f"- {item.name} ({state}): {item.prompt} — {described.get('human') or 'custom schedule'}"
            + (f"; next run {upcoming}" if upcoming else "")
        )
    return "\n".join(lines)


#: Confirming a card runs these, with the arguments the card showed.
CONFIRMERS = {CONNECT: _confirm_connection, AUTOMATION: _confirm_automation}

TOOLS = [connect_service, create_automation, list_automations]
