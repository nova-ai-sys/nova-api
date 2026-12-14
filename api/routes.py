"""NOVA REST API routes."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict

import httpx
import structlog
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent import actions, routing
from agent.messages import (
    REASONING_KEY,
    THINK_CLOSE,
    THINK_OPEN,
    answer_text,
    content_to_text,
    last_ai_text,
    message_reasoning,
)
from agent.orchestrator import get_orchestrator_graph
from agent.llm import get_settings, list_ollama_models, reinitialize_llm
from api.github_roadmap import RoadmapError, fetch_roadmap, get_roadmap_config
from api.schemas import (
    A2ATaskState,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    HistoryResponse,
    OllamaCatalogModel,
    OllamaCatalogResponse,
    OllamaModel,
    OllamaModelsResponse,
    OllamaPullRequest,
    OllamaStartResponse,
    OllamaStatusResponse,
    ProviderModel,
    ProviderTestRequest,
    ProviderTestResponse,
    RoadmapResponse,
    ScheduledTaskCreate,
    ScheduledTaskListResponse,
    ScheduledTaskResponse,
    ScheduledTaskUpdate,
    SessionListResponse,
    SessionSummary,
    SettingsResponse,
    SettingsUpdate,
    SystemMetricsResponse,
    TaskExecutionListResponse,
    TaskExecutionResponse,
    TitleRequest,
    TitleResponse,
    ToolInfo,
)

logger = structlog.stdlib.get_logger(__name__)

router = APIRouter(prefix="/api/v1")

# ── Session persistence helpers ─────────────────────────────────────

# ``NOVA_SESSIONS_DIR`` moves the stored chats, so a second instance (a test
# run, a demo) never writes into the chats of the one in daily use.
_SESSIONS_DIR = Path(
    os.getenv("NOVA_SESSIONS_DIR")
    or Path(__file__).resolve().parent.parent / "data" / "sessions"
)


#: Key under which NOVA stores per-message stats in ``additional_kwargs``.
#: LangChain round-trips that dict untouched, so it survives graph execution.
_STATS_KEY = "nova_stats"

#: Key under which the orchestrated run that produced a message is stamped onto
#: it. The session state only ever holds the *latest* turn's plan, so without
#: this every earlier reply loses its diagram the moment the page is reloaded.
_RUN_KEY = "nova_run"

#: Key under which a message written by NOVA itself, not by the model, says what
#: it records (the outcome of a card: kind, status and the thing's name). The
#: text of such a message is worded for the model; the interface reads this
#: instead and says it to the user in their own language.
_NOTE_KEY = "nova_note"


def _answered_by() -> dict:
    """Which model answered this turn and, if it was routed, why."""
    from agent.llm import active_model_name

    route = routing.current_route.get()
    if route is not None:
        return {"model": route.model, "route_reason": route.reason}
    return {"model": active_model_name()}


def _previous_turn_orchestrated(history: list) -> bool:
    """Whether the last reply in ``history`` came from several agents."""
    for msg in reversed(history):
        if isinstance(msg, AIMessage) and _content_to_text(msg.content):
            return bool(((msg.additional_kwargs or {}).get(_RUN_KEY) or {}).get("plan"))
    return False


async def _route_turn(message: str, history: list) -> routing.TurnRoute | None:
    """Choose the light or the heavy model for a chat turn; ``None`` if routing is off.

    Called after ``_enter_project``, which says whether the chat is in a project.
    """
    from agent import llm as llm_mod
    from brain.service import current_project

    if not llm_mod.routing_active():
        return None
    route, reason = routing.choose_model(
        message,
        in_project=bool(current_project.get()),
        history_len=len(history),
        previous_orchestrated=_previous_turn_orchestrated(history),
    )
    heavy = llm_mod.heavy_model_name()
    light = await llm_mod.resolved_light_model() if route == "light" else ""
    if route == "light" and not light:
        route, reason = "heavy", "no_light_model"
    turn = routing.TurnRoute(route, reason, light if route == "light" else heavy, heavy)
    logger.info("turn routed", route=turn.route, reason=turn.reason, model=turn.model)
    return turn


async def _learn_models(route: routing.TurnRoute | None) -> None:
    """Find out, once per model, whether the models this turn may use think.

    ``/api/show`` loads nothing. Done before the turn so ``get_llm`` asks a
    thinking model for the right ``think`` and the stream knows whether the
    start of a reply may be reasoning (see ``_TokenStreamHandler``).
    """
    from agent import llm as llm_mod

    names = [route.model, route.heavy_model] if route is not None else [llm_mod.active_model_name()]
    try:
        await llm_mod.learn_model_traits(*names)
    except Exception:
        logger.warning("could not read the models' capabilities", exc_info=True)


def _heavy_route(reason: str) -> routing.TurnRoute | None:
    """The heavy model, recorded with ``reason`` (routines, A2A); ``None`` if routing is off."""
    from agent import llm as llm_mod

    if not llm_mod.routing_active():
        return None
    heavy = llm_mod.heavy_model_name()
    return routing.TurnRoute("heavy", reason, heavy, heavy)


def _last_reasoning(messages: list) -> str:
    """The reasoning behind the last reply with text in ``messages``."""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return ""
        if isinstance(msg, AIMessage) and answer_text(msg.content):
            return message_reasoning(msg)
    return ""


def _stamp_last_ai_message(
    state: Dict[str, Any], elapsed: float | None, reasoning_seconds: float | None = None
) -> None:
    """Attach this turn's stats and orchestration run to its final message.

    The state only remembers the *latest* turn's ``token_usage``, ``plan`` and
    ``results``; unless they are stamped onto the message itself before
    persisting, Σ, the response time and the whole agent diagram vanish from
    every earlier message as soon as a session is reloaded from disk.
    """
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            # This turn wrote no answer (stopped or failed before any text):
            # the reply above the question belongs to an earlier turn and
            # keeps its own figures.
            return
        if isinstance(msg, AIMessage) and _content_to_text(msg.content):
            stats: dict = {}
            if state.get("token_usage"):
                stats["token_usage"] = state["token_usage"]
            if elapsed is not None:
                stats["elapsed_seconds"] = elapsed
            if reasoning_seconds is not None and message_reasoning(msg):
                stats["reasoning_seconds"] = reasoning_seconds
            stats.update(_answered_by())
            if stats:
                msg.additional_kwargs[_STATS_KEY] = stats

            if state.get("plan"):
                msg.additional_kwargs[_RUN_KEY] = {
                    "run_id": state.get("run_id", ""),
                    "plan": _serialise_task_like(state.get("plan") or []),
                    "results": _serialise_task_like(state.get("results") or []),
                }
            return


# Kept under its old name: tests and evals import it from here.
_content_to_text = content_to_text


def _serialize_message(msg) -> dict | None:
    """Convert a LangChain message to a JSON-serializable dict."""
    if isinstance(msg, HumanMessage):
        return {"type": "human", "content": msg.content}
    if isinstance(msg, AIMessage):
        data: dict = {"type": "ai", "content": msg.content}
        if getattr(msg, "tool_calls", None):
            data["tool_calls"] = msg.tool_calls
        stats = (msg.additional_kwargs or {}).get(_STATS_KEY)
        if stats:
            data["stats"] = stats
        run = (msg.additional_kwargs or {}).get(_RUN_KEY)
        if run:
            data["run"] = run
        note = (msg.additional_kwargs or {}).get(_NOTE_KEY)
        if note:
            data["note"] = note
        reasoning = (msg.additional_kwargs or {}).get(REASONING_KEY)
        if reasoning:
            data["reasoning"] = reasoning
        return data
    if isinstance(msg, ToolMessage):
        return {
            "type": "tool",
            "content": msg.content,
            "name": getattr(msg, "name", ""),
            "tool_call_id": getattr(msg, "tool_call_id", ""),
        }
    if isinstance(msg, SystemMessage):
        return {"type": "system", "content": msg.content}
    return None


def _deserialize_message(data: dict):
    """Reconstruct a LangChain message from a serialized dict."""
    t = data.get("type")
    if t == "human":
        return HumanMessage(content=data["content"])
    if t == "ai":
        msg = AIMessage(content=data["content"])
        if "tool_calls" in data:
            msg.tool_calls = data["tool_calls"]
        if data.get("stats"):
            msg.additional_kwargs[_STATS_KEY] = data["stats"]
        if data.get("run"):
            msg.additional_kwargs[_RUN_KEY] = data["run"]
        if data.get("note"):
            msg.additional_kwargs[_NOTE_KEY] = data["note"]
        if data.get("reasoning"):
            msg.additional_kwargs[REASONING_KEY] = data["reasoning"]
        return msg
    if t == "tool":
        return ToolMessage(
            content=data["content"],
            name=data.get("name", ""),
            tool_call_id=data.get("tool_call_id", ""),
        )
    if t == "system":
        return SystemMessage(content=data["content"])
    return None


def _build_task_states(plan: list, results: list) -> list:
    """Merge a plan with its execution results into ``A2ATaskState`` entries.

    ``plan`` and ``results`` come from ``OrchestratorState``, which may hold
    either ``Task`` model instances (fresh from a run) or plain dicts (loaded
    back from a persisted session).
    """
    def as_dict(item: Any) -> dict:
        return item.model_dump(mode="json") if hasattr(item, "model_dump") else dict(item)

    outcomes = {}
    for item in results:
        data = as_dict(item)
        if data.get("id"):
            outcomes[data["id"]] = data

    states = []
    for item in plan:
        data = as_dict(item)
        outcome = outcomes.get(data.get("id"), {})
        artifact = outcome.get("artifact")
        states.append(A2ATaskState(
            id=data.get("id", ""),
            skill=data.get("skill", ""),
            goal=data.get("goal", ""),
            depends_on=data.get("depends_on", []),
            agent=outcome.get("assigned_to") or data.get("agent"),
            state=outcome.get("state", "pending"),
            artifact=artifact.get("text") if isinstance(artifact, dict) else artifact,
            error=outcome.get("error"),
            elapsed_seconds=outcome.get("elapsed_seconds"),
            tools=[
                ToolInfo(name=call.get("name", "unknown"), result=call.get("result", ""))
                for call in outcome.get("tools", [])
                if isinstance(call, dict)
            ],
            token_usage=outcome.get("token_usage"),
            budget_note=outcome.get("budget_note"),
        ))
    return states


def _serialise_task_like(value: Any) -> Any:
    """Convert LangGraph task instances into JSON-safe data."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_serialise_task_like(item) for item in value]
    if isinstance(value, dict):
        return {key: _serialise_task_like(item) for key, item in value.items()}
    return value


#: What a session id may look like: UUIDs from the UI, "a2a:<id>" from peers.
#: No dots or slashes, so an id can never name a file outside _SESSIONS_DIR.
SESSION_ID_PATTERN = r"^[A-Za-z0-9_:-]{1,160}$"
_SESSION_ID_RE = re.compile(SESSION_ID_PATTERN)


def _session_path(session_id: str) -> Path:
    """The session's file, or ValueError for an id that could escape the folder."""
    if not _SESSION_ID_RE.fullmatch(session_id or ""):
        raise ValueError(f"invalid session id: {session_id!r}")
    path = (_SESSIONS_DIR / f"{session_id}.json").resolve()
    if path.parent != _SESSIONS_DIR.resolve():
        raise ValueError(f"invalid session id: {session_id!r}")
    return path


def _persist_session(session_id: str, session: Dict[str, Any]) -> None:
    """Save a session to a JSON file on disk."""
    try:
        _SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        path = _session_path(session_id)

        # Preserve the original created_at across updates.
        created_at = time.time()
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
                created_at = float(existing.get("created_at", created_at))
            except Exception:
                pass

        msgs = [_serialize_message(m) for m in session.get("messages", [])]
        ignore_keys = {"active_task", "response_buffer", "is_generating"}
        payload = {
            "messages": [m for m in msgs if m is not None],
            # Not saved: memory is rebuilt from the memory store every turn,
            # and a copy here kept deleted facts alive in old chats.
            "memory_context": "",
            "tool_results": session.get("tool_results", []),
            "iteration_count": session.get("iteration_count", 0),
            "total_tokens": session.get("total_tokens", 0),
            "token_usage": session.get("token_usage"),
            "created_at": created_at,
            "updated_at": time.time(),
        }
        for key in ("plan", "results"):
            if key in session and session.get(key):
                payload[f"orchestrator_{key}"] = _serialise_task_like(session[key])
        payload = {k: v for k, v in payload.items() if k not in ignore_keys}
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except Exception:
        logger.exception("Failed to persist session %s", session_id)


def _derive_session_title(messages: list[dict]) -> str:
    """Derive a display title from the first user message of a session."""
    for m in messages:
        if m.get("type") == "human":
            content = _own_words(_content_to_text(m.get("content"))).strip().replace("\n", " ")
            if not content:
                continue
            return content[:50] + "…" if len(content) > 50 else content
    return "New chat"


def _own_words(message: str) -> str:
    """What the user typed, without the text of the files attached to it.

    A message with nothing typed is named after its files.
    """
    from brain.tools import attachments

    files = attachments(message)
    if not files:
        return message
    _, mark, typed = message.rpartition("\n\n[Message]\n")
    return typed if mark and typed.strip() else ", ".join(files)


def _list_sessions_from_disk() -> list[dict]:
    """Scan the sessions directory and return summaries, newest first."""
    sessions: list[dict] = []
    if not _SESSIONS_DIR.exists():
        return sessions

    for path in _SESSIONS_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            msgs = data.get("messages", [])
            # Count only messages the user actually sees (human + non-empty AI).
            visible = [
                m for m in msgs
                if m.get("type") in ("human", "ai") and _content_to_text(m.get("content"))
            ]
            if not visible:
                continue
            mtime = path.stat().st_mtime
            sessions.append({
                "session_id": path.stem,
                "title": _derive_session_title(msgs),
                "message_count": len(visible),
                "created_at": float(data.get("created_at", mtime)),
                "updated_at": float(data.get("updated_at", mtime)),
            })
        except Exception:
            logger.exception("Failed to read session file %s", path)

    sessions.sort(key=lambda s: s["updated_at"], reverse=True)
    return sessions


def _load_session_from_disk(session_id: str) -> Dict[str, Any] | None:
    """Load a session from its JSON file, or return None."""
    path = _session_path(session_id)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        messages = [_deserialize_message(m) for m in data.get("messages", [])]
        result = {
            "messages": [m for m in messages if m is not None],
            "memory_context": "",
            "tool_results": data.get("tool_results", []),
            "iteration_count": data.get("iteration_count", 0),
            "total_tokens": data.get("total_tokens", 0),
            "token_usage": data.get("token_usage"),
            "plan": data.get("orchestrator_plan", []),
            "results": data.get("orchestrator_results", []),
            "active_task": None,
            "response_buffer": None,
            "is_generating": False,
        }
        return result
    except Exception:
        logger.exception("Failed to load session %s from disk", session_id)
        return None


def _delete_session_from_disk(session_id: str) -> None:
    """Remove the persisted JSON file for a session."""
    path = _session_path(session_id)
    try:
        path.unlink(missing_ok=True)
    except Exception:
        logger.exception("Failed to delete session file %s", session_id)


# ── In-memory session store ─────────────────────────────────────────
# Each session stores the LangGraph agent state plus streaming metadata.
# Sessions are also persisted to data/sessions/*.json on every update.

_sessions: Dict[str, Dict[str, Any]] = {}

# Sentinel object placed into the response_buffer to signal stream end.
#: Fire-and-forget tasks (memory extraction). asyncio holds only weak
#: references to tasks, so one nobody references can be collected mid-run.
_background_tasks: set[asyncio.Task] = set()


def _spawn(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


_STREAM_END = object()


def _rewind(messages: list, edit_from: int | None) -> list:
    """The history up to, not including, the user's message number *edit_from*.

    Editing a message replaces it: the old wording and the answers that
    followed must not stay in the conversation. ``None``, or a position the
    chat does not have, leaves the history whole.
    """
    if edit_from is None:
        return messages
    seen = 0
    for index, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            if seen == edit_from:
                return messages[:index]
            seen += 1
    return messages


def _sanitize_history(messages: list) -> list:
    """Drop tool calls that never got a result.

    A turn can end between the model requesting a tool and the tool replying —
    the user pressed stop, or the process restarted. The leftover assistant
    message then advertises a call with no matching ``ToolMessage``, which most
    chat APIs either reject or answer incoherently, so the conversation appears
    to have lost its memory.

    Assistant messages that also carry text keep it; ones that were nothing but
    a dangling call are removed entirely.
    """
    answered = {
        msg.tool_call_id
        for msg in messages
        if isinstance(msg, ToolMessage) and getattr(msg, "tool_call_id", None)
    }

    cleaned: list = []
    for msg in messages:
        calls = getattr(msg, "tool_calls", None) if isinstance(msg, AIMessage) else None
        if not calls:
            cleaned.append(msg)
            continue

        if all(call.get("id") in answered for call in calls):
            cleaned.append(msg)
            continue

        text = _content_to_text(msg.content)
        if text:
            cleaned.append(AIMessage(content=text))
        logger.info("dropped %d unanswered tool call(s) from history", len(calls))

    return cleaned


def _refuse_if_generating(session: Dict[str, Any]) -> None:
    """409 while a turn is still running on this session.

    Two turns started from the same history (a double submit, a second tab)
    each finish with their own copy, and the last to finish overwrote the
    other's turn.
    """
    task = session.get("active_task")
    if session.get("is_generating") and task is not None and not task.done():
        raise HTTPException(
            status_code=409,
            detail="NOVA is still answering in this chat. Wait for it, or stop it first.",
        )


def _get_session(session_id: str) -> Dict[str, Any]:
    """Return the agent state for a session, creating it if needed.

    Tries in-memory cache first, then falls back to disk, and finally
    creates a brand-new empty session.
    """
    if not _SESSION_ID_RE.fullmatch(session_id or ""):
        raise HTTPException(status_code=400, detail="Invalid session id")
    if session_id not in _sessions:
        loaded = _load_session_from_disk(session_id)
        if loaded is not None:
            _sessions[session_id] = loaded
        else:
            _sessions[session_id] = {
                "messages": [],
                "memory_context": "",
                "tool_results": [],
                "iteration_count": 0,
                "total_tokens": 0,
                "token_usage": None,
                "plan": [],
                "results": [],
                "active_task": None,
                "response_buffer": None,
                "is_generating": False,
            }
    return _sessions[session_id]


def _extract_response(state: Dict[str, Any]) -> ChatResponse:
    """Extract a ChatResponse from the agent state."""
    messages = state.get("messages", [])

    # Find last AIMessage with content
    response_text = ""
    tools_used: list[ToolInfo] = []

    for msg in messages:
        if isinstance(msg, ToolMessage):
            tools_used.append(
                ToolInfo(name=msg.name or "unknown", result=_content_to_text(msg.content)[:200])
            )
        if isinstance(msg, AIMessage):
            text = answer_text(msg.content)
            if text:
                response_text = text

    return ChatResponse(
        response=response_text,
        tools_used=tools_used,
        token_usage=state.get("token_usage"),
        total_tokens=state.get("total_tokens", 0),
        iteration_count=state.get("iteration_count", 0),
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Send a message to the NOVA agent and get a response."""
    actions.current_session.set(request.session_id)
    actions.current_origin.set("chat")
    actions.current_message.set(request.message)
    await _enter_project(request.session_id, request.project_id)
    try:
        session = _get_session(request.session_id)
        _refuse_if_generating(session)
        state = dict(session)
        route = await _route_turn(request.message, state.get("messages", []))
        routing.current_route.set(route)
        await _learn_models(route)
        started = time.monotonic()
        updated_state = await get_orchestrator_graph().ainvoke(
            {
                **state,
                "messages": _sanitize_history(state.get("messages", [])) + [HumanMessage(content=request.message)],
            }
        )
        _stamp_last_ai_message(updated_state, round(time.monotonic() - started, 1))
        _sessions[request.session_id] = updated_state
        _persist_session(request.session_id, updated_state)

        # Fire-and-forget memory extraction
        _spawn(
            _trigger_memory_extraction(request.session_id, updated_state)
        )

        return _extract_response(updated_state)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Chat endpoint error")
        raise HTTPException(status_code=500, detail=str(e))


def _readable_provider_error(exc: Exception) -> str:
    """Turn a provider SDK exception into something the user can act on.

    An expired API key surfaced as a raw ``Error code: 401 - {'type': 'error',
    …}`` dump, which says nothing about what to do and looks like a bug in
    NOVA rather than a setting the user can fix in two clicks.
    """
    from agent.llm import get_settings

    text = str(exc)
    provider = str(get_settings().get("provider", "the provider")).title()

    if "401" in text or "authentication_error" in text or "invalid_api_key" in text:
        return (
            f"{provider} rejected the API key. Open settings and enter a valid "
            f"key, or switch the provider back to Ollama to run locally."
        )
    if "429" in text or "rate_limit" in text:
        return f"{provider} is rate-limiting this key. Wait a moment and try again."
    if "insufficient_quota" in text or "credit balance" in text.lower():
        return f"This {provider} key has no credit left. Top it up or switch provider in settings."
    if "404" in text and "model" in text.lower():
        return (
            f"{provider} does not recognise the selected model. Pick another one "
            "in settings."
        )
    return text


async def run_turn_for_a2a(session_id: str, message: str) -> str:
    """Run one full turn on behalf of a remote agent, and return the text.

    The same orchestrator the chat endpoint uses, with the same session
    persistence — a peer holding a multi-turn conversation gets the memory a
    human user would. It bypasses the HTTP chat schema rather than calling that
    endpoint, because what A2A needs back is the answer, not NOVA's own
    UI-shaped response envelope.
    """
    actions.current_session.set(session_id)
    actions.current_origin.set("a2a")
    routing.current_route.set(_heavy_route("a2a"))
    await _learn_models(routing.current_route.get())
    state = dict(_get_session(session_id))
    started = time.monotonic()
    updated_state = await get_orchestrator_graph().ainvoke(
        {
            **state,
            "messages": _sanitize_history(state.get("messages", []))
            + [HumanMessage(content=message)],
        }
    )
    _stamp_last_ai_message(updated_state, round(time.monotonic() - started, 1))
    _sessions[session_id] = updated_state
    _persist_session(session_id, updated_state)

    return last_ai_text(updated_state.get("messages", [])) or "FAILED: NOVA produced no answer."


@router.get("/chat/history", response_model=SessionListResponse)
async def list_sessions() -> SessionListResponse:
    """List all persisted chat sessions (from disk), newest first.

    This is the source of truth for which conversations exist, so the sidebar
    can show past chats even on a fresh browser (localStorage only enriches
    titles and folders).
    """
    summaries = _list_sessions_from_disk()
    try:
        from brain import projects

        by_session = await projects.session_project_ids()
    except Exception:
        by_session = {}
    return SessionListResponse(
        sessions=[
            SessionSummary(**s, project_id=by_session.get(s["session_id"])) for s in summaries
        ]
    )


@router.get("/chat/history/{session_id}", response_model=HistoryResponse)
async def get_history(session_id: str) -> HistoryResponse:
    """Retrieve the conversation history for a session."""
    state = _get_session(session_id)
    messages: list[ChatMessage] = []

    # Tools run *before* the assistant text that reports on them, so they are
    # buffered and attached to that message — the UI shows tool chips inline and
    # drops standalone tool rows.
    pending_tools: list[ToolInfo] = []

    for msg in state.get("messages", []):
        if isinstance(msg, HumanMessage):
            messages.append(ChatMessage(role="user", content=_content_to_text(msg.content)))
        elif isinstance(msg, AIMessage):
            # Split here too: a session saved before reasoning was taken out
            # of replies still has it in the text.
            content = answer_text(msg.content)
            if not content:
                # Pure tool-call / reasoning turn: nothing for the user to read.
                continue
            stats = (msg.additional_kwargs or {}).get(_STATS_KEY, {})
            run = (msg.additional_kwargs or {}).get(_RUN_KEY) or {}
            messages.append(ChatMessage(
                role="assistant",
                content=content,
                tools_used=pending_tools,
                token_usage=stats.get("token_usage"),
                elapsed_seconds=stats.get("elapsed_seconds"),
                # Every orchestrated reply carries its own run, so scrolling
                # back shows each turn's diagram rather than only the last.
                plan=_build_task_states(run.get("plan") or [], run.get("results") or []),
                run_id=run.get("run_id") or None,
                note=(msg.additional_kwargs or {}).get(_NOTE_KEY),
                model=stats.get("model"),
                route_reason=stats.get("route_reason"),
                reasoning=message_reasoning(msg) or None,
                reasoning_seconds=stats.get("reasoning_seconds"),
            ))
            pending_tools = []
        elif isinstance(msg, ToolMessage):
            text = _content_to_text(msg.content)[:200]
            info = ToolInfo(name=msg.name or "unknown", result=text)
            pending_tools.append(info)
            messages.append(ChatMessage(role="tool", content=text, tools_used=[info]))

    # Sessions written before runs were stamped per message have their plan
    # only in the session state. Attaching it to the last reply keeps those
    # conversations showing their diagram instead of losing it on upgrade.
    last_assistant = next(
        (m for m in reversed(messages) if m.role == "assistant"), None
    )
    if last_assistant is not None and not last_assistant.plan and state.get("plan"):
        last_assistant.plan = _build_task_states(
            state.get("plan") or [], state.get("results") or []
        )

    return HistoryResponse(
        session_id=session_id,
        messages=messages,
        total_tokens=state.get("total_tokens", 0),
        iteration_count=state.get("iteration_count", 0),
        is_generating=bool(state.get("is_generating", False)),
    )


@router.delete("/chat/history/{session_id}")
async def clear_history(session_id: str, forget: bool = Query(False)) -> dict:
    """Delete a chat. With ``forget``, also what the brain learnt from it.

    The interface asks every time: deleting a chat does not have to mean
    forgetting what was said in it.
    """
    if session_id in _sessions:
        del _sessions[session_id]
    _delete_session_from_disk(session_id)
    forgotten = 0
    try:
        from brain import projects, writer

        await projects.set_session_project(session_id, None)
        if forget:
            forgotten = await writer.forget_conversation(session_id)
    except Exception:
        logger.exception("Could not update the brain for deleted session %s", session_id)
    return {"status": "cleared", "session_id": session_id, "forgotten_notes": forgotten}


# ── Streaming endpoint ──────────────────────────────────────────────

def _sse(data: dict) -> str:
    """Format a dict as an SSE data line."""
    return f"data: {json.dumps(data)}\n\n"


def _block_text(token: Any) -> str:
    """The text of a streamed token that arrived as content blocks. Not stripped:
    the spaces between words travel at the edges of tokens."""
    if not isinstance(token, list):
        return ""
    return "".join(
        b if isinstance(b, str) else b.get("text", "")
        for b in token
        if isinstance(b, str) or (isinstance(b, dict) and b.get("type", "text") == "text")
    )


def _held_back(text: str, tag: str) -> int:
    """Length of the longest end of ``text`` that could be the start of ``tag``."""
    for size in range(min(len(text), len(tag) - 1), 0, -1):
        if tag.startswith(text[-size:]):
            return size
    return 0


class _StreamedCall:
    """What one model call streamed so far, split into reasoning and answer.

    ``state`` moves ``start`` → ``reasoning`` → ``answer`` (or straight to
    ``answer``). ``maybe`` is set for a model that may be reasoning in plain
    text (case c in ``agent.messages``): its text counts as reasoning until a
    ``</think>`` arrives, and if none ever does it was the answer after all.
    """

    def __init__(self, maybe: bool = False) -> None:
        self.maybe = maybe
        self.state = "start"
        self.pending = ""
        self.reasoning = ""
        self.answer = ""
        #: The reasoning came only from the text, unannounced (no ``<think>``).
        self.unannounced = False
        self.closed = False


class _TokenStreamHandler(AsyncCallbackHandler):
    """LangChain callback that pushes each LLM token into an asyncio.Queue.

    ``ChatOllama._agenerate`` internally streams from Ollama and calls
    ``run_manager.on_llm_new_token`` for every chunk — even when the
    graph node uses ``ainvoke``.  This handler intercepts those calls and
    feeds them into the SSE buffer so the frontend receives tokens in
    real-time.

    Reasoning never travels as a ``token``. It is sent as ``reasoning`` events:
    the separate ``reasoning_content`` of a chunk, text inside ``<think>``, and
    -- for a model whose template forces thinking and that was not asked to
    think (``think`` not true) -- all text until ``</think>``. A model that can
    think but was asked not to and whose template honours it is taken to be
    answering from its first character; if a ``</think>`` still turns up
    later, everything before it moves to the reasoning and a ``reset`` event
    tells the client the corrected answer and reasoning.
    """

    def __init__(self, buffer: asyncio.Queue) -> None:
        self.buffer = buffer
        # Kept so a cancelled generation can still be persisted as a partial
        # assistant message instead of vanishing from the history.
        self._calls: dict[Any, _StreamedCall] = {}
        self._reasoning_started: float | None = None
        self._reasoning_ended: float | None = None

    # ── Which calls may be reasoning in plain text ──

    async def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: Any = None, **kwargs: Any) -> None:
        from agent.llm import model_traits

        params = kwargs.get("invocation_params") or {}
        traits = model_traits(str(params.get("model") or ""))
        maybe = bool(traits and traits.forces_thinking and params.get("reasoning") is not True)
        self._calls[run_id] = _StreamedCall(maybe=maybe)

    async def on_llm_end(self, response: Any, *, run_id: Any = None, **kwargs: Any) -> None:
        call = self._calls.get(run_id)
        if call is not None:
            await self._close(call)

    # ── Tokens ──

    async def on_llm_new_token(self, token: Any, **kwargs: Any) -> None:
        call = self._calls.setdefault(kwargs.get("run_id"), _StreamedCall())
        chunk = kwargs.get("chunk")
        message = getattr(chunk, "message", None)
        separate = ((getattr(message, "additional_kwargs", None) or {}).get("reasoning_content")) or ""
        if separate:
            await self._reason(call, separate)
        # Gemini sends a token as a list of content blocks, not a string.
        token = token if isinstance(token, str) else _block_text(token)
        if token:
            await self._feed(call, token)

    async def _feed(self, call: _StreamedCall, token: str) -> None:
        text = call.pending + token
        call.pending = ""
        while text:
            if call.state == "start":
                head = text.lstrip()
                if not head or (len(head) < len(THINK_OPEN) and THINK_OPEN.startswith(head)):
                    call.pending = text  # could still become <think>
                    return
                if head.startswith(THINK_OPEN):
                    call.state, text = "reasoning", head[len(THINK_OPEN):]
                elif call.maybe:
                    call.state, call.unannounced = "reasoning", True
                else:
                    call.state = "answer"
                continue
            close = text.find(THINK_CLOSE)
            if call.state == "reasoning":
                if close == -1:
                    keep = _held_back(text, THINK_CLOSE)
                    await self._reason(call, text[: len(text) - keep])
                    call.pending = text[len(text) - keep:]
                    return
                await self._reason(call, text[:close])
                call.state, call.unannounced = "answer", False
                text = text[close + len(THINK_CLOSE):]
                continue
            # answer
            if close != -1:
                # A leaked closing tag after text already shown as the answer:
                # that text was reasoning.
                call.reasoning += call.answer + text[:close]
                call.answer = ""
                await self.buffer.put({"type": "reset", "content": "", "reasoning": self.reasoning_text})
                text = text[close + len(THINK_CLOSE):]
                continue
            keep = _held_back(text, THINK_CLOSE)
            await self._answer(call, text[: len(text) - keep])
            call.pending = text[len(text) - keep:]
            return

    async def _reason(self, call: _StreamedCall, text: str) -> None:
        if not text:
            return
        now = time.monotonic()
        if self._reasoning_started is None:
            self._reasoning_started = now
        self._reasoning_ended = now
        call.reasoning += text
        await self.buffer.put({"type": "reasoning", "content": text})

    async def _answer(self, call: _StreamedCall, text: str) -> None:
        if not call.answer:
            text = text.lstrip()  # the blank line after </think>
        if text:
            call.answer += text
            await self.buffer.put({"type": "token", "content": text})

    async def _close(self, call: _StreamedCall) -> None:
        """The call ended: settle whatever was still undecided."""
        if call.closed:
            return
        call.closed = True
        pending, call.pending = call.pending, ""
        if call.state == "reasoning" and call.unannounced:
            # No </think> ever came: what looked like reasoning was the answer.
            text = (call.reasoning + pending).strip()
            call.reasoning, call.answer = "", text
            await self.buffer.put({"type": "reset", "content": text, "reasoning": self.reasoning_text})
        elif call.state == "reasoning":
            await self._reason(call, pending)  # a <think> that never closed
        elif pending.strip():
            await self._answer(call, pending)

    async def settle(self) -> None:
        """Settle every call (a cancelled turn never sees ``on_llm_end``)."""
        for call in list(self._calls.values()):
            await self._close(call)

    @property
    def partial_text(self) -> str:
        """The answer streamed so far this turn."""
        return "".join(call.answer for call in self._calls.values())

    @property
    def reasoning_text(self) -> str:
        """The reasoning streamed so far this turn."""
        return "\n\n".join(c.reasoning.strip() for c in self._calls.values() if c.reasoning.strip())

    @property
    def reasoning_seconds(self) -> float | None:
        """How long the model reasoned, when it did."""
        if self._reasoning_started is None or not self.reasoning_text:
            return None
        end = self._reasoning_ended or self._reasoning_started
        return round(max(end - self._reasoning_started, 0.0), 1)


async def _run_langgraph_task(
    session_id: str,
    input_state: Dict[str, Any],
    buffer: asyncio.Queue,
    route: routing.TurnRoute | None = None,
) -> None:
    """Background task: run LangGraph and push SSE events into *buffer*.

    Token streaming is achieved via a ``_TokenStreamHandler`` callback
    that intercepts ``on_llm_new_token`` events from the chat model.
    The graph is executed with ``astream`` (default ``stream_mode="values"``)
    which yields the full state after each node — used to detect tool
    events and capture the final state.

    Always persists final_state to ``_sessions`` on completion,
    regardless of whether the SSE client is still connected.
    """
    # This task runs in its own copy of the context, so the session set here
    # is what any service tool called during the turn records against.
    actions.current_session.set(session_id)
    actions.current_origin.set("chat")
    # The model this turn runs on; read by ``get_llm`` in every node.
    routing.current_route.set(route)
    last = (input_state.get("messages") or [None])[-1]
    actions.current_message.set(content_to_text(last.content) if isinstance(last, HumanMessage) else "")
    tools_used: list[dict] = []
    final_state: Dict[str, Any] | None = None
    cancelled = False
    # Track how many messages we've already seen so we only process new ones
    seen_message_count = len(input_state.get("messages", []))
    start_time = time.monotonic()

    await buffer.put({"type": "status", "message": "Processing"})

    # Callback handler that streams LLM tokens into the buffer in real-time
    token_handler = _TokenStreamHandler(buffer)

    try:
        graph = get_orchestrator_graph()
        async for state in graph.astream(
            input_state,
            # No top-level `callbacks` here: LangChain propagates that entry
            # to every nested LLM call in this run via an ambient contextvar,
            # which would stream the planner's raw structured-output JSON and
            # each worker's answer straight into the chat. The token handler
            # travels through `configurable` instead, so only the node that
            # produces the user-facing reply (aggregator or fallback) can opt
            # back into streaming — see `orchestrator._llm_streaming_config`.
            config={"configurable": {"event_sink": buffer, "token_handler": token_handler}},
            stream_mode="values",
        ):
            final_state = state

            # Detect new tool-related messages for tool_start / tool_end.
            # The orchestrator emits task/tool lifecycle events through its event
            # sink, so the legacy message scan is only for the fallback single-agent
            # path and avoids duplicate chips during orchestration.
            if state.get("plan"):
                continue

            msgs = state.get("messages", [])
            new_msgs = msgs[seen_message_count:]
            seen_message_count = len(msgs)

            for msg in new_msgs:
                if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        await buffer.put({
                            "type": "tool_start",
                            "name": tc.get("name", "unknown"),
                        })
                elif isinstance(msg, ToolMessage):
                    result = content_to_text(msg.content)[:200]
                    name = msg.name or "unknown"
                    tools_used.append({"name": name, "result": result})
                    await buffer.put({
                        "type": "tool_end",
                        "name": name,
                        "result": result,
                    })

    except asyncio.CancelledError:
        # The user pressed stop. Swallowing the cancellation here is
        # deliberate: the ``finally`` block below still has to persist
        # whatever was generated and close the SSE stream cleanly.
        logger.info("generation cancelled by user for session %s", session_id)
        cancelled = True
        await token_handler.settle()
        partial = token_handler.partial_text
        if partial:
            # Keep the text the user already saw as a real message, so a
            # reload of the chat shows the same thing the screen did.
            target = final_state if final_state is not None else input_state
            reasoning = token_handler.reasoning_text
            target["messages"] = list(target.get("messages", [])) + [
                AIMessage(
                    content=partial,
                    additional_kwargs={REASONING_KEY: reasoning} if reasoning else {},
                )
            ]
            final_state = target
        await buffer.put({"type": "cancelled"})

    except httpx.TimeoutException:
        logger.warning("LLM request timed out for session %s", session_id)
        await buffer.put({
            "type": "error",
            "message": "Response timed out. The model may be loading. Please try again.",
        })
    except httpx.ConnectError:
        logger.warning("Cannot connect to Ollama for session %s", session_id)
        await buffer.put({
            "type": "error",
            "message": "Cannot connect to the language model service. Please ensure it is running.",
        })
    except Exception as exc:
        logger.exception("Streaming error in background task")
        await buffer.put({"type": "error", "message": _readable_provider_error(exc)})
    finally:
        elapsed = round(time.monotonic() - start_time, 1)

        # Always persist final state (in-memory + disk)
        if final_state:
            _stamp_last_ai_message(final_state, elapsed, token_handler.reasoning_seconds)
            _sessions[session_id] = {
                **final_state,
                "active_task": None,
                "response_buffer": None,
                "is_generating": False,
            }
            _persist_session(session_id, _sessions[session_id])

            # Fire-and-forget memory extraction. Skipped on cancellation:
            # a half-finished turn is not worth summarising.
            if not cancelled:
                _spawn(
                    _trigger_memory_extraction(session_id, final_state)
                )
        else:
            session = _sessions.get(session_id)
            if session:
                session["active_task"] = None
                session["response_buffer"] = None
                session["is_generating"] = False

        # Extract final response text as fallback.
        #
        # On cancellation this must be *only* what was streamed this turn:
        # scanning the history for the last AI message would surface the
        # previous turn's answer, which the UI would then show as the reply to
        # the message that was just cancelled.
        response_text = ""
        reasoning_text = ""
        if cancelled:
            response_text = token_handler.partial_text
            reasoning_text = token_handler.reasoning_text
        elif final_state:
            response_text = last_ai_text(final_state.get("messages", []))
            reasoning_text = _last_reasoning(final_state.get("messages", [])) or token_handler.reasoning_text

        await buffer.put(
            {
                "type": "done",
                "cancelled": cancelled,
                "response": response_text,
                "reasoning": reasoning_text,
                "reasoning_seconds": token_handler.reasoning_seconds if reasoning_text else None,
                "tools_used": tools_used,
                "token_usage": (final_state or {}).get("token_usage"),
                "total_tokens": (final_state or {}).get("total_tokens", 0),
                "iteration_count": (final_state or {}).get("iteration_count", 0),
                "elapsed_seconds": elapsed,
                **_answered_by(),
            }
        )
        await buffer.put(_STREAM_END)


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Stream the agent response token-by-token via SSE.

    The LangGraph execution runs in a background asyncio task that writes
    events to an ``asyncio.Queue``.  The SSE generator reads from that queue.
    If the client disconnects, the background task continues to completion
    and persists the final state (T005).
    """
    session = _get_session(request.session_id)
    _refuse_if_generating(session)
    # Set before the background task is created: it copies this context.
    await _enter_project(request.session_id, request.project_id)

    input_state = dict(session)
    # Strip streaming metadata from the state passed to LangGraph
    input_state.pop("active_task", None)
    input_state.pop("response_buffer", None)
    input_state.pop("is_generating", None)

    history = _rewind(session.get("messages", []), request.edit_from)
    input_state["messages"] = _sanitize_history(history) + [
        HumanMessage(content=request.message)
    ]
    input_state["plan"] = session.get("plan", [])
    input_state["results"] = session.get("results", [])
    route = await _route_turn(request.message, history)
    await _learn_models(route)

    # Create the response buffer and background task
    buffer: asyncio.Queue = asyncio.Queue()
    task = asyncio.create_task(
        _run_langgraph_task(request.session_id, input_state, buffer, route)
    )

    # Store references in the session so other endpoints can inspect state
    session["active_task"] = task
    session["response_buffer"] = buffer
    session["is_generating"] = True

    async def event_generator():
        try:
            while True:
                event = await buffer.get()
                if event is _STREAM_END:
                    break
                yield _sse(event)
        except asyncio.CancelledError:
            # Client disconnected — the background task keeps running
            pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.post("/chat/stop/{session_id}")
async def stop_generation(session_id: str) -> dict:
    """Cancel the in-flight generation for a session.

    Closing the SSE connection alone does not stop anything — the background
    task is deliberately detached so a dropped connection does not lose the
    answer. Stopping therefore has to cancel that task explicitly.

    Whatever was streamed before the stop is kept as a partial assistant
    message, so the history matches what the user saw on screen.
    """
    session = _sessions.get(session_id)
    task = session.get("active_task") if session else None

    if task is None or task.done():
        return {"session_id": session_id, "stopped": False}

    task.cancel()
    return {"session_id": session_id, "stopped": True}


# ── Title generation ─────────────────────────────────────────────

@router.post("/chat/title", response_model=TitleResponse)
async def generate_title(request: TitleRequest) -> TitleResponse:
    """Generate a short chat title from the first user message."""
    from agent import llm as llm_mod

    message = _own_words(request.message).strip() or request.message
    fallback = message[:50] + ("…" if len(message) > 50 else "")

    # With routing on, the title is the opening words, with no model call.
    # On the light model a title prompt would replace the chat's prompt in
    # Ollama's cache (one per model) and the next turn would re-read all the
    # instructions and tool schemas; on the heavy one it would load a second
    # large model next to the light one just to name the chat.
    if llm_mod.routing_active():
        return TitleResponse(title=fallback)
    await _learn_models(None)
    model = llm_mod.get_llm()

    if not model:
        return TitleResponse(title=fallback)

    try:
        response = await model.ainvoke([
            HumanMessage(
                content=(
                    "Generate a very short title (max 6 words) for a chat that "
                    f'starts with: "{message[:300]}". '
                    "Reply with ONLY the title, no quotes, no punctuation at the end."
                )
            )
        ])
        title = answer_text(response.content).strip().strip('"\'')[:60]
        return TitleResponse(title=title or fallback)
    except Exception:
        logger.exception("Title generation failed")
        return TitleResponse(title=fallback)


# ── Settings endpoints ──────────────────────────────────────────────

@router.get("/settings", response_model=SettingsResponse)
async def get_settings_endpoint() -> SettingsResponse:
    """Return current LLM settings."""
    return await _settings_response()


async def _settings_response() -> SettingsResponse:
    """The settings, with the light model's default resolved (qwen3:4b if installed)."""
    from agent.llm import resolved_light_model

    settings = get_settings()
    if settings["provider"] == "ollama" and not settings["light_model"]:
        settings["light_model"] = await resolved_light_model()
    return SettingsResponse(**settings)


@router.put("/settings", response_model=SettingsResponse)
async def update_settings(body: SettingsUpdate) -> SettingsResponse:
    """Update LLM settings, reinitialize the model, and persist to .env."""
    ok = reinitialize_llm(
        provider=body.provider,
        model_name=body.model_name,
        temperature=body.temperature,
        ollama_base_url=body.ollama_base_url,
        openai_api_key=body.openai_api_key,
        anthropic_api_key=body.anthropic_api_key,
        gemini_api_key=body.gemini_api_key,
        routing_enabled=body.routing_enabled,
        light_model=body.light_model,
        heavy_model=body.heavy_model,
    )
    if not ok:
        raise HTTPException(
            status_code=400,
            detail="Failed to apply settings (check the API key / that Ollama is running)",
        )
    return await _settings_response()


# ── Ollama model listing ────────────────────────────────────────────

@router.get("/ollama/models", response_model=OllamaModelsResponse)
async def get_ollama_models() -> OllamaModelsResponse:
    """List locally available Ollama models with tier classification."""
    try:
        models_raw = await list_ollama_models()
        models = [OllamaModel(**m) for m in models_raw]
        return OllamaModelsResponse(models=models)
    except Exception as e:
        logger.warning("failed to list Ollama models", error=str(e))
        raise HTTPException(status_code=503, detail="Cannot connect to Ollama")


@router.get("/ollama/status", response_model=OllamaStatusResponse)
async def get_ollama_status() -> OllamaStatusResponse:
    """Real-time check of whether the local Ollama server is running."""
    from agent.ollama_service import ollama_status

    return OllamaStatusResponse(**await ollama_status())


@router.post("/ollama/start", response_model=OllamaStartResponse)
async def post_ollama_start() -> OllamaStartResponse:
    """Best-effort start of the local Ollama server."""
    from agent.ollama_service import start_ollama

    return OllamaStartResponse(**await start_ollama())


@router.get("/ollama/catalog", response_model=OllamaCatalogResponse)
async def get_ollama_catalog() -> OllamaCatalogResponse:
    """List known Ollama models with size/provider and download status."""
    from agent.ollama_service import build_catalog

    catalog = await build_catalog()
    return OllamaCatalogResponse(models=[OllamaCatalogModel(**m) for m in catalog])


@router.post("/ollama/pull")
async def post_ollama_pull(body: OllamaPullRequest) -> StreamingResponse:
    """Download an Ollama model, streaming progress as SSE."""
    from agent.ollama_service import stream_pull

    return StreamingResponse(
        stream_pull(body.model),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/providers/test", response_model=ProviderTestResponse)
async def post_provider_test(body: ProviderTestRequest) -> ProviderTestResponse:
    """Validate an OpenAI/Anthropic/Gemini API key and list available chat models."""
    from agent.ollama_service import list_provider_models

    result = await list_provider_models(body.provider, body.api_key)
    return ProviderTestResponse(
        valid=result["valid"],
        models=[ProviderModel(**m) for m in result["models"]],
        error=result.get("error"),
    )


# ── Host resource metrics ──────────────────────────────────────────

@router.get("/system/metrics", response_model=SystemMetricsResponse)
async def get_system_metrics() -> SystemMetricsResponse:
    """Report CPU / RAM / GPU usage of the machine running the API.

    Polled every couple of seconds by the monitor panel, so it never blocks:
    counters are read differentially and the GPU probe is cached. A host with
    no readable counters answers ``available=false`` rather than an error, so
    the panel can explain itself instead of showing a broken chart.
    """
    from api.system_metrics import collect_metrics

    return SystemMetricsResponse(**await collect_metrics())


# ── Memory extraction helper ───────────────────────────────────────

async def _trigger_memory_extraction(session_id: str, state: Dict[str, Any]) -> None:
    """Hand the conversation to the brain, which writes it up once it goes quiet.

    Called after every completed turn; the brain waits for a pause, so a long
    exchange costs one write-up rather than one per message.
    """
    try:
        from brain import ledger, projects, writer

        msg_dicts = [
            {
                "role": "user" if isinstance(m, HumanMessage) else "assistant",
                "content": content_to_text(m.content),
            }
            for m in state.get("messages", [])
            if isinstance(m, (HumanMessage, AIMessage)) and content_to_text(m.content)
        ]
        if len(msg_dicts) < writer.MIN_MESSAGES:
            return
        project = await projects.session_project(session_id)
        # What NOVA did, from the tool calls, so the write-up records what
        # happened rather than what the replies said would happen.
        done = ledger.from_messages(state.get("messages", []))
        writer.schedule(session_id, msg_dicts, project.slug if project else None, ledger=done)
    except Exception:
        logger.exception("Memory extraction failed for session %s", session_id)


async def _enter_project(session_id: str, project_id: str | None) -> None:
    """Bind the chat to its project for this request (recall and tools read it)."""
    from brain import projects
    from brain.service import current_project

    try:
        if project_id:
            await projects.set_session_project(session_id, project_id)
        project = await projects.session_project(session_id)
    except projects.ProjectNotFound:
        raise HTTPException(status_code=404, detail="Project not found") from None
    current_project.set(project.slug if project else None)


# ── Scheduler API routes ───────────────────────────────────────────
#
# The user never writes cron. A task's "when" is a plain ``schedule`` chosen in
# the picker, taken from a template, or read out of a sentence by
# ``/scheduler/parse``; the old trigger fields still work for existing clients.
# ``lang`` (en/es) only chooses the wording of ``human`` and failure reasons.

from api.schemas import (  # noqa: E402  (kept with the section that uses them)
    ScheduleParseRequest,
    ScheduleParseResponse,
    ScheduleTemplateListResponse,
)


def _task_to_response(task, lang: str = "en") -> ScheduledTaskResponse:
    """Convert a ScheduledTask model to a ScheduledTaskResponse."""
    from scheduler import get_scheduler

    when = get_scheduler().describe_task(task, lang)
    return ScheduledTaskResponse(
        id=task.id,
        name=task.name,
        prompt=task.prompt,
        trigger_type=task.trigger_type,
        trigger_args=task.trigger_args,
        schedule=when["schedule"],
        human=when["human"],
        timezone=when["timezone"],
        enabled=task.enabled,
        created_at=task.created_at.isoformat() if task.created_at else None,
        updated_at=task.updated_at.isoformat() if task.updated_at else None,
        last_run_at=task.last_run_at.isoformat() if task.last_run_at else None,
        next_run=when["next_run"],
        next_run_at=when["next_run"],
    )


def _execution_to_response(exe, lang: str = "en") -> TaskExecutionResponse:
    """Convert a TaskExecution model to a TaskExecutionResponse."""
    from scheduler.history import describe_execution

    return TaskExecutionResponse(
        id=exe.id,
        task_id=exe.task_id,
        started_at=exe.started_at.isoformat(),
        finished_at=exe.finished_at.isoformat() if exe.finished_at else None,
        duration_seconds=exe.duration_seconds,
        status=exe.status,
        result_summary=exe.result_summary,
        error=exe.error,
        tokens_used=exe.tokens_used,
        **describe_execution(exe.status, exe.result_summary, exe.error, lang),
    )


@router.get("/scheduler/templates", response_model=ScheduleTemplateListResponse)
async def list_schedule_templates(lang: str = Query(default="en")) -> ScheduleTemplateListResponse:
    """Ready-made automations to start from. Nothing is created here."""
    from scheduler.templates import list_templates

    return ScheduleTemplateListResponse(templates=list_templates(lang))


@router.post("/scheduler/parse", response_model=ScheduleParseResponse)
async def parse_schedule_text(body: ScheduleParseRequest) -> Any:
    """Read a name, a prompt and a schedule out of a sentence.

    Does not create the task: the UI shows the result and the user confirms.
    """
    from scheduler.interpret import InterpretError, interpret
    from scheduler.schedule import ScheduleError

    try:
        return ScheduleParseResponse(**await interpret(body.text, body.timezone, body.lang))
    except InterpretError as exc:
        # ``code`` is stable, for the UI to react to; ``detail`` is for the user.
        return JSONResponse(status_code=422, content={"detail": exc.message, "code": exc.code})
    except ScheduleError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "code": "bad_timezone"})


@router.get("/scheduler/tasks", response_model=ScheduledTaskListResponse)
async def list_scheduled_tasks(lang: str = Query(default="en")) -> ScheduledTaskListResponse:
    """List all scheduled tasks."""
    try:
        from scheduler import get_scheduler

        tasks = await get_scheduler().list_tasks()
        return ScheduledTaskListResponse(
            tasks=[_task_to_response(t, lang) for t in tasks],
            count=len(tasks),
        )
    except Exception as e:
        logger.warning("failed to list scheduled tasks", error=str(e))
        raise HTTPException(status_code=503, detail="Scheduler unavailable")


@router.post("/scheduler/tasks", response_model=ScheduledTaskResponse, status_code=201)
async def create_scheduled_task(
    body: ScheduledTaskCreate, lang: str = Query(default="en"),
) -> ScheduledTaskResponse:
    """Create a new scheduled task from a schedule (or the old trigger fields)."""
    from scheduler.schedule import ScheduleError

    try:
        from scheduler import get_scheduler

        task = await get_scheduler().create_task(
            name=body.name,
            prompt=body.prompt,
            trigger_type=body.trigger_type,
            trigger_args=body.trigger_args,
            enabled=body.enabled,
            schedule=body.schedule,
            timezone=body.timezone,
        )
        return _task_to_response(task, lang)
    except ScheduleError as e:
        raise HTTPException(status_code=422, detail=str(e)) from None
    except Exception as e:
        logger.warning("failed to create scheduled task", error=str(e))
        raise HTTPException(status_code=500, detail=f"Failed to create task: {e}")


@router.get("/scheduler/tasks/{task_id}", response_model=ScheduledTaskResponse)
async def get_scheduled_task(task_id: str, lang: str = Query(default="en")) -> ScheduledTaskResponse:
    """Get a single scheduled task by ID."""
    from scheduler import get_scheduler

    task = await get_scheduler().get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Scheduled task not found")
    return _task_to_response(task, lang)


@router.put("/scheduler/tasks/{task_id}", response_model=ScheduledTaskResponse)
async def update_scheduled_task(
    task_id: str, body: ScheduledTaskUpdate, lang: str = Query(default="en"),
) -> ScheduledTaskResponse:
    """Update a scheduled task (partial update)."""
    from scheduler import get_scheduler
    from scheduler.schedule import ScheduleError

    # Fields sent as null mean "leave as it is", like fields not sent at all.
    fields = body.model_dump(exclude_unset=True, exclude_none=True)
    if not fields:
        raise HTTPException(status_code=400, detail="No fields to update")

    try:
        task = await get_scheduler().update_task(task_id, **fields)
    except ScheduleError as e:
        raise HTTPException(status_code=422, detail=str(e)) from None
    if not task:
        raise HTTPException(status_code=404, detail="Scheduled task not found")
    return _task_to_response(task, lang)


@router.delete("/scheduler/tasks/{task_id}")
async def delete_scheduled_task(task_id: str) -> dict:
    """Delete a scheduled task and all its execution logs."""
    from scheduler import get_scheduler

    deleted = await get_scheduler().delete_task(task_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Scheduled task not found")
    return {"deleted": True, "task_id": task_id}


@router.post("/scheduler/tasks/{task_id}/run", status_code=202)
async def run_scheduled_task_now(task_id: str) -> dict:
    """Run an automation now, whatever its schedule. Returns at once; the
    result appears in the task's run history."""
    from scheduler import get_scheduler

    outcome = await get_scheduler().run_now(task_id)
    if outcome == "missing":
        raise HTTPException(status_code=404, detail="Scheduled task not found")
    if outcome == "running":
        raise HTTPException(status_code=409, detail="This routine is already running")
    return {"started": True, "task_id": task_id}


@router.get("/scheduler/tasks/{task_id}/logs", response_model=TaskExecutionListResponse)
async def get_task_execution_logs(
    task_id: str,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    status: str | None = Query(default=None),
    lang: str = Query(default="en"),
) -> TaskExecutionListResponse:
    """A task's run history, newest first: when, whether it worked, what came out."""
    from scheduler import get_scheduler

    scheduler = get_scheduler()

    # Verify task exists
    task = await scheduler.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Scheduled task not found")

    executions = await scheduler.get_task_logs(
        task_id, limit=limit, offset=offset, status=status,
    )
    return TaskExecutionListResponse(
        executions=[_execution_to_response(e, lang) for e in executions],
        count=len(executions),
    )


# ── GitHub Roadmap ───────────────────────────────────────


@router.get("/github/roadmap", response_model=RoadmapResponse)
async def get_roadmap() -> RoadmapResponse:
    """Fetch the project roadmap from GitHub Projects V2."""
    token, owner, number = get_roadmap_config()

    if not token:
        raise HTTPException(
            status_code=503,
            detail="GITHUB_TOKEN not configured. Set it in .env with read:project scope.",
        )

    try:
        return await fetch_roadmap(token, owner, number)
    except RoadmapError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
