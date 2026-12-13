"""NOVA REST API routes."""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, Dict

import httpx
import structlog
from fastapi import APIRouter, HTTPException, UploadFile, File, Query
from fastapi.responses import StreamingResponse
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent import actions
from agent.messages import content_to_text, last_ai_text
from agent.orchestrator import get_orchestrator_graph
from agent.llm import get_settings, list_ollama_models, reinitialize_llm
from api.github_roadmap import RoadmapError, fetch_roadmap, get_roadmap_config
from api.schemas import (
    A2ATaskState,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentResponse,
    EpisodeListResponse,
    EpisodeResponse,
    FactListResponse,
    FactResponse,
    HistoryResponse,
    MemoryClearResponse,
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

_SESSIONS_DIR = Path(__file__).resolve().parent.parent / "data" / "sessions"


#: Key under which NOVA stores per-message stats in ``additional_kwargs``.
#: LangChain round-trips that dict untouched, so it survives graph execution.
_STATS_KEY = "nova_stats"

#: Key under which the orchestrated run that produced a message is stamped onto
#: it. The session state only ever holds the *latest* turn's plan, so without
#: this every earlier reply loses its diagram the moment the page is reloaded.
_RUN_KEY = "nova_run"


def _stamp_last_ai_message(state: Dict[str, Any], elapsed: float | None) -> None:
    """Attach this turn's stats and orchestration run to its final message.

    The state only remembers the *latest* turn's ``token_usage``, ``plan`` and
    ``results``; unless they are stamped onto the message itself before
    persisting, Σ, the response time and the whole agent diagram vanish from
    every earlier message as soon as a session is reloaded from disk.
    """
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, AIMessage) and _content_to_text(msg.content):
            stats: dict = {}
            if state.get("token_usage"):
                stats["token_usage"] = state["token_usage"]
            if elapsed is not None:
                stats["elapsed_seconds"] = elapsed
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
            content = _content_to_text(m.get("content")).strip().replace("\n", " ")
            if not content:
                continue
            return content[:50] + "…" if len(content) > 50 else content
    return "New chat"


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
            text = _content_to_text(msg.content)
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
    try:
        session = _get_session(request.session_id)
        _refuse_if_generating(session)
        state = dict(session)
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

    for msg in reversed(updated_state.get("messages", [])):
        if isinstance(msg, AIMessage):
            text = _content_to_text(msg.content)
            if text:
                return text
    return "FAILED: NOVA produced no answer."


@router.get("/chat/history", response_model=SessionListResponse)
async def list_sessions() -> SessionListResponse:
    """List all persisted chat sessions (from disk), newest first.

    This is the source of truth for which conversations exist, so the sidebar
    can show past chats even on a fresh browser (localStorage only enriches
    titles and folders).
    """
    summaries = _list_sessions_from_disk()
    return SessionListResponse(sessions=[SessionSummary(**s) for s in summaries])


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
            content = _content_to_text(msg.content)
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
async def clear_history(session_id: str) -> dict:
    """Clear the conversation history for a session."""
    if session_id in _sessions:
        del _sessions[session_id]
    _delete_session_from_disk(session_id)
    return {"status": "cleared", "session_id": session_id}


# ── Streaming endpoint ──────────────────────────────────────────────

def _sse(data: dict) -> str:
    """Format a dict as an SSE data line."""
    return f"data: {json.dumps(data)}\n\n"


class _TokenStreamHandler(AsyncCallbackHandler):
    """LangChain callback that pushes each LLM token into an asyncio.Queue.

    ``ChatOllama._agenerate`` internally streams from Ollama and calls
    ``run_manager.on_llm_new_token`` for every chunk — even when the
    graph node uses ``ainvoke``.  This handler intercepts those calls and
    feeds them into the SSE buffer so the frontend receives tokens in
    real-time.
    """

    def __init__(self, buffer: asyncio.Queue) -> None:
        self.buffer = buffer
        # Kept so a cancelled generation can still be persisted as a partial
        # assistant message instead of vanishing from the history.
        self.tokens: list[str] = []

    async def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        if token:
            self.tokens.append(token)
            await self.buffer.put({"type": "token", "content": token})

    @property
    def partial_text(self) -> str:
        """Everything streamed so far this turn."""
        return "".join(self.tokens)


async def _run_langgraph_task(
    session_id: str,
    input_state: Dict[str, Any],
    buffer: asyncio.Queue,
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
        partial = token_handler.partial_text
        if partial:
            # Keep the text the user already saw as a real message, so a
            # reload of the chat shows the same thing the screen did.
            target = final_state if final_state is not None else input_state
            target["messages"] = list(target.get("messages", [])) + [
                AIMessage(content=partial)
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
            _stamp_last_ai_message(final_state, elapsed)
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
        if cancelled:
            response_text = token_handler.partial_text
        elif final_state:
            response_text = last_ai_text(final_state.get("messages", []))

        await buffer.put(
            {
                "type": "done",
                "cancelled": cancelled,
                "response": response_text,
                "tools_used": tools_used,
                "token_usage": (final_state or {}).get("token_usage"),
                "total_tokens": (final_state or {}).get("total_tokens", 0),
                "iteration_count": (final_state or {}).get("iteration_count", 0),
                "elapsed_seconds": elapsed,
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

    input_state = dict(session)
    # Strip streaming metadata from the state passed to LangGraph
    input_state.pop("active_task", None)
    input_state.pop("response_buffer", None)
    input_state.pop("is_generating", None)

    input_state["messages"] = _sanitize_history(session.get("messages", [])) + [
        HumanMessage(content=request.message)
    ]
    input_state["plan"] = session.get("plan", [])
    input_state["results"] = session.get("results", [])

    # Create the response buffer and background task
    buffer: asyncio.Queue = asyncio.Queue()
    task = asyncio.create_task(
        _run_langgraph_task(request.session_id, input_state, buffer)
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
    from agent.llm import get_llm

    model = get_llm()
    fallback = request.message[:50] + ("…" if len(request.message) > 50 else "")

    if not model:
        return TitleResponse(title=fallback)

    try:
        response = await model.ainvoke([
            HumanMessage(
                content=(
                    "Generate a very short title (max 6 words) for a chat that "
                    f'starts with: "{request.message[:300]}". '
                    "Reply with ONLY the title, no quotes, no punctuation at the end."
                )
            )
        ])
        title = content_to_text(response.content).strip().strip('"\'')[:60]
        return TitleResponse(title=title or fallback)
    except Exception:
        logger.exception("Title generation failed")
        return TitleResponse(title=fallback)


# ── Settings endpoints ──────────────────────────────────────────────

@router.get("/settings", response_model=SettingsResponse)
async def get_settings_endpoint() -> SettingsResponse:
    """Return current LLM settings."""
    return SettingsResponse(**get_settings())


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
    )
    if not ok:
        raise HTTPException(
            status_code=400,
            detail="Failed to apply settings (check the API key / that Ollama is running)",
        )
    return SettingsResponse(**get_settings())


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
    """Validate an OpenAI/Anthropic API key and list available chat models."""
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

_MIN_MESSAGES_FOR_EXTRACTION = 4


async def _trigger_memory_extraction(session_id: str, state: Dict[str, Any]) -> None:
    """Extract facts and summarize the conversation for long-term memory.

    Called as a fire-and-forget task after a chat response completes.
    Only runs when the session has >= ``_MIN_MESSAGES_FOR_EXTRACTION``
    user+assistant messages.
    """
    try:
        from memory import get_memory_manager

        messages = state.get("messages", [])
        # Count only user/assistant messages
        meaningful = [
            m for m in messages
            if isinstance(m, (HumanMessage, AIMessage)) and getattr(m, "content", "")
        ]
        if len(meaningful) < _MIN_MESSAGES_FOR_EXTRACTION:
            return

        mm = get_memory_manager()

        # Build simple dicts for the LLM prompts
        msg_dicts = []
        for m in meaningful:
            role = "user" if isinstance(m, HumanMessage) else "assistant"
            msg_dicts.append({"role": role, "content": content_to_text(m.content)})

        # Extract and save facts
        facts = await mm.extract_facts_from_conversation(msg_dicts)
        if facts:
            await mm.save_facts(facts, source_session=session_id)

        # Summarize episode
        episode_data = await mm.summarize_episode(msg_dicts, session_id)
        if episode_data:
            await mm.episodic.save_episode(
                session_id=session_id,
                summary=episode_data.get("summary", ""),
                key_topics=episode_data.get("key_topics", []),
                message_count=len(meaningful),
            )
    except Exception:
        logger.exception("Memory extraction failed for session %s", session_id)


# ── Memory API routes ──────────────────────────────────────────────

@router.get("/memory/facts", response_model=FactListResponse)
async def get_memory_facts() -> FactListResponse:
    """List all stored memory facts."""
    try:
        from memory import get_memory_manager

        mm = get_memory_manager()
        facts = await mm.get_all_facts()
        return FactListResponse(
            facts=[
                FactResponse(
                    id=f.id,
                    key=f.key,
                    value=f.value,
                    source_session=f.source_session,
                    confidence=f.confidence,
                    updated_at=f.updated_at.isoformat() if f.updated_at else None,
                )
                for f in facts
            ],
            count=len(facts),
        )
    except Exception as e:
        logger.warning("failed to get memory facts", error=str(e))
        raise HTTPException(status_code=503, detail="Memory service unavailable")


@router.delete("/memory/facts", response_model=MemoryClearResponse)
async def clear_memory_facts() -> MemoryClearResponse:
    """Delete all stored memory facts."""
    try:
        from memory import get_memory_manager

        mm = get_memory_manager()
        count = await mm.delete_all_facts()
        return MemoryClearResponse(deleted_count=count, message=f"Deleted {count} facts")
    except Exception as e:
        logger.warning("failed to clear memory facts", error=str(e))
        raise HTTPException(status_code=503, detail="Memory service unavailable")


@router.get("/memory/episodes", response_model=EpisodeListResponse)
async def get_memory_episodes(limit: int = 50, offset: int = 0) -> EpisodeListResponse:
    """List episodic memory records with pagination."""
    try:
        from memory import get_memory_manager

        mm = get_memory_manager()
        episodes = await mm.episodic.get_all_episodes(limit=limit, offset=offset)
        total = await mm.episodic.count_episodes()
        return EpisodeListResponse(
            episodes=[
                EpisodeResponse(
                    id=e.id,
                    session_id=e.session_id,
                    summary=e.summary,
                    key_topics=e.key_topics,
                    message_count=e.message_count,
                    created_at=e.created_at.isoformat() if e.created_at else None,
                )
                for e in episodes
            ],
            count=total,
        )
    except Exception as e:
        logger.warning("failed to get episodes", error=str(e))
        raise HTTPException(status_code=503, detail="Memory service unavailable")


@router.delete("/memory/episodes", response_model=MemoryClearResponse)
async def clear_memory_episodes() -> MemoryClearResponse:
    """Delete all episodic memory records."""
    try:
        from memory import get_memory_manager

        mm = get_memory_manager()
        count = await mm.episodic.delete_all_episodes()
        return MemoryClearResponse(
            deleted_count=count, message=f"Deleted {count} episodes"
        )
    except Exception as e:
        logger.warning("failed to clear episodes", error=str(e))
        raise HTTPException(status_code=503, detail="Memory service unavailable")


# ── Document API routes (RAG Knowledge Base) ───────────────────────

_ALLOWED_FILE_TYPES = {"pdf", "txt", "md"}
_MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB


@router.post("/documents/upload", response_model=DocumentResponse)
async def upload_document(file: UploadFile = File(...)) -> DocumentResponse:
    """Upload a document to the knowledge base for RAG ingestion."""
    import tempfile

    from memory.rag.store import ChromaVectorStore
    from memory.rag.ingestion import DocumentIngestionPipeline

    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in _ALLOWED_FILE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(_ALLOWED_FILE_TYPES)}",
        )

    # Read file content to check size
    content = await file.read()
    if len(content) > _MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large ({len(content)} bytes). Max: {_MAX_FILE_SIZE} bytes (50MB)",
        )

    # Save to temp file for ingestion
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        store = ChromaVectorStore()
        pipeline = DocumentIngestionPipeline(store)
        doc = await pipeline.ingest(
            file_path=tmp_path,
            original_name=file.filename,
            file_type=ext,
            file_size=len(content),
        )

        if doc.status == "error":
            raise HTTPException(
                status_code=500,
                detail=f"Ingestion failed: {doc.error_message}",
            )

        return DocumentResponse(
            id=doc.id,
            name=doc.name,
            file_type=doc.file_type,
            size_bytes=doc.size_bytes,
            chunk_count=doc.chunk_count,
            status=doc.status,
            error_message=doc.error_message,
            created_at=doc.created_at.isoformat() if doc.created_at else None,
            updated_at=doc.updated_at.isoformat() if doc.updated_at else None,
        )
    finally:
        import os
        os.unlink(tmp_path)


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(status: str | None = Query(None)) -> DocumentListResponse:
    """List all documents in the knowledge base."""
    try:
        from memory.rag.ingestion import get_documents

        docs = await get_documents(status=status)
        return DocumentListResponse(
            documents=[
                DocumentResponse(
                    id=d.id,
                    name=d.name,
                    file_type=d.file_type,
                    size_bytes=d.size_bytes,
                    chunk_count=d.chunk_count,
                    status=d.status,
                    error_message=d.error_message,
                    created_at=d.created_at.isoformat() if d.created_at else None,
                    updated_at=d.updated_at.isoformat() if d.updated_at else None,
                )
                for d in docs
            ],
            count=len(docs),
        )
    except Exception as e:
        logger.warning("failed to list documents", error=str(e))
        raise HTTPException(status_code=503, detail="Knowledge base unavailable")


@router.get("/documents/{document_id}", response_model=DocumentResponse)
async def get_document_endpoint(document_id: str) -> DocumentResponse:
    """Get a single document by ID."""
    from memory.rag.ingestion import get_document

    doc = await get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    return DocumentResponse(
        id=doc.id,
        name=doc.name,
        file_type=doc.file_type,
        size_bytes=doc.size_bytes,
        chunk_count=doc.chunk_count,
        status=doc.status,
        error_message=doc.error_message,
        created_at=doc.created_at.isoformat() if doc.created_at else None,
        updated_at=doc.updated_at.isoformat() if doc.updated_at else None,
    )


@router.delete("/documents/{document_id}", response_model=DocumentDeleteResponse)
async def delete_document_endpoint(document_id: str) -> DocumentDeleteResponse:
    """Delete a document and its chunks from the knowledge base."""
    from memory.rag.store import ChromaVectorStore
    from memory.rag.ingestion import delete_document

    store = ChromaVectorStore()
    deleted = await delete_document(document_id, store)

    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")

    return DocumentDeleteResponse(
        deleted=True, message=f"Document {document_id} deleted successfully"
    )


# ── Scheduler API routes ───────────────────────────────────────────


def _task_to_response(task) -> ScheduledTaskResponse:
    """Convert a ScheduledTask model to a ScheduledTaskResponse."""
    return ScheduledTaskResponse(
        id=task.id,
        name=task.name,
        prompt=task.prompt,
        trigger_type=task.trigger_type,
        trigger_args=task.trigger_args,
        enabled=task.enabled,
        created_at=task.created_at.isoformat() if task.created_at else None,
        updated_at=task.updated_at.isoformat() if task.updated_at else None,
        last_run_at=task.last_run_at.isoformat() if task.last_run_at else None,
        next_run_at=task.next_run_at.isoformat() if task.next_run_at else None,
    )


def _execution_to_response(exe) -> TaskExecutionResponse:
    """Convert a TaskExecution model to a TaskExecutionResponse."""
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
    )


@router.get("/scheduler/tasks", response_model=ScheduledTaskListResponse)
async def list_scheduled_tasks() -> ScheduledTaskListResponse:
    """List all scheduled tasks."""
    try:
        from scheduler import get_scheduler

        tasks = await get_scheduler().list_tasks()
        return ScheduledTaskListResponse(
            tasks=[_task_to_response(t) for t in tasks],
            count=len(tasks),
        )
    except Exception as e:
        logger.warning("failed to list scheduled tasks", error=str(e))
        raise HTTPException(status_code=503, detail="Scheduler unavailable")


@router.post("/scheduler/tasks", response_model=ScheduledTaskResponse, status_code=201)
async def create_scheduled_task(body: ScheduledTaskCreate) -> ScheduledTaskResponse:
    """Create a new scheduled task."""
    try:
        from scheduler import get_scheduler

        task = await get_scheduler().create_task(
            name=body.name,
            prompt=body.prompt,
            trigger_type=body.trigger_type,
            trigger_args=body.trigger_args,
            enabled=body.enabled,
        )
        return _task_to_response(task)
    except Exception as e:
        logger.warning("failed to create scheduled task", error=str(e))
        raise HTTPException(status_code=500, detail=f"Failed to create task: {e}")


@router.get("/scheduler/tasks/{task_id}", response_model=ScheduledTaskResponse)
async def get_scheduled_task(task_id: str) -> ScheduledTaskResponse:
    """Get a single scheduled task by ID."""
    from scheduler import get_scheduler

    task = await get_scheduler().get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Scheduled task not found")
    return _task_to_response(task)


@router.put("/scheduler/tasks/{task_id}", response_model=ScheduledTaskResponse)
async def update_scheduled_task(task_id: str, body: ScheduledTaskUpdate) -> ScheduledTaskResponse:
    """Update a scheduled task (partial update)."""
    from scheduler import get_scheduler

    fields = body.model_dump(exclude_unset=True)
    if not fields:
        raise HTTPException(status_code=400, detail="No fields to update")

    task = await get_scheduler().update_task(task_id, **fields)
    if not task:
        raise HTTPException(status_code=404, detail="Scheduled task not found")
    return _task_to_response(task)


@router.delete("/scheduler/tasks/{task_id}")
async def delete_scheduled_task(task_id: str) -> dict:
    """Delete a scheduled task and all its execution logs."""
    from scheduler import get_scheduler

    deleted = await get_scheduler().delete_task(task_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Scheduled task not found")
    return {"deleted": True, "task_id": task_id}


@router.get("/scheduler/tasks/{task_id}/logs", response_model=TaskExecutionListResponse)
async def get_task_execution_logs(
    task_id: str,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    status: str | None = Query(default=None),
) -> TaskExecutionListResponse:
    """Get execution logs for a scheduled task."""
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
        executions=[_execution_to_response(e) for e in executions],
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
