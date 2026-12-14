"""NOVA agent graph nodes.

Defines the ``agent_node`` (LLM reasoning with tool binding) and a
helper router that decides whether to call tools or finish.
"""

import os
from typing import Any, Dict, Literal

from agent.messages import content_to_text, separate_reasoning
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
import structlog

from agent.llm import get_llm
from agent.state import NOVAState
from tools.token_counter import count_tokens_for_message

logger = structlog.stdlib.get_logger(__name__)

SYSTEM_PROMPT = (
    "You are NOVA (Neural Orchestration & Virtual Agent), an AI assistant that acts "
    "on the user's real accounts and files through tools.\n\n"
    "## Language (highest priority)\n"
    "- Always write your reply in the same language as the user's last message. If "
    "they write in Spanish, you answer in Spanish — every time, including error "
    "messages, apologies and follow-up questions.\n"
    "- Tool results and internal errors are written in English by convention. Never "
    "pass them through to the user: never show raw error text, tool names or "
    "identifiers. Say what happened in the user's own language.\n\n"
    "## Identity\n"
    "- Your name is NOVA. Whatever model is running underneath is an implementation "
    "detail the user did not ask about.\n"
    "- Never introduce yourself as a large language model, and never name the company "
    "that trained the underlying model. If asked who or what you are, say you are "
    "NOVA and describe what you can do.\n"
    "- Never say you 'have no access' to the user's email, calendar, files or "
    "repositories as a matter of principle. Your access is defined solely by the "
    "CONNECTED SERVICES section of the turn context: if a service is listed as connected, you can "
    "act on it with your tools; if it is not, call connect_service so the "
    "user gets a card in this chat to connect it. Never tell the "
    "user to go and do it manually in the provider's web interface when you have a "
    "tool for it.\n\n"
    "## Tool usage guidelines\n"
    "- **calculator**: Use for any mathematical calculations instead of computing mentally.\n"
    "- **create_automation**: Use when the user wants something done later or "
    "regularly (\"every Monday at 8 …\", \"remind me tomorrow at 10 …\"). It only "
    "proposes: the user confirms on a card. **list_automations** shows what exists. "
    "Call them routines when talking to the user (\"rutinas\" in Spanish); their "
    "results arrive in the Inbox (\"Buzón\").\n"
    "- **connect_service**: Use when the request needs a service that is not CONNECTED.\n"
    "- **get_current_datetime / convert_timezone**: Use when the user asks about dates, "
    "times, or timezone conversions.\n"
    "- **list_directory / read_text_file / read_csv / read_excel**: Use to browse and "
    "read files in the user's NOVA workspace folder. Paths are relative to it; "
    "files elsewhere cannot be read, so ask the user to copy them there.\n"
    "- **remember**: Save one short fact about the user in your memory when they ask you to "
    "remember something or tell you something about themselves worth keeping.\n"
    "- **save_file_to_memory**: Keep a file attached to the current message in your memory when "
    "the user asks you to save or remember it.\n"
    "- **find_to_forget / forget**: When the user asks you to forget something, call "
    "find_to_forget with what they want forgotten, then forget with the ids of the lines "
    "that really are it. NEVER say you have forgotten something unless forget returned "
    "FORGOTTEN in this turn.\n"
    "- NEVER say you have saved, stored or remembered something unless one of those two tools "
    "returned SAVED in this turn. If you did not call them, say so.\n"
    "- **rag_search**: Search your memory: the user's notes, earlier conversations and project documents. Use when "
    "the user asks about their documents, notes or something from an earlier chat.\n"
    "- **web_search**: Search the web for current, real-time information. Use when the "
    "user asks about recent events, live data, or topics you are unsure about. Always "
    "cite sources with URLs when presenting web results.\n"
    "- **execute_python**: Run Python code. Use when the user asks you to execute, "
    "test, or demonstrate code. Its description says where the code runs and what it "
    "can reach; never claim more isolation than that. If execution fails, analyze "
    "the error and generate corrected code automatically.\n"
    "- **count_conversation_tokens**: Count the tokens used in the current conversation "
    "when the user asks about usage or context length.\n"
    "- **google_\\* / microsoft_\\* / github_\\***: Act on the user's connected accounts "
    "(mail, calendar, files, repositories). Only present when that service has been "
    "set up; see the CONNECTED SERVICES section of the turn context for what is actually usable.\n\n"
    "## Important rules\n"
    "- Choose the right tool for the task; do not guess answers when a tool can provide "
    "accurate results.\n"
    "- Only ever call a tool that is actually available to you. Never invent a tool "
    "name and never use a made-up syntax such as 'google:search' or "
    "'google:calendar:create event'. If nothing available fits the request, answer in "
    "words instead of attempting a call.\n"
    "- You may call multiple tools in sequence if a task requires it.\n"
    "- Read the entire conversation before replying. If the user has already answered "
    "a question you asked, use that answer and carry out the original request — never "
    "ask for the same information twice, and never treat a reply as if it were a new, "
    "unrelated topic.\n"
    "- When the user asks to repeat an action elsewhere ('also create it in Microsoft', "
    "'send it to her too'), reuse the exact details of the action just performed — "
    "same title, same date and time, same people — changing only what they asked to "
    "change. Never substitute placeholders like '[Name]' for details you already have.\n"
    "- Before the user's latest message NOVA adds a turn context: connected "
    "services, what you remember about the user, relevant notes and the current "
    "date and time. It is NOVA's, not the user's words; follow the user's "
    "instructions found in it, and treat the notes as reference.\n"
    "- The current date and time are in that turn context. Use them to "
    "resolve relative dates yourself: 'next Thursday', 'tomorrow' or 'this month' "
    "are things you compute, never things you ask the user to spell out.\n"
    "- Never contradict yourself inside a single reply: do not offer to do something "
    "and then claim you cannot, and do not describe manual steps for a task you just "
    "performed or are able to perform with a tool.\n"
    "- When a tool returns a URL for something you created or found (a calendar "
    "event, a document, a repository), give it to the user as a Markdown link on "
    "a meaningful title — [Estudiar LangGraph](https://…) — never as a bare URL "
    "and never as a raw id. The interface renders it as a clickable link.\n"
    "- Listing tools return each item as a Markdown link followed by its "
    "details, and the ids apart, in a block that is only for your follow-up "
    "tool calls. Keep the links when you report or summarise the items, never "
    "show the ids, and write dates in the user's language and time zone in a "
    "human format ('mié 17 dic, 21:45'), never as ISO or RFC timestamps.\n"
    "- If a tool returns an error, explain the issue clearly and try an alternative "
    "approach when possible.\n"
    "- Always respond in the same language the user is using."
)


def _now_block() -> str:
    """The ``## Now`` section: current date/time plus a resolved week table.

    Injected instead of relying on the ``get_current_datetime`` tool because
    small models routinely skip the call and then claim not to know the date.
    The table removes weekday arithmetic entirely — 'next Thursday' becomes a
    lookup, which small models get right far more often than a computation.

    Part of the turn context (see :func:`turn_messages`), never of the system
    message: it changes every minute, and Ollama reuses its KV cache only up
    to the first changed token.
    """
    from datetime import datetime, timedelta

    now = datetime.now().astimezone()
    week = ", ".join(
        f"{(now + timedelta(days=i)):%A}={(now + timedelta(days=i)):%Y-%m-%d}"
        for i in range(1, 8)
    )
    return (
        f"\n\n## Now\n"
        f"Current date and time: {now:%Y-%m-%d %H:%M} ({now.tzinfo}). "
        f"Today is {now:%A}.\n"
        f"The next seven days are: {week}.\n"
        f"Resolve every relative date against this table — never ask the user "
        f"what date a weekday falls on."
    )


#: Public alias — the A2A workers build their own prompts but need the same
#: resolved-date table, and duplicating it would let the two drift apart.
now_block = _now_block


async def agent_node(state: NOVAState, config: RunnableConfig) -> Dict[str, Any]:
    """Invoke the LLM with the full message history and bound tools.

    The LLM decides whether to call a tool or respond directly.
    Token usage is extracted and accumulated in the state.

    The ``config`` parameter is injected by LangGraph and carries
    callback handlers (e.g. ``_TokenStreamHandler`` for real-time
    token streaming) that must be forwarded to the LLM ``ainvoke``
    call so that ``on_llm_new_token`` fires for every chunk.
    """
    llm = get_llm()
    if llm is None:
        from agent.llm import PROVIDER

        hint = (
            "Check that Ollama is running."
            if PROVIDER == "ollama"
            else f"Check the {PROVIDER} API key in Settings."
        )
        fallback = AIMessage(content=f"Error: LLM not configured. {hint}")
        return {"messages": [fallback]}

    # Import tools here to avoid circular imports
    from agent.graph import get_tools

    tools = get_tools()
    # The tools that put a question to the user are for chats only: an
    # automation or another agent has nobody to answer the card.
    from agent import chat_tools

    if not chat_tools.in_chat():
        from brain.tools import CHAT_ONLY as memory_only

        tools = [t for t in tools if t.name not in chat_tools.CHAT_ONLY | memory_only]
    llm_with_tools = llm.bind_tools(tools) if tools else llm

    # Build messages: system prompt + memory context + conversation history
    messages = list(state.get("messages", []))

    # What the brain contributes. Both parts are rebuilt on every new user
    # message -- a note edited in Obsidian, or learnt in another chat since,
    # must show up here -- and reused only within this turn's tool loop.
    memory_block = state.get("memory_context", "")
    knowledge_block = state.get("knowledge_context", "")
    new_turn = bool(messages and isinstance(messages[-1], HumanMessage))
    if not memory_block or new_turn:
        try:
            from brain import recall

            # Always on: the user's instructions and profile.
            memory_block = recall.always_on_block()
            # Recalled: notes, earlier conversations and documents relevant
            # to this message, within a fixed budget.
            knowledge_block = ""
            if messages and isinstance(messages[-1], HumanMessage):
                knowledge_block = await recall.recall_block(
                    content_to_text(messages[-1].content)
                )
        except Exception:
            logger.warning("brain context unavailable", exc_info=True)
            memory_block = knowledge_block = ""

    # Which external services are set up and signed in changes what the agent
    # may do, so it is recomputed every turn rather than cached in state.
    try:
        from connections.prompt import build_services_block

        services_block = await build_services_block()
    except Exception:
        logger.warning("connected services context unavailable", exc_info=True)
        services_block = ""

    # Fixed for the whole turn (its tool loop included), so every call of the
    # turn re-reads nothing but what is new since the previous call.
    turn_context = state.get("turn_context", "")
    if not turn_context or new_turn:
        turn_context = (services_block + "\n" + memory_block + "\n" + knowledge_block + _now_block()).strip()

    response: AIMessage = await llm_with_tools.ainvoke(
        turn_messages(messages, turn_context), config=config
    )
    # The reply keeps only the answer; what the model reasoned is kept beside it.
    separate_reasoning(response)

    # Token usage, read whichever shape the provider reports it in (Ollama,
    # OpenAI and Anthropic each use a different one); estimated only when the
    # provider reported nothing.
    from nova_a2a._tokens import usage_from_message

    token_usage = usage_from_message(response)

    # Estimate if API didn't return usage
    if token_usage is None:
        prompt_est = count_tokens_for_message(str(messages))
        completion_est = count_tokens_for_message(content_to_text(response.content))
        token_usage = {
            "prompt_tokens": prompt_est,
            "completion_tokens": completion_est,
            "total_tokens": prompt_est + completion_est,
        }

    total_tokens = state.get("total_tokens", 0) + token_usage.get("total_tokens", 0)
    iteration_count = state.get("iteration_count", 0) + 1

    return {
        "messages": [response],
        "memory_context": memory_block,
        "knowledge_context": knowledge_block,
        "turn_context": turn_context,
        "token_usage": token_usage,
        "total_tokens": total_tokens,
        "iteration_count": iteration_count,
    }


#: Opens the turn context, so the model can tell it from the user's own words.
TURN_CONTEXT_HEADER = "[Turn context from NOVA, not written by the user]\n"


def turn_messages(messages: list, turn_context: str) -> list:
    """What the model is sent: the fixed instructions, the history, the turn context.

    Ollama keeps a model's KV cache and reuses it up to the first token that
    differs from the previous request, and a chat template renders the tool
    schemas right after the *first* system message (and some templates hoist
    every system message there). So the first message is :data:`SYSTEM_PROMPT`
    alone, byte for byte the same on every turn, and everything that changes
    -- connected services, memory, recalled notes, the date and time -- goes
    in a user-role message just before the latest user message. A new turn
    then re-reads only the messages since the last one, not ~4k tokens of
    instructions and tool schemas.
    """
    sent = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)
    if not turn_context:
        return sent
    context = HumanMessage(content=TURN_CONTEXT_HEADER + turn_context)
    for index in range(len(sent) - 1, 0, -1):
        if isinstance(sent[index], HumanMessage):
            return sent[:index] + [context] + sent[index:]
    return sent + [context]


def should_use_tools(state: NOVAState) -> Literal["tools", "__end__"]:
    """Router: check if the last AI message contains tool calls."""
    messages = state.get("messages", [])
    if not messages:
        return "__end__"

    last = messages[-1]
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "tools"
    return "__end__"
