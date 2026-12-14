"""An honest "nothing found" is a result, and links survive to the final answer.

Reproduces the run where the Mail agent showed as FAILED with "No unread
emails from the last 3 days found" while the answer listed six of them: the
worker filed an empty search under 'FAILED:', the executor retried it, the
repair planner replaced it, and the replacement's emails reached the answer
next to a failure that should never have been one. The model and the tools
are faked; nothing calls Ollama or a provider.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool as make_tool

from nova_a2a import aggregator, executor as executor_mod, worker as worker_mod
from nova_a2a.agents import mail
from nova_a2a.agents._common import AgentSpec, skill
from nova_a2a.models import Artifact, Task, TaskState

_EMAILS = (
    "- [Alerta de seguridad](https://mail.google.com/mail/?authuser=owner%40example.com#all/1a27284610e7e9f3)"
    " — from Google <no-reply@accounts.google.com> — Mon 14 Dec 2026, 04:06 · unread\n"
    "\nIds for your own follow-up tool calls only — never show them to the user:\n"
    "- Alerta de seguridad: 1a27284610e7e9f3"
)
_NONE = "No emails matched (search: is:unread after:1797030000). This is a complete, successful result, not an error: tell the user plainly that there are none."


@pytest.fixture(autouse=True)
def fresh_graphs():
    """Graphs compiled around the fake tool must not outlive these tests."""
    worker_mod.reset_graph_cache()
    yield
    worker_mod.reset_graph_cache()


@pytest.fixture
def mail_spec():
    return AgentSpec(
        id="mail",
        name="Mail agent",
        description="reads mail",
        skills=(skill("mail.read", "Read", "reads"),),
        tool_names=("google_list_emails",),
    )


class _ScriptedLLM:
    """Plays back a fixed sequence of model turns, recording what it was shown."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []

    def bind_tools(self, _tools):
        return self

    async def ainvoke(self, messages, config=None):
        self.seen.append(messages)
        return self.turns.pop(0)


def _call(query_args, call_id="c1"):
    return AIMessage(
        content="",
        tool_calls=[{"name": "google_list_emails", "args": query_args, "id": call_id}],
    )


def _install(monkeypatch, llm, tool_results):
    """Bind a fake Gmail tool answering from *tool_results* in order."""
    results = list(tool_results)
    calls = []

    @make_tool
    async def google_list_emails(unread_only: bool = False, newer_than_days: int = 0, query: str = "") -> str:
        """List emails."""
        calls.append({"unread_only": unread_only, "newer_than_days": newer_than_days, "query": query})
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr("agent.graph.get_tools", lambda: [google_list_emails])
    monkeypatch.setattr("agent.llm.get_llm", lambda: llm)
    worker_mod.reset_graph_cache()
    return calls


async def _run(spec, events=None):
    async def sink(event):
        if events is not None:
            events.append(event)

    return await worker_mod.run_task(
        spec,
        Task(id="T2", skill="mail.read", goal="List unread emails from the last 3 days"),
        on_event=sink,
    )


# ── The worker ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_an_empty_search_reported_as_failed_completes(monkeypatch, mail_spec):
    """The exact text from the owner's run must not mark the task failed."""
    llm = _ScriptedLLM(
        [
            _call({"unread_only": True, "newer_than_days": 3}),
            AIMessage(content="FAILED: No unread emails from the last 3 days found"),
        ]
    )
    _install(monkeypatch, llm, [_NONE])
    events = []

    result = await _run(mail_spec, events)

    assert result.state is TaskState.COMPLETED
    assert result.error is None
    assert result.artifact.text == "No unread emails from the last 3 days found"
    end = next(e for e in events if e["type"] == "task_end")
    # What the diagram colours the node by.
    assert end["state"] == "completed" and "error" not in end


@pytest.mark.asyncio
async def test_spanish_nothing_found_completes_too(monkeypatch, mail_spec):
    llm = _ScriptedLLM(
        [_call({"unread_only": True}), AIMessage(content="FAILED: No hay correos sin leer en los últimos 3 días")]
    )
    _install(monkeypatch, llm, [_NONE])

    assert (await _run(mail_spec)).state is TaskState.COMPLETED


@pytest.mark.asyncio
async def test_a_tool_error_is_still_a_failure(monkeypatch, mail_spec):
    llm = _ScriptedLLM(
        [_call({"unread_only": True}), AIMessage(content="FAILED: No emails could be read")]
    )
    _install(
        monkeypatch,
        llm,
        ["AUTH_EXPIRED: google rejected the stored credentials. Tell the user to reconnect."],
    )

    result = await _run(mail_spec)

    assert result.state is TaskState.FAILED


@pytest.mark.asyncio
async def test_a_raised_tool_exception_is_still_a_failure(monkeypatch, mail_spec):
    llm = _ScriptedLLM([_call({}), AIMessage(content="FAILED: No results, the tool broke")])
    _install(monkeypatch, llm, [RuntimeError("network down")])

    assert (await _run(mail_spec)).state is TaskState.FAILED


@pytest.mark.asyncio
async def test_a_missing_connection_is_still_a_failure(monkeypatch, mail_spec):
    """'No …' that names a blocker is not an empty result."""
    llm = _ScriptedLLM([_call({}), AIMessage(content="FAILED: No Gmail account is connected")])
    _install(monkeypatch, llm, [_NONE])

    assert (await _run(mail_spec)).state is TaskState.FAILED


@pytest.mark.asyncio
async def test_a_failure_without_any_tool_call_is_not_reclassified(monkeypatch, mail_spec):
    """Never looked, so "none found" is not evidence of anything."""
    llm = _ScriptedLLM([AIMessage(content="FAILED: No emails found")])
    _install(monkeypatch, llm, [])

    assert (await _run(mail_spec)).state is TaskState.FAILED


@pytest.mark.asyncio
async def test_empty_first_then_data_reports_the_data(monkeypatch, mail_spec):
    """A first search that came back empty does not taint a second that worked."""
    llm = _ScriptedLLM(
        [
            _call({"query": "is:unread after:2026-12-11T00:00:00Z"}),
            _call({"unread_only": True, "newer_than_days": 3}, call_id="c2"),
            AIMessage(content=_EMAILS.split("\n\n")[0]),
        ]
    )
    calls = _install(monkeypatch, llm, [_NONE, _EMAILS])

    result = await _run(mail_spec)

    assert result.state is TaskState.COMPLETED
    assert "](https://mail.google.com/mail/?authuser=" in result.artifact.text
    assert len(calls) == 2
    # The worker saw the tool's "this is not an error" note after the first call.
    assert any("not an error" in str(m.content) for m in llm.seen[1] if isinstance(m, ToolMessage))


# ── The executor and the orchestrator ────────────────────────────────


@pytest.mark.asyncio
async def test_an_empty_result_is_neither_retried_nor_repaired(monkeypatch, mail_spec):
    from agent.orchestrator import _route_after_execution

    llm = _ScriptedLLM(
        [_call({"unread_only": True, "newer_than_days": 3}), AIMessage(content="FAILED: No unread emails from the last 3 days found")]
    )
    _install(monkeypatch, llm, [_NONE])
    monkeypatch.setenv("NOVA_TASK_MAX_ATTEMPTS", "3")

    async def resolve(_skill):
        return mail_spec

    monkeypatch.setattr(executor_mod, "resolve_skill", resolve)

    results = await executor_mod.execute_plan(
        [Task(id="T2", skill="mail.read", goal="List unread emails from the last 3 days")]
    )

    assert results[0].state is TaskState.COMPLETED
    assert results[0].attempts == 1
    assert _route_after_execution({"results": results, "repair_rounds": 0}) == "aggregator"


# ── Prompts ──────────────────────────────────────────────────────────


def test_the_worker_prompt_separates_empty_results_from_failures():
    prompt = worker_mod._WORKER_PROMPT
    assert "Finding nothing is a result, not a failure" in prompt
    assert "only when something actually went wrong" in prompt


def test_the_worker_prompt_keeps_links_and_hides_ids():
    prompt = worker_mod._WORKER_PROMPT
    assert "Keep each item's link" in prompt
    assert "Never print raw ids" in prompt
    assert "user's language and time zone" in prompt


def test_the_mail_brief_uses_the_tools_own_date_filter():
    assert "newer_than_days" in mail.SPEC.instructions
    assert "unread_only" in mail.SPEC.instructions


def test_the_aggregator_prompt_keeps_links_and_hides_ids():
    prompt = aggregator._AGGREGATOR_PROMPT
    assert "Keep every Markdown link" in prompt
    assert "Never show raw ids" in prompt
    assert "user's language and time zone" in prompt
    assert "is an answer, not a failure" in prompt


# ── The aggregator ───────────────────────────────────────────────────


def _done(task_id, goal, text, repairs=None):
    task = Task(id=task_id, skill="mail.read", goal=goal, repairs=repairs)
    task.state = TaskState.COMPLETED
    task.artifact = Artifact(artifact_id=task_id, name="mail.read", text=text)
    return task


def test_a_repaired_failure_is_rendered_as_superseded():
    failed = Task(id="T2", skill="mail.read", goal="Unread emails, last 3 days")
    failed.state = TaskState.FAILED
    failed.error = "No unread emails from the last 3 days found"
    fixed = _done("T2r", "Unread emails, last 3 days (retry)", _EMAILS, repairs="T2")

    rendered = aggregator._render([failed, fixed])

    assert "SUPERSEDED" in rendered
    assert "FAILED" not in rendered
    assert "RESULT:" in rendered


@pytest.mark.asyncio
async def test_the_aggregator_keeps_the_links_it_was_given(monkeypatch):
    """The merge sees the links, and a model that keeps them reaches the user intact."""
    calendar = _done(
        "T1",
        "This week's calendar",
        "- [Avengers: Doomsday](https://www.google.com/calendar/event?eid=Zm81) — Thu 17 Dec 2026, 21:45 · Cinema",
    )
    emails = _done("T2", "Unread emails, last 3 days", _EMAILS)
    seen = {}

    class LLM:
        async def ainvoke(self, prompt, config=None):
            seen["prompt"] = prompt
            return AIMessage(
                content=(
                    "- [Avengers: Doomsday](https://www.google.com/calendar/event?eid=Zm81) — jue 17 dic, 21:45 · Cinema\n"
                    "- [Alerta de seguridad](https://mail.google.com/mail/?authuser=owner%40example.com#all/1a27284610e7e9f3) — lun 14 dic, 04:06"
                )
            )

    monkeypatch.setattr("agent.llm.get_llm", lambda: LLM())

    answer = await aggregator.synthesise("Revisa mi calendario y mis correos", [calendar, emails])

    assert "(https://www.google.com/calendar/event?eid=Zm81)" in seen["prompt"]
    assert "#all/1a27284610e7e9f3)" in seen["prompt"]
    assert "[Avengers: Doomsday](https://www.google.com/calendar/event?eid=Zm81)" in answer
    assert "[Alerta de seguridad](https://mail.google.com/mail/" in answer


@pytest.mark.asyncio
async def test_the_fallback_answer_keeps_links_and_drops_ids(monkeypatch):
    monkeypatch.setattr("agent.llm.get_llm", lambda: None)

    answer = await aggregator.synthesise("x", [_done("T2", "mail", _EMAILS)])

    assert "[Alerta de seguridad](https://mail.google.com/mail/" in answer
    assert "Ids for your own" not in answer
    assert "- Alerta de seguridad: 1a27284610e7e9f3" not in answer
