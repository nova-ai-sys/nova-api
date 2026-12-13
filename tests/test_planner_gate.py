"""The cheap pre-check that spares single-job turns a planner call."""

from __future__ import annotations

import pytest

from nova_a2a.planner import worth_planning


@pytest.mark.parametrize("request_text", [
    "Hola NOVA, ¿qué tal?" .replace(",", ""),  # greeting without the comma
    "What time is it in Tokyo?",
    "What is 17.5% of 2340",
    "Explícame qué es una base de datos vectorial",
    "thanks!",
])
def test_short_single_requests_skip_the_planner(request_text):
    assert worth_planning(request_text) is False


@pytest.mark.parametrize("request_text", [
    "Compute 2**32 and tell me the time in New York",
    "Busca vuelos a Roma y resérvame hotel",
    "Book the meeting, then email Ana",
    "1. check my calendar 2. summarise my inbox",
    "What's on today? Any emails from Ana?",
    "and now the same for Friday",
    # Long requests always plan, conjunction or not.
    "Please look into what our three main competitors announced during the "
    "last month regarding pricing changes for enterprise customers",
])
def test_anything_that_could_be_several_jobs_still_plans(request_text):
    assert worth_planning(request_text) is True


def test_gate_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("NOVA_PLANNER_GATE", "off")
    assert worth_planning("hi") is True


@pytest.mark.asyncio
async def test_planner_node_does_not_call_the_model_for_a_short_request(monkeypatch):
    from langchain_core.messages import HumanMessage

    from agent import orchestrator

    async def boom(*a, **kw):
        raise AssertionError("planner LLM should not be called")

    monkeypatch.setattr(orchestrator, "build_plan", boom)
    out = await orchestrator.planner_node({"messages": [HumanMessage(content="What time is it?")]})
    assert out["plan"] == []
