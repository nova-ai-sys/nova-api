"""The inbox: where a routine's result arrives, read or unread, and the event stream.

Real routes, a real ``SchedulerManager`` on the per-test database; the agent is
stubbed, no model is called.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timedelta

import httpx
import pytest
import pytest_asyncio

import scheduler
from api import events
from api.main import create_app
from scheduler.manager import SchedulerManager
from scheduler.models import TaskExecution
from scheduler.store import get_db_path

INBOX = "/api/v1/inbox"


@pytest_asyncio.fixture
async def manager(monkeypatch):
    instance = SchedulerManager()
    await instance.start()
    monkeypatch.setattr(scheduler, "_instance", instance)
    yield instance
    instance.shutdown()


@pytest_asyncio.fixture
async def client(manager):
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


async def make_task(client, name="Morning digest") -> dict:
    response = await client.post(
        "/api/v1/scheduler/tasks",
        json={"name": name, "prompt": "Summarise my email", "schedule": {"kind": "daily", "time": "08:00"}},
    )
    assert response.status_code == 201, response.text
    return response.json()


def answering(monkeypatch, text: str) -> None:
    from langchain_core.messages import AIMessage

    import agent.graph

    async def run(prompt):
        return {"messages": [AIMessage(content=text)], "total_tokens": 7}

    monkeypatch.setattr(agent.graph, "run_agent_once", run)


def failing(monkeypatch) -> None:
    import agent.graph

    async def run(prompt):
        raise TimeoutError()

    monkeypatch.setattr(agent.graph, "run_agent_once", run)


@pytest.mark.asyncio
async def test_a_run_lands_in_the_inbox_whole_and_unread(client, manager, monkeypatch):
    task = await make_task(client)
    long_answer = "# Digest\n\n" + "A line of the digest. " * 300  # well past 2000 characters
    answering(monkeypatch, long_answer)
    await manager._execute_task(task["id"], task["prompt"])

    body = (await client.get(INBOX)).json()
    assert body["total"] == 1 and body["unread"] == 1
    (item,) = body["items"]
    assert item["text"] == long_answer
    assert item["task_id"] == task["id"] and item["task_name"] == "Morning digest"
    assert item["status"] == "success" and item["read"] is False
    assert item["finished_at"] and item["started_at"]

    # The run log still has its short summary, untouched.
    (logged,) = (await client.get(f"/api/v1/scheduler/tasks/{task['id']}/logs")).json()["executions"]
    assert len(logged["result_summary"]) == 2000


@pytest.mark.asyncio
async def test_a_failure_arrives_as_a_short_readable_line(client, manager, monkeypatch):
    task = await make_task(client)
    failing(monkeypatch)
    await manager._execute_task(task["id"], task["prompt"])

    (item,) = (await client.get(INBOX, params={"lang": "es"})).json()["items"]
    assert item["status"] == "error" and "tardó demasiado" in item["text"]
    (logged,) = (await client.get(f"/api/v1/scheduler/tasks/{task['id']}/logs")).json()["executions"]
    assert logged["error"] == "TimeoutError"


@pytest.mark.asyncio
async def test_unread_count_read_and_read_all(client, manager):
    task = await make_task(client)
    start = datetime(2026, 12, 13, 8, 0).astimezone()
    for n in range(3):
        await manager.store.save_execution(TaskExecution(
            id=f"run-{n}", task_id=task["id"], started_at=start + timedelta(days=n),
            finished_at=start + timedelta(days=n, seconds=5), status="success", result_text=f"Result {n}",
        ))
    await manager.store.save_execution(TaskExecution(
        id="running", task_id=task["id"], started_at=start + timedelta(days=9), status="running",
    ))

    assert (await client.get(f"{INBOX}/unread-count")).json() == {"count": 3}
    listed = (await client.get(INBOX)).json()
    assert [i["id"] for i in listed["items"]] == ["run-2", "run-1", "run-0"]  # newest first, no running run
    paged = (await client.get(INBOX, params={"limit": 1, "offset": 1})).json()
    assert [i["id"] for i in paged["items"]] == ["run-1"] and paged["total"] == 3

    assert (await client.post(f"{INBOX}/run-1/read")).status_code == 200
    assert (await client.get(f"{INBOX}/unread-count")).json() == {"count": 2}
    assert {i["id"]: i["read"] for i in (await client.get(INBOX)).json()["items"]}["run-1"] is True
    assert (await client.post(f"{INBOX}/missing/read")).status_code == 404

    assert (await client.post(f"{INBOX}/read-all")).json() == {"updated": 2}
    assert (await client.get(f"{INBOX}/unread-count")).json() == {"count": 0}


@pytest.mark.asyncio
async def test_deleting_hides_it_from_the_inbox_but_not_from_the_log(client, manager):
    task = await make_task(client)
    now = datetime.now().astimezone()
    await manager.store.save_execution(TaskExecution(
        id="gone", task_id=task["id"], started_at=now, finished_at=now, status="success", result_text="Bye",
    ))

    assert (await client.delete(f"{INBOX}/gone")).status_code == 200
    body = (await client.get(INBOX)).json()
    assert body["items"] == [] and body["unread"] == 0
    assert (await client.delete(f"{INBOX}/gone")).status_code == 404
    logs = (await client.get(f"/api/v1/scheduler/tasks/{task['id']}/logs")).json()["executions"]
    assert [e["id"] for e in logs] == ["gone"]


@pytest.mark.asyncio
async def test_finishing_a_run_publishes_an_inbox_event(client, manager, monkeypatch):
    task = await make_task(client)
    answering(monkeypatch, "Three new emails.   " + "x" * 300)
    queue = events.bus.subscribe()
    try:
        await manager._execute_task(task["id"], task["prompt"])
        event = queue.get_nowait()
    finally:
        events.bus.unsubscribe(queue)

    item = (await client.get(INBOX)).json()["items"][0]
    assert event["type"] == "inbox" and event["id"] == item["id"]
    assert event["task_name"] == "Morning digest" and event["status"] == "success"
    assert event["preview"].startswith("Three new emails. x") and len(event["preview"]) <= 120


def test_a_slow_subscriber_is_dropped_instead_of_blocking():
    bus = events.EventBus(queue_size=2)
    slow, fast = bus.subscribe(), bus.subscribe()
    for n in range(3):
        bus.publish({"type": "inbox", "n": n})
        fast.get_nowait()
    assert bus.subscriber_count == 1  # only the one that kept up
    assert [slow.get_nowait()["n"] for _ in range(2)] == [0, 1]
    assert events.is_closed(slow.get_nowait())


@pytest.mark.asyncio
async def test_event_stream_sends_published_events(manager, monkeypatch):
    """Driven at the ASGI level: the stream never ends by itself."""
    app = create_app()
    sent: list[bytes] = []
    got_event = asyncio.Event()
    disconnect = asyncio.Event()

    async def receive():
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            headers = dict(message["headers"])
            assert headers[b"content-type"].startswith(b"text/event-stream")
            assert headers[b"x-accel-buffering"] == b"no"
        elif message["type"] == "http.response.body" and message.get("body"):
            sent.append(message["body"])
            if b'"inbox"' in message["body"]:
                got_event.set()

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET",
        "scheme": "http", "path": "/api/v1/events", "raw_path": b"/api/v1/events", "query_string": b"",
        "root_path": "", "headers": [(b"host", b"localhost"), (b"origin", b"http://localhost:5173")],
        "client": ("127.0.0.1", 1), "server": ("localhost", 80),
    }
    stream = asyncio.create_task(app(scope, receive, send))
    for _ in range(100):
        if events.bus.subscriber_count:
            break
        await asyncio.sleep(0.01)
    events.publish({"type": "inbox", "id": "x", "task_name": "Digest", "status": "success", "preview": "Hi"})
    await asyncio.wait_for(got_event.wait(), timeout=2)
    disconnect.set()
    await asyncio.wait_for(stream, timeout=2)

    frames = [json.loads(chunk.decode()[len("data: "):]) for chunk in sent]
    assert frames[0] == {"type": "ping"}
    assert frames[1]["type"] == "inbox" and frames[1]["task_name"] == "Digest"
    assert events.bus.subscriber_count == 0


@pytest.mark.asyncio
async def test_old_database_gains_the_inbox_columns_and_old_runs_arrive_read(monkeypatch):
    with sqlite3.connect(get_db_path()) as db:
        db.executescript("""
            CREATE TABLE scheduled_tasks (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, prompt TEXT NOT NULL,
                trigger_type TEXT NOT NULL, trigger_args TEXT NOT NULL, enabled INTEGER DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_run_at TIMESTAMP, next_run_at TIMESTAMP
            );
            CREATE TABLE task_executions (
                id TEXT PRIMARY KEY, task_id TEXT NOT NULL, started_at TIMESTAMP NOT NULL,
                finished_at TIMESTAMP, duration_seconds REAL, status TEXT NOT NULL DEFAULT 'running',
                result_summary TEXT, error TEXT, tokens_used INTEGER
            );
            INSERT INTO scheduled_tasks (id, name, prompt, trigger_type, trigger_args)
            VALUES ('old', 'Digest', 'Summarise my email', 'cron', '{"hour": 8, "minute": 30}');
            INSERT INTO task_executions (id, task_id, started_at, finished_at, status, result_summary)
            VALUES ('old-run', 'old', '2026-12-01T08:30:00+01:00', '2026-12-01T08:30:09+01:00',
                    'success', 'Old summary');
        """)

    instance = SchedulerManager()
    await instance.start()
    monkeypatch.setattr(scheduler, "_instance", instance)
    try:
        with sqlite3.connect(get_db_path()) as db:
            columns = {row[1] for row in db.execute("PRAGMA table_info(task_executions)")}
        assert {"result_text", "read_at", "inbox_hidden_at", "result_summary"} <= columns

        transport = httpx.ASGITransport(app=create_app())
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            body = (await http.get(INBOX)).json()
            assert body["unread"] == 0
            (item,) = body["items"]
            assert item["text"] == "Old summary" and item["read"] is True and item["task_name"] == "Digest"
    finally:
        instance.shutdown()
