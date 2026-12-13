"""execute_python: the runner's limits, and the modes that pick where it runs."""

from __future__ import annotations

import os

import httpx
import pytest

from sandbox.runner import run_code
from tools import code_executor
from tools.code_executor import execute_python


def test_runs_code_and_returns_stdout():
    result = run_code("print(6 * 7)", timeout=10)
    assert result.stdout == "42"
    assert result.exit_code == 0
    assert not result.timed_out


def test_environment_is_empty_so_secrets_cannot_leak(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    result = run_code("import os; print(sorted(os.environ))", timeout=10)
    assert "ANTHROPIC_API_KEY" not in result.stdout
    assert "sk-secret" not in result.stdout


def test_runs_in_a_throwaway_directory():
    result = run_code("import os; print(os.getcwd())", timeout=10)
    assert result.stdout != os.getcwd()
    assert "nova-run-" in result.stdout


def test_timeout_kills_the_child_and_says_so():
    result = run_code("while True: pass", timeout=1)
    assert result.timed_out
    assert result.exit_code is None


def test_timeout_kills_forked_children_too():
    code = (
        "import os, time\n"
        "if os.fork() == 0:\n"
        "    time.sleep(60)\n"
        "else:\n"
        "    print(os.getpid(), flush=True)\n"
        "    time.sleep(60)\n"
    )
    result = run_code(code, timeout=1)
    assert result.timed_out
    pgid = int(result.stdout)
    with pytest.raises(ProcessLookupError):
        os.killpg(pgid, 0)


def test_output_flood_is_truncated():
    result = run_code("print('x' * 1_000_000)", timeout=10)
    assert len(result.stdout) < 6000
    assert "truncated" in result.stdout


def test_import_guard_blocks_networking_in_subprocess_mode():
    result = run_code("import socket", timeout=10, guard_imports=True)
    assert result.exit_code != 0
    assert "not allowed" in result.stderr


def test_tool_reports_errors_from_the_code(monkeypatch):
    monkeypatch.setenv("CODE_EXEC_MODE", "subprocess")
    out = execute_python.invoke({"code": "raise ValueError('boom')"})
    assert "ValueError: boom" in out
    assert "[exit code: 1]" in out


def test_disabled_mode_runs_nothing(monkeypatch):
    monkeypatch.setenv("CODE_EXEC_MODE", "disabled")
    assert "disabled" in execute_python.invoke({"code": "print(1)"})
    assert not code_executor.is_enabled()


def test_unknown_mode_is_treated_as_disabled(monkeypatch):
    monkeypatch.setenv("CODE_EXEC_MODE", "yolo")
    assert code_executor.get_mode() == "disabled"


def test_sandbox_mode_posts_to_the_sandbox(monkeypatch):
    monkeypatch.setenv("CODE_EXEC_MODE", "sandbox")
    monkeypatch.setenv("NOVA_SANDBOX_URL", "http://sandbox.test:8080/")
    seen = {}

    def fake_post(url, json, timeout):
        seen["url"], seen["json"] = url, json
        return httpx.Response(
            200,
            json={"stdout": "hi", "stderr": "", "exit_code": 0, "timed_out": False},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(code_executor.httpx, "post", fake_post)
    assert execute_python.invoke({"code": "print('hi')"}) == "hi"
    assert seen["url"] == "http://sandbox.test:8080/run"
    assert seen["json"]["code"] == "print('hi')"


def test_sandbox_down_is_explained_not_raised(monkeypatch):
    monkeypatch.setenv("CODE_EXEC_MODE", "sandbox")

    def fake_post(*a, **kw):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(code_executor.httpx, "post", fake_post)
    out = execute_python.invoke({"code": "print(1)"})
    assert "not reachable" in out


def test_traceback_starts_at_the_users_code():
    result = run_code("x = 1\nraise KeyError('k')", timeout=10)
    assert result.exit_code == 1
    assert 'File "main.py", line 2' in result.stderr
    assert "runpy" not in result.stderr
