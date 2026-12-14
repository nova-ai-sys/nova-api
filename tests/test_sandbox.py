"""execute_python: the runner's limits, and the modes that pick where it runs."""

from __future__ import annotations

import os
import sys

import httpx
import pytest

from sandbox import runner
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
    monkeypatch.setenv("NOVA_CONFIRM_ACTIONS", "off")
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


# ── Default mode, confirmation, and the macOS sandbox ──────────────


def test_the_default_is_the_macos_sandbox_where_there_is_one(monkeypatch):
    monkeypatch.delenv("CODE_EXEC_MODE", raising=False)
    monkeypatch.setattr(code_executor, "seatbelt_available", lambda: True)
    assert code_executor.get_mode() == "seatbelt"
    monkeypatch.setattr(code_executor, "seatbelt_available", lambda: False)
    assert code_executor.get_mode() == "subprocess"
    monkeypatch.setenv("CODE_EXEC_MODE", "seatbelt")
    assert code_executor.get_mode() == "disabled"


@pytest.mark.asyncio
async def test_unsandboxed_code_waits_for_the_user_and_runs_as_shown(monkeypatch):
    from agent import actions

    monkeypatch.setenv("CODE_EXEC_MODE", "subprocess")
    monkeypatch.setenv("NOVA_CONFIRM_ACTIONS", "on")
    # Registered on import; another test may have cleared the registry since.
    monkeypatch.setitem(actions._registry, "execute_python", code_executor._run_confirmed)
    out = execute_python.invoke({"code": "print(6 * 7)"})
    assert out.startswith("ACTION_PENDING_CONFIRMATION")

    [pending] = actions.list_actions()
    assert pending["tool"] == "execute_python" and pending["args"] == {"code": "print(6 * 7)"}
    done = await actions.confirm(pending["id"])
    assert done["status"] == "done" and done["result"] == "42"


def test_sandboxed_modes_do_not_ask(monkeypatch):
    monkeypatch.setenv("NOVA_CONFIRM_ACTIONS", "on")
    assert not code_executor.needs_confirmation("seatbelt")
    assert not code_executor.needs_confirmation("sandbox")
    assert code_executor.needs_confirmation("subprocess")
    monkeypatch.setenv("NOVA_CONFIRM_ACTIONS", "off")
    assert not code_executor.needs_confirmation("subprocess")


seatbelt_only = pytest.mark.skipif(
    not code_executor.seatbelt_available(), reason="needs macOS sandbox-exec"
)


@seatbelt_only
def test_seatbelt_runs_code_without_network(monkeypatch):
    monkeypatch.setenv("CODE_EXEC_MODE", "seatbelt")
    code = (
        "import socket, urllib.parse\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 80), timeout=3)\n"
        "    print('NETWORK OPEN')\n"
        "except OSError:\n"
        "    print('no network')\n"
    )
    assert execute_python.invoke({"code": code}) == "no network"


@seatbelt_only
def test_seatbelt_hides_files_outside_the_workspace(monkeypatch, tmp_path):
    monkeypatch.setenv("CODE_EXEC_MODE", "seatbelt")
    outside = tmp_path / "outside.txt"
    outside.write_text("private")
    inside = tmp_path / "workspace" / "data.txt"
    inside.parent.mkdir(exist_ok=True)
    inside.write_text("shared")
    home = os.path.expanduser("~")
    code = (
        "import os\n"
        f"print(open({str(inside)!r}).read())\n"
        f"for path in ({str(outside)!r},):\n"
        "    try:\n"
        "        open(path).read(); print('READ', path)\n"
        "    except OSError:\n"
        "        print('hidden')\n"
        "try:\n"
        f"    os.listdir({home!r}); print('HOME OPEN')\n"
        "except OSError:\n"
        "    print('home hidden')\n"
        "try:\n"
        f"    open({str(tmp_path / 'written.txt')!r}, 'w'); print('WROTE OUTSIDE')\n"
        "except OSError:\n"
        "    print('read-only')\n"
        "open('mine.txt', 'w').write('ok'); print(open('mine.txt').read())\n"
    )
    out = execute_python.invoke({"code": code})
    assert out.split() == ["shared", "hidden", "home", "hidden", "read-only", "ok"]
    assert not (tmp_path / "written.txt").exists()


# --- Windows: no ``resource``, no process groups by signal, a different env ---


class _FakeProc:
    """Stands in for the child so the Windows branch runs on any machine."""

    def __init__(self, *, hang: bool = False):
        self.pid = 4242
        self.returncode = None if hang else 0
        self.hang = hang
        self.killed = False

    def wait(self, timeout=None):
        if self.hang and not self.killed and timeout is not None:
            raise runner.subprocess.TimeoutExpired("python", timeout)
        if self.returncode is None:
            self.returncode = 1
        return self.returncode

    def kill(self):
        self.killed = True


def _as_windows(monkeypatch, proc):
    calls = {"popen": [], "run": []}

    def fake_popen(command, **kwargs):
        calls["popen"].append((command, kwargs))
        return proc

    def fake_run(command, **kwargs):
        calls["run"].append(command)
        proc.killed = True
        return runner.subprocess.CompletedProcess(command, 0)

    def no_killpg(*_args):  # pragma: no cover - failing is the assertion
        raise AssertionError("os.killpg does not exist on Windows")

    monkeypatch.setattr(runner.os, "name", "nt")
    monkeypatch.setattr(runner.sys, "platform", "win32")
    monkeypatch.setenv("SYSTEMROOT", r"C:\Windows")
    monkeypatch.setattr(runner.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    monkeypatch.setattr(runner.os, "killpg", no_killpg)
    return calls


def test_windows_run_uses_a_process_group_and_a_usable_env(monkeypatch):
    calls = _as_windows(monkeypatch, _FakeProc())
    python = r"C:\Python313\python.exe"
    result = run_code("print(1)", timeout=5, python=python)

    assert result.exit_code == 0 and not result.timed_out
    (command, kwargs), = calls["popen"]
    assert "start_new_session" not in kwargs
    assert kwargs["creationflags"] == runner._CREATE_NEW_PROCESS_GROUP
    env = kwargs["env"]
    assert env["SYSTEMROOT"] == r"C:\Windows"
    assert env["PATH"].split(";")[0] == os.path.dirname(os.path.abspath(python))
    assert "/usr/bin" not in env["PATH"]
    assert env["TEMP"] == env["TMP"] == kwargs["cwd"]
    # No resource limits are passed to a prelude that could not apply them.
    assert "RLIMIT" not in command[-1]
    # A successful run is not an error, even if the tree is already gone.
    assert calls["run"][0][:4] == ["taskkill", "/T", "/F", "/PID"]


def test_windows_timeout_kills_the_tree(monkeypatch):
    proc = _FakeProc(hang=True)
    calls = _as_windows(monkeypatch, proc)
    result = run_code("while True: pass", timeout=1, python=r"C:\Python313\python.exe")

    assert result.timed_out and result.exit_code is None
    assert calls["run"] == [["taskkill", "/T", "/F", "/PID", "4242"]]
    assert proc.killed


def test_windows_without_taskkill_falls_back_to_kill(monkeypatch):
    proc = _FakeProc(hang=True)
    _as_windows(monkeypatch, proc)

    def no_taskkill(*_args, **_kwargs):
        raise FileNotFoundError("taskkill")

    monkeypatch.setattr(runner.subprocess, "run", no_taskkill)
    result = run_code("while True: pass", timeout=1, python=r"C:\Python313\python.exe")
    assert result.timed_out
    assert proc.killed


def test_prelude_runs_where_there_is_no_resource_module():
    # Python as on Windows: importing ``resource`` fails, the code still runs.
    blocker = (
        "import sys\n"
        "class _NoResource:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'resource':\n"
        "            raise ImportError('no resource here')\n"
        "sys.meta_path.insert(0, _NoResource())\n"
        "sys.modules.pop('resource', None)\n"
    )
    prelude = runner._PRELUDE.format(limits=[("RLIMIT_CPU", 5)])
    done = runner.subprocess.run(
        [sys.executable, "-I", "-c", blocker + prelude + "print('ran')"],
        capture_output=True, text=True, timeout=30,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ran"


# --- what the model is told about where its code runs ---


@pytest.mark.parametrize(
    ("mode", "confirm", "says", "never"),
    [
        ("sandbox", "on", "isolated", "user's computer"),
        ("seatbelt", "on", "no network", "isolated from this computer"),
        ("subprocess", "on", "after the user confirms", "isolated"),
        ("subprocess", "off", "with its network and files", "confirms"),
    ],
)
def test_tool_description_is_true_for_the_mode(monkeypatch, mode, confirm, says, never):
    monkeypatch.setenv("CODE_EXEC_MODE", mode)
    monkeypatch.setenv("NOVA_CONFIRM_ACTIONS", confirm)
    monkeypatch.setattr(code_executor, "seatbelt_available", lambda: True)
    tool = code_executor.tool_for_mode()
    assert tool.name == "execute_python"
    last = tool.description.rsplit("\n", 1)[-1]
    assert says in last and never not in last
    assert "isolated environment without network" not in tool.description
    # The same object every turn, so the schemas the model sees do not change.
    assert code_executor.tool_for_mode() is tool


def test_system_prompt_does_not_promise_a_sandbox():
    from agent import nodes

    line = next(x for x in nodes.SYSTEM_PROMPT.splitlines() if "execute_python" in x)
    assert "sandbox" not in line and "isolated" not in line
