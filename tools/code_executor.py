"""Python code execution tool for the NOVA agent.

Where the code runs is chosen by ``CODE_EXEC_MODE``:

- ``sandbox`` -- POST it to the sandbox container (``NOVA_SANDBOX_URL``),
  which has no network, no view of the host and a read-only copy of the
  workspace. The docker compose default.
- ``seatbelt`` -- macOS only: run it on this machine inside macOS's built-in
  sandbox (``sandbox-exec``, nothing to install): no network, nothing under
  the home folder readable except Python and the workspace, and writes only
  to a throwaway directory. **The default on macOS.**
- ``subprocess`` -- run it on this machine through :mod:`sandbox.runner`:
  resource limits, an empty environment and a throwaway directory, but the
  user's own filesystem and network. The default elsewhere (Linux and
  Windows have no sandbox that works without installing something), so
  each run waits for the user's confirmation, like an action on a service
  (``agent/actions.py``), unless ``NOVA_CONFIRM_ACTIONS=off``.
- ``disabled`` -- the tool is not offered to the model at all.

The self-healing loop is the agent loop itself: a failed run comes back as the
tool result, and the model writes a corrected version on its next step.
"""

from __future__ import annotations

import asyncio
import os
import site
import sys
from pathlib import Path

import httpx
import structlog
from langchain_core.tools import tool

from agent import actions
from sandbox.runner import RunResult, run_code, seatbelt_available
from tools.workspace import workspace_root

logger = structlog.stdlib.get_logger(__name__)

MODES = ("sandbox", "seatbelt", "subprocess", "disabled")

#: The name pending code runs are recorded under (see ``agent/actions.py``).
CONFIRM_TOOL = "execute_python"


def default_mode() -> str:
    """The safest mode that works here without installing anything."""
    return "seatbelt" if seatbelt_available() else "subprocess"


def get_mode() -> str:
    mode = os.getenv("CODE_EXEC_MODE", "").strip().lower() or default_mode()
    if mode == "auto":
        mode = default_mode()
    if mode not in MODES:
        logger.warning("unknown CODE_EXEC_MODE, disabling code execution", mode=mode)
        return "disabled"
    if mode == "seatbelt" and not seatbelt_available():
        logger.warning("CODE_EXEC_MODE=seatbelt needs macOS; disabling code execution")
        return "disabled"
    return mode


def needs_confirmation(mode: str | None = None) -> bool:
    """Code running unsandboxed on this machine waits for the user's say-so."""
    return (mode or get_mode()) == "subprocess" and actions.gate_enabled()


def is_enabled() -> bool:
    return get_mode() != "disabled"


def _get_timeout() -> int:
    try:
        return max(1, int(os.getenv("CODE_EXEC_TIMEOUT", "30")))
    except ValueError:
        return 30


def _run_in_sandbox(code: str, timeout: int) -> RunResult:
    url = os.getenv("NOVA_SANDBOX_URL", "http://sandbox:8080").rstrip("/")
    resp = httpx.post(
        f"{url}/run",
        json={"code": code, "timeout": timeout},
        # The sandbox enforces the timeout; this only bounds a dead socket.
        timeout=timeout + 15,
    )
    resp.raise_for_status()
    return RunResult(**resp.json())


def _seatbelt_policy() -> dict:
    """What a seatbelt run may read beyond its own directory, and what never."""
    readable = {
        p for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, *site.getsitepackages())
    }
    # The folder Python is installed in, so the chain of symlinks a venv's
    # interpreter goes through (uv: cpython-3.13-... -> cpython-3.13.18-...)
    # can be followed.
    readable.add(os.path.dirname(os.path.realpath(sys.base_prefix)))
    readable.add(str(workspace_root()))
    from connections.crypto import key_dir

    project = Path(__file__).resolve().parent.parent
    hidden = [
        str(project / "data"),
        str(project / ".env"),
        str(key_dir()),
        os.getenv("NOVA_SYS_DIR", ""),
        os.getenv("NOVA_SETTINGS_PATH", ""),
    ]
    return {"readable": sorted(readable), "hidden": [h for h in hidden if h]}


def _run_here(code: str, mode: str, timeout: int) -> RunResult:
    """Run on this machine: in the macOS sandbox, or as a plain subprocess."""
    seatbelt = _seatbelt_policy() if mode == "seatbelt" else None
    return run_code(
        code,
        timeout=timeout,
        # The import guard is a speed bump for unsandboxed runs only.
        guard_imports=seatbelt is None,
        extra_env={"NOVA_WORKSPACE": str(workspace_root())},
        seatbelt=seatbelt,
    )


def _format(result: RunResult, timeout: int) -> str:
    if result.timed_out:
        parts = [f"Error: Code execution timed out after {timeout} seconds."]
        if result.stdout:
            parts.append(f"[partial stdout]\n{result.stdout}")
        return "\n\n".join(parts)

    parts: list[str] = []
    if result.stdout:
        parts.append(result.stdout)
    if result.stderr:
        parts.append(f"[stderr]\n{result.stderr}")
    if result.exit_code not in (0, None):
        parts.append(f"[exit code: {result.exit_code}]")
    return "\n\n".join(parts) or "(no output)"


@tool
def execute_python(code: str) -> str:
    """Execute Python code and return what it printed.

    Use this tool when:
    - The user asks you to run, execute, or test Python code
    - You need a calculation that needs real code, not just arithmetic
    - You need to analyse data in a file from the user's workspace

    The code runs in an isolated environment without network access. numpy,
    pandas, matplotlib, scipy and openpyxl are available. The user's
    workspace is readable at the path in the NOVA_WORKSPACE environment
    variable when it is set. Print whatever you want to see. If execution
    fails, read the error and send corrected code.

    Args:
        code: The Python code to execute.

    Returns:
        The stdout/stderr output of the execution, or an error message.
    """
    mode = get_mode()
    if mode == "disabled":
        return "Code execution is disabled (CODE_EXEC_MODE=disabled)."
    if not code.strip():
        return "Error: No code provided to execute."

    if needs_confirmation(mode):
        # Unsandboxed: the code could reach the network and every file the
        # user can. It runs once they confirm, exactly as written here.
        return actions.defer(CONFIRM_TOOL, {"code": code})

    return _execute(code, mode)


def _execute(code: str, mode: str) -> str:
    timeout = _get_timeout()
    try:
        if mode == "sandbox":
            result = _run_in_sandbox(code, timeout)
        else:
            result = _run_here(code, mode, timeout)
    except httpx.HTTPError as exc:
        logger.error("sandbox unreachable", error=str(exc))
        return (
            "Error: the code sandbox is not reachable, so the code did not run. "
            "Tell the user to start it (docker compose up sandbox)."
        )
    except Exception as exc:  # pragma: no cover - defensive
        logger.error("code execution failed", error=str(exc))
        return f"Error executing code: {exc}"

    return _format(result, timeout)


async def _run_confirmed(code: str) -> str:
    """What confirming a pending code run does: run it, as it was shown."""
    mode = get_mode()
    if mode == "disabled":
        return "Code execution is disabled (CODE_EXEC_MODE=disabled)."
    return await asyncio.to_thread(_execute, code, mode)


actions.register(CONFIRM_TOOL, _run_confirmed)
