"""Python code execution tool for the NOVA agent.

Where the code runs is chosen by ``CODE_EXEC_MODE``:

- ``sandbox`` -- POST it to the sandbox container (``NOVA_SANDBOX_URL``),
  which has no network, no view of the host and a read-only copy of the
  workspace. The default under docker compose, and the only mode that
  isolates anything.
- ``subprocess`` -- run it on this machine through :mod:`sandbox.runner`:
  resource limits, an empty environment and a throwaway directory, but the
  user's own filesystem and network. Fine for a trusted single-user setup;
  NOVA logs a warning at startup so the choice is never silent.
- ``disabled`` -- the tool is not offered to the model at all.

The self-healing loop is the agent loop itself: a failed run comes back as the
tool result, and the model writes a corrected version on its next step.
"""

from __future__ import annotations

import os

import httpx
import structlog
from langchain_core.tools import tool

from sandbox.runner import RunResult, run_code
from tools.workspace import workspace_root

logger = structlog.stdlib.get_logger(__name__)

MODES = ("sandbox", "subprocess", "disabled")


def get_mode() -> str:
    mode = os.getenv("CODE_EXEC_MODE", "subprocess").strip().lower()
    if mode not in MODES:
        logger.warning("unknown CODE_EXEC_MODE, disabling code execution", mode=mode)
        return "disabled"
    return mode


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

    timeout = _get_timeout()
    try:
        if mode == "sandbox":
            result = _run_in_sandbox(code, timeout)
        else:
            result = run_code(
                code,
                timeout=timeout,
                guard_imports=True,
                extra_env={"NOVA_WORKSPACE": str(workspace_root())},
            )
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
