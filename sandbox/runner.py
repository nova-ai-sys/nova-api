"""Run one piece of untrusted Python and report what it printed.

Standard library only: the sandbox image installs this file and nothing else
from NOVA, so it must not import anything from the project.

What this file does on its own is *containment of accidents*, not isolation:

- a fresh temporary directory as the working directory, deleted afterwards
- an empty environment, so no API key or token can leak into the child
- hard resource limits (CPU time, memory, file size, processes) set inside the
  child before the user's code runs, so the code cannot raise them again
- its own process group, killed as a whole on timeout, so a fork cannot
  outlive the call
- output written to files under the size limit and read back truncated, so a
  print loop cannot exhaust the parent's memory

Isolation from the machine (no network, no view of the user's files) comes
from where this runs: the ``sandbox`` container started by docker compose.
Run on the host through ``CODE_EXEC_MODE=subprocess``, the child still sees
the host's filesystem and network with the user's permissions.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass

MAX_OUTPUT_CHARS = 5000

DEFAULT_LIMITS = {
    "cpu_seconds": 30,
    # Off by default: RLIMIT_AS caps *virtual* memory, and numpy/OpenBLAS
    # reserve far more address space than they use, so any value low enough to
    # matter stops pandas from importing. The container's memory cgroup is the
    # real limit; set a number here only for subprocess mode on Linux.
    "memory_mb": None,
    "file_mb": 50,
    "processes": 64,
}

# Applied inside the child, as its first statements. Soft and hard limits are
# set to the same value, which an unprivileged process can lower but never
# raise. RLIMIT_AS is not enforced on macOS and RLIMIT_NPROC counts every
# process the user owns there, so each limit is best-effort and skipped where
# the platform refuses it; inside the Linux container all four apply.
_PRELUDE = """
import resource as _r
for _name, _value in {limits!r}:
    _lim = getattr(_r, _name, None)
    if _lim is None:
        continue
    try:
        _r.setrlimit(_lim, (_value, _value))
    except (ValueError, OSError):
        pass
del _r, _name, _value, _lim
"""

# A speed bump for subprocess mode only: it stops the model from casually
# shelling out or opening sockets, and is trivially bypassed by code that
# means to. Inside the container it is not applied, because the container
# already has no network and nothing worth reaching.
_IMPORT_GUARD = """
import builtins as _b
_orig = _b.__import__
_BLOCKED = {blocked!r}
def _guarded(name, *args, **kwargs):
    if name.split('.')[0] in _BLOCKED:
        raise ImportError(f"Import of '{{name}}' is not allowed here")
    return _orig(name, *args, **kwargs)
_b.__import__ = _guarded
del _b, _guarded
"""

BLOCKED_IMPORTS = frozenset({
    "socket", "http", "urllib", "requests", "httpx", "ftplib", "smtplib",
    "telnetlib", "xmlrpc", "webbrowser", "subprocess", "multiprocessing",
    "ctypes", "pty",
})

# Runs main.py and, on an error, prints the traceback from the user's first
# line on: the frames of this wrapper only distract the model reading it.
_RUN_MAIN = """
import runpy as _runpy, sys as _sys, traceback as _tb
try:
    _runpy.run_path('main.py', run_name='__main__')
except SystemExit:
    raise
except BaseException as _e:
    _t = _e.__traceback__
    while _t is not None and _t.tb_frame.f_code.co_filename != 'main.py':
        _t = _t.tb_next
    _tb.print_exception(type(_e), _e, _t or _e.__traceback__)
    _sys.exit(1)
"""


#: macOS's built-in sandbox (Seatbelt). Deprecated as a public tool but
#: shipped with every macOS and used by the system itself; nothing to install.
SANDBOX_EXEC = "/usr/bin/sandbox-exec"


def seatbelt_available() -> bool:
    return sys.platform == "darwin" and os.access(SANDBOX_EXEC, os.X_OK)


def _sb_path(path: str) -> str:
    """A path as an SBPL string literal."""
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


def seatbelt_profile(workdir: str, readable: list[str], hidden: list[str]) -> str:
    """The Seatbelt policy for one run.

    - no network at all, local sockets included;
    - writes only inside the run's own temporary directory;
    - nothing under the user's home or the temp folder is readable, except
      the run's directory and ``readable`` (Python itself, the workspace);
    - ``hidden`` stays unreadable even inside those (NOVA's data, its key).
    """
    def subpaths(paths):
        # Both spellings: a symlink is checked under its own path, the file
        # it points to under the resolved one.
        forms = []
        for p in paths:
            if p:
                for form in (os.path.abspath(p), os.path.realpath(p)):
                    if form not in forms:
                        forms.append(form)
        return " ".join(f"(subpath {_sb_path(p)})" for p in forms)

    home = os.path.expanduser("~")
    tmp_root = os.path.dirname(os.path.realpath(workdir))
    rules = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(deny file-write*)",
        f'(allow file-write* {subpaths([workdir])} (literal "/dev/null") (literal "/dev/zero"))',
        f"(deny file-read* {subpaths([home, tmp_root, '/Volumes'])})",
        f"(allow file-read* {subpaths([workdir, *readable])})",
    ]
    if any(hidden):
        rules.append(f"(deny file-read* {subpaths(hidden)})")
    return "\n".join(rules) + "\n"


@dataclass
class RunResult:
    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _read_capped(path: str, limit: int) -> str:
    with open(path, "rb") as fh:
        data = fh.read(limit + 1)
    text = data[:limit].decode("utf-8", errors="replace")
    if len(data) > limit:
        text += f"\n\n... (output truncated at {limit} chars)"
    return text.strip()


def run_code(
    code: str,
    *,
    timeout: int = 30,
    limits: dict | None = None,
    guard_imports: bool = False,
    extra_env: dict | None = None,
    python: str = sys.executable,
    seatbelt: dict | None = None,
) -> RunResult:
    """Run ``code`` in a fresh, limited child process and collect its output.

    ``seatbelt`` (macOS only) runs the child under :func:`seatbelt_profile`;
    it takes ``{"readable": [...], "hidden": [...]}``.
    """
    lim = {**DEFAULT_LIMITS, **(limits or {})}
    # The CPU limit backs up the wall-clock timeout for code that spins
    # without yielding; a second of slack lets the timeout fire first.
    rlimits = [
        ("RLIMIT_CPU", int(lim["cpu_seconds"]) + 1),
        ("RLIMIT_FSIZE", int(lim["file_mb"]) * 1024 * 1024),
        ("RLIMIT_NPROC", int(lim["processes"])),
    ]
    if lim["memory_mb"]:
        rlimits.append(("RLIMIT_AS", int(lim["memory_mb"]) * 1024 * 1024))
    if sys.platform == "darwin":
        # NPROC counts every process the user already runs on macOS, so any
        # value low enough to matter stops the child from starting at all.
        rlimits = [r for r in rlimits if r[0] != "RLIMIT_NPROC"]

    prelude = _PRELUDE.format(limits=rlimits)
    if guard_imports:
        prelude += _IMPORT_GUARD.format(blocked=sorted(BLOCKED_IMPORTS))

    with tempfile.TemporaryDirectory(prefix="nova-run-") as workdir:
        with open(os.path.join(workdir, "main.py"), "w", encoding="utf-8") as fh:
            fh.write(code)

        out_path = os.path.join(workdir, ".stdout")
        err_path = os.path.join(workdir, ".stderr")
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": workdir,
            "TMPDIR": workdir,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "MPLBACKEND": "Agg",
            **(extra_env or {}),
        }

        with open(out_path, "wb") as out, open(err_path, "wb") as err:
            command = [python, "-I", "-c", prelude + "\n" + _RUN_MAIN]
            if seatbelt is not None:
                profile = seatbelt_profile(
                    workdir,
                    readable=list(seatbelt.get("readable") or []),
                    hidden=list(seatbelt.get("hidden") or []),
                )
                command = [SANDBOX_EXEC, "-p", profile, *command]
            proc = subprocess.Popen(
                command,
                cwd=workdir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,
            )
            timed_out = False
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            else:
                # Anything the code forked and left running dies with it.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass

        return RunResult(
            stdout=_read_capped(out_path, MAX_OUTPUT_CHARS),
            stderr=_read_capped(err_path, MAX_OUTPUT_CHARS),
            exit_code=None if timed_out else proc.returncode,
            timed_out=timed_out,
        )
