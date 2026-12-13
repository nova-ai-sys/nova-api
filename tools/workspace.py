"""The one folder NOVA's file tools may read.

``NOVA_WORKSPACE_DIR`` names it; the default is ``~/NOVA``, created on first
use. Relative paths resolve against it, and any path that resolves outside it
-- through ``..``, an absolute path or a symlink -- is refused. Without this,
a prompt injected through a web page or an email could ask the agent to read
``~/.ssh`` or NOVA's own ``.env`` and quote it back.
"""

from __future__ import annotations

import os
from pathlib import Path


class OutsideWorkspace(ValueError):
    """A path that resolves outside the workspace."""


def workspace_root() -> Path:
    raw = os.getenv("NOVA_WORKSPACE_DIR", "").strip() or "~/NOVA"
    root = Path(raw).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_in_workspace(path: str) -> Path:
    """Resolve ``path`` against the workspace, or raise :class:`OutsideWorkspace`."""
    root = workspace_root()
    candidate = Path(path or ".").expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    if resolved != root and root not in resolved.parents:
        raise OutsideWorkspace(
            f"'{path}' is outside the NOVA workspace ({root}). Only files in "
            f"that folder can be read; ask the user to copy the file there."
        )
    return resolved


def display_path(path: Path) -> str:
    """The path as the user would name it: relative to the workspace."""
    try:
        rel = path.relative_to(workspace_root())
    except ValueError:
        return str(path)
    return str(rel) if str(rel) != "." else "."
