"""Where NOVA's system folder and the brain live.

``NOVA_SYS_DIR`` names the system folder; the default is ``nova-sys`` next to
the repositories. The brain is ``<sys>/brain`` and NOVA's own derived data is
``<sys>/.index``, outside the vault so an editor such as Obsidian never shows
it. None of this is inside the workspace the file tools and the code sandbox
can reach, so generated code cannot damage the brain.

Every path that comes from the API, from a link or from the model goes through
:func:`resolve_in_brain`, which refuses anything that leaves the vault --
through ``..``, an absolute path or a symlink.
"""

from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent


class OutsideBrain(ValueError):
    """A path that resolves outside the brain."""


def sys_root() -> Path:
    """NOVA's system folder, created on first use."""
    raw = os.getenv("NOVA_SYS_DIR", "").strip()
    root = Path(raw).expanduser() if raw else _REPO_ROOT.parent / "nova-sys"
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def brain_root() -> Path:
    """The vault: the folder of Markdown notes."""
    root = sys_root() / "brain"
    root.mkdir(parents=True, exist_ok=True)
    # Resolved, so a brain that is a link to another folder (an existing
    # Obsidian vault, a synced drive) is the folder every path is checked
    # against.
    return root.resolve()


def index_root() -> Path:
    """Derived, disposable data (search index, file hashes)."""
    root = sys_root() / ".index"
    root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_in_brain(path: str) -> Path:
    """Resolve a vault-relative ``path``, or raise :class:`OutsideBrain`."""
    root = brain_root()
    if "\x00" in path:
        raise OutsideBrain("That is not a path inside the brain")
    candidate = Path(path or ".")
    if candidate.is_absolute() or path.startswith("~"):
        raise OutsideBrain(f"'{path}' is not a path inside the brain")
    resolved = (root / candidate).resolve()
    if resolved != root and root not in resolved.parents:
        raise OutsideBrain(f"'{path}' is outside the brain")
    return resolved


def relative_path(path: Path) -> str:
    """The vault-relative address of ``path``, with forward slashes."""
    return path.resolve().relative_to(brain_root()).as_posix()
