"""Process-wide access to the vault and its index, and the current project.

The index is opened lazily and only once; the vault is cheap and stateless.
``current_project`` carries the project of the chat being answered, so recall
and the tools scope themselves without it being threaded through the graph.
"""

from __future__ import annotations

from contextvars import ContextVar

import structlog

from brain.index import BrainIndex
from brain.paths import brain_root
from brain.vault import Vault

logger = structlog.stdlib.get_logger(__name__)

#: Slug of the project the current chat belongs to, or ``None``.
current_project: ContextVar[str | None] = ContextVar("nova_brain_project", default=None)

_index: BrainIndex | None = None
_index_root: str | None = None


def get_vault() -> Vault:
    vault = Vault()
    vault.ensure_layout()
    return vault


def get_index() -> BrainIndex:
    """The shared index, reopened if the brain moved (tests, settings)."""
    global _index, _index_root
    root = str(brain_root())
    if _index is None or _index_root != root:
        _index = BrainIndex(get_vault())
        _index_root = root
    return _index


def reset() -> None:
    """Forget the cached index (tests)."""
    global _index, _index_root
    _index = None
    _index_root = None
