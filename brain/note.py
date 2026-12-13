"""One note: a Markdown file with optional YAML front matter and wikilinks.

The format is what Obsidian reads without plugins. Front matter NOVA does not
know about is kept as it is, so a user's own properties survive a rewrite. A
note whose front matter is broken is still a note: it is read as plain text
and nothing fails.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import yaml

_FRONT_MATTER = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
#: ``[[Target]]``, ``[[Target|alias]]``, ``[[Target#heading]]``, ``![[embed]]``.
_WIKILINK = re.compile(r"!?\[\[([^\[\]|#\n]+)(?:#[^\[\]|\n]*)?(?:\|[^\[\]\n]*)?\]\]")
_FENCE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)


class NoteType(str, Enum):
    PROFILE = "profile"
    INSTRUCTIONS = "instructions"
    MEMORY = "memory"
    CONVERSATION = "conversation"
    PROJECT = "project"
    DOCUMENT = "document"
    CONTEXT = "context"
    RESOLUTION = "resolution"
    NOTE = "note"


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def extract_links(body: str) -> list[str]:
    """Targets of the wikilinks in ``body``, in order, without duplicates.

    Links inside code spans and fenced blocks are examples, not links.
    """
    seen: dict[str, None] = {}
    for match in _WIKILINK.finditer(_FENCE.sub("", body)):
        target = match.group(1).strip()
        if target:
            seen.setdefault(target, None)
    return list(seen)


@dataclass
class Note:
    """A note in the vault. ``path`` is its vault-relative address."""

    path: str
    body: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    #: Modification time seen when the note was read; ``None`` for a new note.
    mtime_ns: int | None = None

    # ── Front matter NOVA relies on ──────────────────────────────

    @property
    def id(self) -> str:
        return str(self.meta.get("id") or "")

    @property
    def type(self) -> NoteType:
        try:
            return NoteType(str(self.meta.get("type", "note")))
        except ValueError:
            return NoteType.NOTE

    @property
    def project(self) -> str | None:
        """The project area the note is in, from its path."""
        parts = self.path.split("/")
        return parts[1] if len(parts) > 2 and parts[0] == "projects" else None

    @property
    def title(self) -> str:
        if self.meta.get("title"):
            return str(self.meta["title"])
        for line in self.body.splitlines():
            if line.startswith("# "):
                return line[2:].strip()
        return self.path.rsplit("/", 1)[-1].removesuffix(".md")

    @property
    def links(self) -> list[str]:
        return extract_links(self.body)

    def stamp(self, note_type: NoteType | None = None, origin: str | None = None) -> "Note":
        """Fill in the front matter NOVA writes on its own notes."""
        self.meta.setdefault("id", str(uuid.uuid4()))
        if note_type is not None:
            self.meta["type"] = note_type.value
        self.meta.setdefault("type", NoteType.NOTE.value)
        now = _now()
        self.meta.setdefault("created", now)
        self.meta["updated"] = now
        if origin:
            self.meta["origin"] = origin
        return self

    # ── Text form ────────────────────────────────────────────────

    @classmethod
    def parse(cls, path: str, text: str, mtime_ns: int | None = None) -> "Note":
        meta: dict[str, Any] = {}
        body = text
        match = _FRONT_MATTER.match(text)
        if match:
            try:
                loaded = yaml.safe_load(match.group(1))
            except yaml.YAMLError:
                loaded = None
            if isinstance(loaded, dict):
                meta = loaded
                body = text[match.end():]
        return cls(path=path, body=body.lstrip("\n"), meta=meta, mtime_ns=mtime_ns)

    def to_text(self) -> str:
        body = self.body.rstrip("\n") + "\n"
        if not self.meta:
            return body
        front = yaml.safe_dump(
            self.meta, sort_keys=False, allow_unicode=True, default_flow_style=False
        )
        return f"---\n{front}---\n\n{body}"
