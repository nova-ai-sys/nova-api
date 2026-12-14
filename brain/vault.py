"""The vault: reading, writing and linking the notes on disk.

The files are the source of truth and the user may change them at any moment,
from Obsidian or any editor. So every write is atomic, and a note is never
overwritten if the file changed after NOVA read it: the caller gets a
:class:`NoteConflict` and decides what to do with the newer version on disk.
"""

from __future__ import annotations

import errno
import os
import tempfile
from pathlib import Path
from typing import Any, Iterator

import structlog

from brain.note import Note, NoteType
from brain.paths import OutsideBrain, brain_root, relative_path, resolve_in_brain

logger = structlog.stdlib.get_logger(__name__)

#: Top-level areas of the brain. ``projects/<name>/`` holds one area per project.
LAYOUT = ("memories", "conversations", "projects", "context", "reviews")
PROFILE = "profile.md"
INSTRUCTIONS = "instructions.md"

_PROFILE_SEED = (
    "# Profile\n\n"
    "What NOVA knows about you. NOVA reads this in every chat and updates it as\n"
    "it learns; edit it freely.\n"
)
_INSTRUCTIONS_SEED = (
    "# Instructions\n\n"
    "Write here how you want NOVA to behave. NOVA follows this in every chat.\n"
)


class NoteNotFound(LookupError):
    """No note at that path."""


class NoteConflict(RuntimeError):
    """The file changed on disk after it was read."""


def _is_hidden(rel: Path) -> bool:
    return any(part.startswith(".") for part in rel.parts)


class Vault:
    """Access to the notes of the brain."""

    def __init__(self) -> None:
        self.root = brain_root()

    # ── Layout ───────────────────────────────────────────────────

    def ensure_layout(self) -> None:
        """Create the areas and the two always-on notes if they are missing."""
        for area in LAYOUT:
            (self.root / area).mkdir(exist_ok=True)
        for name, seed, kind in (
            (PROFILE, _PROFILE_SEED, NoteType.PROFILE),
            (INSTRUCTIONS, _INSTRUCTIONS_SEED, NoteType.INSTRUCTIONS),
        ):
            if not (self.root / name).exists():
                self.write(Note(path=name, body=seed).stamp(kind))

    # ── Reading ──────────────────────────────────────────────────

    def exists(self, path: str) -> bool:
        return self._file(path).is_file()

    def read(self, path: str) -> Note:
        file = self._file(path)
        try:
            stat = file.stat()
            text = file.read_text(encoding="utf-8", errors="replace")
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            raise NoteNotFound(path) from None
        except OSError as exc:
            if exc.errno == errno.ENAMETOOLONG:
                raise NoteNotFound(path) from None
            raise
        return Note.parse(relative_path(file), text, mtime_ns=stat.st_mtime_ns)

    def stat(self, path: str) -> tuple[int, int]:
        """``(modified, size)`` of a note, cheap enough to ask of every note."""
        try:
            info = self._file(path).stat()
        except (FileNotFoundError, NotADirectoryError):
            raise NoteNotFound(path) from None
        return info.st_mtime_ns, info.st_size

    def paths(self, project: str | None = None) -> Iterator[str]:
        """Vault-relative paths of every note, optionally of one project area."""
        base = self.root if project is None else resolve_in_brain(f"projects/{project}")
        if not base.is_dir():
            return
        for file in sorted(base.rglob("*.md")):
            rel = file.relative_to(self.root)
            # Hidden folders are an editor's own (.obsidian, .trash); a symlink
            # could point outside the vault.
            if _is_hidden(rel) or file.is_symlink() or not file.is_file():
                continue
            yield rel.as_posix()

    def notes(self, project: str | None = None) -> Iterator[Note]:
        for path in self.paths(project):
            try:
                yield self.read(path)
            except NoteNotFound:  # deleted while listing
                continue
            except Exception:  # noqa: BLE001
                # One unreadable file (no permission, a broken name) must not
                # hide every other note.
                logger.warning("brain note unreadable", path=path, exc_info=True)
                continue

    # ── Writing ──────────────────────────────────────────────────

    def write(self, note: Note, *, force: bool = False) -> Note:
        """Save ``note`` atomically.

        Unless ``force`` is set, refuses to replace a file that is not the
        version the note was read from: one that changed since, or one that
        appeared where a new note was about to be created.
        """
        file = self._file(note.path)
        if not force:
            current = self._mtime(file)
            if current != note.mtime_ns:
                raise NoteConflict(note.path)
        file.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=file.parent, prefix=".nova-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(note.to_text())
            os.replace(tmp, file)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        note.mtime_ns = file.stat().st_mtime_ns
        note.path = relative_path(file)
        return note

    def delete(self, path: str) -> None:
        file = self._file(path)
        try:
            file.unlink()
        except FileNotFoundError:
            raise NoteNotFound(path) from None

    def rename(self, path: str, new_path: str) -> Note:
        source, target = self._file(path), self._file(new_path)
        if not source.is_file():
            raise NoteNotFound(path)
        if target.exists():
            raise NoteConflict(new_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, target)
        return self.read(new_path)

    # ── Links ────────────────────────────────────────────────────

    def graph(self, project: str | None = None) -> dict[str, list[dict[str, Any]]]:
        """Nodes and edges for the graph view.

        With ``project``, the graph holds that project's notes plus the notes
        they link to. A link resolves by path first, then by a file name that
        is unique in the vault; anything else is left out as unresolved.
        """
        every = list(self.notes())
        by_path = {note.path: note for note in every}
        by_stem: dict[str, list[str]] = {}
        for note in every:
            stem = note.path.rsplit("/", 1)[-1].removesuffix(".md").lower()
            by_stem.setdefault(stem, []).append(note.path)

        def resolve(target: str) -> str | None:
            wanted = target.strip().removesuffix(".md")
            if f"{wanted}.md" in by_path:
                return f"{wanted}.md"
            matches = by_stem.get(wanted.rsplit("/", 1)[-1].lower(), [])
            return matches[0] if len(matches) == 1 else None

        sources = [n for n in every if project is None or n.project == project]
        edges: list[dict[str, Any]] = []
        included = {note.path for note in sources}
        for note in sources:
            for target in note.links:
                resolved = resolve(target)
                if resolved and resolved != note.path:
                    edges.append({"source": note.path, "target": resolved})
                    included.add(resolved)
        # A project's notes hang from the project itself, so its documents and
        # conversations form one cluster even when nothing links them by hand.
        linked = {(e["source"], e["target"]) for e in edges}
        for note in sources:
            hub = f"projects/{note.project}/project.md" if note.project else None
            if hub and hub in by_path and note.path != hub:
                if (hub, note.path) not in linked and (note.path, hub) not in linked:
                    edges.append({"source": hub, "target": note.path})
                    included.add(hub)
        nodes = [
            {
                "id": path,
                "title": by_path[path].title,
                "type": by_path[path].type.value,
                "project": by_path[path].project,
            }
            for path in sorted(included)
        ]
        return {"nodes": nodes, "edges": edges}

    # ── Helpers ──────────────────────────────────────────────────

    def _file(self, path: str) -> Path:
        if not path.endswith(".md"):
            raise OutsideBrain(f"'{path}' is not a Markdown note")
        file = resolve_in_brain(path)
        if _is_hidden(file.relative_to(self.root)):
            raise OutsideBrain(f"'{path}' is in a hidden folder")
        return file

    @staticmethod
    def _mtime(file: Path) -> int | None:
        try:
            return file.stat().st_mtime_ns
        except FileNotFoundError:
            return None
