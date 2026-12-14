"""NOVA's brain: a vault of linked Markdown notes.

Everything NOVA remembers lives here as plain files the user can read, edit
and open in Obsidian. SQLite keeps only what must not be in Markdown
(tokens, credentials, schedules, chats, settings), and the search index is a
cache that can be rebuilt from the vault at any time.
"""

from brain.note import Note, NoteType, extract_links
from brain.paths import OutsideBrain, brain_root, index_root, sys_root
from brain.vault import NoteConflict, NoteNotFound, Vault

__all__ = [
    "Note",
    "NoteConflict",
    "NoteNotFound",
    "NoteType",
    "OutsideBrain",
    "Vault",
    "brain_root",
    "extract_links",
    "index_root",
    "sys_root",
]
