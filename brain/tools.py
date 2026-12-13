"""Tools that let NOVA put something in its memory when the user asks.

Without them the only way anything reached the brain was the write-up of a
conversation gone quiet, so "remember this" got a cheerful "saved!" and
nothing was written. These write at once, and say exactly what they wrote.

They are for a conversation with a person: an automation or another agent
does not get to rewrite what NOVA knows about the user.
"""

from __future__ import annotations

import re

import structlog
from langchain_core.tools import tool

from agent import actions
from brain.note import Note, NoteType
from brain.projects import slugify
from brain.scrub import scrub
from brain.service import current_project, get_index, get_vault
from brain.vault import PROFILE, NoteNotFound

logger = structlog.stdlib.get_logger(__name__)

REMEMBER = "remember"
SAVE_FILE = "save_file_to_memory"
CHAT_ONLY = frozenset({REMEMBER, SAVE_FILE})

_NOT_IN_CHAT = "NOT_AVAILABLE_HERE: memory can only be changed while chatting with the user."
_FILES_MARK = "[Attached files]\n"
_FILE_HEADER = re.compile(r"^--- (.+) ---$")
#: A whole file is reference material, far too long for the profile.
_MAX_FACT = 400


def _in_chat() -> bool:
    return actions.current_origin.get() == "chat"


def attachments(message: str) -> dict[str, str]:
    """The files attached to a chat message, by name (the web UI's format)."""
    if not message.startswith(_FILES_MARK):
        return {}
    body = message[len(_FILES_MARK):]
    end = body.rfind("\n\n[Message]\n")
    if end >= 0:
        body = body[:end]
    files: dict[str, list[str]] = {}
    current: str | None = None
    previous = ""
    for line in body.split("\n"):
        header = _FILE_HEADER.match(line)
        if header and (current is None or previous == ""):
            current = header.group(1)
            files[current] = []
        elif current is not None:
            files[current].append(line)
        previous = line
    return {name: "\n".join(lines).strip() for name, lines in files.items()}


@tool
async def remember(fact: str) -> str:
    """Save one short fact about the user in your memory, so every future chat
    knows it: a preference, their name, where they work, a decision. Use it
    when the user asks you to remember something or tells you something about
    themselves worth keeping. One fact per call, one sentence, in the user's
    language. For a whole attached file use save_file_to_memory instead.
    """
    from brain.writer import LEARNT_HEADING, _NOT_A_FACT, _append_lines, _norm, _write_retrying

    if not _in_chat():
        return _NOT_IN_CHAT
    fact = scrub(" ".join(str(fact).split()))[:_MAX_FACT].strip(" -")
    if not fact:
        return "NOT_SAVED: there was nothing to remember."
    if _NOT_A_FACT.search(fact):
        return (
            "NOT_SAVED: a fact is one plain sentence, without links, code or "
            "formatting. Say it in plain words and try again."
        )
    vault = get_vault()
    added = False

    def edit(note: Note) -> None:
        nonlocal added
        known = {_norm(line) for line in note.body.splitlines() if line.strip()}
        if _norm(fact) in known:
            return
        added = True
        note.body = _append_lines(note.body, LEARNT_HEADING, [fact])
        note.stamp(NoteType.PROFILE)

    _write_retrying(vault, PROFILE, edit)
    await get_index().sync()
    logger.info("fact remembered on request", added=added)
    if not added:
        return "ALREADY_KNOWN: this is already in the profile. Tell the user you already had it."
    return f"SAVED in the user's profile (profile.md): {fact}"


@tool
async def save_file_to_memory(file_name: str, title: str = "") -> str:
    """Keep a file the user attached to THIS message in your memory, so you can
    look things up in it in any future chat. Use it when the user attaches a
    file and asks you to remember, save or keep it (their CV, a profile, a
    brief, notes). `file_name` is the attachment's name; `title` is an
    optional short title. The file is stored as a note the user can read and
    edit in the Brain.
    """
    if not _in_chat():
        return _NOT_IN_CHAT
    files = attachments(actions.current_message.get())
    if not files:
        return (
            "NOT_SAVED: no file is attached to the user's last message. Ask "
            "them to attach it again in the message where they ask you to save it."
        )
    wanted = str(file_name).strip().lower()
    match = next((name for name in files if name.lower() == wanted), None)
    if match is None and len(files) == 1:
        match = next(iter(files))
    if match is None:
        return f"NOT_SAVED: no attachment is called {file_name!r}. Attached: {', '.join(files)}."
    text = scrub(files[match]).strip()
    if not text:
        return f"NOT_SAVED: {match} has no text in it."

    vault = get_vault()
    stem = match.rsplit(".", 1)[0]
    name = " ".join(str(title).split())[:90] or stem
    project = current_project.get()
    folder = f"projects/{project}/notes" if project else "context"
    base = slugify(name)
    path = f"{folder}/{base}.md"
    counter = 2
    while True:
        try:
            existing = vault.read(path)
        except NoteNotFound:
            break
        if existing.body.strip().endswith(text[-200:].strip()):
            return f"ALREADY_SAVED as {path}. Tell the user it was already in the brain."
        path = f"{folder}/{base}-{counter}.md"
        counter += 1

    note = Note(path=path, body=f"# {name}\n\n{text}\n", meta={"title": name, "source_file": match})
    vault.write(note.stamp(NoteType.CONTEXT, origin="chat-attachment"))
    await get_index().sync()
    logger.info("attachment saved to the brain", path=path, chars=len(text))
    return (
        f"SAVED in the brain as the note {path} ({len(text):,} characters). It will be "
        "recalled in future chats when it is relevant, and the user can read and edit it "
        "in the Brain. If it holds key facts about the user that every chat should know "
        "(name, role, preferences), also call remember for the three or four most important ones."
    )


TOOLS = [remember, save_file_to_memory]
