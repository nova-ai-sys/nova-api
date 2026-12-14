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
FIND_TO_FORGET = "find_to_forget"
FORGET = "forget"
CHAT_ONLY = frozenset({REMEMBER, SAVE_FILE, FIND_TO_FORGET, FORGET})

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


# ── Forgetting ───────────────────────────────────────────────────────
#
# "Forget that" has to remove the thing from every place NOVA could bring it
# back from: the profile, its archive, the topic memories, the write-ups of
# conversations and saved files. Finding it is a matter of judgement, so it
# takes two steps: ``find_to_forget`` lists the lines that look like it, the
# model picks the ones that really are it, and ``forget`` deletes exactly
# those. The model never names a file or a line itself, only an id this turn
# handed out, so it cannot delete anything it was not shown.

_STOPWORDS = frozenset(
    """que con por para una uno unos unas los las del como pero mas este esta esto
    eso esa ese ellos ellas sus mis tus nuestro nuestra olvida olvidate olvides
    olvidar borra borrar elimina eliminar quita quitar sobre todo algo dije dicho
    the and that this with for from about forget delete remove what told said
    you your yours mine have has had was were are not any all lo le les me te se
    mi tu su es son fue era hay muy ya de el la en un al si no ha he yo is to of in on it at""".split()
)
_ACCENTS = str.maketrans("áéíóúüñàèìòù", "aeiouunaeiou")
_MAX_CANDIDATES = 15
#: Ids handed out by find_to_forget, per chat: id → (note path, line or None
#: for the whole note).
_offered: dict[str, dict[str, tuple[str, str | None]]] = {}


def _stems(text: str) -> set[str]:
    words = re.findall(r"\w+", text.lower().translate(_ACCENTS))
    return {w[:5] for w in words if len(w) >= 2 and w not in _STOPWORDS and not w.isdigit()}


def _forgotten_file():
    from brain.paths import index_root

    return index_root() / "forgotten.json"


def _forgotten() -> set[str]:
    """Fingerprints of what the user had NOVA forget. Never the text itself."""
    import json

    try:
        data = json.loads(_forgotten_file().read_text(encoding="utf-8"))
        return set(data) if isinstance(data, list) else set()
    except (OSError, ValueError):
        return set()


def _fingerprint(line: str) -> str:
    import hashlib

    from brain.writer import _norm

    return hashlib.sha256(_norm(line).encode("utf-8")).hexdigest()[:24]


def _record_forgotten(lines: list[str]) -> None:
    import json

    known = _forgotten() | {_fingerprint(line) for line in lines if line.strip()}
    path = _forgotten_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(known)), encoding="utf-8")


def was_forgotten(line: str) -> bool:
    """True if the user had NOVA forget this line: the writer must not bring it back."""
    known = _forgotten()
    return bool(known) and _fingerprint(line) in known


def _forgettable(note: Note) -> bool:
    # Documents belong to a project's files and are removed there; the
    # project's own page is its description, not something NOVA learnt.
    return note.type not in (NoteType.DOCUMENT, NoteType.PROJECT)


def _content_lines(body: str) -> list[str]:
    out = []
    for line in body.splitlines():
        text = line.strip()
        if not text or text.startswith("#") or text.startswith("<!--") or text == "---":
            continue
        out.append(line)
    return out


@tool
async def find_to_forget(what: str) -> str:
    """First step when the user asks you to forget something ("forget that…",
    "olvida que…", "borra de tu memoria…"). `what` is what they want forgotten,
    in a few plain words. Returns the lines of your memory that may be it, each
    with an id. Then call forget with the ids of the lines that really are
    what the user meant, and only those.
    """
    if not _in_chat():
        return _NOT_IN_CHAT
    wanted = _stems(str(what))
    if not wanted:
        return "NOTHING_FOUND: say in a few plain words what should be forgotten, and call this again."
    project = current_project.get()
    vault = get_vault()

    scored: list[tuple[float, str, str | None, str]] = []
    for note in vault.notes():
        if note.project and note.project != project:
            continue  # another project's memory is out of this chat's reach
        if not _forgettable(note):
            continue
        title_hits = len(wanted & _stems(note.title)) / len(wanted)
        if note.type is NoteType.CONTEXT and title_hits >= 0.5:
            scored.append((1.0 + title_hits, note.path, None, f"the whole saved note '{note.title}'"))
        for line in _content_lines(note.body):
            hits = len(wanted & _stems(line)) / len(wanted)
            if hits >= 0.5 or (hits > 0 and len(wanted) <= 2):
                scored.append((hits, note.path, line, line.strip()))

    scored.sort(key=lambda item: -item[0])
    offered: dict[str, tuple[str, str | None]] = {}
    shown: list[str] = []
    for score, path, line, label in scored[:_MAX_CANDIDATES]:
        key = f"F{len(offered) + 1}"
        offered[key] = (path, line)
        shown.append(f"{key} [{path}] {label[:300]}")
    _offered[actions.current_session.get() or ""] = offered
    if not shown:
        return (
            "NOTHING_FOUND: nothing in your memory matches. Tell the user you had "
            "nothing stored about it, or call this again with other words."
        )
    return (
        "CANDIDATES (not deleted yet). Call forget with the ids of the lines that are "
        "what the user wants forgotten; leave out the ones about something else:\n"
        + "\n".join(shown)
    )


@tool
async def forget(ids: list[str]) -> str:
    """Second step of forgetting: delete from your memory the lines
    find_to_forget listed under these ids (e.g. ["F1", "F3"]). Only after it
    returns FORGOTTEN may you tell the user it is forgotten.
    """
    if not _in_chat():
        return _NOT_IN_CHAT
    offered = _offered.get(actions.current_session.get() or "", {})
    chosen = [offered[i] for i in dict.fromkeys(str(i).strip().upper() for i in ids or []) if i in offered]
    if not chosen:
        return "NOT_FORGOTTEN: those ids were not offered in this chat. Call find_to_forget first."

    vault = get_vault()
    by_path: dict[str, list[str]] = {}
    whole: list[str] = []
    for path, line in chosen:
        if line is None:
            whole.append(path)
        else:
            by_path.setdefault(path, []).append(line)

    removed: list[str] = []
    for path in whole:
        try:
            note = vault.read(path)
            removed.extend(_content_lines(note.body))
            vault.delete(path)
        except NoteNotFound:
            pass
    for path, lines in by_path.items():
        if path in whole:
            continue

        def edit(note: Note, lines=lines) -> None:
            body = note.body.splitlines()
            for line in lines:
                if line in body:
                    body.remove(line)
                    removed.append(line)
            note.body = "\n".join(body).rstrip("\n") + "\n"

        from brain.writer import _write_retrying

        _write_retrying(vault, path, edit)

    _record_forgotten(removed)
    _offered.pop(actions.current_session.get() or "", None)
    await get_index().sync()
    logger.info("forgotten on request", lines=len(removed), notes_deleted=len(whole))
    if not removed and not whole:
        return "NOT_FORGOTTEN: those lines had already changed. Call find_to_forget again."
    return (
        f"FORGOTTEN: {len(removed)} line(s) removed from {len(by_path) + len(whole)} note(s). "
        "Tell the user it is forgotten. Words already said in this chat stay in its "
        "history until they delete the chat."
    )


TOOLS = [remember, save_file_to_memory, find_to_forget, forget]
