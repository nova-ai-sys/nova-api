"""What the brain writes after a conversation, forgets on request, and reviews."""

from __future__ import annotations

import io
import json
import sqlite3

import pytest

from brain import Note, NoteType, Vault
from brain import documents, migrate, projects, recall, review, service, writer
from brain.index import BrainIndex
from brain.scrub import REDACTED, scrub
from tests.brain_fakes import FakeEmbeddings, FakeLLM

pytestmark = pytest.mark.asyncio


@pytest.fixture
def vault() -> Vault:
    v = Vault()
    v.ensure_layout()
    return v


@pytest.fixture(autouse=True)
def index(vault, monkeypatch):
    idx = BrainIndex(vault, embeddings=FakeEmbeddings())
    monkeypatch.setattr(service, "_index", idx)
    monkeypatch.setattr(service, "_index_root", str(vault.root))
    monkeypatch.setattr(review, "schedule_check", lambda path: None)
    return idx


CHAT = [
    {"role": "user", "content": "I'm Robyn. Always answer me briefly."},
    {"role": "assistant", "content": "Understood."},
    {"role": "user", "content": "Let's plan the Lisbon trip. We fly on the 3rd of March."},
    {"role": "assistant", "content": "Noted: flying to Lisbon on 3 March."},
]

WRITE_UP = json.dumps({
    "title": "Lisbon trip",
    "summary": "Robyn planned a trip to Lisbon.",
    "decisions": ["Fly to Lisbon on 3 March."],
    "profile": ["Is called Robyn.", "Prefers brief answers."],
    "memories": [{"topic": "Lisbon trip", "fact": "The flight is on 3 March."}],
})


# ── Scrubbing ─────────────────────────────────────────────────────


@pytest.mark.parametrize("secret", [
    "sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWx",
    "ghp_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789",
    "AKIAIOSFODNN7EXAMPLE",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV",
    "Bearer abcdefghijklmnopqrstuvwxyz012345",
])
async def test_credentials_are_never_written(secret):
    assert secret not in scrub(f"my key is {secret} ok")


async def test_passwords_in_plain_words_are_redacted():
    assert scrub("the wifi password is hunter2pass") == f"the wifi password is {REDACTED}"
    assert scrub("mi contraseña es Secreta123") == f"mi contraseña es {REDACTED}"
    assert scrub("We fly on 3 March.") == "We fly on 3 March."


# ── Writing a conversation up ─────────────────────────────────────


async def test_a_conversation_becomes_a_note_with_summary_and_decisions(vault):
    note = await writer.remember_conversation("s1", CHAT, llm=FakeLLM(WRITE_UP))
    assert note is not None and note.type is NoteType.CONVERSATION
    assert note.meta["origin"] == "s1"
    assert "Robyn planned a trip to Lisbon." in note.body
    assert "- Fly to Lisbon on 3 March." in note.body
    # A summary, never the transcript.
    assert "Always answer me briefly" not in note.body


async def test_profile_and_topic_notes_are_updated_and_linked(vault):
    note = await writer.remember_conversation("s1", CHAT, llm=FakeLLM(WRITE_UP))
    profile = vault.read("profile.md").body
    assert "- Is called Robyn." in profile and "- Prefers brief answers." in profile
    topic = vault.read("memories/lisbon-trip.md")
    assert "The flight is on 3 March." in topic.body
    edges = {(e["source"], e["target"]) for e in vault.graph()["edges"]}
    assert (note.path, "memories/lisbon-trip.md") in edges
    assert ("memories/lisbon-trip.md", note.path) in edges
    assert ("profile.md", note.path) in edges


async def test_what_was_learnt_shows_up_in_the_next_chat(vault):
    await writer.remember_conversation("s1", CHAT, llm=FakeLLM(WRITE_UP))
    always = recall.always_on_block()
    assert "Prefers brief answers." in always
    assert "[[" not in always
    assert "3 March" in await recall.recall_block("when is the Lisbon flight?")


async def test_writing_the_same_chat_twice_updates_one_note_without_duplicates(vault):
    first = await writer.remember_conversation("s1", CHAT, llm=FakeLLM(WRITE_UP))
    second = await writer.remember_conversation("s1", CHAT, llm=FakeLLM(WRITE_UP))
    assert first.path == second.path
    assert vault.read("profile.md").body.count("Is called Robyn.") == 1
    assert vault.read("memories/lisbon-trip.md").body.count("3 March") == 1


async def test_lines_the_user_wrote_are_never_touched(vault):
    profile = vault.read("profile.md")
    profile.body = "# Profile\n\nI am Robyn and I live in Madrid.\n\n## Work\n\n- Teacher\n"
    vault.write(profile)
    await writer.remember_conversation("s1", CHAT, llm=FakeLLM(WRITE_UP))
    body = vault.read("profile.md").body
    assert "I am Robyn and I live in Madrid." in body and "- Teacher" in body
    assert body.index("## Work") < body.index(writer.LEARNT_HEADING)


async def test_short_chats_and_unreadable_answers_write_nothing(vault):
    before = set(vault.paths())
    assert await writer.remember_conversation("s1", CHAT[:1], llm=FakeLLM(WRITE_UP)) is None
    assert await writer.remember_conversation("s1", CHAT, llm=FakeLLM("sorry, I cannot")) is None
    assert set(vault.paths()) == before


async def test_secrets_in_a_write_up_are_redacted(vault):
    leaked = json.dumps({
        "title": "Keys", "summary": "The user shared sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWx.",
        "decisions": [], "profile": ["Their password is hunter2pass"], "memories": [],
    })
    await writer.remember_conversation("s1", CHAT, llm=FakeLLM(leaked))
    text = "\n".join(n.to_text() for n in vault.notes())
    assert "sk-ant-api03" not in text and "hunter2pass" not in text


async def test_a_project_chat_is_filed_in_the_project(vault):
    project = await projects.create_project("Viaje a Lisboa")
    note = await writer.remember_conversation("s1", CHAT, project=project.slug, llm=FakeLLM(WRITE_UP))
    assert note.project == "viaje-a-lisboa"
    assert vault.exists("projects/viaje-a-lisboa/memories/lisbon-trip.md")


async def test_old_learnt_lines_move_to_an_archive(vault, monkeypatch):
    monkeypatch.setattr(writer, "MAX_LEARNT_LINES", 3)
    for i in range(5):
        reply = json.dumps({"title": f"T{i}", "summary": "s", "decisions": [],
                            "profile": [f"Fact number {i} about the user."], "memories": []})
        await writer.remember_conversation(f"s{i}", CHAT, llm=FakeLLM(reply))
    profile = vault.read("profile.md").body
    assert "Fact number 4" in profile and "Fact number 0" not in profile
    assert "Fact number 0" in vault.read("memories/profile-archive.md").body


# ── Forgetting ────────────────────────────────────────────────────


async def test_forgetting_a_chat_removes_its_note_and_what_was_learnt(vault):
    await writer.remember_conversation("keep", CHAT, llm=FakeLLM(json.dumps({
        "title": "Other", "summary": "Other chat.", "decisions": [],
        "profile": ["Lives in Madrid."], "memories": []})))
    note = await writer.remember_conversation("s1", CHAT, llm=FakeLLM(WRITE_UP))
    assert await writer.forget_conversation("s1") >= 1
    assert not vault.exists(note.path)
    profile = vault.read("profile.md").body
    assert "Is called Robyn." not in profile and "Lives in Madrid." in profile
    assert not vault.exists("memories/lisbon-trip.md")
    assert await recall.recall_block("when is the Lisbon flight?") == ""


async def test_forgetting_an_unknown_chat_is_harmless(vault):
    assert await writer.forget_conversation("never-existed") == 0


# ── Review panel ──────────────────────────────────────────────────


def _contradiction(n: int = 1) -> str:
    return json.dumps({"contradictions": [{
        "passage": n, "subject": "office", "attribute": "address",
        "statement_value": "7 Elm Road", "passage_value": "12 Oak Street",
        "same_time": True, "relation": "contradiction", "newer": "unknown",
        "summary": "The office is at Oak Street or at Elm Road.",
    }]})


async def _two_addresses(vault, index):
    vault.write(Note(path="memories/office.md", body="# Office\n\n- The office address is 12 Oak Street.\n").stamp(NoteType.MEMORY))
    vault.write(Note(path="memories/move.md", body="# Move\n\n- The office address is 7 Elm Road.\n").stamp(NoteType.MEMORY))
    await index.sync()


async def test_two_contradicting_notes_open_one_review_with_both_sources(vault, index):
    await _two_addresses(vault, index)
    assert await review.check_note("memories/move.md", llm=FakeLLM(_contradiction())) == 1
    [item] = await review.list_reviews("open")
    assert {s["path"] for s in item["sources"]} == {"memories/office.md", "memories/move.md"}
    assert await review.count_open() == 1


async def test_the_same_two_notes_checked_from_the_other_side_ask_only_once(vault, index):
    await _two_addresses(vault, index)
    assert await review.check_note("memories/move.md", llm=FakeLLM(_contradiction())) == 1
    assert await review.check_note("memories/office.md", llm=FakeLLM(_contradiction())) == 0
    assert await review.count_open() == 1


async def test_no_contradiction_no_review(vault, index):
    await _two_addresses(vault, index)
    assert await review.check_note("memories/move.md", llm=FakeLLM('{"contradictions": []}')) == 0
    assert await review.list_reviews() == []


async def test_the_users_ruling_is_saved_and_outranks_the_data(vault, index):
    await _two_addresses(vault, index)
    await review.check_note("memories/move.md", llm=FakeLLM(_contradiction()))
    [item] = await review.list_reviews("open")
    resolved = await review.resolve(item["id"], "We moved in May: Elm Road is right.")
    assert resolved["status"] == "resolved" and await review.count_open() == 0
    [ruling] = [n for n in vault.notes() if n.type is NoteType.RESOLUTION]
    assert "Elm Road is right." in ruling.body
    assert set(ruling.meta["overrides"]) == {"memories/office.md", "memories/move.md"}
    block = await recall.recall_block("what is the office address?")
    assert block.index("Elm Road is right.") < block.index("12 Oak Street")
    # Settling it twice changes nothing and is not an error.
    again = await review.resolve(item["id"], "Something else.")
    assert again["status"] == "resolved" and "Elm Road" in again["comment"]


async def test_a_long_ruling_never_presents_the_rejected_claim_as_the_ruling(vault, index):
    await _two_addresses(vault, index)
    await review.check_note("memories/move.md", llm=FakeLLM(_contradiction()))
    [item] = await review.list_reviews("open")
    await review.resolve(item["id"], "Elm Road is right. " + "We moved in May after the lease ended. " * 30)
    [ruling] = [n for n in vault.notes() if n.type is NoteType.RESOLUTION]
    assert "12 Oak Street" not in ruling.body
    hits = await index.search("office address", k=10, include_always_on=True)
    assert all("12 Oak Street" not in h["content"] for h in hits if h["type"] == "resolution")


async def test_a_settled_contradiction_is_not_raised_again(vault, index):
    await _two_addresses(vault, index)
    await review.check_note("memories/move.md", llm=FakeLLM(_contradiction()))
    [item] = await review.list_reviews("open")
    await review.dismiss(item["id"])
    assert await review.check_note("memories/move.md", llm=FakeLLM(_contradiction())) == 0
    assert await review.count_open() == 0


async def test_a_wild_answer_from_the_model_opens_nothing(vault, index):
    await _two_addresses(vault, index)
    for reply in ("not json", '{"contradictions": [{"passage": 99, "summary": "x"}]}',
                  '{"contradictions": [{"passage": "one"}]}', '{"contradictions": [{"passage": 0}]}'):
        assert await review.check_note("memories/move.md", llm=FakeLLM(reply)) == 0


# ── Projects and documents ────────────────────────────────────────


async def test_projects_get_their_own_area_and_unique_folders(vault):
    a = await projects.create_project("Tesis")
    b = await projects.create_project("Tesis")
    assert (a.slug, b.slug) == ("tesis", "tesis-2")
    assert vault.read("projects/tesis/project.md").type is NoteType.PROJECT
    projects.set_instructions(a, "Cite every source.")
    assert projects.get_instructions("tesis") == "Cite every source."
    token = service.current_project.set("tesis")
    try:
        assert "Cite every source." in recall.always_on_block()
    finally:
        service.current_project.reset(token)
    assert "Cite every source." not in recall.always_on_block()


async def test_renaming_a_project_renames_its_note_and_keeps_its_instructions(vault):
    project = await projects.create_project("Tesis")
    projects.set_instructions(project, "Cite every source.")
    await projects.update_project(project.id, name="Doctorado")
    note = vault.read("projects/tesis/project.md")
    assert note.meta["title"] == "Doctorado"
    assert note.body.startswith("# Doctorado")
    assert projects.get_instructions("tesis") == "Cite every source."


async def test_a_chat_belongs_to_at_most_one_project(vault):
    a = await projects.create_project("A")
    b = await projects.create_project("B")
    await projects.set_session_project("s1", a.id)
    await projects.set_session_project("s1", b.id)
    assert (await projects.session_project("s1")).id == b.id
    await projects.set_session_project("s1", None)
    assert await projects.session_project("s1") is None
    with pytest.raises(projects.ProjectNotFound):
        await projects.set_session_project("s1", "nope")


async def test_deleting_a_project_keeps_or_forgets_its_notes(vault):
    keep = await projects.create_project("Keep")
    drop = await projects.create_project("Drop")
    await projects.delete_project(keep.id)
    await projects.delete_project(drop.id, forget=True)
    assert vault.exists("projects/keep/project.md")
    assert not (vault.root / "projects" / "drop").exists()


def _docx(text: str) -> bytes:
    import docx

    document = docx.Document()
    document.add_heading("Report", level=1)
    document.add_paragraph(text)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Item", "Cost"
    table.cell(1, 0).text, table.cell(1, 1).text = "Hotel", "420"
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _xlsx() -> bytes:
    import openpyxl

    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Budget"
    sheet.append(["Item", "Cost"])
    sheet.append(["Flights", 310])
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def _pptx() -> bytes:
    from pptx import Presentation

    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = "Roadmap"
    slide.placeholders[1].text = "Launch in the autumn"
    buffer = io.BytesIO()
    deck.save(buffer)
    return buffer.getvalue()


async def test_office_files_are_read(vault):
    assert "Hotel" in documents.extract_text("r.docx", _docx("The trip costs 730 euros."))
    assert "## Report" in documents.extract_text("r.docx", _docx("x"))
    assert "| Flights | 310 |" in documents.extract_text("b.xlsx", _xlsx())
    assert "Launch in the autumn" in documents.extract_text("d.pptx", _pptx())
    assert "| a | b |" in documents.extract_text("t.csv", b"a;b\n1;2\n")


async def test_unreadable_files_are_refused(vault):
    for name, data in (("virus.exe", b"MZ"), ("empty.txt", b"   "), ("broken.docx", b"not a zip")):
        with pytest.raises(documents.UnsupportedDocument):
            documents.extract_text(name, data)


async def test_a_document_is_kept_as_text_in_its_project_only(vault, tmp_path):
    alpha = await projects.create_project("Alpha")
    beta = await projects.create_project("Beta")
    data = _docx("The trip costs 730 euros in total.")
    doc = await documents.add_document(alpha, "Trip report.docx", data)
    assert doc["status"] == "ready" and doc["size"] == len(data) and doc["chunks"] >= 1
    assert doc["note_path"] == "projects/alpha/documents/trip-report.md"
    # Only Markdown and NOVA's index exist: no copy of the original anywhere.
    stored = [p for p in (tmp_path / "nova-sys").rglob("*") if p.is_file() and p.suffix == ".docx"]
    assert stored == []
    assert [d["name"] for d in documents.list_documents(alpha)] == ["Trip report.docx"]
    assert documents.list_documents(beta) == []

    token = service.current_project.set("alpha")
    try:
        assert "730 euros" in await recall.recall_block("how much does the trip cost?")
    finally:
        service.current_project.reset(token)
    token = service.current_project.set("beta")
    try:
        assert await recall.recall_block("how much does the trip cost?") == ""
    finally:
        service.current_project.reset(token)
    assert await recall.recall_block("how much does the trip cost?") == ""

    assert await documents.delete_document(alpha, doc["id"]) is True
    assert documents.list_documents(alpha) == []


async def test_two_documents_with_the_same_name_do_not_collide(vault):
    project = await projects.create_project("Alpha")
    a = await documents.add_document(project, "notes.txt", b"first version")
    b = await documents.add_document(project, "notes.txt", b"second version")
    assert a["note_path"] != b["note_path"]


# ── Migration ─────────────────────────────────────────────────────


def _seed_old_memory(path: str) -> None:
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE facts (id INTEGER PRIMARY KEY, key TEXT UNIQUE, value TEXT,
            source_session TEXT, confidence REAL, updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE episodes (id INTEGER PRIMARY KEY, session_id TEXT UNIQUE, summary TEXT,
            key_topics TEXT, message_count INTEGER, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE documents (id TEXT PRIMARY KEY, name TEXT, file_type TEXT, size_bytes INTEGER,
            chunk_count INTEGER, status TEXT, error_message TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
        INSERT INTO facts (key, value) VALUES ('user_name', 'Robyn'), ('preferred_language', 'Spanish');
        INSERT INTO episodes (session_id, summary, key_topics, created_at)
            VALUES ('abc:1', 'Talked about the thesis deadline.', '["thesis", "deadline"]', '2026-09-14 10:00:00');
        INSERT INTO documents (id, name, file_type, size_bytes, status) VALUES ('d1', 'cv.txt', 'txt', 12, 'ready');
    """)
    db.commit()
    db.close()


async def test_old_memory_is_moved_into_the_brain_once(vault, tmp_path, monkeypatch):
    from memory.database import get_db_path

    _seed_old_memory(get_db_path())
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "d1.txt").write_text("Robyn is a data engineer.")
    monkeypatch.setattr(migrate, "_UPLOADS_DIR", uploads)

    assert await migrate.run() == {"facts": 2, "episodes": 1, "documents": 1}

    profile = vault.read("profile.md").body
    assert "user name: Robyn" in profile and "preferred language: Spanish" in profile
    [episode] = [n for n in vault.notes() if n.type is NoteType.CONVERSATION]
    assert "thesis deadline" in episode.body and episode.meta["origin"] == "abc:1"
    [general] = await projects.list_projects()
    assert general.name == "General"
    assert [d["name"] for d in documents.list_documents(general)] == ["cv.txt"]

    tables = {r[0] for r in sqlite3.connect(get_db_path()).execute("SELECT name FROM sqlite_master")}
    assert not tables & {"facts", "episodes", "documents"}
    assert await migrate.run() == {}


async def test_a_secret_inside_a_document_is_not_stored(vault):
    from brain.scrub import REDACTED

    project = await projects.create_project("Keys")
    secret = "ghp_" + "a1B2c3D4e5" * 4
    doc = await documents.add_document(project, "deploy.txt", f"Token: {secret}\nRun at noon.".encode())
    body = vault.read(doc["note_path"]).body
    assert secret not in body and REDACTED in body and "Run at noon." in body


async def test_scrubbing_is_precise():
    for text in (
        "The secret is that she never liked him.",
        "La clave es practicar cada dia.",
        "The mountain pass is beautiful in May.",
        "token = client.fetch_token(url)",
        "password: required for the portal",
        "We fly on 3 March.",
    ):
        assert scrub(text) == text
    for text, secret in (
        ("password hunter2secret", "hunter2secret"),
        ("my password is: hunter2secret", "hunter2secret"),
        ("pwd=abc12345", "abc12345"),
        ("key sk_live_" + "4eC39HqLyjWDarjtT1zdp7dc", "4eC39HqLyjWDarjtT1zdp7dc"),
        ("postgres://admin:S3cretPass@db.internal/app", "S3cretPass"),
        ("refresh 1//0gAbCdEfGhIjKlMnOpQrStUvWx", "0gAbCdEfGhIjKlMnOpQrStUvWx"),
        ("aws_secret_access_key = wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "wJalrXUtnFEMI"),
        ("Authorization: Basic dXNlcjpwYXNzd29yZDEyMw==", "dXNlcjpwYXNzd29yZDEyMw"),
    ):
        assert secret not in scrub(text), text



async def test_one_exchange_is_enough_to_be_written_up(vault):
    note = await writer.remember_conversation("s-short", CHAT[:2], llm=FakeLLM(WRITE_UP))
    assert note is not None and note.path.startswith("conversations/")
