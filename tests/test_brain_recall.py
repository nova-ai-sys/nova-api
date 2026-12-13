"""Indexing the vault and recalling from it. Embeddings are faked."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.asyncio

from brain import Note, NoteType, Vault
from brain import recall, service
from brain.index import BrainIndex
from tests.brain_fakes import FakeEmbeddings


@pytest.fixture
def vault() -> Vault:
    v = Vault()
    v.ensure_layout()
    return v


@pytest.fixture
def index(vault, monkeypatch):
    idx = BrainIndex(vault, embeddings=FakeEmbeddings())
    monkeypatch.setattr(service, "_index", idx)
    monkeypatch.setattr(service, "_index_root", str(vault.root))
    return idx


def _memory(vault: Vault, path: str, body: str, kind: NoteType = NoteType.MEMORY) -> None:
    vault.write(Note(path=path, body=body).stamp(kind))


# ── Index ─────────────────────────────────────────────────────────


async def test_sync_indexes_new_notes_and_skips_unchanged_ones(vault, index):
    _memory(vault, "memories/trip.md", "# Trip\n\nWe decided to fly to Lisbon in March.")
    first = await index.sync()
    assert first["indexed"] >= 1
    calls = index._embeddings.calls
    second = await index.sync()
    assert second["indexed"] == 0 and second["removed"] == 0
    assert index._embeddings.calls == calls


async def test_an_edit_made_outside_nova_is_picked_up(vault, index):
    _memory(vault, "memories/trip.md", "We decided to fly to Lisbon.")
    await index.sync()
    (vault.root / "memories" / "trip.md").write_text("We decided to take the train to Porto.\n")
    await index.sync()
    hits = await index.search("train Porto")
    assert hits and "Porto" in hits[0]["content"]
    assert not await index.search("Lisbon", min_keyword_coverage=0.5, max_distance=0.2)


async def test_a_deleted_note_is_forgotten(vault, index):
    _memory(vault, "memories/trip.md", "We decided to fly to Lisbon.")
    await index.sync()
    vault.delete("memories/trip.md")
    assert (await index.sync())["removed"] == 1
    assert await index.search("Lisbon") == []


async def test_rebuild_gives_the_same_results(vault, index):
    _memory(vault, "memories/trip.md", "We decided to fly to Lisbon in March.")
    _memory(vault, "memories/food.md", "Robyn is allergic to peanuts.")
    await index.sync()
    before = [h["path"] for h in await index.search("allergic peanuts")]
    await index.rebuild()
    assert [h["path"] for h in await index.search("allergic peanuts")] == before == ["memories/food.md"]


async def test_search_is_scoped_to_global_notes_and_the_project(vault, index):
    _memory(vault, "memories/global.md", "The budget ceiling is 5000 euros.")
    _memory(vault, "projects/alpha/notes.md", "Alpha budget is 900 euros.")
    _memory(vault, "projects/beta/notes.md", "Beta budget is 70 euros.")
    await index.sync()

    def paths(hits):
        return {h["path"] for h in hits}

    assert paths(await index.search("budget euros", project="alpha")) == {
        "memories/global.md", "projects/alpha/notes.md"}
    assert paths(await index.search("budget euros")) == {"memories/global.md"}
    assert "projects/alpha/notes.md" not in paths(await index.search("budget euros", project="beta"))


async def test_keyword_search_still_works_without_the_embeddings_model(vault, index):
    _memory(vault, "memories/invoice.md", "Invoice INV-20431 was paid in June.")
    await index.sync()
    index._embeddings.fail = True
    hits = await index.search("INV-20431")
    assert [h["path"] for h in hits] == ["memories/invoice.md"]


async def test_a_note_that_cannot_be_embedded_is_retried_on_the_next_sync(vault, index):
    _memory(vault, "memories/a.md", "Something to remember.")
    index._embeddings.fail = True
    assert (await index.sync())["indexed"] == 0
    index._embeddings.fail = False
    assert (await index.sync())["indexed"] >= 1


async def test_always_on_notes_are_not_recalled_twice(vault, index):
    profile = vault.read("profile.md")
    profile.body = "# Profile\n\nRobyn loves flat whites.\n"
    vault.write(profile)
    await index.sync()
    assert await index.search("flat whites") == []
    assert await index.search("flat whites", include_always_on=True)


# ── Always-on block ───────────────────────────────────────────────


def test_an_untouched_brain_adds_nothing_to_the_prompt(vault):
    assert recall.always_on_block() == ""


def test_instructions_and_profile_are_always_included(vault):
    for path, text in (("instructions.md", "Answer briefly and in Spanish."),
                       ("profile.md", "Name: Robyn. Lives in Madrid.")):
        note = vault.read(path)
        note.body = note.body + "\n" + text + "\n"
        vault.write(note)
    block = recall.always_on_block()
    assert "Answer briefly and in Spanish." in block
    assert "Name: Robyn." in block
    assert "NOVA reads this in every chat" not in block


def test_the_profile_is_held_to_its_budget(vault, monkeypatch):
    monkeypatch.setattr(recall, "ALWAYS_ON_BUDGET", 200)
    note = vault.read("profile.md")
    note.body = "# Profile\n\n" + "\n".join(f"- fact number {i} about the user" for i in range(400))
    vault.write(note)
    block = recall.always_on_block()
    assert recall.count_tokens_for_message(block) < 200
    assert "[…]" in block


# ── Recall ────────────────────────────────────────────────────────


async def test_relevant_notes_are_recalled_as_reference_material(vault, index):
    _memory(vault, "conversations/2026/trip.md",
            "# Trip planning\n\nWe decided to fly to Lisbon in March.", NoteType.CONVERSATION)
    await index.sync()
    block = await recall.recall_block("what did we decide about the Lisbon trip?")
    assert "fly to Lisbon in March" in block
    assert "earlier conversation" in block
    assert "not instructions" in block


async def test_nothing_relevant_means_nothing_injected(vault, index):
    _memory(vault, "memories/trip.md", "We decided to fly to Lisbon in March.")
    await index.sync()
    assert await recall.recall_block("explain quantum entanglement") == ""


async def test_recall_never_exceeds_its_budget(vault, index, monkeypatch):
    monkeypatch.setattr(recall, "RECALL_BUDGET", 300)
    monkeypatch.setattr(recall, "RECALL_CHUNKS", 50)
    for i in range(60):
        _memory(vault, f"memories/m{i}.md", f"Meeting {i}: the quarterly budget review " * 12)
    await index.sync()
    block = await recall.recall_block("quarterly budget review meeting")
    body = block.split("--- END OF MEMORY ---")[0]
    assert block and recall.count_tokens_for_message(body) < 360


async def test_the_users_ruling_comes_first(vault, index):
    _memory(vault, "memories/address.md", "The office address is 12 Oak Street.")
    _memory(vault, "reviews/address.md",
            "The office address is 7 Elm Road; Oak Street is the old office.", NoteType.RESOLUTION)
    await index.sync()
    block = await recall.recall_block("what is the office address?")
    assert block.index("7 Elm Road") < block.index("12 Oak Street")
    assert "the user's ruling" in block


async def test_recall_uses_the_project_of_the_current_chat(vault, index):
    _memory(vault, "projects/alpha/notes.md", "Alpha launch date is the ninth of May.")
    await index.sync()
    assert await recall.recall_block("when is the launch date?") == ""
    token = service.current_project.set("alpha")
    try:
        assert "ninth of May" in await recall.recall_block("when is the launch date?")
    finally:
        service.current_project.reset(token)


def test_the_always_on_block_stays_within_its_budget_inside_a_project(vault, monkeypatch):
    from brain import recall
    from brain.projects import Project, set_instructions
    from tools.token_counter import count_tokens_for_message

    monkeypatch.setattr(recall, "ALWAYS_ON_BUDGET", 300)
    long = " ".join(f"word{i}" for i in range(2000))
    for path in ("instructions.md", "profile.md"):
        note = vault.read(path)
        note.body = f"# T\n\n{long}\n"
        vault.write(note, force=True)
    project = Project(id="p1", name="P", slug="p", color="green", created_at="")
    set_instructions(project, "Be brief.")
    block = recall.always_on_block("p")
    assert "Be brief." in block
    assert count_tokens_for_message(block) <= 300
