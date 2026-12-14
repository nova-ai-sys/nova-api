"""The brain's storage layer: notes, links and safe writes.

No model and no index here; only files in a temporary ``NOVA_SYS_DIR``.
"""

from __future__ import annotations

import os

import pytest

from brain import (
    Note,
    NoteConflict,
    NoteNotFound,
    NoteType,
    OutsideBrain,
    Vault,
    brain_root,
    extract_links,
    index_root,
)


@pytest.fixture
def vault() -> Vault:
    v = Vault()
    v.ensure_layout()
    return v


# ── Paths ─────────────────────────────────────────────────────────


def test_brain_lives_in_the_system_folder(tmp_path):
    assert brain_root() == (tmp_path / "nova-sys" / "brain").resolve()


def test_index_is_kept_outside_the_vault():
    assert brain_root() not in index_root().parents


@pytest.mark.parametrize(
    "path",
    ["../outside.md", "memories/../../outside.md", "/etc/passwd.md", "~/secret.md"],
)
def test_paths_outside_the_brain_are_refused(vault, path):
    with pytest.raises(OutsideBrain):
        vault.read(path)
    with pytest.raises(OutsideBrain):
        vault.write(Note(path=path, body="x"))


def test_a_symlink_cannot_lead_out_of_the_brain(vault, tmp_path):
    secret = tmp_path / "secret.md"
    secret.write_text("token")
    os.symlink(secret, vault.root / "memories" / "link.md")
    with pytest.raises(OutsideBrain):
        vault.read("memories/link.md")
    assert "memories/link.md" not in list(vault.paths())


def test_only_markdown_notes_are_addressable(vault):
    with pytest.raises(OutsideBrain):
        vault.write(Note(path="memories/run.sh", body="x"))


def test_hidden_folders_are_not_part_of_the_brain(vault):
    (vault.root / ".obsidian").mkdir()
    (vault.root / ".obsidian" / "workspace.md").write_text("x")
    assert all(not p.startswith(".") for p in vault.paths())
    with pytest.raises(OutsideBrain):
        vault.read(".obsidian/workspace.md")


# ── Notes ─────────────────────────────────────────────────────────


def test_layout_creates_the_areas_and_the_always_on_notes(vault):
    for area in ("memories", "conversations", "projects", "context", "reviews"):
        assert (vault.root / area).is_dir()
    assert vault.read("profile.md").type is NoteType.PROFILE
    assert vault.read("instructions.md").type is NoteType.INSTRUCTIONS


def test_layout_never_replaces_what_the_user_wrote(vault):
    note = vault.read("profile.md")
    note.body = "# Profile\n\nI am Robyn.\n"
    vault.write(note)
    vault.ensure_layout()
    assert "I am Robyn." in vault.read("profile.md").body


def test_a_note_round_trips_with_its_front_matter(vault):
    saved = vault.write(
        Note(path="memories/coffee.md", body="# Coffee\n\nLikes flat whites.\n").stamp(
            NoteType.MEMORY, origin="session-1"
        )
    )
    loaded = vault.read("memories/coffee.md")
    assert loaded.id == saved.id and loaded.id
    assert loaded.type is NoteType.MEMORY
    assert loaded.meta["origin"] == "session-1"
    assert loaded.title == "Coffee"
    assert loaded.body == "# Coffee\n\nLikes flat whites.\n"


def test_front_matter_nova_does_not_know_survives_a_rewrite(vault):
    (vault.root / "memories" / "mine.md").write_text(
        "---\ntags: [a, b]\naliases: Mío\n---\n\nHola\n", encoding="utf-8"
    )
    note = vault.read("memories/mine.md")
    vault.write(note.stamp())
    again = vault.read("memories/mine.md")
    assert again.meta["tags"] == ["a", "b"]
    assert again.meta["aliases"] == "Mío"
    assert again.id


def test_broken_front_matter_is_read_as_a_plain_note(vault):
    (vault.root / "memories" / "broken.md").write_text("---\n: [unclosed\n---\nBody\n")
    note = vault.read("memories/broken.md")
    assert note.meta == {}
    assert "Body" in note.body
    assert note.type is NoteType.NOTE


def test_a_plain_file_without_front_matter_is_a_note(vault):
    (vault.root / "context" / "cv.md").write_text("My CV\n")
    note = vault.read("context/cv.md")
    assert note.title == "cv" and note.id == ""
    assert note.to_text() == "My CV\n"


def test_project_comes_from_the_path(vault):
    vault.write(Note(path="projects/thesis/notes/plan.md", body="x"))
    assert vault.read("projects/thesis/notes/plan.md").project == "thesis"
    assert vault.read("profile.md").project is None
    assert list(vault.paths(project="thesis")) == ["projects/thesis/notes/plan.md"]


def test_missing_note(vault):
    with pytest.raises(NoteNotFound):
        vault.read("memories/nope.md")
    with pytest.raises(NoteNotFound):
        vault.delete("memories/nope.md")


# ── Safe writes ───────────────────────────────────────────────────


def test_an_edit_made_outside_nova_is_not_overwritten(vault):
    note = vault.read("profile.md")
    file = vault.root / "profile.md"
    file.write_text("# Profile\n\nEdited in Obsidian.\n")
    os.utime(file, ns=(note.mtime_ns + 10**9, note.mtime_ns + 10**9))

    note.body = "NOVA's stale version"
    with pytest.raises(NoteConflict):
        vault.write(note)
    assert "Edited in Obsidian." in file.read_text()


def test_a_new_note_does_not_replace_an_existing_file(vault):
    vault.write(Note(path="memories/a.md", body="first"))
    with pytest.raises(NoteConflict):
        vault.write(Note(path="memories/a.md", body="second"))
    assert vault.read("memories/a.md").body == "first\n"


def test_a_note_can_be_written_twice_in_a_row(vault):
    note = vault.write(Note(path="memories/a.md", body="one"))
    note.body = "two"
    vault.write(note)
    assert vault.read("memories/a.md").body == "two\n"


def test_writes_leave_no_temporary_files(vault):
    vault.write(Note(path="memories/a.md", body="x"))
    assert [p.name for p in (vault.root / "memories").iterdir()] == ["a.md"]


def test_rename_keeps_the_note_and_refuses_to_clobber(vault):
    vault.write(Note(path="memories/a.md", body="x").stamp())
    vault.write(Note(path="memories/b.md", body="y"))
    with pytest.raises(NoteConflict):
        vault.rename("memories/a.md", "memories/b.md")
    moved = vault.rename("memories/a.md", "projects/p/a.md")
    assert moved.project == "p" and not vault.exists("memories/a.md")


# ── Links ─────────────────────────────────────────────────────────


def test_wikilinks_are_extracted():
    body = (
        "See [[Coffee]], [[projects/thesis/plan|the plan]] and [[Coffee#Beans]].\n"
        "![[diagram]]\n"
        "`[[not a link]]`\n```\n[[nor this]]\n```\n"
    )
    assert extract_links(body) == ["Coffee", "projects/thesis/plan", "diagram"]


def test_graph_resolves_links_by_path_and_by_unique_name(vault):
    vault.write(Note(path="memories/coffee.md", body="# Coffee"))
    vault.write(Note(path="projects/thesis/plan.md", body="[[coffee]] and [[profile]]"))
    vault.write(Note(path="memories/trip.md", body="[[projects/thesis/plan]] [[ghost]]"))
    graph = vault.graph()
    edges = {(e["source"], e["target"]) for e in graph["edges"]}
    assert edges == {
        ("projects/thesis/plan.md", "memories/coffee.md"),
        ("projects/thesis/plan.md", "profile.md"),
        ("memories/trip.md", "projects/thesis/plan.md"),
    }
    node = next(n for n in graph["nodes"] if n["id"] == "projects/thesis/plan.md")
    assert node == {
        "id": "projects/thesis/plan.md",
        "title": "plan",
        "type": "note",
        "project": "thesis",
    }


def test_an_ambiguous_name_is_not_guessed(vault):
    vault.write(Note(path="memories/plan.md", body="a"))
    vault.write(Note(path="projects/p/plan.md", body="b"))
    vault.write(Note(path="memories/x.md", body="[[plan]]"))
    assert vault.graph()["edges"] == []


def test_project_graph_holds_its_notes_and_what_they_link_to(vault):
    vault.write(Note(path="memories/coffee.md", body="x"))
    vault.write(Note(path="memories/other.md", body="[[coffee]]"))
    vault.write(Note(path="projects/p/a.md", body="[[coffee]]"))
    graph = vault.graph(project="p")
    assert {n["id"] for n in graph["nodes"]} == {"projects/p/a.md", "memories/coffee.md"}
    assert graph["edges"] == [{"source": "projects/p/a.md", "target": "memories/coffee.md"}]


def test_a_projects_notes_hang_from_the_project(vault):
    vault.write(Note(path="projects/p/project.md", body="# P").stamp(NoteType.PROJECT))
    vault.write(Note(path="projects/p/documents/brief.md", body="text"))
    vault.write(Note(path="projects/p/notes/a.md", body="see [[projects/p/project]]"))
    edges = [(e["source"], e["target"]) for e in vault.graph()["edges"]]
    assert ("projects/p/project.md", "projects/p/documents/brief.md") in edges
    # Already linked by hand: no second edge.
    assert edges.count(("projects/p/notes/a.md", "projects/p/project.md")) == 1
    assert ("projects/p/project.md", "projects/p/notes/a.md") not in edges
