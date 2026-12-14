"""The brain and projects over HTTP: the contract the interface relies on."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from brain import service
from brain.index import BrainIndex
from brain.vault import Vault
from tests.brain_fakes import FakeEmbeddings


@pytest.fixture
def client(monkeypatch):
    vault = Vault()
    vault.ensure_layout()
    monkeypatch.setattr(service, "_index", BrainIndex(vault, embeddings=FakeEmbeddings()))
    monkeypatch.setattr(service, "_index_root", str(vault.root))
    # No lifespan: the watcher and the scheduler are not part of these tests.
    return TestClient(create_app())


B = "/api/v1/brain"


# ── Notes ─────────────────────────────────────────────────────────


def test_status_reports_where_the_brain_is(client, tmp_path):
    body = client.get(f"{B}/status").json()
    assert body["available"] is True and body["notes"] == 2
    assert body["path"].endswith("nova-sys/brain")


def test_personalisation_is_two_notes(client):
    note = client.get(f"{B}/note", params={"path": "instructions.md"}).json()
    assert note["type"] == "instructions" and note["mtime"]
    saved = client.put(f"{B}/note", json={
        "path": "instructions.md", "body": "# Instructions\n\nAnswer in Spanish.\n", "mtime": note["mtime"],
    })
    assert saved.status_code == 200 and saved.json()["type"] == "instructions"
    assert "Answer in Spanish." in client.get(f"{B}/note", params={"path": "instructions.md"}).json()["body"]


def test_a_stale_write_is_a_conflict(client):
    note = client.get(f"{B}/note", params={"path": "profile.md"}).json()
    first = client.put(f"{B}/note", json={"path": "profile.md", "body": "one", "mtime": note["mtime"]})
    assert first.status_code == 200
    stale = client.put(f"{B}/note", json={"path": "profile.md", "body": "two", "mtime": note["mtime"]})
    assert stale.status_code == 409
    assert client.get(f"{B}/note", params={"path": "profile.md"}).json()["body"] == "one\n"


def test_creating_over_an_existing_note_is_a_conflict(client):
    assert client.put(f"{B}/note", json={"path": "memories/a.md", "body": "x"}).status_code == 200
    assert client.put(f"{B}/note", json={"path": "memories/a.md", "body": "y"}).status_code == 409


def test_a_new_note_gets_its_type_from_its_area(client):
    for path, kind in (("memories/a.md", "memory"), ("context/cv.md", "context"), ("loose.md", "note")):
        assert client.put(f"{B}/note", json={"path": path, "body": "x"}).json()["type"] == kind


def test_identity_cannot_be_overwritten_through_meta(client):
    created = client.put(f"{B}/note", json={"path": "memories/a.md", "body": "x"}).json()
    changed = client.put(f"{B}/note", json={
        "path": "memories/a.md", "body": "x", "mtime": created["mtime"],
        "meta": {"id": "forged", "tags": ["mine"], "type": "memory"},
    }).json()
    assert changed["meta"]["id"] == created["meta"]["id"]
    assert changed["meta"]["tags"] == ["mine"]


@pytest.mark.parametrize("path", [
    "../outside.md", "memories/../../x.md", "/etc/passwd.md", "memories/a.txt", ".obsidian/x.md",
])
def test_paths_outside_the_brain_are_rejected(client, path):
    assert client.get(f"{B}/note", params={"path": path}).status_code == 400
    assert client.put(f"{B}/note", json={"path": path, "body": "x"}).status_code == 400
    assert client.delete(f"{B}/note", params={"path": path}).status_code == 400


def test_what_the_user_types_into_a_note_is_saved_as_written(client):
    body = "The secret is that she never liked him.\ntoken = client.fetch_token(url)\npassword: hunter2pass"
    saved = client.put(f"{B}/note", json={"path": "memories/keys.md", "body": body}).json()
    assert saved["body"].strip() == body


def test_protected_notes_cannot_be_reached_by_another_spelling(client):
    for path in ("./profile.md", "memories/../instructions.md", "Profile.md", "INSTRUCTIONS.md"):
        assert client.delete(f"{B}/note", params={"path": path}).status_code in (400, 404), path
        moved = client.post(f"{B}/note/rename", json={"path": path, "new_path": "memories/x.md"})
        assert moved.status_code in (400, 404), path
    assert client.post(
        f"{B}/note/rename", json={"path": "memories/none.md", "new_path": "./profile.md"}
    ).status_code == 400
    assert client.get(f"{B}/note", params={"path": "profile.md"}).status_code == 200
    assert client.get(f"{B}/note", params={"path": "instructions.md"}).status_code == 200


def test_a_note_with_broken_front_matter_does_not_break_the_brain(client):
    from brain.paths import brain_root

    root = brain_root()
    (root / "memories").mkdir(exist_ok=True)
    (root / "memories" / "bad-date.md").write_text("---\ndue: 2026-02-30\n---\n\nStill a note.\n")
    (root / "memories" / "deep.md").write_text("---\na: " + "[" * 3000 + "]" * 3000 + "\n---\n\nDeep.\n")
    (root / "memories" / "odd.md").write_text(
        "---\ntitle: [a, b]\ntype: {x: 1}\nid: !!binary aGVsbG8=\nblob: {k: !!binary aGVsbG8=}\nsize: big\n---\n\nOdd.\n"
    )
    (root / "memories" / "good.md").write_text("A good note about tulips.\n")
    listed = client.get(f"{B}/notes")
    assert listed.status_code == 200
    assert {"memories/bad-date.md", "memories/deep.md", "memories/odd.md", "memories/good.md"} <= {
        n["path"] for n in listed.json()["notes"]
    }
    assert client.get(f"{B}/graph").status_code == 200
    for name in ("bad-date", "deep", "odd"):
        got = client.get(f"{B}/note", params={"path": f"memories/{name}.md"})
        assert got.status_code == 200, name
    assert client.get(f"{B}/note", params={"path": "memories/odd.md"}).json()["title"] == "odd"
    assert client.post(f"{B}/reindex").status_code == 200
    found = client.get(f"{B}/search", params={"q": "tulips"}).json()["results"]
    assert [r["path"] for r in found][:1] == ["memories/good.md"]


def test_paths_that_no_file_system_accepts_answer_400_or_404(client):
    assert client.get(f"{B}/note", params={"path": "memories/a\x00b.md"}).status_code == 400
    long = "memories/" + "a" * 300 + ".md"
    assert client.get(f"{B}/note", params={"path": long}).status_code in (400, 404)
    assert client.put(f"{B}/note", json={"path": long, "body": "x"}).status_code == 400


def test_rename_delete_and_protected_notes(client):
    client.put(f"{B}/note", json={"path": "memories/a.md", "body": "x"})
    moved = client.post(f"{B}/note/rename", json={"path": "memories/a.md", "new_path": "context/a.md"})
    assert moved.status_code == 200 and moved.json()["path"] == "context/a.md"
    assert client.get(f"{B}/note", params={"path": "memories/a.md"}).status_code == 404
    assert client.delete(f"{B}/note", params={"path": "context/a.md"}).json() == {"deleted": True}
    assert client.delete(f"{B}/note", params={"path": "context/a.md"}).status_code == 404
    assert client.delete(f"{B}/note", params={"path": "profile.md"}).status_code == 400
    assert client.post(f"{B}/note/rename", json={"path": "profile.md", "new_path": "p.md"}).status_code == 400


def test_graph_search_and_list(client):
    client.put(f"{B}/note", json={"path": "memories/coffee.md", "body": "# Coffee\n\nLikes flat whites."})
    client.put(f"{B}/note", json={"path": "memories/trip.md", "body": "Had [[coffee]] in Lisbon."})
    graph = client.get(f"{B}/graph").json()
    assert {"source": "memories/trip.md", "target": "memories/coffee.md"} in graph["edges"]
    assert {n["id"] for n in graph["nodes"]} >= {"memories/coffee.md", "memories/trip.md", "profile.md"}

    results = client.get(f"{B}/search", params={"q": "flat whites"}).json()["results"]
    assert results[0]["path"] == "memories/coffee.md" and "flat whites" in results[0]["snippet"]

    listed = client.get(f"{B}/notes", params={"type": "memory"}).json()["notes"]
    assert {n["path"] for n in listed} == {"memories/coffee.md", "memories/trip.md"}
    assert client.post(f"{B}/reindex").json()["notes"] == 4


def test_reviews_start_empty_and_unknown_ids_are_404(client):
    assert client.get(f"{B}/reviews").json() == {"reviews": [], "open": 0}
    assert client.get(f"{B}/reviews", params={"status": "bogus"}).status_code == 422
    assert client.post(f"{B}/reviews/nope/resolve", json={"comment": "x"}).status_code == 404
    assert client.post(f"{B}/reviews/nope/dismiss").status_code == 404


# ── Projects ──────────────────────────────────────────────────────


def test_project_lifecycle(client):
    created = client.post("/api/v1/projects", json={"name": "Tesis doctoral", "color": "#22c55e"}).json()
    assert created["slug"] == "tesis-doctoral" and created["chat_count"] == 0
    pid = created["id"]

    patched = client.patch(f"/api/v1/projects/{pid}", json={"name": "Tesis", "instructions": "Cite sources."}).json()
    assert patched["name"] == "Tesis" and patched["instructions"] == "Cite sources."
    assert patched["slug"] == "tesis-doctoral"  # the folder does not move

    moved = client.put("/api/v1/chat/history/s1/project", json={"project_id": pid})
    assert moved.json() == {"session_id": "s1", "project_id": pid}
    assert client.get("/api/v1/projects").json()["projects"][0]["chat_count"] == 1
    assert client.put("/api/v1/chat/history/s1/project", json={"project_id": "nope"}).status_code == 404
    assert client.put("/api/v1/chat/history/bad..id/project", json={"project_id": None}).status_code == 400

    assert client.delete(f"/api/v1/projects/{pid}", params={"forget": "true"}).json() == {"deleted": True}
    assert client.get("/api/v1/projects").json() == {"projects": []}
    assert client.get(f"{B}/notes", params={"project": "tesis-doctoral"}).json() == {"notes": []}
    assert client.patch(f"/api/v1/projects/{pid}", json={"name": "x"}).status_code == 404


def test_invalid_projects_are_rejected(client):
    assert client.post("/api/v1/projects", json={"name": ""}).status_code == 422
    assert client.post("/api/v1/projects", json={"name": "   "}).status_code == 422
    assert client.post("/api/v1/projects", json={"name": "x", "color": "not a colour"}).status_code == 422


def test_documents_are_uploaded_listed_and_deleted_per_project(client):
    pid = client.post("/api/v1/projects", json={"name": "Alpha"}).json()["id"]
    other = client.post("/api/v1/projects", json={"name": "Beta"}).json()["id"]
    up = client.post(f"/api/v1/projects/{pid}/documents",
                     files={"file": ("plan.md", b"# Plan\n\nLaunch on the ninth of May.", "text/markdown")})
    assert up.status_code == 200
    doc = up.json()
    assert doc["kind"] == "upload" and doc["status"] == "ready" and doc["project_id"] == pid
    assert [d["id"] for d in client.get(f"/api/v1/projects/{pid}/documents").json()["documents"]] == [doc["id"]]
    assert client.get(f"/api/v1/projects/{other}/documents").json() == {"documents": []}
    assert client.get("/api/v1/projects").json()["projects"][0]["document_count"] == 1

    assert client.delete(f"/api/v1/projects/{other}/documents/{doc['id']}").status_code == 404
    assert client.delete(f"/api/v1/projects/{pid}/documents/{doc['id']}").json() == {"deleted": True}


def test_several_documents_are_deleted_together_and_the_index_syncs_once(client, monkeypatch):
    pid = client.post("/api/v1/projects", json={"name": "Alpha"}).json()["id"]
    other = client.post("/api/v1/projects", json={"name": "Beta"}).json()["id"]

    def upload(project_id, name):
        url = f"/api/v1/projects/{project_id}/documents"
        return client.post(url, files={"file": (name, f"# {name}\n\nSome text.".encode(), "text/markdown")}).json()

    a, b, c = (upload(pid, f"{n}.md") for n in ("a", "b", "c"))
    foreign = upload(other, "theirs.md")
    syncs = []
    original = service._index.sync

    async def counting_sync(*args, **kwargs):
        syncs.append(1)
        return await original(*args, **kwargs)

    monkeypatch.setattr(service._index, "sync", counting_sync)
    url = f"/api/v1/projects/{pid}/documents/delete"
    body = client.post(url, json={"ids": [a["id"], foreign["id"], "nope", b["id"], a["id"]]}).json()

    assert body == {"deleted": [a["id"], b["id"]], "failed": [foreign["id"], "nope"]}
    assert len(syncs) == 1
    assert [d["id"] for d in client.get(f"/api/v1/projects/{pid}/documents").json()["documents"]] == [c["id"]]
    # The other project's document, and its note in the brain, are untouched.
    assert [d["id"] for d in client.get(f"/api/v1/projects/{other}/documents").json()["documents"]] == [foreign["id"]]
    assert client.get(f"{B}/note", params={"path": a["note_path"]}).status_code == 404
    assert client.get(f"{B}/note", params={"path": foreign["note_path"]}).status_code == 200

    # Nothing matched: nothing deleted, no sync.
    assert client.post(url, json={"ids": ["nope"]}).json() == {"deleted": [], "failed": ["nope"]}
    assert len(syncs) == 1


def test_bulk_delete_refuses_bad_requests(client):
    pid = client.post("/api/v1/projects", json={"name": "Alpha"}).json()["id"]
    url = f"/api/v1/projects/{pid}/documents/delete"
    assert client.post(url, json={"ids": []}).status_code == 422
    assert client.post(url, json={"ids": [f"d{i}" for i in range(201)]}).status_code == 422
    assert client.post(url, json={"ids": [""]}).status_code == 422
    assert client.post("/api/v1/projects/nope/documents/delete", json={"ids": ["x"]}).status_code == 404


def test_bad_uploads_are_refused(client):
    pid = client.post("/api/v1/projects", json={"name": "Alpha"}).json()["id"]
    url = f"/api/v1/projects/{pid}/documents"
    assert client.post(url, files={"file": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 400
    assert client.post(url, files={"file": ("x.docx", b"not a zip", "application/zip")}).status_code == 400
    assert client.post("/api/v1/projects/nope/documents", files={"file": ("a.txt", b"x", "text/plain")}).status_code == 404


def test_remote_files_need_a_connected_service(client):
    import asyncio

    from connections import init_connections_db

    asyncio.run(init_connections_db())
    pid = client.post("/api/v1/projects", json={"name": "Alpha"}).json()["id"]
    assert client.get("/api/v1/connections/google/files").status_code == 409
    assert client.get("/api/v1/connections/github/files").status_code == 404
    remote = client.post(f"/api/v1/projects/{pid}/documents/remote", json={"provider": "google", "file_id": "abc"})
    assert remote.status_code == 409
    bad = client.post(f"/api/v1/projects/{pid}/documents/remote", json={"provider": "dropbox", "file_id": "abc"})
    assert bad.status_code == 422


# ── Chats ─────────────────────────────────────────────────────────


def test_the_old_memory_and_document_endpoints_are_gone(client):
    for url in ("/api/v1/memory/facts", "/api/v1/memory/episodes", "/api/v1/documents"):
        assert client.get(url).status_code == 404


def test_deleting_a_chat_reports_what_was_forgotten(client):
    body = client.delete("/api/v1/chat/history/s1", params={"forget": "true"}).json()
    assert body["status"] == "cleared" and body["forgotten_notes"] == 0


def test_scan_status_says_whether_a_check_is_running(client):
    response = client.get("/api/v1/brain/reviews/scan")
    assert response.status_code == 200 and response.json() == {"running": False}


def test_a_project_takes_a_named_colour_or_a_hex_one(client):
    named = client.post("/api/v1/projects", json={"name": "Named", "color": "green"})
    assert named.status_code == 200 and named.json()["color"] == "green"
    hexed = client.post("/api/v1/projects", json={"name": "Hex", "color": "#22c55e"})
    assert hexed.status_code == 200
    assert client.post("/api/v1/projects", json={"name": "Bad", "color": "url(x)"}).status_code == 422
    changed = client.patch(f"/api/v1/projects/{named.json()['id']}", json={"color": "teal"})
    assert changed.status_code == 200 and changed.json()["color"] == "teal"
