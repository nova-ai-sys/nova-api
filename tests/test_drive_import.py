"""Browsing Google Drive and importing files and whole folders into a project.

No request leaves the machine: Google is a fake behind ``httpx.MockTransport``
that answers with the documented shapes of Drive API v3 -- ``drives.list``
(``{"drives": [{"id", "name"}], "nextPageToken"}``), ``files.list``
(``{"files": [File], "nextPageToken", "incompleteSearch"}``), ``files.get``
(a ``File``; ``alt=media`` the bytes) and ``files.export`` (the bytes). Sizes
come as strings, as Google sends them.
"""

from __future__ import annotations

import asyncio
import io
import re

import httpx
import pytest
from fastapi.testclient import TestClient

from api import events
from brain import Vault, documents, drive, imports, projects, review, service
from brain.index import BrainIndex
from tests.brain_fakes import FakeEmbeddings

FOLDER = drive.FOLDER
DOC = "application/vnd.google-apps.document"
SHEET = "application/vnd.google-apps.spreadsheet"


def _docx(text: str) -> bytes:
    import docx

    document = docx.Document()
    document.add_paragraph(text)
    out = io.BytesIO()
    document.save(out)
    return out.getvalue()


def _xlsx(rows: list[list[str]]) -> bytes:
    import openpyxl

    book = openpyxl.Workbook()
    for row in rows:
        book.active.append(row)
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


class FakeDrive:
    """Just enough of Drive v3 for the browser and the importer."""

    def __init__(self) -> None:
        self.files: dict[str, dict] = {}
        self.content: dict[str, bytes] = {}
        self.drives = [{"id": "0AdrvB", "name": "Ventas"}, {"id": "0AdrvA", "name": "Marketing"}, {"id": "0AdrvC", "name": "aaa"}]
        self.requests: list[httpx.Request] = []
        #: id -> list of status codes to answer before the real one.
        self.failures: dict[str, list[int]] = {}
        self.gate: asyncio.Event | None = None
        self.gated: set[str] = set()
        self.reached_gate = asyncio.Event()

    def add(self, file_id, name, mime="text/plain", parents=("root",), content=b"", modified="2026-03-01T10:00:00.000Z",
            drive_id=None, **extra):
        self.files[file_id] = {
            "id": file_id, "name": name, "mimeType": mime, "modifiedTime": modified,
            "parents": list(parents), "owners": [{"displayName": "Ana"}],
            "webViewLink": f"https://drive.google.com/file/d/{file_id}/view",
            **({"size": str(len(content))} if mime != FOLDER and not mime.startswith("application/vnd.google-apps") else {}),
            **({"driveId": drive_id} if drive_id else {}),
            **extra,
        }
        self.content[file_id] = content
        return self.files[file_id]

    def calls(self, path_part: str) -> list[httpx.Request]:
        return [r for r in self.requests if path_part in r.url.path]

    def _page(self, items, request, key):
        size = int(request.url.params.get("pageSize", 100))
        start = int((request.url.params.get("pageToken") or "p0")[1:])
        body = {key: items[start:start + size]}
        if start + size < len(items):
            body["nextPageToken"] = f"p{start + size}"
        return httpx.Response(200, json=body)

    def _list(self, request):
        q = request.url.params.get("q", "")
        items = list(self.files.values())
        parent = re.search(r"'([^']+)' in parents", q)
        if parent:
            items = [f for f in items if parent.group(1) in f["parents"]]
        name = re.search(r"name contains '((?:[^'\\]|\\.)*)'", q)
        if name:
            needle = name.group(1).replace("\\'", "'").replace("\\\\", "\\").lower()
            items = [f for f in items if needle in f["name"].lower()]
        if "sharedWithMe = true" in q:
            items = [f for f in items if f.get("shared")]
        if request.url.params.get("driveId"):
            items = [f for f in items if f.get("driveId") == request.url.params["driveId"]]
        items.sort(key=lambda f: (f["mimeType"] != FOLDER, f["name"].lower()))
        return self._page(items, request, "files")

    async def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert request.headers["Authorization"] == "Bearer test-token"
        path = request.url.path.removeprefix("/drive/v3")
        if path == "/drives":
            return self._page(self.drives, request, "drives")
        if path == "/files":
            return self._list(request)
        match = re.fullmatch(r"/files/([^/]+)(/export)?", path)
        assert match, path
        file_id = match.group(1)
        pending = self.failures.get(file_id)
        if pending:
            code = pending.pop(0)
            if code == 403:
                body = {"error": {"code": 403, "errors": [{"reason": "rateLimitExceeded"}]}}
            elif code == 401:
                body = {"error": {"code": 401}}
            elif code == 418:
                code, body = 403, {"error": {"code": 403, "errors": [{"reason": "forbidden"}]}}
            else:
                body = {"error": {"code": code}}
            return httpx.Response(code, json=body)
        if file_id not in self.files:
            return httpx.Response(404, json={"error": {"code": 404, "errors": [{"reason": "notFound"}]}})
        if match.group(2) or request.url.params.get("alt") == "media":
            if file_id in self.gated and self.gate is not None:
                self.reached_gate.set()
                await self.gate.wait()
            return httpx.Response(200, content=self.content[file_id])
        return httpx.Response(200, json=self.files[file_id])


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
    monkeypatch.setattr(review, "schedule_check", lambda path: None)
    return idx


@pytest.fixture
def syncs(index, monkeypatch):
    counted: list[int] = []
    original = index.sync

    async def counting(*args, **kwargs):
        counted.append(1)
        return await original(*args, **kwargs)

    monkeypatch.setattr(index, "sync", counting)
    return counted


@pytest.fixture
def fake(monkeypatch):
    google = FakeDrive()

    async def token():
        return "test-token"

    waits: list[float] = []

    async def no_wait(seconds):
        waits.append(seconds)

    monkeypatch.setattr(drive, "token", token)
    monkeypatch.setattr(drive, "_transport", httpx.MockTransport(google.handler))
    monkeypatch.setattr(drive, "_sleep", no_wait)
    google.waits = waits
    monkeypatch.setattr(imports, "_jobs", {})
    monkeypatch.setattr(imports, "_tasks", {})
    return google


async def _finish(job: imports.ImportJob) -> imports.ImportJob:
    for _ in range(2000):
        if not job.running and imports._tasks.get(job.id) is None:
            return job
        await asyncio.sleep(0.005)
    raise AssertionError(f"import still {job.status}")


def _tree(g: FakeDrive) -> None:
    """Marketing/ (a.txt, brief Doc, numbers Sheet, clip.mp4, 2026/ (plan.md, photo.png))."""
    g.add("fMkt", "Marketing", FOLDER)
    g.add("fA", "a.txt", parents=("fMkt",), content=b"Alpha notes about tulips.")
    g.add("fDoc", "Brief", DOC, parents=("fMkt",), content=_docx("The brief says launch in May."))
    g.add("fSheet", "Numbers", SHEET, parents=("fMkt",), content=_xlsx([["Q", "Sales"], ["Q1", "10"]]))
    g.add("fVid", "clip.mp4", "video/mp4", parents=("fMkt",), content=b"\0" * 10)
    g.add("f2026", "2026", FOLDER, parents=("fMkt",))
    g.add("fPlan", "plan.md", "text/markdown", parents=("f2026",), content=b"# Plan\n\nShip the roses.")
    g.add("fPng", "photo.png", "image/png", parents=("f2026",), content=b"\x89PNG")


# ── Browsing ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_places_list_my_drive_and_every_shared_drive_by_name(fake):
    fake.drives = [{"id": f"0Ad{i}", "name": f"Drive {i:03d}"} for i in range(150)]
    places = await drive.places()
    assert [p["id"] for p in places[:4]] == ["my-drive", "shared-with-me", "starred", "recent"]
    shared = places[4:]
    assert len(shared) == 150 and shared[0] == {"id": "drive:0Ad0", "kind": "shared_drive", "name": "Drive 000"}
    # drives.list is followed page by page.
    tokens = [r.url.params.get("pageToken") for r in fake.calls("/drives")]
    assert tokens == [None, "p100"]


@pytest.mark.asyncio
async def test_browsing_my_drive_asks_for_every_drive_and_lists_folders_first(fake):
    fake.add("f1", "zeta folder", FOLDER)
    fake.add("f2", "alpha.txt", content=b"x")
    fake.add("f3", "movie.mov", "video/quicktime", content=b"x")
    fake.add("s1", "Link to stuff", drive.SHORTCUT, shortcutDetails={"targetId": "tgt", "targetMimeType": FOLDER})
    page = await drive.browse("my-drive")
    (request,) = fake.calls("/files")
    params = request.url.params
    assert params["q"] == "trashed = false and 'root' in parents"
    assert params["supportsAllDrives"] == "true" and params["includeItemsFromAllDrives"] == "true"
    assert params["corpora"] == "user" and "driveId" not in params
    assert params["orderBy"] == "folder,name_natural"
    assert "nextPageToken" in params["fields"] and "modifiedTime" in params["fields"]
    names = [(i["name"], i["folder"], i["supported"]) for i in page["items"]]
    # A shortcut to a folder sorts as a file in Drive's order; it is moved up with the folders.
    assert names[:2] == [("zeta folder", True, True), ("Link to stuff", True, True)]
    assert ("alpha.txt", False, True) in names and ("movie.mov", False, False) in names
    shortcut = page["items"][1]
    assert shortcut["id"] == "tgt" and shortcut["shortcut"] is True
    alpha = next(i for i in page["items"] if i["name"] == "alpha.txt")
    assert alpha["owner"] == "Ana" and alpha["size"] == 1 and alpha["modified"].startswith("2026-03-01")


@pytest.mark.asyncio
async def test_browsing_pages_through_a_folder(fake, monkeypatch):
    monkeypatch.setattr(drive, "PAGE_SIZE", 2)
    for i in range(5):
        fake.add(f"n{i}", f"note {i}.txt", parents=("fBig",))
    first = await drive.browse("my-drive", folder="fBig")
    assert len(first["items"]) == 2 and first["next_page_token"] == "p2"
    second = await drive.browse("my-drive", folder="fBig", page_token=first["next_page_token"])
    assert [i["name"] for i in second["items"]] == ["note 2.txt", "note 3.txt"]
    assert fake.calls("/files")[-1].url.params["pageToken"] == "p2"
    assert "'fBig' in parents" in fake.calls("/files")[-1].url.params["q"]


@pytest.mark.asyncio
async def test_a_shared_drive_is_browsed_and_searched_inside_itself(fake):
    fake.add("fS", "Campaigns", FOLDER, parents=("0AdrvA",), drive_id="0AdrvA")
    await drive.browse("drive:0AdrvA")
    root = fake.calls("/files")[-1].url.params
    assert root["corpora"] == "drive" and root["driveId"] == "0AdrvA"
    assert "'0AdrvA' in parents" in root["q"]
    await drive.browse("drive:0AdrvA", search="camp")
    found = fake.calls("/files")[-1].url.params
    assert found["corpora"] == "drive" and found["driveId"] == "0AdrvA"
    assert "name contains 'camp'" in found["q"] and "in parents" not in found["q"]


@pytest.mark.asyncio
async def test_search_is_scoped_to_the_place_and_quotes_stay_inside(fake):
    await drive.browse("shared-with-me", search="o'brien \\ x")
    q = fake.calls("/files")[-1].url.params["q"]
    assert q == "trashed = false and name contains 'o\\'brien \\\\ x' and sharedWithMe = true"
    await drive.browse("my-drive", search="plan")
    assert "'me' in owners" in fake.calls("/files")[-1].url.params["q"]
    await drive.browse("starred")
    assert "starred = true" in fake.calls("/files")[-1].url.params["q"]


@pytest.mark.asyncio
async def test_breadcrumbs_run_from_the_place_down_to_the_folder(fake):
    fake.add("fTop", "Campaigns", FOLDER, parents=("0AdrvA",), drive_id="0AdrvA")
    fake.add("fMid", "2026", FOLDER, parents=("fTop",), drive_id="0AdrvA")
    page = await drive.browse("drive:0AdrvA", folder="fMid", with_path=True)
    assert page["path"] == [{"id": "fTop", "name": "Campaigns"}, {"id": "fMid", "name": "2026"}]
    # In My Drive the root is the place itself.
    fake.add("myroot", "My Drive", FOLDER, parents=())
    fake.add("fX", "Work", FOLDER, parents=("myroot",))
    page = await drive.browse("my-drive", folder="fX", with_path=True)
    assert page["path"] == [{"id": "fX", "name": "Work"}]


@pytest.mark.parametrize(
    ("kwargs"),
    [{"place": "elsewhere"}, {"place": "drive:../x"}, {"place": "my-drive", "folder": "a/b"},
     {"place": "my-drive", "folder": "'x' or 1"}, {"place": "my-drive", "page_token": ""}],
)
@pytest.mark.asyncio
async def test_bad_places_folders_and_pages_are_refused_before_any_request(fake, kwargs):
    with pytest.raises(drive.BadRequest):
        await drive.browse(**kwargs)
    assert fake.requests == []


# ── Importing ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_folder_is_imported_recursively_with_its_origin(fake, vault, syncs):
    _tree(fake)
    project = await projects.create_project("Launch")
    job = await _finish(imports.start(project, ["fMkt"]))

    assert job.status == "done", job.view()
    assert job.label == "Marketing"
    assert (job.found, job.total, job.imported, job.failed) == (6, 4, 4, 0)
    assert job.skipped == {"video": 1, "image": 1}
    docs = {d["name"]: d for d in documents.list_documents(project)}
    assert set(docs) == {"a.txt", "Brief.docx", "Numbers.xlsx", "plan.md"}
    assert docs["plan.md"]["source_path"] == "Marketing › 2026"
    assert docs["a.txt"]["source_path"] == "Marketing" and docs["a.txt"]["kind"] == "drive"
    assert "launch in May" in vault.read(docs["Brief.docx"]["note_path"]).body
    assert "| Q1 | 10 |" in vault.read(docs["Numbers.xlsx"]["note_path"]).body
    # Google's own formats are exported, not downloaded.
    exports = {r.url.path.split("/")[-2]: r.url.params["mimeType"] for r in fake.calls("/export")}
    assert exports == {
        "fDoc": documents._MIME["docx"],
        "fSheet": documents._MIME["xlsx"],
    }
    # Unsupported files are never downloaded.
    assert not any(r.url.params.get("alt") == "media" and "fVid" in r.url.path for r in fake.requests)
    # Every listing asks for shared drives too.
    for request in fake.calls("/files"):
        if request.url.path.endswith("/files"):
            assert request.url.params["supportsAllDrives"] == "true"
            assert request.url.params["includeItemsFromAllDrives"] == "true"
    assert len(syncs) == 1
    assert [f["id"] for f in await imports.linked_folders(project.id)] == ["fMkt"]


@pytest.mark.asyncio
async def test_a_folder_in_a_shared_drive_is_listed_inside_that_drive(fake):
    fake.add("fS", "Shared stuff", FOLDER, parents=("0AdrvA",), drive_id="0AdrvA")
    fake.add("fT", "t.txt", parents=("fS",), drive_id="0AdrvA", content=b"Team text.")
    project = await projects.create_project("Team")
    job = await _finish(imports.start(project, ["fS"]))
    assert job.imported == 1
    listing = [r for r in fake.calls("/files") if r.url.path.endswith("/files")][0].url.params
    assert listing["corpora"] == "drive" and listing["driveId"] == "0AdrvA"


@pytest.mark.asyncio
async def test_folders_deeper_than_the_limit_are_not_opened(fake):
    parent = "root"
    for level in range(8):
        fake.add(f"d{level}", f"level {level}", FOLDER, parents=(parent,))
        fake.add(f"t{level}", f"file {level}.txt", parents=(f"d{level}",), content=f"Text {level}.".encode())
        parent = f"d{level}"
    project = await projects.create_project("Deep")
    job = await _finish(imports.start(project, ["d0"]))
    # The chosen folder and five levels below it.
    assert job.imported == imports.MAX_DEPTH + 1
    assert job.too_deep == 1
    assert job.view()["limits"] == {"max_depth": 5, "max_files": 500}


@pytest.mark.asyncio
async def test_no_more_than_the_file_limit_is_read(fake, monkeypatch):
    monkeypatch.setattr(imports, "MAX_FILES", 3)
    fake.add("fF", "Many", FOLDER)
    for i in range(5):
        fake.add(f"m{i}", f"m{i}.txt", parents=("fF",), content=f"Item {i}.".encode())
    project = await projects.create_project("Capped")
    job = await _finish(imports.start(project, ["fF"]))
    assert (job.found, job.total, job.imported, job.capped) == (5, 3, 3, True)
    assert job.skipped == {"limit": 2}


@pytest.mark.asyncio
async def test_importing_again_updates_changed_files_and_skips_the_rest(fake, vault, syncs):
    _tree(fake)
    project = await projects.create_project("Again")
    await _finish(imports.start(project, ["fMkt"]))
    before = {d["name"]: d for d in documents.list_documents(project)}

    second = await _finish(imports.start(project, ["fMkt"]))
    assert (second.imported, second.updated) == (0, 0)
    assert second.skipped["unchanged"] == 4
    # Nothing changed: no download, and no sync either.
    assert len(syncs) == 1

    fake.files["fA"]["modifiedTime"] = "2026-04-01T09:00:00.000Z"
    fake.content["fA"] = b"Alpha notes, now about roses."
    fake.files["fA"]["size"] = str(len(fake.content["fA"]))
    job = await _finish(await imports.sync_again(project))
    assert (job.imported, job.updated, job.skipped["unchanged"]) == (0, 1, 3)
    after = {d["name"]: d for d in documents.list_documents(project)}
    assert set(after) == set(before)
    assert after["a.txt"]["id"] == before["a.txt"]["id"]
    assert "roses" in vault.read(after["a.txt"]["note_path"]).body
    assert len(syncs) == 2


@pytest.mark.asyncio
async def test_a_file_that_fails_does_not_stop_the_others(fake):
    fake.add("fF", "Mixed", FOLDER)
    fake.add("ok1", "ok1.txt", parents=("fF",), content=b"Fine one.")
    fake.add("bad", "locked.txt", parents=("fF",), content=b"x")
    fake.add("err", "broken.txt", parents=("fF",), content=b"x")
    fake.add("scan", "scan.pdf", "application/pdf", parents=("fF",), content=b"%PDF-1.4 not really")
    fake.add("ok2", "ok2.txt", parents=("fF",), content=b"Fine two.")
    fake.failures["bad"] = [418]
    fake.failures["err"] = [500] * (drive.RETRIES + 1)
    project = await projects.create_project("Mixed")
    job = await _finish(imports.start(project, ["fF", "missing1"]))
    assert job.status == "done"
    assert job.imported == 2
    reasons = {f["name"]: f["reason"] for f in job.failures}
    assert reasons == {"missing1": "not_found", "locked.txt": "access", "broken.txt": "service", "scan.pdf": "unreadable"}
    assert job.failed == 4


@pytest.mark.asyncio
async def test_rate_limits_are_waited_out(fake):
    fake.add("r1", "slow.txt", content=b"Patience pays.")
    fake.failures["r1"] = [429, 403]
    project = await projects.create_project("Slow")
    job = await _finish(imports.start(project, ["r1"]))
    assert job.imported == 1 and job.failed == 0
    assert len(fake.waits) == 2 and all(0 < w <= drive.MAX_WAIT for w in fake.waits)


@pytest.mark.asyncio
async def test_an_import_can_be_cancelled_and_keeps_what_it_read(fake, syncs):
    fake.add("fF", "Big", FOLDER)
    for i in range(8):
        fake.add(f"c{i}", f"c{i}.txt", parents=("fF",), content=f"Cancel test {i}.".encode())
    fake.gate = asyncio.Event()
    fake.gated = {"c5"}
    project = await projects.create_project("Stop")
    job = imports.start(project, ["fF"])
    await asyncio.wait_for(fake.reached_gate.wait(), 5)
    assert job.status == "importing"
    assert imports.cancel(project.id, job.id) is job
    await _finish(job)
    assert job.status == "cancelled"
    assert 0 < job.imported < 8
    assert len(documents.list_documents(project)) == job.imported
    assert len(syncs) == 1
    # A cancelled import does not link its folder for "Sync again".
    assert await imports.linked_folders(project.id) == []


@pytest.mark.asyncio
async def test_progress_goes_out_on_the_event_stream(fake):
    _tree(fake)
    queue = events.bus.subscribe()
    try:
        project = await projects.create_project("Live")
        job = await _finish(imports.start(project, ["fMkt"]))
        seen = []
        while not queue.empty():
            event = queue.get_nowait()
            if event.get("type") == "import":
                seen.append(event["job"])
    finally:
        events.bus.unsubscribe(queue)
    statuses = [e["status"] for e in seen]
    assert statuses[0] == "listing" and statuses[-1] == "done"
    assert "importing" in statuses and "saving" in statuses
    assert all(e["id"] == job.id and e["project_id"] == project.id for e in seen)
    assert seen[-1]["imported"] == 4 and seen[-1]["skipped"] == {"video": 1, "image": 1}


@pytest.mark.asyncio
async def test_a_lost_connection_fails_the_job_plainly(fake):
    fake.add("x1", "x.txt", content=b"x")
    fake.failures["x1"] = [401]
    project = await projects.create_project("Lost")
    job = await _finish(imports.start(project, ["x1"]))
    assert job.status == "failed" and job.error == "not_connected"


# ── Over HTTP ───────────────────────────────────────────────────────


@pytest.fixture
def client(vault, index):
    import anyio.from_thread

    client = TestClient(create_app())
    # One event loop for every request, as under uvicorn, so a background import
    # outlives the request that started it. No lifespan: no watcher, no scheduler.
    with anyio.from_thread.start_blocking_portal() as portal:
        client.portal = portal
        yield client


def create_app():
    from api.main import create_app as make

    return make()


def test_the_endpoints_need_google_connected(client):
    from connections import init_connections_db

    asyncio.run(init_connections_db())
    pid = client.post("/api/v1/projects", json={"name": "Alpha"}).json()["id"]
    assert client.get("/api/v1/connections/google/places").status_code == 409
    assert client.get("/api/v1/connections/google/browse").status_code == 409
    assert client.post(f"/api/v1/projects/{pid}/imports", json={"ids": ["abc"]}).status_code == 409


def test_imports_over_http(client, fake):
    _tree(fake)
    pid = client.post("/api/v1/projects", json={"name": "Alpha"}).json()["id"]
    places = client.get("/api/v1/connections/google/places").json()["places"]
    assert [p["name"] for p in places if p["kind"] == "shared_drive"] == ["aaa", "Marketing", "Ventas"]
    page = client.get("/api/v1/connections/google/browse", params={"place": "my-drive", "folder": "fMkt"}).json()
    assert [i["name"] for i in page["items"]][:1] == ["2026"]
    assert client.get("/api/v1/connections/google/browse", params={"place": "nowhere"}).status_code == 400

    url = f"/api/v1/projects/{pid}/imports"
    assert client.post(url, json={"ids": []}).status_code == 422
    assert client.post(url, json={"ids": ["a/b"]}).status_code == 400
    assert client.post(url, json={"ids": ["x"], "provider": "microsoft"}).status_code == 422
    assert client.post("/api/v1/projects/nope/imports", json={"ids": ["fMkt"]}).status_code == 404
    started = client.post(url, json={"ids": ["fMkt"], "label": "Marketing"})
    assert started.status_code == 202
    job_id = started.json()["id"]
    for _ in range(400):
        job = client.get(f"{url}/{job_id}").json()
        if job["status"] not in ("listing", "importing", "saving"):
            break
        import time

        time.sleep(0.01)
    assert job["status"] == "done" and job["imported"] == 4
    assert [j["id"] for j in client.get(url).json()["imports"]] == [job_id]
    assert client.get(f"{url}/nope").status_code == 404
    assert client.post(f"{url}/nope/cancel").status_code == 404
    # A finished job is not cancelled again; it says how it ended.
    assert client.post(f"{url}/{job_id}/cancel").json()["status"] == "done"

    docs = client.get(f"/api/v1/projects/{pid}/documents").json()["documents"]
    assert {d["source_path"] for d in docs} == {"Marketing", "Marketing › 2026"}

    linked = client.get(f"/api/v1/projects/{pid}/linked-folders").json()["folders"]
    assert [f["name"] for f in linked] == ["Marketing"]
    assert client.post(f"/api/v1/projects/{pid}/linked-folders/sync", json={}).status_code == 202
    assert client.delete(f"/api/v1/projects/{pid}/linked-folders/fMkt").json() == {"unlinked": True}
    assert client.delete(f"/api/v1/projects/{pid}/linked-folders/fMkt").status_code == 404
    assert client.post(f"/api/v1/projects/{pid}/linked-folders/sync", json={}).status_code == 404
