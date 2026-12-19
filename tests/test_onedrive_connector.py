"""OneDrive connector, the product loop end to end against a fake Microsoft.

Sign in, list, import into a project, see the file among the project's
documents, import again and be told it is already there, index a whole
folder, disconnect. Microsoft is replaced at the HTTP client: every request
the connector makes is answered by ``_FakeMicrosoft`` and recorded, and a
request for any other host fails the test, so nothing leaves the machine.
All credential values are made up.
"""
import time
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi import BackgroundTasks
from fastapi.testclient import TestClient

from app.core import cloud_import, drive_auth
from app.dependencies import require_user
from app.main import app
from app.routers import drive, onedrive

H: dict = {}
USER = "od-admin"
# Owner ruling R2: only an admin adds to a project's knowledge base.
ADMIN = {"user_id": USER, "role": "admin"}
_RealAsyncClient = httpx.AsyncClient


class _FakeMicrosoft:
    """Token endpoint + Graph, from an in-memory tree.

    ``tree`` maps a folder id ("root" for the top) to its driveItems;
    ``files`` maps an item id to its bytes."""

    def __init__(self, tree, files):
        self.tree, self.files = tree, files
        self.seen: list[httpx.Request] = []
        self.token_forms: list[dict] = []
        self.token_status = 200

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        host, path = request.url.host, request.url.path
        assert host in ("login.microsoftonline.com", "graph.microsoft.com"), host
        if path.endswith("/oauth2/v2.0/token"):
            form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
            self.token_forms.append(form)
            if self.token_status != 200:
                return httpx.Response(self.token_status, json={"error": "invalid_grant"})
            n = len(self.token_forms)
            return httpx.Response(200, json={"access_token": f"made-up-access-{n}",
                                             "refresh_token": f"made-up-refresh-{n}",
                                             "expires_in": 3600})
        if path == "/v1.0/me":
            return httpx.Response(200, json={"userPrincipalName": "someone@example.test"})
        if path.endswith("/root/children"):
            return httpx.Response(200, json={"value": self.tree.get("root", [])})
        if "/search(" in path:
            return httpx.Response(200, json={"value": []})
        if path.endswith("/children"):
            fid = path.rsplit("/items/", 1)[1].split("/")[0]
            return httpx.Response(200, json={"value": self.tree.get(fid, [])})
        if path.endswith("/content"):
            fid = path.rsplit("/items/", 1)[1].split("/")[0]
            if fid not in self.files:
                return httpx.Response(404, json={"error": {"code": "itemNotFound"}})
            return httpx.Response(200, content=self.files[fid])
        return httpx.Response(404, json={})


def _file(item_id, name):
    return {"id": item_id, "name": name, "file": {"mimeType": "text/plain"},
            "parentReference": {"driveId": "d1"}}


def _folder(item_id, name):
    return {"id": item_id, "name": name, "folder": {"childCount": 1},
            "parentReference": {"driveId": "d1"}}


@pytest.fixture
def ms(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    for k in ("AZURE_CLIENT_ID", "AZURE_CLIENT_SECRET", "AZURE_TENANT_ID"):
        monkeypatch.delenv(k, raising=False)
    from app.core import projects as _proj
    if hasattr(_proj, "_initialized"):
        _proj._initialized = False
    fake = _FakeMicrosoft({}, {})
    monkeypatch.setattr(onedrive.httpx, "AsyncClient",
                        lambda *a, **kw: _RealAsyncClient(transport=httpx.MockTransport(fake.handler)))
    monkeypatch.setattr(cloud_import.doc_index, "maybe_eager_index", lambda *a, **kw: None)
    onedrive._consumed_states.clear()
    app.dependency_overrides[require_user] = lambda: dict(ADMIN)
    from app.core import users
    users.ensure_user_exists(USER)
    yield fake
    app.dependency_overrides.pop(require_user, None)


def _configure(monkeypatch):
    monkeypatch.setenv("AZURE_CLIENT_ID", "made-up-client")
    monkeypatch.setenv("AZURE_CLIENT_SECRET", "made-up-secret")


def _sign_in(c):
    url = c.get(app.url_path_for("onedrive_connect"), headers=H).json()["auth_url"]
    state = parse_qs(urlparse(url).query)["state"][0]
    r = c.get(app.url_path_for("onedrive_callback"),
              params={"code": "made-up-code", "state": state}, follow_redirects=False)
    return url, r


def _project(c, name):
    from app.core import projects
    return projects.create_project(name=name, user_id=USER)["id"]


def _doc_names(c, pid):
    body = c.get(f"/v1/projects/{pid}/documents", headers=H).json()
    docs = body.get("documents", body) if isinstance(body, dict) else body
    return sorted(d.get("name") or d.get("original_name") for d in docs)


@pytest.mark.parametrize("fname,body,tenant,query,escaped", [
    ("curing-note.txt", b"Curing period stated in this note: 7 days.", "",
     "it's a/b", "search(q='it%27%27s%20a%2Fb')"),
    ("pile-log.md", b"# Pile P7\nToe level -18.4 m.", "made-up-tenant",
     "o'neil & co", "search(q='o%27%27neil%20%26%20co')"),
])
def test_sign_in_list_import_skip_refresh_disconnect(ms, monkeypatch, fname, body, tenant,
                                                     query, escaped):
    ms.tree = {"root": [_file("i1", fname), _folder("f1", "Specs")]}
    ms.files = {"i1": body}
    with TestClient(app) as c:
        # Unconfigured: status says why, connect refuses with that reason.
        st = c.get(app.url_path_for("onedrive_status"), headers=H).json()
        assert st["configured"] is False and "AZURE_CLIENT_ID" in st["reason"]
        assert c.get(app.url_path_for("onedrive_connect"), headers=H).status_code == 503

        _configure(monkeypatch)
        if tenant:
            monkeypatch.setenv("AZURE_TENANT_ID", tenant)
        url, r = _sign_in(c)
        assert url.startswith(
            f"https://login.microsoftonline.com/{tenant or 'common'}/oauth2/v2.0/authorize")
        assert r.status_code == 302 and "onedrive=connected" in r.headers["location"]
        assert ms.token_forms[-1]["grant_type"] == "authorization_code"
        st = c.get(app.url_path_for("onedrive_status"), headers=H).json()
        assert st["connected"] is True and st["email"] == "someone@example.test"

        # A Google Drive state never completes the OneDrive callback.
        g = cloud_import.make_state("drive_oauth", USER, "/")
        r = c.get(app.url_path_for("onedrive_callback"), params={"code": "x", "state": g},
                  follow_redirects=False)
        assert "reason=invalid_state" in r.headers["location"]

        listed = c.get(app.url_path_for("onedrive_files"), headers=H).json()["files"]
        assert {(f["name"], f["kind"]) for f in listed} == {(fname, "file"), ("Specs", "folder")}
        # Search text is an escaped OData literal, not raw text in the address.
        c.get(app.url_path_for("onedrive_files"), headers=H, params={"q": query})
        assert escaped in ms.seen[-1].url.raw_path.decode()
        # A next link that is not Graph's is refused, nothing is fetched.
        n = len(ms.seen)
        assert c.get(app.url_path_for("onedrive_files"), headers=H,
                     params={"next": "https://elsewhere.test/x"}).status_code == 400
        assert len(ms.seen) == n

        pid = _project(c, "Imported from OneDrive")
        app.dependency_overrides[require_user] = lambda: {"user_id": USER, "role": "user"}
        assert c.post(app.url_path_for("onedrive_import", project_id=pid), headers=H,
                      json={"file_id": "i1", "name": fname}).status_code == 403
        app.dependency_overrides[require_user] = lambda: dict(ADMIN)
        r = c.post(app.url_path_for("onedrive_import", project_id=pid), headers=H,
                   json={"file_id": "i1", "drive_id": "d1", "name": fname})
        assert r.status_code == 201 and r.json()["imported_count"] == 1
        assert _doc_names(c, pid) == [fname]
        again = c.post(app.url_path_for("onedrive_import", project_id=pid), headers=H,
                       json={"file_id": "i1", "drive_id": "d1", "name": fname}).json()
        assert again["imported_count"] == 0 and again["skipped"][0]["reason"].startswith("unchanged")
        assert _doc_names(c, pid) == [fname]

        # An expired sign-in is refreshed with the stored refresh token.
        tok = drive_auth.load_token(USER, provider="onedrive")
        tok["expiry"] = time.time() - 10
        drive_auth.save_token(USER, tok, provider="onedrive")
        c.get(app.url_path_for("onedrive_files"), headers=H)
        assert ms.token_forms[-1] == {**ms.token_forms[-1], "grant_type": "refresh_token",
                                      "refresh_token": tok["refresh_token"]}
        # Google Drive's sign-in is a different record and is untouched.
        assert drive_auth.load_token(USER) is None

        out = c.post(app.url_path_for("onedrive_disconnect"), headers=H).json()
        assert out["was_connected"] is True
        assert c.get(app.url_path_for("onedrive_status"), headers=H).json()["connected"] is False
        assert c.get(app.url_path_for("onedrive_files"), headers=H).status_code == 409


def _index(c, pid, folder):
    r = c.post(app.url_path_for("onedrive_index_folder", project_id=pid), headers=H,
               json={"folder_id": folder, "drive_id": "d1"})
    assert r.status_code == 202
    job = r.json()
    assert job["status_url"] == app.url_path_for("onedrive_index_folder_status",
                                                 project_id=pid, job_id=job["job_id"])
    return c.get(job["status_url"], headers=H).json()


_TREES = [
    ({"A": [_file("a1", "slab-pour.txt"), _folder("A2", "deeper")],
      "A2": [_file("a2", "rebar-cover.txt"),
             {"id": "nb", "name": "Site notebook", "package": {"type": "oneNote"},
              "parentReference": {"driveId": "d1"}}],
      "B": [_file("b1", "roof-membrane.txt"), _file("b2", "photo.exe")]},
     {"a1": b"Pour sequence one.", "a2": b"Cover 40 mm.", "b1": b"Membrane laps 100 mm."},
     ["rebar-cover.txt", "slab-pour.txt"], ["roof-membrane.txt"]),
    ({"A": [_folder("A2", "level-2"), _file("a1", "door-schedule.csv")],
      "A2": [_file("a2", "fire-rating.txt"),
             {"id": "nb", "name": "Site notebook", "package": {"type": "oneNote"},
              "parentReference": {"driveId": "d1"}}],
      "B": [_file("b1", "hvac-ducts.txt"), _file("b2", "photo.exe"), _file("b3", "valves.txt")]},
     {"a1": b"D01,60 min", "a2": b"Rating 120 min.", "b1": b"Duct gauge 0.8 mm.",
      "b3": b"Gate valves DN100."},
     ["door-schedule.csv", "fire-rating.txt"], ["hvac-ducts.txt", "valves.txt"]),
]


@pytest.mark.parametrize("tree,files,want_a,want_b", _TREES)
def test_two_folder_trees_give_two_projects_and_report_what_cannot_come(
        ms, monkeypatch, tree, files, want_a, want_b):
    _configure(monkeypatch)
    ms.tree, ms.files = tree, files
    with TestClient(app) as c:
        _sign_in(c)
        pa, pb = _project(c, "Tree A"), _project(c, "Tree B")
        ja, jb = _index(c, pa, "A"), _index(c, pb, "B")
        assert ja["status"] == "done" and jb["status"] == "done"
        assert _doc_names(c, pa) == want_a
        assert _doc_names(c, pb) == want_b
        # Nothing is dropped in silence: the OneNote and the unsupported file say why.
        reasons_a = {s["name"]: s["reason"] for s in ja["skipped"]}
        assert "oneNote" in reasons_a["Site notebook"]
        reasons_b = {s["name"]: s["reason"] for s in jb["skipped"]}
        assert "not in allowlist" in reasons_b["photo.exe"]
        # Indexing the same tree again brings nothing new.
        assert _index(c, pa, "A")["imported_count"] == 0
        assert _doc_names(c, pa) == want_a


_PROVIDERS = {"onedrive": ("onedrive_connect", "onedrive_callback", "onedrive_oauth"),
              "drive": ("drive_connect", "drive_callback", "drive_oauth")}


@pytest.mark.parametrize("own,other,return_to,lands", [
    ("onedrive", "drive", "/projects/p1", "/projects/p1"),
    ("drive", "onedrive", "//elsewhere.test/x", "/"),
])
def test_signed_state_is_one_purpose_one_use_and_lands_inside_the_app(
        ms, monkeypatch, own, other, return_to, lands):
    """Connect on one provider's route, then: the other provider's callback
    refuses the state without using it up, the own callback accepts it once
    and lands inside the app, and a replay or a tampered state is refused."""
    monkeypatch.setenv("FRONTEND_URL", "https://app.example.test/")
    _configure(monkeypatch)
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "made-up-google-client")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "made-up-google-secret")
    drive._consumed_states.clear()
    connect, callback, purpose = _PROVIDERS[own]
    other_callback = _PROVIDERS[other][1]
    with TestClient(app) as c:
        url = c.get(app.url_path_for(connect), params={"return_to": return_to},
                    headers=H).json()["auth_url"]
        state = parse_qs(urlparse(url).query)["state"][0]
        assert cloud_import.verify_state(state, purpose, {})[0]["p"] == purpose

        def back(route, **params):
            r = c.get(app.url_path_for(route), params={"state": state, **params},
                      follow_redirects=False)
            assert r.status_code == 302
            return r.headers["location"]

        root = "https://app.example.test"
        assert back(other_callback, code="x") == f"{root}/?{other}=error&reason=invalid_state"
        # Not used up by the other provider: the own callback accepts it once.
        assert back(callback, error="access_denied") == f"{root}{lands}?{own}=error&reason=denied"
        assert back(callback, error="access_denied") == f"{root}/?{own}=error&reason=invalid_state"
        tampered = state[:-1] + ("0" if state[-1] != "0" else "1")
        assert cloud_import.verify_state(tampered, purpose, {})[1] == "invalid_state"
        # No state at all is an answer, not a crash.
        assert back(callback, state="", code="x") == f"{root}/?{own}=error&reason=invalid_state"
        assert cloud_import.safe_return_to(return_to) == lands
        assert cloud_import.back_to_app(own, lands, "connected").headers["location"] == (
            f"{root}{lands}?{own}=connected")


@pytest.mark.parametrize("query,escaped,item", [
    ("it's a/b", "search(q='it%27%27s%20a%2Fb')", _file("s1", "method-statement.txt")),
    ("", "/root/children", _folder("s2", "Approved shop drawings")),
])
def test_block_list_uses_the_same_escaped_search_and_reads_graph_items(ms, query, escaped, item):
    import asyncio
    from app.blocks.onedrive import OneDriveBlock
    ms.tree = {"root": [item]}
    out = asyncio.run(OneDriveBlock().process(query, {"operation": "list",
                                                      "access_token": "made-up-access"}))
    assert escaped in ms.seen[-1].url.raw_path.decode()
    assert ms.seen[-1].headers["Authorization"] == "Bearer made-up-access"
    if query:
        # The fake answers every search with an empty result.
        assert out == {"status": "success", "operation": "list", "files": [], "total": 0}
    else:
        assert out["status"] == "success" and out["total"] == 1
        assert (out["files"][0]["name"], out["files"][0]["type"]) == (item["name"], "folder")


@pytest.mark.parametrize("include,want", [
    ([".txt"], ["rebar-cover.txt", "slab-pour.txt"]),
    ([".csv"], []),
])
def test_folder_job_narrows_the_allowlist_and_the_source_lists_and_downloads(
        ms, monkeypatch, include, want):
    import asyncio
    _configure(monkeypatch)
    ms.tree = {"A": [_file("a1", "slab-pour.txt"), _folder("A2", "deeper")],
               "A2": [_file("a2", "rebar-cover.txt")]}
    ms.files = {"a1": b"Pour sequence one.", "a2": b"Cover 40 mm."}
    with TestClient(app) as c:
        _sign_in(c)
        pid = _project(c, "Narrowed")
    token = asyncio.run(onedrive.get_access_token(USER))
    src = onedrive._source(token, ("d1", "A"))

    async def _list_and_fetch():
        async with src.open_client() as client:
            entries = await src.list_children(client, ("d1", "A"))
            files = [e for e in entries if not e.is_folder]
            # One chosen file: a source whose only listing is that file.
            one = onedrive._single_item_source(token, files[0])
            assert one.source_label == "onedrive_oauth_single"
            assert await one.list_children(client, ("d1", "A")) == [files[0]]
            assert await one.download(client, files[0]) == await src.download(client, files[0])
            return entries, await src.download(client, files[0])
    entries, (raw, name) = asyncio.run(_list_and_fetch())
    assert [(e.name, e.is_folder, e.source_id) for e in entries] == [
        ("slab-pour.txt", False, "d1!a1"), ("deeper", True, "d1!A2")]
    assert (raw, name) == (b"Pour sequence one.", "slab-pour.txt")

    job_id = f"narrow-{include[0][1:]}"
    onedrive._ONEDRIVE_FOLDER_JOBS[job_id] = {"job_id": job_id, "status": "queued"}
    req = onedrive.OneDriveIndexFolderRequest(folder_id="A", drive_id="d1",
                                              include_extensions=include)
    asyncio.run(onedrive._run_index_folder_bg(project_id=pid, user_id=USER, req=req,
                                              job_id=job_id))
    job = onedrive._ONEDRIVE_FOLDER_JOBS.pop(job_id)
    assert job["status"] == "done" and job["imported_count"] == len(want)
    with TestClient(app) as c:
        assert _doc_names(c, pid) == want

    # The same walk, called directly, finds everything already there.
    bg = BackgroundTasks()
    again = asyncio.run(cloud_import.walk_into_project(
        onedrive._source(token, ("d1", "A")), project_id=pid, user_id=USER,
        allowed_extensions=set(include), background_tasks=bg))
    assert again["imported_count"] == 0
    assert asyncio.run(cloud_import.drain_index_tasks(bg)) == []


@pytest.mark.parametrize("bad_name,bad_status,redirect", [
    ("site-tool.exe", 415, "https://app.example.test/cb-one"),
    ("gone-note.txt", 502, "https://app.example.test/cb-two"),
])
def test_refusals_are_answers_and_indexing_is_queued(ms, monkeypatch, bad_name, bad_status,
                                                     redirect):
    """Every refusal on the loop is a reasoned answer: a refused token
    exchange, another user's project, a file that cannot come in, a job that
    is not this project's. A good file's indexing is queued, not run inline."""
    import asyncio
    _configure(monkeypatch)
    monkeypatch.setenv("AZURE_REDIRECT_URI", redirect)
    ms.tree = {"root": [_file("g1", "good-note.txt"), _file("b1", bad_name)]}
    ms.files = {"g1": b"Good note body."} if bad_status == 502 else {
        "g1": b"Good note body.", "b1": b"MZ"}
    from app.core import projects
    with TestClient(app) as c:
        ms.token_status = 400
        url, r = _sign_in(c)
        assert parse_qs(urlparse(url).query)["redirect_uri"] == [redirect]
        assert ms.token_forms[-1]["redirect_uri"] == redirect
        assert r.headers["location"].endswith("onedrive=error&reason=exchange_failed")
        assert c.get(app.url_path_for("onedrive_status"), headers=H).json()["connected"] is False
        ms.token_status = 200
        assert "onedrive=connected" in _sign_in(c)[1].headers["location"]

        from app.core import users
        users.ensure_user_exists("someone-else")
        theirs = projects.create_project(name="Not mine", user_id="someone-else")["id"]
        mine = _project(c, "Mine")
        assert c.post(app.url_path_for("onedrive_import", project_id=theirs), headers=H,
                      json={"file_id": "g1", "drive_id": "d1",
                            "name": "good-note.txt"}).status_code == 404
        r = c.post(app.url_path_for("onedrive_import", project_id=mine), headers=H,
                   json={"file_id": "b1", "drive_id": "d1", "name": bad_name})
        assert r.status_code == bad_status
        err = r.json()["error"]
        assert err["code"] == "NOT_IMPORTED" and err["details"]["name"] == bad_name
        assert _doc_names(c, mine) == []

        onedrive._ONEDRIVE_FOLDER_JOBS["their-job"] = {"job_id": "their-job",
                                                        "project_id": theirs}
        for pid, job in ((mine, "their-job"), (mine, "no-such-job"), (theirs, "their-job")):
            assert c.get(app.url_path_for("onedrive_index_folder_status", project_id=pid,
                                          job_id=job), headers=H).status_code == 404
        onedrive._ONEDRIVE_FOLDER_JOBS.pop("their-job")

        # An expired sign-in whose refresh Microsoft refuses: a 409 that names
        # Microsoft's reason, and the stored sign-in is left as it was.
        tok = drive_auth.load_token(USER, provider="onedrive")
        tok["expiry"] = time.time() - 10
        drive_auth.save_token(USER, tok, provider="onedrive")
        ms.token_status = 400
        r = c.get(app.url_path_for("onedrive_files"), headers=H)
        assert r.status_code == 409 and "HTTP 400: invalid_grant" in r.text
        assert drive_auth.load_token(USER, provider="onedrive") == tok
        ms.token_status = 200

    indexed: list = []

    async def index_spy(project_id, doc_id):
        indexed.append(doc_id)
        return {"error": "ZERO_CHUNK", "doc_id": doc_id}
    monkeypatch.setattr(cloud_import.doc_index, "maybe_eager_index", index_spy)
    token = asyncio.run(onedrive.get_access_token(USER))
    bg = BackgroundTasks()
    out = asyncio.run(cloud_import.walk_into_project(
        onedrive._source(token, ("", "")), project_id=mine, user_id=USER,
        allowed_extensions={".txt"}, background_tasks=bg))
    doc_id = out["imported"][0]["doc_id"]
    assert out["imported_count"] == 1 and len(bg.tasks) == 1 and indexed == []
    assert asyncio.run(cloud_import.drain_index_tasks(bg)) == [
        {"error": "ZERO_CHUNK", "doc_id": doc_id}]
    assert indexed == [doc_id]
