"""An answer written into the user's own Google Sheets, through the routes the
page uses, against a fake Google. Nothing is written by the tool, by the
export route or by a connection: only by the user's press on the card."""
from __future__ import annotations

import io
import re
import time
import uuid

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from openpyxl import Workbook, load_workbook
from sqlalchemy import update
from sqlalchemy.exc import InterfaceError, OperationalError

from app.core import agent_memory, byte_store, cleanup, confirm, jwt_auth, users
from app.core import deliveries, drive_auth, google_sheets, sheet_delivery
from app.core import projects as store
from app.core.db import SessionLocal
from app.core.models import Confirmation, Delivery
from tests._fixture_values import PASSWORD

ANSWERS = [
    ("## Trench quantities\n\nThe trench is 42.5 m long.\n\n| Item | Length (m) | Cost |\n|---|---|---|\n"
     "| 1.2.3 | 42.5 | AED 1,200.50 |\n| 1.2.4 | 7.25 | AED 300.00 |",
     [{"figure": "42.5 m", "source": "project_document", "doc_name": "Trench Notes.pdf", "page": 4},
      {"figure": "AED 1,200.50", "source": "calculator", "traces_to": "cost of works"},
      {"figure": "AED 300.00", "source": None}], [42.5, 7.25], [1200.5, 300.0]),
    ("## كميات الحفر\n\nعرض القاعدة 2.4 m حسب المخطط.\n\n| البند | الطول | التكلفة |\n|---|---|---|\n"
     "| 0012 | 1,310 m | SAR 9,000 |\n| 0013 | 64 m | SAR 85.75 |",
     [{"figure": "2.4 m", "source": "user_input"},
      {"figure": "1,310 m", "source": None, "said_in": {"chat": "c", "on": "2026-10-02"}},
      {"figure": "SAR 9,000", "source": "general_knowledge"},
      {"figure": "64 m", "source": "own_working", "traces_to": "own working"}, {"figure": "SAR 85.75", "source": None}],
     [1310, 64], [9000, 85.75]),
]


class FakeGoogle:
    """What Google holds, and how it answers. ``faults`` are taken one per
    request of that step: a status, or an exception."""

    def __init__(self):
        self.files, self.asked, self.faults, self.pending = {}, [], {}, {}
        self.incomplete = False

    def fault(self, step, *what):
        self.faults[step] = list(what)

    def _faulty(self, step):
        queue = self.faults.get(step) or []
        if not queue:
            return None
        what = queue.pop(0)
        if isinstance(what, Exception):
            raise what
        status, reason = what if isinstance(what, tuple) else (what, "")
        return status and httpx.Response(status, json={"error": {"errors": [{"reason": reason}]}})

    async def request(self, method, url, **kw):
        assert url.startswith("https://www.googleapis.com/"), url
        self.asked.append((method, url))
        if method == "GET":
            bad = self._faulty("find")
            wanted = re.search(r"key='shovel_delivery' and value='(\w+)'", kw["params"]["q"]).group(1)
            hits = [{"id": i} for i, f in self.files.items() if f["mark"] == wanted]
            return bad or httpx.Response(200, json={"incompleteSearch": self.incomplete, "files": hits})
        if method == "POST":
            bad = self._faulty("open")
            if bad:
                return bad
            where = f"https://www.googleapis.com/upload/drive/v3/files?upload_id={uuid.uuid4().hex}"
            self.pending[where] = {**kw["json"], "got": b"", "token": kw["headers"]["Authorization"]}
            return httpx.Response(200, headers={"Location": where})
        up = self.pending[url]
        total = int(kw["headers"]["Content-Range"].rsplit("/", 1)[1])
        asking = kw["headers"]["Content-Range"].startswith("bytes */")
        bad = self._faulty("status" if asking else "send")
        if bad:
            return bad
        up["got"] += kw["content"]
        if len(up["got"]) < total:
            return httpx.Response(308, headers={"Range": f"bytes=0-{len(up['got']) - 1}"} if up["got"] else {})
        if "id" not in up:
            up["id"] = uuid.uuid4().hex
            self.files[up["id"]] = {"name": up["name"], "mark": up["appProperties"]["shovel_delivery"],
                                    "data": up["got"], "type": up["mimeType"], "token": up["token"]}
        self._faulty("reply")
        return httpx.Response(200, json={"id": up["id"], "webViewLink": f"https://docs.google.com/{up['id']}"})


@pytest.fixture
def google(monkeypatch):
    fake = FakeGoogle()

    async def no_wait(*_a, **_k):
        return None

    monkeypatch.setattr(google_sheets, "_request", fake.request)
    monkeypatch.setattr(google_sheets, "_wait", no_wait)
    return fake


@pytest.fixture(autouse=True)
def _on(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("DOCUMENT_STORE_ROOT", raising=False)
    monkeypatch.setenv("GOOGLE_SHEETS_ENABLED", "true")
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "client")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "secret")
    monkeypatch.setenv("DEPLOYMENT_PROFILE", "cloud")


@pytest.fixture(scope="module")
def client():
    from app.main import app

    with TestClient(app) as held:
        yield held


class Person:
    def __init__(self, client, project=None, account="one@example.com", scopes=(drive_auth.READ, drive_auth.FILE)):
        self.client = client
        self.id = users.create_user(f"g{uuid.uuid4().hex[:10]}@example.com", PASSWORD)["id"]
        self.headers = {"Authorization": f"Bearer {jwt_auth.create_token(self.id)}"}
        self.project = project or store.create_project(f"Synthetic {uuid.uuid4().hex[:6]}", user_id=self.id)["id"]
        self.chat = f"ws-{self.project}-{uuid.uuid4().int % 10**13}"
        self.connect(account, scopes)

    def connect(self, account, scopes):
        token = {"access_token": f"t-{account}", "refresh_token": "r", "expiry": time.time() + 3000, "email": account}
        drive_auth.save_token(self.id, {**token, **({"scopes": list(scopes)} if scopes else {})})

    def answered(self, content, provenance=()):
        """An answer with these sources, and none of a turn that ran before."""
        agent_memory.get_or_create_conversation(self.chat, "project-assistant", self.project, owner_id=self.id)
        agent_memory.append_message(self.chat, "user", "What are the quantities?")
        return agent_memory.append_message(self.chat, "assistant", content, list(provenance or ()))["id"]

    def call(self, method, path, **kw):
        return self.client.request(method, path, headers=self.headers, **kw)

    def prepare(self, message=None, **query):
        query = {"format": "xlsx", "scope": "document", "to": "google_sheet", **query}
        if message:
            query["message_id"] = message
        return self.call("POST", f"/v1/projects/{self.project}/conversations/{self.chat}/export", params=query)

    def press(self, card, version=None):
        return self.call("POST", f"/v1/confirmations/{card['id']}/confirm",
                         json={"version": version or card["version"]})

    def sent(self):
        return self.call("GET", "/v1/deliveries", params={"conversation_id": self.chat}).json()["deliveries"]


def _held_files(tmp_path):
    root = byte_store.store_root()
    import os
    return [n for n in os.listdir(root) if n.startswith("confirmation-")] if os.path.isdir(root) else []


@pytest.mark.parametrize("answer,figures,lengths,costs", ANSWERS)
def test_an_answer_becomes_one_sheet_when_its_card_is_pressed(client, google, tmp_path, answer, figures, lengths, costs):
    me = Person(client)
    message = me.answered(answer, figures)
    reply = me.prepare(message)
    assert reply.status_code == 202, reply.text
    card = reply.json()
    # Prepared, shown whole, and nothing has left.
    assert google.asked == [] and me.sent() == []
    assert card["state"] == "waiting" and card["card"]["account"] == "one@example.com"
    assert card["card"]["tabs"] == ["Message", "Table 1", "Sources"] and card["card"]["text_cells"] == 2
    assert "payload" not in card and "file" not in card and len(_held_files(tmp_path)) == 1
    assert me.call("GET", "/v1/confirmations", params={"conversation_id": me.chat}).json()["confirmations"] == [card]

    done = me.press(card).json()
    assert done["state"] == "done", done
    (made,) = google.files.values()
    assert made["type"] == "application/vnd.google-apps.spreadsheet" and made["token"] == "Bearer t-one@example.com"
    (row,) = me.sent()
    assert (row["state"], row["message_id"], row["id"]) == ("sent", message, made["mark"])
    assert row["url"].startswith("https://docs.google.com/") and row["again"] is False
    # What the card held is gone; what it was stays.
    assert done["card"] is None and _held_files(tmp_path) == []
    assert me.press(card).status_code == 409 and len(google.files) == 1

    wb = load_workbook(io.BytesIO(made["data"]))
    table = wb["Table 1"]
    assert [c.value for c in table["B"][1:]] == lengths and [c.value for c in table["C"][1:]] == costs
    assert all(isinstance(c.value, str) for c in table["A"])
    rows = [[c or "" for c in r] for r in wb["Sources"].iter_rows(min_row=2, max_col=5, values_only=True)]
    assert [r[2] for r in rows[:len(figures)]] == [f["figure"] for f in figures]
    for tab, cell, figure, source, _page in rows[:len(figures)]:
        number = float(re.search(r"\d[\d,]*\.?\d*", figure).group(0).replace(",", ""))
        assert str(number) in str(wb[tab][cell].value) or wb[tab][cell].value == number, (tab, cell, figure)
        assert source


@pytest.mark.parametrize("which,sources", [
    (0, ["Trench Notes.pdf", "Calculation: cost of works", "No source"]),
    (1, ["Your own words", "Said in your earlier chat of 2026-10-02. No source.", "General knowledge",
         "Own working: own working", "No source"])])
def test_the_sources_tab_says_where_each_figure_came_from(client, google, which, sources):
    answer, figures, *_ = ANSWERS[which]
    me = Person(client)
    me.press(me.prepare(me.answered(answer, figures)).json())
    wb = load_workbook(io.BytesIO(list(google.files.values())[-1]["data"]))
    assert [c.value for c in wb["Sources"]["D"][1:len(sources) + 1]] == sources
    assert bool(wb["Table 1"].sheet_view.rightToLeft) is ("كميات" in answer)


@pytest.mark.parametrize("scope", ["document", "message", "answers"])
@pytest.mark.parametrize("answer,figures,lengths,costs", ANSWERS)
def test_the_excel_download_is_what_it_was(client, google, monkeypatch, answer, figures, lengths, costs, scope):
    me = Person(client)
    message = me.answered(answer, figures)
    path = f"/v1/projects/{me.project}/conversations/{me.chat}/export"
    ask = {"format": "xlsx", "scope": scope, "message_id": message}
    plain = me.call("POST", path, params=ask)
    named = me.call("POST", path, params={**ask, "to": "file"})
    monkeypatch.setenv("GOOGLE_SHEETS_ENABLED", "false")
    off = me.call("POST", path, params=ask)

    def cells(reply):
        assert reply.status_code == 200
        wb = load_workbook(io.BytesIO(reply.content))
        return [(ws.title, [[c.value for c in r] for r in ws.iter_rows()]) for ws in wb if ws.title != "Message"]
    assert cells(plain) == cells(named) == cells(off) and google.asked == []
    assert plain.headers["content-disposition"] == off.headers["content-disposition"]
    assert me.prepare(message, scope=scope).status_code == 404  # off: there is no such destination


@pytest.mark.parametrize("answer,figures", [a[:2] for a in ANSWERS])
def test_the_samples_are_recorded_as_the_platform_records_them(answer, figures):
    from app.agents.citation_provenance import figure_provenance

    _text, entries = figure_provenance(answer, None, [{"role": "user", "content": answer}])
    assert [e["figure"] for e in entries] == [f["figure"] for f in figures]


def _from(doc, page, *figures):
    return [{"figure": f, "source": "project_doc", "doc_name": doc, "page": page} for f in figures]


@pytest.mark.parametrize("answer,figures,want", [
    # The title names a figure of the text, and leaves the text for the first cell.
    ("# Sizes for the 1.5 m wall\n\nThe trench width is 1.5 m.\n\nThe wall height is 1.5 m.",
     _from("Wall.pdf", 9, "1.5 m") + _from("Trench.pdf", 4, "1.5 m") + _from("Wall.pdf", 9, "1.5 m"),
     [("Message", "A1", "Wall.pdf"), ("Message", "A4", "Trench.pdf"), ("Message", "A5", "Wall.pdf")]),
    ("**جدار بارتفاع 2 m**\n\n| البند | القياس |\n|---|---|\n| خندق | 2 m |\n| جدار | 2 m |",
     _from("ب.pdf", 1, "2 m") + _from("أ.pdf", 7, "2 m") + _from("ب.pdf", 1, "2 m"),
     [("Message", "A1", "ب.pdf"), ("Table 1", "B2", "أ.pdf"), ("Table 1", "B3", "ب.pdf")]),
    # A figure that did not come along with the text: which is which is not known.
    ("The trench is 3 m wide.\n\nThe wall is 3 m high.\n\nThe slab is 4 m long.",
     _from("Wall.pdf", 9, "3 m") + _from("Trench.pdf", 4, "3 m", "3 m") + _from("Slab.pdf", 2, "4 m"),
     [("", "", "Wall.pdf"), ("", "", "Trench.pdf"), ("", "", "Trench.pdf"), ("", "", "Slab.pdf")]),
    # Number and unit written apart are no figure of the record: no other's source stands in for them.
    ("Sizes follow, as asked.\n\n| Item | Size |\n|---|---|\n| Wall height | **1.5** m |\n| Trench width | 1.5 m |",
     _from("Trench.pdf", 4, "1.5 m"), [("Table 1", "B3", "Trench.pdf")]),
    ("The wall is `3` m high.\n\nThe trench is 3 m wide.", _from("Trench.pdf", 4, "3 m"),
     [("Message", "A5", "Trench.pdf")]),
    # A list keeps its numbers, and a line that only names a source is not written.
    ("1. The wall is 3 m high.\n2. The trench is 3 m wide.\n\nSource: Wall 3 m high.pdf",
     _from("Wall.pdf", 9, "3 m") + _from("Trench.pdf", 4, "3 m") + _from("Wall.pdf", 9, "3 m"),
     [("Message", "A4", "Wall.pdf"), ("Message", "A5", "Trench.pdf"), ("", "", "Wall.pdf")])])
def test_a_cell_is_never_given_another_cells_source(client, google, answer, figures, want):
    me = Person(client)
    me.press(me.prepare(me.answered(answer, figures)).json())
    (made,) = google.files.values()
    rows = load_workbook(io.BytesIO(made["data"]))["Sources"].iter_rows(min_row=2, max_col=4, values_only=True)
    assert [(r[0] or "", r[1] or "", r[3]) for r in rows][:len(want)] == want


@pytest.mark.parametrize("first_recorded", [True, False])
def test_answers_written_together_keep_their_own_sources(client, google, first_recorded):
    me = Person(client)
    me.answered("The trench is 3 m wide.", _from("Trench.pdf", 4, "3 m") if first_recorded else None)
    me.answered("The wall is 3 m high.", _from("Wall.pdf", 9, "3 m"))
    me.press(me.prepare(scope="answers").json())
    (made,) = google.files.values()
    wb = load_workbook(io.BytesIO(made["data"]))
    rows = [r for r in wb["Sources"].iter_rows(min_row=2, max_col=4, values_only=True) if r[2]]
    assert [r[3] for r in rows] == ["Trench.pdf"] * first_recorded + ["Wall.pdf"]
    for tab, cell, _figure, source in rows:
        assert source.removesuffix(".pdf").lower() in wb[tab][cell].value


@pytest.mark.parametrize("words", ["It is 3 m wide.", "عرضه 3 m."])
def test_two_answers_of_the_same_words_keep_their_own_sources(client, google, words):
    me = Person(client)
    me.answered(words, _from("Trench.pdf", 4, "3 m"))
    me.answered(words, _from("Wall.pdf", 9, "3 m"))
    me.press(me.prepare(scope="answers").json())
    (made,) = google.files.values()
    rows = load_workbook(io.BytesIO(made["data"]))["Sources"].iter_rows(min_row=2, max_col=4, values_only=True)
    first, second = [r for r in rows if r[2]]
    assert (first[3], second[3]) == ("Trench.pdf", "Wall.pdf") and first[1] != second[1]


@pytest.mark.parametrize("text", [
    "# Trench\n\nIt is **3 m** wide.\n\n| Item | m |\n|---|---|\n| Wall | 2 |\n\nThen the wall.\n\n| A | B |\n|---|---|\n| 1 | 2 |",
    "| البند | م |\n|---|---|\n| خندق | 3 |", "Only words, 4 m."])
def test_the_cells_are_those_the_workbook_has(text):
    """The places of the figures are read from the same steps as the file."""
    from app.routers import exports

    wb = load_workbook(exports._render_message_xlsx("P", text, "c"))
    cells = exports._cells_in_order(text)
    assert len(cells) == len({c[:2] for c in cells}) and all(wb[t][c].value == words for t, c, words in cells)
    written = [c for ws in wb for row in ws.iter_rows(min_row=4 if ws.title == "Message" else 1) for c in row if c.value]
    assert len(written) == len(cells)


@pytest.mark.parametrize("fmt", ["xlsx", "docx"])
def test_what_a_kept_report_was_made_from_is_as_before(client, google, monkeypatch, fmt):
    """A file is kept once under what it was made from: a word more in it and
    the same report is kept again."""
    from app.routers import exports

    kept = []
    monkeypatch.setattr(exports, "_save_produced_to_session", lambda *_a, source, **_k: kept.append(source))
    me = Person(client)
    me.answered("It is 3 m wide.", _from("Trench.pdf", 4, "3 m"))
    path = f"/v1/projects/{me.project}/conversations/{me.chat}/export"
    assert me.call("POST", path, params={"format": fmt, "scope": "answers"}).status_code == 200
    assert [sorted(p) for p in kept[0]["pairs"]] == [["answer", "label", "question"]]


@pytest.mark.parametrize("to,fmt,switch,status", [
    ("file", "docx", "false", None), ("file", "xlsx", "true", None), ("google_sheet", "xlsx", "true", None),
    ("google_sheet", "xlsx", "false", 404), ("google_sheet", "docx", "true", 422)])
def test_where_an_export_may_go_is_said_before_any_work(google, monkeypatch, to, fmt, switch, status):
    from app.routers import exports

    monkeypatch.setenv("GOOGLE_SHEETS_ENABLED", switch)
    if status is None:
        assert exports._may_go_to(to, fmt) is None
        return
    with pytest.raises(HTTPException) as stop:
        exports._may_go_to(to, fmt)
    assert stop.value.status_code == status


# -- what Google may answer ---------------------------------------------------

@pytest.mark.parametrize("step,fault,code", [
    ("open", [401], "not_connected"), ("open", [(403, "insufficientPermissions")], "not_allowed"),
    ("open", [(403, "storageQuotaExceeded")], "drive_full"), ("open", [429] * 4, "google_busy"),
    ("open", [500] * 4, "google_busy"), ("open", [httpx.ConnectError("x")] * 4, "google_busy"),
    ("open", [400], "google_refused"), ("send", [(403, "storageQuotaExceeded")], "drive_full"),
    ("send", [401], "not_connected")])
def test_a_refusal_is_said_and_leaves_no_sheet(client, google, step, fault, code):
    me = Person(client)
    google.fault(step, *fault)
    done = me.press(me.prepare(me.answered(ANSWERS[0][0])).json()).json()
    (row,) = me.sent()
    assert (row["state"], row["error_code"], row["again"]) == ("failed", code, True)
    assert row["reason"] == google_sheets.WORDS[code] and done["result"]["delivery"]["state"] == "failed"
    assert google.files == {}
    # The user's press makes it again from the stored answer: one sheet.
    again = me.call("POST", f"/v1/deliveries/{row['id']}/again").json()
    assert again["state"] == "sent" and len(google.files) == 1
    assert me.call("POST", f"/v1/deliveries/{row['id']}/again").status_code == 409 and len(google.files) == 1


@pytest.mark.parametrize("step,fault", [
    ("open", [429, 503]), ("open", [(403, "userRateLimitExceeded")]), ("send", [503]), ("send", [429, 500]),
    ("reply", [httpx.ReadError("x")]), ("send", [500, 500, 500, 500])])
def test_a_busy_google_or_a_lost_reply_still_ends_in_one_sheet_or_an_honest_unknown(client, google, step, fault):
    me = Person(client)
    google.fault(step, *fault)
    me.press(me.prepare(me.answered(ANSWERS[1][0])).json())
    (row,) = me.sent()
    if len(google.files) == 1:
        assert row["state"] == "sent" and row["url"]
    else:
        assert (row["state"], google.files) == ("unknown", {}) and "not known" in row["reason"]


@pytest.mark.parametrize("answer", [a[0] for a in ANSWERS])
def test_an_upload_cut_in_the_middle_goes_on_from_where_it_stopped(client, google, monkeypatch, answer):
    me, real, cut = Person(client), google.request, []

    async def half(method, url, **kw):
        if method == "PUT" and not cut and not kw["headers"]["Content-Range"].startswith("bytes */"):
            cut.append(len(kw["content"]) // 2)
            google.pending[url]["got"] = kw["content"][:cut[0]]
            return httpx.Response(503)
        return await real(method, url, **kw)

    monkeypatch.setattr(google_sheets, "_request", half)
    card = me.prepare(me.answered(answer)).json()
    assert me.press(card).json()["state"] == "done" and cut
    (file,) = google.files.values()
    assert load_workbook(io.BytesIO(file["data"]))


@pytest.mark.parametrize("arrives", [True, False])
def test_an_unknown_one_is_looked_for_before_it_is_written_again(client, google, arrives):
    me = Person(client)
    google.fault("reply" if arrives else "send", httpx.ReadError("x"))
    google.fault("find", 500, 500, 500)
    me.press(me.prepare(me.answered(ANSWERS[0][0])).json())
    (row,) = me.sent()
    assert row["state"] == "unknown" and row["again"] and len(google.files) == int(arrives)
    again = me.call("POST", f"/v1/deliveries/{row['id']}/again").json()
    assert again["state"] == "sent" and len(google.files) == 1


@pytest.mark.parametrize("there", [True, False])
def test_a_search_that_did_not_look_everywhere_is_no_answer(client, google, there):
    me = Person(client)
    google.incomplete = True
    google.fault("reply" if there else "send", httpx.ReadError("x"))
    me.press(me.prepare(me.answered(ANSWERS[0][0])).json())
    (row,) = me.sent()
    assert row["state"] == ("sent" if there else "unknown")
    if not there:
        assert me.call("POST", f"/v1/deliveries/{row['id']}/again").json()["state"] == "unknown" and not google.files


@pytest.mark.parametrize("elsewhere", ["https://example.com/upload", "http://www.googleapis.com/upload", ""])
def test_the_file_goes_to_google_and_nowhere_else(client, google, monkeypatch, elsewhere):
    me, real = Person(client), google.request

    async def redirected(method, url, **kw):
        reply = await real(method, url, **kw)
        return httpx.Response(200, headers={"Location": elsewhere}) if method == "POST" else reply

    monkeypatch.setattr(google_sheets, "_request", redirected)
    me.press(me.prepare(me.answered(ANSWERS[0][0])).json())
    assert me.sent()[0]["error_code"] == "google_refused" and [m for m, _ in google.asked] == ["POST"]


# -- whose it is, and what is asked again at the press -------------------------

@pytest.mark.parametrize("sent,waits", [(0, 1), (1, 0)])
def test_another_user_cannot_see_press_or_send_it(client, google, sent, waits):
    google.fault("open", 400)
    me, other = Person(client), Person(client)
    first, second = (me.prepare(me.answered(ANSWERS[i][0])).json() for i in (sent, waits))
    me.press(first)
    (row,) = me.sent()
    for path, method, kw in [
            (f"/v1/confirmations/{second['id']}/confirm", "POST", {"json": {"version": second["version"]}}),
            (f"/v1/confirmations/{second['id']}", "DELETE", {}), (f"/v1/deliveries/{row['id']}", "GET", {}),
            (f"/v1/deliveries/{row['id']}/again", "POST", {})]:
        assert other.call(method, path, **kw).status_code == 404, path
    for path in ("/v1/confirmations", "/v1/deliveries"):
        held = other.call("GET", path, params={"conversation_id": me.chat}).json()
        assert list(held.values()) == [[]]
    assert google.files == {} and me.call("GET", f"/v1/deliveries/{row['id']}").json()["id"] == row["id"]


@pytest.mark.parametrize("method,path", [
    ("GET", "/v1/confirmations?conversation_id=x"), ("GET", "/v1/deliveries?conversation_id=x"),
    ("POST", "/v1/deliveries/x/again"), ("DELETE", "/v1/confirmations/x")])
def test_an_api_key_has_no_cards(client, method, path):
    from app.core.auth import dev_key

    key = {"Authorization": f"Bearer {dev_key()}"}
    assert client.request(method, path, headers=key).status_code == 403


@pytest.mark.parametrize("gone", ["project", "answer", "permission", "account", "switch", "date", "card"])
def test_the_press_asks_everything_again_today(client, google, monkeypatch, gone):
    me = Person(client)
    message = me.answered(ANSWERS[0][0])
    card = me.prepare(message).json()
    version = None
    if gone == "project":
        assert store.delete_project(me.project)
    elif gone == "answer":
        monkeypatch.setattr(agent_memory, "get_message", lambda *_a: None)
    elif gone == "permission":
        me.connect("one@example.com", (drive_auth.READ,))
    elif gone == "account":
        me.connect("two@example.com", (drive_auth.READ, drive_auth.FILE))
    elif gone == "switch":
        monkeypatch.setenv("GOOGLE_SHEETS_ENABLED", "false")
    elif gone == "date":
        with SessionLocal() as s:
            s.execute(update(Confirmation).where(Confirmation.id == card["id"]).values(expires_at="2020-01-01T00:00:00Z"))
            s.commit()
    else:
        version = "0" * 64
    reply = me.press(card, version)
    assert reply.status_code in (404, 409), reply.text
    assert google.asked == [] and me.sent() == []


@pytest.mark.parametrize("account", ["one@example.com", "ثان@example.com"])
def test_a_card_made_before_google_was_connected_names_the_account_before_it_is_pressed(
        client, google, consent, account):
    me = Person(client)
    drive_auth.clear_token(me.id)
    card, named = me.prepare(me.answered(ANSWERS[0][0])).json(), None
    assert card["card"]["account"] == "" and me.press(card).status_code == 409
    _go(me, consent, f"{drive_auth.READ} {drive_auth.FILE}", account)
    (named,) = me.call("GET", "/v1/confirmations", params={"conversation_id": me.chat}).json()["confirmations"]
    assert named["id"] == card["id"] and named["card"] == {**card["card"], "account": account}
    # The card as it was shown before does nothing; nor does another account.
    assert me.press(card).status_code == 409
    me.connect("three@example.com", (drive_auth.READ, drive_auth.FILE))
    assert me.press(named).status_code == 409 and google.asked == []
    me.connect(account, (drive_auth.READ, drive_auth.FILE))
    assert me.press(named).json()["state"] == "done" and len(google.files) == 1
    with SessionLocal() as s:
        assert s.query(Delivery).filter_by(user_id=me.id).one().target == account


@pytest.mark.parametrize("fault", [OperationalError("busy", {}, Exception()), InterfaceError("gone", {}, Exception())])
def test_a_card_that_could_not_be_named_leaves_the_connection_and_is_refused_plainly(
        client, google, consent, monkeypatch, fault):
    me = Person(client)
    drive_auth.clear_token(me.id)
    card = me.prepare(me.answered(ANSWERS[0][0])).json()

    def fails(*_a):
        raise fault

    monkeypatch.setattr(confirm, "restate", fails)
    _asked, where = _go(me, consent, f"{drive_auth.READ} {drive_auth.FILE}", "one@example.com")
    assert "drive=connected" in where and me.call("GET", "/v1/drive/status").json()["can_write_sheets"] is True
    reply = me.press(card)
    assert reply.status_code == 409 and "connected after this card" in reply.json()["detail"] and google.asked == []


@pytest.mark.parametrize("email", ["", None])
def test_an_account_that_is_not_known_by_name_writes_nothing(client, google, consent, email):
    me = Person(client)
    me.connect(email, (drive_auth.READ, drive_auth.FILE))
    assert me.call("GET", "/v1/drive/status").json()["can_write_sheets"] is False
    assert me.press(me.prepare(me.answered(ANSWERS[0][0])).json()).status_code == 409 and google.asked == []
    before = drive_auth.load_token(me.id)
    _asked, where = _go(me, consent, f"{drive_auth.READ} {drive_auth.FILE}", email or "")
    assert "account_not_known" in where and drive_auth.load_token(me.id) == before


@pytest.mark.parametrize("held,kept", [("one@example.com", "r"), ("two@example.com", "")])
def test_a_consent_without_a_refresh_token_keeps_the_one_the_account_gave(client, consent, held, kept):
    me = Person(client, account=held)
    consent["data"] = {}
    asked = me.call("GET", "/v1/drive/connect").json()["auth_url"]
    from urllib.parse import parse_qs, urlsplit

    consent.update(data={"refresh_token": None}, email="one@example.com")
    me.client.get("/v1/drive/callback", params={"code": "c", "state": parse_qs(urlsplit(asked).query)["state"][0]},
                  follow_redirects=False)
    token = drive_auth.load_token(me.id)
    assert (token["access_token"], token["refresh_token"]) == ("new", kept)


@pytest.mark.parametrize("scopes", [None, (drive_auth.READ,)])
def test_a_card_waits_while_the_user_goes_to_google(client, google, scopes):
    me = Person(client, scopes=scopes)
    card = me.prepare(me.answered(ANSWERS[1][0])).json()
    assert me.press(card).status_code == 409 and google.asked == []
    me.connect("one@example.com", (drive_auth.READ, drive_auth.FILE))
    assert me.press(card).json()["state"] == "done" and len(google.files) == 1


@pytest.mark.parametrize("cells,status", [(5, 422), (10_000, 202)])
def test_a_workbook_past_the_limit_is_refused_with_its_count(client, google, monkeypatch, cells, status):
    monkeypatch.setenv("GOOGLE_SHEETS_MAX_CELLS", str(cells))
    me = Person(client)
    reply = me.prepare(me.answered(ANSWERS[0][0]))
    assert reply.status_code == status
    assert status == 202 or re.search(r"\d+ filled cells", reply.json()["detail"])


ACTS = [{"id": "A1", "name": "Dig", "duration_days": 4, "predecessors": []},
        {"id": "A2", "name": "Pour", "duration_days": 2, "predecessors": ["A1"]}]


@pytest.mark.parametrize("route,body", [
    ("schedule", {"activities": ACTS}), ("cost-schedule", {"activities": ACTS}),
    ("evm", {"bac": 1000, "periods": [{"period": "M1", "pv": 100, "ev": 90, "ac": 95}]}),
    ("cost-boq", {"categories": [{"name": "Earthworks", "items": [
        {"item_no": "1", "description": "Dig", "unit": "m3", "qty": 5, "rate": 20}]}]})])
def test_every_other_workbook_ends_the_same_way(client, google, route, body):
    """Routes that make a workbook from the request, not from an answer."""
    me = Person(client)
    path = f"/v1/projects/{me.project}/export/{route}"
    plain = me.call("POST", path, json=body)
    card = me.call("POST", path, json=body, params={"to": "google_sheet"})
    assert plain.status_code == 200 and card.status_code == 202, (plain.text[:200], card.text[:200])
    assert me.press(card.json()).json()["state"] == "done" and len(google.files) == 1
    with SessionLocal() as s:
        (row,) = [r.id for r in s.query(Delivery).filter(Delivery.user_id == me.id)]
        # Not made from a stored answer: such a one is prepared again, not repeated.
        s.execute(update(Delivery).where(Delivery.id == row).values(state="failed"))
        s.commit()
    assert me.call("POST", f"/v1/deliveries/{row}/again").status_code == 409


@pytest.mark.parametrize("fmt,status", [("pdf", 422), ("xlsx", 202)])
def test_only_a_workbook_goes_to_a_sheet(client, google, fmt, status):
    me = Person(client)
    assert me.call("POST", f"/v1/projects/{me.project}/export/schedule", json={"activities": ACTS},
                   params={"to": "google_sheet", "format": fmt}).status_code == status


# -- a process that died, and what is over --------------------------------------

@pytest.mark.parametrize("arrived,why", [(True, None), (False, None), (False, "down"), (False, "disconnected")])
def test_a_process_that_died_while_writing_is_settled_by_asking_google(client, google, arrived, why):
    me = Person(client)
    message = me.answered(ANSWERS[0][0])
    row = deliveries.start("google_sheets", f"k{uuid.uuid4().hex}", me.id, project_id=me.project,
                           conversation_id=me.chat, message_id=message, target="one@example.com")
    if arrived:
        google.files["f1"] = {"mark": row["id"]}
    path = f"/v1/deliveries/{row['id']}"
    assert me.call("GET", path).json()["state"] == "writing" and google.asked == []  # still at it
    with SessionLocal() as s:
        s.execute(update(Delivery).where(Delivery.id == row["id"]).values(beat_at="2020-01-01T00:00:00Z"))
        s.commit()
    if why == "down":
        google.fault("find", *[httpx.ConnectError("x")] * 9)
    elif why == "disconnected":
        drive_auth.clear_token(me.id)
    now = me.call("GET", path).json()
    assert now["state"] == ("sent" if arrived else "unknown")
    # Not known is said as not known: a row without a reason reads as written.
    assert now["reason"] == (None if arrived else google_sheets.WORDS["not_known"])
    assert {m for m, _ in google.asked} == (set() if why == "disconnected" else {"GET"})


@pytest.mark.parametrize("step", ["open", "send"])
def test_a_fault_of_our_own_while_it_is_sent_is_said_as_not_known(client, google, step):
    me = Person(client)
    google.fault(step, ZeroDivisionError("ours"))
    me.press(me.prepare(me.answered(ANSWERS[0][0])).json())
    (row,) = me.sent()
    assert (row["state"], row["reason"]) == ("unknown", google_sheets.WORDS["not_known"])


@pytest.mark.parametrize("state", ["failed", "unknown"])
def test_two_presses_to_write_it_again_send_it_once(client, google, state):
    """The row is taken as it was read: the one that comes second finds it changed."""
    me = Person(client)
    row = deliveries.start("google_sheets", uuid.uuid4().hex, me.id, project_id=me.project,
                           conversation_id=me.chat, message_id=me.answered(ANSWERS[0][0]))
    with SessionLocal() as s:
        s.execute(update(Delivery).where(Delivery.id == row["id"]).values(state=state, worker=None))
        s.commit()
    read = deliveries.get(row["id"], me.id)
    first = deliveries._take(read, 2)
    assert first and deliveries._take(read, 2) is None and deliveries._take(read, 3) is None
    # Neither may an earlier attempt, or an earlier state, end it now.
    for stale in ({**first, "attempt": 1}, {**first, "state": state}, {**first, "worker": "another"}):
        assert not deliveries._change(stale, state="sent")
    now = deliveries.get(row["id"], me.id)
    assert (now["state"], now["attempt"], now["worker"]) == ("writing", 2, first["worker"])


@pytest.mark.parametrize("fault", [None, RuntimeError("one bad pass")])
def test_the_hourly_loop_runs_the_clean_up(monkeypatch, fault):
    """``_plaintext_sweep_loop``, as the running app starts it."""
    from app.main import app

    monkeypatch.setenv("PLAINTEXT_SWEEP_INTERVAL_SECONDS", "0")
    ran = []

    def run():
        ran.append(1)
        if fault:
            raise fault

    monkeypatch.setattr(cleanup, "run", run)
    with TestClient(app):
        for _ in range(100):
            if len(ran) > 1:
                break
            time.sleep(0.05)
    assert len(ran) > 1


@pytest.mark.parametrize("how", ["cleared", "deleted", "removed", "expired"])
def test_a_card_that_is_over_keeps_no_words_and_no_file(client, google, monkeypatch, tmp_path, how):
    me = Person(client)
    card = me.prepare(me.answered(ANSWERS[1][0])).json()
    assert len(_held_files(tmp_path)) == 1
    if how == "cleared":
        agent_memory.clear_conversation(me.chat)
    elif how == "deleted":
        agent_memory.delete_conversation(me.chat)
    elif how == "removed":
        assert me.call("DELETE", f"/v1/confirmations/{card['id']}").status_code == 200
    else:
        monkeypatch.setenv("GOOGLE_SHEETS_ENABLED", "false")  # it runs whatever the switches say
        with SessionLocal() as s:
            s.execute(update(Confirmation).where(Confirmation.id == card["id"]).values(expires_at="2020-01-01T00:00:00Z"))
            s.commit()
        assert cleanup.run()["confirmations"]["expired"] == 1 and cleanup.run()["confirmations"]["expired"] == 0
    row = confirm.get(card["id"], me.id)
    assert (row["payload"], row["card"], row["file"]) == (None, None, None) and _held_files(tmp_path) == []
    assert me.press(card).status_code == 409 and google.asked == []


@pytest.mark.parametrize("created,chat_gone,state,code", [
    ("2020-01-01T00:00:00Z", False, "failed", "too_late"), (None, True, "failed", "chat_deleted"),
    (None, False, "waiting", None)])
def test_a_waiting_delivery_that_is_old_or_whose_chat_is_gone_never_leaves(
        client, google, created, chat_gone, state, code):
    me = Person(client)
    row = deliveries.start("google_sheets", uuid.uuid4().hex, me.id, project_id=me.project,
                           conversation_id=me.chat, message_id=None)
    with SessionLocal() as s:
        s.execute(update(Delivery).where(Delivery.id == row["id"]).values(
            state="waiting", created_at=created or confirm.utc()))
        s.commit()
    cleanup.run()
    if chat_gone:
        assert deliveries.forget_chat(me.chat) == 1
    got = deliveries.get(row["id"], me.id)
    assert (got["state"], got["error_code"]) == (state, code) and google.asked == []


# -- the connection -------------------------------------------------------------

@pytest.fixture
def consent(monkeypatch):
    from app.routers import drive

    given = {}

    async def exchange(_code):
        return {"access_token": "new", "refresh_token": "r2", "expires_in": 3600, **given.get("data", {})}

    async def email(_token):
        return given["email"]

    monkeypatch.setattr(drive, "_exchange_code", exchange)
    monkeypatch.setattr(drive, "_fetch_email", email)
    return given


def _go(me, consent, scope, email, access="sheets"):
    from urllib.parse import parse_qs, urlsplit

    consent.update(data={"scope": scope} if scope else {}, email=email)
    url = me.call("GET", "/v1/drive/connect", params={"access": access} if access else {}).json()["auth_url"]
    asked = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
    back = me.client.get("/v1/drive/callback", params={"code": "c", "state": asked["state"]}, follow_redirects=False)
    return asked, back.headers["location"]


@pytest.mark.parametrize("email", ["one@example.com", "two@example.com"])
def test_the_connect_address_is_todays_unless_sheets_are_asked_for(client, consent, monkeypatch, email):
    me = Person(client)
    me.connect(email, (drive_auth.READ,))
    plain, _ = _go(me, consent, "", email, access=None)
    assert set(plain) == {"client_id", "redirect_uri", "response_type", "scope", "access_type", "prompt", "state"}
    assert plain["scope"] == drive_auth.READ
    asked, where = _go(me, consent, f"{drive_auth.READ} {drive_auth.FILE}", email)
    assert (asked["scope"], asked["include_granted_scopes"], asked["login_hint"]) == (
        drive_auth.FILE, "true", email) and "drive=connected" in where
    assert me.call("GET", "/v1/drive/status").json()["can_write_sheets"] is True
    monkeypatch.setenv("GOOGLE_SHEETS_ENABLED", "false")
    assert me.call("GET", "/v1/drive/connect", params={"access": "sheets"}).status_code == 404
    assert set(me.call("GET", "/v1/drive/status").json()) == {"connected", "email", "configured"}


@pytest.mark.parametrize("scope,email,reason", [
    (drive_auth.READ, "one@example.com", "permission_not_given"),
    (drive_auth.FILE, "one@example.com", "permission_not_given"),
    (f"{drive_auth.READ} {drive_auth.FILE}", "two@example.com", "another_account")])
def test_a_consent_that_does_not_fit_leaves_the_connection_as_it_was(client, consent, scope, email, reason):
    me = Person(client, scopes=None)
    before = drive_auth.load_token(me.id)
    _asked, where = _go(me, consent, scope, email)
    assert reason in where and drive_auth.load_token(me.id) == before
    status = me.call("GET", "/v1/drive/status").json()
    assert (status["connected"], status["can_write_sheets"]) == (True, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("scopes,reads,writes", [
    (None, True, False), ([drive_auth.READ], True, False), ([drive_auth.FILE], False, True),
    ([drive_auth.READ, drive_auth.FILE], True, True)])
async def test_a_token_serves_only_what_was_allowed_and_a_refresh_keeps_it(monkeypatch, scopes, reads, writes):
    async def refreshed(_r):
        return {"access_token": "fresh", "expires_in": 3600}

    monkeypatch.setattr(drive_auth, "_refresh_request", refreshed)
    drive_auth.save_token("u1", {"access_token": "old", "refresh_token": "r", "expiry": 0,
                                 **({"scopes": scopes} if scopes else {})})
    for needs, may in ((drive_auth.READ, reads), (drive_auth.FILE, writes)):
        if may:
            assert await drive_auth.get_access_token("u1", needs) == "fresh"
        else:
            with pytest.raises(drive_auth.DriveNotConnected):
                await drive_auth.get_access_token("u1", needs)
    assert drive_auth.load_token("u1").get("scopes") == scopes


# -- the tool --------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("title", ["Trench quantities", "كميات الحفر"])
async def test_the_tool_offers_and_sends_nothing(google, title):
    from app.agents.base.google_sheet import handle_google_sheet_prepare
    from app.agents.core.tool_registry import ToolCall
    from app.core import turn_facts

    def call(**kw):
        given = {"name": "google_sheet_prepare", "args": {"title": title}, "project_id": "p",
                 "conversation_id": "ws-p-1", "depth": 0, **kw}
        made = ToolCall.__new__(ToolCall)
        for k, v in given.items():
            object.__setattr__(made, k, v)
        return made

    done = await handle_google_sheet_prepare(call())
    assert done["exports"] == [{"label": f"Google Sheet: {title}", "format": "google_sheet", "method": "POST",
                                "endpoint": "/v1/projects/p/conversations/ws-p-1/export", "payload": {"title": title}}]
    assert google.asked == []
    for refused in (call(depth=1), call(project_id=None), call(conversation_id=None), call(args={"title": " "})):
        out = await handle_google_sheet_prepare(refused)
        assert out["ok"] is False and "exports" not in out
    held = turn_facts.set(turn_facts.Facts(channel="timed", present=False))
    try:
        assert (await handle_google_sheet_prepare(call()))["ok"] is False
    finally:
        turn_facts._CURRENT.reset(held)


# -- both import doors -------------------------------------------------------------

SHEET, SHORTCUT = "application/vnd.google-apps.spreadsheet", "application/vnd.google-apps.shortcut"


class _Drive:
    """A folder with one ordinary sheet, one the platform made, and a
    shortcut to each."""

    def __init__(self, mark_in_list):
        self.mark_in_list, self.bytes_of = mark_in_list, []
        mark = {"appProperties": {google_sheets.MARK: "d1"}}
        self.files = {"plain": {"name": "Costs", "mimeType": SHEET}, "ours": {"name": "Answer", "mimeType": SHEET, **mark},
                      "to-plain": {"name": "Link A", "mimeType": SHORTCUT,
                                   "shortcutDetails": {"targetId": "plain", "targetMimeType": SHEET}},
                      "to-ours": {"name": "Link B", "mimeType": SHORTCUT,
                                  "shortcutDetails": {"targetId": "ours", "targetMimeType": SHEET}}}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_a):
        return None

    async def get(self, url, headers=None, params=None):
        params, asked = params or {}, httpx.Request("GET", url)
        wanted = params.get("fields", "")
        if "/files/" not in url:
            rows = [{"id": i, **{k: v for k, v in f.items() if k != "appProperties" or
                                 (self.mark_in_list and "appProperties" in wanted)}} for i, f in self.files.items()]
            return httpx.Response(200, json={"files": rows}, request=asked)
        file_id = url.split("/files/")[1].split("/")[0]
        if url.endswith("/export"):
            self.bytes_of.append(file_id)
            return httpx.Response(200, content=b"PK-" + str(len(self.bytes_of)).encode(), request=asked)
        return httpx.Response(200, json={k: v for k, v in self.files[file_id].items()
                                         if k != "appProperties" or "appProperties" in wanted}, request=asked)


@pytest.mark.asyncio
@pytest.mark.parametrize("switch", ["true", "false"])
@pytest.mark.parametrize("mark_in_list", [True, False])
async def test_a_sheet_the_platform_made_is_not_taken_in_from_a_folder(client, monkeypatch, mark_in_list, switch):
    from app.routers import drive

    monkeypatch.setenv("GOOGLE_SHEETS_ENABLED", switch)
    me, held = Person(client), _Drive(mark_in_list)
    monkeypatch.setattr(drive.httpx, "AsyncClient", lambda *_a, **_k: held)
    monkeypatch.setattr(drive.doc_index, "maybe_eager_index", lambda *_a, **_k: None)
    out = await drive._walk_drive_folder_into_project(
        folder_id="root", project_id=me.project, user_id=me.id, access_token="t", max_files=20, max_depth=2)
    assert {d["name"] for d in out["imported"]} == {"Costs.xlsx", "Link A.xlsx"}
    assert {(d["name"], d["reason"]) for d in out["skipped"]} == {
        ("Answer", google_sheets.REFUSED_IMPORT), ("Link B", google_sheets.REFUSED_IMPORT)}
    assert held.bytes_of == ["plain", "plain"]


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", ["Costs", {"query": "Costs"}, {}])
async def test_the_drive_block_looks_for_the_name_it_was_given(monkeypatch, asked):
    from app.blocks.google_drive import GoogleDriveBlock

    wanted = []

    class Listing(_Drive):
        async def get(self, url, headers=None, params=None):
            wanted.append(params["q"])
            return await super().get(url, headers, params)

    monkeypatch.setattr(httpx, "AsyncClient", lambda *_a, **_k: Listing(True))
    out = await GoogleDriveBlock().process(asked, {"operation": "list", "access_token": "t"})
    assert wanted == ["name contains 'Costs' and trashed=false" if asked else "'root' in parents and trashed=false"]
    assert out["total"] == 4 and [f["id"] for f in out["files"]] == ["plain", "ours", "to-plain", "to-ours"]


@pytest.mark.asyncio
@pytest.mark.parametrize("file_id,ours", [("ours", True), ("to-ours", True), ("plain", False), ("to-plain", False)])
async def test_the_drive_block_does_not_fetch_a_sheet_the_platform_made(monkeypatch, file_id, ours):
    from app.blocks.google_drive import GoogleDriveBlock

    held = _Drive(True)
    monkeypatch.setattr(httpx, "AsyncClient", lambda *_a, **_k: held)
    out = await GoogleDriveBlock().process({}, {"operation": "download", "file_id": file_id, "access_token": "t"})
    assert bool(out.get("made_here")) is ours and out["status"] == ("error" if ours else "success")
    assert held.bytes_of == ([] if ours else ["plain"])


@pytest.mark.asyncio
@pytest.mark.parametrize("pages", [1, 3])
async def test_a_folder_of_many_pages_is_read_to_its_end(client, monkeypatch, pages):
    from app.routers import drive

    asked = []

    class Paged(_Drive):
        async def get(self, url, headers=None, params=None):
            asked.append((params or {}).get("pageToken"))
            n = len(asked)
            return httpx.Response(200, request=httpx.Request("GET", url), json={
                "files": [{"id": f"f{n}", "name": f"n{n}.exe", "mimeType": "application/octet-stream"}],
                **({"nextPageToken": f"p{n}"} if n < pages else {})})

    me = Person(client)
    monkeypatch.setattr(drive.httpx, "AsyncClient", lambda *_a, **_k: Paged(True))
    out = await drive._walk_drive_folder_into_project(
        folder_id="root", project_id=me.project, user_id=me.id, access_token="t")
    assert asked == [None, "p1", "p2"][:pages]
    assert sorted(d["name"] for d in out["skipped"]) == [f"n{n}.exe" for n in range(1, pages + 1)]


@pytest.mark.parametrize("switch", ["true", "false"])
@pytest.mark.parametrize("file_id,status", [("ours", 422), ("to-ours", 422), ("plain", 201), ("to-plain", 201)])
def test_a_sheet_the_platform_made_is_not_taken_in_by_itself(client, monkeypatch, file_id, status, switch):
    monkeypatch.setenv("GOOGLE_SHEETS_ENABLED", switch)
    from app.core import privileges

    monkeypatch.setattr(privileges, "caller_may_add_to_project_rag", lambda _role: True)
    me, held = Person(client), _Drive(True)
    monkeypatch.setattr(httpx, "AsyncClient", lambda *_a, **_k: held)
    reply = me.call("POST", f"/v1/projects/{me.project}/drive/import", json={"file_id": file_id, "name": "x.xlsx"})
    assert reply.status_code == status, reply.text
    assert bool(held.bytes_of) is (status == 201) and len(store.list_documents(me.project)) == int(status == 201)
    assert status == 201 or reply.json()["detail"] == google_sheets.REFUSED_IMPORT


# -- the turn -----------------------------------------------------------------------

@pytest.mark.parametrize("title", ["Trench quantities", "كميات الحفر"])
def test_a_turn_that_offers_a_sheet_carries_the_offer_and_writes_nothing(client, google, monkeypatch, title):
    from tests.lane5_core_support import install_driver_stream
    from tests.test_earlier_chats_on_the_chat_route import _calls, ask

    monkeypatch.setenv("DRIVER_MODE", "request")
    install_driver_stream(monkeypatch)
    me = Person(client)
    seat = type("Seat", (), {"user": me.id, "project": me.project, "new_chat": lambda _s: me.chat})()
    end, row, seen = ask(monkeypatch, client, seat, "Give it to me as a Google Sheet", [
        _calls(("google_sheet_prepare", {"title": title})), {"content": "| Item | Length |\n|---|---|\n| Trench | pending |"}])
    (offer,) = [e for e in end["exports"] if e["format"] == "google_sheet"]
    assert google.asked == [] and me.sent() == [] and "Google Sheet" in str(seen[0][0])
    # The page adds the answer's id and opens the card from the offer.
    card = me.call("POST", offer["endpoint"], params={
        "format": "xlsx", "to": "google_sheet", "message_id": row["id"], **offer["payload"]})
    assert card.status_code == 202 and card.json()["card"]["name"] == title


@pytest.mark.parametrize("switch,profile", [("false", "cloud"), ("true", "onprem"), ("", "cloud")])
def test_off_there_is_no_tool_no_word_and_no_way_to_it(client, monkeypatch, switch, profile):
    from app.agents.core import tool_registry
    from app.core import features
    from app.core.answer_report_intent import answer_export_capability_note

    on = answer_export_capability_note()
    assert "Google Sheet" in on and "google_sheet_prepare" in tool_registry.driver_tools()
    monkeypatch.setenv("GOOGLE_SHEETS_ENABLED", switch)
    monkeypatch.setenv("DEPLOYMENT_PROFILE", profile)
    assert not google_sheets.on() and "Google Sheet" not in answer_export_capability_note()
    assert "google_sheet_prepare" not in tool_registry.driver_tools()
    assert features.on("google_sheets") is False


# -- the parts, each asked by itself -------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("which", [0, 1])
async def test_a_delivery_is_written_found_and_made_again(client, google, which):
    answer, figures, *_ = ANSWERS[which]
    me = Person(client)
    message = me.answered(answer, figures)
    row = deliveries.start(sheet_delivery.KIND, uuid.uuid4().hex, me.id, project_id=me.project, conversation_id=me.chat,
                           message_id=message, target="one@example.com")
    assert await sheet_delivery._find(row) is None
    title, data = await sheet_delivery._remake(row, {"user_id": me.id})
    outcome = await sheet_delivery._write(row, (title, data))
    (made_id, made), = google.files.items()
    assert (made["name"], made["data"], made["mark"]) == (title, data, row["id"])
    assert outcome == deliveries.Outcome(deliveries.SENT, made_id, f"https://docs.google.com/{made_id}")
    google.faults.clear()
    assert (await sheet_delivery._find(row)).outside_id == made_id
    drive_auth.clear_token(me.id)
    assert (await sheet_delivery._write(row, (title, data))).error_code == google_sheets.NOT_CONNECTED


@pytest.mark.parametrize("which", [0, 1])
def test_a_stored_answer_is_made_into_the_same_workbook_again(client, which):
    from app.routers import exports

    answer, figures, lengths, costs = ANSWERS[which]
    me = Person(client)
    message = me.answered(answer, figures)
    question = agent_memory.get_messages(me.chat)[0]["id"]
    for part in ("", exports.DOCUMENT):
        data, name, stayed = exports.answer_sheet(me.project, me.chat, message, part, {"user_id": me.id})
        wb = load_workbook(io.BytesIO(data))
        assert (name.endswith(".xlsx"), stayed, wb.sheetnames) == (True, 2, ["Message", "Table 1", "Sources"])
        assert [c.value for c in wb["Table 1"]["B"][1:]] == lengths
        assert [c.value for c in wb["Table 1"]["C"][1:]] == costs
        assert all(r[0].value for r in wb["Sources"].iter_rows(min_row=2, max_row=1 + len(figures)))
    for wrong in (question, "no-such-id"):
        with pytest.raises(HTTPException) as no:
            exports.answer_sheet(me.project, me.chat, wrong, "", {"user_id": me.id})
        assert no.value.status_code == 404
    with pytest.raises(HTTPException) as no:
        exports.answer_sheet(me.project, me.chat, message, "", {"user_id": Person(client).id})
    assert no.value.status_code == 404


@pytest.mark.parametrize("produced", [True, False])
def test_the_words_of_an_answer_are_not_the_cells_of_a_schedule(client, monkeypatch, produced):
    """A staged programme's workbook holds the programme: no figure of the
    answer is said to stand in one of its cells."""
    from app.routers import exports

    me = Person(client)
    chosen = agent_memory.get_message(me.chat, me.answered("It is 3 m wide.", _from("Trench.pdf", 4, "3 m")))
    project, real = {"name": "P", "id": me.project}, exports._answer_workbook

    def rows(staged):
        monkeypatch.setattr(exports, "_answer_workbook", lambda *a: (real(*a)[0], staged))
        data, _name, _stayed = exports._sheet_of_answer(project, me.chat, chosen, produced)
        return [r[:4] for r in load_workbook(io.BytesIO(data))["Sources"].iter_rows(min_row=2, values_only=True) if r[2]]

    ((tab, cell, figure, source),) = rows(False)
    assert (tab, bool(cell), figure, source) == ("Message", True, "3 m", "Trench.pdf")
    assert [(r[0] or "", r[1] or "", *r[2:]) for r in rows(True)] == [("", "", "3 m", "Trench.pdf")]


@pytest.mark.parametrize("entry,said", [
    ({"doc_name": "A.pdf", "page": 4}, ("A.pdf", "4")),
    ({"doc_name": "A.pdf", "page_or_section": "3.2", "page": 4}, ("A.pdf", "3.2")),
    ({"source": "calculator", "traces_to": "cost"}, ("Calculation: cost", "")),
    ({"source": "user_input", "traces_to": "cost"}, ("Your own words", "")),
    ({"source": None, "said_in": {"on": "2026-10-02"}}, ("Said in your earlier chat of 2026-10-02. No source.", "")),
    ({}, ("No source", ""))])
def test_a_figures_source_in_words(entry, said):
    assert sheet_delivery.source_of(entry) == said


@pytest.mark.parametrize("cells,numbers,text", [(["1.50", "2"], [1.5, 2], 0), (["12 bags", "ب 3"], ["12 bags", "ب 3"], 2)])
def test_only_the_tables_of_a_sheet_become_numbers(cells, numbers, text):
    wb = Workbook()
    wb.active.title = "Table 1"
    wb.create_sheet("Message")
    for ws in wb:
        for value in ("Item", *cells):
            ws.append([value])
    out = io.BytesIO()
    wb.save(out)
    data, stayed = sheet_delivery.for_sheet(out.getvalue(), [], {"Table 1"}, ["A.pdf"])
    made = load_workbook(io.BytesIO(data))
    assert [c.value for c in made["Table 1"]["A"][1:]] == numbers and stayed == text
    assert [c.value for c in made["Message"]["A"][1:]] == cells and "Sources" in made.sheetnames


@pytest.mark.asyncio
@pytest.mark.parametrize("auth", [{"user_id": "u1", "auth_method": "api_key"}, {"user_id": "system", "auth_method": "api_key"}])
async def test_a_key_that_is_no_user_gets_no_card(auth):
    with pytest.raises(HTTPException) as no:
        await sheet_delivery.offer(b"not even a workbook", "a.xlsx", auth, "p")
    assert no.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("saved,said", [(None, "is not connected"), ([drive_auth.READ], "without this permission")])
async def test_what_is_missing_from_the_google_connection_is_said(saved, said):
    if saved:
        drive_auth.save_token("u2", {"access_token": "a", "expiry": time.time() + 900, "scopes": saved})
    with pytest.raises(drive_auth.DriveNotConnected, match=said):
        await drive_auth.get_access_token("u2", drive_auth.FILE)


@pytest.mark.asyncio
@pytest.mark.parametrize("method,status", [("GET", 200), ("POST", 429)])
async def test_the_door_to_google_sends_what_it_was_given(monkeypatch, method, status):
    real, seen = httpx.AsyncClient, []

    def reply(request):
        seen.append((request.method, str(request.url), request.headers["x-a"]))
        return httpx.Response(status, json={"n": 1})

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(reply), **kw))
    out = await google_sheets._request(method, "https://www.googleapis.com/x", params={"q": "1"}, headers={"x-a": "b"})
    assert (out.status_code, out.json()) == (status, {"n": 1})
    assert seen == [(method, "https://www.googleapis.com/x?q=1", "b")]


@pytest.mark.asyncio
@pytest.mark.parametrize("asked,waited", [("7", 7), ("soon", 2), (None, 2), ("99999", google_sheets._LONGEST_WAIT)])
async def test_a_busy_google_is_waited_for_as_it_asks(monkeypatch, asked, waited):
    slept = []

    async def sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(google_sheets.asyncio, "sleep", sleep)
    await google_sheets._wait(2, httpx.Response(429, headers={"Retry-After": asked} if asked else {}))
    await google_sheets._wait(2)
    assert slept == [waited, 2]


@pytest.mark.parametrize("given,most", [(None, 500_000), ("", 500_000), ("12", 12)])
def test_the_most_cells_of_a_sheet_can_be_set(monkeypatch, given, most):
    monkeypatch.delenv("GOOGLE_SHEETS_MAX_CELLS", raising=False)
    if given is not None:
        monkeypatch.setenv("GOOGLE_SHEETS_MAX_CELLS", given)
    assert google_sheets.max_cells() == most


@pytest.mark.parametrize("status,reason,busy,code", [
    (401, "", False, google_sheets.NOT_CONNECTED), (403, "storageQuotaExceeded", False, google_sheets.DRIVE_FULL),
    (403, "forbidden", False, google_sheets.NOT_ALLOWED), (403, "rateLimitExceeded", True, google_sheets.NOT_ALLOWED),
    (400, "", False, google_sheets.REFUSED), (429, "", True, google_sheets.REFUSED), (503, "", True, google_sheets.REFUSED)])
def test_what_google_says_no_with_is_read_once(status, reason, busy, code):
    resp = httpx.Response(status, json={"error": {"errors": [{"reason": reason}]}})
    assert google_sheets._reasons(resp) == {reason} and google_sheets._busy(resp) is busy
    assert google_sheets._refusal(resp).code == code
    for odd in (b"not json", b"[]"):
        assert google_sheets._reasons(httpx.Response(status, content=odd)) == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [b"abc", b"x" * 1000])
async def test_an_upload_is_opened_then_sent_to_that_one_address(google, monkeypatch, data):
    google.fault("open", 503, httpx.ConnectError("x"))
    where = await google_sheets._open_upload("d1", "A name", len(data), "t")
    assert where in google.pending
    google.fault("send", 503)
    assert (await google_sheets._send(where, data, "t")).status_code == 200
    ((made_id, made),) = google.files.items()
    assert (made["name"], made["data"], made["mark"]) == ("A name", data, "d1")
    assert (await google_sheets.create("d2", "Another", data, "t"))["id"] != made_id and len(google.files) == 2

    google.fault("open", *[503] * 4)
    with pytest.raises(google_sheets.SheetNotWritten) as no:
        await google_sheets._open_upload("d3", "A name", len(data), "t")
    assert no.value.code == google_sheets.BUSY
    google.fault("open", 401)
    with pytest.raises(google_sheets.SheetNotWritten) as no:
        await google_sheets.create("d3", "A name", data, "t")
    assert no.value.code == google_sheets.NOT_CONNECTED

    async def elsewhere(*_a, **_k):
        return httpx.Response(200, headers={"Location": "https://files.example.com/upload/drive/v3/files"})

    monkeypatch.setattr(google_sheets, "_request", elsewhere)
    with pytest.raises(google_sheets.SheetNotWritten) as no:
        await google_sheets._open_upload("d4", "A name", len(data), "t")
    assert no.value.code == google_sheets.REFUSED and len(google.files) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("arrived", [True, False])
async def test_a_lost_reply_is_looked_for_and_never_sent_twice(google, arrived):
    google.fault("reply" if arrived else "send", httpx.ReadError("x"))
    if arrived:
        there = await google_sheets.create("d1", "A name", b"abc", "t")
        assert there == {"id": list(google.files)[0], "url": there["url"]} and len(google.files) == 1
    else:
        with pytest.raises(google_sheets.ReplyLost):
            await google_sheets.create("d1", "A name", b"abc", "t")
        assert google.files == {}
    assert [m for m, _u in google.asked].count("POST") == 1
    where = await google_sheets._open_upload("d2", "B", 3, "t")
    google.fault("send", *[503] * 9)
    google.fault("status", *[503] * 9)
    with pytest.raises(google_sheets.ReplyLost):
        await google_sheets._send(where, b"abc", "t")
    google.fault("send", 403)
    with pytest.raises(google_sheets.SheetNotWritten):
        await google_sheets._send(where, b"abc", "t")


@pytest.mark.asyncio
@pytest.mark.parametrize("beat,there,ends", [
    ("2026-01-01T00:00:00Z", True, "sent"), ("2026-01-01T00:00:00Z", False, "unknown"), (None, True, "writing")])
async def test_a_write_that_was_cut_off_is_asked_about_once(client, google, monkeypatch, beat, there, ends):
    me = Person(client)
    row = deliveries.start(sheet_delivery.KIND, uuid.uuid4().hex, me.id, project_id=me.project, conversation_id=me.chat,
                           message_id=None, target="one@example.com")
    if there:
        google.files["f1"] = {"mark": row["id"]}
    if beat:  # else its process still beats
        assert deliveries._change(row, beat_at=beat)
    before = deliveries.get(row["id"], me.id)
    after = await deliveries.settle(before)
    assert after["state"] == deliveries.get(row["id"], me.id)["state"] == ends
    assert len(google.asked) == bool(beat) and (after["outside_id"] == "f1") is (ends == "sent")
    assert await deliveries.settle(after) == after and len(google.asked) == bool(beat)
    # One that another process took meanwhile is read again, not asked about.
    if beat:
        assert (await deliveries.settle(before))["state"] == ends and len(google.asked) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("which", [0, 1])
async def test_the_press_writes_the_file_its_card_holds(client, google, which):
    me = Person(client)
    card = me.prepare(me.answered(*ANSWERS[which][:2])).json()
    row = confirm.get(card["id"], me.id)
    held = sheet_delivery.file_crypto.read_document(row["file"])
    done = await sheet_delivery._do(row, {"user_id": me.id})
    (made,) = google.files.values()
    assert made["data"] == held and done["result"]["delivery"]["state"] == "sent"
    assert done["counts"] == {k: card["card"][k] for k in ("rows", "cells", "text_cells")}


async def _refused(work, status):
    with pytest.raises(HTTPException) as no:
        await work
    assert no.value.status_code == status


@pytest.mark.asyncio
@pytest.mark.parametrize("which", [0, 1])
async def test_the_routes_of_cards_and_deliveries_serve_their_owner_alone(client, google, which):
    from app.routers import confirmations

    me, other = Person(client), Person(client)
    mine, theirs = {"user_id": me.id, "auth_method": "jwt"}, {"user_id": other.id, "auth_method": "jwt"}
    assert await confirmations._person(mine) is mine
    await _refused(confirmations._person({**mine, "auth_method": "api_key"}), 403)
    message = me.answered(*ANSWERS[which][:2])
    first, second = me.prepare(message).json(), me.prepare(message).json()
    held = (await confirmations.list_confirmations(me.chat, mine))["confirmations"]
    assert {c["id"]: c for c in held} == {first["id"]: first, second["id"]: second}  # of one second, in any order
    assert await confirmations.list_confirmations(me.chat, theirs) == {"confirmations": []}

    await _refused(confirmations.remove_confirmation(second["id"], theirs), 404)
    assert await confirmations.remove_confirmation(second["id"], mine) == {"status": "ok"}
    await _refused(confirmations.remove_confirmation(second["id"], mine), 409)

    google.fault("open", 400)
    press = confirmations.Press(version=first["version"])
    await _refused(confirmations.press_confirmation(first["id"], press, theirs), 404)
    assert (await confirmations.press_confirmation(first["id"], press, mine))["state"] == "done"
    (row,) = (await confirmations.list_deliveries(me.chat, mine))["deliveries"]
    assert (row["state"], row["again"]) == ("failed", True) and google.files == {}
    assert await confirmations.list_deliveries(me.chat, theirs) == {"deliveries": []}
    assert await confirmations.read_delivery(row["id"], mine) == row
    await _refused(confirmations.read_delivery(row["id"], theirs), 404)
    await _refused(confirmations.send_again(row["id"], theirs), 404)
    assert (await confirmations.send_again(row["id"], mine))["state"] == "sent" and len(google.files) == 1


@pytest.mark.parametrize("which", [0, 1])
def test_who_may_press_is_asked_of_today(client, which):
    me, other = Person(client), Person(client)
    message = me.answered(ANSWERS[which][0])
    mine = {"user_id": me.id}
    card = {"project_id": me.project, "conversation_id": me.chat, "message_id": message, "account": "one@example.com"}
    assert sheet_delivery._connected(me.id) == ("one@example.com", True) and sheet_delivery.may_write(me.id) is True
    assert sheet_delivery._allowed(me.project, me.chat, message, mine) is None and sheet_delivery._check(card, mine) is None

    def refused(work, *given):
        with pytest.raises(HTTPException) as no:
            work(*given)
        return no.value.status_code

    assert refused(sheet_delivery._allowed, me.project, me.chat, message, {"user_id": other.id}) == 404
    assert refused(sheet_delivery._allowed, me.project, other.chat, None, mine) == 404
    assert refused(sheet_delivery._allowed, me.project, me.chat, "no-such-id", mine) == 404
    assert refused(sheet_delivery._check, {**card, "message_id": "no-such-id"}, mine) == 404
    assert refused(sheet_delivery._check, {**card, "account": "two@example.com"}, mine) == 409
    assert refused(sheet_delivery._check, {**card, "account": ""}, mine) == 409
    me.connect("one@example.com", (drive_auth.READ,))
    assert sheet_delivery._connected(me.id) == ("one@example.com", False) and sheet_delivery.may_write(me.id) is False
    assert refused(sheet_delivery._check, card, mine) == 409
    me.connect("", (drive_auth.FILE,))
    assert sheet_delivery._connected(me.id) == ("", False)


@pytest.mark.parametrize("cards", [1, 2])
def test_cards_made_before_the_connection_are_named_after_it(client, cards):
    me = Person(client)
    drive_auth.clear_token(me.id)
    message = me.answered(ANSWERS[0][0])
    for _ in range(cards):
        me.prepare(message)
    assert sheet_delivery.name_account(me.id) == 0  # nobody is connected
    me.connect("two@example.com", (drive_auth.READ, drive_auth.FILE))
    assert sheet_delivery.name_account(me.id) == cards and sheet_delivery.name_account(me.id) == 0
    held = confirm.waiting(me.id, sheet_delivery.KIND)
    assert [(r["payload"]["account"], r["card"]["account"]) for r in held] == [("two@example.com",) * 2] * cards


@pytest.mark.parametrize("rows,tabs", [([["a", 1], [None, None], ["b", None]], 1), ([["x"]], 2)])
def test_what_a_workbook_holds_is_counted(rows, tabs):
    wb = Workbook()
    for n in range(tabs - 1):
        wb.create_sheet(f"More {n}")
    for row in rows:
        wb.active.append(row)
    out = io.BytesIO()
    wb.save(out)
    filled = [[v for v in row if v is not None] for row in rows]
    assert sheet_delivery._measure(out.getvalue()) == {
        "tabs": wb.sheetnames, "rows": sum(map(bool, filled)), "cells": sum(map(len, filled))}


@pytest.mark.asyncio
@pytest.mark.parametrize("email", ["one@example.com", "two@example.com"])
async def test_the_way_to_google_and_back(client, consent, monkeypatch, email):
    from urllib.parse import parse_qs, urlsplit

    from app.routers import drive

    me = Person(client, account=email)
    mine = {"user_id": me.id}
    for access in ("", drive.SHEETS):
        held, why = drive._verify_state(drive._make_state(me.id, "/p", access))
        assert (held["u"], held["r"], held.get("a", ""), why) == (me.id, "/p", access, "")
        url = (await drive.drive_connect("/p", access, mine))["auth_url"]
        asked = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
        assert asked["scope"] == (drive_auth.FILE if access else drive_auth.READ)
        assert asked.get("login_hint") == (email if access else None)
    await _refused(drive.drive_connect("/p", "all", mine), 404)

    consent.update(data={"scope": f"{drive_auth.READ} {drive_auth.FILE}"}, email=email)
    back = await drive.drive_callback("c", asked["state"], "")
    assert "/p?drive=connected" in back.headers["location"]
    assert drive_auth.load_token(me.id)["access_token"] == "new"
    for state, error, said in (("forged", "", "invalid_state"), (drive._make_state(me.id), "denied", "denied"),
                               (drive._make_state(me.id), "", "missing_code")):
        assert said in (await drive.drive_callback("", state, error)).headers["location"]
    now = await drive.drive_status(mine)
    assert (now["connected"], now["email"], now["can_write_sheets"]) == (True, email, True)
    monkeypatch.setenv("GOOGLE_SHEETS_ENABLED", "false")
    assert set(await drive.drive_status(mine)) == {"connected", "email", "configured"}
    monkeypatch.delenv("GOOGLE_CLIENT_ID")
    await _refused(drive.drive_connect("/p", "", mine), 503)


@pytest.mark.asyncio
@pytest.mark.parametrize("periods", [1, 3])
async def test_an_earned_value_workbook_goes_to_a_file_or_to_a_card(client, google, periods):
    from app.routers import exports

    me = Person(client)
    mine = {"user_id": me.id, "auth_method": "jwt"}
    rows = [{"period": f"M{n}", "pv": 10.0 * n, "ev": 9.0 * n, "ac": 11.0 * n} for n in range(1, periods + 1)]
    ask = exports.EvmExportRequest(project_name="A job", currency="SAR", bac=100, periods=rows)
    plain = await exports.export_evm(me.project, ask, mine, exports.TO_FILE)
    assert load_workbook(plain.path).sheetnames and "A_job_EVM.xlsx" in plain.headers["content-disposition"]
    assert (await exports.export_evm(me.project, ask, mine, "google_sheet")).status_code == 202 and google.asked == []
    await _refused(exports.export_evm(me.project, ask.model_copy(update={"periods": []}), mine, exports.TO_FILE), 400)
    await _refused(exports.export_evm(me.project, ask, {"user_id": Person(client).id}, exports.TO_FILE), 404)


@pytest.mark.asyncio
@pytest.mark.parametrize("items", [1, 2])
async def test_a_priced_bill_goes_to_a_file_or_to_a_card(client, google, items):
    from fastapi import BackgroundTasks

    from app.routers import exports

    me = Person(client)
    mine = {"user_id": me.id, "auth_method": "jwt"}
    lines = [{"item_no": f"A.{n}", "description": f"Work {n}", "unit": "m2", "qty": n, "rate": 5} for n in range(1, items + 1)]
    ask = exports.CostBoqExportRequest(project_name="A job", ingest=False, categories=[{"name": "Site", "items": lines}])
    plain = await exports.export_cost_boq(me.project, ask, BackgroundTasks(), mine, exports.TO_FILE)
    cells = {c.value for ws in load_workbook(plain.path) for row in ws for c in row}
    assert {f"Work {n}" for n in range(1, items + 1)} <= cells
    card = await exports.export_cost_boq(me.project, ask, BackgroundTasks(), mine, "google_sheet")
    assert card.status_code == 202 and google.asked == []
    nothing = ask.model_copy(update={"categories": None})
    with pytest.raises(HTTPException) as no:
        await exports.export_cost_boq(me.project, nothing, BackgroundTasks(), mine, exports.TO_FILE)
    assert no.value.status_code == 400 and "categories" in no.value.detail
