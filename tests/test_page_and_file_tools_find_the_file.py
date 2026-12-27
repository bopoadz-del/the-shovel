"""The page view and the project file readers open a document the project
holds whose file is not stored under its own row.

A document ingested from its source keeps no stored file: its ``file_path``
names a place that is not on this disk. The page view, the programme reader
and the drawing readers took ``file_path`` as it stood, so for such a document
they failed. They look on this disk (``projects.local_document_path``): the
row's stored file, the copy kept from an earlier fetch, then the same file
uploaded under another document of the project, matched by its fingerprint.
The document's source is never asked.

Every test builds its own project and its own files.
"""
from __future__ import annotations

import os
import uuid

import pytest

from app.agents.base import page_view, project_files
from app.agents.core import tool_registry
from app.core import projects as store

PNG = b"\x89PNG\r\n\x1a\n"
#: Two documents of different lengths, and the words each page carries.
PLANKS = ("planks.pdf", ["North bay planks", "South bay planks"])
JOISTS = ("joists.pdf", ["Joist row one", "Joist row two", "Joist row three"])
SHORT = [("A10", "Excavate", 40), ("A20", "Blind", 16)]
LONG = [("B1", "Pile", 80), ("B2", "Cap", 40), ("B3", "Column", 24), ("B4", "Slab", 56)]

_KIT = pytest.mark.skipif(not os.environ.get("CEREBRUM_DOMAIN_KITS"),
                          reason="requires CEREBRUM_DOMAIN_KITS=construction")


def _pdf(pages: list[str]) -> bytes:
    import fitz  # PyMuPDF

    doc = fitz.open()
    for words in pages:
        doc.new_page(width=300, height=200).insert_text((40, 60), words)
    held = doc.tobytes()
    doc.close()
    return held


def _xer(activities: list[tuple[str, str, int]]) -> bytes:
    rows = ["ERMHDR\t20.12\t2026-01-15\tProject\tSCRIPT\ttest\tdb\tPM\tAdmin\t\tWBS\t",
            "%T\tPROJECT", "%F\tproj_id\tproj_short_name\tplan_start_date\tplan_end_date",
            "%R\t1\tPRG\t2026-02-01 08:00\t2026-12-31 17:00",
            "%T\tCALENDAR", "%F\tclndr_id\tclndr_name\tday_hr_cnt", "%R\tCAL\tStandard\t8",
            "%T\tTASK", "%F\ttask_id\ttask_code\ttask_name\tclndr_id\ttarget_drtn_hr_cnt"]
    rows += [f"%R\t{1000 + i}\t{code}\t{name}\tCAL\t{hours}"
             for i, (code, name, hours) in enumerate(activities)]
    rows += ["%T\tTASKPRED", "%F\ttask_id\tpred_task_id\tpred_type\tlag_hr_cnt"]
    rows += [f"%R\t{1000 + i}\t{999 + i}\tPR_FS\t0" for i in range(1, len(activities))]
    return "\n".join(rows + ["%E", ""]).encode()


@pytest.fixture
def project(monkeypatch, tmp_path):
    """``(project_id, ingested, uploaded, asked)``: ``ingested(name, body)``
    adds a document that records ``body``'s fingerprint and size and whose
    file is not on this disk; ``uploaded(name, body)`` adds a document with
    its file stored; ``asked`` lists every call made to a document's source."""
    import hashlib

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DRIVER_MODE", "on")
    from app.core import users

    asked: list[str] = []

    def source(*args, **_kwargs):
        asked.append(str(args))
        return None, "the source is not asked"

    for door in ("download_file_bytes", "get_file_metadata", "download_public_file_bytes",
                 "find_file_id_by_exact_name"):
        monkeypatch.setattr(f"app.core.gdrive_service.{door}", source)
    store.init_db()
    users.init_db()
    users.ensure_user_exists("u1", email="u1@test.local")
    project_id = f"p-{uuid.uuid4().hex[:8]}"
    store.create_project("A project", user_id="u1", project_id=project_id)

    def ingested(name: str, body: bytes | None) -> dict:
        fields = {}
        if body is not None:
            fields = {"content_sha256": hashlib.sha256(body).hexdigest(), "size": len(body),
                      "metadata": {"source": "p1b_server_drive_reingestion",
                                   "drive_file_id": f"src-{uuid.uuid4().hex[:10]}"}}
        return store.add_document(
            project_id=project_id, original_name=name, stored_as=name,
            file_path=str(tmp_path / "gone" / uuid.uuid4().hex / name), **{"size": 0, **fields})

    def uploaded(name: str, body: bytes) -> dict:
        path = tmp_path / f"{uuid.uuid4().hex[:8]}_{name}"
        path.write_bytes(body)
        return store.add_document(project_id=project_id, original_name=name, stored_as=path.name,
                                  file_path=str(path))

    return project_id, ingested, uploaded, asked


async def _call(handler, name, project_id, args):
    tool_registry.load()
    assert tool_registry.get(name).handler is handler
    return await handler(tool_registry.ToolCall(agent=None, name=name, args=args,
                                                project_id=project_id))


# --- the page view -------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("document,page", [(PLANKS, 1), (PLANKS, 2), (JOISTS, 3)])
async def test_a_page_of_an_ingested_document_is_shown_from_the_same_file_uploaded(project, document, page):
    project_id, ingested, uploaded, asked = project
    name, pages = document
    body = _pdf(pages)
    doc = ingested(name, body)
    uploaded(f"sent again {name}", body)
    assert not os.path.exists(doc["file_path"])

    out = await _call(page_view.handle_look_at_page, page_view.LOOK, project_id,
                      {"document_id": doc["id"], "page": page})

    assert out["ok"] is True, out
    assert out["result"] == {"document_id": doc["id"], "filename": name, "page": page,
                             "pages": len(pages)}
    assert out[page_view.SHOWN]["png"].startswith(PNG)
    assert asked == []


@pytest.mark.asyncio
@pytest.mark.parametrize("document,other", [(PLANKS, JOISTS), (JOISTS, PLANKS)])
async def test_another_file_is_never_taken_for_the_documents_own(project, document, other):
    project_id, ingested, uploaded, asked = project
    name, pages = document
    doc = ingested(name, _pdf(pages))
    uploaded(name, _pdf(other[1]))                      # the same name, another file
    uploaded("padded.pdf", b"x" * len(_pdf(pages)))     # the same size, another file

    out = await _call(page_view.handle_look_at_page, page_view.LOOK, project_id,
                      {"document_id": doc["id"], "page": 1})

    assert out["ok"] is False and page_view.SHOWN not in out
    assert asked == []


@pytest.mark.asyncio
@pytest.mark.parametrize("document", [PLANKS, JOISTS])
async def test_a_document_whose_file_is_not_on_this_disk_is_said_so_and_its_source_is_not_asked(
        project, document):
    project_id, ingested, _uploaded, asked = project
    name, pages = document
    doc = ingested(name, _pdf(pages))

    out = await _call(page_view.handle_look_at_page, page_view.LOOK, project_id,
                      {"document_id": doc["id"], "page": 1})

    assert out["ok"] is False
    assert page_view.SHOWN not in out
    said = out["result"]["error"]
    assert name in said and "not held on this platform" in said and "uploaded" in said
    assert "Error" not in said and "gone" not in said
    assert asked == []


# --- the project file readers --------------------------------------------------

@_KIT
@pytest.mark.asyncio
@pytest.mark.parametrize("activities", [SHORT, LONG])
async def test_an_ingested_programme_is_read_from_the_same_file_uploaded(project, activities):
    project_id, ingested, uploaded, asked = project
    body = _xer(activities)
    doc = ingested("works.xer", body)
    uploaded("works as sent.xer", body)

    out = await _call(project_files.handle_programme_file_read, project_files.PROGRAMME,
                      project_id, {"document_id": doc["id"]})

    assert out["ok"] is True, out
    assert [a["code"] for a in out["result"]["activities"]] == [code for code, _n, _h in activities]
    assert asked == []


@_KIT
@pytest.mark.asyncio
@pytest.mark.parametrize("document", [PLANKS, JOISTS])
async def test_an_ingested_drawing_is_read_from_the_same_file_uploaded(project, document):
    project_id, ingested, uploaded, asked = project
    name, pages = document
    body = _pdf(pages)
    doc = ingested(name, body)
    uploaded(f"sent again {name}", body)

    out = await _call(project_files.handle_drawing_measures_read, project_files.DRAWING,
                      project_id, {"document_id": doc["id"]})

    assert out["ok"] is True, out
    assert out["result"]["filename"] == name
    assert asked == []


@pytest.mark.asyncio
@pytest.mark.parametrize("handler,name,filename", [
    (project_files.handle_programme_file_read, project_files.PROGRAMME, "works.xer"),
    (project_files.handle_drawing_measures_read, project_files.DRAWING, "plan.pdf"),
])
async def test_a_reader_says_when_the_file_is_not_on_this_disk(project, handler, name, filename):
    project_id, ingested, _uploaded, asked = project
    doc = ingested(filename, b"a file that is only at its source")

    out = await _call(handler, name, project_id, {"document_id": doc["id"]})

    assert out["ok"] is False
    said = out["result"]["error"]
    assert filename in said and "not held on this platform" in said and "uploaded" in said
    assert "Error" not in said and "gone" not in said
    assert asked == []


# --- where the file is looked for ----------------------------------------------

@pytest.mark.parametrize("document", [PLANKS, JOISTS])
def test_file_of_gives_a_stored_file_as_it_stands(project, document):
    _project_id, _ingested, uploaded, asked = project
    name, pages = document
    doc = uploaded(name, _pdf(pages))

    assert project_files._file_of(doc) == doc["file_path"]
    assert store.local_document_path(doc) == doc["file_path"]
    assert asked == []


@pytest.mark.parametrize("document", [PLANKS, JOISTS])
def test_file_of_gives_the_same_file_uploaded_under_another_document(project, document):
    _project_id, ingested, uploaded, asked = project
    name, pages = document
    body = _pdf(pages)
    doc = ingested(name, body)
    sent = uploaded(f"sent again {name}", body)

    assert store.same_file_stored_here(doc) == sent["file_path"]
    assert store.local_document_path(doc) == sent["file_path"]
    assert project_files._file_of(doc) == sent["file_path"]
    assert asked == []


@pytest.mark.parametrize("document", [PLANKS, JOISTS])
def test_the_copy_kept_from_an_earlier_fetch_is_read(project, document):
    from app.core import file_crypto

    _project_id, ingested, _uploaded, asked = project
    name, pages = document
    body = _pdf(pages)
    doc = ingested(name, body)
    kept = store._preview_cache_path(doc)
    file_crypto.write_document(kept, body)

    assert store.local_document_path(doc) == kept
    assert project_files._file_of(doc) == kept
    assert asked == []


@pytest.mark.parametrize("name", ["plan.pdf", "works.xer"])
def test_file_of_is_empty_when_this_disk_does_not_hold_the_file(project, name):
    _project_id, ingested, uploaded, asked = project
    uploaded("something else.pdf", _pdf(["Another file"]))
    for doc in (ingested(name, None), ingested(name, b"only at its source")):
        assert store.same_file_stored_here(doc) == ""
        assert store.local_document_path(doc) == ""
        assert project_files._file_of(doc) == ""
    assert asked == []


@pytest.mark.parametrize("not_a_row", [None, "d-1"])
def test_what_is_not_a_document_row_has_no_file(not_a_row):
    assert store.local_document_path(not_a_row) == ""


@pytest.mark.parametrize("document", [PLANKS, JOISTS])
def test_a_stored_files_fingerprint_is_that_of_its_bytes(project, document):
    import hashlib

    _project_id, _ingested, uploaded, _asked = project
    name, pages = document
    body = _pdf(pages)
    doc = uploaded(name, body)

    assert store._plaintext_sha256(doc["file_path"]) == hashlib.sha256(body).hexdigest()
    assert store._plaintext_sha256(doc["file_path"] + ".gone") == ""


@pytest.mark.parametrize("document", [PLANKS, JOISTS])
def test_a_row_with_no_fingerprint_is_matched_to_no_file(project, monkeypatch, document):
    """Not even to one whose own fingerprint cannot be taken."""
    _project_id, ingested, uploaded, _asked = project
    name, pages = document
    uploaded(name, _pdf(pages))
    monkeypatch.setattr(store, "_plaintext_sha256", lambda path: "")

    assert store.same_file_stored_here(ingested(name, None)) == ""


# --- the finder every other file reader uses ------------------------------------

@pytest.mark.parametrize("document", [PLANKS, JOISTS])
def test_every_readers_finder_gives_the_same_file_uploaded_and_does_not_ask_the_source(project, document):
    _project_id, ingested, uploaded, asked = project
    name, pages = document
    body = _pdf(pages)
    doc = ingested(name, body)
    sent = uploaded(f"sent again {name}", body)

    assert store.materialize_document_file(doc) == (sent["file_path"], "ok")
    assert store.materialize_document_path(doc) == sent["file_path"]
    assert store.materialize_document_path({"id": doc["id"], "original_name": name}) == sent["file_path"]
    assert asked == []


@pytest.mark.parametrize("document", [PLANKS, JOISTS])
def test_with_the_switch_on_the_finder_asks_the_source_only_when_this_disk_does_not_hold_the_file(
        project, source_reads_on, document):
    _project_id, ingested, uploaded, asked = project
    name, pages = document
    doc = ingested(name, _pdf(pages))
    uploaded("another file.pdf", _pdf(["Another file"]))

    path, reason = store.materialize_document_file(doc)

    assert path is None and reason not in ("ok", store.SOURCE_READS_OFF)
    assert asked  # the source, last


# --- the owner's switch: off unless set, and nothing is asked of the source ------

@pytest.mark.parametrize("document", [PLANKS, JOISTS])
def test_with_the_switch_off_no_reader_asks_the_source_and_the_reason_says_so(project, document):
    _project_id, ingested, _uploaded, asked = project
    name, pages = document
    doc = ingested(name, _pdf(pages))

    assert store.source_reads_on() is False
    assert store.materialize_document_file(doc) == (None, store.SOURCE_READS_OFF)
    assert asked == []


@pytest.mark.parametrize("value,on", [("true", True), ("1", True), ("false", False), ("", False)])
def test_the_switch_is_the_owners_setting(monkeypatch, value, on):
    monkeypatch.setenv(store.SOURCE_READS.switch, value)
    assert store.source_reads_on() is on


@pytest.mark.parametrize("name", ["empty.pdf", "empty.xlsx"])
def test_a_stored_file_that_is_empty_is_still_said_to_be_empty(project, tmp_path, name):
    project_id, _ingested, _uploaded, asked = project
    path = tmp_path / name
    path.write_bytes(b"")
    doc = store.add_document(project_id=project_id, original_name=name, stored_as=name, file_path=str(path))

    assert store.materialize_document_file(doc) == (None, "empty")
    assert asked == []


# --- nothing is read from the source when a question is answered -----------------

@pytest.mark.parametrize("document", [PLANKS, JOISTS])
def test_the_answering_finder_never_asks_the_source(project, document):
    _project_id, ingested, _uploaded, asked = project
    name, pages = document
    doc = ingested(name, _pdf(pages))

    assert store.materialize_document_path(doc) is None
    assert store.materialize_document_path({"id": doc["id"], "original_name": name}) is None
    assert asked == []


@pytest.mark.parametrize("name", ["tracker.xlsx", "register.csv"])
def test_the_table_reader_says_the_file_is_not_here_and_does_not_ask_the_source(project, name):
    from app.core import table_rows

    project_id, ingested, _uploaded, asked = project
    doc = ingested(name, b"only at its source")

    out = table_rows.read_project_table(project_id, doc["id"])

    assert out["status"] == "error" and out["reason"] == table_rows.NO_READABLE_BYTES
    assert asked == []


@pytest.mark.parametrize("name", ["bill_workbook.xlsx", "priced_bill.xlsx"])
def test_the_bill_reader_says_the_file_is_not_here_and_does_not_ask_the_source(project, name):
    from app.core import bill_aggregate

    _project_id, ingested, _uploaded, asked = project
    doc = ingested(name, b"only at its source")

    head, rows, _ranges = bill_aggregate._load_bill(doc)

    assert rows is None and head["reason"] == bill_aggregate.NO_READABLE_BYTES
    assert asked == []


# --- a file that is not here is not a dead end: the reply says where the rows are --

@pytest.mark.parametrize("name", ["tracker.xlsx", "register.csv"])
def test_the_table_reader_points_to_the_index_when_the_file_is_not_here(project, name):
    from app.core import table_rows

    project_id, ingested, uploaded, _asked = project
    doc = ingested(name, b"only at its source")

    out = table_rows.read_project_table(project_id, doc["id"])

    assert out["reason"] == table_rows.NO_READABLE_BYTES
    assert out["message"] == table_rows.NOT_ON_THIS_DISK
    assert "fetch_document" in out["message"] and "index" in out["message"]


@pytest.mark.parametrize("name", ["bill_workbook.xlsx", "priced_bill.xlsx"])
def test_the_bill_reader_points_to_the_index_when_the_file_is_not_here(project, name):
    from app.core import bill_aggregate

    _project_id, ingested, _uploaded, _asked = project
    doc = ingested(name, b"only at its source")

    head, rows, _ranges = bill_aggregate._load_bill(doc)

    assert rows is None and head["reason"] == bill_aggregate.NO_READABLE_BYTES
    assert head["message"] == bill_aggregate.NOT_ON_THIS_DISK
    assert "fetch_document" in head["message"] and "index" in head["message"]
