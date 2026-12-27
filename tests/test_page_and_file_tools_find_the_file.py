"""The page view and the project file readers open a document the project
holds whose file is not stored on this disk.

A document ingested from its source keeps no stored file: its ``file_path``
names a place that is not on this disk and the file is fetched from the source
under the document's source id (``projects.materialize_document_path``, the
finder the bill rows, the table rows and the preview already use). The page
view, the programme reader and the drawing readers took ``file_path`` as it
stood, so for such a document they reported a failure for a file the project
holds. They go through the same finder.

Every test builds its own project, its own files and its own stand-in source.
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
    """``(project_id, ingested, source, fetched)``: ``ingested(name, body)``
    adds a document whose file is only at the stand-in source; ``source`` maps
    a source id to its bytes; ``fetched`` lists the ids asked of the source."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DRIVER_MODE", "on")
    from app.core import users

    source: dict[str, bytes] = {}
    fetched: list[str] = []

    def download(file_id):
        fetched.append(file_id)
        if file_id in source:
            return source[file_id], None
        return None, f"no file {file_id} at the source"

    monkeypatch.setattr("app.core.gdrive_service.download_file_bytes", download)
    monkeypatch.setattr("app.core.gdrive_service.get_file_metadata", lambda fid: ({}, None))
    monkeypatch.setattr("app.core.gdrive_service.download_public_file_bytes",
                        lambda fid: (None, f"no public file {fid}"))
    monkeypatch.setattr("app.core.gdrive_service.find_file_id_by_exact_name",
                        lambda name: (None, f"no file named {name}"))
    store.init_db()
    users.init_db()
    users.ensure_user_exists("u1", email="u1@test.local")
    project_id = f"p-{uuid.uuid4().hex[:8]}"
    store.create_project("A project", user_id="u1", project_id=project_id)

    def ingested(name: str, body: bytes | None) -> dict:
        """A document ingested from the source: a path that is not on this
        disk, and (when ``body`` is given) its file at the source."""
        metadata = {}
        if body is not None:
            file_id = f"src-{uuid.uuid4().hex[:10]}"
            source[file_id] = body
            metadata = {"source": "p1b_server_drive_reingestion", "drive_file_id": file_id}
        return store.add_document(
            project_id=project_id, original_name=name, stored_as=name, size=0,
            file_path=str(tmp_path / "gone" / uuid.uuid4().hex / name), metadata=metadata)

    return project_id, ingested, source, fetched


async def _call(handler, name, project_id, args):
    tool_registry.load()
    assert tool_registry.get(name).handler is handler
    return await handler(tool_registry.ToolCall(agent=None, name=name, args=args,
                                                project_id=project_id))


# --- the page view -------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("document,page", [(PLANKS, 1), (PLANKS, 2), (JOISTS, 3)])
async def test_a_page_of_an_ingested_document_is_shown(project, document, page):
    project_id, ingested, _source, _fetched = project
    name, pages = document
    doc = ingested(name, _pdf(pages))
    assert not os.path.exists(doc["file_path"])

    out = await _call(page_view.handle_look_at_page, page_view.LOOK, project_id,
                      {"document_id": doc["id"], "page": page})

    assert out["ok"] is True, out
    assert out["result"] == {"document_id": doc["id"], "filename": name, "page": page,
                             "pages": len(pages)}
    assert out[page_view.SHOWN]["png"].startswith(PNG)


@pytest.mark.asyncio
@pytest.mark.parametrize("document,looks", [(PLANKS, [1, 2]), (JOISTS, [3, 1, 2])])
async def test_the_file_is_fetched_once_and_then_read_from_the_kept_copy(project, document, looks):
    project_id, ingested, _source, fetched = project
    name, pages = document
    doc = ingested(name, _pdf(pages))

    for page in looks:
        out = await _call(page_view.handle_look_at_page, page_view.LOOK, project_id,
                          {"document_id": doc["id"], "page": page})
        assert out["ok"] is True, out

    assert len(fetched) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("document", [PLANKS, JOISTS])
async def test_a_document_whose_file_cannot_be_found_is_said_so_and_nothing_is_shown(project, document):
    project_id, ingested, _source, _fetched = project
    name, _pages = document
    doc = ingested(name, None)

    out = await _call(page_view.handle_look_at_page, page_view.LOOK, project_id,
                      {"document_id": doc["id"], "page": 1})

    assert out["ok"] is False
    assert page_view.SHOWN not in out
    said = out["result"]["error"]
    assert name in said and "not held on this platform" in said
    assert "Error" not in said and "gone" not in said


@pytest.mark.asyncio
@pytest.mark.parametrize("document", [PLANKS, JOISTS])
async def test_a_file_the_source_no_longer_gives_is_said_so(project, document):
    project_id, ingested, source, _fetched = project
    name, pages = document
    doc = ingested(name, _pdf(pages))
    source.clear()

    out = await _call(page_view.handle_look_at_page, page_view.LOOK, project_id,
                      {"document_id": doc["id"], "page": 1})

    assert out["ok"] is False and page_view.SHOWN not in out
    assert "not held on this platform" in out["result"]["error"]


# --- the project file readers --------------------------------------------------

@_KIT
@pytest.mark.asyncio
@pytest.mark.parametrize("activities", [SHORT, LONG])
async def test_an_ingested_programme_is_read(project, activities):
    project_id, ingested, _source, _fetched = project
    doc = ingested("works.xer", _xer(activities))

    out = await _call(project_files.handle_programme_file_read, project_files.PROGRAMME,
                      project_id, {"document_id": doc["id"]})

    assert out["ok"] is True, out
    assert [a["code"] for a in out["result"]["activities"]] == [code for code, _n, _h in activities]


@_KIT
@pytest.mark.asyncio
@pytest.mark.parametrize("document", [PLANKS, JOISTS])
async def test_an_ingested_drawing_is_read(project, document):
    project_id, ingested, _source, _fetched = project
    name, pages = document
    doc = ingested(name, _pdf(pages))

    out = await _call(project_files.handle_drawing_measures_read, project_files.DRAWING,
                      project_id, {"document_id": doc["id"]})

    assert out["ok"] is True, out
    assert out["result"]["filename"] == name


@pytest.mark.asyncio
@pytest.mark.parametrize("handler,name,filename", [
    (project_files.handle_programme_file_read, project_files.PROGRAMME, "works.xer"),
    (project_files.handle_drawing_measures_read, project_files.DRAWING, "plan.pdf"),
])
async def test_a_reader_says_when_the_file_cannot_be_found(project, handler, name, filename):
    project_id, ingested, _source, _fetched = project
    doc = ingested(filename, None)

    out = await _call(handler, name, project_id, {"document_id": doc["id"]})

    assert out["ok"] is False
    said = out["result"]["error"]
    assert filename in said and "not held on this platform" in said
    assert "Error" not in said and "gone" not in said


# --- the finder the tools share -----------------------------------------------

@pytest.mark.parametrize("document", [PLANKS, JOISTS])
def test_file_of_gives_a_stored_file_as_it_stands(project, tmp_path, document):
    project_id, _ingested, _source, fetched = project
    name, pages = document
    path = tmp_path / name
    path.write_bytes(_pdf(pages))
    doc = store.add_document(project_id=project_id, original_name=name, stored_as=name,
                             file_path=str(path))

    assert project_files._file_of(doc) == str(path)
    assert fetched == []


@pytest.mark.parametrize("document", [PLANKS, JOISTS])
def test_file_of_gives_the_fetched_file_of_an_ingested_document(project, document):
    from app.core import file_crypto

    _project_id, ingested, _source, _fetched = project
    name, pages = document
    body = _pdf(pages)
    doc = ingested(name, body)

    path = project_files._file_of(doc)

    assert path and path != doc["file_path"] and path.endswith(".pdf")
    assert file_crypto.read_document(path) == body


@pytest.mark.parametrize("name", ["plan.pdf", "works.xer"])
def test_file_of_is_empty_when_nothing_gives_the_file(project, name):
    _project_id, ingested, _source, _fetched = project
    assert project_files._file_of(ingested(name, None)) == ""
