"""A project's Primavera programme and its drawing are each read by a tool the
model can call: registered in the base package, answering from the named
document's own file inside the caller's project, a page at a time, and
filling nothing in. Every test writes its own files."""
from __future__ import annotations

import uuid

import pytest

from app.agents.base.project_files import (
    DRAWING, PAGE_ROWS, PROGRAMME, handle_drawing_measures_read, handle_programme_file_read)
from app.agents.core import tool_registry
from app.core import projects as store

#: The real file readers are construction-kit blocks: tests that read a real
#: file need the kit. The stand-in tests at the end need no kit.
_KIT = pytest.mark.skipif(
    not __import__("os").environ.get("CEREBRUM_DOMAIN_KITS"),
    reason="requires CEREBRUM_DOMAIN_KITS=construction")


def _xer(activities: list[tuple[str, str, int]]) -> str:
    """A Primavera export of ``activities`` (code, name, hours), each
    finish-to-start after the one before it."""
    rows = ["ERMHDR\t20.12\t2026-01-15\tProject\tSCRIPT\ttest\tdb\tPM\tAdmin\t\tWBS\t",
            "%T\tPROJECT", "%F\tproj_id\tproj_short_name\tplan_start_date\tplan_end_date",
            "%R\t1\tPRG\t2026-02-01 08:00\t2026-12-31 17:00",
            "%T\tCALENDAR", "%F\tclndr_id\tclndr_name\tday_hr_cnt", "%R\tCAL\tStandard\t8",
            "%T\tTASK", "%F\ttask_id\ttask_code\ttask_name\tclndr_id\ttarget_drtn_hr_cnt"]
    rows += [f"%R\t{1000 + i}\t{code}\t{name}\tCAL\t{hours}"
             for i, (code, name, hours) in enumerate(activities)]
    rows += ["%T\tTASKPRED", "%F\ttask_id\tpred_task_id\tpred_type\tlag_hr_cnt"]
    rows += [f"%R\t{1000 + i}\t{999 + i}\tPR_FS\t0" for i in range(1, len(activities))]
    return "\n".join(rows + ["%E", ""])


def _dxf(path, shapes: list[tuple[str, list[tuple[float, float]], bool]], units: int) -> None:
    import ezdxf

    doc = ezdxf.new()
    doc.units = units
    space = doc.modelspace()
    for layer, points, closed in shapes:
        space.add_lwpolyline(points, close=closed, dxfattribs={"layer": layer})
    doc.saveas(str(path))


@pytest.fixture
def project(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    from app.core import users

    store.init_db()
    users.init_db()
    users.ensure_user_exists("u1", email="u1@test.local")
    project_id = f"p-{uuid.uuid4().hex[:8]}"
    store.create_project("A project", user_id="u1", project_id=project_id)

    def add(name: str, write) -> dict:
        path = tmp_path / name
        write(path)
        return store.add_document(project_id=project_id, original_name=name,
                                  stored_as=name, file_path=str(path))

    return project_id, add


async def _call(handler, name, project_id, args):
    tool_registry.load()
    assert tool_registry.get(name).handler is handler
    return await handler(tool_registry.ToolCall(agent=None, name=name, args=args,
                                                project_id=project_id))


TWO = [("A10", "Excavate", 40), ("A20", "Blind", 16)]
FOUR = [("B1", "Pile", 80), ("B2", "Cap", 40), ("B3", "Column", 24), ("B4", "Slab", 56)]


@_KIT
@pytest.mark.asyncio
@pytest.mark.parametrize("activities", [TWO, FOUR])
async def test_the_programme_reader_gives_the_files_own_activities(project, activities):
    project_id, add = project
    doc = add("programme.xer", lambda p: p.write_text(_xer(activities), encoding="cp1252"))
    out = await _call(handle_programme_file_read, PROGRAMME, project_id, {"document_id": doc["id"]})
    assert out["ok"] is True, out
    result = out["result"]
    assert result["filename"] == "programme.xer" and result["document_id"] == doc["id"]
    assert [(a["code"], a["name"]) for a in result["activities"]] == [(c, n) for c, n, _ in activities]
    assert result["counts"]["activity_count"] == len(activities)
    assert (result["page"], result["pages"]) == (1, 1)


@_KIT
@pytest.mark.asyncio
@pytest.mark.parametrize("count", [PAGE_ROWS + 3, 2 * PAGE_ROWS + 1])
async def test_a_long_programme_comes_a_page_at_a_time_and_every_activity_once(project, count):
    project_id, add = project
    activities = [(f"C{i:03d}", f"Activity {i}", 8) for i in range(count)]
    doc = add("long.xer", lambda p: p.write_text(_xer(activities), encoding="cp1252"))
    first = await _call(handle_programme_file_read, PROGRAMME, project_id, {"document_id": doc["id"]})
    pages = first["result"]["pages"]
    assert pages == -(-count // PAGE_ROWS)
    seen = []
    for page in range(1, pages + 1):
        out = await _call(handle_programme_file_read, PROGRAMME, project_id,
                          {"document_id": doc["id"], "page": page})
        seen += [a["code"] for a in out["result"]["activities"]]
    assert seen == [code for code, _, _ in activities]
    past = await _call(handle_programme_file_read, PROGRAMME, project_id,
                       {"document_id": doc["id"], "page": pages + 1})
    assert past["ok"] is False and str(pages) in past["result"]["error"]


SLAB = [("SLAB", [(0, 0), (12, 0), (12, 8), (0, 8)], True), ("WALL", [(0, 0), (12, 0)], False)]
PAD = [("PAD", [(0, 0), (3, 0), (3, 2), (0, 2)], True), ("PAD", [(5, 0), (9, 0), (9, 5), (5, 5)], True)]


@_KIT
@pytest.mark.asyncio
@pytest.mark.parametrize("shapes, units, areas, lengths", [
    (SLAB, 6, {"SLAB": 96.0}, {"SLAB": 40.0, "WALL": 12.0}),          # drawn in metres
    (PAD, 6, {"PAD": 26.0}, {"PAD": 28.0}),
    ([(layer, [(x * 1000, y * 1000) for x, y in pts], closed) for layer, pts, closed in SLAB],
     4, {"SLAB": 96.0}, {"SLAB": 40.0, "WALL": 12.0}),                 # the same slab drawn in millimetres
])
async def test_the_drawing_reader_gives_lengths_and_areas_by_layer_in_the_drawings_unit(
        project, shapes, units, areas, lengths):
    project_id, add = project
    doc = add("plan.dxf", lambda p: _dxf(p, shapes, units))
    out = await _call(handle_drawing_measures_read, DRAWING, project_id, {"document_id": doc["id"]})
    assert out["ok"] is True, out
    layers = {row["layer"]: row for row in out["result"]["layers"]}
    assert {name: row["area_m2"] for name, row in layers.items() if row["closed_shapes"]} \
        == pytest.approx(areas)
    assert {name: row["length_m"] for name, row in layers.items()} == pytest.approx(lengths)


@_KIT
@pytest.mark.asyncio
@pytest.mark.parametrize("shapes", [SLAB, PAD])
async def test_the_drawing_reader_states_no_volume_and_no_height(project, shapes):
    """A volume needs a thickness the drawing or the user gives. The reader
    gives lengths and areas; no assumed height or volume is in its reply."""
    project_id, add = project
    doc = add("plan.dxf", lambda p: _dxf(p, shapes, 6))
    out = await _call(handle_drawing_measures_read, DRAWING, project_id, {"document_id": doc["id"]})
    text = str(out["result"])
    assert "volume" not in text and "height" not in text


@_KIT
@pytest.mark.asyncio
@pytest.mark.parametrize("handler, name, wrong_file", [
    (handle_programme_file_read, PROGRAMME, "plan.dxf"),
    (handle_drawing_measures_read, DRAWING, "programme.xer"),
])
async def test_a_file_of_another_kind_is_refused_by_name(project, handler, name, wrong_file):
    project_id, add = project
    doc = add(wrong_file, lambda p: p.write_text("x"))
    out = await _call(handler, name, project_id, {"document_id": doc["id"]})
    assert out["ok"] is False and wrong_file in out["result"]["error"]


@_KIT
@pytest.mark.asyncio
@pytest.mark.parametrize("handler, name", [
    (handle_programme_file_read, PROGRAMME), (handle_drawing_measures_read, DRAWING)])
@pytest.mark.parametrize("args, said", [
    ({}, "document_id"), ({"document_id": "d", "page": "two"}, "page"),
    ({"document_id": "d", "page": 0}, "page")])
async def test_a_call_the_tool_cannot_read_says_which_input(project, handler, name, args, said):
    project_id, _add = project
    out = await _call(handler, name, project_id, args)
    assert out["ok"] is False and said in out["result"]["error"]


@_KIT
@pytest.mark.asyncio
@pytest.mark.parametrize("handler, name", [
    (handle_programme_file_read, PROGRAMME), (handle_drawing_measures_read, DRAWING)])
async def test_a_document_of_another_project_is_not_read(project, handler, name):
    project_id, add = project
    doc = add("programme.xer", lambda p: p.write_text(_xer(TWO), encoding="cp1252"))
    other = f"p-{uuid.uuid4().hex[:8]}"
    store.create_project("Another project", user_id="u1", project_id=other)
    out = await _call(handler, name, other, {"document_id": doc["id"]})
    assert out["ok"] is False
    assert "Excavate" not in str(out)


@_KIT
@pytest.mark.asyncio
@pytest.mark.parametrize("handler, name, filename, write, seen", [
    (handle_programme_file_read, PROGRAMME, "shared.xer",
     lambda p: p.write_text(_xer(FOUR), encoding="cp1252"), "Column"),
    (handle_drawing_measures_read, DRAWING, "shared.dxf", lambda p: _dxf(p, PAD, 6), "PAD"),
])
async def test_a_shared_general_document_is_read_from_any_project(
        project, monkeypatch, handler, name, filename, write, seen):
    """What every project can search, every project can read as a file: a
    document of a shared general corpus is read from a project that does not
    hold it, by its id and by its name."""
    project_id, add = project
    shared = f"g-{uuid.uuid4().hex[:8]}"
    store.create_project("Shared", user_id="u1", project_id=shared)
    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", shared)
    path = __import__("pathlib").Path(__import__("os").environ["DATA_DIR"]) / filename
    write(path)
    doc = store.add_document(project_id=shared, original_name=filename,
                             stored_as=filename, file_path=str(path))
    for wanted in (doc["id"], filename):
        out = await _call(handler, name, project_id, {"document_id": wanted})
        assert out["ok"] is True, out
        assert seen in str(out["result"])


# -- stand-in readers: what the tools do with a reader's reply, no kit needed --

class _Block:
    """Stands in for a file-reading block: returns ``reply`` or raises."""

    def __init__(self, reply=None, raises=False):
        self.reply, self.raises = reply, raises

    async def process(self, input_data, params):
        if self.raises:
            raise RuntimeError("reader broke")
        return self.reply


@pytest.fixture
def stand_in(monkeypatch, project):
    from app import dependencies

    blocks: dict = {}
    monkeypatch.setattr(dependencies, "get_block_instance", lambda name: blocks[name])
    return project, blocks


def _activities(n):
    return [{"id": f"A{i}", "name": f"work {i}", "duration": i % 7 + 1} for i in range(n)]


@pytest.mark.asyncio
@pytest.mark.parametrize("count, page, rows, pages", [(PAGE_ROWS + 3, 2, 3, 2), (5, 1, 5, 1)])
async def test_a_stand_in_programme_is_paged_with_its_own_facts(stand_in, count, page, rows, pages):
    (pid, add), blocks = stand_in
    doc = add("plan.xer", lambda path: path.write_text("x"))
    blocks["primavera_parser"] = _Block({
        "status": "success", "activities": _activities(count), "milestones": [{"id": "M1"}],
        "schedule_data": {"project": {"name": "P"}, "activity_count": count, "wbs_count": 2,
                          "project_start": "2027-01-04", "project_finish": "2027-06-30"}})
    out = await _call(handle_programme_file_read, PROGRAMME, pid,
                      {"document_id": doc["id"], "page": str(page)})
    assert out["ok"] is True and out["name"] == PROGRAMME
    got = out["result"]
    assert (got["page"], got["pages"], len(got["activities"])) == (page, pages, rows)
    assert got["activities"][0]["id"] == f"A{(page - 1) * PAGE_ROWS}"
    assert got["counts"] == {"activity_count": count, "wbs_count": 2}
    assert (got["project_start"], got["project_finish"]) == ("2027-01-04", "2027-06-30")
    assert got["milestones"] == [{"id": "M1"}] and got["filename"] == "plan.xer"
    past = await _call(handle_programme_file_read, PROGRAMME, pid,
                       {"document_id": doc["id"], "page": str(pages + 1)})
    assert past["result"]["error"] == f"page {pages + 1} is past the last page ({pages})"


@pytest.mark.asyncio
@pytest.mark.parametrize("measures, shapes, layers", [
    ([{"layer": "WALL", "length_m": 2.5}, {"layer": "WALL", "length_m": 1.25}],
     [{"layer": "SLAB", "area_m2": 12.0}],
     [{"layer": "WALL", "lines": 2, "length_m": 3.75, "closed_shapes": 0, "area_m2": 0.0},
      {"layer": "SLAB", "lines": 0, "length_m": 0.0, "closed_shapes": 1, "area_m2": 12.0}]),
    ([{"layer": "PIPE", "length_m": 10.0}, {"layer": "PIPE", "length_m": None}],
     [{"layer": "PIPE", "area_m2": 3.5}, {"layer": "PIT", "area_m2": 1.5}],
     [{"layer": "PIPE", "lines": 1, "length_m": 10.0, "closed_shapes": 1, "area_m2": 3.5},
      {"layer": "PIT", "lines": 0, "length_m": 0.0, "closed_shapes": 1, "area_m2": 1.5}]),
])
async def test_a_stand_in_drawing_is_totalled_by_layer(stand_in, measures, shapes, layers):
    (pid, add), blocks = stand_in
    doc = add("plan.dxf", lambda path: path.write_text("x"))
    blocks["drawing_qto"] = _Block({"status": "success", "measurements": measures,
                                    "areas": shapes, "drawing_units": "m", "entity_count": 9})
    out = await _call(handle_drawing_measures_read, DRAWING, pid, {"document_id": doc["id"]})
    assert out["ok"] is True and out["name"] == DRAWING
    got = out["result"]
    assert got["layers"] == layers
    assert got["reading"] == {"drawing_units": "m", "entity_count": 9}
    assert (got["page"], got["pages"], "rooms" in got) == (1, 1, False)
    assert len(got["lines"]) == len(measures) and len(got["closed_shapes"]) == len(shapes)


@pytest.mark.asyncio
@pytest.mark.parametrize("handler, name, block, filename", [
    (handle_programme_file_read, PROGRAMME, "primavera_parser", "plan.xer"),
    (handle_drawing_measures_read, DRAWING, "drawing_qto", "plan.dxf"),
])
@pytest.mark.parametrize("reader, said", [
    (_Block(raises=True), "the file reader failed on {f} (RuntimeError); nothing is known about its content"),
    (_Block({"status": "error", "error": "bad header"}), "{f} could not be read: bad header"),
])
async def test_a_reader_that_fails_is_reported_by_name(stand_in, handler, name, block, filename, reader, said):
    (pid, add), blocks = stand_in
    doc = add(filename, lambda path: path.write_text("x"))
    blocks[block] = reader
    out = await _call(handler, name, pid, {"document_id": doc["id"]})
    assert out == {"name": name, "ok": False,
                   "result": {"status": "error", "error": said.format(f=filename)}}


@pytest.mark.asyncio
@pytest.mark.parametrize("page, said", [
    ("0", "page is a whole number from 1"), ("two", "page is a whole number from 1"),
    ("", None), (None, None),
])
async def test_the_page_asked_for_is_a_whole_number_from_one(stand_in, page, said):
    (pid, add), blocks = stand_in
    doc = add("plan.xer", lambda path: path.write_text("x"))
    blocks["primavera_parser"] = _Block({"status": "success", "activities": _activities(3)})
    out = await _call(handle_programme_file_read, PROGRAMME, pid,
                      {"document_id": doc["id"], "page": page})
    if said:
        assert out == {"name": PROGRAMME, "ok": False, "result": {"status": "error", "error": said}}
    else:
        assert out["ok"] is True and out["result"]["page"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("in_shared, found", [(True, True), (False, False)])
async def test_a_document_is_found_in_the_project_then_in_the_shared_documents(
        monkeypatch, stand_in, tmp_path, in_shared, found):
    from app.core.rag import retriever

    (pid, add), blocks = stand_in
    shared = f"shared-{pid}"
    store.create_project("Shared", user_id="u1", project_id=shared)
    monkeypatch.setattr(retriever, "_general_knowledge_project_ids", lambda: [shared])
    name = "common.xer" if in_shared else "elsewhere.xer"
    path = tmp_path / name
    path.write_text("x")
    other = shared if in_shared else f"other-{pid}"
    if not in_shared:
        store.create_project("Other", user_id="u1", project_id=other)
    doc = store.add_document(project_id=other, original_name=name, stored_as=name,
                             file_path=str(path))
    blocks["primavera_parser"] = _Block({"status": "success", "activities": _activities(1)})
    out = await _call(handle_programme_file_read, PROGRAMME, pid, {"document_id": doc["id"]})
    assert out["ok"] is found
    if found:
        assert out["result"]["document_id"] == doc["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("handler, name", [
    (handle_programme_file_read, PROGRAMME), (handle_drawing_measures_read, DRAWING)])
async def test_a_call_with_no_project_says_so(handler, name):
    tool_registry.load()
    out = await handler(tool_registry.ToolCall(agent=None, name=name, args={"document_id": "x"},
                                               project_id=None))
    assert out == {"name": name, "ok": False,
                   "result": {"status": "error", "error": "no project in scope"}}


@pytest.mark.parametrize("where", ["own", "shared"])
def test_find_looks_in_the_project_first_then_in_the_shared_documents(monkeypatch, project, tmp_path, where):
    from app.agents.base.project_files import _find
    from app.core.rag import retriever

    pid, add = project
    shared = f"shared-{pid}"
    store.create_project("Shared", user_id="u1", project_id=shared)
    monkeypatch.setattr(retriever, "_general_knowledge_project_ids", lambda: [shared])
    path = tmp_path / "plan.xer"
    path.write_text("x")
    doc = store.add_document(project_id=pid if where == "own" else shared, original_name="plan.xer",
                             stored_as="plan.xer", file_path=str(path))
    assert _find(pid, doc["id"])["id"] == doc["id"]
    assert _find(pid, "no-such-document") is None


@_KIT
@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["plan.dwg", "SITE PLAN.DWG"])
async def test_a_dwg_comes_back_with_the_drawing_blocks_own_reason(project, name):
    """Step one: the drawing block is given the .dwg file and answers.
    Step two: the tool is asked for the same document; its reply carries that
    answer word for word, named by the file, as a refusal rather than a read
    that failed, and without the HTTP status meant for the block's own route."""
    from app.dependencies import get_block_instance

    project_id, add = project
    doc = add(name, lambda p: p.write_bytes(b"AC1032" + bytes(64)))
    block = await get_block_instance("drawing_qto").process({"file_path": doc["file_path"]}, {})
    assert block["status"] == "error" and block["format"] == "dwg"
    out = await _call(handle_drawing_measures_read, DRAWING, project_id, {"document_id": doc["id"]})
    assert out["ok"] is False
    assert out["result"]["error"] == f"{name}: {block['error']}"
    assert out["result"]["format"] == block["format"]
    assert "client_error_status" not in out["result"]


# -- drawing sheet read: a .pdf sheet's texts, its scale checked on its own
# dimensions, then a vision read of a zone checked on the text layer. The
# drawing block is the real one, reached through the stand-in registry, so
# the chain runs with or without the construction kit.

def _pdf_sheet(path, rect, dims, scale_text):
    """A one-page drawing: one rectangle, a dimension string on its top and on
    its right edge, a room label and the scale note."""
    import fitz

    doc = fitz.open()
    page = doc.new_page(width=842, height=595)
    x0, y0, x1, y1 = rect
    page.draw_rect(fitz.Rect(*rect), width=1)
    page.insert_text(((x0 + x1) / 2 - 12, y0 - 8), dims[0], fontsize=9)
    page.insert_text((x1 + 6, (y0 + y1) / 2 + 3), dims[1], fontsize=9)
    page.insert_text(((x0 + x1) / 2 - 12, (y0 + y1) / 2), "ROOM", fontsize=10)
    page.insert_text((600, 560), scale_text, fontsize=10)
    doc.save(str(path))


@pytest.mark.asyncio
@pytest.mark.parametrize("rect, dims, scale_text, denominator", [
    ((100, 100, 316, 244), ("12000", "8000"), "PLAN  SCALE 1:100", 100),
    ((80, 120, 230, 420), ("4000", "9000"), "SECTION SCALE 1:50", 50),
])
async def test_a_sheets_scale_is_checked_on_its_own_dimensions_and_a_vision_read_is_checked_on_its_text(
        monkeypatch, stand_in, tmp_path, rect, dims, scale_text, denominator):
    import json

    from app.agents.base.project_files import SHEET, handle_drawing_sheet_read
    from app.blocks.drawing_qto import DrawingQTOBlock
    from app.core import drawing_vision, llm_client

    (pid, add), blocks = stand_in
    blocks["drawing_qto"] = DrawingQTOBlock()
    monkeypatch.delenv(drawing_vision.SETTING, raising=False)

    async def read(name, args):
        doc = add(name, lambda path: None)
        return await _call(handle_drawing_sheet_read, SHEET, pid, {"document_id": doc["id"], **args})

    _pdf_sheet(tmp_path / "first.pdf", rect, dims, scale_text)
    first = (await read("first.pdf", {"dimension_unit": "mm"}))["result"]
    assert first["has_text_layer"] is True and first["sheet_page"] == 1
    assert {t["text"] for t in first["texts"]} >= set(dims)
    assert [s["bbox_pt"] for s in first["closed_shapes"]] == [list(rect)]
    assert first["scale"]["status"] == "unconfirmed" and first["scale"]["stated"] == [
        f"1:{denominator}"]
    assert first["vision"]["read"] is False and drawing_vision.SETTING in first["vision"]["reason"]
    x0, y0, x1, y1 = rect
    assert {p["edge"]: p["measured_mm"] for p in first["scale"]["pairs"]} == pytest.approx(
        {"top": (x1 - x0) * 25.4 / 72 * denominator, "right": (y1 - y0) * 25.4 / 72 * denominator},
        abs=0.1)
    # the scale is not confirmed, so no area in square metres is worked, and the reply says why
    assert first["areas_m2"]["worked"] is False and "unconfirmed" in first["areas_m2"]["reason"]
    assert "shapes" not in first["areas_m2"]
    # no unit given: the scale is not checked, and the reply says what is missing
    unitless = (await read("first.pdf", {}))["result"]["scale"]
    assert unitless["status"] == "not checked" and "unit" in unitless["reason"]
    # a zone that is not four numbers, or is upside down, is refused by its reason
    bad = (await read("first.pdf", {"zone": [x1, y1, x0, y0]}))["result"]["error"]
    assert "greater than" in bad
    assert "four numbers" in (await read("first.pdf", {"zone": ["a", 1, 2, 3]}))["result"]["error"]

    # the second step is fed by the first: the edges as measured become the sheet's dimensions
    measured = {p["edge"]: p["measured_mm"] for p in first["scale"]["pairs"]}
    second_dims = (f"{measured['top']:.0f}", f"{measured['right']:.0f}")
    _pdf_sheet(tmp_path / "second.pdf", rect, second_dims, scale_text)
    monkeypatch.setenv(drawing_vision.SETTING, "a-vision-model")
    seen = {}

    async def stand_in_client(messages, **kw):
        seen.update(model=kw.get("model"), image=messages[0]["content"][1]["image_url"]["url"][:22])
        return json.dumps({"items": [
            {"text": second_dims[0], "type": "dimension"},
            {"text": "3150", "type": "dimension"},
            {"text": "ROOM", "type": "label"},
            {"type": "note", "unreadable": True},
            {"text": f"SCALE 1:{denominator}", "type": "note"}]})

    monkeypatch.setattr(llm_client, "complete", stand_in_client)
    zone = [x0 - 20, y0 - 20, x1 + 40, y1 + 20]
    second = (await read("second.pdf", {"dimension_unit": "mm", "zone": zone}))["result"]
    assert second["scale"]["status"] == "confirmed"
    # the scale confirmed: the shape's area in square metres is its two measured edges multiplied
    area = second["areas_m2"]
    assert area["worked"] is True and area["metres_per_pt"] == pytest.approx(
        25.4 / 72 * denominator / 1000)
    assert [s["bbox_pt"] for s in area["shapes"]] == [list(rect)]
    assert area["shapes"][0]["area_m2"] == pytest.approx(
        measured["top"] * measured["right"] / 1e6, rel=1e-3)
    assert seen == {"model": "a-vision-model", "image": "data:image/png;base64,"}
    assert second["vision"]["zone"] == zone
    statuses = [(i.get("text"), i["status"]) for i in second["vision"]["items"]]
    assert statuses[:4] == [(second_dims[0], "confirmed"), ("3150", "unconfirmed"),
                        ("ROOM", "words only"), (None, "unread")]
    assert "numbers" not in second["vision"]["items"][3]
    # the scale note is on the page but outside the zone read: the zone's own texts are the
    # check, so its figure is not confirmed by it
    assert statuses[4] == (f"SCALE 1:{denominator}", "unconfirmed")

    # the third step reuses the second sheet's dimensions, with a second scale printed on it,
    # and the provider gives back no text: the scale is not picked, and no item list is made up
    _pdf_sheet(tmp_path / "third.pdf", rect, second_dims, f"{scale_text}  DETAIL SCALE 1:5")

    async def silent_client(messages, **kw):
        return None

    monkeypatch.setattr(llm_client, "complete", silent_client)
    third = (await read("third.pdf", {"dimension_unit": "mm"}))["result"]
    assert third["scale"]["status"] == "not checked" and "more than one" in third["scale"]["reason"]
    assert third["areas_m2"]["worked"] is False and "more than one" in third["areas_m2"]["reason"]
    assert third["scale"]["stated"] == sorted({f"1:{denominator}", "1:5"})
    assert third["vision"]["read"] is False and "no list of items" in third["vision"]["reason"]

    # the fourth step takes the module's own steps one at a time on the second sheet, each
    # fed by the one before: its text layer, the zone's texts, the scale on its shape, the
    # numbers checked, and the vision read through the provider client
    import asyncio
    import struct

    from app.core import drawing_sheet

    second_path = str(tmp_path / "second.pdf")
    layer = drawing_sheet.text_layer(second_path, 1)
    assert layer["page_size_pt"] == [842, 595]
    assert {t["text"] for t in layer["texts"]} == {*second_dims, "ROOM", scale_text}
    inside = drawing_sheet.in_zone(layer["texts"], zone)
    assert {t["text"] for t in inside} == {*second_dims, "ROOM"}
    assert len(drawing_sheet.in_zone(layer["texts"], None)) == len(layer["texts"])
    on_shape = drawing_sheet.scale_check([{"bbox_pt": list(rect)}], layer["texts"], "mm")
    assert on_shape["status"] == "confirmed" and on_shape["stated"] == [f"1:{denominator}"]
    assert {p["edge"]: p["stated_mm"] for p in on_shape["pairs"]} == {
        "top": float(second_dims[0]), "right": float(second_dims[1])}
    no_shape = drawing_sheet.scale_check([], layer["texts"], "mm")
    assert no_shape["status"] == "not checked" and no_shape["reason"] == "no shape with its position"
    # the same texts without the scale line: no scale printed; no texts at all: an image page
    unscaled = [t for t in layer["texts"] if t["text"] != scale_text]
    assert drawing_sheet.scale_check([{"bbox_pt": list(rect)}], unscaled, "mm")["reason"] == (
        "the sheet prints no scale")
    imaged = drawing_sheet.scale_check([{"bbox_pt": list(rect)}], [], "mm")
    assert imaged["status"] == "not checked" and "no text layer" in imaged["reason"]
    note = [{"text": f"SCALE 1:{denominator}", "type": "note"}]
    assert drawing_sheet.confirm_numbers(note, inside)[0]["status"] == "unconfirmed"
    assert drawing_sheet.confirm_numbers(note, layer["texts"])[0]["numbers"] == [
        {"number": "1", "status": "confirmed"}, {"number": str(denominator), "status": "confirmed"}]

    assert drawing_vision.vision_model() == "a-vision-model"
    png = drawing_vision.render_zone_png(second_path, 1, zone)
    width, height = struct.unpack(">II", png[16:24])
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert (width, height) == pytest.approx(
        ((zone[2] - zone[0]) / 72 * drawing_vision.ZONE_DPI,
         (zone[3] - zone[1]) / 72 * drawing_vision.ZONE_DPI), abs=2)
    asked = {}

    async def fenced_client(messages, **kw):
        asked.update(model=kw.get("model"), image=messages[0]["content"][1]["image_url"]["url"][:22])
        return "```json\n" + json.dumps({"items": [{"text": second_dims[1], "type": "dimension"}]}) + "\n```"

    monkeypatch.setattr(llm_client, "complete", fenced_client)
    ask = drawing_vision.provider_ask(drawing_vision.vision_model())
    direct = await asyncio.to_thread(drawing_vision.read_zone, png, inside, ask)
    assert asked == {"model": "a-vision-model", "image": "data:image/png;base64,"}
    assert direct == {"read": True, "items": [
        {"text": second_dims[1], "type": "dimension", "status": "confirmed",
         "numbers": [{"number": second_dims[1], "status": "confirmed"}]}]}
    monkeypatch.delenv(drawing_vision.SETTING)
    assert drawing_vision.vision_model() == ""
    unset = drawing_vision.read_zone(png, inside, None)
    assert unset["read"] is False and drawing_vision.SETTING in unset["reason"]
