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

pytestmark = pytest.mark.skipif(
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
