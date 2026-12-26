"""The drawing and document reader faults of the "Points to check" lists.

Every drawing here is generated at test time; every size, number and name is
invented, and every expected figure is worked by hand in the comment beside
it. Each rule is held on two sets of figures.
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import ezdxf
import fitz  # PyMuPDF
import pytest
import yaml

from app.agents.base import project_files
from app.agents.core import tool_registry
from app.agents.driver import routes as driver_routes
from app.agents.hats.planning.tools import handle_generate_wbs
from app.blocks import BLOCK_REGISTRY
from app.blocks.drawing_qto import (
    DrawingQTOBlock,
    _dxf_length_unit,
    _height_given_m,
    _revision_from_number_tail,
    _split_dimension_annotations,
    _stated_dimension,
)
from app.blocks.project_dashboard import ProjectDashboardBlock
from app.containers.construction import ConstructionContainer
from app.containers.construction import documents as construction_documents
from app.containers.construction import schedule as schedule_module
from app.containers.construction import stated_quantities
import app.core.construction_knowledge as construction_knowledge
import app.core.cross_domain_reasoner as cross_domain_reasoner
import app.core.doc_types as doc_types
import app.core.word_match as word_match
import app.core.workflow_templates as workflow_templates
from app.core import doc_standing, doc_typing, predefined_reasoning, upload_limits
from app.core.cad_formats import DWG_NOT_SUPPORTED
from app.core.cm_domain_status import panels_to_domain_status
from app.core.cm_step_aliases import STEP_TO_TARGET
from app.core.data_transformer import DataTransformer, cost_words
from app.core.dependency_graph import (
    DEFAULT_RULES,
    DependencyGraph,
    Domain,
    ProjectHealthAggregator,
    SuggestedAction,
    TriggerCondition,
    _score_band,
)
from app.document_engine.reasoner import DocumentReasoner
from app.infra.monitoring import MonitoringBlock
from app.schemas.project_session import ProjectSession
from app.schemas.schedule import ScheduleScope
from tests.conftest import construction_kit_markers, requires_construction_kit

MM, M, KM, YARDS, DECIMETRES, NO_UNIT = 4, 6, 7, 10, 14, 0
US_SURVEY_FEET, MILS = 21, 9


def _dxf(path: Path, units: int, lines=(), rooms=(), dimensioned=()) -> Path:
    """A drawing of straight lines along x, closed rectangles and, for each
    length in ``dimensioned``, a line with a dimension written on it."""
    doc = ezdxf.new("R2010")
    doc.units = units
    msp = doc.modelspace()
    for i, length in enumerate(lines):
        msp.add_line((0, 10 * i), (length, 10 * i), dxfattribs={"layer": "WALLS"})
    for i, length in enumerate(dimensioned):
        y = -10 * (i + 1)
        msp.add_line((0, y), (length, y), dxfattribs={"layer": "WALLS"})
        dim = msp.add_linear_dim(base=(0, y - 2), p1=(0, y), p2=(length, y), dxfattribs={"layer": "DIMS"})
        dim.render()
        dim.dimension.dxf.actual_measurement = length
    for i, (w, d) in enumerate(rooms):
        x = 1000 * (i + 1)
        msp.add_lwpolyline([(x, 0), (x + w, 0), (x + w, d), (x, d)], close=True, dxfattribs={"layer": "ROOMS"})
    doc.saveas(str(path))
    return path


def _run(path, params=None) -> dict:
    return asyncio.run(DrawingQTOBlock().process({"file_path": str(path)}, params or {}))


# ── L3-105: a dimensioned line is measured once ─────────────────────────────


@pytest.mark.parametrize("units, plain, dimensioned, total_m, per_layer", [
    # mm drawing: 4200 + 7500 drawn = 11.7 m; the 7500 dimension is not added (19.2 would be the double count)
    (MM, [4200], [7500], 11.7, 11.7),
    # metre drawing: 3.5 + 12.25 + 6 drawn = 21.75 m; the two dimensions (12.25 and 6) are not added (40.0)
    (M, [3.5], [12.25, 6], 21.75, 21.75),
])
def test_a_dimensioned_line_is_measured_once(tmp_path, units, plain, dimensioned, total_m, per_layer):
    r = _run(_dxf(tmp_path / "plan.dxf", units, lines=plain, dimensioned=dimensioned))
    assert r["status"] == "success"
    assert r["total_length_m"] == total_m
    assert [m["type"] for m in r["measurements"]] == ["line"] * (len(plain) + len(dimensioned))
    assert len(r["dimension_annotations"]) == len(dimensioned)
    assert {d["type"] for d in r["dimension_annotations"]} == {"dimension"}
    # the reader's per-layer table adds what the take-off lists as drawn, so it agrees
    rows = project_files._by_layer(r["measurements"], [])
    assert round(sum(row["length_m"] for row in rows), 3) == per_layer


@pytest.mark.parametrize("entries, drawn, stated", [
    ([{"type": "line", "length_m": 2.0}, {"type": "dimension", "length_m": 2.0}], 1, 1),
    ([{"type": "dimension", "length_m": 9.0}, {"type": "arc", "length_m": 1.5},
      {"type": "polyline", "length_m": 4.0}, {"type": "dimension", "length_m": 4.0}], 2, 2),
])
def test_split_dimension_annotations_keeps_what_is_drawn(entries, drawn, stated):
    got_drawn, got_stated = _split_dimension_annotations(entries)
    assert (len(got_drawn), len(got_stated)) == (drawn, stated)
    assert all(m["type"] != "dimension" for m in got_drawn)


# ── L2-025, L2-034: a height is never assumed ───────────────────────────────


@pytest.mark.parametrize("room, height_m, volume_m3", [
    ((6, 4), 2.8, 67.2),      # 6 x 4 = 24 m2, x 2.8 m = 67.2 m3
    ((10, 5), 4.5, 225.0),    # 10 x 5 = 50 m2, x 4.5 m = 225 m3
])
def test_a_volume_is_worked_only_from_the_height_given(tmp_path, room, height_m, volume_m3):
    path = _dxf(tmp_path / "rooms.dxf", M, rooms=[room])
    given = _run(path, {"height_m": height_m})
    assert [v["volume_m3"] for v in given["estimated_volumes"]] == [volume_m3]
    assert [v["height_m"] for v in given["estimated_volumes"]] == [height_m]
    assert "volumes_note" not in given and "assumed_height_m" not in given["estimated_volumes"][0]
    # the same drawing by its path alone: no height, so no volume and the input is asked for by name
    silent = asyncio.run(DrawingQTOBlock().process(str(path)))
    assert silent["status"] == "success" and silent["estimated_volumes"] == []
    assert "height_m" in silent["volumes_note"]
    assert silent["total_area_m2"] == room[0] * room[1]


@pytest.mark.parametrize("params, height, refused", [
    ({}, None, False),
    ({"height_m": ""}, None, False),
    ({"height_m": "3.2"}, 3.2, False),
    ({"height_m": 2.75}, 2.75, False),
    ({"height_m": 0}, None, True),
    ({"height_m": -2.4}, None, True),
    ({"height_m": "tall"}, None, True),
])
def test_height_given_m_reads_or_refuses(tmp_path, params, height, refused):
    got, reason = _height_given_m(params)
    assert got == height
    assert bool(reason) is refused
    assert ("height_m" in reason) is refused
    if refused:
        r = _run(_dxf(tmp_path / "r.dxf", M, rooms=[(6, 4)]), params)
        assert r["status"] == "error" and "height_m" in r["error"]
    assert DrawingQTOBlock()._estimate_volumes([{"type": "polyline_area", "area_m2": 20.0}], params) == (
        [] if height is None else [{"type": "polyline_area_volume", "area_m2": 20.0, "height_m": height,
                                    "method": "area_x_given_height", "volume_m3": round(20.0 * height, 4),
                                    "layer": ""}])


def test_the_take_off_holds_no_height_of_its_own():
    from app.core import construction_constants

    assert not [name for name in vars(construction_constants) if "CEILING_HEIGHT" in name]


# ── L2-033: the unit the DXF states is the unit it is measured in ───────────


@pytest.mark.parametrize("code, factor, name", [
    (YARDS, 0.9144, "yards"),            # 1 yard = 0.9144 m
    (KM, 1000.0, "kilometers"),
    (DECIMETRES, 0.1, "decimeters"),
    (1, 0.0254, "inches"),               # the units read before are read the same
    (2, 0.3048, "feet"),
    (MM, 0.001, "millimeters"),
    (5, 0.01, "centimeters"),
    (M, 1.0, "meters"),
])
def test_dxf_length_unit_converts_every_unit_the_format_names(code, factor, name):
    assert _dxf_length_unit(code) == {"factor": factor, "name": name, "stated": True}


@pytest.mark.parametrize("code", [US_SURVEY_FEET, MILS, 99, -3, "feet", None])
def test_dxf_length_unit_refuses_a_unit_it_cannot_convert(code):
    got = _dxf_length_unit(code)
    assert set(got) == {"error"}
    assert "factor" not in got


@pytest.mark.parametrize("units, length, metres", [
    (YARDS, 5, 4.572),       # 5 yd x 0.9144 = 4.572 m (0.005 m when read as millimetres)
    (KM, 2, 2000.0),         # 2 km = 2000 m (0.002 m when read as millimetres)
])
def test_a_drawing_in_another_unit_is_measured_in_that_unit(tmp_path, units, length, metres):
    r = _run(_dxf(tmp_path / "site.dxf", units, lines=[length]))
    assert r["status"] == "success"
    assert r["total_length_m"] == metres
    assert "units_note" not in r
    assert r["drawing_unit_name"] == _dxf_length_unit(units)["name"]


@pytest.mark.parametrize("length, metres", [(3000, 3.0), (4500, 4.5)])
def test_a_drawing_with_no_unit_says_what_it_was_read_as(tmp_path, length, metres):
    r = _run(_dxf(tmp_path / "bare.dxf", NO_UNIT, lines=[length]))
    assert r["status"] == "success"
    assert r["total_length_m"] == metres
    assert "millimetre" in r["units_note"] and "unit_scale" in r["units_note"]
    assert r["drawing_unit_name"] == "millimetres"
    assert _dxf_length_unit(NO_UNIT) == {"factor": 0.001, "name": "millimetres", "stated": False}


@pytest.mark.parametrize("units", [US_SURVEY_FEET, MILS])
def test_a_drawing_in_a_unit_that_cannot_be_converted_is_not_measured(tmp_path, units):
    r = _run(_dxf(tmp_path / "odd.dxf", units, lines=[40]))
    assert r["status"] == "error"
    assert "measurements" not in r
    assert "yards" in r["error"] and "millimeters" in r["error"]


@pytest.mark.parametrize("fact", ["units_note", "drawing_unit_name"])
def test_the_reading_tool_passes_the_unit_on(fact):
    assert fact in project_files._READING_FACTS


# ── L2-026: the PDF scale figure is points to metres of paper ───────────────


def _pdf_line(path: Path, length_pt: float) -> Path:
    doc = fitz.open()
    page = doc.new_page(width=1000, height=600)
    page.draw_line((100, 300), (100 + length_pt, 300), color=(0, 0, 0), width=0.5)
    doc.save(str(path))
    doc.close()
    return path


@pytest.mark.parametrize("length_pt, plot_scale, metres", [
    (720, 100, 25.400016),   # 720 pt = 10 in = 0.254 m of paper, x 100 = 25.4 m (figure as written: 720 x 0.0352778)
    (360, 50, 6.350004),     # 360 pt = 5 in = 0.127 m of paper, x 50 = 6.35 m (360 x 0.0176389)
])
def test_the_pdf_scale_figure_is_metres_of_paper(tmp_path, length_pt, plot_scale, metres):
    r = DrawingQTOBlock()._extract_from_pdf(
        str(_pdf_line(tmp_path / "line.pdf", length_pt)), {"pdf_scale_factor": 0.000352778 * plot_scale,
                                                           "ocr_fallback": False})
    assert r["status"] == "success"
    assert r["totals"]["length_scaled"] == metres
    for words in (DrawingQTOBlock._extract_from_pdf.__doc__, r["scale_note"]):
        assert "0.000352778" in words
        assert "mm-of-paper" not in words and "in mm" not in words
        assert "of paper" in words


# ── L2-036: a sheet sequence at the end of a number is not a revision ───────


def _sheet(path: Path, number: str) -> Path:
    """A sheet whose title block gives the drawing number with no label."""
    doc = fitz.open()
    page = doc.new_page(width=842, height=595)
    page.draw_rect(fitz.Rect(40, 60, 600, 400), color=(0, 0, 0), width=1)
    page.insert_text((60, 120), "ALL LEVELS ARE IN METRES ABOVE SITE DATUM", fontsize=8, fontname="helv")
    cells = [(20, "TITLE", "PUMP ROOM GENERAL ARRANGEMENT"), (300, "SCALE", "1:50"), (540, "", number)]
    for x, label, value in cells:
        page.draw_rect(fitz.Rect(x, 512, x + 230, 550), color=(0, 0, 0), width=0.5)
        if label:
            page.insert_text((x + 3, 519), label, fontsize=5, fontname="helv")
        page.insert_text((x + 3, 533), value, fontsize=9, fontname="helv")
    doc.save(str(path))
    doc.close()
    return path


@pytest.mark.parametrize("number, revision", [
    ("QR-HM-104-2003-KLM-DRW-ST-205-0000012-04", None),      # a pure number is a sheet sequence
    ("TS-WN-210-FGH-1007-DRW-AR-310-000045-12", None),
    ("QR-HM-104-2003-KLM-DRW-ST-205-0000012-KLM", None),     # a three-letter word is a code token
    ("QR-HM-104-2003-KLM-DRW-ST-205-0000012-B", "B"),
    ("TS-WN-210-FGH-1007-DRW-AR-310-000045-P02", "P02"),
])
def test_an_unlabelled_number_gives_a_revision_by_the_one_rule(tmp_path, number, revision):
    assert _revision_from_number_tail(number) == revision
    r = _run(_sheet(tmp_path / "sheet.pdf", number))
    assert r["drawing"]["drawing_number"] == number, r["errors"]
    assert r["drawing"]["revision"] == revision


# ── L2-096, L2-092 and siblings: a listed word is read as a whole word ──────


@pytest.mark.parametrize("word, reads, does_not_read", [
    ("detail", ["detail", "Details", "03_DETAIL_x"], ["detailed", "retail"]),
    ("quantity", ["quantity", "Quantities"], ["quantityx"]),
    ("p6", ["P6", "p6v2", "rev_p6"], ["P60", "cp6"]),
    ("vo", ["VO", "VO12", "vo-7", "VOs"], ["volume", "voltage"]),
    ("RFI-", ["RFI-012", "rfi 012", "RFI012"], ["RFI log", "RFI-"]),
    ("change order", ["change order", "Change_Orders", "change-order 4"], ["exchange order", "change ordering"]),
])
def test_word_pattern_reads_whole_words(word, reads, does_not_read):
    assert [t for t in reads if not word_match.has_word(word, t)] == []
    assert [t for t in does_not_read if word_match.has_word(word, t)] == []
    assert word_match.word_pattern(word).search(reads[0])
    assert not word_match.has_any_word([word], " ".join(does_not_read))
    assert word_match.has_any_word(["zzz", word], reads[-1])


@pytest.mark.parametrize("blank", ["", "  ", "-"])
def test_word_pattern_of_nothing_matches_nothing(blank):
    assert not word_match.has_word(blank, "any text at all 12")


@pytest.mark.parametrize("name, words", [
    ("SlabLayout", "Slab Layout"), ("RoofBeamPLAN", "Roof Beam PLAN"), ("NCRReport", "NCR Report"), ("Slab", "Slab")])
def test_name_words_parts_joined_up_words(name, words):
    assert word_match.name_words(name) == words


@pytest.mark.parametrize("name, kind", [
    ("Concrete layout.pdf", "drawing"),            # "co" inside "concrete"
    ("Column schedule.pdf", "schedule"),
    ("Column setting out.pdf", "drawing"),         # "co" inside "column"
    ("Voltage diagram.pdf", "drawing"),            # "vo" inside "voltage"
    ("Inspection 14.pdf", "report"),               # "spec" inside "inspection"
    ("CO-014 stair.pdf", "change_order"),
    ("VO 7 lintels.pdf", "change_order"),
    ("Specifications.pdf", "specification"),
    ("WallSpecification.pdf", "specification"),
    ("Quantities L2.pdf", "bom"),
    ("frame.ifc", "bim"),
    ("P6 export.pdf", "schedule"),
    ("Sheet P60.pdf", "drawing"),                  # "p6" inside "p60"
    ("Core wall.pdf", "drawing"), ("COVER SHEET.pdf", "drawing"), ("ACME CO layout.pdf", "change_order"),   # as before: a word of its own
    ("CO register.pdf", "change_order"), ("Approved CO.pdf", "change_order"), ("CO No 14.pdf", "change_order"),
    ("CO#12.pdf", "change_order"), ("PCO-12.pdf", "change_order"), ("MEPVO12.pdf", "change_order"), ("CONCRETE.pdf", "drawing"),
    ("TESCO layout.pdf", "drawing"),
    ("VOregister.pdf", "change_order"), ("COlog.pdf", "change_order"),
    ("Contract programme.xer", "schedule"), ("Latest pour.jpg", "image"),
    ("Subcontract 4.pdf", "contract"),
    ("pour.jpg", "image"),
    ("Hazard list.pdf", "safety_audit"),
    ("CPMSchedule.pdf", "schedule"),               # an acronym joined to a word
    ("NCRReport.pdf", "report"),
    ("ITPTest.pdf", "report"),
    ("HVACSpec.pdf", "specification"),
    ("masterschedule.pdf", "schedule"),            # joined without a capital
    ("SUBCONTRACTAGREEMENT.pdf", "contract"),
    ("sitephotos.zip", "image"),
    ("Photographs L3.pdf", "image"),
    ("Hazardous zones.pdf", "safety_audit"),
    # small letters after a short form in capitals, or after a digit and a capital
    ("IFCmodel.pdf", "bim"),
    ("3Dmodel.pdf", "bim"),
    ("BIMmodel_L2.pdf", "bim"),
    ("MEPspec.pdf", "specification"),
    ("MEPbill.pdf", "bom"),
    ("HSEaudit.pdf", "safety_audit"),
    ("NCRphotos.pdf", "image"),
    ("GCterms.pdf", "contract"),
    # a version at the end
    ("ProjectModelv2.nwd", "bim"),
    ("STRmodelv12.pdf", "bim"), ("QUANTITYrev3.pdf", "bom"),
    ("Doorspecrev3.pdf", "specification"),
    # joined with no capital at all: to a word that can stand alone, or to a piece of one
    ("concretetest.pdf", "report"),
    ("cubetests.pdf", "report"),
    ("doorspecs.pdf", "specification"),
    ("billofquantities.pdf", "bom"),
    ("specsheet.pdf", "specification"),
    ("IFCMODEL.pdf", "bim"),
    ("3DMODEL_012.pdf", "bim"),
    ("3DSPEC.pdf", "specification"),
    ("Towerbom.pdf", "bom"),
])
def test_a_file_is_sorted_by_whole_words_of_its_name(name, kind):
    assert asyncio.run(ConstructionContainer()._classify_document("/files/" + name)) == kind


#: How the kinds were read before: a word anywhere in the name.
_READ_BEFORE = [
    ("bim", [".ifc", ".bim", "model"]), ("schedule", [".xer", ".xml", "schedule", "primavera", "p6"]),
    ("contract", ["contract", "agreement", "terms", "conditions", "legal"]),
    ("specification", ["spec", "specification", "masterformat", "csi"]),
    ("bom", ["bom", "bill", "materials", "takeoff", "quantity"]),
    ("report", ["report", "inspection", "test", "certificate"]), ("image", [".jpg", ".png", ".jpeg", "photo", "site", "image"]),
    ("change_order", ["change order", "variation", "vo", "co", "claim"]), ("safety_audit", ["safety", "audit", "hazard"])]


@pytest.mark.parametrize("short_form", ["MEP", "HVAC", "STR", "ELEC", "NCR", "ITP", "3D", "BIM", "QC"])
def test_a_joined_name_keeps_the_kind_it_was_sorted_as(short_form):
    """A short form joined to any listed word, in small letters or capitals,
    with any ending: a revision, a version, another word."""
    names = {f"{short_form}{written}{end}.pdf": kind for kind, listed in _READ_BEFORE for w in listed
             if w.isalpha() and len(w) > 2 for written in (w, w.upper(), w.capitalize())
             for end in ("", "v2", "2", "R2", "RevB", "Issued", "BlockB", "_R2")}
    names |= {"TermSheet.pdf": "contract", "testplan.pdf": "report", "testlog.pdf": "report", "bomlist.pdf": "bom",
              "modelfile.pdf": "bim", "SPECR2.pdf": "specification", "Website.pdf": "image"}
    container = ConstructionContainer()
    kept, moved = 0, {}
    for name, kind in names.items():
        before = next((k for k, listed in _READ_BEFORE if any(w in name.lower() for w in listed)), "drawing")
        if before != kind:
            continue  # another kind's letters were read in it: "csi" in "HVACSite"
        kept += 1
        now = asyncio.run(container._classify_document(name))
        if now != kind:
            moved[name] = (kind, now)
    assert moved == {} and kept > 400


@pytest.mark.parametrize("name, kind", [("MEPspecR2.pdf", "b"), ("a spec of bills.pdf", "b"), ("spec bills.xls", "a"),
                                        ("VOlist", "c"), ("volume", None), ("VO 7", "c"), ("", None)])
def test_kind_by_name_reads_whole_words_first(name, kind):
    kinds = {"a": (".xls", "drawing"), "b": ("spec",), "c": ("vo", "bill")}
    assert word_match.kind_by_name(kinds, name) == kind
    assert word_match.kind_by_name({"x": ("spec",), "y": ("bill",)}, "inspection bill") == "y"


@pytest.mark.parametrize("name, kind", [("masterschedule.xlsx", "schedule"), ("MEPspecR2.xlsx", "specification"),
                                        ("Subcontract 4.docx", "contract"), ("Figures.xlsx", "schedule")])
def test_an_office_file_is_sorted_by_the_same_reading(tmp_path, name, kind):
    out = asyncio.run(ConstructionContainer()._process_office_document(str(tmp_path / name), name[-4:]))
    assert out["doc_type"] == kind


@pytest.mark.parametrize("brief, kind", [
    ("A two-storey villa", "building"),
    ("Railway sidings and a tunnel", "infrastructure"),
    ("An offshore wind farm of 12 turbines", "wind_farm"),
    ("A solar field of 40 hectares", "solar_plant"),
    ("Two data halls", "data_center"),
])
def test_a_brief_still_gives_a_type_where_no_model_states_one(brief, kind):
    assert ConstructionContainer._detect_project_type_from_brief(brief) == kind


def _staged(brief, params, read_by_model):
    """What the schedule workflow builds from a typed programme (no model call)."""
    session = ProjectSession.new("types", user_id="tester")
    context = {"message": brief, "params": params, "read_by_model": read_by_model}
    out = asyncio.run(predefined_reasoning.run_workflow("generate_wbs", context, session))
    return out, session.data.get("wbs") or {}


_PROGRAMME = "Piling 2031-03-02 to 2031-03-12\nRaft 2031-03-15 to 2031-03-29\nFrame 2031-04-01 to 2031-05-20"


@pytest.mark.parametrize("project, params, kind", [
    ("A 300-bed hospital, rooftop PV, 3 MW standby generators", {}, None),
    ("Office tower, 8 MW demand, wind turbulence study", {}, None),
    ("A 300-bed hospital, rooftop PV, 3 MW standby generators", {"project_type": "hospital"}, "hospital"),
    ("Office tower, 8 MW demand", {"project_type": "building"}, "building"),
])
def test_the_model_states_the_type_and_the_brief_is_not_read_for_it(project, params, kind):
    out, wbs = _staged(project + "\n" + _PROGRAMME, params, True)
    assert out["status"] != "error" and len(wbs["activities"]) == 3     # the schedule is still built
    assert wbs["project_type"] == kind and wbs["scaffold"]["project_type_inferred"] is False
    note = wbs["project_note"]
    assert note in out["answer"] and (f"as given: {kind}" in note if kind else "project_type" in note and "not given" in note)
    assert schedule_module._project_note(params.get("project_type")) == note
    # the older path, where nobody states it, still reads the brief and says it did
    _out, older = _staged(project + "\n" + _PROGRAMME, {}, False)
    assert older["project_type"] and older["scaffold"]["project_type_inferred"] is True
    assert "project_note" not in older
    assert "project_type" in driver_routes.card_inputs("generate_wbs")


@pytest.mark.parametrize("project, stated", [
    ("Office tower, 8 MW demand, wind turbulence study", "building"),
    ("School with new windows and a data hall", "school"),
])
@requires_construction_kit
def test_the_schedule_tool_takes_no_type_from_the_brief(project, stated):
    """The tool of the workflow's name, as the model calls it."""
    class _Asker:
        allowed_blocks = ["construction"]

    def call(**args):
        brief = project + "\n" + _PROGRAMME
        out = asyncio.run(handle_generate_wbs(tool_registry.ToolCall(
            agent=_Asker(), name="generate_wbs", args={"brief": brief, **args}, user_message=brief)))
        return out["result"]

    asked = call()
    assert asked["project_type"] is None and asked["scaffold"]["project_type_inferred"] is False
    assert "project_type" in asked["project_note"] and "not given" in asked["project_note"]
    told = call(project_type=stated)
    assert (told["project_type"], told["scaffold"]["project_type_inferred"]) == (stated, False)
    assert asked["activities_total"] == told["activities_total"] == 3


# ── L2-093, L2-062, L2-078: no project's own wording in a keyword list ──────


@pytest.mark.parametrize("brief", ["Access-gated works, stage 1", "Milestone 1 of the scheme", "Zone 4 enabling"])
def test_a_brief_type_is_read_from_kinds_of_work_only(brief):
    """Every phrase of the list is a kind of work: none holds a number (a
    milestone or station code is a project's own)."""
    function = ConstructionContainer._detect_project_type_from_brief
    assert function(brief) == "building"            # nothing in it names a kind of work


# ── L2-060: a DWG goes to take-off, which says it does not read one ─────────


@pytest.mark.parametrize("name", ["plan.dwg", "ROOF.DWG"])
def test_a_dwg_is_sent_where_it_is_answered(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"AC1032")
    r = _run(path)
    assert (r["status"], r["error"]) == ("error", DWG_NOT_SUPPORTED)


# ── L2-070, L2-071, L2-072, L2-065: document kinds by name and content ──────


@pytest.mark.parametrize("name, kind", [
    ("Progress report Mar 2025.pdf", "report"),       # the month, not the submittal form
    ("Weekly report 14 Mar 2031.pdf", "report"),
    ("Report 09-Mar-31.pdf", "report"),
    ("Daily report 2031-Mar-09.pdf", "report"),
    ("Report Mar 9, 2031.pdf", "report"),
    ("MAR-014 Tiles.pdf", "material_submittal"),      # the form, numbered
    ("MAR-2031-014 Tiles.pdf", "material_submittal"),
    ("AB-03-MAR-014.pdf", "material_submittal"),
    ("AMS-07 Sealant.pdf", "material_submittal"),
    ("SAF 11 Carpet.pdf", "material_submittal"),
    ("NCR Report.pdf", "ncr"),
    ("NCR Report 22.pdf", "ncr"),
    ("NCR-012 Report.pdf", "ncr"),
    ("Report NCR 12.pdf", "ncr"),
    ("Test report NCR-4.pdf", "ncr"),
    ("AB-07-NCR-031 Report.pdf", "ncr"),
    ("NCR reports register.pdf", "ncr"),
    # a report that mentions them states two kinds: the user is asked, or it is the report
    ("Monthly report NCR status.pdf", "unrecognised"),
    ("Progress report and NCR summary.pdf", "unrecognised"),
    ("Monthly NCR report.pdf", "unrecognised"),
    ("NCR closeout report.pdf", "unrecognised"),
    ("Monthly report - NCRs.pdf", "report"),
    ("Quarterly report with NCRs.pdf", "report"),
    ("NCRs.pdf", "ncr"),
    # the form's index beside another kind's word: the user is asked
    ("01_MAR_Paint specification.pdf", "unrecognised"),
    ("12 MAR Tiles contract item.pdf", "unrecognised"),
    ("07-MAR-Drawing details of doors.pdf", "unrecognised"),
    ("SITE REPORT 14 MAR 2025.pdf", "report"),
    ("2025_03_MAR_report.pdf", "report"),
    ("Site report 3rd Mar.pdf", "report"),
    ("NCR weekly report.pdf", "report"),              # a week's report about them
    ("Inspection report.pdf", "unrecognised"),
    ("Progress report Mar-25.pdf", "report"),
    ("Progress report Mar'31.pdf", "report"),
    ("Progress report Mar 25.pdf", "report"),
    ("Progress report Mar.pdf", "report"),
    ("MAR report.pdf", "unrecognised"),               # the form or the month: the user is asked
    ("01_MAR_Tiles.pdf", "material_submittal"),       # an index beside the form's short name
    ("12 MAR Tiles.pdf", "material_submittal"),
    ("MAR 2031 tiles.pdf", "material_submittal"),
    ("Site visit 14 Mar 2031.pdf", "unrecognised"),
    ("Contract drawing 01.pdf", "unrecognised"),      # two kinds share the top score: the user is asked
    ("Drawings 01-09.pdf", "drawing"),
    ("Specifications part 2.pdf", "specification"),
])
def test_a_name_gives_the_kind_it_states(name, kind):
    assert doc_types.classify(name)["name"] == kind


_BEFORE = {name: kind for kind, names in json.loads(
    (Path(__file__).parent / "fixtures" / "file_names_typed_before.json").read_text(encoding="utf-8")).items()
    for name in names}


@pytest.mark.parametrize("first", [True, False])
def test_every_name_typed_before_is_typed_the_same_on_upload(first):
    """``fixtures/file_names_typed_before.json`` holds what ``type_for`` gave
    for ordinary file names before plurals, months and the short names AMS and
    SAF were read. A name that had a type keeps it, but where that type came
    from the month of a whole date ("RFI 14 Mar 2025"). A name that had none
    ("document") may have one now."""
    names = sorted(_BEFORE)
    names = names[::2] if first else names[1::2]
    assert len(names) > 200
    changed = {n: (_BEFORE[n], doc_typing.type_for(n)) for n in names
               if _BEFORE[n] != "document" and doc_typing.type_for(n) != _BEFORE[n]}
    assert {n: c for n, c in changed.items()
            if not (c == ("material_submittal", "document") and re.search(r"14 Mar 2025|14 MAR 2025|Mar 14, 2025", n))} == {}
    for name, kind in (("BOQ details.pdf", "boq"), ("Specification sheets.pdf", "specification"),
                       ("Site photos report.pdf", "report"), ("AMS specification.pdf", "specification"),
                       ("SAF report.pdf", "report"), ("Drawings.pdf", "drawing"), ("AMS-07 Sealant.pdf", "material_submittal"),
                       ("MAR-01-2025 Tiles.pdf", "material_submittal")):
        assert doc_typing.type_for(name) == kind


@pytest.mark.parametrize("name, belongs", [
    ("NCR Report 22", True), ("NCR-012 Report", True), ("Report_NCR_12", True), ("Monthly report NCR status", False),
    ("Report on NCR", False)])
def test_a_wider_word_belongs_only_beside_the_narrower_one(name, belongs):
    assert doc_types._belongs_to(["ncr"], ["report", "weekly"], name) is belongs


@pytest.mark.parametrize("name, second, kind, score", [
    ("Drawing details", False, "drawing", 2), ("Drawing detail", False, "drawing", 4), ("Details", False, "drawing", 0),
    ("Details of sheets", True, "drawing", 2), ("AMS 4", False, "material_submittal", 0), ("AMS 4", True, "material_submittal", 2)])
def test_plurals_are_read_only_in_the_second_reading(name, second, kind, score):
    row = {r["type"]["name"]: r for r in doc_types._scored(name, "", "", second)}[kind]
    assert (row["name_score"], len(row["matched"])) == (score, score // 2)
    rows = doc_types._scored(name, ".dxf", "", second)
    drawing = {r["type"]["name"]: r for r in rows}["drawing"]
    assert (drawing["ext_score"], drawing["score"]) == (3, drawing["name_score"] + 3)
    assert doc_types._decided(rows, name)["name"] == "drawing"


@pytest.mark.parametrize("text, left", [
    ("log 14 mar 2031", "log  "),
    ("log 2031 mar 09", "log  "),
    ("log 2031 mar", "log 2031 mar"),                 # only part of a date
    ("log mar-014", "log mar-014"),
    ("log MAR-14-2031", "log MAR-14-2031"),             # form 14 of 2031
    ("mar-2031-014", "mar-2031-014"),
    ("market 2031", "market 2031"),
])
def test_without_dates_takes_out_dates_only(text, left):
    assert doc_types._without_dates(text) == left


@pytest.mark.parametrize("text, left", [
    ("log 2031 mar", "log  "), ("log Mar-31", "log  "), ("log 07-MAR", "log 07-MAR"), ("log 7 Mar", "log  "),
    ("log 2031_03_MAR", "log  "), ("log Mar", "log  "), ("log MAR", "log MAR"),
    ("log MAR 14, 2031", "log  "), ("log MAR-014", "log MAR-014"), ("log Mar-014", "log Mar-014")])
def test_without_dates_takes_out_parts_of_dates_when_asked(text, left):
    assert doc_types._without_dates(text, parts_too=True) == left


@pytest.mark.parametrize("name, content, kind", [
    ("NCR-012 Report.pdf", "weather, manpower and progress", "ncr"),
    ("MAR 2031 tiles.pdf", "in accordance with", "material_submittal"),
])
def test_content_does_not_outweigh_the_kind_a_name_states(name, content, kind):
    assert doc_types.classify(name, content)["name"] == kind
    scored = {r["type"]["name"]: r for r in doc_types._scored(name[:-4], ".pdf", content)}
    assert scored[kind]["name_score"] == 2


@pytest.mark.parametrize("keyword, text, found", [
    ("section ", "the intersection of two roads", False),
    ("section ", "see section 4", True),
    ("csi ", "the pepcsi label", False),
    ("milestone", "milestones", True),
    ("scale 1:", "scale 1:50", True),
    ("unit rate", "unit rated", False),
    (" ", "a  b", False),
])
def test_a_content_word_is_a_whole_word(keyword, text, found):
    assert doc_types._has_word(keyword, text, []) is found


@pytest.mark.parametrize("content, kind", [
    ("The intersection shall be lit.", "unrecognised"),       # one word of the kind, not two
    ("Section 4: the lamps shall be new.", "specification"),
])
def test_content_inside_a_longer_word_does_not_count(content, kind):
    assert doc_types.classify("annex_04.pdf", content)["name"] == kind


# ── L2-064, L2-076: the standing table ──────────────────────────────────────


@pytest.mark.parametrize("doc_type, role, kind", [
    ("contract", "contract", "contract_agreement"),
    ("contract", "design", "other"),            # nothing says it was signed
    ("material_submittal", "design", "contractor_submittal"),
    ("drawing", "contractor_submittal", "contractor_submittal"),
    ("drawing", "design", "contract_drawing"),
    ("boq", "tender", "priced_boq"),
])
def test_the_shipped_standing_table(monkeypatch, doc_type, role, kind):
    monkeypatch.delenv("DOC_STANDING", raising=False)
    monkeypatch.delenv("DOC_STANDING_FILE", raising=False)
    assert doc_standing.standing_for(doc_type, role) == kind
    # one standing order: the table's type-only entries follow STANDING_KINDS
    order = [k for k, _types, roles in doc_standing.standing_table() if not roles or k == "contract_agreement"]
    assert order == [k for k in doc_standing.STANDING_KINDS if k in order]


# ── L2-098: a contract clause is found by whole words ───────────────────────


@pytest.mark.parametrize("clause, text, found", [
    ("liquidated_damages", "The tenderer should state the total amount", False),
    ("liquidated_damages", "The building and its field office rate", False),
    ("liquidated_damages", "LD at the rate stated", True),
    ("liquidated_damages", "Delay damages of 2,000 per day", False),     # a comma ends the reach
    ("liquidated_damages", "Delay damages are due per day", True),
    ("payment_terms", "The company determines the colour", False),
    ("payment_terms", "Payments follow the milestones", True),
    ("termination", "The parties may amend the noticeboard", False),
    ("termination", "Terminated after a notice", True),
    ("retention", "Retention is released later", True),
    ("retention", "Retentions released on completion", True),
    ("retention", "Retainages are a percentage", True),
    ("payment_terms", "Underpayments follow the certificate", True),
    ("insurance", "Reinsurance shall be kept", True),
    ("insurance", "Indemnity cover shall be kept", True),
    ("force_majeure", "A delay event is excused", True),
    ("dispute_resolution", "Disputes shall go to the board", True),
    ("payment_terms", "The balance is payable on the milestone dates", True),
    ("payment_terms", "The prepayment schedule", True),
    ("payment_terms", "Terms of payment", True),                         # the other order
    ("payment_terms", "Payroll terms", False),
    ("dispute_resolution", "Disputed sums shall be paid", True),
    ("dispute_resolution", "A party disputing it must say so", True),
    ("dispute_resolution", "It shall be referred to arbitration", True),
    ("liquidated_damages", "The rate of delay damages", True),
    ("termination", "Notice at the end of the month", False),
    ("termination", "Notice of termination", True),
    ("retention", "Release of the retention", True),
    # near each other the other way round, but not joined
    ("termination", "The Contractor shall give notice prior to terminating cables at the switchgear", False),
    ("termination", "Notice for hot works shall be given before cable terminations are made", False),
    ("payment_terms", "The certificate shall be displayed where wages are paid", False),
    ("termination", "Notice of the end of the month", False),
])
def test_a_clause_is_found_by_whole_words(clause, text, found):
    assert bool(construction_documents._clause_matches(clause, text)) is found


#: How the clauses were read before, with the heads and tails that name each one.
_CLAUSES_BEFORE = {
    "payment_terms": (r"(?:payment|pay|invoice)[\s\w]{0,50}(?:term|schedule|milestone|certificate)",
                      "payment payments pay pays paying invoice invoices prepayment repayments underpayment",
                      "term terms schedule schedules scheduled milestone milestones certificate certificates"),
    "liquidated_damages": (r"(?:liquidated damages|ld|delay damages)[\s\w]{0,100}(?:rate|amount|per day)",
                           "liquidated_damages LD LDs delay_damages", "rate rates amount amounts per_day"),
    "retention": (r"(?:retention|retainage)[\s\w]{0,50}(?:percent|percentage|amount|release)",
                  "retention retentions retainage retainages",
                  "percent percentage percentages amount amounts release releases released"),
    "insurance": (r"(?:insurance|indemnif)[\s\w]{0,100}(?:required|shall|must|coverage)",
                  "insurance insurances indemnify indemnification reinsurance", "required shall must coverage coverages"),
    "termination": (r"(?:terminat|cancel|end)[\s\w]{0,100}(?:notice|for cause|convenience)",
                    "terminate termination terminations terminating cancel cancelled cancellation cancellations end ends ended",
                    "notice notices for_cause convenience"),
    "force_majeure": (r"(?:force majeure|unforeseen|beyond control|delay event)[\s\w]{0,100}(?:excus|reliev|not liable)",
                      "force_majeure unforeseen beyond_control delay_event delay_events",
                      "excuse excused relieve relieved relieving not_liable"),
    "dispute_resolution": (r"(?:dispute|arbitration|mediation|adjudication)[\s\w]{0,100}(?:shall|must|proceed)",
                           "dispute disputes disputed arbitration arbitrations mediation mediations adjudication adjudications",
                           "shall must proceed proceeds proceeding proceedings"),
}


@pytest.mark.parametrize("sentence", ["The {} and the works {} as stated", "{} {}", "ALL {} OF THE PARTIES {}"])
def test_a_clause_found_before_is_still_found(sentence):
    """Every head word of a clause, singular and plural, with every word that
    states it."""
    lost = []
    for clause, (before, heads, tails) in _CLAUSES_BEFORE.items():
        for head in heads.split():
            for tail in tails.split():
                text = sentence.format(head, tail).replace("_", " ")
                assert re.search(before, text, re.IGNORECASE)
                if not construction_documents._clause_matches(clause, text):
                    lost.append(text)
    assert lost == [] and set(_CLAUSES_BEFORE) == set(construction_documents._CLAUSE_PATTERNS)


@pytest.mark.parametrize("text, found", [
    ("The bidder should give the amount of fill.", []),
    ("LD accrue at the rate below. Invoices follow the schedule.", ["liquidated_damages", "payment_terms"]),
])
def test_a_contract_lists_the_clauses_it_states(tmp_path, text, found):
    doc = fitz.open()
    doc.new_page().insert_text((60, 80), text, fontsize=9)
    doc.save(str(tmp_path / "terms.pdf"))
    doc.close()
    r = asyncio.run(ConstructionContainer().process_contract({}, {"file_path": str(tmp_path / "terms.pdf")}))
    assert sorted(k for k, v in r["extracted_clauses"].items() if v["found"]) == sorted(found)
    assert r["total_clauses"] == 7


# ── L3-106: the drawing's cost estimate uses the rates given ────────────────


def _drawing_pdf(path: Path, *pages: str) -> str:
    doc = fitz.open()
    for text in pages:
        doc.new_page().insert_text((40, 60), text.split("\n"), fontsize=9)
    doc.save(str(path))
    doc.close()
    return str(path)


def _table_pdf(path: Path, *pages) -> str:
    """One page per list of rows, one cell of a row to a column."""
    doc = fitz.open()
    for rows in pages:
        page = doc.new_page()
        for y, row in enumerate(rows):
            for x, cell in enumerate(row):
                page.insert_text((40 + 160 * x, 60 + 16 * y), cell, fontsize=9)
    doc.save(str(path))
    doc.close()
    return str(path)


_RATES = {"concrete_usd_per_m3": 130, "steel_usd_per_kg": 1.1}


def _priced(path: str, rates=None, quantities=None) -> dict:
    return asyncio.run(ConstructionContainer().process_document(
        {}, {"file_path": path, "doc_type": "drawing", "rates": rates, "quantities": quantities}))


def _given(material, quantity, unit, read_from="page 1"):
    return {"material": material, "quantity": quantity, "unit": unit, "read_from": read_from}


@pytest.mark.parametrize("volume, steel_kg, concrete, steel", [(20, "1,500", 100.0, 1.2), (12.5, "800", 85.5, "0.9")])
def test_a_drawing_is_priced_on_the_quantities_and_rates_given(tmp_path, monkeypatch, volume, steel_kg, concrete, steel):
    kept: dict = {}

    class _Cache:
        async def execute(self, value, params):
            if params["action"] == "set":
                kept[params["key"]] = value
            return {"cached": params["key"] in kept, "value": kept.get(params["key"])}

    monkeypatch.setitem(BLOCK_REGISTRY, "cache_manager", _Cache)
    path = _drawing_pdf(tmp_path / "slab.pdf", f"SLAB CONCRETE {volume} m3\nREINFORCEMENT {steel_kg} kg")
    rates = {"concrete_usd_per_m3": concrete, "steel_usd_per_kg": steel}
    rows = [_given("concrete", volume, "m3", "page 1, line 1"), _given("steel", steel_kg, "kg", "page 1, line 2")]
    priced = _priced(path, rates, rows)
    # the m3 given x the concrete rate + the kg given x the steel rate
    total = round(volume * concrete + float(steel_kg.replace(",", "")) * float(steel), 2)
    assert priced["cost_estimate"]["total"] == total
    assert priced["cost_estimate"]["not_priced"] == []
    assert priced["cost_estimate"]["priced_from"] == rows
    # the same file with other quantities, or with none, is not answered from the priced result
    assert _priced(path, rates, rows[:1])["cost_estimate"]["total"] == round(volume * concrete, 2)
    bare = _priced(path)
    assert bare["cost_estimate"]["status"] == "error"
    assert "concrete_usd_per_m3" in bare["cost_estimate"]["error"]
    container = ConstructionContainer()
    advice = [" ".join(container._generate_doc_recommendations(d)) for d in (priced, bare)]
    assert ["cost estimate was derived" in a for a in advice] == [True, False]
    texts = [DataTransformer()._construction_to_text(d)["text"] for d in (priced, bare)]
    assert f"Estimated cost: {total}" in texts[0]
    assert "Estimated cost" not in texts[1] and "No cost estimate" in texts[1]


@pytest.mark.parametrize("text, written", [
    ("SLAB CONCRETE 36 m3", ["36 m3"]),                                     # even the plainest line is not picked
    ("GROUND FLOOR SLAB AREA 240 m2", []),
    ("ONE SET OF CUBES SHALL BE TAKEN PER 50 m3 OF CONCRETE", ["50 m3"]),
    ("MAX. CONCRETE POUR VOLUME 100 m3", ["100 m3"]),
    ("EXISTING CONCRETE SLAB 12 m3 TO BE DEMOLISHED", ["12 m3"]),
    ("STEEL MONORAIL SWL 5 t", ["5 t"]),
    ("CONCRETE PER PILE 3.2 m3, 40 PILES", ["3.2 m3"]),
    ("CONCRETE IN RAFT 1 250 m3", ["1 250 m3"]),
])
def test_no_quantity_is_picked_out_of_a_drawings_words(tmp_path, text, written):
    r = _priced(_drawing_pdf(tmp_path / "plan.pdf", text), _RATES)
    estimate = r["cost_estimate"]
    assert "total" not in estimate and estimate["needs_input"] == ["quantities"]
    assert "read_from" in estimate["error"]
    assert [c["written"] for c in estimate["candidates"]] == written
    assert [c["places"] for c in estimate["candidates"]] == [[{"page": 1, "line": text}]] * len(written)
    told = DataTransformer()._construction_to_text(r)["text"]
    assert "Estimated cost" not in told
    assert [w for w in written if f"Figure read, not priced: {w} (page 1: {text})" not in told] == []
    assert "cost estimate was derived" not in " ".join(ConstructionContainer()._generate_doc_recommendations(r))


@pytest.mark.parametrize("unit_first, numbers", [(True, [None, None]), (False, [36.0, 4200.0])])
def test_a_table_is_read_by_its_rows_in_either_column_order(tmp_path, unit_first, numbers):
    def row(name, unit, quantity):
        return [name, unit, quantity] if unit_first else [name, quantity, unit]

    path = _table_pdf(tmp_path / "table.pdf", [row("Description", "Unit", "Qty"), row("Concrete grade 40", "m3", "36"),
                                               row("Reinforcement grade 500", "kg", "4200")])
    read = _priced(path, _RATES)["cost_estimate"]["candidates"]
    assert [c.get("number") for c in read] == numbers
    assert [bool(c.get("more_than_one_way")) for c in read] == [unit_first] * 2
    assert [c["places"][0]["line"] for c in read] == [
        " | ".join(row("Concrete grade 40", "m3", "36")), " | ".join(row("Reinforcement grade 500", "kg", "4200"))]
    # 36 x 130 + 4200 x 1.1
    given = [_given("concrete", 36, "m3"), _given("steel", 4.2, "t")]
    assert _priced(path, _RATES, given)["cost_estimate"]["total"] == 9300.0


@pytest.mark.parametrize("quantities, rates, total, left_out", [
    # 36 x 130; no steel is given, so none is priced
    ([_given("concrete", 36, "m3")], {}, 4680.0, "steel"),
    # 36 x 130 + 36 x 100 x 1.1
    ([_given("concrete", 36, "m3")], {"rebar_kg_per_m3": 100}, 8640.0, None),
    # (40 + 6) x 130
    ([_given("concrete", 40, "m3"), _given("Concrete", "6", "m\u00b3")], {}, 5980.0, "steel"),
    # 4.2 t = 4200 kg x 1.1
    ([_given("steel", 4.2, "t")], {}, 4620.0, "concrete"),
    # 15 and 10 percent on 36 x 130
    ([_given("concrete", 36, "m3")], {"overhead_pct": 15}, 5382.0, "steel"),
    ([_given("concrete", 36, "m3")], {"overhead_percent": 10}, 5148.0, "steel"),
])
def test_only_what_is_given_is_priced(tmp_path, quantities, rates, total, left_out):
    r = _priced(_drawing_pdf(tmp_path / "plan.pdf", "WALL CONCRETE 999 m3"), {**_RATES, **rates}, quantities)
    estimate = r["cost_estimate"]
    assert estimate["total"] == total
    assert [n.split(":")[0] for n in estimate["not_priced"]] == ([left_out] if left_out else [])
    assert ("Not in that cost" in DataTransformer()._construction_to_text(r)["text"]) is bool(left_out)


@pytest.mark.parametrize("row, why", [
    (_given("soil", 4, "m3"), "material"),
    (_given("steel", 4, "m3"), "kg or t"),
    (_given("concrete", 4, "kg"), "given in m3"),
    (_given("concrete", "1 250", "m3"), "'1 250'"),
    (_given("concrete", "36,5", "m3"), "'36,5'"),
    (_given("concrete", 0, "m3"), "more than 0"),
    (_given("concrete", True, "m3"), "True"),
    (_given("concrete", 4, "m3", " "), "read_from"),
    ("36 m3", "material"),
])
def test_a_quantity_that_cannot_be_used_is_refused_by_its_row(tmp_path, row, why):
    got, reason = stated_quantities.quantities_given([_given("concrete", 5, "m3"), row])
    assert got == {} and "row 2" in reason and why in reason
    estimate = _priced(_drawing_pdf(tmp_path / "p.pdf", "SLAB 8 m3"), _RATES, [row])["cost_estimate"]
    assert "total" not in estimate and why in estimate["error"]
    assert [c["written"] for c in estimate["candidates"]] == ["8 m3"]


@pytest.mark.parametrize("params, needs, said", [
    ({}, ["quantities", "rates"], "steel_usd_per_kg"),
    ({"quantities": [_given("concrete", 5, "m3")]}, ["rates"], "concrete_usd_per_m3"),
    ({"rates": {"concrete_usd_per_m3": "x"}, "quantities": [_given("concrete", 5, "m3")]}, ["rates"], "not a number"),
])
def test_the_cost_names_the_inputs_it_needs(params, needs, said):
    estimate = ConstructionContainer()._drawing_cost(params, [])
    assert estimate["needs_input"] == needs and said in estimate["error"]
    assert stated_quantities.quantities_given(None) == ({}, "")
    assert stated_quantities.quantities_given({"a": 1})[0] == {}


@pytest.mark.parametrize("quantities, rates, said", [
    ({"concrete_volume_m3": 5.0}, {"steel_usd_per_kg": 1}, "Missing: concrete_usd_per_m3"),
    ({"steel_weight_kg": 70.0}, {"concrete_usd_per_m3": 90}, "Missing: steel_usd_per_kg"),
    ({"concrete_volume_m3": 5.0}, {"concrete_usd_per_m3": 90, "overhead_pct": 5, "overhead_percent": 6}, "differ"),
])
def test_estimate_costs_says_what_is_missing(quantities, rates, said):
    assert said in ConstructionContainer()._estimate_costs(quantities, rates)["error"]


@pytest.mark.parametrize("rates, total", [
    ({"concrete_usd_per_m3": 90, "steel_usd_per_kg": 0}, 450.0),       # 5 x 90 + 70 x 0
    ({"concrete_usd_per_m3": 0, "steel_usd_per_kg": 2}, 140.0),        # 5 x 0 + 70 x 2
])
def test_a_rate_of_zero_is_a_rate_given(rates, total):
    estimate = ConstructionContainer()._estimate_costs({"concrete_volume_m3": 5.0, "steel_weight_kg": 70.0}, rates)
    assert estimate["total"] == total
    assert estimate["rates_used"] == rates


@pytest.mark.parametrize("line, read", [
    ("SLAB 36 m3 AND 4.1 t REBAR", [("36 m3", 36.0), ("4.1 t", 4.1)]),
    ("CONCRETE 2 500 m3; REBAR 310 000 kg", [("2 500 m3", None), ("310 000 kg", None)]),
    ("CONCRETE 36,5 m3", [("36,5 m3", None)]),
    ("CONCRETE 1,250 m3", [("1,250 m3", 1250.0)]),
    ("10 to 12 m3", [("10 to 12 m3", None)]),
    ("40 x 3.2 m3", [("40 x 3.2 m3", None)]),
    ("BLINDING 1/2 m3", [("1/2 m3", None)]),
    ("GRADE C40 m3", [("C40 m3", None)]),
    ("V=12.5m3", [("12.5 m3", 12.5)]),
    ("CONCRETE (m3): 36", [("(m3): 36", None)]),            # the unit before its figure
    ("Slab type 2 | m3", [("2 | m3", None)]),               # the end of a description
    ("Slab type 2 | m3 | 36", [("2 | m3 | 36", None)]),
    ("Rebar | t | 4.2", [("t | 4.2", None)]),
    ("36 m3 4200 kg", [("36 m3", 36.0), ("4200 kg", 4200.0)]),
    ("36 m3 40 PILES", [("36 m3", 36.0)]),
    ("36 | kg | 4200", [("36 | kg | 4200", None)]),
    ("REBAR T 16", []),
    ("PUMP 40 m3/h; REBAR 120 kg/m3, 90 kg per m3", []),
    ("RAFT 36 m3 / WALL 7 m3", [("36 m3", 36.0), ("7 m3", 7.0)]),
    ("no figure m3", []),
    # joined to another figure, before or after it, in one cell or the next
    ("2 No. x 45 kg", [("45 kg", None)]), ("6 No 45 kg", [("45 kg", None)]), ("12 @ 45 kg", [("45 kg", None)]),
    ("40 PILES x 3.2 m3", [("3.2 m3", None)]), ("3.2 m3 x 40 PILES", [("3.2 m3", None)]),
    ("PILE CONCRETE 3.2 m3 PER PILE", [("3.2 m3", None)]), ("CONCRETE PER PILE: 3.2 m3", [("3.2 m3", None)]),
    ("3.2 m3/PILE", [("3.2 m3", None)]), ("3.2 m3 (40 No)", [("3.2 m3", None)]), ("Piles | 40 No | 3.2 m3", [("3.2 m3", None)]),
    ("12 | x | 45 kg", [("45 kg", None)]), ("45 kg @ 200", [("45 kg", None)]),
    ("DRAWING No 12 | 36 m3", [("36 m3", 36.0)]), ("BOX CULVERT 36 m3 AS PER SPEC", [("36 m3", 36.0)]),
    ("AS PER NOTE, RAFT 36 m3 X-SECTION", [("36 m3", 36.0)]),
    ("BOX 36 m3", [("36 m3", 36.0)]), ("SLAB 36 [m3]", [("36 (m3)", None)]), ("Slab | 36 | [m3]", [("36 m3", 36.0)]),
    ("Zone 1 (m3)", [("1 (m3)", None)]),
])
def test_a_figure_is_shown_whole_and_marked_when_it_can_be_read_two_ways(line, read):
    got = stated_quantities.figures_read([[line]])
    assert [(c["written"], c.get("number")) for c in got] == read
    assert [bool(c.get("more_than_one_way")) for c in got] == [n is None for _w, n in read]
    assert {c["places"][0]["line"] for c in got} <= {line}
    units = list(stated_quantities._UNIT.finditer(line))
    assert [stated_quantities._figure_beside(line, u)[:2] for u in units
            if stated_quantities._figure_beside(line, u)] == read
    assert {stated_quantities._unit_kind(u) for u in units} <= {"m3", "kg", "t"}


@pytest.mark.parametrize("lines, rows, unit", [
    (["Item | Volume (m3) | Steel (kg)", "Raft | 120 | 9600", "Walls | 45 | 5400"], 2, "m3, kg"),
    (["Volume in m3 | Item", "7.5 | Kerb", "31 | Ramp", "NOTES", "1. SEE S-2"], 2, "m3"),
    (["Item | t", "Frame | 14", "UPPER FLOORS", "Roof | 3"], 3, "t"),       # a line between the rows
    (["Zone 1 (m3) | Zone 2 (m3)", "Raft | 120 | 4"], 1, "m3"),             # a figure in the heading itself
    (["Volume (m3)", "120", "45"], 2, "m3"), (["Volume", "(m3)", "120", "45"], 2, "m3"),
    (["Item Volume (m3) Steel (kg)", "Raft 120 9600"], 1, "m3, kg"),        # a text with no cells
])
def test_a_table_with_its_unit_in_the_heading_is_one_entry_without_a_number(lines, rows, unit):
    (got,) = stated_quantities.figures_read([["SHEET TITLE", *lines], lines])
    at = next(i for i, line in enumerate(lines) if "m3" in line or "| t" in line)
    assert got["written"] == "\n".join(lines[:at + 1 + rows])
    assert got["more_than_one_way"] == "the unit stands in the heading" and "number" not in got
    assert got["unit"] == unit and got["places"] == [{"page": p, "line": lines[at]} for p in (1, 2)]
    assert stated_quantities._rows_under_heading(lines, at) == lines[:at + 1 + rows]


@pytest.mark.parametrize("lines, read", [
    (["Slab", "36", "m3", "Wall", "7", "m3"], [36.0, 7.0]),            # one cell to a line
    (["Slab", "m3", "36", "Wall", "m3", "7"], [None, None]),
    (["ALL VOLUMES IN m3", "", "NOTES"], []), (["GRID T", "3", "4"], []), (["WALL T=200", "3"], []),
    (["RAFT 36 m3 | Others (m3)", "Kerb | 7"], [None, 36.0]),           # the clear figure beside it is kept
])
def test_a_unit_that_has_its_figure_or_no_rows_is_no_heading(lines, read):
    assert [c.get("number") for c in stated_quantities.figures_read([lines])] == read
    assert stated_quantities._in_brackets("a (m3)", stated_quantities._UNIT.search("a (m3)"))
    assert not stated_quantities._in_brackets("a m3", stated_quantities._UNIT.search("a m3"))


@pytest.mark.parametrize("pages, written, places", [
    ([["PLAN: RAFT 36 m3"], ["SECTION: RAFT 36.0 m\u00b3"]], ["36 m3"], [[1, 2]]),
    ([["TOTAL 46 m3", "REBAR 46 kg"], ["TOTAL 46 m3"]], ["46 m3", "46 kg"], [[1, 2], [1]]),
])
def test_a_figure_on_two_sheets_is_listed_once_with_both_places(pages, written, places):
    got = stated_quantities.figures_read(pages)
    assert [c["written"] for c in got] == written
    assert [[p["page"] for p in c["places"]] for c in got] == places


@pytest.mark.parametrize("lines, at, joined", [
    (["SLAB", "36", "m3", "WALL"], 2, "SLAB | 36 | m3 | WALL"),
    (["WALL grade 40", "m3", "6"], 1, "WALL grade 40 | m3 | 6"),
    (["SLAB 36 m3", "WALL"], 0, "SLAB 36 m3"),
])
def test_a_unit_alone_on_its_line_is_read_with_its_neighbours(lines, at, joined):
    assert stated_quantities._with_neighbours(lines, at) == joined


@pytest.mark.parametrize("cells", [["Slab", "m3", "36"], ["Wall type 7", "4200", "kg", "note"]])
def test_page_lines_keeps_a_row_together_and_turned_text_apart(tmp_path, cells):
    doc = fitz.open(_table_pdf(tmp_path / "t.pdf", [["Heading"], cells]))
    doc[0].insert_text((300, 400), "TURNED 5 m3", fontsize=9, rotate=90)
    doc[0].insert_text((560, 76), "  ", fontsize=9)      # a blank is no part of the row
    assert stated_quantities.page_lines(doc[0]) == ["Heading", " | ".join(cells), "TURNED 5 m3"]


@pytest.mark.parametrize("text, number", [
    ("1,250.5", 1250.5), ("40", 40.0), ("130,50", None), ("1,10", None), ("1,23,4", None), ("x", None)])
def test_plain_number_never_reads_a_decimal_comma_as_thousands(text, number):
    assert stated_quantities.plain_number(text) == number


@pytest.mark.parametrize("rates, read, refused", [
    (None, {}, False),
    ({"a": "1,250.5", "b": 0}, {"a": 1250.5, "b": 0.0}, False),
    ({"a": 7, "b": None, "c": ""}, {"a": 7.0}, False),
    ({"a": "15%"}, {}, True),
    ({"a": "130,50"}, {}, True),
    ({"a": "1,10"}, {}, True),
    ({"a": -4}, {}, True),
    ({"a": True}, {}, True),
    ([3, 4], {}, True),
])
def test_rates_given_reads_or_refuses(rates, read, refused):
    got, reason = construction_documents._rates_given(rates)
    assert got == read
    assert bool(reason) is refused
    assert construction_documents._as_number("7") is None and construction_documents._as_number(7) == 7.0


# ── The whole result of a drawing holds only what the caller gave ───────────


def _all_figures(value) -> set:
    """Every number in a result, however deep."""
    if isinstance(value, dict):
        return set().union(set(), *map(_all_figures, value.values()))
    if isinstance(value, (list, tuple)):
        return set().union(set(), *map(_all_figures, value))
    return {float(value)} if isinstance(value, (int, float)) and not isinstance(value, bool) else set()


_NOTES = [("MAX. CONCRETE POUR VOLUME 100 m3", 40), ("CONCRETE IN RAFT 1 250 m3", 7.5),
          ("GROUND FLOOR SLAB AREA 1 240 m2\n12 STEEL DOORS", 11), ("PLAN: RAFT CONCRETE 36 m3", 3)]


@pytest.mark.parametrize("text, given_m3", _NOTES)
def test_no_part_of_a_drawings_result_holds_a_quantity_nobody_gave(tmp_path, text, given_m3):
    path = _drawing_pdf(tmp_path / "s.pdf", text, "SECTION\n" + text)
    r = _priced(path)
    assert r["quantities"] == {} and r["carbon_estimate"]["needs_input"] == ["quantities"]
    assert r["cost_estimate"]["needs_input"] == ["quantities", "rates"]
    told = DataTransformer()._construction_to_text(r)["text"]
    assert "Quantities:" not in told and "No carbon estimate" in told and "Embodied carbon" not in told
    # the measurements list is what was read; a group of thousands is not cut in two
    assert {m["value"] for m in r["measurements"]} & {240.0, 250.0} == set()
    # nor do the next steps price those readings
    container = ConstructionContainer()
    for step in (container.estimate_costs, container.extract_quantities):
        out = asyncio.run(step(r, {}))
        assert out["status"] == "error" and not out.get("quantities") and not out.get("line_items")
    # given: 250 kg CO2 to a m3 of concrete; no steel is given, so none is counted
    r = _priced(path, None, [_given("concrete", given_m3, "m3")])
    assert r["quantities"] == {"concrete_volume_m3": given_m3}
    assert r["carbon_estimate"]["total_embodied_carbon_kg"] == given_m3 * 250
    assert r["carbon_estimate"]["steel_co2_kg"] is None and r["carbon_estimate"]["not_counted"][0].startswith("steel")
    assert "Not in that carbon: steel" in DataTransformer()._construction_to_text(r)["text"]


def _piped(tmp_path, text, from_file, **params):
    """A drawing through the pipeline, and its panels by kind."""
    source = ({"file_path": _drawing_pdf(tmp_path / "s.pdf", text)} if from_file
              else {"extracted_text": "DRAWING S-1\n" + text})
    r = asyncio.run(ConstructionContainer().auto_pipeline(source, params))
    return r, {p["type"]: p for p in r["panels"]}


@pytest.mark.parametrize("from_file", [True, False])
@pytest.mark.parametrize("text", [text for text, _ in _NOTES])
def test_auto_pipeline_prices_nothing_it_read_off_a_drawing(tmp_path, text, from_file):
    r, panels = _piped(tmp_path, text, from_file)
    assert r["doc_type"] == "drawing" and "quantities" not in panels and "procurement" not in panels
    cost = panels["cost_estimate"]
    assert cost["data"] == {} and cost["line_items"] == [] and "read_from" in cost["error_message"]
    assert cost["needs_input"] == r["needs_input"] == ["quantities", "rates"]
    assert r["candidates"] == r["raw_doc_result"]["cost_estimate"]["candidates"]
    assert bool(r["candidates"]) is ("m3" in text)
    assert "cost" not in r["domain_status"]          # an input not given yet is no fault of the project's cost
    assert "No cost estimate" in r["chat_context"] and "Total cost" not in r["chat_context"]
    assert _all_figures(r["raw_doc_result"]["quantities"]) == set()


@pytest.mark.parametrize("from_file", [True, False])
@pytest.mark.parametrize("text, given_m3", _NOTES)
@requires_construction_kit
def test_auto_pipeline_prices_a_drawing_on_the_given_quantities_only(tmp_path, text, given_m3, from_file):
    def run(**params):
        return _piped(tmp_path, text, from_file, **params)

    # given_m3 x 130, at the rates given
    rows = [_given("concrete", given_m3, "m3")]
    r, panels = run(quantities=rows, rates=_RATES)
    assert panels["cost_estimate"]["data"]["total_estimate"] == given_m3 * 130
    assert panels["quantities"]["data"] == {"concrete_volume_m3": given_m3}
    assert [row["item"] for row in panels["cost_estimate"]["line_items"]] == ["concrete"]
    # with no rates given the platform's own rates price the same quantity, and nothing else
    r, panels = run(quantities=rows)
    assert [(row["item"], row["quantity"]) for row in panels["cost_estimate"]["line_items"]] == [("concrete_volume_m3", given_m3)]
    # a rate that cannot be used is refused, not replaced
    r, panels = run(quantities=rows, rates={"concrete_usd_per_m3": "x"})
    assert panels["cost_estimate"]["error"] is True and "not a number" in panels["cost_estimate"]["error_message"]


@pytest.mark.parametrize("text, cut", [("1 250", True), ("2\u00a0750", True), ("ROOM 101 45", False), ("250", False), ("S-1 250", False),
                                       ("12 250 000", True)])
def test_the_end_of_a_longer_figure_is_not_a_figure(text, cut):
    match = re.search(r"\b(\d+) m3", text + " m3")
    read = construction_documents._figure_as_it_stands(text + " m3", match, None)
    assert (read["value"] is None) is cut and ("note" in read) is cut
    assert read["raw"] == (text + " m3" if cut else match.group(0))


@pytest.mark.parametrize("text, values, raws", [
    ("LEVEL 3 450 m2 LEVEL 4 420 m2", [None, None], ["3 450 m2", "4 420 m2"]), ("FLOOR AREA 1,250 m2", [None], ["1,250 m2"]),
    ("FLOOR AREA 1,250 m2 RAFT 96.5 m3", [1250.0, 96.5], ["1,250 m2", "96.5 m3"]), ("FLOOR AREA 2,480 m2 RAFT 36,5 m3", [2.48, 36.5], ["2,480 m2", "36,5 m3"]),
    ("GRID 4 350 m3 CONCRETE", [None], ["4 350 m3"]), ("RAFT 96 m3", [96.0], ["96 m3"]),
    ("RAFT 36,5 m3", [36.5], ["36,5 m3"])])
def test_an_area_or_volume_that_reads_two_ways_is_listed_with_no_value(text, values, raws):
    read = [m for m in ConstructionContainer()._extract_measurements_advanced(text, {}) if m["type"] in ("dimension", "volume")]
    assert ([m["value"] for m in read], [m["raw"] for m in read]) == (values, raws)


@pytest.mark.parametrize("name, kind", [
    ("Non-conformance sketch 4.dwg", "drawing"), ("Programme schedule.dwg", "drawing"), ("Contract agreement plan.dwg", "drawing"),
    ("Non-conformance zones.ifc", "bim"), ("Inspection and test plan points.ifc", "bim")])
def test_a_drawing_or_model_file_stays_one_when_its_name_holds_another_kind(name, kind):
    from app.core import doc_typing
    assert doc_typing.type_for(name) == kind


@pytest.mark.parametrize("m3, slab", [(36.0, 240), (12.5, 90)])
def test_quantities_given_with_a_drawing_are_handed_on(m3, slab):
    given = {"quantities": {"concrete_volume_m3": m3},
             "measurements": [{"type": "volume", "value": slab, "unit": "m3", "raw": f"{slab} m3"}]}
    out = asyncio.run(ConstructionContainer().extract_quantities(given, {}))
    assert (out["status"], out["quantities"]) == ("success", {"concrete_volume_m3": m3})
    del given["quantities"]
    assert asyncio.run(ConstructionContainer().extract_quantities(given, {}))["status"] == "error"


@pytest.mark.parametrize("rows, kept", [([{"value": 4, "raw": "4 m3"}, {"value": 5}], [5]), ([{"value": 6, "raw": "6 m2"}], [])])
def test_measurements_read_from_words_are_set_apart(rows, kept):
    used, left_out = stated_quantities.not_from_words(rows)
    assert [m["value"] for m in used] == kept and left_out == {"read_but_not_used": rows[:1]}
    assert stated_quantities.not_from_words(rows[1:]) == (rows[1:], {})
    mixed = {"measurements": [*rows, {"type": "volume", "value": 9}]}        # 9 m3 is the caller's own
    container = ConstructionContainer()
    got = asyncio.run(container.extract_quantities(mixed, {}))
    assert got["quantities"]["concrete_volume_m3"] == 9 and got["read_but_not_used"] == rows[:1]
    # with nothing given at all, each says so in its own words
    assert "No measurements found" in asyncio.run(container.extract_quantities({}, {}))["error"]
    assert "file_path or extracted_text" in asyncio.run(container.auto_pipeline({}, {}))["error"]


@pytest.mark.parametrize("rows, kept", [([{"value": 4, "raw": "4 m3"}, {"value": 5}], [5]), ([{"value": 6, "raw": "6 m2"}], [])])
@requires_construction_kit
def test_an_estimate_leaves_out_measurements_read_from_words(rows, kept):
    mixed = {"measurements": [*rows, {"type": "volume", "value": 9}]}        # 9 m3 is the caller's own
    priced = asyncio.run(ConstructionContainer().estimate_costs(mixed, {}))
    assert priced["read_but_not_used"] == rows[:1] and priced["line_items"][0]["quantity"] == 9


@pytest.mark.parametrize("params, quantities, needs", [
    ({"quantities": [_given("steel", 2, "t")]}, {"steel_weight_kg": 2000.0}, ["rates"]),
    ({"quantities": [_given("steel", 2, "m3")]}, {}, ["quantities", "rates"]),
])
def test_drawing_quantities_are_the_given_ones(params, quantities, needs):
    got = ConstructionContainer()._drawing_quantities(params, [])
    assert got["quantities"] == quantities and got["cost_estimate"]["needs_input"] == needs
    # 2.3 kg CO2 to a kg of steel
    assert got["carbon_estimate"].get("total_embodied_carbon_kg") == (4600.0 if quantities else None)


@pytest.mark.parametrize("cost, said", [({"total": 12.5, "not_priced": ["steel: x"]}, ["Estimated cost: 12.5", "Not in that cost: steel: x"]),
                                        ({"error": "why"}, ["No cost estimate: why"])])
def test_cost_words(cost, said):
    assert cost_words(cost) == said


# ── L2-087, L2-104: a failed inspection assumes no prolongation ─────────────


@pytest.mark.parametrize("domain, trigger", [
    (Domain.QUALITY, TriggerCondition.FAILED),
    (Domain.PROCUREMENT, TriggerCondition.DELAYED),
    (Domain.SCHEDULE, TriggerCondition.DELAYED),
])
def test_no_rule_assumes_prolongation_or_a_claim(domain, trigger):
    _affected, actions = DependencyGraph().trigger_analysis(domain, trigger)
    assert SuggestedAction.UPDATE_SCHEDULE in actions
    assert SuggestedAction.CALCULATE_PROLONGATION_COST not in actions
    assert SuggestedAction.CREATE_CLAIM not in actions


@pytest.mark.parametrize("rule_id", ["R001", "R002", "R004"])
def test_a_delay_rule_says_not_to_assume_a_claim(rule_id):
    rule = {r.rule_id: r for r in DEFAULT_RULES}[rule_id]
    assert "do not assume" in rule.description


# ── L2-103, L3-072: the project score ───────────────────────────────────────


@pytest.mark.parametrize("statuses, score, status", [
    # five at 100 and one at 40: 540 / 6 = 90, and a critical domain keeps it from healthy
    (["healthy"] * 5 + ["critical"], 90.0, "warning"),
    # 100, 100, 100 and 35 (incident): 335 / 4 = 83.75, shown as 83.8
    (["healthy"] * 3 + ["incident"], 83.8, "warning"),
    (["healthy"] * 5 + ["warning"], 95.0, "healthy"),     # 570 / 6; nothing critical
    (["complete", "in_progress"], 90.0, "healthy"),
    (["critical", "failed"], 40.0, "critical"),
])
def test_a_critical_domain_is_not_averaged_away(statuses, score, status):
    given = {d: {"status": s} for d, s in zip(Domain, statuses)}
    health = ProjectHealthAggregator().aggregate(given)
    assert (health["overall_score"], health["overall_status"]) == (score, status)


@pytest.mark.parametrize("score, band", [(80, "healthy"), (79.9, "warning"), (60, "warning"), (59.9, "critical")])
def test_score_band(score, band):
    assert _score_band(score) == band


# ── L2-068, L3-071: an empty panel says nothing about its domain ────────────


@pytest.mark.parametrize("panels, statuses, score", [
    # cost and schedule are empty: only the document panel speaks, 100 (the average with two 85s was 90)
    ([{"type": "document_info", "data": {"file": "a.pdf"}}, {"type": "cost_estimate", "data": {}},
      {"type": "schedule", "data": None}], {"document": "healthy"}, 100.0),
    # one panel failed, one is empty: 40 alone (with an 85 it was 62.5, a warning)
    ([{"type": "cost_estimate", "error": "no rates"}, {"type": "procurement", "data": {"procurement_list": []}}],
     {"cost": "failed"}, 40.0),
])
def test_an_empty_panel_leaves_its_domain_out(panels, statuses, score):
    status = panels_to_domain_status(panels)
    assert {k: v["status"] for k, v in status.items()} == statuses
    assert sum(v["count"] for v in status.values()) == 1
    health = asyncio.run(ProjectDashboardBlock().process({"action": "health_check", "domain_status": status}))
    assert health["overall_score"] == score


@pytest.mark.parametrize("panels, status, high_risk", [
    ([{"type": "risks", "data": [{"a": 1}, {"a": 2}]}], "healthy", 0),
    ([{"type": "risks", "data": [{"a": 1}, {"a": 2}, {"a": 3}]}], "warning", 3),
    ([{"type": "risks", "data": [{"a": 1}] * 7, "error": "page 4 not read"}], "warning", 0),
    ([], None, None),
])
def test_a_risk_panel_keeps_its_reading(panels, status, high_risk):
    entry = panels_to_domain_status(panels).get("risk")
    assert (entry and entry["status"]) == status
    assert (entry and entry["high_risk"]) == high_risk


# ── L2-067, L2-066: one table of tools, one table of what a step runs ───────


# The cost tools hold the bill block, which is the kit's own.
@pytest.mark.parametrize("domain", [pytest.param(d, marks=construction_kit_markers) if d == "cost" else d
                                    for d in cross_domain_reasoner._DOMAIN_TOOLS])
def test_every_suggested_tool_is_one_the_platform_runs(domain):
    actions = asyncio.run(ConstructionContainer().route("__list__", None, {}))["known_actions"]
    runs = set(actions) | set(BLOCK_REGISTRY) | {"search_project_documents"}
    tools = cross_domain_reasoner._DOMAIN_TOOLS[domain]
    assert tools and [t for t in tools if t not in runs] == []


@pytest.mark.parametrize("message, after, tool", [
    ("Why is the cost overrun so high", "progress_tracker", "cost_estimate"),
    ("Show the risk register entries that are open", "parse_primavera_schedule", "risk_register_auto_populate"),
])
def test_both_readers_suggest_from_the_one_table(message, after, tool):
    reasoner = cross_domain_reasoner.CrossDomainReasoner()
    assert tool in reasoner.analyze_turn(message)["suggested_tools"]
    assert tool in reasoner.intent_detector.suggest_follow_up_tools(after, message)
    assert reasoner.intent_detector.suggest_follow_up_tools("no_such_tool", message) == []


@pytest.mark.parametrize("step", [workflow_templates.STEP_COST_VARIANCE, workflow_templates.STEP_COST_LOAD])
def test_what_a_step_runs_is_written_in_one_place(step):
    source = Path(workflow_templates.__file__).read_text(encoding="utf-8")
    line = next(ln for ln in source.splitlines() if ln.startswith("STEP_") and f'"{step}"' in ln)
    assert "#" not in line                       # no second, differing tool name beside the step
    assert STEP_TO_TARGET[step][1] in ("evm_calculate", "estimate_costs")


# ── L2-073: the claim workflow is matched as the older engine matched it ─────


@pytest.mark.parametrize("message", [
    "can you get the prolongation claim ready", "Prolongation claim needed for the crane delay",
    "start the claim for 21 days delay", "turn this delay into a claim"])
def test_a_claim_request_keeps_its_workflow_match(message):
    assert cross_domain_reasoner.TemplateMatcher().best_match(message) == "delay_to_claim"


# ── L2-077: a project with no type is given none ────────────────────────────


@pytest.mark.parametrize("params, words", [
    ({}, "Set up a new project:"),
    ({"project_type": None}, "Set up a new project:"),
    ({"project_type": "hospital"}, "Set up a new hospital project:"),
])
def test_a_new_project_takes_only_the_type_it_is_given(params, words):
    plan = workflow_templates.WorkflowTemplateLibrary().get("new_project_setup").build_plan(params)
    assert plan.understanding.startswith(words)
    assert workflow_templates._build_new_project_setup(params).understanding == plan.understanding
    assert "data" not in " ".join(s.description for s in plan.steps).lower()
    assert ScheduleScope().project_type is None


# ── L2-088: no threshold that nothing applies ───────────────────────────────


@pytest.mark.parametrize("setting", ["variance_threshold_days", "risk_score_threshold"])
def test_the_dashboard_offers_no_setting_it_does_not_apply(setting):
    assert setting not in ProjectDashboardBlock().config


# ── L2-089: the two unread files say so ─────────────────────────────────────


@pytest.mark.parametrize("name", ["cloud", "edge"])
def test_an_unread_configuration_file_says_it_is_not_read(name):
    root = Path(__file__).resolve().parents[1]
    assert (root / "config" / f"{name}.yaml").read_text(encoding="utf-8").startswith("# Not read by any code")
    readers = [p for p in (root / "app").rglob("*.py") if f"{name}.yaml" in p.read_text(encoding="utf-8")]
    assert readers == []


# ── L2-090, L2-091, L2-106: the document engine ─────────────────────────────

_ENGINE = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "app/document_engine/config.yaml").read_text(encoding="utf-8")
)["document_engine"]


@pytest.mark.parametrize("text, leads", [
    ("The chiller shall be quiet.", {}),                                      # none stated: none given
    ("The transformer delivery is 95 days.", {"Transformer": 95}),
    ("The generator lead time is 6 weeks.", {"Generator": 42}),               # 6 x 7 days
])
def test_a_lead_time_is_read_from_the_document_only(text, leads):
    specs = DocumentReasoner(_ENGINE)._extract_equipment_specs(text)
    assert {s["equipment"]: s["lead_time_days"] for s in specs} == leads
    assert [k for k, v in _ENGINE["ontology"].items() if "lead_time" in v] == []


@pytest.mark.parametrize("days", [30, 55])
def test_a_deployment_may_state_a_lead_time_of_its_own(days):
    own = {**_ENGINE, "ontology": {"crane": {"type": "equipment", "lead_time": days}}}
    assert DocumentReasoner(own)._extract_equipment_specs("Nothing here.") == [
        {"equipment": "Crane", "lead_time_days": days, "source": "ontology_default"}]


@pytest.mark.parametrize("text, category, heading", [
    ("Doors shall have badge readers.", "security", "Design & Engineering"),
    ("CCTV shall cover the gate.", "security", "Design & Engineering"),
    ("The site shall be left tidy with its fences.", "general", "Design & Engineering"),   # "it" inside "site", "with"
    ("IT rooms shall be locked.", "it", "IT Infrastructure"),
    ("A load of 40kW shall be allowed.", "electrical", "MEP Systems"),
    ("The drawings shall be updated.", "general", "Design & Engineering"),                 # "date" inside "updated"
    ("Electrically operated dampers", "electrical", "MEP Systems"),
    ("Dampers fixed mechanically", "mechanical", "MEP Systems"),
    ("Electricity meters shall be sealed", "electrical", "MEP Systems"),
    ("A networked panel shall be provided", "it", "IT Infrastructure"),
    ("The works shall be scheduled weekly", "schedule", "Project Management"),
    ("Networking equipment shall be provided", "it", "IT Infrastructure"),
])
def test_a_requirement_goes_under_a_heading_that_holds_it(text, category, heading):
    reasoner = DocumentReasoner(_ENGINE)
    assert reasoner._categorize_requirement(text) == category
    assert _ENGINE["wbs_dictionary"][reasoner._wbs_code_for_category(category)] == heading
    assert not [n for n in _ENGINE["wbs_dictionary"].values() if any(ch.isdigit() for ch in n)]


@pytest.mark.parametrize("limit, tight", [("5", True), ("4.5", True), ("5.5", False)])
def test_a_tight_limit_is_five_percent_or_less(limit, tight):
    risks = DocumentReasoner(_ENGINE)._identify_risks("", [{"operator": "<", "value": limit, "unit": "%"}], [])
    assert bool([r for r in risks if r["type"] == "tight_constraint"]) is tight


# ── L2-105: the reliability score by its stated weights ─────────────────────


@pytest.mark.parametrize("errors, uptime, latency, score", [
    # half the calls failed, always up, 200 ms: 0.5 x 50 + 80 x 0.3 + 1 x 20 = 69
    ([1, 0], [1, 1], [200, 200], 69.0),
    # no error, up one time in four, 1000 ms: 50 + 0 + 0.25 x 20 = 55
    ([0, 0, 0, 0], [1, 0, 0, 0], [1000], 55.0),
])
def test_reliability_is_weighed_as_stated(errors, uptime, latency, score):
    monitor = MonitoringBlock(None, {})
    provider = next(iter(monitor.providers))
    monitor.error_history[provider].extend(errors)
    monitor.uptime_history[provider].extend(uptime)
    monitor.latency_history[provider].extend(latency)
    asyncio.run(monitor._calculate_reliability(provider))
    assert monitor.reliability_scores[provider] == score


# ── L3-035: the review period, its number read whole or not at all ───────────


@pytest.mark.parametrize("words, days", [
    ("9", 9), ("fourteen", 14), ("twenty", 20), ("twenty five", 25), ("Thirty-five", 35), ("forty  five", 45),
    ("one hundred and five", 105), ("two hundred", 200), ("a hundred", 100), ("one hundred twenty one", 121),
    ("five twenty", None), ("twenty eleven", None), ("reviewers five", None), ("ten hundred", None), ("hundred", None)])
def test_a_number_in_words_is_read_whole_or_not_at_all(words, days):
    assert construction_knowledge._whole_number(words) == days


@pytest.mark.parametrize("tail, period", [
    ("at least twenty five days before the design review.", (25, "calendar")),
    ("at least thirty-five working days before the review.", (35, "working")),
    ("a minimum of one hundred and five days prior to the review.", (105, "calendar")),
    ("at least 9 days before the workshop.", (9, "calendar")),
    ("no less than 12 business days ahead of the review.", (12, "business")),
    # whatever the event is called
    ("at least 10 working days before the PDR.", (10, "working")),
    ("at least 14 days before the 30% design stage.", (14, "calendar")),
    ("at least 10 days before it is reviewed.", (10, "calendar")),
    ("for review at least 14 days before the scheduled date.", (14, "calendar")),
    ("in one copy two days early and at least 8 days before the review.", (8, "calendar")),
    # not read: another wording, or a number that is not read whole
    ("at least five twenty days before the review.", None),
    ("at least five hundred thousand days before the review.", None),
    ("not later than 28 days before the dispute review meeting.", None),
    ("within 8 days before the review.", None),
])
def test_the_review_period_is_read_after_at_least(tail, period):
    sentence = "The design package shall be issued " + tail
    assert construction_knowledge.design_review_rule_from_text(sentence)["review_period"] == period
    assert construction_knowledge._review_period_from_text(sentence) == period


@pytest.mark.parametrize("sent, meets", [("2031-03-01", True), ("2031-03-04", False)])
def test_the_timeline_check_uses_the_period_read(sent, meets):
    # to 11 March: 10 days from the 1st, 7 from the 4th; the procedure asks 9
    ok, _why = construction_knowledge.check_review_timeline(
        sent, "2031-03-11", "Design packages are distributed at least nine days before the workshop.")
    assert ok is meets


# ── L3-044: one list of document numbers ────────────────────────────────────


@pytest.mark.parametrize("kind, sequence, year, number", [
    ("WP", 7, None, "WP-0007"),
    ("wp", 118, None, "WP-0118"),
    ("NCR", 4, 2031, "NCR-2031-004"),
    ("NCR", 4, None, "NCR-004"),
    ("RFM", 21, None, "RFM-021"),
    ("{X}", 3, None, "{X}-0003"),
])
def test_a_document_number_comes_from_the_catalogue_list(kind, sequence, year, number):
    assert construction_knowledge.generate_doc_number(kind, sequence, year) == number
    assert (kind.upper() in construction_knowledge._load_db()["document_numbering"]) is (kind != "{X}")


@pytest.mark.parametrize("template, number", [("WP-{:02d}", "WP-05"), ("WP/{:05d}", "WP/00005")])
def test_the_catalogue_list_is_the_only_one(monkeypatch, template, number):
    monkeypatch.setattr(construction_knowledge, "_procedures_db", {"document_numbering": {"WP": template}})
    assert construction_knowledge.generate_doc_number("WP", 5) == number


# ── L2-095: a file over the cap is refused until the cap is raised ──────────


@pytest.mark.parametrize("megabytes", [300, 512])
def test_the_document_cap_is_raised_by_its_setting(monkeypatch, megabytes):
    monkeypatch.delenv("MAX_DOC_UPLOAD_SIZE", raising=False)
    assert upload_limits.max_document_bytes() == 50 * 1024 * 1024
    monkeypatch.setenv("MAX_DOC_UPLOAD_SIZE", str(megabytes * 1024 * 1024))
    assert upload_limits.max_document_bytes() == megabytes * 1024 * 1024


# ── L3-105: the model's drawing tool keeps the two kinds of length apart ────


@pytest.mark.parametrize("plain, dimensioned, total_m", [([4], [7.5], 11.5), ([2, 3], [6, 1.25], 12.25)])
def test_the_drawing_tool_lists_stated_dimensions_apart(tmp_path, monkeypatch, plain, dimensioned, total_m):
    path = _dxf(tmp_path / "plan.dxf", M, lines=plain, dimensioned=dimensioned)

    async def _read(*_args):
        return {"out": await DrawingQTOBlock().process({"file_path": str(path)}, {}), "page": 1, "doc": {}}

    monkeypatch.setattr(project_files, "_read", _read)
    result = asyncio.run(project_files.handle_drawing_measures_read(None))["result"]
    assert [d["length_m"] for d in result["dimensions_stated"]] == dimensioned
    assert round(sum(line["length_m"] for line in result["lines"]), 3) == total_m
    assert result["reading"]["total_length_m"] == total_m


# ── L3-106: the advice names the confidence the document was read with ──────


@pytest.mark.parametrize("overall, shown", [(0.42, "42%"), (0.65, "65%"), (0.7, None), (0.9, None)])
def test_the_advice_states_a_low_confidence(overall, shown):
    recs = ConstructionContainer()._generate_doc_recommendations(
        {"doc_type": "contract", "confidence": {"overall": overall, "caveats": ["page 3 unread"]}})
    said = [r for r in recs if "Extraction confidence" in r]
    assert [f"{shown} (page 3 unread)" in r for r in said] == ([True] if shown else [])


# ── L3-106, L2-096, L2-098: the ways into the document readers ──────────────


@pytest.mark.parametrize("sheet, scale_text", [("GA PLAN", "SCALE 1:50"), ("SECTION", "SCALE 1:200")])
def test_a_drawing_given_by_address_is_read_with_its_title_block(tmp_path, monkeypatch, sheet, scale_text):
    pdf = fitz.open()
    pdf.new_page(width=1000, height=600).insert_text((100, 100), f"{sheet}\n{scale_text}")
    path = tmp_path / "sheet.pdf"
    pdf.save(str(path))
    pdf.close()
    container = ConstructionContainer()

    async def _fetched(_url):
        return str(path)

    monkeypatch.setattr(container, "_download_file", _fetched)
    monkeypatch.setattr(container, "_extract_title_block", lambda first: {"read": sheet in first["raw_text"]})
    out = asyncio.run(container.process_document({"url": "https://files.test/s.pdf"}, {"doc_type": "drawing"}))
    direct = asyncio.run(container._process_drawing(str(path), {}))
    assert out["title_block"] == direct["title_block"] == {"read": True}
    assert scale_text.split(":")[1] in str(out["scale"])


@pytest.mark.parametrize("params", [{}, {"contract_type": "works"}])
def test_a_contract_read_needs_its_file(params):
    assert asyncio.run(ConstructionContainer().process_contract({}, params)) == {
        "status": "error", "error": "No contract file provided"}


@pytest.mark.parametrize("risk", ["Late access", "Long delivery"])
def test_an_office_file_carries_what_the_document_engine_read(tmp_path, monkeypatch, risk):
    class _Engine:
        async def execute(self, _input, _params):
            return {"risks": [{"description": risk}], "requirements": [{"text": risk}]}

    monkeypatch.setitem(BLOCK_REGISTRY, "document_engine", _Engine)
    out = asyncio.run(ConstructionContainer()._process_office_document(str(tmp_path / "note.docx"), "docx", "text"))
    assert [r["description"] for r in out["risks"]] == [risk]
    assert out["specifications"] == [{"text": risk}]


@pytest.mark.parametrize("total", [1200, 88.5])
def test_a_wrapped_analysis_reads_the_same_as_a_bare_one(total):
    analysis = {"cost_estimate": {"total": total}}
    texts = [DataTransformer()._construction_to_text(d)["text"] for d in (analysis, {"result": analysis})]
    assert texts[0] == texts[1] and str(total) in texts[0]


# ── L2-105: no history, no score ────────────────────────────────────────────


@pytest.mark.parametrize("known", [73.0, 12.5])
def test_a_provider_never_called_keeps_its_score(known):
    monitor = MonitoringBlock(None, {})
    provider = next(iter(monitor.providers))
    monitor.reliability_scores[provider] = known
    asyncio.run(monitor._calculate_reliability(provider))
    assert monitor.reliability_scores[provider] == known


@pytest.mark.parametrize("context, found", [("a permit is needed first", True), ("the wall is painted", False)])
def test_a_date_that_waits_on_a_permit_is_a_risk(context, found):
    risks = DocumentReasoner(_ENGINE)._identify_risks("", [], [{"milestone": "M", "context": context}])
    assert bool([r for r in risks if r["type"] == "schedule_dependency"]) is found


@pytest.mark.parametrize("held", [{"total_pages": 3}, {"total_pages": 8}])
def test_a_document_read_before_is_answered_from_what_was_kept(tmp_path, monkeypatch, held):
    class _Kept:
        async def execute(self, _input, params):
            return {"cached": True, "value": dict(held)} if params.get("action") == "get" else {}

    monkeypatch.setitem(BLOCK_REGISTRY, "cache_manager", _Kept)
    path = str(_pdf_line(tmp_path / "slab.pdf", 200))
    out = asyncio.run(ConstructionContainer().process_document({}, {"file_path": path, "doc_type": "drawing"}))
    assert (out["_source"], out["total_pages"]) == ("cache", held["total_pages"])


# ── The rules behind the readers above, each on its own ─────────────────────


@pytest.mark.parametrize("corner, degrees", [((0, 5), 90.0), ((5, 5), 45.0)])
def test_an_angular_dimension_is_an_angle_not_a_length(tmp_path, monkeypatch, corner, degrees):
    path = _dxf(tmp_path / "plan.dxf", M, lines=[8])
    doc = ezdxf.readfile(str(path))
    dim = doc.modelspace().add_angular_dim_3p(base=(2, 2), center=(0, 0), p1=(5, 0), p2=corner)
    dim.render()
    dim.dimension.dxf.actual_measurement = degrees * 3.141592653589793 / 180   # stored in radians
    doc.saveas(str(path))

    async def _read(*_args):
        return {"out": await DrawingQTOBlock().process({"file_path": str(path)}, {}), "page": 1, "doc": {}}

    monkeypatch.setattr(project_files, "_read", _read)
    result = asyncio.run(project_files.handle_drawing_measures_read(None))["result"]
    assert [(d["angle_deg"], "length_m" in d) for d in result["dimensions_stated"]] == [(degrees, False)]
    assert result["reading"]["total_length_m"] == 8


@pytest.mark.parametrize("measured, factor, metres", [(250.0, 0.01, 2.5), (4.0, 1.0, 4.0)])
def test_stated_dimension_needs_a_stored_measurement(measured, factor, metres):
    msp = ezdxf.new("R2010").modelspace()
    dimension = msp.add_linear_dim(base=(0, 2), p1=(0, 0), p2=(measured, 0)).render() or msp.query("DIMENSION")[0]
    dimension = getattr(dimension, "dimension", dimension)
    assert _stated_dimension(dimension, factor) is None
    dimension.dxf.actual_measurement = measured
    assert _stated_dimension(dimension, factor)["length_m"] == metres
