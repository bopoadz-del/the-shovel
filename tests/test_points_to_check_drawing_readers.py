"""The drawing and document reader faults of the "Points to check" lists.

Every drawing here is generated at test time; every size, number and name is
invented, and every expected figure is worked by hand in the comment beside
it. Each rule is held on two sets of figures.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import ezdxf
import fitz  # PyMuPDF
import pytest
import yaml

from app.agents.base import project_files
from app.blocks import BLOCK_REGISTRY, smart_orchestrator
from app.blocks._procedure_routing import PROCEDURE_ROUTING_ADDITIONS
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
from app.containers import construction as construction_package
from app.containers.construction import documents as construction_documents
from app.containers.construction import stated_quantities
import app.core.construction_knowledge as construction_knowledge
import app.core.cross_domain_reasoner as cross_domain_reasoner
import app.core.delay_advice as delay_advice
import app.core.doc_types as doc_types
import app.core.word_match as word_match
import app.core.workflow_templates as workflow_templates
from app.core import doc_standing, site_vocab, upload_limits
from app.core.cad_formats import DWG_NOT_SUPPORTED
from app.core.cm_domain_status import panels_to_domain_status
from app.core.cm_step_aliases import STEP_TO_TARGET
from app.core.data_transformer import DataTransformer
from app.core.dependency_graph import (
    DEFAULT_RULES,
    DependencyGraph,
    Domain,
    ProjectHealthAggregator,
    SuggestedAction,
    TriggerCondition,
    _score_band,
)
from app.core.drawing_chunk_classifier import _looks_like_dimension_table
from app.document_engine.reasoner import DocumentReasoner
from app.infra.monitoring import MonitoringBlock
from app.schemas.schedule import ScheduleScope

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


@pytest.mark.parametrize("name, words", [("SlabLayout", "Slab Layout"), ("RoofBeamPLAN", "Roof Beam PLAN")])
def test_name_words_parts_joined_up_words(name, words):
    assert word_match.name_words(name) == words


@pytest.mark.parametrize("name, kind", [
    ("Concrete layout.pdf", "drawing"),            # "co" inside "concrete"
    ("Column schedule.pdf", "schedule"),
    ("Column setting out.pdf", "drawing"),         # "co" inside "column"
    ("Voltage diagram.pdf", "drawing"),            # "vo" inside "voltage"
    ("Inspection 14.pdf", "report"),               # "spec" inside "inspection"
    ("Latest layout.pdf", "drawing"),              # "test" inside "latest"
    ("CO-014 stair.pdf", "change_order"),
    ("VO 7 lintels.pdf", "change_order"),
    ("Specifications.pdf", "specification"),
    ("WallSpecification.pdf", "specification"),
    ("Quantities L2.pdf", "bom"),
    ("frame.ifc", "bim"),
    ("P6 export.pdf", "schedule"),
    ("Sheet P60.pdf", "drawing"),                  # "p6" inside "p60"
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
    ("contractorlist.pdf", "drawing"),             # a contractor is not a contract
    ("disclaimer.pdf", "drawing"),                 # "claim" inside "disclaimer"
])
def test_a_file_is_sorted_by_whole_words_of_its_name(name, kind):
    assert asyncio.run(ConstructionContainer()._classify_document("/files/" + name)) == kind


@pytest.mark.parametrize("brief, kind", [
    ("A clinic with double glazed windows", "building"),            # "wind" inside "windows"
    ("A school frame checked for wind load", "building"),           # wind is a load here
    ("A two-storey villa", "building"),
    ("A small bridge over a wadi", "infrastructure"),               # "mall" inside "small"
    ("A broader footbridge", "infrastructure"),
    ("Railway sidings and a tunnel", "infrastructure"),
    ("An offshore wind farm of 12 turbines", "wind_farm"),
    ("Foundations for six wind turbines", "wind_farm"),
    ("A PV plant of 40 hectares", "solar_plant"),
    ("Two data halls", "data_center"),
    ("Office tower with solar control glazing", "building"),        # the sun is kept out here
    ("Hospital with rooftop PV panels", "building"),                # the panels come with the hospital
    ("Solar shading to a school", "building"),
    ("Solar film for a hotel", "building"),
    ("Clinic with a 2 MW solar plant", "building"),                 # the plant serves the clinic
    ("50 MW solar farm with an office", "solar_plant"),             # the office comes with the farm
    ("Rooftop solar for a warehouse", "solar_plant"),
    ("30 MW wind facility", "wind_farm"),
    ("A windpower scheme", "wind_farm"),
    ("Generation plant using wind, 8 MW", "wind_farm"),
    ("Wind tunnel test hall", "infrastructure"),
    ("Highway with a toll office", "infrastructure"),
])
def test_a_brief_is_read_by_whole_words(brief, kind):
    assert ConstructionContainer._detect_project_type_from_brief(brief) == kind


# ── L2-093, L2-062, L2-078: no project's own wording in a keyword list ──────


@pytest.mark.parametrize("brief", ["Access-gated works, stage 1", "Milestone 1 of the scheme", "Zone 4 enabling"])
def test_a_brief_type_is_read_from_kinds_of_work_only(brief):
    """Every phrase of the list is a kind of work: none holds a number (a
    milestone or station code is a project's own)."""
    function = ConstructionContainer._detect_project_type_from_brief
    listed = [w for words in construction_package._WORKS.values() for w in words]
    assert "tunnel" in listed and "hospital" in listed
    assert [w for w in listed if any(ch.isdigit() for ch in w)] == []
    # a phrase with no kind of work in it falls to the general building type
    assert function(brief) == "building"


@pytest.mark.parametrize("action, subjects", [
    ("commissioning_checklist", ("commission", "t&c", "itp", "inspection test", "punch")),
    ("work_package_control", ("package", "wp-")),
])
def test_routing_words_name_their_subject(action, subjects):
    words = dict(PROCEDURE_ROUTING_ADDITIONS)[action]
    assert [w for w in words if not any(s in w.lower() for s in subjects)] == []


# ── L2-061, L2-074: a reference is found by its stem ────────────────────────


@pytest.mark.parametrize("stem, message, found", [
    ("RFI-", "Is RFI-012 closed?", True),
    ("NCR-", "ncr-2031-007 is still open", True),
    ("VO-", "Price VO-C-03 again", True),
    ("WP-", "Status of WP-14.", True),
    ("RFI-", "Draft an RFI- style note", False),       # no number after the stem
    ("DD-", "Write dates as DD-MM-YYYY", False),
    ("PR-", "Read SPR-12", False),                     # inside a longer code
    ("RFI", "RFI-012", True),                          # a plain keyword is matched as before
    ("RFI", "RFIX", False),
])
def test_a_reference_stem_matches_a_numbered_reference(stem, message, found):
    assert smart_orchestrator._matches_keyword(stem, message) is found
    assert bool(smart_orchestrator._kw_pattern(stem).search(message)) is found


@pytest.mark.parametrize("message, action", [
    ("Where does NCR-014 stand?", "ncr_management"),
    ("Where does NCR-2031-006 stand?", "ncr_management"),
])
def test_a_numbered_reference_counts_towards_its_action(message, action):
    hits = [m for m in smart_orchestrator.SmartOrchestratorBlock()._match_actions(message, None)
            if m["action"] == action]
    assert hits and "NCR-" in hits[0]["keywords_matched"]


# ── L2-060: a DWG goes to take-off, which says it does not read one ─────────


@pytest.mark.parametrize("name", ["plan.dwg", "ROOF.DWG"])
def test_a_dwg_is_sent_where_it_is_answered(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"AC1032")
    assert smart_orchestrator.FILE_TYPE_MAP[".dwg"] == "drawing_qto"
    r = _run(path)
    assert (r["status"], r["error"]) == ("error", DWG_NOT_SUPPORTED)


# ── L2-069: a site instruction is known by any number ───────────────────────


@pytest.mark.parametrize("message, instruction", [
    ("Is SI-012 answered?", True),
    ("Is SI 12 answered?", True),
    ("Is SI/7 answered?", True),
    ("List the site instructions", True),
    ("Is SI-012 now VO-031?", False),       # both named
    ("Is SI 12 now VO12?", False),
    ("Give the lengths in SI units", False),
    ("What is 12 psi 40?", False),
    ("Is SI-012A in the log?", True),
    ("Is SI-C-07 answered?", True),
    ("Is SI-MEP-31 answered?", True),
    ("Is SI No. 14 answered?", True),
    ("Is SI_044 answered?", True),
    ("Is SI 12 in the log?", True),
    ("Is SI_044 now VO_044?", False),
    ("Concrete strength in SI 25 MPa units", False),    # a quantity, not a number of an instruction
    ("Convert to SI 20 kN loads", False),
    ("Give it in SI: 24kN/m2", False),
])
def test_a_site_instruction_is_read_by_its_number(message, instruction):
    assert site_vocab.message_is_site_instruction_not_vo(message) is instruction


# ── L2-063, L2-075: money is read by the one currency table ─────────────────

_SIZES = "Item | Description | Qty | Unit\n1 | Pipe 110 mm | 40 m | nos\n2 | Pipe 160 mm | 25 m | nos\n"


@pytest.mark.parametrize("money", ["\u20ac 45", "\ufdfc 45", "\u00a3120", "45 \u20ac", "SAR 45", "PLN 120"])
def test_a_table_with_money_in_it_is_not_a_size_table(money):
    assert _looks_like_dimension_table(_SIZES) is True
    assert _looks_like_dimension_table(_SIZES + "3 | Bend | " + money) is False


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
    ("NCR closeout report.pdf", "ncr"),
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


@pytest.mark.parametrize("text, left", [
    ("log 14 mar 2031", "log  "),
    ("log 2031 mar 09", "log  "),
    ("log 2031 mar", "log 2031 mar"),                 # only part of a date
    ("log mar-014", "log mar-014"),
    ("mar-2031-014", "mar-2031-014"),
    ("market 2031", "market 2031"),
])
def test_without_dates_takes_out_dates_only(text, left):
    assert doc_types._without_dates(text) == left


@pytest.mark.parametrize("text, left", [
    ("log 2031 mar", "log  "), ("log Mar-31", "log  "), ("log Mar", "log  "), ("log MAR", "log MAR"),
    ("log MAR-014", "log MAR-014"), ("log Mar-014", "log Mar-014")])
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
    (" ", "a b", False),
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
])
def test_a_clause_is_found_by_whole_words(clause, text, found):
    assert bool(construction_documents._clause_matches(clause, text)) is found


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


def _priced(path: str, rates) -> dict:
    return asyncio.run(ConstructionContainer().process_document(
        {}, {"file_path": path, "doc_type": "drawing", "rates": rates}))


@pytest.mark.parametrize("volume, steel_kg, concrete, steel", [(20, "1,500", 100.0, 1.2), (12.5, "800", 85.5, "0.9")])
def test_a_drawing_is_priced_at_the_rates_given(tmp_path, monkeypatch, volume, steel_kg, concrete, steel):
    kept: dict = {}

    class _Cache:
        async def execute(self, value, params):
            if params["action"] == "set":
                kept[params["key"]] = value
            return {"cached": params["key"] in kept, "value": kept.get(params["key"])}

    monkeypatch.setitem(BLOCK_REGISTRY, "cache_manager", _Cache)
    container = ConstructionContainer()
    path = _drawing_pdf(tmp_path / "slab.pdf", f"SLAB CONCRETE {volume} m3\nREINFORCEMENT {steel_kg} kg")
    rates = {"concrete_usd_per_m3": concrete, "steel_usd_per_kg": steel}
    priced = asyncio.run(container.process_document({}, {"file_path": path, "doc_type": "drawing", "rates": rates}))
    # the m3 stated x the concrete rate + the kg stated x the steel rate
    total = round(volume * concrete + float(steel_kg.replace(",", "")) * float(steel), 2)
    assert priced["cost_estimate"]["total"] == total
    assert priced["cost_estimate"]["not_priced"] == []
    # the same file with no rates is not answered from the priced result, and is not called an estimate
    bare = asyncio.run(container.process_document({}, {"file_path": path, "doc_type": "drawing"}))
    assert bare["cost_estimate"]["status"] == "error"
    assert "concrete_usd_per_m3" in bare["cost_estimate"]["error"]
    advice = [" ".join(container._generate_doc_recommendations(d)) for d in (priced, bare)]
    assert ["cost estimate was derived" in a for a in advice] == [True, False]
    texts = [DataTransformer()._construction_to_text(d)["text"] for d in (priced, bare)]
    assert f"Estimated cost: {total}" in texts[0]
    assert "Estimated cost" not in texts[1] and "No cost estimate" in texts[1]


@pytest.mark.parametrize("text, named", [
    ("GROUND FLOOR SLAB AREA 240 m2", "no concrete volume"),
    ("HALL 12.0m x 9.0m", "no concrete volume"),
    ("EXCAVATION FOR CONCRETE FOOTINGS 50 m3", "no concrete volume"),
    ("SLAB 36 m3", "SLAB 36 m3 (page 1): not said to be concrete"),
    ("SLAB CONCRETE 36,5 m3", "more than one way"),
])
def test_a_drawing_that_states_no_concrete_or_steel_is_not_priced(tmp_path, text, named):
    r = _priced(_drawing_pdf(tmp_path / "plan.pdf", text), {"concrete_usd_per_m3": 130, "steel_usd_per_kg": 1.1})
    assert "total" not in r["cost_estimate"]
    assert named in r["cost_estimate"]["error"]
    assert "Estimated cost" not in DataTransformer()._construction_to_text(r)["text"]
    assert "cost estimate was derived" not in " ".join(ConstructionContainer()._generate_doc_recommendations(r))


@pytest.mark.parametrize("pages, rates, total, left_out", [
    # 36 x 130; the drawing states no steel, so none is priced
    (["SLAB CONCRETE 36 m3"], {}, 4680.0, "steel"),
    (["36 m3 of concrete"], {}, 4680.0, "steel"),
    (["SLAB C30/37\n36\nm3"], {}, 4680.0, "steel"),
    # 36 x 130 + 36 x 100 x 1.1
    (["SLAB CONCRETE 36 m3"], {"rebar_kg_per_m3": 100}, 8640.0, None),
    # (40 + 6) x 130: the parts once, with or without their total
    (["RAFT CONCRETE 40 m3\nWALL CONCRETE 6 m3\nTOTAL CONCRETE 46 m3"], {}, 5980.0, "steel"),
    (["RAFT CONCRETE 40 m3", "WALL CONCRETE 6 m3"], {}, 5980.0, "steel"),
    # 4.2 t = 4200 kg x 1.1
    (["REBAR 4.2 t"], {}, 4620.0, "concrete"),
    # 15 and 10 percent on 36 x 130
    (["SLAB CONCRETE 36 m3"], {"overhead_pct": 15}, 5382.0, "steel"),
    (["SLAB CONCRETE 36 m3"], {"overhead_percent": 10}, 5148.0, "steel"),
])
def test_only_what_a_drawing_states_is_priced(tmp_path, pages, rates, total, left_out):
    r = _priced(_drawing_pdf(tmp_path / "plan.pdf", *pages),
                {"concrete_usd_per_m3": 130, "steel_usd_per_kg": 1.1, **rates})
    estimate = r["cost_estimate"]
    assert estimate["total"] == total
    assert [n.split(":")[0] for n in estimate["not_priced"]] == ([left_out] if left_out else [])
    text = DataTransformer()._construction_to_text(r)["text"]
    assert ("Not in that cost" in text) is bool(left_out)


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


def _stated(text):
    return [(r["material"], r["quantity"], r["unit"]) for r in stated_quantities.stated_quantities(text)]


@pytest.mark.parametrize("text, rows", [
    ("CONCRETE TO FOOTINGS 50 m3", [("concrete", 50.0, "m3")]),
    ("CONCRETE BLOCKWORK 12 m3", [("other", 12.0, "m3")]),
    ("CAST IN PLACE CONCRETE 7.5 cu.m, REBAR 0.9 t", [("concrete", 7.5, "m3"), ("steel", 900.0, "kg")]),
    ("PUMP CONCRETE 40 m3/h; REBAR 120 kg/m3", []),
    ("VOLUME 9 m3", [("", 9.0, "m3")]),
    ("CEMENT 400 kg", []),
    # the unit before its figure, and a figure on each side of it
    ("CONCRETE (m3): 36", [("concrete", 36.0, "m3")]),
    ("CONCRETE m3 8.5\nEXCAVATION m3 20", [("concrete", 8.5, "m3"), ("other", 20.0, "m3")]),
    ("CONCRETE GRADE 30 m3 36", [("concrete", None, "m3")]),
    ("REBAR T 16", []),
    ("PROVIDE 36 m3 OF C35 CONCRETE", [("concrete", 36.0, "m3")]),
    ("RAFT: 40.5 m3 (CONCRETE)", [("concrete", 40.5, "m3")]),
    ("36 m3 CONCRETE AND 4.1 t REBAR", [("concrete", 36.0, "m3"), ("steel", 4100.0, "kg")]),
    ("SLAB 9 m3 CONCRETE 5 m3", [("other", 9.0, "m3"), ("concrete", 5.0, "m3")]),
    ("CONCRETE COLUMN 0.4 m3 EACH", [("concrete", None, "m3")]),
    ("CONCRETE TANK 40 m3", [("other", 40.0, "m3")]),
    ("TANK BASE CONCRETE 8 m3", [("concrete", 8.0, "m3")]),
    ("DEMOLISHED CONCRETE 7 m3", [("other", 7.0, "m3")]),
    ("CONCRETE 36 m3\n4200\nkg REBAR", [("concrete", 36.0, "m3"), ("steel", 4200.0, "kg")]),
    ("1\nSLAB CONCRETE\n36\nm3\n2\nWALL CONCRETE\n6\nm3", [("concrete", 36.0, "m3"), ("concrete", 6.0, "m3")]),
])
def test_stated_quantities_reads_figures_with_their_material(text, rows):
    assert _stated(text) == rows
    assert stated_quantities._material(text.split(" 1")[0]) in ("concrete", "steel", "other", "")


@pytest.mark.parametrize("pages, volume, weight", [
    (["CONCRETE 3 m3", "CONCRETE 4,5 m3"], None, None),       # a sum with an unread part would be short
    (["TOTAL CONCRETE LEVEL 1 = 20 m3\nTOTAL CONCRETE LEVEL 2 = 26 m3\nTOTAL CONCRETE = 46 m3"], 46.0, None),
    (["REBAR 100 kg", "REBAR 250 kg"], None, 350.0),
    (["TOTAL SLAB CONCRETE 36 m3\nWALL CONCRETE 6 m3"], 42.0, None),          # a total of one part
    (["TOTAL CONCRETE 46 m3\nRAFT CONCRETE 40 m3\nWALL CONCRETE 6 m3"], 46.0, None),
    (["RAFT CONCRETE 5 m3\nWALL CONCRETE 15 m3\nTOTAL CONCRETE LEVEL 1 = 20 m3", "WALL CONCRETE 6 m3"], 26.0, None),
    (["SLAB CONCRETE 3 m3\nSTAIR CONCRETE 1 m3\nTOTAL CONCRETE BLOCK B 4 m3\nCONCRETE BLOCK C 2 m3"], 6.0, None),
    (["TOTAL CONCRETE 20 m3", "TOTAL CONCRETE 26 m3"], 46.0, None),
    (["RAFT CONCRETE 40 m3\nWALL CONCRETE 16 m3\nTOTAL CONCRETE 46 m3"], None, None),  # they disagree
])
def test_quantities_to_price_adds_each_quantity_once(pages, volume, weight):
    got = stated_quantities.quantities_to_price(pages)
    assert (got["concrete_volume_m3"], got["steel_weight_kg"]) == (volume, weight)
    assert stated_quantities._once([]) == []


@pytest.mark.parametrize("label, everything", [
    ("TOTAL CONCRETE", True), ("TOTAL OF CONCRETE C30/37", True), ("TOTAL CONCRETE LEVEL 1", False), ("CONCRETE", False)])
def test_is_of_everything_reads_a_bare_total(label, everything):
    row = stated_quantities.stated_quantities(label + " = 9 m3")[0]
    assert stated_quantities._is_of_everything(row) is everything
    assert stated_quantities._sum([row, row]) == 18.0
    assert stated_quantities._figure_of("no figure m3", stated_quantities._UNIT.search("no figure m3")) is None


@pytest.mark.parametrize("text, number", [
    ("1,250.5", 1250.5), ("40", 40.0), ("130,50", None), ("1,10", None), ("1,23,4", None), ("x", None)])
def test_plain_number_never_reads_a_decimal_comma_as_thousands(text, number):
    assert stated_quantities.plain_number(text) == number


@pytest.mark.parametrize("label, thing", [
    ("excavation for concrete footings", "excavation"), ("total for concrete", "concrete"), ("total volume", "")])
def test_thing_is_what_a_label_names(label, thing):
    assert stated_quantities._thing(label).strip() == thing
    assert stated_quantities._says_something(label) is bool(thing)
    assert stated_quantities._label(label + " 5 m3", len(label) + 1, len(label) + 5, 0)[0].strip() == label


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


@pytest.mark.parametrize("domain", list(cross_domain_reasoner._DOMAIN_TOOLS))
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


# ── L2-073: the claim workflow is refused in one way ────────────────────────


@pytest.mark.parametrize("message, matched", [
    ("what is the prolongation", False),
    ("the prolongation and the extension of time", False),
    ("Build the delay claim: prolongation and extension of time", True),
    ("submit a prolongation cost claim", True),
    ("we want to claim prolongation costs", True),
    ("are we entitled to claim prolongation costs?", False),
    ("we do not want to claim prolongation costs", False),
])
def test_the_claim_workflow_is_offered_only_when_a_claim_is_asked_for(message, matched):
    reasoner = cross_domain_reasoner.CrossDomainReasoner()
    assert (reasoner.analyze_turn(message)["matched_template"] == "delay_to_claim") is matched
    assert ("Delay" in reasoner.inject_prompt("", message).split("[Cross-Domain Context]")[0]) is matched
    assert (reasoner.template_matcher.best_match(message) == "delay_to_claim") is matched
    assert cross_domain_reasoner._claim_workflow_refused("delay_to_claim", message) is not matched
    assert cross_domain_reasoner._claim_workflow_refused("monthly_progress", message) is False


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
    assert ScheduleScope().project_type == ""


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


# ── L3-035: the review period, in the wordings a procedure uses ─────────────


@pytest.mark.parametrize("sentence, period", [
    ("The design package shall be distributed not less than 9 days before the workshop.", (9, "calendar")),
    ("Design packages are distributed 12 working days before the review.", (12, "working")),
    ("The design package is issued a minimum of fourteen (14) days prior to the review.", (14, "calendar")),
    ("Design drawings are circulated 10 to 15 days ahead of the review.", (10, "calendar")),
    ("Design drawings are submitted two reviewers at a time, 3 weeks before the review.", (21, "calendar")),
    ("The design package is sent to 4 reviewers 6 business days before the review.", (6, "business")),
    ("The design package shall be distributed not later than 5 days before the review.", (5, "calendar")),
    ("The package shall be distributed at least 7 days before the meeting.", (7, "calendar")),
    # the most time allowed is not the least
    ("The design package shall be issued not more than 20 days before the review.", None),
    ("The design package is issued within 8 days before the review.", None),
    ("The design package is issued 2 working weeks before the review.", None),
    # not a review: a bare notice elsewhere is not the review period
    ("The permit is submitted 3 days before the pour.", None),
    ("Design comments are closed after 6 days.", None),
    # numbers in words, the other order, and a wrapped line
    ("Design drawings are issued at least two weeks before the review.", (14, "calendar")),
    ("Design drawings are issued at least twenty-one days before the review.", (21, "calendar")),
    ("Design drawings shall not be issued less than 8 days before the review.", (8, "calendar")),
    ("Design drawings shall not be issued earlier than 8 days before the review.", None),
    ("Design drawings are issued at least 6 clear days before the review.", (6, "calendar")),
    ("At least 10 days before the design review meeting the drawings shall be distributed.", (10, "calendar")),
    ("The design package is issued to all\nreviewers at least 11\nworking days before the review.", (11, "working")),
    ("Design drawings are issued at least 9 days before the review and at least 4 days before the workshop.",
     (9, "calendar")),
    ("Design reviews: the distribution period is 7 days before the workshop.", (7, "calendar")),
    ("The design package must reach all reviewers at least 13 days before the review.", (13, "calendar")),
    ("Design notes. The agenda is issued 3 days before the progress meeting.", None),
    # another notice is not the review period, however it is worded and wherever it stands
    ("The Contractor shall submit each invoice not later than 28 days before the end of the quarter.", None),
    ("Design reviews are monthly. Invoices are submitted at least 28 days before the end of the quarter.", None),
    ("Design drawings are issued at least 14 days before the start of work.", None),
    ("The design package is submitted not less than 30 days before the tender closes.", None),
])
def test_the_review_period_is_read_however_it_is_worded(sentence, period):
    assert construction_knowledge.design_review_rule_from_text(sentence)["review_period"] == period
    assert construction_knowledge._review_period_from_text(sentence, "esign" in sentence) == period


@pytest.mark.parametrize("sent, meets", [("2031-03-01", True), ("2031-03-04", False)])
def test_the_timeline_check_uses_the_period_read(sent, meets):
    # to 11 March: 10 days from the 1st, 7 from the 4th; the procedure asks 9
    ok, _why = construction_knowledge.check_review_timeline(
        sent, "2031-03-11", "Design packages are distributed not less than 9 days before the workshop.")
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


@pytest.mark.parametrize("lead, most", [
    ("issued within ", True), ("issued not more than ", True), ("shall not be issued more than ", True),
    ("issued not less than ", False), ("shall not be issued later than ", False), ("issued ", False),
    ("If not needed, issued less than ", True)])
def test_is_most_allowed_reads_the_words_before_the_number(lead, most):
    assert construction_knowledge._is_most_allowed(lead) is most


@pytest.mark.parametrize("text, count", [("One line\nwraps here. Two.", 2), ("A list\n- first\n- second", 3)])
def test_sentences_joins_wrapped_lines(text, count):
    assert len(construction_knowledge._sentences(text)) == count


@pytest.mark.parametrize("message, asked", [
    ("prepare the EOT submission with prolongation costs", True),
    ("Costs of prolongation: prepare the claim", True),
    ("we need a prolongation claim", True),
    ("write up our claim for the late access delay", True),
    ("prepare the claim", False),
    ("prepare a table of delays and claims", False),
    ("what is a prolongation cost", False),
    ("do not submit a prolongation claim", False),
])
def test_claim_is_asked_for(message, asked):
    assert delay_advice._claim_is_asked_for(message) is asked
    assert (delay_advice.classify_delay(message) == delay_advice.DelayKind.CLAIM) is asked


@pytest.mark.parametrize("text, wind", [
    ("wind facility", True), ("offshore wind", True), ("wind, 8 MW", True), ("wind loads on a 3 storey plant", False)])
def test_names_a_power_plant(text, wind):
    source = construction_package._POWER_SOURCES["wind_farm"]
    assert construction_package._names_a_power_plant(source, text) is wind


@pytest.mark.parametrize("words, name, found", [
    (["schedule"], "masterschedule", True), (["contract"], "contractorlist", False), (["claim"], "disclaimer", False),
    (["photo", "site"], "sitephotos", True), (["report"], "RFIReport", True)])
def test_name_has_any_reads_joined_names(words, name, found):
    assert word_match.name_has_any(words, name) is found
    long_word = words[0]
    assert bool(word_match._joined_pattern(long_word).search("x " + long_word)) is True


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
