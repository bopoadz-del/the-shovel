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

from app.agents.base import project_files
from app.blocks import BLOCK_REGISTRY, smart_orchestrator
from app.blocks._procedure_routing import PROCEDURE_ROUTING_ADDITIONS
from app.blocks.drawing_qto import (
    DrawingQTOBlock,
    _dxf_length_unit,
    _height_given_m,
    _revision_from_number_tail,
    _split_dimension_annotations,
)
from app.containers.construction import ConstructionContainer
from app.containers.construction import documents as construction_documents
from app.core import doc_standing, doc_types, site_vocab, word_match
from app.core.cad_formats import DWG_NOT_SUPPORTED
from app.core.data_transformer import DataTransformer
from app.core.drawing_chunk_classifier import _looks_like_dimension_table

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
])
def test_a_brief_is_read_by_whole_words(brief, kind):
    assert ConstructionContainer._detect_project_type_from_brief(brief) == kind


# ── L2-093, L2-062, L2-078: no project's own wording in a keyword list ──────


@pytest.mark.parametrize("function", [ConstructionContainer._detect_project_type_from_brief])
def test_a_brief_type_is_read_from_kinds_of_work_only(function):
    """Every phrase of the list is a kind of work: none holds a number (a
    milestone or station code is a project's own)."""
    listed = [w for const in function.__code__.co_consts if isinstance(const, tuple) for w in const
              if isinstance(w, str)]
    assert "tunnel" in listed and "hospital" in listed
    assert [w for w in listed if any(ch.isdigit() for ch in w)] == []
    # a phrase with no kind of work in it falls to the general building type
    assert function("Access-gated works, stage 1") == "building"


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
    ("Contract drawing 01.pdf", "unrecognised"),      # two kinds share the top score: the user is asked
    ("Drawings 01-09.pdf", "drawing"),
    ("Specifications part 2.pdf", "specification"),
])
def test_a_name_gives_the_kind_it_states(name, kind):
    assert doc_types.classify(name)["name"] == kind


@pytest.mark.parametrize("text, left", [
    ("log 14 mar 2031", "log  "),
    ("log 2031 mar", "log  "),
    ("log mar-014", "log mar-014"),
    ("mar-2031-014", "mar-2031-014"),
    ("market 2031", "market 2031"),
])
def test_without_dates_takes_out_dates_only(text, left):
    assert doc_types._without_dates(text) == left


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


@pytest.mark.parametrize("concrete, steel", [(100.0, 1.2), (85.5, "0.9")])
def test_a_drawing_is_priced_at_the_rates_given(tmp_path, monkeypatch, concrete, steel):
    kept: dict = {}

    class _Cache:
        async def execute(self, value, params):
            if params["action"] == "set":
                kept[params["key"]] = value
            return {"cached": params["key"] in kept, "value": kept.get(params["key"])}

    monkeypatch.setitem(BLOCK_REGISTRY, "cache_manager", _Cache)
    container = ConstructionContainer()
    quantities = {"concrete_volume_m3": 20.0, "steel_weight_kg": 1500.0}
    monkeypatch.setattr(container, "_calculate_quantities", lambda _measured: dict(quantities))
    path = str(_pdf_line(tmp_path / "slab.pdf", 200))
    rates = {"concrete_usd_per_m3": concrete, "steel_usd_per_kg": steel}
    priced = asyncio.run(container.process_document({}, {"file_path": path, "doc_type": "drawing", "rates": rates}))
    # 20 m3 x the concrete rate + 1500 kg x the steel rate
    total = round(20.0 * concrete + 1500.0 * float(steel), 2)
    assert priced["cost_estimate"]["total"] == total
    # the same file with no rates is not answered from the priced result, and is not called an estimate
    bare = asyncio.run(container.process_document({}, {"file_path": path, "doc_type": "drawing"}))
    assert bare["cost_estimate"]["status"] == "error"
    assert "concrete_usd_per_m3" in bare["cost_estimate"]["error"]
    advice = [" ".join(container._generate_doc_recommendations(d)) for d in (priced, bare)]
    assert ["cost estimate was derived" in a for a in advice] == [True, False]
    texts = [DataTransformer()._construction_to_text(d)["text"] for d in (priced, bare)]
    assert f"Estimated cost: {total}" in texts[0]
    assert "Estimated cost" not in texts[1] and "No cost estimate" in texts[1]


@pytest.mark.parametrize("rates, read, refused", [
    (None, {}, False),
    ({"a": "1,250.5", "b": 0}, {"a": 1250.5, "b": 0.0}, False),
    ({"a": "15%"}, {}, True),
    ({"a": -4}, {}, True),
    ([3, 4], {}, True),
])
def test_rates_given_reads_or_refuses(rates, read, refused):
    got, reason = construction_documents._rates_given(rates)
    assert got == read
    assert bool(reason) is refused
