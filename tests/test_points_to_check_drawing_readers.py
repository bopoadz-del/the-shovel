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
from app.blocks.drawing_qto import (
    DrawingQTOBlock,
    _dxf_length_unit,
    _height_given_m,
    _revision_from_number_tail,
    _split_dimension_annotations,
)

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
