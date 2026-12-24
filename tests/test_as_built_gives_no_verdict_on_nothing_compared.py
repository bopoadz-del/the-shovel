"""An as-built report approves only what it compared. Figures on both sides
with not one pair among them used to come back APPROVED, "Every compared
measurement is within the tolerance". Synthetic figures; construction kit only."""
from __future__ import annotations

import asyncio

import pytest

from tests.conftest import construction_kit_markers

pytestmark = construction_kit_markers


def _figure(kind, value, unit="mm"):
    return {"type": kind, "value": value, "unit": unit}


def _run(params, blocks=None):
    from app.containers.construction import ConstructionContainer

    box = ConstructionContainer()
    if blocks:
        box._resolve_block = blocks.get
    return asyncio.run(box.as_built_deviation_report(params, {}))


@pytest.mark.parametrize("built, design", [
    ([_figure("wall", 2430)], [_figure("slab", 200)]),          # no type in common
    ([_figure("wall", "n/a")], [_figure("wall", 2400)]),        # the as-built side has no number
    ([_figure("cover", 40, "kg")], [_figure("cover", 40)]),     # not a length
])
def test_nothing_matched_is_no_verdict(built, design):
    out = _run({"measurements": built, "design_measurements": design, "tolerance_mm": 10})
    assert out["status"] == "error", out
    assert "no verdict is given" in out["error"]
    assert "sign_off_status" not in out and "deviation_summary" not in out


class _Reader:
    """Stands in for the drawing reader: each file's measurements, as given."""

    def __init__(self, by_file):
        self.by_file = by_file

    async def process(self, data):
        return {"measurements": self.by_file[data["file_path"]]}


@pytest.mark.parametrize("built, status, compared", [
    ([_figure("length", 3605)], "success", 1),
    ([_figure("length", 3600), _figure("area", 12)], "success", 1),
    ([_figure("area", 12)], "error", None),
])
def test_two_drawings_are_approved_only_on_what_was_matched(built, status, compared):
    reader = _Reader({"built.dxf": built, "design.dxf": [_figure("length", 3600)]})
    out = _run({"as_built_file": "built.dxf", "design_file": "design.dxf", "tolerance_mm": 10},
               {"drawing_qto": reader})
    assert out["status"] == status, out
    assert out.get("deviation_summary", {}).get("measurements_compared") == compared
    assert out.get("sign_off_status") == ("APPROVED" if compared else None)


@pytest.mark.parametrize("built, design, blocks", [
    ([], [_figure("length", 3600)], True),      # the as-built drawing gave no measurement
    ([_figure("length", 3600)], [], True),      # the design drawing gave none
    ([_figure("length", 3600)], [_figure("length", 3600)], False),  # there is no drawing reader
])
def test_a_drawing_with_no_measurement_is_said_as_that(built, design, blocks):
    reader = _Reader({"built.dxf": built, "design.dxf": design})
    out = _run({"as_built_file": "built.dxf", "design_file": "design.dxf", "tolerance_mm": 10},
               {"drawing_qto": reader if blocks else None})
    assert out["status"] == "error", out
    assert "Could not extract comparable dimensions" in out["error"]
