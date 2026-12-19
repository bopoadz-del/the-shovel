"""The cost-loaded workbook dates a built schedule as the schedule was built.

A schedule built from rows (``schedule_rows.build_from_rows``) holds each
link's type and lag in ``links``; the workbook (``pm_excel``, reached through
``schedule_bridge``) must carry the same link type and lag and so give the
same early and late dates, for every one of the four link types.
"""
import pytest

from app.lib.pm_excel import _cpm, generate_cost_loaded_schedule
from app.lib.schedule_bridge import bridge_wbs_to_cost_loaded
from app.lib.schedule_rows import build_from_rows, run_network


def _row(rid, days, preds=()):
    return {"id": rid, "name": f"activity {rid}",
            "duration_days": {"value": days, "basis": {"by_user": True}},
            "predecessors": list(preds)}


def _rows(kind, lag):
    return [_row("a", 10), _row("b", 20, [{"id": "a", "type": kind, "lag_days": lag}]),
            _row("c", 5, [{"id": "b"}]), _row("d", 8, [{"id": "a"}]),
            _row("e", 3, [{"id": "c"}, {"id": "d", "type": "FS", "lag_days": 2}]),
            _row("f", 1, [{"id": "e"}])]


def _built_dates(acts):
    run_network(acts)  # dates each built activity in place
    return {a["id"]: (a["early_start_day"], a["late_start_day"]) for a in acts}


@pytest.mark.parametrize("kind", ["FS", "SS", "FF", "SF"])
@pytest.mark.parametrize("lag", [0, 4, -3])
def test_workbook_dates_equal_the_built_schedule(kind, lag):
    built = build_from_rows(_rows(kind, lag))
    assert not built["refused"]
    acts = built["activities"]
    expected = _built_dates(acts)
    cpm, _, _ = _cpm(bridge_wbs_to_cost_loaded(acts))
    got = {i: (c["es"], c["ls"]) for i, c in cpm.items()}
    assert got == expected


@pytest.mark.parametrize("kind", ["SS", "FF", "SF"])
def test_workbook_preds_cell_names_the_link_type_and_lag(kind):
    acts = build_from_rows(_rows(kind, 4))["activities"]
    wb = generate_cost_loaded_schedule({"project": "P", "currency": ""},
                                       bridge_wbs_to_cost_loaded(acts))
    ws = wb.worksheets[0]
    preds = {ws.cell(r, 1).value: ws.cell(r, 5).value for r in range(4, ws.max_row + 1)}
    assert preds["b"] == f"a {kind}+4"
