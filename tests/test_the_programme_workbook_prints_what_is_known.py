"""The programme workbook prints the shift each activity was planned on, leaves an
unknown duration blank, and says what its order of work rests on (25 Dec 2026)."""
import pytest

from app.lib.boq_schedule import BILL_ORDER, activities_from_boq_scope_outline
from app.lib.pm_excel import generate_cost_loaded_schedule
from app.lib.schedule_bridge import bridge_wbs_to_cost_loaded
from app.lib.schedule_rows import build_from_rows


def _book(activities, **meta):
    return generate_cost_loaded_schedule({"project": "P", **meta}, bridge_wbs_to_cost_loaded(activities))


def _said(book):
    return [c.value for c in book["Summary"]["B"] if c.row > 10 and c.value]


def _fig(value, **more):
    return {"value": value, "basis": {"label": "crew sheet"}, **more}


def _row(rid, shift=None, **more):
    work = ({"quantity": _fig(100), "norm": _fig(2, unit="mh_per_unit"), "crew": _fig(5), "shift_hours": _fig(shift)}
            if shift else {"duration_days": _fig(3)})
    return {"id": rid, "name": f"Work {rid}", **work, **more}


@pytest.mark.parametrize("shift", [10, 8, 9.5])
def test_man_hours_are_checked_on_the_rows_own_shift(shift):
    sheet = _book(build_from_rows([_row("A", shift), _row("B")])["activities"])["Manpower Histogram"]
    assert [c.value for c in sheet[3]][5:8] == ["Planned man-hours", "Shift (h a day)", "Man-hours (=Man-days x shift)"]
    assert [sheet.cell(4, c).value for c in (6, 7, 8)] == [200, shift, "=E4*G4"]
    assert [sheet.cell(5, c).value for c in (7, 8)] == [None, None]


@pytest.mark.parametrize("known", [4, 7])
def test_an_unknown_duration_is_blank_and_nothing_rests_on_it(known):
    book = _book([{"id": "A", "name": "Dig", "duration_days": known},
                  {"id": "B", "name": "Pour", "duration_days": None, "predecessors": ["A"]}])
    sheet = book["L2 Schedule"]
    assert [sheet.cell(r, 4).value for r in (4, 5)] == [known, None]
    assert [sheet.cell(r, c).value for r in (4, 5) for c in range(6, 12)] == [None] * 12
    assert sheet.cell(8, 4).value == "not known" and book["Summary"]["C6"].value == "not known"
    assert _said(book) == ["No duration given: B Pour"]
    assert "PROJECT COMPLETION" not in [c.value for c in book["Milestones"]["A"]]


@pytest.mark.parametrize("days", [4, 9])
def test_a_known_programme_is_dated_as_before(days):
    book = _book([{"id": "A", "duration_days": days}, {"id": "B", "duration_days": 0, "predecessors": ["A"]}])
    sheet = book["L2 Schedule"]
    assert [sheet.cell(r, c).value for r in (4, 5) for c in (4, 6, 7, 11)] == [
        days, 0, days, "YES", 0, days, days, "YES"]
    assert sheet.cell(8, 4).value == days and _said(book) == []


@pytest.mark.parametrize("why, said", [(["no norm"], "no norm"), ([], "not built")])
def test_rows_that_were_not_built_are_named(why, said):
    assert _said(_book([{"id": "A", "duration_days": 4}], not_built={"C": why})) == [f"Not in this programme: C ({said})"]


@pytest.mark.parametrize("basis, said", [
    ({"label": "method statement p4"}, "method statement p4"),
    ({"assumed": True, "reason": "usual order"}, "assumed: usual order"),
    (None, "assumed: no source was given for this order"),
])
def test_each_link_says_where_it_comes_from(basis, said):
    rows = [_row("A"), _row("B", predecessors=[{"id": "A", **({"basis": basis} if basis else {})}]),
            _row("C", predecessors=[{"id": "A", "basis": {"label": "sketch"}}, {"id": "B", "basis": {"label": "memo"}}])]
    assert _said(_book(build_from_rows(rows)["activities"])) == [
        f"Order of work, B after A ({said})", "Order of work, C after A (sketch); B (memo)"]


@pytest.mark.parametrize("work", [("Break out slab", "Cart away"), ("Strip topsoil", "Form level", "Lay kerb")])
def test_the_bills_own_order_is_called_assumed(work):
    acts = activities_from_boq_scope_outline([
        {"item_key": f"D{n}", "description": words, "quantity": 10, "unit": "m3"} for n, words in enumerate(work, 1)])
    assert len(acts) == len(work) and all(a["order_basis"] == BILL_ORDER for a in acts)
    assert _said(_book(acts))[0] == BILL_ORDER


def test_the_snapshot_a_download_is_made_from_keeps_them():
    from app.core.conversation_wbs import snapshot_from_wbs

    built = build_from_rows([_row("A"), {"id": "C", "name": "No figures"}])
    kept = snapshot_from_wbs({"activities": built["activities"], "refused": built["refused"]})
    assert list(kept["refused"]) == ["C"] and kept["refused"] == built["refused"]
