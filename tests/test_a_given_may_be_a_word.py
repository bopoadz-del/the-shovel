"""A given on the working sheet may be a word (a status, a weekday, a wording)
or a yes/no, held as it is written under its kind; it reaches an input that
takes it, is refused by name for one that takes a number, and is never a
figure. A figure written with its unit is still refused. Every value below is
invented for the test."""
import pytest

from app.agents import figure_sources as fs
from app.agents.driver import sheet as ws


def _sheet(givens, plan=(), sheet=None):
    """``givens`` ((id, value, unit), ...) and ``plan`` ((id, entry, inputs), ...)
    written on ``sheet`` (a fresh one when None)."""
    return ws.apply_update(sheet or ws.new_sheet("t", "q"), {
        "givens": [{"id": gid, "value": v, "unit": u, "source": "user"} for gid, v, u in givens],
        "plan": [{"id": sid, "entry": f"formula:{entry}", "inputs": inputs} for sid, entry, inputs in plan]})


def _given(s, gid):
    return next(g for g in s["givens"] if g["id"] == gid)


def _ran(s, sid):
    return next(st for st in ws.run_step(s, sid, "c")["steps"] if st["id"] == sid)


@pytest.mark.parametrize("status,allowed,valid", [("ACCEPTED with comments", "Code A, Code B, Code C", False),
                                                  ("Code B", "Code A, Code B, Code C", True)])
def test_a_status_word_is_held_as_text_and_reaches_a_text_input(status, allowed, valid):
    procedure = "Drawings go back marked Code A, Code B or Code C. The word ACCEPTED shall never be written."
    s, problems = _sheet([("g1", status, "-"), ("g2", procedure, "-")],
                         [("s1", "validate_design_status", {"design_status": "g1", "procedure_text": "g2",
                                                            "forbidden_statuses": "ACCEPTED",
                                                            "allowed_statuses": allowed})])
    assert problems == []
    assert {k: _given(s, "g1")[k] for k in ("kind", "value", "unit")} == {"kind": "text", "value": status, "unit": "-"}
    step = _ran(s, "s1")
    assert step["status"] == "done" and step["result"]["value"] is valid


@pytest.mark.parametrize("weekday,start,days,end", [("friday", "2025-07-03", 2, "2025-07-06"),
                                                   ("Sunday", "2025-07-03", 2, "2025-07-05")])
def test_a_weekday_is_held_as_text_and_reaches_a_text_input(weekday, start, days, end):
    s, problems = _sheet([("g1", weekday, "-"), ("g2", start, "date")],
                         [("s1", "calendar_date_step", {"start_date": "g2", "amount": days, "period_unit": "working day",
                                                        "weekdays_off": "g1"})])
    assert problems == []
    assert _given(s, "g1")["kind"] == "text" and _given(s, "g1")["value"] == weekday
    step = _ran(s, "s1")
    assert step["status"] == "done"
    assert (step["result"]["kind"], step["result"]["value"]) == ("date", end)


@pytest.mark.parametrize("flag", [True, False])
def test_a_yes_no_is_held_as_a_flag_not_a_number_and_reaches_a_yes_no_input(flag):
    s, problems = _sheet([("g1", flag, "-")], [("s1", "unit_weight_concrete", {"reinforced": "g1"})])
    assert problems == []
    held = _given(s, "g1")
    assert (held["kind"], held["value"]) == ("flag", flag) and ws._figure(held) is None
    step = _ran(s, "s1")
    assert step["status"] == "done"
    assert step["inputs"]["reinforced"] is flag


@pytest.mark.parametrize("value,unit,kind,held", [("2025-07-06", "date", "date", "2025-07-06"),
                                                 (12.5, "m", None, 12.5), ("3,000", "SAR", None, 3000.0)])
def test_a_date_is_still_a_date_and_a_number_still_a_number(value, unit, kind, held):
    s, problems = _sheet([("g1", value, unit)])
    assert problems == []
    assert (_given(s, "g1").get("kind"), _given(s, "g1")["value"], _given(s, "g1")["unit"]) == (kind, held, unit)


@pytest.mark.parametrize("word", ["Friday", "not stated"])
def test_a_word_given_to_a_number_input_is_refused_naming_the_input(word):
    s, problems = _sheet([("g1", word, "-"), ("g2", "2025-07-06", "date")],
                         [("s1", "calendar_date_step", {"start_date": "g2", "amount": "g1", "period_unit": "days"})])
    assert problems == []
    step = _ran(s, "s1")
    assert step["status"] == "failed"
    assert step["refused"] == [{"input": "amount", "reason": "not_a_number"}]
    assert step["error"].startswith(f"The period count needs a number, not \u201c{word}\u201d.")


@pytest.mark.parametrize("written", ["10 h", "2,500 SAR/day"])
def test_a_figure_written_with_its_unit_is_refused_and_nothing_is_stored(written):
    s, problems = _sheet([("g1", written, "-")])
    assert problems == [
        "given g1 holds a number, a date (text, YYYY-MM-DD), a word or a yes/no; a figure written with "
        "its unit goes in as the number, with the unit in unit"]
    assert not any(g["id"] == "g1" for g in s["givens"])
    kept, _ = _sheet([("g1", 8, "h")])
    after, problems = _sheet([("g1", written, "-")], sheet=kept)
    assert problems and after == kept
    assert not any(g.get("kind") == "text" and g.get("value") is None for g in after["givens"])
    assert (_given(after, "g1")["value"], _given(after, "g1")["unit"]) == (8, "h")


@pytest.mark.parametrize("word", ["Code B", True])
def test_a_word_given_has_no_checked_mark_and_no_figure_source(word):
    s, problems = _sheet([("g1", word, "-"), ("g2", 40, "m3")])
    assert problems == []
    marked = ws.mark_given(s, lambda number, unit: "user")
    assert "checked" not in _given(marked, "g1") and _given(marked, "g2").get("checked")
    for g in marked["givens"]:
        g["origin"] = {"source": "user"}
    rows = fs.rows_of(marked, [], lambda step: "")
    assert [row[0] for row in rows] == ["g2"]


@pytest.mark.parametrize("value,unit", [("twenty", "nr"), (True, "m")])
def test_a_word_or_a_yes_no_written_with_a_unit_is_refused(value, unit):
    """A unit says the value is a figure: it is written as the number."""
    s, problems = _sheet([("g1", value, unit)])
    assert problems == ["given g1 is a word or a yes/no, which has no unit: write its unit as '-', or "
                        "write a figure as the number, with the unit in unit"]
    assert s["givens"] == []


@pytest.mark.parametrize("value,unit", [([800000, 1400000], "SAR"), ("[800000, 1400000, 2100000]", "SAR"),
                                        ((3, 4), "-"), (" []", "-")])
def test_a_list_is_refused_as_a_list_and_told_where_it_goes(value, unit):
    s, problems = _sheet([("g1", value, unit)])
    assert problems == ["given g1 is a list, and a list is not a given: write it in the step's inputs"]
    assert s["givens"] == []


@pytest.mark.parametrize("value,is_list", [([1], True), ("[1, 2]", True), ("[draft] Code B", False),
                                           ("{}", False), ("Code B", False), (True, False), (12, False),
                                           ("2025-07-06", False), (None, False)])
def test_only_a_list_is_taken_for_a_list(value, is_list):
    assert ws._given_is_list(value) is is_list


@pytest.mark.parametrize("value,unit,kind,held", [("[draft] Code B", "-", "text", "[draft] Code B"),
                                                  ("Code B", "-", "text", "Code B"), (True, "-", "flag", True),
                                                  (12, "m", None, 12), ("2025-07-06", "date", "date", "2025-07-06")])
def test_everything_else_is_held_as_before(value, unit, kind, held):
    s, problems = _sheet([("g1", value, unit)])
    assert problems == []
    assert (_given(s, "g1").get("kind"), _given(s, "g1")["value"]) == (kind, held)


@pytest.mark.parametrize("opened,closed", [(200_000, 0), (60_000, 60_000)])
def test_brackets_nested_past_reading_are_refused_as_a_list(opened, closed):
    s, problems = _sheet([("g1", "[" * opened + "]" * closed, "-")])
    assert problems == ["given g1 is a list, and a list is not a given: write it in the step's inputs"]
    assert s["givens"] == []
