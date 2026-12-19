"""SCHED-1: milestones and the four relationship types on the rows door.

Each test is a chain on the public tool path (``generate_wbs`` with rows):
the build, then a use of what was built (a later change on the staged
programme, or the network read back). A row the door cannot use is named
with its reason; the other rows are still built.
"""
import asyncio

import pytest

from app.agents.core.tool_registry import ToolCall
from app.agents.hats.planning.tools import handle_generate_wbs
from app.lib.schedule_rows import LINK_TYPES, schedule_from_rows


def _days(value):
    return {"value": value, "basis": {"label": "stated by the user"}}


def _row(rid, days, *links):
    return {"id": rid, "name": f"activity {rid}", "duration_days": _days(days), "predecessors": list(links)}


def _call(conv, args):
    return asyncio.run(handle_generate_wbs(ToolCall(
        agent=None, name="generate_wbs", args=args, conversation_id=conv, user_message="build it")))


# Two unrelated jobs: different link types, different lags, different finishes.
JOBS = [
    pytest.param(
        "ws-s1-1700000000101",
        [_row("a", 5), _row("b", 2, {"id": "a", "type": "SS", "lag_days": 2}),
         _row("c", 3, {"id": "b", "type": "FF", "lag_days": 1}),
         _row("m", 0, {"id": "c", "type": "FS"})],
        {"a": (0, 5), "b": (2, 4), "c": (2, 5), "m": (5, 5)}, 5, ["m"], 8, id="ss-ff-milestone"),
    pytest.param(
        "ws-s2-1700000000202",
        [_row("start", 0), _row("x", 4, "start"), _row("y", 3, {"id": "x", "type": "sf", "lag_days": 9}),
         _row("z", 6, {"id": "x", "lag_days": -2}),
         _row("done", 0, {"id": "y", "type": "FS"}, {"id": "z", "type": "FS"})],
        {"start": (0, 0), "x": (0, 4), "y": (6, 9), "z": (2, 8), "done": (9, 9)}, 9, ["start", "done"], 11,
        id="sf-lead-two-milestones"),
]


@pytest.mark.parametrize("conv,rows,dates,finish,milestones,new_finish", JOBS)
def test_milestones_and_typed_links_build_then_a_change_moves_the_finish(
        conv, rows, dates, finish, milestones, new_finish, tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    out = _call(conv, {"mode": "new", "rows": rows})
    res = out["result"]
    assert out["ok"] and res["refused"] == {}, res
    assert res["rows_built"] == len(rows) and res["milestones"] == milestones
    staged = {a["id"]: a for a in _call(conv, {"rows": []})["result"]["activities_sample"]}
    assert {k: (a["early_start_day"], a["early_finish_day"]) for k, a in staged.items()} == dates
    assert res["summary"]["total_duration_days"] == finish
    # use what was built: lengthen the first worked row by 3 days; the links carry it through
    first = next(r["id"] for r in rows if r["duration_days"]["value"] > 0)
    changed = _call(conv, {"changes": [{"rows": [first], "figure": "duration_days",
                                        "value": rows[[r["id"] for r in rows].index(first)]
                                        ["duration_days"]["value"] + 3}]})["result"]
    assert changed["change"]["total_duration_days"] == {"old": finish, "new": new_finish}
    assert changed["milestones"] == milestones


@pytest.mark.parametrize("conv,rows,said", [
    ("ws-s3-1700000000303", [_row("a", 2), _row("b", 2, "a"), _row("c", 1, "b")], ["b after a", "c after b"]),
    ("ws-s4-1700000000404", [_row("p", 4), _row("q", 1, {"id": "p", "type": "SS"}), _row("r", 2, {"id": "q"})],
     ["r after q"]),
])
def test_a_link_with_no_type_is_read_as_fs_and_named_back(conv, rows, said, tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    res = _call(conv, {"mode": "new", "rows": rows})["result"]
    assert res["links_without_type"] == said
    assert f"{len(said)} link(s) came with no type" in res["links_note"]


@pytest.mark.parametrize("bad_link,reason", [
    ({"id": "a", "type": "XX"}, f"the link type 'XX' on predecessor a is not one of {', '.join(LINK_TYPES)}"),
    ({"id": "a", "lag_days": 2.5}, "the lag on predecessor a is not a whole number of working days"),
    ({"type": "FS"}, "predecessor {'type': 'FS'} names no row id"),
])
def test_a_link_the_door_cannot_use_refuses_its_row_by_name_and_the_rest_is_built(
        bad_link, reason, tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    rows = [_row("a", 3), _row("b", 2, bad_link), _row("c", 4, "b"), _row("d", 1, "a")]
    res = _call("ws-s5-1700000000505", {"mode": "new", "rows": rows})["result"]
    assert res["refused"]["b"] == [reason]
    assert res["refused"]["c"] == ["predecessor b is not a built row"]
    assert res["rows_built"] == 2 and res["summary"]["total_duration_days"] == 4
    assert "b: " + reason in res["note"]


@pytest.mark.parametrize("rows,loop,kept,finish", [
    ([_row("a", 2, "b"), _row("b", 3, "a"), _row("c", 4), _row("d", 1, "b")], ["a", "b"], ["c"], 4),
    ([_row("s", 5, "s"), _row("t", 2), _row("u", 3, "t")], ["s"], ["t", "u"], 5),
])
def test_a_loop_of_links_refuses_the_rows_on_it_by_name_and_the_rest_is_built(
        rows, loop, kept, finish, tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    # the door every caller reaches (the tool and the workflow)
    res = schedule_from_rows({"mode": "new", "rows": rows}, "ws-s6-1700000000606")
    for rid in loop:
        assert res["refused"][rid] == [f"its links make a loop among {', '.join(loop)}"]
    assert [a["id"] for a in res["activities"]] == kept
    assert res["summary"]["total_duration_days"] == finish


@pytest.mark.parametrize("value", [-1, float("nan")])
def test_a_negative_or_unreadable_duration_is_still_refused_not_read_as_a_milestone(
        value, tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    res = _call("ws-s7-1700000000707", {"mode": "new", "rows": [_row("a", 2), _row("b", value, "a")]})["result"]
    assert res["refused"]["b"] == ["duration days is not a positive number or zero (a milestone)"]
    assert res["milestones"] == []
