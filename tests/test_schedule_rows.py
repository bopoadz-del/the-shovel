"""The S1 door: a programme from the model's own rows, every figure with a basis."""
import pytest

from app.lib.schedule_rows import (
    build_from_rows, merge_rows, row_duration, run_network, schedule_from_rows, wants_rows,
)
from app.schemas.cpm import WorkCalendar


def fig(value, label="read in doc A", assumed=False, reason=None):
    basis = {"assumed": True, "reason": reason} if assumed else {"label": label}
    return {"value": value, "basis": basis}


def qrow(rid, qty, norm, crew, shift, unit="mh_per_unit", heads=None, preds=()):
    n = fig(norm)
    n["unit"] = unit
    if heads is not None:
        n["heads"] = heads
    return {"id": rid, "name": f"work {rid}", "quantity": fig(qty), "norm": n,
            "crew": fig(crew), "shift_hours": fig(shift),
            "predecessors": [{"id": p} for p in preds]}


@pytest.mark.parametrize("qty,norm,crew,shift,days,mh", [
    (100, 0.5, 2, 10, 3, 50.0),   # 50 mh / 20 per day -> 2.5 -> 3
    (400, 0.25, 5, 8, 3, 100.0),  # 100 / 40 -> 2.5 -> 3
    (40, 2.0, 1, 8, 10, 80.0),    # 80 / 8 -> 10
])
def test_quantity_route_gives_manhours_and_days(qty, norm, crew, shift, days, mh):
    d, m, problems = row_duration(qrow("a", qty, norm, crew, shift))
    assert problems == [] and (d, m) == (days, mh)


@pytest.mark.parametrize("unit,heads,mh", [
    ("output_per_tradesman_day", None, 100 * 8 / 20),
    ("output_per_crew_day", 3, 100 * 3 * 8 / 20),
    ("output_per_crew_day", 5, 100 * 5 * 8 / 20),
])
def test_daily_output_norms_convert_through_the_shift(unit, heads, mh):
    _, m, problems = row_duration(qrow("a", 100, 20, 2, 8, unit=unit, heads=heads))
    assert problems == [] and m == pytest.approx(mh)


@pytest.mark.parametrize("heads", [None, 0])
def test_crew_day_norm_without_heads_is_refused_by_name(heads):
    _, _, problems = row_duration(qrow("a", 100, 20, 2, 8, unit="output_per_crew_day", heads=heads))
    assert problems and "heads" in problems[0]


@pytest.mark.parametrize("rate,days", [(0.5, 3), (1.0, 5)])
def test_two_zones_two_rates_two_durations(rate, days):
    d, _, _ = row_duration(qrow("z", 100, rate, 2, 10))
    assert d == days


@pytest.mark.parametrize("bad,reason", [
    ({"value": 5}, "no basis"),
    ({"value": 5, "basis": {}}, "no basis"),
    ({"value": 5, "basis": {"label": "  "}}, "no basis"),
    ({"value": 5, "basis": {"assumed": True}}, "no reason"),
    ({"value": -4, "basis": {"label": "doc"}}, "positive"),
    ({"value": True, "basis": {"label": "doc"}}, "positive"),
])
def test_a_figure_without_a_usable_basis_is_refused_by_row(bad, reason):
    good = {"id": "ok", "name": "kept", "duration_days": fig(4)}
    out = build_from_rows([{"id": "r9", "name": "x", "duration_days": bad}, good])
    assert reason in out["refused"]["r9"][0]
    assert [a["id"] for a in out["activities"]] == ["ok"]


@pytest.mark.parametrize("finish_of,day", [("b", 25), ("a", 10)])
def test_a_zero_duration_row_is_a_milestone_on_the_day_its_predecessor_ends(finish_of, day):
    from app.lib.schedule_rows import run_network
    rows = [{"id": "a", "name": "dig", "duration_days": fig(10)},
            {"id": "b", "name": "pour", "duration_days": fig(15), "predecessors": [{"id": "a"}]},
            {"id": "m", "name": "handover", "duration_days": fig(0), "predecessors": [{"id": finish_of}]}]
    out = build_from_rows(rows)
    assert out["refused"] == {}
    run_network(out["activities"])
    stone = next(a for a in out["activities"] if a["id"] == "m")
    assert (stone["duration_days"], stone["early_start_day"], stone["early_finish_day"]) == (0, day, day)
    # zero is a milestone only for a duration: a zero quantity is still refused
    bad = build_from_rows([{**qrow("q", 100, 0.5, 2, 10), "quantity": fig(0)}])
    assert "quantity is not a positive number" in bad["refused"]["q"][0]


@pytest.mark.parametrize("figure", [fig(6, label="clause 4"), fig(6, assumed=True, reason="no data")])
def test_a_stated_duration_with_a_basis_is_built(figure):
    out = build_from_rows([{"id": "s", "name": "survey", "duration_days": figure}])
    assert out["refused"] == {} and out["activities"][0]["duration_days"] == 6


@pytest.mark.parametrize("row", [
    {"id": "n", "name": "no route"},
    {"id": "n", "name": "both", "duration_days": fig(3), **{k: v for k, v in qrow("n", 1, 1, 1, 8).items()
                                                          if k in ("quantity", "norm", "crew", "shift_hours")}},
    {"id": "n", "name": "half", "quantity": fig(10)},
])
def test_a_row_without_exactly_one_duration_route_is_refused(row):
    assert "n" in build_from_rows([row])["refused"]


@pytest.mark.parametrize("label,other", [("read in doc A", "user said"), ("company norms", "site record")])
def test_basis_is_open_labels_grouped_assumed_counted_largest_first(label, other):
    rows = [qrow("a", 100, 1, 1, 8), {"id": "b", "name": "b", "duration_days": fig(2, label=other)},
            {"id": "c", "name": "c", "duration_days": fig(3, assumed=True, reason="none found")}]
    for key in ("quantity", "crew", "shift_hours"):
        rows[0][key]["basis"] = {"label": label}
    rows[0]["norm"]["basis"] = {"assumed": True, "reason": "no norm in docs"}
    out = build_from_rows(rows)
    assert out["basis_counts"] == {"assumed": 2, label: 3, other: 1}
    assert [a["row"] for a in out["assumed_figures"]] == ["a", "c"]


@pytest.mark.parametrize("row", [{"id": "", "name": "x", "duration_days": fig(1)},
                                 {"id": "q", "name": " ", "duration_days": fig(1)}])
def test_a_row_without_id_or_name_is_refused(row):
    out = build_from_rows([row])
    assert out["activities"] == [] and "id and a name" in list(out["refused"].values())[0][0]


@pytest.mark.parametrize("start,finish", [("2027-01-04", "2027-01-11"), ("2027-02-01", "2027-02-08")])
def test_start_date_dates_the_network(start, finish):
    acts = build_from_rows([{"id": "a", "name": "a", "duration_days": fig(5)}])["activities"]
    run_network(acts, start, WorkCalendar(work_weekdays=[0, 1, 2, 3, 4]))  # a declared Mon-Fri week
    assert (acts[0]["early_start_date"], acts[0]["early_finish_date"]) == (start, finish)


def test_a_start_without_a_declared_week_gives_working_days_and_asks_for_the_week():
    acts = build_from_rows([{"id": "a", "name": "a", "duration_days": fig(5)}])["activities"]
    summary = run_network(acts, "2027-01-04")
    assert "early_start_date" not in acts[0] and summary["total_duration_days"] == 5
    assert "need the project's working week" in summary["dates_not_given"]


@pytest.mark.parametrize("preds,refused", [(("x",), {"b"}), ((), set())])
def test_a_row_whose_predecessor_is_not_built_is_refused(preds, refused):
    rows = [{"id": "a", "name": "a", "duration_days": fig(2)},
            {"id": "b", "name": "b", "duration_days": fig(2), "predecessors": [{"id": p} for p in preds]}]
    assert set(build_from_rows(rows)["refused"]) == refused


@pytest.mark.parametrize("lag,finish", [(0, 5), (3, 8)])
def test_network_uses_the_links_type_and_lag(lag, finish):
    rows = [{"id": "a", "name": "a", "duration_days": fig(2)},
            {"id": "b", "name": "b", "duration_days": fig(3),
             "predecessors": [{"id": "a", "type": "FS", "lag_days": lag}]}]
    acts = build_from_rows(rows)["activities"]
    assert run_network(acts)["total_duration_days"] == finish


@pytest.mark.parametrize("staged,incoming,expected", [
    ("abc", [("b", 2), ("d", 1)], [("a", 1), ("b", 2), ("c", 1), ("d", 1)]),
    ("a", [("b", 1), ("c", 1)], [("a", 1), ("b", 1), ("c", 1)]),
])
def test_merge_adds_new_ids_and_replaces_same_ids_in_place_leaving_others_equal(staged, incoming, expected):
    out = merge_rows([{"id": i, "v": 1} for i in staged], [{"id": i, "v": v} for i, v in incoming])
    assert [(r["id"], r["v"]) for r in out] == expected


# --- the public tool path: several calls add to the staged rows by id ---
import asyncio  # noqa: E402

from app.agents.core.tool_registry import ToolCall  # noqa: E402
from app.agents.hats.planning.tools import handle_generate_wbs  # noqa: E402


def _call(conv, args, message="contract data: time for completion?"):
    # The message would trip the wording gates; the row path must not read it.
    return asyncio.run(handle_generate_wbs(ToolCall(
        agent=None, name="generate_wbs", args=args, conversation_id=conv, user_message=message)))


@pytest.mark.parametrize("conv", ["ws-p1-1700000000001", "ws-p2-1700000000002"])
def test_second_call_adds_rows_to_the_staged_programme(conv, tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    first = _call(conv, {"rows": [{"id": "a", "name": "a", "duration_days": fig(2)}]})
    assert first["ok"] and first["result"]["summary"]["total_duration_days"] == 2
    second = _call(conv, {"rows": [{"id": "b", "name": "b", "duration_days": fig(5),
                                    "predecessors": [{"id": "a"}]}]})
    assert second["result"]["rows_built"] == 2
    assert second["result"]["summary"]["total_duration_days"] == 7
    fresh = _call(conv, {"mode": "new", "rows": [{"id": "c", "name": "c", "duration_days": fig(4)}]})
    assert fresh["result"]["rows_built"] == 1


@pytest.mark.parametrize("rows,built", [
    ([{"id": "a", "name": "a", "duration_days": {"value": 2}}], 0),
    ([{"id": "a", "name": "a", "duration_days": {"value": 2}},
      {"id": "b", "name": "b", "duration_days": fig(2)}], 1),
])
def test_tool_names_refused_rows_and_still_builds_the_rest(rows, built, tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    out = _call("ws-p3-1700000000003", {"rows": rows})
    assert out["ok"] is bool(built) and out["result"]["rows_built"] == built
    assert "a" in out["result"]["refused"]


def test_rows_not_a_list_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    for bad in ({"id": "a"}, "a"):
        out = _call("ws-p4-1700000000004", {"rows": bad})
        assert out["ok"] is False and out["result"]["error"] == "rows must be a list"
        out = _call("ws-p4-1700000000004", {"changes": bad})
        assert out["ok"] is False and out["result"]["error"] == "changes must be a list"


# --- A later-turn change: the model sends which rows, which figure, the new value ---
import json  # noqa: E402

from app.lib.schedule_rows import apply_changes  # noqa: E402


@pytest.mark.parametrize("new_norm,days", [(1.0, 5), (0.25, 2)])
def test_a_change_replaces_one_figure_marks_it_by_user_and_leaves_other_rows_equal(new_norm, days):
    staged = [qrow("a", 100, 0.5, 2, 10), qrow("b", 40, 2.0, 1, 8)]
    before_b = json.dumps(staged[1], sort_keys=True)
    rows, applied, problems = apply_changes(staged, [{"rows": ["a"], "figure": "norm", "value": new_norm,
                                                      "label": "user rate for zone 2"}])
    assert problems == [] and applied == [{"row": "a", "figure": "norm", "old": 0.5, "new": new_norm}]
    assert rows[1] is staged[1] and json.dumps(rows[1], sort_keys=True) == before_b
    assert staged[0]["norm"]["value"] == 0.5  # the staged row is not mutated
    assert rows[0]["norm"]["unit"] == "mh_per_unit"  # the unit stays when the change names none
    assert rows[0]["norm"]["basis"] == {"by_user": True, "label": "user rate for zone 2"}
    built = build_from_rows(rows)
    assert built["activities"][0]["duration_days"] == days
    assert built["basis_counts"]["by_user"] == 1 and built["basis_counts"]["read in doc A"] == 7


@pytest.mark.parametrize("change,problem", [
    ({"rows": ["zz"], "figure": "crew", "value": 3}, "row zz is not on the staged schedule"),
    ({"rows": ["a"], "figure": "rate", "value": 3}, "figure must be one of"),
    ({"rows": [], "figure": "crew", "value": 3}, "name the rows"),
    ({"figure": "crew", "value": 3}, "name the rows"),
    ("crew 3", "name the rows"),
])
def test_a_change_that_names_no_staged_row_or_no_known_figure_changes_nothing(change, problem):
    staged = [qrow("a", 100, 0.5, 2, 10)]
    rows, applied, problems = apply_changes(staged, [change])
    assert applied == [] and rows[0] is staged[0]
    assert len(problems) == 1 and problem in problems[0]


@pytest.mark.parametrize("value", [0, -2, True, "5", None, float("nan"), float("inf"), float("-inf")])
def test_a_changed_value_that_is_not_a_positive_number_is_refused_and_the_row_kept(value):
    staged = [qrow("a", 100, 0.5, 2, 10)]
    rows, applied, problems = apply_changes(staged, [{"rows": ["a"], "figure": "crew", "value": value}])
    assert applied == [] and rows[0] is staged[0]
    assert len(problems) == 1 and problems[0].startswith(f"row a (crew to {value}) was refused: crew is not")
    assert build_from_rows(rows)["refused"] == {}


@pytest.mark.parametrize("bad_row,good_row,bad_value", [("a", "b", -1), ("b", "a", 0)])
def test_only_the_row_a_change_would_break_is_refused_the_other_row_changes(bad_row, good_row, bad_value):
    staged = [qrow("a", 100, 0.5, 2, 10), qrow("b", 40, 2.0, 1, 8)]
    rows, applied, problems = apply_changes(staged, [
        {"rows": [bad_row], "figure": "norm", "value": bad_value},
        {"rows": [good_row], "figure": "crew", "value": 4},
        {"rows": [bad_row], "figure": "crew", "value": 3},
    ])
    assert applied == [{"row": good_row, "figure": "crew", "old": staged[[r["id"] for r in staged].index(good_row)]
                        ["crew"]["value"], "new": 4}]
    i = [r["id"] for r in staged].index(bad_row)
    assert rows[i] is staged[i]
    # one line for the refused row, naming both of its asked figures
    assert len(problems) == 1
    assert problems[0].startswith(f"row {bad_row} (norm to {bad_value}, crew to 3) was refused: norm is not")
    assert build_from_rows(rows)["refused"] == {}


@pytest.mark.parametrize("crews,peak", [((2, 3), 5), ((4, 1), 5), ((2, 7), 9)])
def test_peak_crew_is_the_concurrent_headcount_of_the_rows(crews, peak):
    acts = build_from_rows([qrow("a", 40, 1.0, crews[0], 8), qrow("b", 40, 1.0, crews[1], 8)])["activities"]
    assert run_network(acts)["peak_crew"] == peak


@pytest.mark.parametrize("crews,peak", [((2, 3), 3), ((5, 1), 5)])
def test_peak_crew_follows_the_links_and_a_row_without_crew_is_not_counted(crews, peak):
    rows = [qrow("a", 40, 1.0, crews[0], 8), qrow("b", 40, 1.0, crews[1], 8, preds=("a",)),
            {"id": "c", "name": "c", "duration_days": fig(3)}]
    out = run_network(build_from_rows(rows)["activities"])
    assert out["peak_crew"] == peak  # a then b: never on site together; c has no crew
    assert out["crew_not_counted"] == ["c"]


@pytest.mark.parametrize("conv,new_crew,new_days,new_peak", [
    ("ws-p5-1700000000005", 4, 2 + 5, 4),   # a: 48 mh / (4 x 8) = 1.5 -> 2 d
    ("ws-p6-1700000000006", 1, 6 + 5, 1),   # a: 48 mh / (1 x 8) = 6 d; b has crew 1
])
def test_tool_change_reports_old_and_new_figure_finish_and_peak(conv, new_crew, new_days, new_peak,
                                                                tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    rows = [qrow("a", 48, 1.0, 2, 8), qrow("b", 40, 1.0, 1, 8, preds=("a",))]  # a 3 d, b 5 d
    first = _call(conv, {"rows": rows, "start_date": "2027-01-04", "work_weekdays": [6, 0, 1, 2, 3]})
    assert first["result"]["summary"]["total_duration_days"] == 8
    assert first["result"]["summary"]["peak_crew"] == 2
    out = _call(conv, {"changes": [{"rows": ["a"], "figure": "crew", "value": new_crew}]})
    ch = out["result"]["change"]
    assert ch["figures"] == [{"row": "a", "figure": "crew", "old": 2, "new": new_crew}]
    assert ch["total_duration_days"] == {"old": 8, "new": new_days}
    assert ch["peak_crew"] == {"old": 2, "new": new_peak}
    assert ch["project_finish"]["old"] == first["result"]["summary"]["project_finish"]
    assert ch["project_finish"]["new"] is not None  # the staged start date is kept
    assert out["result"]["basis_counts"]["by_user"] == 1


def test_tool_change_with_nothing_staged_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    for conv in ("ws-p7-1700000000007", "ws-p8-1700000000008"):
        out = _call(conv, {"changes": [{"rows": ["a"], "figure": "crew", "value": 2}]})
        assert out["ok"] is False and "no staged schedule" in out["result"]["error"]


@pytest.mark.parametrize("heads", [float("nan"), float("inf")])
def test_a_crew_day_norm_with_non_finite_heads_is_refused(heads):
    _, _, problems = row_duration(qrow("a", 10, 5, 2, 8, unit="output_per_crew_day", heads=heads))
    assert problems and "heads" in problems[0]


@pytest.mark.parametrize("lag,ok", [(float("nan"), False), ("2", False), (True, False), (2, True), (-1, True)])
def test_a_link_lag_that_is_not_a_number_refuses_the_row_not_the_call(lag, ok):
    rows = [qrow("a", 40, 1.0, 1, 8), {**qrow("b", 40, 1.0, 1, 8), "predecessors": [{"id": "a", "lag_days": lag}]}]
    built = build_from_rows(rows)
    assert ("b" in built["refused"]) is (not ok) and len(built["activities"]) == (2 if ok else 1)


@pytest.mark.parametrize("qty,norm,shift,days,mh", [(3, 0.1, 0.3, 1, 0.3), (900, 1.1, 9.9, 100, 990.0)])
def test_float_noise_in_the_manhours_does_not_add_a_day(qty, norm, shift, days, mh):
    assert row_duration(qrow("a", qty, norm, 1, shift))[:2] == (days, mh)


# --- wants_rows / schedule_from_rows: the door's own entry -------------------

@pytest.mark.parametrize("args", [{"rows": []}, {"changes": [{"rows": ["a"]}]}])
def test_wants_rows_on_rows_or_changes(args):
    assert wants_rows(args) is True


@pytest.mark.parametrize("args", [{}, {"brief": "qx", "rows": None}, "rows", None])
def test_wants_rows_not_on_a_brief_a_null_or_a_non_dict(args):
    assert wants_rows(args) is False


def _door_row(rid, days, preds=()):
    return {"id": rid, "name": f"work {rid}",
            "duration_days": {"value": days, "basis": {"label": "stated by the user"}},
            "predecessors": [{"id": p} for p in preds]}


@pytest.mark.parametrize("rows,days", [
    ([_door_row("a", 3)], 3),
    ([_door_row("a", 3), _door_row("b", 4, ["a"])], 7),
])
def test_schedule_from_rows_builds_and_stages_on_the_conversation(monkeypatch, tmp_path, rows, days):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    out = schedule_from_rows({"rows": rows, "mode": "new"}, "ws-p9-1700000000005")
    assert out["status"] == "success", out
    assert len(out["activities"]) == len(rows)
    assert max(a["early_finish_day"] for a in out["activities"]) == days
    # A second call adds by id to what is staged: one more row, not a restart.
    more = schedule_from_rows({"rows": [_door_row("z", 1)]}, "ws-p9-1700000000005")
    assert {a["id"] for a in more["activities"]} == {r["id"] for r in rows} | {"z"}


@pytest.mark.parametrize("bad", ["qx", {"id": "a"}])
def test_schedule_from_rows_refuses_rows_that_are_not_a_list(monkeypatch, tmp_path, bad):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    out = schedule_from_rows({"rows": bad}, "ws-p9-1700000000006")
    assert out["status"] == "error" and "activities" not in out


@pytest.mark.parametrize("conv,week,finish", [
    ("ws-p11-1700000000011", [6, 0, 1, 2, 3], "2027-01-12"),  # Sunday to Thursday
    ("ws-p12-1700000000012", [0, 1, 2, 3, 4], "2027-01-13"),  # Monday to Friday
])
def test_schedule_from_rows_dates_the_rows_on_the_declared_week(monkeypatch, tmp_path,
                                                                conv, week, finish):
    # 7 working days from Sunday 2027-01-03: the engine's finish is the
    # working day after the 7th worked day, on the declared week (M16 guard).
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    out = schedule_from_rows(
        {"rows": [_door_row("a", 7)], "mode": "new",
         "start_date": "2027-01-03", "work_weekdays": week}, conv)
    assert out["status"] == "success", out
    assert out["summary"]["project_finish"] == finish
    assert out["summary"]["work_weekdays"] == week
