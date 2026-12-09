"""The S1 door: a programme from the model's own rows, every figure with a basis."""
import pytest

from app.lib.schedule_rows import build_from_rows, merge_rows, row_duration, run_network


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
    ({"value": 0, "basis": {"label": "doc"}}, "positive"),
    ({"value": True, "basis": {"label": "doc"}}, "positive"),
])
def test_a_figure_without_a_usable_basis_is_refused_by_row(bad, reason):
    good = {"id": "ok", "name": "kept", "duration_days": fig(4)}
    out = build_from_rows([{"id": "r9", "name": "x", "duration_days": bad}, good])
    assert reason in out["refused"]["r9"][0]
    assert [a["id"] for a in out["activities"]] == ["ok"]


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
    run_network(acts, start)
    assert (acts[0]["early_start_date"], acts[0]["early_finish_date"]) == (start, finish)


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
        assert out["ok"] is False and "must be a list" in out["result"]["error"]
