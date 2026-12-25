"""The parts every drafted document is printed from: a fact is the one given, by
name, and what nobody gave is "not given". Every value is invented."""
from datetime import date
from types import SimpleNamespace

import pytest

from app.agents.core.tool_registry import ToolCall
from app.agents.hats.commercial.tools import handle_cash_flow_forecast
from app.agents.hats.qaqc.tools import handle_commissioning_checklist
from app.containers.construction import ConstructionContainer
from app.containers.construction.given import NOT_GIVEN, as_list, first_given, is_given, printed, the_rest
from app.containers.construction.schedule import _date_of, _months_after, _whole_months
from app.core.cm_domain_status import panels_to_domain_status


@pytest.mark.parametrize("value, given", [(None, False), ("", False), ([], False), ({}, False),
                                          (0, True), (False, True), ("x", True), ([0], True)])
def test_a_zero_and_a_no_are_given_and_an_empty_place_is_not(value, given):
    assert is_given(value) is given
    assert as_list(value) == ([] if not given else value if isinstance(value, list) else [value])


@pytest.mark.parametrize("first, second, found", [({"a": 3}, {"a": 4}, 3), ({"b": 5}, {"a": 4}, 5),
                                                  ({"a": ""}, {"a": 4}, 4), ("text", {"a": 0}, 0), ({}, None, None)])
def test_the_first_value_given_under_any_name_source_by_source(first, second, found):
    assert first_given(("a", "b"), first, second) == found
    assert printed({"Shown": ("a", "b")}, first, second) == {"Shown": NOT_GIVEN if found is None else found}


@pytest.mark.parametrize("row, rest", [({"a": 1, "c": 2, "d": ""}, {"c": 2}), ({"b": 1, "e": False}, {"e": False})])
def test_a_fact_with_no_place_of_its_own_is_still_printed(row, rest):
    assert the_rest(row, {"Shown": ("a",)}, {"Other": ("b",)}) == rest


@pytest.mark.parametrize("given, day", [("2041-03-31", date(2041, 3, 31)), ("2040-02-29T08:00", date(2040, 2, 29)),
                                        ("2041-02-29", None), ("2041-13-01", None), ("0000-01-01", None),
                                        ("31/03/2041", None), (None, None)])
def test_a_day_is_read_as_it_is_written_or_not_at_all(given, day):
    assert _date_of(given) == day


@pytest.mark.parametrize("start, months, end", [("2041-01-31", 1, date(2041, 2, 28)), ("2041-11-15", 14, date(2043, 1, 15)),
                                                ("2041-01-31", None, None), ("soon", 12, None)])
def test_a_period_after_a_day_ends_on_that_day_or_the_months_last(start, months, end):
    assert _months_after(start, months) == end


@pytest.mark.parametrize("given, months", [("12", 12), (6.0, 6), (True, None), ("a year", None), (None, None)])
def test_a_period_in_months_is_the_number_given(given, months):
    assert _whole_months(given) == months


@pytest.mark.parametrize("vo, days", [({"event_date": "2041-03-01", "notice_date": "2041-03-20"}, 19),
                                      ({"event_date": "2041-03-01", "notice_date": "2041-04-30"}, 60),
                                      ({"event_date": "2041-03-01"}, None), ({}, None)])
def test_the_days_to_a_notice_are_counted_and_no_period_is_assumed(vo, days):
    found = ConstructionContainer()._check_time_bar([], vo)
    assert found["days_elapsed"] == days and not any(c.isdigit() for c in found["note"])


@pytest.mark.parametrize("vo, risks", [({"notice_given": False}, 1), ({"notice_given": True}, 0), ({}, 0)])
def test_a_missing_notice_is_a_risk_only_when_it_was_said(vo, risks):
    assert len(ConstructionContainer()._identify_vo_risks(vo, {})) == risks


@pytest.mark.parametrize("start, months, month", [("2041-11-05", 3, "2042-02"), ("2041-01-05", 0, "2041-01")])
def test_a_month_of_the_forecast_is_counted_from_the_start_given(start, months, month):
    assert ConstructionContainer()._add_months(start, months) == month


@pytest.mark.parametrize("seen", [["issues_found", "unknown"], ["not judged", "issues_found", "issues_found"]])
def test_only_an_issue_that_was_found_is_a_safety_observation(seen):
    photos = [{"photo": f"p{i}", "safety_compliance": s, "detections": []} for i, s in enumerate(seen)]
    found = ConstructionContainer()._extract_safety_observations(photos)
    assert [o["photo"] for o in found] == [f"p{i}" for i, s in enumerate(seen) if s == "issues_found"]


@pytest.mark.parametrize("seen, confidence", [("rust on steel rebar", 0.61), ("peeling paint", 0.44)])
def test_a_workmanship_observation_is_what_the_camera_saw(seen, confidence):
    photos = [{"photo": "a.jpg", "detections": [{"class": seen, "confidence": confidence, "bbox": [0, 0, 1, 1]}]}]
    found = ConstructionContainer()._extract_quality_observations(photos)
    assert len(found) == 1 and seen in str(found[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("people, objects", [(4, ["pump"]), (0, [])])
async def test_a_photo_says_what_the_image_reader_said(monkeypatch, people, objects):
    c = ConstructionContainer()

    class Reader:
        async def execute(self, _data, _params):
            return {"result": {"objects": objects, "headcount": people}}
    monkeypatch.setattr(c, "_run_construction_detector", lambda path: {"detections": [], "detector": "unavailable"})
    monkeypatch.setattr(c, "get_dep", lambda name: Reader())
    seen = await c._analyze_site_photo("/x/site.jpg")
    assert seen["photo"] == "site.jpg" and seen["activities_detected"] == objects
    monkeypatch.setattr(c, "get_dep", lambda name: None)
    seen = await c._analyze_site_photo("/x/other.jpg")
    assert (seen["photo"], seen["activities_detected"], seen["headcount_estimate"], seen["safety_compliance"]) == (
        "other.jpg", [], None, "unknown")


def _tool(handler, name, args, blocks=("construction",)):
    return handler(ToolCall(agent=SimpleNamespace(allowed_blocks=list(blocks)), name=name, args=args, user_message=""))


@pytest.mark.asyncio
@pytest.mark.parametrize("months", [[100, 200, 300], [40, 60]])
async def test_a_cash_flow_is_the_months_given(monkeypatch, months):
    monkeypatch.setattr("app.dependencies.get_block_instance", lambda _n: ConstructionContainer())
    out = await _tool(handle_cash_flow_forecast, "cash_flow_forecast", {
        "monthly_values": months, "contract_value": sum(months), "duration_months": len(months)})
    assert out["ok"] is True and [m["monthly_value"] for m in out["result"]["s_curve_data"]] == months
    out = await _tool(handle_cash_flow_forecast, "cash_flow_forecast", {"monthly_values": months})
    assert out["ok"] is False and "contract_value" in out["result"]["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("handler, name", [(handle_cash_flow_forecast, "cash_flow_forecast"),
                                           (handle_commissioning_checklist, "commissioning_checklist")])
async def test_a_tool_the_agent_was_not_given_says_so(handler, name):
    out = await _tool(handler, name, {"systems": ["hvac"], "monthly_values": [1]}, blocks=())
    assert out["ok"] is False and "not in agent's allowed_blocks" in out["result"]["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("systems, known", [(["hvac", "lagoon"], "hvac"), (["plumbing", "a kiln"], "plumbing")])
async def test_a_system_the_general_list_does_not_hold_is_named_beside_the_one_it_does(systems, known):
    c = ConstructionContainer()
    out = await c.commissioning_checklist({}, {"systems": systems})
    assert {t["system"] for t in out["tests"]} == {known} and out["unrecognized_systems"] == [systems[1]]
    out = await c.commissioning_checklist({}, {"systems": systems[1:]})
    assert out["status"] == "error" and systems[1] in out["error"]
    out = await c.commissioning_checklist({}, {})
    assert out["status"] == "error" and out["error"].startswith("Name the system")


@pytest.mark.parametrize("junk", [None, "panel"])
def test_a_panel_that_is_no_panel_is_passed_over(junk):
    panels = [junk, {"type": "procurement", "data": {"procurement_list": [{"item": "x"}],
                                                     "critical_long_lead_items": [{"item": "x"}]}}]
    status = panels_to_domain_status(panels)
    # what was ordered early is listed; nobody said it is late
    assert status["procurement"]["status"] == "healthy" and status["procurement"]["high_risk"] == 0


# -- the last day to order takes off everything given before the need --------------------

@pytest.mark.parametrize("row, order_by, takes_off, leaves_out", [
    ({"lead_time_weeks": 22, "factory_test_days": 7, "delivery_days": 14, "required_date": "2030-05-20"},
     "2029-11-26", "lead time, factory test, delivery", "approval of the submittal: not given"),
    ({"lead_time_days": 160, "factory_test_days": 7, "delivery_days": 14, "approval_days": 15, "required_date": "2031-01-31"},
     "2030-07-19", "lead time, approval of the submittal, factory test, delivery", None),
    ({"lead_time_weeks": 4, "required_date": "2030-05-20"}, "2030-04-22", "lead time",
     "approval of the submittal, factory test, delivery: not given"),
])
async def test_the_last_day_to_order_takes_off_the_test_and_the_delivery(row, order_by, takes_off, leaves_out):
    from datetime import date

    out = await ConstructionContainer().procurement_list_generator({}, {"line_items": [{"description": "Pump", "quantity": 5, **row}]})
    item = out["procurement_list"][0]
    assert item["order_by"] == order_by and item["order_by_takes_off"] == takes_off
    assert item.get("order_by_leaves_out") == leaves_out
    before = (date.fromisoformat(row["required_date"]) - date.fromisoformat(order_by)).days
    assert before == row.get("lead_time_weeks", 0) * 7 + sum(v for k, v in row.items() if k.endswith("_days"))
    assert item["lead_time_weeks"] == row.get("lead_time_weeks", 22.86)


@pytest.mark.parametrize("late, early", [("2030-09-01", "2030-06-01"), ("2031-02-10", "2031-02-09")])
async def test_the_first_to_be_ordered_is_on_top_and_undated_items_follow(late, early):
    rows = [{"description": "no lead"}, {"description": "undated", "lead_time_weeks": 50},
            {"description": "late", "lead_time_weeks": 10, "required_date": late},
            {"description": "early", "lead_time_weeks": 10, "required_date": early}]
    out = await ConstructionContainer().procurement_list_generator({}, {"line_items": rows})
    assert [i["item"] for i in out["procurement_list"]] == ["early", "late", "undated", "no lead"]
    assert "order_by_takes_off" not in out["procurement_list"][2] and out["items_without_a_lead_time"] == ["no lead"]


@pytest.mark.parametrize("value", ["Read the limits in the inspection plan.", "Limits: clause 9 of the specification."])
def test_the_line_that_says_where_the_limits_are_is_printed_only_when_there_is_one(value):
    from app.agents.runtime import _format_commissioning_tool

    test = {"system": "fire_protection", "test": "flow", "standard": "S", "acceptance_criteria": "not given",
            "witness": "not given"}
    without = _format_commissioning_tool({"tests": [test]})
    assert without.endswith("limit: not given; witness: not given") and value not in without
    assert _format_commissioning_tool({"tests": [test], "limits_to_find": value}) == without + "\n\n" + value


@pytest.mark.parametrize("noc", ["NOC-7 of the harbour office", "NOC-12"])
def test_a_requisition_prints_the_permit_it_was_given_and_no_other(noc):
    from app.agents.runtime import _format_job_requisition

    asked = {"jr_number": "JR-3", "title": "Welders", "scope": "Pipe racks"}
    assert f"**NOC:** {noc}" in _format_job_requisition({**asked, "noc": noc}).splitlines()
    assert "NOC" not in _format_job_requisition(asked)
