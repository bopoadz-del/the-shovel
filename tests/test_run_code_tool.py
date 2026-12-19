"""The sandbox as a tool the model calls (``run_code``).

The model's own code and values go in; what the code bound to ``result`` and
what it printed come out, or the code's own error. The tool adds no figure,
opens no file, and says every time that the working is not a checked
calculator's.
"""
import asyncio

import pytest

from app.agents.base import code_runner as cr
from app.agents.core import tool_registry as tr


def _run(args):
    call = tr.ToolCall(agent=None, name=cr.NAME, args=args)
    return asyncio.new_event_loop().run_until_complete(cr.handle_run_code(call))


def test_the_model_is_offered_the_sandbox_on_the_driver_path():
    assert cr.NAME in tr.driver_tools()


@pytest.mark.parametrize("rows, total", [
    ([{"qty": 12, "rate": 3.5}, {"qty": 4, "rate": 10}], 82.0),
    ([{"qty": 7, "rate": 2}, {"qty": 1, "rate": 0.25}, {"qty": 3, "rate": 100}], 314.25),
])
def test_a_sum_over_given_rows_is_the_codes_own_sum(rows, total):
    out = _run({"code": "result = sum(r['qty'] * r['rate'] for r in rows)", "values": {"rows": rows}})
    assert out["ok"] is True
    assert out["result"]["result"] == total
    assert "not a checked calculator" in out["result"]["note"]
    assert [(s.what, s.figure) for s in cr.code_statement(out)] == [("result", total)]


@pytest.mark.parametrize("start, days, day, weekday", [
    ((2027, 1, 4), 45, "2027-02-18", "Thursday"),
    ((2026, 2, 27), 3, "2026-03-02", "Monday"),
])
def test_a_date_is_worked_and_what_is_printed_comes_back(start, days, day, weekday):
    out = _run({"code": ("import datetime\n"
                         "d = datetime.date(y, m, dd) + datetime.timedelta(days=n)\n"
                         "print(d.strftime('%A'))\n"
                         "result = d.isoformat()"),
                "values": {"y": start[0], "m": start[1], "dd": start[2], "n": days}})
    assert out["result"]["result"] == day
    assert out["result"]["printed"].strip() == weekday
    assert cr.code_statement(out) == []      # a date states no figure


def test_an_object_of_numbers_states_each_by_its_own_key():
    out = _run({"code": "result = {'total': a + b, 'share': a / (a + b)}", "values": {"a": 30, "b": 90}})
    assert out["result"]["result"] == {"total": 120, "share": 0.25}
    assert [(s.what, s.figure) for s in cr.code_statement(out)] == [("total", 120.0), ("share", 0.25)]


@pytest.mark.parametrize("code, error_type, said", [
    ("x = 1 / 0", "ZeroDivisionError", "division by zero"),
    ("result = total_cost * 2", "NameError", "total_cost"),
    ("import os\nresult = os.getcwd()", "ImportError", "blocked by the sandbox"),
    ("result = open('notes.txt').read()", "NameError", "open"),
])
def test_the_codes_own_error_comes_back_and_nothing_is_stated(code, error_type, said):
    out = _run({"code": code})
    assert out["ok"] is False
    assert out["result"]["error_type"] == error_type and said in out["result"]["error"]
    assert cr.code_statement(out) == []


@pytest.mark.parametrize("args, said", [
    ({"code": "y = 5"}, "assigned nothing to result"),
    ({"code": ""}, "provide code"),
    ({}, "provide code"),
    ({"code": "result = 1", "values": [1, 2]}, "values is an object"),
    ({"code": "result = 1", "values": {"unit rate": 4}}, "unit rate"),
])
def test_a_call_the_tool_cannot_run_says_which_input(args, said):
    out = _run(args)
    assert out["ok"] is False and said in out["result"]["error"]


def test_a_run_that_does_not_end_is_stopped(monkeypatch):
    monkeypatch.setattr(cr, "TIME_LIMIT_S", 1)
    out = _run({"code": "while True:\n    pass"})
    assert out["ok"] is False and out["result"]["error_type"] == "TimeoutError"


@pytest.mark.parametrize("length", [cr.OUTPUT_CHARS + 500, cr.OUTPUT_CHARS + 1])
def test_long_printed_output_is_cut_and_says_by_how_much(length):
    out = _run({"code": "print('x' * n)\nresult = n", "values": {"n": length}})
    assert len(out["result"]["printed"]) == cr.OUTPUT_CHARS
    assert out["result"]["printed_cut_chars"] == length + 1 - cr.OUTPUT_CHARS   # the newline print adds


def test_a_value_json_cannot_carry_comes_back_as_its_text():
    out = _run({"code": "import decimal\nresult = [decimal.Decimal('1.10') + decimal.Decimal('2.20')]"})
    assert out["result"]["result"] == ["3.30"]
