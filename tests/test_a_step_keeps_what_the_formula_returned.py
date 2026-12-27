"""A step keeps everything the formula returned, and names what it cannot hold.

The step's own result stays as it is. Beside it go ``also`` (the run's other
figures and dates, read by a later step as ``s1.<name>``), ``says`` (what the
run said in words: texts and yes/no, never a number) and ``not_kept`` (the
name of everything else it returned). Nothing the run returned disappears.
Every figure here is invented; the model is scripted.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from app.agents import citation_provenance as cp
from app.agents import provenance_trail as pt
from app.agents.driver import sheet as ws


def _sheet(plan, givens=()):
    work, problems = ws.apply_update(ws.new_sheet("t1", ""), {"givens": list(givens), "plan": plan})
    assert problems == []
    return work


def _ran(entry, inputs, output="", then=()):
    plan = [{"id": "s1", "entry": entry, "inputs": inputs, **({"output": output} if output else {})}, *then]
    work = ws.run_step(_sheet(plan), "s1", "c1")
    for step in then:
        work = ws.run_step(work, step["id"], "c2")
    return work


def _step(work, sid="s1"):
    return next(s for s in work["steps"] if s["id"] == sid)


def _numbers(value):
    if isinstance(value, dict):
        return [n for v in value.values() for n in _numbers(v)]
    if isinstance(value, list):
        return [n for v in value for n in _numbers(v)]
    return [value] if isinstance(value, (int, float)) and not isinstance(value, bool) else []


# -- the verdicts the seat swap found dropped ----------------------------------

@pytest.mark.parametrize("bac,ev,pv,ac,cost", [
    (1754504456.25, 68776574.685, 302827469.14875, 82000000, "OVER BUDGET"),
    (1000000, 300000, 250000, 240000, "UNDER BUDGET"),
])
def test_an_earned_value_step_says_its_cost_verdict(bac, ev, pv, ac, cost):
    step = _step(_ran("formula:calculate_evm", {"bac": bac, "ev": ev, "pv": pv, "ac": ac}))
    assert step["status"] == "done"
    assert step["says"]["status"]["cost"] == cost
    # The figures stay on the step as they were: CPI is EV / AC.
    held = {r["name"]: r["value"] for r in ws._held_values(step)}
    assert held["CPI"] == pytest.approx(ev / ac, abs=1e-3)  # the formula rounds to 3 places
    assert _numbers(step["says"]) == []


@pytest.mark.parametrize("probability,impact,band", [(4, 5, "RED"), (2, 2, "GREEN")])
def test_a_risk_steps_band_is_under_says(probability, impact, band):
    step = _step(_ran("formula:score_risk", {"probability": probability, "impact": impact}))
    assert step["result"] == {"name": "score", "value": float(probability * impact), "unit": "-"}
    assert step["says"]["band"] == band
    assert "band" not in step.get("not_kept", [])
    assert _numbers(step["says"]) == []


@pytest.mark.parametrize("start,end,off,both", [
    ("2025-08-24", "2025-10-02", "friday", 40), ("2026-01-04", "2026-03-01", "saturday", 57)])
def test_a_calendar_steps_count_of_both_dates_is_held_and_read_by_a_later_step(start, end, off, both):
    later = {"id": "s2", "entry": "formula:calendar_date_step",
             "inputs": {"start_date": start, "amount": "s1.days_counting_both_dates", "period_unit": "day"}}
    work = _ran("formula:calendar_date_step", {"start_date": start, "end_date": end, "weekdays_off": off},
                then=[later])
    first = _step(work)
    assert first["result"]["name"] == "elapsed_days"
    assert {"name": "days_counting_both_dates", "value": float(both), "unit": "d"} in first["also"]
    assert _step(work, "s2")["status"] == "done"
    assert _step(work, "s2")["inputs"]["amount"] == both


@pytest.mark.parametrize("start,end", [("2025-08-24", "2025-10-02"), ("2026-01-04", "2026-03-01")])
def test_a_bare_step_id_is_still_the_steps_own_result(start, end):
    work = _ran("formula:calendar_date_step", {"start_date": start, "end_date": end, "weekdays_off": "friday"})
    first = _step(work)
    assert first["also"]
    held, problem = ws._fetch(work, {}, "s1")
    assert (held, problem) == ({"value": first["result"]["value"], "unit": "d"}, "")


@pytest.mark.parametrize("wanted", ["s1.days_between", "s1.weekends"])
def test_a_name_held_nowhere_is_refused_with_every_name_the_step_holds(wanted):
    work = _ran("formula:calendar_date_step",
                {"start_date": "2025-08-24", "end_date": "2025-10-02", "weekdays_off": "friday"})
    held, problem = ws._fetch(work, {}, wanted)
    assert held is None
    assert f"keeps no figure named {wanted[3:]!r}" in problem
    for name in ("elapsed_days", "days_counting_both_dates", "working_days", "elapsed_weeks"):
        assert f"s1.{name}" in problem


# -- what a run says, and what it returned that is held nowhere ---------------

@pytest.mark.parametrize("length", [ws.SAID_CHARS + 1, ws.SAID_CHARS * 3])
def test_a_long_text_is_carried_cut_and_marked(length):
    said, left = ws._said({"note": "word " * (length // 5 + 1)}, [], {})
    assert len(said["note"]) <= ws.SAID_CHARS and said["note"].endswith("…")
    assert left == []


@pytest.mark.parametrize("text", ["short note", "x" * ws.SAID_CHARS])
def test_a_text_within_the_length_is_carried_whole(text):
    assert ws._said({"note": f"  {text} "}, [], {})[0] == {"note": text}


@pytest.mark.parametrize("verdict,number", [("OVER BUDGET", 0.84), ("ON TRACK", 1.02)])
def test_a_record_gives_its_verdict_and_names_its_number(verdict, number):
    said, left = ws._said({"status": {"cost": verdict, "index": number, "late": True}}, [], {})
    assert said == {"status": {"cost": verdict, "late": True}}
    assert left == ["status.index"]


@pytest.mark.parametrize("items", [["check the lap", "check the cover"], ["one", "two", "three", "four"]])
def test_a_list_of_short_texts_is_carried_item_by_item(items):
    said, left = ws._said({"checks": items}, [], {})
    assert said == {"checks": items} and left == []


@pytest.mark.parametrize("items", [["a"] * (ws.SAID_ITEMS + 1), ["lap", 40, "cover"]])
def test_a_long_list_or_a_list_with_a_number_is_named(items):
    said, left = ws._said({"checks": items}, [], {})
    assert said == {} and left == ["checks"]


@pytest.mark.parametrize("table", [[{"item": "C30", "qty": 12.5}], {"rows": [[1, 2], [3, 4]]}])
def test_a_table_is_named_and_held_nowhere_else(table):
    spec = SimpleNamespace(outputs={"total": "m3", "breakdown": "-"}, main_output="total")
    result = {"total": 9.0, "breakdown": table}
    also = ws._also(spec, result, {}, ["total"])
    said, left = ws._said(result, ["total", *(h["name"] for h in also)], {})
    assert also == [] and "breakdown" not in said
    assert left == (["breakdown"] if isinstance(table, list) else ["breakdown.rows"])


@pytest.mark.parametrize("absent", [None, {}, [], "   "])
def test_absence_is_neither_carried_nor_named(absent):
    assert ws._said({"note": absent, "verdict": "PASS"}, [], {}) == ({"verdict": "PASS"}, [])


@pytest.mark.parametrize("given,returned,carried", [("C30", "C40", True), ("C30", "C30", False)])
def test_an_output_named_like_an_input_is_carried_only_when_it_changed(given, returned, carried):
    said, left = ws._said({"grade": returned}, [], {"grade": given})
    assert said == ({"grade": returned} if carried else {}) and left == []


@pytest.mark.parametrize("units", [("currency", "SAR"), ("m3", "m3")])
def test_an_also_figure_takes_the_steps_currency_as_a_kept_one_does(units):
    assert ws._in_currency(units[0], "SAR") == units[1]
    assert ws._in_currency(None, "SAR") is None


# -- the source of a figure taken from an "also" value ---------------------------

@pytest.mark.parametrize("start,end,off", [("2025-08-24", "2025-10-02", "friday"),
                                           ("2026-01-04", "2026-03-01", "saturday")])
def test_a_figure_from_an_also_value_has_the_formula_as_its_source(start, end, off):
    messages = [{"role": "user", "content": f"From {start} to {end}, with {off} off: how many days?"}]
    givens = [{"id": "g1", "what": "start", "value": start, "unit": "date", "source": "user"},
              {"id": "g2", "what": "end", "value": end, "unit": "date", "source": "user"}]
    plan = [{"id": "s1", "entry": "formula:calendar_date_step",
             "inputs": {"start_date": "g1", "end_date": "g2", "weekdays_off": off}}]
    work = ws.mark_given(_sheet(plan, givens), cp.given_check(messages), cp.origin_check(messages))
    work = ws.run_step(work, "s1", "c1")
    step = _step(work)
    both = next(r["value"] for r in step["also"] if r["name"] == "days_counting_both_dates")
    kept = step["result"]["value"]
    for figure in (both, kept):
        (mark,) = cp.figure_marks([f"That is {int(figure)} days."], messages, work)
        assert (mark["source"], mark["formula"], mark["step"]) == (
            pt.SOURCE_CALCULATOR, "formula:calendar_date_step", "s1")
    assert {"step": "s1", "name": "days_counting_both_dates", "value": both} in [
        {k: row[k] for k in ("step", "name", "value")} for row in ws.code_results(work)]


# -- what the model reads back ------------------------------------------------

@pytest.mark.parametrize("bac,ev,pv,ac,cost", [
    (1754504456.25, 68776574.685, 302827469.14875, 82000000, "OVER BUDGET"),
    (1000000, 300000, 250000, 240000, "UNDER BUDGET"),
])
def test_the_run_step_reply_to_the_model_holds_also_says_and_not_kept(monkeypatch, tmp_path, bac, ev, pv, ac, cost):
    from app.agents.driver import llm, loop, trace_store
    from app.agents.runtime import Agent
    from tests.lane5_core_support import install_driver_stream

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("DRIVER_MODE", raising=False)
    install_driver_stream(monkeypatch)
    trace_store.forget_held()

    def call(name, args, cid):
        return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

    replies = [
        {"content": "", "tool_calls": [call("sheet_update", {"plan": [{
            "id": "s1", "entry": "formula:calculate_evm", "output": "CPI",
            "inputs": {"bac": bac, "ev": ev, "pv": pv, "ac": ac}}]}, "c1")]},
        {"content": "", "tool_calls": [call("run_step", {"step": "s1"}, "c2")]},
        {"content": "Worked."},
    ]
    seen = []

    async def fake_call(agent, messages, offered, model="", timeout=120.0):
        seen.append([dict(m) for m in messages])
        return {"status": "success", "message": replies.pop(0)}

    monkeypatch.setattr(llm, "call", fake_call)

    async def go():
        agent = Agent(name="sheet-probe", description="probe", system_prompt="", allowed_blocks=[])
        return [e async for e in loop.stream(agent, user_message="how is the job doing", conversation_id="ws-p1-1",
                                             project_id=None, sheet_mode=True)]

    asyncio.run(go())
    trace_store.forget_held()
    (reply,) = [json.loads(m["content"]) for m in seen[-1] if m.get("role") == "tool" and m.get("tool_call_id") == "c2"]
    step = reply["step"]
    assert step["result"]["name"] == "CPI"
    assert {"SPI", "CV", "SV", "EAC", "ETC", "VAC"} <= {h["name"] for h in step["also"]}
    assert step["says"]["status"]["cost"] == cost
    assert step["not_kept"]
    assert _numbers(step["says"]) == []
