"""Arithmetic and unit changes no calculator covers are the model's own working
(``run_code``), and an assumption is said to be one. The recorded turn: claims
month by month, an overdraft at a yearly rate, six unit changes refused by a
calculator that was never meant for them. Every figure below is invented."""
import asyncio
import json

import pytest

from app.agents import citation_provenance as cp
from app.agents import figure_sources
from app.agents.core import tool_registry
from app.agents.driver import llm, loop, sheet as ws, sources, tools
from app.agents.provenance_trail import SOURCE_CALCULATOR, SOURCE_OWN
from tests.test_driver_mode import _agent, _call, _no_retrieval

OWN_TOOL = "syn_own_code"


@pytest.fixture(autouse=True)
def own_tool():
    """A second tool with the declaration: nothing is keyed on a tool's name."""
    @tool_registry.tool(OWN_TOOL, owner="base", display_name="Synthetic working", stores=False,
                        kind="computed", statement=lambda r: [], own_working=True)
    async def handler(call):
        return {}
    yield
    tool_registry._TOOLS.pop(OWN_TOOL, None)


def _ran(tool, args, result, cid="c1"):
    return [{"role": "assistant", "content": "", "tool_calls": [_call(tool, args, cid)]},
            {"role": "tool", "name": tool, "tool_call_id": cid, "content": json.dumps(result)}]


def _own(values, result, tool="run_code", cid="c1", printed="", ok=True):
    return _ran(tool, {"code": "result = work(**values)", "values": values},
                {"name": tool, "ok": ok, "result": {"status": "success" if ok else "error",
                                                    "result": result, "printed": printed}}, cid)


def _says(text, msgs):
    return {e["figure"]: e["source"] for e in cp.figure_provenance(text, None, msgs, tool_passages=True)[1]}


def _sheet(givens, plan=()):
    s, problems = ws.apply_update(ws.new_sheet("t", "q"), {"givens": givens, "plan": list(plan)})
    assert problems == []
    return s


def _g(n, value, unit, source="user", what=""):
    return {"id": f"g{n}", "value": value, "unit": unit, "source": source, "what": what}


def _times(sid, a, b):
    return {"id": sid, "entry": "formula:arithmetic_step", "inputs": {"operator": "multiply", "a": a, "b": b}}


def _handed(s):
    return _ran("run_step", {"step": "s1"}, {"ok": True, "sheet": s}, "c9")


# -- the recorded turn, replayed ----------------------------------------------

@pytest.mark.parametrize("yearly, balance", [(8, 1_140_000), (6.5, 730_000)])
def test_a_unit_change_is_worked_by_code_and_carried_as_own_working(monkeypatch, yearly, balance):
    _no_retrieval(monkeypatch)
    monthly = yearly / 100 / 12
    cost = round(balance * monthly, 2)
    replies = [
        {"tool_calls": [_call("construction_calc", {"calculation": "syn_percent_to_share", "params": {}}, "c1")]},
        {"tool_calls": [_call("run_code", {"code": "result = rate / 100 / 12", "values": {"rate": yearly}}, "c2")]},
        {"tool_calls": [_call("sheet_update", {
            "givens": [_g(1, balance, "SAR", "user", "overdraft"),
                       _g(2, monthly, "-", "own_working", "interest for one month")],
            "plan": [_times("s1", "g1", "g2")]}, "c3")]},
        {"tool_calls": [_call("run_step", {"step": "s1"}, "c4")]},
        {"content": f"The overdraft of SAR {balance:,} costs SAR {cost:,} for the month."}]
    seen = []

    async def fake_call(agent, messages, offered, model="", timeout=120.0):
        seen.append([dict(m) for m in messages])
        return {"status": "success", "message": {"content": "", **replies.pop(0)}}

    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        reply = await fake_call(agent, messages, offered)
        if reply["message"]["content"]:
            yield "content", reply["message"]["content"]
        yield "done", reply

    monkeypatch.setattr(llm, "call", fake_call)
    monkeypatch.setattr(llm, "stream", fake_stream)

    async def go():
        return [e async for e in loop.stream(
            _agent(), user_message=f"An overdraft of SAR {balance} at {yearly}% a year: what does a month cost?",
            conversation_id=None, project_id=None, sheet_mode=True)]
    events = asyncio.run(go())
    told = [json.loads(m["content"]) for m in seen[-1] if m["role"] == "tool"]
    assert told[0] == {"ok": False, "result": {
        "status": "no_such_calculator", "error": "syn_percent_to_share is not a platform calculator",
        "use": "run_code"}}
    assert told[1]["result"]["result"] == pytest.approx(monthly)
    assert told[3]["ok"] and told[3]["step"]["result"]["value"] == pytest.approx(balance * monthly)
    end = [e for e in events if e.get("type") == "end"][-1]
    assert [g.get("checked") for g in end["sheet"]["givens"]] == ["user", SOURCE_OWN]
    marks = {e["figure"]: e for e in end["provenance"]}
    assert marks[f"SAR {balance:,}"]["source"] == "user_input"
    assert marks[f"SAR {cost:,}"]["source"] == SOURCE_OWN and marks[f"SAR {cost:,}"]["traces_to"] == "s1"
    words = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    assert "could not" not in words and "not a platform calculator" not in words
    assert "Own working: Sandbox code run" in words and "Calculated with: Sandbox" not in words


# -- an unknown calculation names what can be called ---------------------------

@pytest.mark.parametrize("name", ["syn_missing_one", "syn_missing_two"])
def test_an_unknown_calculation_names_what_can_be_called(name):
    told = {"status": "no_such_calculator", "error": f"{name} is not a platform calculator", "use": "run_code"}
    assert tools.unsupported_calculation(f" {name} ") == {"ok": False, "result": told}
    for entry in (f"formula:{name}", name):
        step = ws.run_step(_sheet([], [{"id": "s1", "entry": entry, "inputs": {}}]), "s1")["steps"][0]
        assert (step["status"], step["error"], step["use"]) == ("failed", told["error"], "run_code")


@pytest.mark.parametrize("name", ["arithmetic_step", "concrete_volume"])
def test_a_calculator_written_without_its_kind_is_told_how_to_write_it(name):
    assert tools.unsupported_calculation(name) is None
    step = ws.run_step(_sheet([], [{"id": "s1", "entry": name, "inputs": {}}]), "s1")["steps"][0]
    assert "formula:<name>" in step["error"] and "use" not in step


# -- the marks -----------------------------------------------------------------

@pytest.mark.parametrize("tool", ["run_code", OWN_TOOL])
@pytest.mark.parametrize("rows, total", [([12, 30], 42), ([7.5, 9], 16.5)])
def test_a_figure_code_worked_out_is_own_working(tool, rows, total):
    msgs = [{"role": "user", "content": "add them"}] + _own({"rows": rows}, total, tool)
    entry, = cp.figure_provenance(f"In all {total} m3.", None, msgs, tool_passages=True)[1]
    assert (entry["source"], entry["traces_to"], entry["flag"]) == (
        SOURCE_OWN, "own working", "traces to own working")
    assert cp.given_check(msgs)(total, "m3") == SOURCE_OWN
    # what the call was given stays with whoever gave it, and nobody did
    assert _says(f"One is {rows[0]} m3.", msgs) == {f"{rows[0]} m3": None}
    assert cp.given_check(msgs)(rows[0], "m3") == ""


@pytest.mark.parametrize("a, b", [(120.5, 340), (18, 77.25)])
def test_every_figure_of_a_table_code_returns_is_own_working(a, b):
    msgs = _own({"n": 2}, [{"month": "one", "cost": a}, {"month": "two", "cost": b}], printed=f"sum {a + b}")
    assert set(_says(f"SAR {a}, SAR {b}, SAR {a + b}.", msgs).values()) == {SOURCE_OWN}


@pytest.mark.parametrize("figure", [42, 16.5])
def test_a_run_that_failed_gives_nothing(figure):
    assert _says(f"It is {figure} m3.", _own({"n": 1}, figure, ok=False)) == {f"{figure} m3": None}


@pytest.mark.parametrize("total", [42, 16.5])
def test_whoever_else_gives_the_quantity_is_its_mark(total):
    worked = _own({"n": 1}, total)
    passage = _ran("search_project_documents", {"query": "x"}, {"ok": True, "result": {"results": [
        {"text": f"The volume is {total} m3.", "doc_name": "spec.pdf", "page": 4}]}}, "c2")
    user = [{"role": "user", "content": f"I measured {total} m3"}]
    given = _sheet([_g(1, total, "m3", "own_working")])
    for msgs, who in ((worked, SOURCE_OWN), (passage + worked, "passage"), (user + worked, "user")):
        marked = ws.mark_given(given, cp.given_check(msgs))
        assert marked["givens"][0]["checked"] == who
        # a later turn, with nothing in front of it, keeps the mark; own working gives way
        assert ws.mark_given(marked, cp.given_check([]))["givens"][0]["checked"] == who
        assert ws.mark_given(marked, cp.given_check(user))["givens"][0]["checked"] == (
            "user" if who in (SOURCE_OWN, "user") else who)
    assert _says(f"{total} m3", user + worked) == {f"{total} m3": "user_input"}
    entry, = cp.figure_provenance(f"{total} m3 (spec.pdf, p. 4)", None, passage + worked, tool_passages=True)[1]
    assert entry["doc_name"] == "spec.pdf"


# -- an assumption is run on, recorded and said --------------------------------

@pytest.mark.parametrize("volume, factor, why", [(900, 1.3, "loosening of dug soil, usual for clay"),
                                                 (64, 1.05, "waste on small pours, usual allowance")])
def test_a_step_on_an_assumption_runs_and_says_so(volume, factor, why):
    user = [{"role": "user", "content": f"{volume} m3 to move"}]
    s = _sheet([_g(1, volume, "m3"), _g(2, factor, "-", " Assumption ", why + ".")],
               [_times("s1", "g1", "g2"), _times("s2", "s1", 2)])
    s = ws.mark_given(s, cp.given_check(user))
    s = ws.run_step(s, "s2")
    first, second = s["steps"]
    assert first["status"] == second["status"] == "done"
    assert [a["id"] for a in first["assumptions_used"]] == ["g2"] and "assumptions_used" not in second
    assert second["rests_on_defaults"][0]["step"] == "s1"
    line, = ws.assumed_lines(s)
    assert line == f"Assumed, not given, for the result: {why}: {factor}."
    out = first["result"]["value"]
    assert _says(f"That is {out} m3.", user + _handed(s)) == {f"{out} m3": ws.ASSUMPTION}
    # the user gives that very factor: it is theirs, nothing is assumed
    told = user + [{"role": "user", "content": f"take {factor}"}]
    s = ws.mark_given(s, cp.given_check(told))
    assert s["givens"][1]["checked"] == "user" and ws.assumed_lines(s) == []
    assert _says(f"That is {out} m3.", told + _handed(s)) == {f"{out} m3": SOURCE_CALCULATOR}


@pytest.mark.parametrize("unit, shown", [("%", "%"), ("m", "m")])
def test_an_assumption_with_no_reason_is_still_said_with_its_unit(unit, shown):
    s = ws.run_step(_sheet([_g(1, 5, unit, "assumption")], [_times("s1", "g1", 3)]), "s1")
    line, = ws.assumed_lines(s)
    assert line.endswith(f"a general figure: 5 {shown}.")


@pytest.mark.parametrize("volume, factor", [(900, 1.3), (64, 1.05)])
def test_the_weakest_source_of_a_chain_is_its_mark(volume, factor):
    user = [{"role": "user", "content": f"{volume} m3 to move, 4 times"}]
    # assumption -> code -> step: the step that reads the run's figure rests on the assumption
    out = round(volume * factor, 3)
    worked = _own({"volume": volume, "factor": factor}, out)
    plain = _own({"volume": volume, "by": 7}, out)
    for run, assumed, mark in ((worked, True, ws.ASSUMPTION), (worked, False, SOURCE_OWN), (plain, True, SOURCE_OWN)):
        givens = [_g(1, out, "m3", "own_working")] + ([_g(2, factor, "-", "assumption")] if assumed else [])
        s = ws.run_step(ws.mark_given(_sheet(givens, [_times("s1", "g1", 4)]), cp.given_check(user + run)), "s1")
        end = s["steps"][0]["result"]["value"]
        said = _says(f"{out} m3 and {end} m3", user + run + _handed(s))
        assert said == {f"{out} m3": mark, f"{end} m3": mark}, (assumed, mark)


@pytest.mark.parametrize("side", [3.7, 5.9])
def test_a_number_nobody_gave_and_nothing_worked_out_gets_no_credit(side):
    s = ws.run_step(_sheet([_g(1, side, "m", "own_working")], [_times("s1", "g1", 4)]), "s1")
    end = s["steps"][0]["result"]["value"]
    assert ws.mark_given(s, cp.given_check([]))["givens"][0].get("checked") is None
    assert _says(f"{end} m", _handed(s)) == {f"{end} m": None}


@pytest.mark.parametrize("length", [13.7, 21.3])
def test_a_figure_written_in_the_plan_from_own_working_is_own_working(length):
    run = _own({"n": 3}, length)
    s = ws.run_step(_sheet([], [_times("s1", f"{length} m", 2)]), "s1")
    user = [{"role": "user", "content": "twice as long, 2 times"}]
    end = s["steps"][0]["result"]["value"]
    assert _says(f"{end} m", user + run + _handed(s)) == {f"{end} m": SOURCE_OWN}
    assert _says(f"{end} m", user + _handed(s)) == {f"{end} m": None}


@pytest.mark.parametrize("length", [13.7, 21.3])
def test_a_calculator_given_own_working_is_marked_as_that(length):
    calc = _ran("construction_calc", {"calculation": "concrete_volume", "params": {
        "length_m": f"{length} m", "width_m": 2, "thickness_m": 0.5}}, {"ok": True, "result": {
            "status": "success", "calculation": "concrete_volume", "result": {"volume_m3": length}}}, "c5")
    user = [{"role": "user", "content": "2 m wide, 0.5 m thick"}]
    run = _own({"n": 3}, length)
    entry, = cp.figure_provenance(f"{length} m3", None, user + run + calc, tool_passages=True)[1]
    rows = {r["name"]: r["source"] for r in entry["inputs"]}
    assert entry["source"] == SOURCE_OWN and rows["length_m"] == SOURCE_OWN and rows["width_m"] == "user_text"
    entry, = cp.figure_provenance(f"{length} m3", None, user + calc, tool_passages=True)[1]
    assert entry["source"] == SOURCE_CALCULATOR
    assert {r["name"]: r["source"] for r in entry["inputs"]}["length_m"] == "unresolved"


@pytest.mark.parametrize("name, words", [("run_code", "Own working: Sandbox code run"),
                                         (OWN_TOOL, "Own working: Synthetic working")])
def test_the_credit_line_says_whose_working_it_is(name, words):
    assert sources.tool_credit_lines([(name, {"code": "result = 1"})]) == words


@pytest.mark.parametrize("kind", ["search", ""])
def test_only_a_computed_tool_declares_own_working(kind):
    with pytest.raises(ValueError, match="own working"):
        tool_registry.tool("syn_not_computed", owner="base", display_name="x", stores=False,
                           kind=kind, own_working=True)


# -- where a given written as own working or an assumption comes from ----------

def _origin(claim, value, unit, msgs):
    s = _sheet([_g(1, value, unit, claim)])
    given = ws.mark_given(s, cp.given_check(msgs), cp.origin_check(msgs))["givens"][0]
    return given.get("origin"), given.get("checked")


@pytest.mark.parametrize("total", [42, 16.5])
def test_the_weakest_claim_gives_way_to_whoever_states_the_quantity(total):
    """``_weakest``: the user, a run or the one document that states the quantity makes it theirs."""
    worked = _own({"n": 1}, total)
    passage = _ran("search_project_documents", {"query": "x"}, {"ok": True, "result": {"results": [
        {"text": f"The volume is {total} m3.", "doc_name": "spec.pdf", "page": 4}]}}, "c2")
    user = [{"role": "user", "content": f"I measured {total} m3"}]
    for claim in ("own_working", "own working", "assumption"):
        assert _origin(claim, total, "m3", user + worked)[0]["source"] == "user_input"
        origin, checked = _origin(claim, total, "m3", passage + worked)
        assert (origin["doc_name"], checked) == ("spec.pdf", "passage")
    assert _origin("own_working", total, "m3", worked) == (
        {"kind": "own", "source": SOURCE_OWN, "tool_result": True}, SOURCE_OWN)
    assert _origin("own_working", total, "m3", []) == ({"source": None, "stated": "own_working"}, None)
    assert _origin("assumption", total, "m3", worked) == (
        {"kind": "assumption", "source": ws.ASSUMPTION}, None)


@pytest.mark.parametrize("factor", [1.3, 1.05])
def test_a_clause_number_does_not_turn_an_assumption_into_a_documents_figure(factor):
    passage = _ran("search_project_documents", {"query": "x"}, {"ok": True, "result": {"results": [
        {"text": f"Clause {factor} General requirements apply.", "doc_name": "spec.pdf", "page": 4}]}}, "c2")
    assert _origin("assumption", factor, "-", passage) == ({"kind": "assumption", "source": ws.ASSUMPTION}, None)


@pytest.mark.parametrize("claim", ["user", "", "typical figure"])
@pytest.mark.parametrize("total", [42, 16.5])
def test_a_figure_code_worked_out_is_own_working_whatever_was_written_on_it(claim, total):
    origin, checked = _origin(claim, total, "m3", _own({"n": 1}, total))
    assert origin["source"] == SOURCE_OWN and checked == SOURCE_OWN


@pytest.mark.parametrize("total", [42, 16.5])
def test_a_later_turn_replaces_own_working_when_the_user_gives_the_figure(total):
    s = _sheet([_g(1, total, "m3", "own_working")])
    first = _own({"n": 1}, total)
    s = ws.mark_given(s, cp.given_check(first), cp.origin_check(first))
    kept = ws.mark_given(s, cp.given_check([]), cp.origin_check([]))
    assert kept["givens"][0]["origin"]["source"] == SOURCE_OWN      # nothing new: it keeps what it had
    user = [{"role": "user", "content": f"it is {total} m3"}]
    told = ws.mark_given(kept, cp.given_check(user), cp.origin_check(user))["givens"][0]
    assert told["origin"]["source"] == "user_input" and told["checked"] == "user"


@pytest.mark.parametrize("value, held", [(16.5, SOURCE_OWN), ("16.5 m3", SOURCE_OWN), (77.0, ""), ("poured by crane", "")])
def test_an_input_only_own_working_holds_is_marked_and_a_word_is_not(value, held):
    own = figure_sources.Holder("own", {"source": SOURCE_OWN}, returned=((16.5, "m3"),))
    assert figure_sources.source_of_input(value, "m3", [own]) == held


@pytest.mark.parametrize("own, credited", [(True, 0), (False, 1)])
@pytest.mark.parametrize("figure", [42.0, 16.5])
def test_a_statement_of_own_working_credits_no_calculator(monkeypatch, own, credited, figure):
    said = tool_registry.Statement(figure=figure, what="total", rows=("r1",), row_figures=(3.0,))
    spec = tool_registry.ToolSpec(name="a_tool", owner="test", handler=None, display_name="A tool", kind="computed",
                                  statement=lambda _result: [said], own_working=own)
    monkeypatch.setattr(tool_registry, "result_spec", lambda _name: spec)
    assert len(cp._statement_credits("a_tool", {}, SOURCE_CALCULATOR)) == credited


@pytest.mark.parametrize("last, under", [("s1", ["g1", "g2"]), ("s2", ["g1", "g2", "g3"])])
def test_the_givens_a_step_rests_on_are_its_own_and_those_before_it(last, under):
    s = _sheet([_g("1", 4, "m"), _g("2", 6, "m"), _g("3", 9, "m"), _g("4", 11, "m")],
               [_times("s1", "g1", "g2"), _times("s2", "s1", "g3")])
    assert [g["id"] for g in ws.givens_under(s, last)] == under


@pytest.mark.parametrize("first, second", [("Kerb laying output", "Joint spacing"), ("Pump duty", "Kerb laying output")])
def test_the_rules_a_turn_evaluated_share_one_line_that_names_each_once(monkeypatch, first, second):
    from app.blocks import _knowledge

    titles = {"r1": first, "r2": second}
    monkeypatch.setattr(_knowledge, "get_rule", lambda rule: {"title": titles[rule]} if rule in titles else None)
    evaluated = [(sources.KNOWLEDGE_LOOKUP, {"rule_id": rule, "values": {"a": 1}}) for rule in ("r1", "r2", "r1", "r9")]
    looked_up = [(sources.KNOWLEDGE_LOOKUP, {"rule_id": "r1"})]
    line = sources.tool_credit_lines(evaluated + looked_up)
    assert line.endswith(f"({first}; {second})") and "\n" not in line
    assert sources.tool_credit_lines(looked_up) == ""


def _same_by_comparing_with_each(figure, figures):
    """The matching as it was before the sorted look-up, word for word: the
    figure against every one of ``figures``."""
    return any(abs(figure - f) <= 0.5 * 10 ** (-12) + 1e-9 * max(1.0, abs(f)) for f in figures)


@pytest.mark.parametrize("seed, size", [(3, 60), (11, 900)])
def test_the_sorted_look_up_gives_the_same_answer_as_comparing_with_each(seed, size):
    """Random figures, large, small and negative, with ties, asked at, just
    inside and just outside the edge of the tolerance on both sides."""
    import math
    import random

    draw = random.Random(seed)
    figures = [round(draw.uniform(-1, 1) * 10 ** draw.randint(-10, 9), draw.choice([0, 2, 6, 12])) for _ in range(size)]
    figures += draw.choices(figures, k=size // 3)                                      # ties
    figures += [f + 1e-9 * max(1.0, abs(f)) for f in draw.sample(figures, size // 3)]     # two figures an edge apart
    draw.shuffle(figures)
    asked = [draw.uniform(-1, 1) * 10 ** draw.randint(-10, 9) for _ in range(size)]
    for f in figures:
        edge = 0.5 * 10 ** (-12) + 1e-9 * max(1.0, abs(f))
        for at in (f, f - edge, f + edge):
            asked += [at, math.nextafter(at, -math.inf), math.nextafter(at, math.inf)]
        asked += [f - 1.5 * edge, f + 1.5 * edge, -f]
    same_as_one = cp._one_of(figures)
    before = [_same_by_comparing_with_each(a, figures) for a in asked]
    assert [same_as_one(a) for a in asked] == before
    assert min(before.count(True), before.count(False)) > size / 4                       # both answers are really tried


@pytest.mark.parametrize("nothing", [float("inf"), float("-inf"), float("nan")])
@pytest.mark.parametrize("figure", [5.0, -1234567.89])
def test_an_infinite_or_not_a_number_figure_matches_nothing(nothing, figure):
    """Before, every finite figure was the same as an infinite one, because
    the tolerance grows with the figure it is compared with."""
    for held, written in ((figure, nothing), (nothing, figure), (nothing, nothing)):
        assert cp._same_figure(held, written, 12) is False
        assert cp._one_of([written])(held) is False
    assert cp._one_of([nothing, figure])(figure) is True                                  # it hides no real figure


@pytest.mark.parametrize("rows", [300, 3000])
def test_a_long_table_is_not_compared_row_by_row_with_itself(monkeypatch, rows):
    """A 3,000-row table took 21 seconds: 9,000 figures, each with 9,000."""
    seen = []
    real = cp._same_figure
    monkeypatch.setattr(cp, "_same_figure", lambda *a: seen.append(1) or real(*a))
    same_as_one = cp._one_of(range(rows))
    assert sum(same_as_one(f) for f in range(2 * rows)) == rows
    assert len(seen) <= 2 * 2 * rows


# -- what the model is told ----------------------------------------------------

@pytest.mark.parametrize("words", [
    "plainly wrong against what any engineer knows, say so first",
    "may be used only as a stated ASSUMPTION with its reason; the user may change it",
    "Never invent a figure.", "use the project's documents first, then general knowledge"])
def test_the_standing_rules_say_when_the_model_may_calculate_and_assume(words):
    from app.agents.driver import context

    assert words in context.standing_rules()


@pytest.mark.parametrize("told", ["run_code run; write the result on the sheet as a given with source own_working",
                                  "Run a platform formula with run_step."])
def test_the_sheet_rules_and_its_tools_say_the_same(told):
    assert told in loop._SHEET_RULES
    offered = json.dumps(tools.sheet_schemas())
    assert "even one division" not in loop._SHEET_RULES + offered
    assert "own_working for a run_code result" in offered and "assumption for a general factor" in offered
