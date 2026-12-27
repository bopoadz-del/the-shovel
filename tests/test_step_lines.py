"""The rows of a running turn: what each step sets out to do, what it found.

Whole scripted turns through the driver's own loop (a search and a calculation,
a sheet with two steps that rest on each other), and what may never be on a
row: a tool's own error, an id, a passage, the model's reasoning.
"""
import json
import logging
import re
import time

import pytest

from app.agents.driver import step_lines
from app.core import turn_gate
from tests.conftest import requires_construction_kit
from tests.lane5_core_support import call
from tests.test_seat_chains import _says, _turn_with_the_provider, _words

_DOC_ID = "3f2b8c1e-9a7d-4c1b-8f7e-0123456789ab"


def _round(*calls, thought="I weigh the clause first."):
    """One reply of the model that reasons and calls tools."""
    return [{"delta": {"reasoning_content": thought}},
            {"delta": {"tool_calls": [{"index": i, **call(name, args, f"c{i}")}
                                      for i, (name, args) in enumerate(calls)]},
             "finish_reason": "tool_calls"}]


def _rows(events):
    """The rows as the page builds them: a call, and its result."""
    rows = {}
    for e in events:
        if e.get("type") == "tool_call":
            rows[e["call"]] = [e["round"], e["what"]]
        elif e.get("type") == "tool_result":
            rows[e["call"]] += [e["ok"], e["needs"], e["found"]]
            assert e["round"] == rows[e["call"]][0]
    return rows


def _sheet(length, width, factor):
    return {"givens": [{"id": "g1", "what": "slab length", "value": length, "unit": "m"},
                       {"id": "g2", "what": "slab width", "value": width, "unit": "m"},
                       {"id": "g3", "what": "slab thickness", "value": 0.3, "unit": "m"},
                       {"id": "g4", "what": "wastage factor", "value": factor, "unit": "-"}],
            "plan": [{"id": "s1", "entry": "formula:concrete_volume", "output": "volume_m3",
                      "inputs": {"length_m": "g1", "width_m": "g2", "thickness_m": "g3"}},
                     {"id": "s2", "entry": "formula:arithmetic_step",
                      "inputs": {"a": "s1", "b": "g4", "operator": "multiply"}}]}


@requires_construction_kit
@pytest.mark.parametrize("length, width, factor, volume, ordered", [
    (18, 9, 1.05, "48.6", "51.03"), (60, 80, 1.1, "1,440", "1,584")])
def test_a_sheet_turn_tells_each_step_and_shows_the_sheet_after_each_round(
        monkeypatch, length, width, factor, volume, ordered):
    key = turn_gate.turn_key("u", f"sheet-{length}")
    from app.core import agent_memory

    monkeypatch.setattr(agent_memory, "get_or_create_conversation", lambda *_a, **_kw: None)
    monkeypatch.setattr(agent_memory, "append_message", lambda *_a: {"id": 1})
    leave = turn_gate.arrive(key, "q")
    door = turn_gate.at_door(key)
    try:
        events, _sent = _turn_with_the_provider(monkeypatch, [
            _round(("select_hat", {"hat": "quantities"}), ("sheet_update", _sheet(length, width, factor))),
            _round(("run_step", {"step": "s1"}), ("run_step", {"step": "s2"})),
            _says(f"The slab needs {volume} m3 of concrete, {ordered} m3 with the wastage.")],
            f"How much concrete does a {length} m by {width} m slab, 0.3 m thick, need, times {factor}?",
            sheet_mode=True, user_id="u", conversation_id=key[-1])
    finally:
        leave()
    assert _rows(events) == {
        "1.1": [1, "Point of view: Quantities Hat", True, False, ""],
        "1.2": [1, f"Working sheet: slab length {length} m, slab width {width} m, slab thickness 0.3 m, "
                   f"wastage factor {factor}; to work out: Concrete volume, Arithmetic step", True, False, ""],
        # The step's own figure, then the run's others held beside it (also).
        "2.1": [2, f"Concrete volume: length {length} m, width {width} m, thickness 0.3 m", True, False,
                f"Volume is {volume} m³; Quantity is 1; Net volume is {volume} m³ and 1 more"],
        "2.2": [2, f"Arithmetic step: first value {volume} m³, second value {factor}, operator multiply",
                True, False, f"Result is {ordered} m³"],
    }
    sheets = [e for e in events if e["type"] == "sheet"]
    assert [(s["round"], len(s["sheet"]["givens"]), len(s["sheet"]["steps"])) for s in sheets] == [(1, 4, 0), (2, 4, 2)]
    # One sheet a round, after the last row of that round.
    kinds = [e["type"] for e in events if e["type"] in ("tool_call", "tool_result", "sheet")]
    assert kinds == (["tool_call", "tool_result"] * 2 + ["sheet"]) * 2
    # What a Stop would keep is what was shown, the platform's own lines with it.
    assert door.asked and door.stored
    assert "".join(door.words) == _words(events)


@requires_construction_kit
@pytest.mark.parametrize("length, volume", [(30, "30"), (45, "45")])
def test_a_search_turn_names_its_documents_and_never_a_passage_an_id_or_an_error(monkeypatch, length, volume):
    from app.core import doc_index

    passage = "The wall is cast at a quarter metre."

    async def found(_project_id, query, top_k=5, **_kw):
        names = ["Specification.pdf", "Specification.pdf", "Wall drawing.pdf", "Bill.xlsx", "Method.docx"]
        return [{"document_id": _DOC_ID, "chunk_index": i, "filename": n, "original_name": n,
                 "score": .9 - i / 10, "page": i + 1, "snippet": passage} for i, n in enumerate(names)]

    from app.core import agent_memory

    monkeypatch.setattr(agent_memory, "get_or_create_conversation", lambda *_a, **_kw: None)
    monkeypatch.setattr(agent_memory, "append_message", lambda *_a: {"id": 1})
    monkeypatch.setattr(doc_index, "search_project_documents", found)
    key = turn_gate.turn_key("u", f"search-{length}")
    leave = turn_gate.arrive(key, "q")
    door = turn_gate.at_door(key)
    calc = {"length_m": length, "width_m": 4}
    events, sent = _turn_with_the_provider(monkeypatch, [
        _round(("search_project_documents", {"query": "wall thickness", "document_ids": [_DOC_ID]})),
        _round(("construction_calc", {"calculation": "concrete_volume", "params": calc}),
               ("construction_calc", {"calculation": "concrete_volume", "params": {**calc, "thickness_m": 0.25}}),
               ("construction_calc", {"calculation": "tolerance_check", "params": {"measured": 1}})),
        _says(f"The wall needs {volume} m3 of concrete.")], "How much concrete goes into the wall?",
        project_id="p1", user_id="u", conversation_id=key[-1])
    leave()
    # The line that credits the calculator is the last thing shown, and a
    # Stop at that moment would keep it with the words.
    assert "platform calculator" in _words(events) and "".join(door.words) == _words(events)
    rows = _rows(events)
    assert rows == {
        "1.1": [1, "Project document search: wall thickness", True, False,
                "5 passages: Specification.pdf, Wall drawing.pdf, Bill.xlsx and 1 more"],
        "2.1": [2, f"Concrete volume: length {length} m, width 4 m", False, False, ""],
        "2.2": [2, f"Concrete volume: length {length} m, width 4 m, thickness 0.25 m", True, False,
                f"Volume is {volume} m³"],
        "2.3": [2, "Tolerance check: measured value 1", False, True, "Still needs: specified value, plus tolerance"],
    }
    told = [m["content"] for m in sent[-1] if m["role"] == "tool"]
    assert passage in told[0] and "thickness_m not given" in told[1]          # the model reads both
    on_rows = json.dumps(rows)
    for hidden in (passage, _DOC_ID, "not given", "_m", "I weigh the clause"):
        assert hidden not in on_rows
    assert not [e for e in events if e["type"] == "sheet"]                    # no sheet was written
    assert "I weigh the clause" not in json.dumps(events)


@pytest.mark.parametrize("answer", ["A provisional sum is money kept for work not yet defined.",
                                    "Float is the time an activity can slip without moving the end."])
def test_an_answer_with_no_tool_has_no_row(monkeypatch, answer):
    events, _sent = _turn_with_the_provider(monkeypatch, [_says(answer)], "What is it?", sheet_mode=True)
    assert _words(events).strip() == answer
    assert not [e for e in events if e["type"] in ("tool_call", "tool_result", "sheet")]


@pytest.mark.parametrize("half", ['{"calculation": "concrete_volume", "par', "{not json"])
def test_a_call_that_cannot_be_read_says_nothing_of_what_it_was(monkeypatch, half):
    broken = _round(("construction_calc", {}))
    broken[-1]["delta"]["tool_calls"][0]["function"]["arguments"] = half
    events, _sent = _turn_with_the_provider(monkeypatch, [broken, _says("I could not work it out, tell me more.")], "How much?")
    assert _rows(events) == {"1.1": [1, "", False, False, ""]}


@requires_construction_kit
@pytest.mark.parametrize("length", [12, 25])
def test_the_rows_reach_the_page(monkeypatch, length):
    """Through ``POST /v1/chat/stream``: every field as the loop wrote it."""
    from fastapi.testclient import TestClient

    from app.agents.driver import llm
    from app.core import projects as store
    from app.main import app
    from tests._fixture_values import PW_10
    from tests.lane5_core_support import install_driver_stream

    replies = [[("sheet_update", _sheet(length, 10, 1.1))], [("run_step", {"step": "s1"})], None]

    async def scripted(_agent, _messages, _offered, model="", timeout=120.0):
        calls = replies.pop(0)
        return {"status": "success", "message": {
            "content": "" if calls else "The slab is measured on the sheet, as you asked me to do.",
            **({"tool_calls": [call(n, a, f"c{len(replies)}") for n, a in calls]} if calls else {})}}

    monkeypatch.setenv("DRIVER_MODE", "request")
    monkeypatch.setattr(llm, "call", scripted)
    install_driver_stream(monkeypatch)
    with TestClient(app) as client:
        who = {"email": f"rows-{time.time_ns()}@example.com", "password": PW_10}
        client.post("/v1/users/register", json=who)
        headers = {"Authorization": "Bearer " + client.post("/v1/users/login", json=who).json()["token"]}
        pid = client.post("/v1/projects", json={"name": "rows"}, headers=headers).json()["id"]
        try:
            r = client.post("/v1/chat/stream", headers={**headers, "X-Fork-Driver": "sheet"}, json={
                "message": "How much concrete?", "project_id": pid, "conversation_id": f"ws-{pid}-{time.time_ns()}"})
        finally:
            store.archive_project(pid)
    events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: {")]
    assert any(e.get("mode") == "driver" for e in events if e["type"] == "start")
    assert _rows(events)["2.1"] == [2, f"Concrete volume: length {length} m, width 10 m, thickness 0.3 m",
                                    True, False,
                                    f"Volume is {length * 3} m³; Quantity is 1; Net volume is {length * 3} m³ and 1 more"]
    sheets = [e for e in events if e["type"] == "sheet"]
    assert [s["round"] for s in sheets] == [1, 2] and sheets[1]["sheet"]["steps"][0]["id"] == "s1"


# -- the lines themselves ---------------------------------------------------


def _hits(*names, **more):
    return {"ok": True, "result": {"results": [{"filename": n, "document_id": _DOC_ID} for n in names], **more}}


@pytest.mark.parametrize("name, args, line", [
    ("search_project_documents", {"query": "wall cover", "document_id": _DOC_ID, "invented": "x"},
     "Project document search: wall cover"),
    ("list_project_documents", {"filename": "wall", "doc_type": "drawing"}, "Project document list: wall, drawing"),
    ("search_project_documents", {"document_id": _DOC_ID}, "Project document search"),
    ("search_project_documents", {"query": f"cover in {_DOC_ID}"}, "Project document search: cover"),
    ("catalogue_lookup", {"ids": ["formula:a"]}, "Platform catalogue: 1 entry"),
    ("catalogue_lookup", {"ids": ["formula:a", "formula:b"]}, "Platform catalogue: 2 entries"),
    ("catalogue_lookup", {}, "Platform catalogue"),
    ("select_hat", {"hat": "none such"}, "Point of view"),
    ("sheet_update", {"missing": [{"label": "slab depth"}, {"label": "grade"}]},
     "Working sheet: still missing: slab depth, grade"),
    ("sheet_update", {"givens": "not a list", "plan": [7]}, "Working sheet"),
    ("construction_calc", {"calculation": "none such", "params": {"a": 1}}, "Platform calculator"),
    ("construction_calc", {"calculation": "concrete_volume", "params": "length 4"}, "Concrete volume"),
    ("run_step", {"step": "s9"}, ""), ("run_workflow", {"workflow": "none such"}, ""),
    ("no_such_tool", {"query": "x"}, "")])
def test_what_a_call_sets_out_to_do(caplog, name, args, line):
    caplog.set_level(logging.INFO)
    assert step_lines.what(name, args, {"plan": [{"id": "s1", "entry": "formula:x"}]}) == line
    # A step with nothing to show says so in the log, and no other does.
    assert (f"step line: nothing declared tells what {name} does" in caplog.messages) is (line == "")
    assert "could not be told" not in caplog.text       # empty by rule, not by a crash


@requires_construction_kit
@pytest.mark.parametrize("nth", [0, 1, -1])
def test_what_a_workflow_makes_is_told_in_its_cards_words(nth):
    from app.agents.driver import routes

    name = list(routes.cards())[nth]
    line = step_lines.what("run_workflow", {"workflow": name}, None)
    words = " ".join(str(routes.cards()[name]["produces"]).split())
    assert line and line[:40] == words[:40] and name not in line.split()


@pytest.mark.parametrize("name, result, line", [
    ("search_project_documents", _hits("A.pdf"), "1 passage: A.pdf"),
    ("search_project_documents", _hits("A.pdf", "B.pdf", "A.pdf"), "3 passages: A.pdf, B.pdf"),
    ("search_project_documents", _hits(), "Nothing found"),
    ("search_project_documents", _hits(already_handed=2), "Nothing new: 2 passages found, already read"),
    ("search_project_documents", {"ok": False, "error": "timeout at 10.0.0.1"}, ""),
    ("search_project_documents", {"ok": True, "result": "text"}, ""),
    ("list_project_documents", {"ok": True, "result": {"total_documents": 5, "matching": 2, "documents": [
        {"filename": "A.pdf"}, {"filename": "B.pdf"}]}}, "2 documents: A.pdf, B.pdf"),
    ("list_project_documents", {"ok": True, "result": {"total_documents": 0, "documents": []}}, "Nothing found"),
    ("fetch_document", {"ok": True, "result": {"filename": "Bill.xlsx", "text": "secret passage"}}, "Bill.xlsx"),
    ("catalogue_lookup", {"ok": True, "entries": [{"name": "Concrete volume"}, {"name": "Beam shear"}]},
     "Concrete volume, Beam shear"),
    ("catalogue_lookup", {"ok": False, "error": "no such id"}, "Nothing found"),
    ("run_workflow", {"ok": False, "missing": "raw words", "needs": "a start date"}, "Still needs: a start date"),
    ("run_workflow", {"ok": False, "needs_input": "Which programme file should I use?"},
     "Which programme file should I use?"),
    ("run_workflow", {"ok": False, "error": "KeyError 'x'"}, ""),
    ("run_step", {"ok": False, "step": {"id": "s1", "status": "waiting_input", "needs": ["slab depth", "grade"]}},
     "Still needs: slab depth, grade"),
    ("run_step", {"ok": False, "step": {"id": "s1", "status": "error", "error": "ZeroDivisionError"}}, ""),
    ("construction_calc", {"ok": False, "result": {"status": "error", "error": "raw words"}}, ""),
    ("construction_calc", {"ok": False, "result": {"status": "error", "question": "What width should I use?"}},
     "What width should I use?"),
    ("construction_calc", {"ok": False, "error": "raw words"}, ""),
    ("select_hat", {"ok": True, "hat": "design"}, ""), ("no_such_tool", {"ok": True}, "")])
def test_what_a_call_found(caplog, name, result, line):
    assert step_lines.found(name, result) == line
    assert "could not be told" not in caplog.text       # empty by rule, not by a crash


@pytest.mark.parametrize("words", [40, 90])
def test_a_line_is_one_row_long(words):
    line = step_lines.what("search_project_documents", {"query": "\n".join(["cover"] * words)}, None)
    assert line.startswith("Project document search: cover cover") and "\n" not in line
    assert step_lines.LINE_CHARS - 10 < len(line) <= step_lines.LINE_CHARS


@pytest.mark.parametrize("fault", [KeyError("label"), RuntimeError("no registry")])
def test_a_line_that_cannot_be_built_is_logged_and_the_turn_goes_on(monkeypatch, caplog, fault):
    def broken(*_a, **_kw):
        raise fault

    monkeypatch.setattr(step_lines, "_shown", broken)
    caplog.set_level(logging.WARNING)
    events, _sent = _turn_with_the_provider(monkeypatch, [
        _round(("select_hat", {"hat": "design"})), _says("The design view is taken, ask me what you need.")], "Which view?")
    assert _rows(events)["1.1"][1] == _rows(events)["1.1"][4] == ""
    assert events[-1]["type"] == "end"
    told = [m for m in caplog.messages if m.startswith("step line: ")]
    assert told == ["step line: what select_hat does could not be told",
                    "step line: what select_hat found could not be told"]


@requires_construction_kit
@pytest.mark.parametrize("value, unit, shown", [
    (1234.5, "m", "1,234.5 m"), (0.25, "m", "0.25 m"), (48.6, "m3", "48.6 m³"), (5, "%", "5%"),
    ("rectangular", "", "rectangular"), ("12 m", "m", "12 m"), (None, "m", ""), ([], "", ""),
    ([1, 2.5], "m", "1 m, 2.5 m"), ([{"a": 1}, {"a": 2}], "m", "2 items"), ({"a": 1}, "", "1 item"),
    ({"value": 7, "unit": "days"}, "", "7 days"),
    ({"value": "2027-01-01", "unit": "date", "kind": "date"}, "", "2027-01-01")])
def test_a_value_is_written_as_a_reader_writes_it(value, unit, shown):
    assert step_lines._quantity(value, unit) == shown


@pytest.mark.parametrize("envelope, figure, sentence", [
    ({"calculation": "x", "status": "success", "result": {"primary_result": {"value": 1234.5, "unit": "m3", "label": "volume"}}},
     1234.5, "Headline: Volume is 1,234.5 m3."),
    ({"calculation": "none such", "status": "success", "result": {"note": "text"}}, None, ""),
    ({"calculation": "none such", "status": "error"}, None, "")])
def test_the_answer_leads_with_the_figure_the_row_shows(envelope, figure, sentence):
    from app.agents.driver import render

    primary = render.primary_figure(envelope)
    assert (primary or {}).get("value") == figure and render.headline(envelope) == sentence


@pytest.mark.parametrize("names, shown", [
    (["A", "B", "A", ""], "A, B"), (["A", "B", "C", "D", "E"], "A, B, C and 2 more"), ([], "")])
def test_names_are_listed_once_and_the_rest_counted(names, shown):
    assert step_lines._names(names) == shown


@requires_construction_kit
@pytest.mark.parametrize("parameter, label", [("operator", "operator"), ("a", "first value")])
def test_a_label_leaves_out_how_to_give_the_value(parameter, label):
    assert step_lines._label("arithmetic_step", parameter) == label


def _table(count, total, label=""):
    return {"ok": True, "result": {"status": "ok", "filename": "Bill.xlsx", "count": count, "sum": total,
                                   "column": "F", "label": label, "rows": [{"id": "r-77", "value": total}], "sheets": []}}


@pytest.mark.parametrize("name, result, line", [
    ("table_rows_aggregate", _table(3, 1512.5, "blinding"),
     "blinding — Number of rows: 3; blinding — Column F summed over the rows: 1,512.5"),
    ("table_rows_aggregate", _table(1, 40), "Number of rows: 1; Column F summed over the rows: 40"),
    ("table_rows_aggregate", {"ok": True, "result": {"status": "error", "reason": "bad_ids"}}, ""),
    ("run_code", {"ok": True, "result": {"status": "success", "result": {"steel": 12.5, "days": 9}}},
     "Steel: 12.5; Days: 9"),
    ("run_code", {"ok": False, "result": {"status": "error", "error": "Traceback in line 3"}}, ""),
    ("run_code", {"ok": True, "result": {"status": "success", "result": "a text"}}, "")])
def test_a_computed_tools_figures_are_told_by_what_it_declares(name, result, line):
    assert step_lines.found(name, result) == line


def test_the_inputs_shown_are_the_ones_declared_for_a_reader():
    """What a tool marks for a reader is in a user's words: never an id, a
    code or rows by their keys, whichever tool declares it."""
    from app.agents.core import tool_registry

    tool_registry.load()
    shown = {(name, key) for name, spec in tool_registry._TOOLS.items()
             for key, p in (spec.params or {}).items() if p.for_reader}
    assert ("search_project_documents", "query") in shown and len({name for name, _ in shown}) > 3
    for name, spec in tool_registry._TOOLS.items():
        args = {key: f"value-of-{key}" for key in spec.params or {}}
        line = step_lines.what(name, args, None)
        for key in args:
            if (name, key) not in shown and name not in step_lines._WHAT:
                assert f"value-of-{key}" not in line, (name, key)
    assert not [key for _, key in shown if key.endswith(("_id", "_ids")) or key in ("id", "ids", "code")]


@pytest.mark.parametrize("names", [["A.pdf"], ["A.pdf", "B.pdf"]])
def test_only_a_retrieval_tools_message_holds_passages(names):
    """``sources._hits``, which the Sources panel reads, and the row's own
    reading of one result agree; another message of the turn holds none."""
    from app.agents.driver import sources

    content = json.dumps(_hits(*names))
    trail = [{"role": "assistant", "name": "search_project_documents", "content": content},
             {"role": "tool", "name": "construction_calc", "content": content},
             {"role": "tool", "name": "search_project_documents", "content": "not json"},
             {"role": "tool", "name": "search_project_documents", "content": content}]
    assert sources._hits(trail) == sources.passages(_hits(*names))
    assert [sources.document_title(h) for h in sources._hits(trail)] == names


# -- every calculator and every tool, whatever is registered ------------------


@requires_construction_kit
@pytest.mark.parametrize("value", [None, -1, 1, 1e30])
def test_no_calculators_row_shows_a_machine_name_or_its_own_error(value):
    """Each registered calculator run for real on nothing, on a value out of
    range, on 1: its row names no parameter, and a failure that asks the user
    nothing says nothing."""
    import asyncio

    from app.agents.core import tool_registry
    from app.lib import formula_registry
    from tests.lane5_core_support import construction_agent

    tool_registry.load()
    machine_name = re.compile(r"[A-Za-z0-9]+_[A-Za-z0-9_]+")
    probe, failed = construction_agent(), 0

    async def rows():
        for spec in formula_registry.all_specs():
            params = {} if value is None else {k: value for k in formula_registry.parameters(spec)}
            args = {"calculation": spec.name, "params": params}
            yield spec.name, step_lines.what("construction_calc", args, None), await probe._run_tool_call(
                call("construction_calc", args, "c1"))

    async def go():
        return [row async for row in rows()]

    told = asyncio.run(go())
    assert len(told) > 50
    for name, line, result in told:
        assert line and not machine_name.search(line), (name, line)
        found = step_lines.found("construction_calc", result)
        assert not machine_name.search(found), (name, found)
        envelope = result["result"]
        if envelope["status"] != "success":
            failed += 1
            assert bool(found) is bool(envelope.get("missing") or envelope.get("question")), (name, envelope)
    assert failed > 10


@pytest.mark.parametrize("error", ["KeyError 'doc_id' at 0x7f3a", "HTTP 500 from 10.0.0.1: no such table rag_chunks"])
def test_no_tools_own_error_reaches_its_row(error):
    from app.agents.core import tool_registry

    tool_registry.load()
    names = set(tool_registry._TOOLS) | set(step_lines._WHAT) | set(step_lines._FOUND)
    assert len(names) > 10
    for name in names:
        for result in ({"ok": False, "error": error}, {"ok": False, "result": {"status": "error", "error": error}},
                       {"ok": False, "step": {"id": "s1", "status": "failed", "error": error}}):
            assert step_lines.found(name, result) in ("", step_lines.NOTHING_FOUND), name


# -- each part of a line by itself: ``what`` and ``found`` reach most of them
# through a table, so a test that calls only those names none of them ---------

_PLAN = {"givens": [{"id": "g1", "value": 4, "unit": "m"}, {"id": "g2", "value": 2.5, "unit": "m"}],
         "plan": [{"id": "s1", "entry": "formula:arithmetic_step", "inputs": {"a": "g1", "b": "g2", "operator": "add"}},
                  {"id": "s2", "entry": "formula:concrete_volume", "inputs": {"length_m": "g1", "width_m": "s1"}}],
         "steps": []}


@pytest.mark.parametrize("part, args, line", [
    (step_lines._tool_line, ("list_project_documents", {"filename": "wall", "project_id": "p-7"}, None),
     "Project document list: wall"),
    (step_lines._tool_line, ("no_such_tool", {"filename": "wall"}, None), ""),
    (step_lines._calculation_line, ("construction_calc", {"calculation": "arithmetic_step", "params": {"a": 2, "zz": 9}}, None),
     "Arithmetic step: first value 2"),
    (step_lines._calculation_line, ("construction_calc", {}, None), "Platform calculator"),
    (step_lines._step_line, ("run_step", {"step": "s1"}, _PLAN),
     "Arithmetic step: first value 4 m, second value 2.5 m, operator add"),
    (step_lines._step_line, ("run_step", {"step": "s2"}, _PLAN), "Concrete volume: length 4 m"),
    (step_lines._step_line, ("run_step", {"step": "s9"}, _PLAN), ""),
    (step_lines._sheet_line, ("sheet_update", {"givens": [{"what": "pit depth", "value": 1.5, "unit": "m"}]}, None),
     "Working sheet: pit depth 1.5 m"),
    (step_lines._sheet_line, ("sheet_update", {"plan": [{"entry": "formula:arithmetic_step"}],
                                               "missing": [{"label": "grade"}]}, None),
     "Working sheet: still missing: grade; to work out: Arithmetic step"),
    (step_lines._hat_line, ("select_hat", {"hat": "design"}, None), "Point of view: Design Hat"),
    (step_lines._hat_line, ("select_hat", {"hat": "safety"}, None), "Point of view: Safety Hat"),
    (step_lines._lookup_line, ("catalogue_lookup", {"ids": ["formula:a"]}, None), "Platform catalogue: 1 entry"),
    (step_lines._lookup_line, ("catalogue_lookup", {"ids": ["a", "b", "c"]}, None), "Platform catalogue: 3 entries"),
    (step_lines._workflow_line, ("run_workflow", {"workflow": "none such"}, None), "")])
def test_what_each_kind_of_call_is_told_as(part, args, line):
    assert part(*args) == line


@pytest.mark.parametrize("nth", [0, 1, -1])
def test_a_workflow_is_told_by_its_card(nth):
    from app.agents.driver import routes

    name = list(routes.cards())[nth]
    assert step_lines._workflow_line("run_workflow", {"workflow": name}, None) == routes.cards()[name]["produces"] != ""


@pytest.mark.parametrize("part, name, result, line", [
    (step_lines._tool_found, "search_project_documents", _hits("A.pdf", "B.pdf"), "2 passages: A.pdf, B.pdf"),
    (step_lines._tool_found, "search_project_documents", {**_hits("A.pdf"), "ok": False}, ""),
    (step_lines._tool_found, "run_code", {"ok": True, "result": {"status": "success", "result": {"steel": 12.5}}}, "Steel: 12.5"),
    (step_lines._calculation_found, "construction_calc", {"result": {
        "status": "success", "result": {"primary_result": {"value": 12, "unit": "m3", "label": "volume"}}}}, "Volume is 12 m³"),
    (step_lines._calculation_found, "construction_calc", {"result": {
        "status": "needs_input", "calculation": "arithmetic_step", "missing": ["a", "operator"]}},
     "Still needs: first value, operator"),
    (step_lines._calculation_found, "construction_calc", {"result": "a text"}, ""),
    (step_lines._step_found, "run_step", {"step": {"status": "done", "result": {"name": "value", "value": 7.5, "unit": "m"}}},
     "Value is 7.5 m"),
    (step_lines._step_found, "run_step", {"step": {"needs": ["slab depth"]}}, "Still needs: slab depth"),
    (step_lines._step_found, "run_step", {"step": {"error": "raw words"}}, ""),
    (step_lines._lookup_found, "catalogue_lookup", {"entries": [{"name": "Beam shear"}]}, "Beam shear"),
    (step_lines._lookup_found, "catalogue_lookup", {"entries": []}, "Nothing found"),
    (step_lines._workflow_found, "run_workflow", {"needs": "a start date"}, "Still needs: a start date"),
    (step_lines._workflow_found, "run_workflow", {"needs_input": "Which file?", "needs": "x"}, "Which file?")])
def test_what_each_kind_of_result_is_told_as(part, name, result, line):
    assert part(name, result) == line


@pytest.mark.parametrize("part, args, expected", [
    (step_lines._documents_found, ({"result": {"filename": "Bill.xlsx"}},), "Bill.xlsx"),
    (step_lines._documents_found, ({"result": ["a list"]},), ""), (step_lines._documents_found, (_hits(),), "Nothing found"),
    (step_lines._dicts, ([{"a": 1}, 7, "x", {"b": 2}],), [{"a": 1}, {"b": 2}]), (step_lines._dicts, ("text",), []),
    (step_lines._after, ("Beam", "2 m"), "Beam: 2 m"), (step_lines._after, ("", "2 m"), "2 m"), (step_lines._after, ("Beam", ""), "Beam"),
    (step_lines._formula_of, ("formula:beam_shear",), "beam_shear"), (step_lines._formula_of, (None,), ""),
    (step_lines._states, ("area", 1234.5, "m2"), "Area is 1,234.5 m²"), (step_lines._states, ("", 3), "Result is 3"),
    (step_lines._inputs, ("arithmetic_step", {"a": 2, "b": None, "doc_id": "x"}), "first value 2"),
    (step_lines._inputs, ("none such", {"a": 2}), "")])
def test_each_part_of_a_line(part, args, expected):
    assert part(*args) == expected


@pytest.mark.parametrize("name, args, result", [
    ("search_earlier_chats", {"query": "the retention the client agreed", "since": "2026-11-01"},
     {"ok": True, "result": {"results": [{"title": "Retention on the villa", "content": "5% was agreed"}]}}),
    ("read_earlier_chat", {"chat": "ws-1-1700000000000", "from_message": 4},
     {"ok": True, "result": {"filename": "Retention on the villa", "messages": [{"content": "5% was agreed"}]}}),
])
def test_a_private_tools_row_says_it_ran_and_nothing_of_what_it_was_asked_or_gave_back(name, args, result):
    from app.agents.core import tool_registry

    assert tool_registry.is_private(name)
    said = step_lines.what(name, args, None)
    assert said == tool_registry.get(name).display_name
    for value in args.values():
        assert str(value) not in said
    assert step_lines.found(name, result) == ""


@pytest.mark.parametrize("name, args, result, said, came_back", [
    ("search_project_documents", {"query": "wall thickness"},
     {"ok": True, "result": {"results": [], "already_handed": 0}},
     "Project document search: wall thickness", step_lines.NOTHING_FOUND),
    ("list_project_documents", {"filename": "programme"},
     {"ok": True, "result": {"documents": [{"filename": "Works Programme.xer"}], "matching": 1}},
     "Project document list: programme", "1 document: Works Programme.xer"),
])
def test_what_a_tool_shows_is_hidden_the_moment_it_is_private(monkeypatch, name, args, result, said, came_back):
    """The same call of the same tool, open and then private: only the
    tool's being private takes its words off the row."""
    from app.agents.core import tool_registry

    assert not tool_registry.is_private(name)
    assert step_lines.what(name, args, None) == said
    assert step_lines.found(name, result) == came_back

    monkeypatch.setattr(tool_registry, "is_private", lambda asked: asked == name)
    assert step_lines.what(name, args, None) == tool_registry.get(name).display_name
    assert step_lines.found(name, result) == ""
