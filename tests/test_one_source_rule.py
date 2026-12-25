"""Every figure of an answer has one source, found by one rule.

First the working sheet: the given or the step that holds the figure, with the
source written on the given checked against what the turn holds. Then, for a
figure on no line of the sheet, whoever states the quantity: the user, a tool,
a passage the answer used. A figure nobody holds is said to have no source.
Every document, name and figure here is invented.
"""
import json

import pytest

from app.agents import citation_provenance as cp
from app.agents import figure_sources as fs
from app.agents import provenance_trail as pt
from app.agents.driver import sheet as ws

SPEC, PLAN = ("spec1a", "Harbour Specification.pdf"), ("plan2b", "Quay Lifting Plan.pdf")
OLD, NEW = ("rev03a", "Quay Levels rev 03.pdf"), ("rev04b", "Quay Levels rev 04.pdf")


def _hit(document, text, page=None, layer="own"):
    return {"document_id": document[0], "filename": document[1], "snippet": text, "page": page, "layer": layer}


def _call(name, args, result, cid="c1"):
    return [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
        {"role": "tool", "name": name, "tool_call_id": cid, "content": json.dumps(result)}]


def _turn(ask, *hits):
    return [{"role": "user", "content": ask}] + (
        _call("search_project_documents", {"query": "it"},
              {"ok": True, "result": {"results": list(hits)}}) if hits else [])


def _sheet(messages, givens, *steps):
    """The sheet as a turn leaves it: the givens marked, the steps run by code."""
    plan = [{"id": f"s{i}", "entry": "formula:arithmetic_step", "inputs": inputs}
            for i, inputs in enumerate(steps, 1)]
    work, problems = ws.apply_update(ws.new_sheet("t1", ""), {"givens": givens, "plan": plan})
    assert problems == []
    work = ws.mark_given(work, cp.given_check(messages), cp.origin_check(messages))
    for step in plan:
        work = ws.run_step(work, step["id"], "c1")
    return work


def _given(value, unit, source="", gid="g1"):
    return {"id": gid, "value": value, "unit": unit, "source": source}


def _marks(answer, messages, sheet=None):
    return cp.figure_marks([answer], messages, sheet)


def _one(answer, messages, sheet=None):
    (entry,) = _marks(answer, messages, sheet)
    return entry


# -- a figure on no line of a sheet ---------------------------------------------

@pytest.mark.parametrize("said,ask,passage", [
    ("60 m", "The tower is 60 m high.", "Concrete GRADE 60 to all bases."),
    ("10 days", "We have 10 days.", "10. The contractor shall submit samples."),
])
def test_a_figure_the_user_gave_is_the_users_though_a_passage_holds_the_digits(said, ask, passage):
    assert _one(f"That is {said} in all.", _turn(ask, _hit(SPEC, passage)))["source"] == pt.SOURCE_USER


@pytest.mark.parametrize("said,passage", [
    ("35 km", "Section 35 covers bars of 12 mm."),
    ("45 m", "Sheet 9 of 203, item 4.1, 45 bars."),
])
def test_a_passage_holding_the_digits_without_the_unit_is_no_source(said, passage):
    entry = _one(f"The haul is {said}.", _turn("How far is it?", _hit(SPEC, passage)))
    assert (entry["source"], entry["flag"]) == (None, pt.FLAG_NONE)


@pytest.mark.parametrize("said", ["12 kg", "3.5 m"])
def test_a_passage_the_answer_names_is_the_source_and_one_it_does_not_name_is_not(said):
    messages = _turn("What is it?", _hit(PLAN, f"The hook block is {said}."))
    assert _one(f"It is {said} [source: {PLAN[1]}].", messages)["doc_id"] == PLAN[0]
    assert _one(f"It is {said}.", messages)["source"] is None


LONG = ("spec7c", "HB-77_Harbour Works Package 1_Part C - Dredging Method (3 of 4).pdf")
TWIN = ("spec8d", "HB-77_Harbour Works Package 1_Part C - Dredging Method (4 of 4).pdf")


@pytest.mark.parametrize("mark,document", [
    ("HB-77 Part C Dredging Method (3 of 4), p. 41", LONG[0]),
    ("HB-77 Part C Dredging Method (4 of 4), p. 41", TWIN[0]),
    ("HB-77 Part C Dredging Method", None),  # either of the two: not known which
    ("p. 41", None),
    ("the quay plan, sheet 12", None),
])
def test_a_shortened_title_in_the_source_mark_names_the_one_document_it_fits(mark, document):
    held = "Access is needed within 7.5 m of any worker."
    messages = _turn("How far is the ladder?", _hit(TWIN, held), _hit(LONG, held))
    entry = _one(f"The ladder is within 7.5 m [source: {mark}].", messages)
    assert entry.get("doc_id") == document
    # A document that does not state the figure is never its source, however well it is named.
    assert _one(f"The ladder is within 9.5 m [source: {mark}].", messages)["source"] is None


@pytest.mark.parametrize("claim,document", [
    ("Quay Lifting Plan rev B, crane table", None),  # the plan was read and does not hold it
    ("general knowledge", SPEC[0]),                  # no document is named: the only one that holds it
])
def test_the_only_document_that_holds_a_figure_does_not_stand_in_for_the_one_named(claim, document):
    messages = _turn("What is the area?", _hit(PLAN, "The crane stands on mats."), _hit(SPEC, "Each bay is 160 m2."))
    (given,) = _sheet(messages, [_given(160, "m2", claim)])["givens"]
    assert given["origin"].get("doc_id") == document


@pytest.mark.parametrize("written,typed", [("-43", 43), ("43", -43)])
def test_a_given_with_its_sign_turned_is_not_the_users(written, typed):
    messages = _turn(f"The level is {written} m.")
    (given,) = _sheet(messages, [_given(typed, "m", "user")])["givens"]
    assert (given["origin"]["source"], given.get("checked")) == (None, None)
    (kept,) = _sheet(messages, [_given(-typed, "m", "user")])["givens"]
    assert (kept["origin"]["source"], kept["checked"]) == (pt.SOURCE_USER, "user")


@pytest.mark.parametrize("figure,clause", [("10%", "Performance security: 10% of the amount."),
                                           ("5%", "Retention: 5% of each certificate.")])
def test_a_clause_folded_into_the_question_is_the_documents(figure, clause):
    from app.agents.runtime import _RAG_FOLD_END, _RAG_FOLD_QUESTION_MARKERS

    folded = f"{clause}\n{_RAG_FOLD_END}{_RAG_FOLD_QUESTION_MARKERS[-1]}What does the contract say?"
    ctx = {"role": "system", "content": "REFERENCE CONTEXT\n[doc_id=d1 chunk=0 score=0.900 class=project_corpus "
                                        f"layer=own page=3 src=quay_contract.pdf] {clause}"}
    _out, (entry,) = cp.figure_provenance(f"It says {figure}.", ctx, [{"role": "user", "content": folded}])
    assert (entry["source"], entry["doc_id"], entry["page"]) == (pt.SOURCE_PROJECT, "d1", 3)


@pytest.mark.parametrize("passage,quoted", [
    ("Defects last 140 days. Notice is in writing.", "Defects last 140 days."),
    ("Defects last 140 days. A second term of 140 days may follow.", None),
])
def test_a_sentence_is_quoted_only_when_it_alone_states_the_figure(passage, quoted):
    entry = _one(f"It is 140 days [source: {SPEC[1]}].", _turn("How long?", _hit(SPEC, passage, 7)))
    assert (entry["doc_id"], entry["page"], entry.get("sentence")) == (SPEC[0], 7, quoted)


# -- a given: the source the model wrote on it, checked ---------------------------

@pytest.mark.parametrize("level", [645.06, 645.18])
@pytest.mark.parametrize("first,second", [(OLD, NEW), (NEW, OLD)])
def test_the_document_named_on_the_given_wins_in_either_order(level, first, second):
    messages = _turn("What level?", _hit(first, f"Top at {level} m."), _hit(second, f"Top at {level} m.", 2))
    work = _sheet(messages, [_given(level, "m", f"{NEW[1]}, plan")])
    entry = _one(f"The top is at {level} m.", messages, work)
    assert (entry["doc_id"], entry["given"]) == (NEW[0], "g1")
    assert work["givens"][0]["checked"] == "passage"


@pytest.mark.parametrize("value,unit,near", [(645.5, "m", "645.06 m"), (1204, "m3", "1,205 m3")])
def test_a_near_number_confirms_nothing_and_the_claim_that_failed_is_said(value, unit, near):
    messages = _turn("What is it?", _hit(PLAN, f"It is {near}."))
    entry = _one(f"It is {value:,} {unit}.", messages, _sheet(messages, [_given(value, unit, PLAN[1])]))
    assert (entry["source"], entry["flag"]) == (None, pt.FLAG_NOT_THERE.format(PLAN[1]))


@pytest.mark.parametrize("claim", ["Marine Works Bill, item 4", "a drawing nobody opened"])
def test_a_document_never_read_is_said_not_replaced(claim):
    messages = _turn("What is it?", _hit(PLAN, "The hook block is 12 kg."))
    entry = _one("It is 77 kg.", messages, _sheet(messages, [_given(77, "kg", claim)]))
    assert (entry["source"], entry["flag"]) == (None, pt.FLAG_NOT_THERE.format(claim))


@pytest.mark.parametrize("claim,document", [("the specification, clause 4", SPEC), ("lifting plan, p. 2", PLAN)])
def test_words_that_name_no_document_point_at_the_one_whose_name_shares_them(claim, document):
    messages = _turn("What is it?", _hit(SPEC, "Allow 48 hours."), _hit(PLAN, "Allow 48 hours."))
    work = _sheet(messages, [_given(48, "hours", claim)])
    assert _one("Allow 48 hours.", messages, work)["doc_id"] == document[0]


@pytest.mark.parametrize("cited", [SPEC, PLAN])
def test_when_the_given_names_no_document_the_answers_own_line_does(cited):
    messages = _turn("What is it?", _hit(SPEC, "Allow 48 hours."), _hit(PLAN, "Allow 48 hours."))
    work = _sheet(messages, [_given(48, "hours", "clause 14.6, p. 90")])
    assert _one(f"Allow 48 hours [source: {cited[1]}].", messages, work)["doc_id"] == cited[0]
    assert _one("Allow 48 hours.", messages, work)["source"] is None


@pytest.mark.parametrize("ask,value,unit,said", [
    ("Keep half a metre clear.", 0.5, "m", "0.5 m"), ("It takes three weeks.", 3, "weeks", "3 weeks")])
def test_a_figure_the_user_gave_in_words_is_the_users_and_says_so(ask, value, unit, said):
    messages = _turn(ask)
    work = _sheet(messages, [_given(value, unit, "user")])
    entry = _one(f"With {said}.", messages, work)
    assert (entry["source"], entry["flag"]) == (pt.SOURCE_USER, pt.FLAG_IN_WORDS)
    assert "checked" not in work["givens"][0]  # said, never a check


@pytest.mark.parametrize("value,source", [(42, pt.SOURCE_USER), (43, None)])
def test_a_given_with_no_source_written_is_the_users_only_when_they_gave_it(value, source):
    messages = _turn("It is 42 m long.")
    work = _sheet(messages, [_given(value, "m")])
    assert work["givens"][0]["source"] == ""
    assert _one(f"It is {value} m.", messages, work)["source"] == source


@pytest.mark.parametrize("change,kept", [({}, True), ({"value": 13}, False), ({"unit": "t"}, False)])
def test_a_checked_origin_lasts_only_while_the_given_stays_the_same(change, kept):
    messages = _turn("What is it?", _hit(PLAN, "The hook block is 12 kg."))
    work = _sheet(messages, [_given(12, "kg", PLAN[1])])
    given = {**_given(12, "kg", PLAN[1]), **change}
    later, _problems = ws.apply_update(ws.new_sheet("t2", "", work), {"givens": [given]})
    assert (later["givens"][0].get("origin", {}).get("doc_id") == PLAN[0]) is kept


@pytest.mark.parametrize("value,unit", [(12, "kg"), (3.5, "m")])
def test_the_model_reads_the_source_it_wrote_and_not_the_origin(value, unit):
    messages = _turn("What is it?", _hit(PLAN, f"It is {value} {unit}."))
    work = _sheet(messages, [_given(value, unit, PLAN[1])])
    assert work["givens"][0]["origin"]["doc_id"] == PLAN[0]
    (read,) = json.loads(ws.render(work))["givens"]
    assert (read["source"], "origin" in read) == (PLAN[1], False)


def test_the_model_cannot_write_an_origin():
    work, _problems = ws.apply_update(ws.new_sheet("t", ""), {"givens": [
        {**_given(5, "m"), "origin": {"source": pt.SOURCE_USER}}, _given(6, "m", gid="g2")]})
    assert all("origin" not in g for g in work["givens"])


# -- a step ------------------------------------------------------------------------

def _steps(*pairs, unit="m", a_unit="m", b_unit="-"):
    """A sheet of multiplications whose figures the user gave."""
    said = " and ".join(f"{a} {a_unit} by {b}" for a, b in pairs)
    messages, givens, steps = _turn(f"Use {said}."), [], []
    for i, (a, b) in enumerate(pairs):
        givens += [_given(a, a_unit, "user", f"g{2 * i + 1}"), _given(b, b_unit, "user", f"g{2 * i + 2}")]
        steps.append({"operator": "multiply", "a": f"g{2 * i + 1}", "b": f"g{2 * i + 2}"})
    return messages, _sheet(messages, givens, *steps)


@pytest.mark.parametrize("pairs,said,step", [
    (((8.8, 2), (9, 2)), "18 mm", "s2"),       # 17.6 rounds to it, 18 is it
    (((7.25, 2), (7.7, 2)), "15.4 mm", "s2"),  # 14.5 does not
])
def test_the_step_that_is_the_figure_beats_one_that_rounds_to_it(pairs, said, step):
    messages, work = _steps(*pairs, a_unit="mm")
    assert _one(f"Use {said}.", messages, work)["step"] == step


@pytest.mark.parametrize("a,b,said,credited", [
    (3.05, 2, "6 m", False), (0.765, 2, "2 m", False),              # one digit fits almost anything
    (5.3684, 2, "10.74 m", True), (13421.05, 2, "26,842 m", True),
])
def test_one_digit_is_never_credited_by_rounding(a, b, said, credited):
    messages, work = _steps((a, b))
    assert (_one(f"That is {said}.", messages, work).get("step") == "s1") is credited


@pytest.mark.parametrize("held,said,traced", [
    ((27.0, "d"), "27 No", False), ((6.0, "1/d"), "6 working days", False), ((60.0, "mm"), "60 days", False),
    ((12.0, "d"), "12 working days", True), ((12.0, "calendar day"), "12 working days", False),
    ((10.7368, "crane-h*day/h"), "10.74 days", True), ((80888.9, "tradesman-day*SAR/day"), "SAR 80,889", True),
    ((2360.0, "man-hour"), "2,360 hours", True), ((87.0, "same unit as specified"), "87 mm", True),
    ((0.0066666667, "1/month"), "0.6667% a month", True), ((0.015, "1/week"), "1.5% a week", True),
    ((0.0066666667, "-"), "0.6667% a month", True), ((628.4, "m"), "628.4 m in the second week", True),
])
def test_a_figure_is_on_a_line_only_when_the_two_units_can_be_one_quantity(held, said, traced):
    row = fs.Row("s1", held[0], (held[1],), {"source": pt.SOURCE_CALCULATOR, "step": "s1"})
    (entry,) = fs.mark(f"It takes {said}.", fs.Turn([], [row], "", False), [])
    assert (entry.get("step") == "s1") is traced


@pytest.mark.parametrize("held,said", [(-2.57, "2.57 m"), (-87.0, "87 m")])
def test_a_turned_sign_traces_to_the_step_with_what_it_holds_and_no_source(held, said):
    row = fs.Row("s1", held, ("m",), {"source": pt.SOURCE_CALCULATOR, "step": "s1"})
    (entry,) = fs.mark(f"It is {said} below.", fs.Turn([], [row], "", False), [])
    assert (entry["source"], entry["traces_to"]) == (None, "s1")
    assert entry["flag"] == pt.FLAG_OTHER_SIGN.format("s1", f"{held:,.10g} m")


@pytest.mark.parametrize("value,unit", [(10, "%"), (15, "m")])
def test_two_lines_that_hold_the_figure_equally_are_both_shown(value, unit):
    said = f"{value}{'' if unit == '%' else ' '}{unit}"
    messages = _turn(f"Take {said}.", _hit(PLAN, f"Allow {said}.", 4))
    work = _sheet(messages, [_given(value, unit, "user"), _given(value, unit, PLAN[1], "g2")])
    entry = _one(f"It is {said}.", messages, work)
    assert entry["source"] == pt.SOURCE_USER
    assert [(a["id"], a["doc_name"], a["page"]) for a in entry["also"]] == [("g2", PLAN[1], 4)]


@pytest.mark.parametrize("guess", [31, 47])
def test_a_step_worked_on_a_number_nobody_gave_is_traced_and_not_credited(guess):
    messages = _turn("It is 12 m long.")
    work = _sheet(messages, [_given(12, "m", "user"), _given(guess, "-", "", "g2")],
                  {"operator": "multiply", "a": "g1", "b": "g2"})
    entry = _one(f"That is {12 * guess} m.", messages, work)
    assert (entry["source"], entry["traces_to"]) == (None, "s1")


# -- a tool ------------------------------------------------------------------------

@pytest.mark.parametrize("given,unit,worked", [(2, "t", 340), (7.5, "kW", 95)])
def test_a_tool_is_the_source_of_what_it_worked_out_never_of_what_it_was_given(given, unit, worked):
    messages = _turn("Plan it.", _hit(PLAN, f"The hoist is {given} {unit}.")) + _call(
        "run_workflow", {"workflow": "lifting", "size": given},
        {"ok": True, "workflow": "lifting", "answer": f"For {given} {unit} allow {worked} days."}, "c2")
    marks = _marks(f"A {given} {unit} hoist [source: {PLAN[1]}] takes {worked} days.", messages)
    assert [e.get("doc_id") or e["source"] for e in marks] == [PLAN[0], pt.SOURCE_CALCULATOR]


@pytest.mark.parametrize("title,said", [("Loaded truck speed on haul roads", "35 km/h"), ("Blockwork output", "11 m2")])
def test_a_figure_read_from_an_encoded_entry_names_the_entry(title, said):
    entry = {"id": "rule_x1", "title": title, "text": f"Take {said}.",
             "provenance": {"source": "Site Practice Notes", "verified_against_standard": True}}
    messages = _turn("Which?") + _call("advisor_lookup", {"query": "it"}, {"ok": True, "result": {"matches": [entry]}})
    number, unit = said.split(" ")
    work = _sheet(messages, [_given(float(number), unit, f"knowledge rule_x1, {title}")])
    mark = _one(f"Take {said}.", messages, work)
    assert (mark["source"], mark["doc_name"]) == (pt.SOURCE_GENERAL, title)


@pytest.mark.parametrize("value, unit, source", [
    (640, "mm", "user_text"), ("640", "mm", "user_text"), (2.75, "m", "document:d7#4"), (81, "m", ""),
    ("poured by crane", "m", ""), (True, "m", ""), (float("nan"), "m", "")])
def test_a_calculators_input_is_the_users_or_a_documents_or_nobodys(value, unit, source):
    texts = [fs.Holder("user", {}, text="the slab is 640 mm thick"),
             fs.Holder("passage", {"doc_id": "d7", "chunk_index": 4}, text="cover the pipe with 2.75 m of fill")]
    assert fs.source_of_input(value, unit, texts) == source


@pytest.mark.parametrize("unit, counted", [
    ("SAR per m", ["SAR"]), ("m3 per day", ["m3"]), ("SAR/m", ["SAR"]), ("crane-h*day/h", ["crane-h", "day"]), ("", [])])
def test_what_a_unit_counts_is_read_before_its_per(unit, counted):
    assert fs._heads(unit) == counted


@pytest.mark.parametrize("size, written, held, unit, fit", [
    (2500, "mm", 2.5, "m", fs.SAME_UNIT), (18, "t", 18000, "kg", fs.SAME_UNIT),
    (2500, "mm", 2.4, "m", 0), (18, "t", 17000, "kg", 0)])
def test_one_quantity_in_two_units_of_its_kind_is_the_same_unit(size, written, held, unit, fit):
    assert fs._fit_at(size, 0, written, "", held, unit, False) == fit


@pytest.mark.parametrize("text, named", [
    ("As the crane planner gives it", True), ("from the CRANE PLANNER.", True), ("from the planner", False), ("", False)])
def test_a_line_names_a_holder_by_what_the_platform_calls_it(text, named):
    assert fs._named(text, fs.Holder("run", {}, names=("crane planner",))) is named


# -- who can own a figure, one rule at a time --------------------------------

def _turn_of(*records):
    from types import SimpleNamespace

    return SimpleNamespace(records=[cp.EvidenceRecord(**r) for r in records])


@pytest.mark.parametrize("kind", ["retrieval", "user"])
def test_a_record_with_no_text_owns_nothing(kind):
    said = {"kind": kind, "text": "a kerb of 340 mm", "doc_id": "d7", "source_name": "Kerbs.pdf"}
    assert len(fs.holders(_turn_of(said))) == 1
    assert fs.holders(_turn_of({**said, "text": ""})) == []


@pytest.mark.parametrize("answer, held", [("The gang needs 42 days.", 42), ("It comes to 16.5 m3.", 16.5)])
def test_a_workflows_answer_owns_its_figures_and_one_that_failed_owns_none(answer, held):
    rec = cp.EvidenceRecord(kind="tool_run", tool="run_workflow", inputs="{}")
    payload = {"ok": True, "workflow": "gang_plan", "answer": answer}
    [own] = fs._run_holders(rec, payload)
    assert own.entry["formula"] == "gang_plan" and [n for n, _u in own.returned] == [held]
    assert fs._run_holders(rec, {**payload, "ok": False}) == []


@pytest.mark.parametrize("deep, found", [(1, 1), (5, 1), (7, 0), (12, 0)])
def test_an_entry_is_looked_for_to_a_bounded_depth(deep, found):
    nested = {"id": "rule:kerb", "title": "Kerb rule"}
    for _ in range(deep):
        nested = {"in": nested}
    assert len(fs._entries(nested)) == found


@pytest.mark.parametrize("title, names", [
    ("Kerb laying rule", ("rule:kerb", "kerb", "kerb laying rule")), ("Kerbs", ("rule:kerb", "kerb"))])
def test_an_entry_is_named_by_its_id_and_by_a_title_of_several_words(title, names):
    assert fs._entry_holder({"id": "rule:kerb", "title": title}).names == names


@pytest.mark.parametrize("days", [12.5, 7.0])
def test_a_calculators_output_carries_the_unit_it_declares(days):
    assert fs._calculator_quantities("crew_sizing", {"crew_days": days, "notes": "3 gangs"}, "{}") == ((days, "days"),)
    assert fs._calculator_quantities("crew_sizing", {"crew_days": days, "crew_days_unit": "week"}, "{}") == ((days, "week"),)


@pytest.mark.parametrize("name", ["kerb_laying_norms.md", "quay_wall_rules.md"])
def test_a_library_document_is_also_named_by_the_title_shown_for_it(name):
    from app.agents.driver.sources import library_title

    shown = library_title(name).lower()
    assert shown in fs._document_names("d7", name, "general_knowledge")
    assert shown not in fs._document_names("d7", name, "own")


@pytest.mark.parametrize("value, traced", [("soon", None), (None, None), (640, {"kind": "user", "source": pt.SOURCE_USER})])
def test_a_given_that_is_no_number_has_no_origin(value, traced):
    held = [fs.Holder("user", {"source": pt.SOURCE_USER}, text="the slab is 640 mm thick")]
    assert fs.origin_of(_given(value, "mm", "user"), {}, held) == traced


def _passage(document, text, chunk=0):
    return fs.Holder("passage", {"source": pt.SOURCE_PROJECT, "doc_id": document[0], "doc_name": document[1],
                                 "page": None, "chunk_index": chunk},
                     fs._document_names(document[0], document[1]), text=text)


@pytest.mark.parametrize("line, own", [
    ("640 mm, Harbour Specification.pdf and Quay Lifting Plan.pdf", PLAN), ("640 mm, Harbour Specification.pdf", SPEC),
    ("640 mm thick", PLAN)])
def test_the_document_of_a_given_stays_when_the_line_names_it_too(line, own):
    used = [_passage(SPEC, "slab 640 mm"), _passage(PLAN, "slab 640 mm")]
    figure = fs._figure_given(640, "mm")
    got = fs._cited_on(line, {"figure": "640 mm", **used[1].entry}, figure, used)
    assert (got["doc_id"], got["figure"]) == (own[0], "640 mm")


@pytest.mark.parametrize("chunk", [0, 3])
def test_the_passage_of_a_settled_given_is_found_by_its_document_and_place(chunk):
    held = [_passage(SPEC, "slab 640 mm", 0), _passage(SPEC, "slab 640 mm", 3), fs.Holder("passage", {}, text="640 mm")]
    turn = fs.Turn(held, [], "", False)
    assert fs._holder_of(held[0].entry | {"chunk_index": chunk}, turn) is held[1 if chunk else 0]
    assert fs._holder_of({"doc_id": None}, turn) is None


@pytest.mark.parametrize("kind, layer, own", [
    ("search", "own", ("passage", pt.SOURCE_PROJECT)), ("search", "general_knowledge", ("passage", pt.SOURCE_GENERAL)),
    ("computed", "own", ("tool", pt.SOURCE_CALCULATOR))])
def test_a_reader_of_a_named_document_hands_on_that_documents_figures(monkeypatch, kind, layer, own):
    from types import SimpleNamespace

    from app.agents.core import tool_registry

    monkeypatch.setattr(tool_registry, "result_spec", lambda _name: SimpleNamespace(kind=kind, display_name="Rows read"))
    payload = {"ok": True, "result": {"document_id": "d7", "filename": "Kerbs.pdf", "layer": layer}}
    monkeypatch.setattr(cp, "tool_results", lambda _ev: [(cp.EvidenceRecord(kind="tool_run", tool="rows"), payload, [(340.0, "mm")])])
    [holder] = fs._tool_holders(None)
    assert (holder.kind, holder.entry["source"]) == own and holder.returned == ((340.0, "mm"),)
    assert (holder.entry.get("doc_id") == "d7") is (kind == "search")


@pytest.mark.parametrize("entry, traces", [
    ({"source": pt.SOURCE_CALCULATOR, "formula": "crew_sizing"}, "crew_sizing"), ({"source": pt.SOURCE_CALCULATOR}, "a tool result"),
    ({"source": pt.SOURCE_CALCULATOR, "formula": "crew_sizing", "step": "s2"}, "s2")])
def test_a_figure_of_a_calculator_says_which_one_it_traces_to(entry, traces):
    assert fs._worded({"figure": "12 days", **entry})["flag"] == pt.FLAG_TRACES.format(traces)


@pytest.mark.parametrize("returned, held", [(((12.0, "days"),), [(12.0, "days")]), (((4.0, "kerbs"),), [(4.0, "kerbs")]), ((), [])])
def test_a_tool_owns_what_it_returned_and_not_the_numbers_of_its_text(returned, held):
    tool = fs.Holder("tool", {}, text="340 mm of kerb", returned=returned)
    assert tool.loose == held and tool.written == held
    assert fs.Holder("passage", {}, text="340 mm of kerb").loose == [(340.0, "mm")]


@pytest.mark.parametrize("length, bands", [(640, [1, 2, 3]), (75, [4, 5])])
def test_each_input_of_a_calculator_run_says_where_it_was_read(length, bands):
    texts = [fs.Holder("user", {}, text=f"the kerb is {length} mm")]
    rows = cp._input_rows("x", {"length": length, "depth": 81, "loads": bands, "rate": 7}, texts, {"rate": "project_data"})
    assert [(r["name"], r["value"], r["source"]) for r in rows] == [
        ("length", length, "user_text"), ("depth", 81, "unresolved"),
        ("loads", f"{len(bands)} bands", "unresolved"), ("rate", 7, "project_data")]


@pytest.mark.parametrize("envelope, badge", [
    ({"provenance": "kernel", "standard": "ACI 318", "certified": True}, ("kernel", "ACI 318", True)), ({}, None)])
def test_a_calculator_run_is_shown_with_its_method_and_what_it_had_to_assume(envelope, badge):
    credit = cp._CalculatorCredit("construction_calc", "crew_sizing", [], {"hours": 8}, [12.0],
                                  default_lines=["hours a day 8"], envelope=envelope)
    entry = cp._credit_entry(credit, [])
    assert (entry["source"], entry["formula"], entry["defaults"]) == (pt.SOURCE_CALCULATOR, "crew_sizing", ["hours a day 8"])
    assert (tuple(entry[k] for k in ("provenance", "standard", "certified")) if badge else None) == badge
    assert ("certified" in entry) is bool(badge)


@pytest.mark.parametrize("text, value, others", [
    ("Cure for 7 days. Strike at 28 days. Again 28 days. Depth 150 mm.", 7, [("28 days", "Strike at 28 days.")]),
    ("Cure for 7 days. Depth 150 mm.", 7, []), ("Lap 75 mm. Cover 40 mm.", 75, [("40 mm", "Cover 40 mm.")])])
def test_other_figures_of_the_same_unit_come_once_each_with_their_sentence(text, value, others):
    first, _value = next(iter(cp._figure_mentions(text)))
    assert cp._competing_figure_sentences(text, value, cp._figure_unit(first)) == others


@pytest.mark.parametrize("layer, source", [("own", pt.SOURCE_PROJECT), ("general_knowledge", pt.SOURCE_GENERAL), (None, pt.SOURCE_PROJECT)])
def test_a_passage_is_shown_with_its_document_page_and_layer(layer, source):
    rec = cp.EvidenceRecord(kind="retrieval", text="x", doc_id="d7", source_name="Kerbs.pdf", page=4, chunk_index=2, layer=layer)
    assert cp._entry_for_record(rec) == {"source": source, "doc_id": "d7", "doc_name": "Kerbs.pdf", "page": 4, "chunk_index": 2}


@pytest.mark.parametrize("told, worked, assumed, rests", [
    ("the kerb is 640 m, twice", [], [], pt.SOURCE_CALCULATOR), ("lay the kerb", [], [], ""),
    ("lay the kerb", [(640.0, "m")], [], pt.SOURCE_OWN), ("lay the kerb", [], [(640.0, "m")], ws.ASSUMPTION)])
def test_a_step_rests_on_what_was_given_or_on_the_weakest_that_gave_it(told, worked, assumed, rests):
    messages = _turn(told)
    work = _sheet(messages, [_given(640, "m", "user")], {"operator": "add", "a": "g1", "b": "g1"})
    evidence = cp.build_evidence(None, messages, tool_passages=True)
    rested = cp._rested(evidence, work, (worked, assumed, {}))
    assert rested("s1") == rests
    assert cp._rested(evidence, work, (worked, assumed, {"s1": pt.SOURCE_OWN}))("s1") == (pt.SOURCE_OWN if rests else "")
    if not worked and not assumed:
        assert (cp.figure_marks(["It comes to 1,280 m."], messages, work)[0]["source"] or "") == rests


@pytest.mark.parametrize("value, marked", [("soon", {}), (640, {"checked": "user", "origin": {"kind": "user", "source": pt.SOURCE_USER}})])
def test_only_a_given_that_is_a_number_is_marked(value, marked):
    from app.agents.driver import loop

    messages = _turn("the slab is 640 mm thick")
    work = {"givens": [_given(value, "mm", "user")], "plan": [], "steps": []}
    for out in (ws.mark_given(work, cp.given_check(messages), cp.origin_check(messages)), loop._with_givens_marked(work, messages)):
        [given] = out["givens"]
        assert {k: given[k] for k in ("checked", "origin") if k in given} == marked
    assert "origin" not in work["givens"][0]


@pytest.mark.parametrize("unit, names_none", [("count", True), ("kerbs", True), ("mm", False), ("days", False)])
def test_a_label_is_a_unit_that_names_no_unit(unit, names_none):
    assert fs._label(unit) is names_none


@pytest.mark.parametrize("entry, name", [({"doc_id": "d7", "doc_name": "Kerbs.pdf"}, "d7"), ({"doc_name": "Kerbs.pdf"}, "Kerbs.pdf")])
def test_a_document_is_known_by_its_id_else_by_its_name(entry, name):
    assert fs.Holder("passage", entry).identity == name


@pytest.mark.parametrize("handed, line, used", [
    (False, "as Harbour Specification.pdf has it", [SPEC[0]]), (False, "nothing named", []), (True, "nothing named", [SPEC[0], PLAN[0]])])
def test_the_passages_used_are_those_named_or_put_in_front_of_the_model(handed, line, used):
    held = [_passage(SPEC, "640 mm"), _passage(PLAN, "640 mm"), fs.Holder("user", {}, text="640 mm")]
    assert [h.entry["doc_id"] for h in fs.used_by(line, fs.Turn(held, [], "", handed))] == used
    assert [h.entry["doc_id"] for h in fs.used_by("", fs.Turn(held, [], PLAN[1], False))] == [PLAN[0]]


@pytest.mark.parametrize("rests", [pt.SOURCE_CALCULATOR, pt.SOURCE_OWN, ""])
def test_the_lines_of_a_sheet_are_its_givens_and_its_steps(rests):
    messages = _turn("the kerb is 640 m")
    work = _sheet(messages, [_given(640, "m", "user")], {"operator": "add", "a": "g1", "b": "g1"})
    rows = fs.rows_of(work, [], lambda _step: rests)
    assert [(r.id, r.value, r.source["source"]) for r in rows] == [
        ("g1", 640, pt.SOURCE_USER), ("s1", 1280, rests or None)]
    assert fs.rows_of(None, [], lambda _step: rests) == [] == fs.rows_of({}, [], lambda _step: rests)


@pytest.mark.parametrize("line, first, second", [
    ("640 mm as Harbour Specification.pdf has it", SPEC, PLAN), ("640 mm as Quay Lifting Plan.pdf has it", PLAN, SPEC)])
def test_of_two_lines_that_hold_a_figure_the_one_the_answer_names_comes_first(line, first, second):
    """The sort ``key`` of ``_from_rows``: the row whose document the line names goes first."""
    held = [_passage(SPEC, "640 mm"), _passage(PLAN, "640 mm")]
    rows = [fs.Row(f"g{i}", 640.0, ("mm",), h.entry) for i, h in enumerate(held, 1)]
    got = fs._from_rows(fs._figure_given(640, "mm"), rows, line, fs.Turn(held, rows, "", False))
    assert got["doc_id"] == first[0] and [a["doc_id"] for a in got["also"]] == [second[0]]


@pytest.mark.parametrize("value, written", [(1234567.890123, "1,234,567.890123"), (98765432.10987, "98,765,432.10987")])
def test_what_a_step_holds_is_said_with_every_digit(value, written):
    rows = [fs.Row("s1", -value, ("m",), {"source": pt.SOURCE_CALCULATOR, "step": "s1"})]
    got = fs._from_rows(fs._figure_given(value, "m"), rows, "", fs.Turn([], rows, "", False))
    assert (got["source"], got["held"]) == (None, f"-{written} m")
