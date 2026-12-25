"""What the platform adds to an answer or takes out of it is said once, and as
it is: an assumption and a calculator credit are each stated once, a block the
platform wrote says so, a sentence taken out is told with its reason, and a
reply that is not there says why. Every figure and name is invented."""
from __future__ import annotations

import json

import pytest

from app.agents import citation_provenance as cp
from app.agents.core import computed_answer
from app.agents.driver import render, sheet as ws, sources
from app.lib.source_labels import calculator_label, default_sentence
from tests.test_fragment_is_never_an_answer import _turn, calc_reply, synthetic_formula, text_reply  # noqa: F401

VOLUME = {"length_m": 5, "width_m": 2, "thickness_m": 0.5}


def _calc_messages(params, result, name="concrete_volume"):
    call = {"id": "c1", "function": {"name": "construction_calc",
                                     "arguments": json.dumps({"calculation": name, "params": params})}}
    return [{"role": "user", "content": "How much is it?"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "name": "construction_calc",
             "content": json.dumps({"status": "success", "calculation": name, "result": result})}]


def _run(name, params):
    from app.lib.construction_formulas import run_calculation

    out = run_calculation(name, dict(params))
    assert out["status"] == "success", out
    return out


# -- an assumption is stated once ---------------------------------------------------

@pytest.mark.parametrize("sides", [(5, 2, 0.5), (4, 3, 0.25)])
def test_a_default_the_result_block_states_is_not_stated_again(sides):
    params = dict(zip(VOLUME, sides))
    envelope = _run("concrete_volume", params)
    said = render.defaults_taken(envelope)
    assert said and {calc for calc, _, _ in said} == {"concrete_volume"}
    block = "\n".join(render.result_lines(envelope, params))
    s, problems = ws.apply_update(ws.new_sheet("t", "q"), {
        "plan": [{"id": "s1", "entry": "formula:concrete_volume", "inputs": params, "output": "volume_m3"}]})
    assert problems == []
    s = ws.run_step(s, "s1", "c")
    line, = ws.assumed_lines(s)
    words = line.partition(": ")[2].rstrip(".")
    assert "Assumed, not given: " in block and all(w in block for w in words.split("; "))
    assert ws.assumed_lines(s, said) == []
    # and one the block did not state is still said
    assert ws.assumed_lines(s, said[1:]) and set(ws.defaults_stated(s)) == set(said)


@pytest.mark.parametrize("sheet", [None, "words", {"steps": []}])
def test_a_sheet_with_no_finished_step_took_no_default(sheet):
    assert ws.defaults_stated(sheet) == []


@pytest.mark.parametrize("envelope,rows", [
    ({"calculation": "concrete_volume", "result": {"defaults_used": [{"parameter": "count", "value": 1}]}},
     [("concrete_volume", "count", 1)]),
    ({"calculation": "concrete_volume", "defaults_used": [{"parameter": "count", "value": 1}]},
     [("concrete_volume", "count", 1)]),
    ({"calculation": "concrete_volume", "result": "words"}, []),
])
def test_the_defaults_of_a_run_are_read_wherever_it_holds_them(envelope, rows):
    from app.lib import formula_registry

    if "count" not in formula_registry.parameters(formula_registry.get("concrete_volume")):
        name = next(iter(k for k, _v in ((r["parameter"], 1) for r in _run("concrete_volume", VOLUME)["result"][
            "defaults_used"])))
        envelope = json.loads(json.dumps(envelope).replace('"count"', json.dumps(name)))
        rows = [(c, name, v) for c, _, v in rows]
    assert render.defaults_taken(envelope) == rows
    assert bool(render._default_rows(envelope)) is bool(rows)


@pytest.mark.parametrize("value,other", [(1.8, 2.4), (3, 5)])
def test_a_default_already_said_is_left_out_of_the_closing_notes(monkeypatch, value, other):
    first = default_sentence("fall_arrest_force", "free_fall_m", value)
    second = default_sentence("fall_arrest_force", "worker_mass_kg", other)
    monkeypatch.setattr(cp, "_missing_default_lines", lambda *a: f"{first}\n{second}")
    both = cp.closing_notes("The force is 6 kN.", [])
    assert first in both and second in both
    one = cp.closing_notes("The force is 6 kN.", [], said=[("fall_arrest_force", "free_fall_m", value)])
    assert first not in one and second in one


# -- a credit is stated once ----------------------------------------------------------

@pytest.mark.parametrize("tool,args", [("payment_certificate", {"gross_valuation": 2_400_000}),
                                       ("cash_flow_forecast", {"contract_value": 90_000})])
def test_a_tool_the_notes_already_credit_is_not_credited_again(tool, args):
    line = sources.tool_credit_lines([(tool, args)])
    assert line.startswith("Calculated with: ")
    name = line.partition(": ")[2].partition(" (")[0]
    for said in (f"The net is 5.\n\nSource: {name} (gross 7)", f"Calculated with: {name}"):
        assert sources._credited(name, said) and sources.tool_credit_lines([(tool, args)], said) == ""
    for said in (f"{name} gives 5.", f"Source: {name} register", f"Based on: {name}", ""):
        assert not sources._credited(name, said) and sources.tool_credit_lines([(tool, args)], said) == line


# -- what is taken out is told, as it is ------------------------------------------------

@pytest.mark.parametrize("count,words", [(1, "1 sentence was removed"), (3, "3 sentences were removed")])
def test_the_note_counts_the_sentences_cut(count, words):
    note = cp._sentences_removed_note(count)
    assert words in note and "nothing this turn read backs that" in note and "unchanged" not in note
    assert cp._sentences_removed_note(0) == ""
    assert cp._removal_notes((True, count)) == cp.UNVERIFIED_NOTE + note
    assert cp._removal_notes((False, 0)) == "" and "unchanged" not in cp.UNVERIFIED_NOTE


@pytest.mark.parametrize("cut", [
    "The retrieved excerpts state that the pour needs a second truck.",
    "According to the knowledge base the slab must be cured for nine days.",
])
@pytest.mark.parametrize("sides", [(5, 2, 0.5), (4, 3, 0.25)])
def test_a_sentence_taken_out_is_always_told(cut, sides):
    params = dict(zip(VOLUME, sides))
    result = _run("concrete_volume", params)["result"]
    figure = f"{result['volume_m3']:g}"
    answer = f"The slab takes {figure} m3 of concrete. {cut}"
    messages = _calc_messages(params, result)
    whole = cp.gate(answer, None, messages)
    assert cut not in whole and "1 sentence was removed from this answer" in whole
    assert "content is unchanged" not in whole
    # one piece of a streamed answer: counted, and told once at the end
    token = cp._REMOVED_IN_PIECE.set((False, 0))
    try:
        for _ in range(2):
            assert cut not in cp.gate(answer, None, messages, annotate=False)
        assert cp._REMOVED_IN_PIECE.get() == (False, 2)
        assert "2 sentences were removed" in cp.closing_notes(answer, messages, removed=cp._REMOVED_IN_PIECE.get())
    finally:
        cp._REMOVED_IN_PIECE.reset(token)


@pytest.mark.parametrize("name", ["plank_log.pdf", "timber_schedule.xlsx"])
def test_a_source_taken_out_alone_says_only_that(name):
    out = cp.gate(f"Grade B is used.\nSource: {name} p.4", None, [{"role": "user", "content": "Which grade?"}])
    assert "Grade B is used." in out and cp.UNVERIFIED_NOTE.strip() in out and "sentence" not in out


# -- the platform's block, and a reply that is not there ------------------------------------

@pytest.mark.parametrize("length,width,area", [(2, 3, "6 m"), (4, 5, "20 m")])
def test_a_block_under_an_empty_heading_says_the_platform_wrote_it(monkeypatch, length, width, area):
    heading = "## The plank area worked from the two sides that you gave me"
    text, _ = _turn(monkeypatch, f"Plank {length} m by {width} m, what area?",
                    [calc_reply(length, width), text_reply(heading)])
    said = computed_answer.LABELS["en"]["by_platform"]
    assert text.index(heading) < text.index(said) < text.index("Result: ") and area in text
    assert text.count(said) == 1


@pytest.mark.parametrize("user,length,width,language", [
    ("Plank 2 m by 3 m, what area?", 2, 3, "en"), ("ما مساحة اللوح؟", 4, 5, "ar")])
def test_a_result_shown_for_a_missing_reply_says_so(monkeypatch, user, length, width, language):
    text, _ = _turn(monkeypatch, user, [calc_reply(length, width), text_reply("QRZ", finish="length")])
    lab = computed_answer.LABELS[language]
    assert lab["by_platform"] in text or lab["from_tools"] in text
    assert "QRZ" not in text


@pytest.mark.parametrize("finish,why", [
    ("length", "why_length"), ("content_filter", "why_content_filter"), ("out_of_time", "why_out_of_time"),
    ("tool_calls", "why_tool_calls"), ("", "why_stop"), ("unreported", "why_stop"), ("stop", "why_stop"),
    ("a new word", "why_other"),
])
@pytest.mark.parametrize("language", ["en", "ar"])
def test_the_incomplete_line_gives_the_reason(finish, why, language):
    line = computed_answer.incomplete_line(language, finish)
    assert computed_answer.LABELS[language][why] in line and "{" not in line


@pytest.mark.parametrize("stub,finish,why", [("QRZ", "length", "why_length"), ("Vexl", "content_filter", "why_content_filter")])
def test_a_withheld_reply_reaches_the_user_with_its_reason(monkeypatch, stub, finish, why):
    text, _ = _turn(monkeypatch, "What do the plank rows add up to?", [text_reply(stub, finish=finish)])
    assert text.strip() == computed_answer.incomplete_line("en", finish)
    assert computed_answer.LABELS["en"][why] in text


@pytest.mark.parametrize("held", [(True, 0), (True, 4), (False, 2)])
def test_a_turn_does_not_tell_what_another_turn_lost(monkeypatch, held):
    """A delegated turn runs in a copy of its asker's context."""
    import asyncio

    from app.agents.driver import llm, loop
    from tests.test_driver_mode import _agent, _no_retrieval

    words = "The slab is poured on the third day of the week, as you said."
    _no_retrieval(monkeypatch)

    async def reply(*_a, **_k):
        yield "content", words
        yield "done", {"status": "success", "finish_reason": "stop",
                       "message": {"role": "assistant", "content": words}}

    monkeypatch.setattr(llm, "stream", reply)

    async def turn():
        cp._REMOVED_IN_PIECE.set(held)
        return [e async for e in loop.stream(_agent(), user_message="When is it poured?")]

    text = "".join(e.get("content", "") for e in asyncio.run(turn()) if e.get("type") == "token")
    assert "third day" in text and "removed" not in text and cp.UNVERIFIED_NOTE.strip() not in text


def test_the_calculator_label_is_what_a_source_line_starts_with():
    assert sources._credited(calculator_label("concrete_volume", {}), "Source: " + calculator_label(
        "concrete_volume", VOLUME))


@pytest.mark.parametrize("name, read", [
    ("variation_order_manager", "Variation order manager"), ("generate_wbs", "Generate wbs"),
])
def test_a_workflow_is_named_as_people_read_it(name, read):
    from app.agents.driver import routes

    assert routes.display_name(name) == read
