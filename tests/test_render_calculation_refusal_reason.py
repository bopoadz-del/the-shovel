"""A calculator that refused with a reason (an envelope with ``error`` and no
``missing`` or ``question``) is told to the model as "did not run" and its own
reason, word for word, on the working sheet and off it, never as an input to
supply and a call to make again. An envelope that asks (``missing`` or a
``question``) is told exactly as before. Every bidder, weight and reason below
is invented for the test; the model is scripted."""
from __future__ import annotations

import asyncio
import json

import pytest

from app.agents.driver import llm, loop, render, trace_store
from app.lib.construction_formulas import run_calculation
from tests.lane5_core_support import install_driver_stream

CALC = "bid_weighted_totals"
HEAD = "Weighted totals of bid scores — platform calculator"
RETRY_WORDS = ("bare number", "call it again", "Ask the user for the inputs")


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("DRIVER_MODE", raising=False)
    install_driver_stream(monkeypatch)
    trace_store.forget_held()
    yield
    trace_store.forget_held()


def _params(price, technical, delivery):
    return {"bidders": [{"name": "Bidder North", "price": 80, "technical": 70, "delivery": 90},
                        {"name": "Bidder South", "price": 75, "technical": 85, "delivery": 60}],
            "weights": {"price": price, "technical": technical, "delivery": delivery}}


def _refusal(params):
    envelope = run_calculation(CALC, params)
    assert envelope["status"] != "success" and not envelope.get("missing") and not envelope.get("question")
    return envelope


# --- render_calculation, the one changed function -------------------------------

@pytest.mark.parametrize("on_sheet", [True, False])
@pytest.mark.parametrize("weights,total", [((60, 30, 20), "110"), ((70, 30, 20), "120")])
def test_render_calculation_tells_the_formulas_refusal_word_for_word(weights, total, on_sheet):
    params = _params(*weights)
    envelope = _refusal(params)
    reason = envelope["error"]
    assert f"The weights add to {total}, not 100" in reason
    told = render.render_calculation(envelope, params, on_sheet=on_sheet)
    assert told == f"{HEAD}: did not run. Its reason: {reason}"
    for words in RETRY_WORDS:
        assert words not in told


@pytest.mark.parametrize("on_sheet,told", [
    (True, f"{HEAD}: did not run; needs input (weights). Its question: What weight does each criterion carry?"
           " Supply each input as a bare number in the calculator's own unit from a given, an earlier step or"
           " a document and call it again, or record it under missing and ask the user."),
    (False, f"{HEAD}: did not run; needs input (weights). Its question: What weight does each criterion carry?"
            " Supply each input as a bare number in the calculator's own unit from a given, an earlier step or"
            " a document and call it again, or ask the user for it."),
])
def test_render_calculation_tells_an_envelope_that_asks_as_before_even_with_an_error(on_sheet, told):
    # The error text of an ask envelope (a bind message, or the question
    # again) does not replace the ask: pinned on main and on this head.
    for error in ("Bad parameters: missing required weights.", "What weight does each criterion carry?"):
        envelope = {"calculation": CALC, "status": "needs_input", "missing": ["weights"],
                    "question": "What weight does each criterion carry?", "error": error}
        assert render.render_calculation(envelope, {}, on_sheet=on_sheet) == told


@pytest.mark.parametrize("on_sheet,told", [
    (True, f"{HEAD}: did not run; needs input. Its question: {{q}} Supply each input as a bare number in the"
           " calculator's own unit from a given, an earlier step or a document and call it again, or record"
           " it under missing and ask the user."),
    (False, f"{HEAD}: did not run; needs input. Its question: {{q}} Supply each input as a bare number in the"
            " calculator's own unit from a given, an earlier step or a document and call it again, or ask the"
            " user for it."),
])
@pytest.mark.parametrize("question", ["You wrote 1e400 for the price; what figure did you mean?",
                                      "Is the 12.5 a percentage or a fraction?"])
def test_render_calculation_tells_a_question_with_nothing_missing_as_before(on_sheet, told, question):
    # The refusal-with-a-question shape: missing is empty and the error is
    # the question again. Pinned on main and on this head.
    envelope = {"calculation": CALC, "status": "error", "needs_input": True, "missing": [],
                "rejected": [], "error": question, "question": question}
    assert render.render_calculation(envelope, {}, on_sheet=on_sheet) == told.format(q=question)


@pytest.mark.parametrize("on_sheet,told", [
    (True, f"{HEAD}: did not run; needs input (weights, bidders). Supply each input as a bare number in the"
           " calculator's own unit from a given, an earlier step or a document and call it again, or record"
           " it under missing and ask the user."),
    (False, f"{HEAD}: did not run; needs input (weights, bidders). Supply each input as a bare number in the"
            " calculator's own unit from a given, an earlier step or a document and call it again, or ask the"
            " user for it."),
])
@pytest.mark.parametrize("error", ["Bad parameters for this calculator.", None])
def test_render_calculation_tells_a_missing_input_as_before(on_sheet, told, error):
    envelope = {"calculation": CALC, "status": "needs_input", "missing": ["weights", "bidders"], "error": error}
    assert render.render_calculation(envelope, {}, on_sheet=on_sheet) == told


@pytest.mark.parametrize("on_sheet", [True, False])
@pytest.mark.parametrize("error", ["", "   ", None, 0, False])
def test_render_calculation_without_a_reason_is_told_as_before(on_sheet, error):
    envelope = {"calculation": CALC, "status": "error", "error": error}
    told = render.render_calculation(envelope, {}, on_sheet=on_sheet)
    assert "Its reason" not in told
    assert "did not run; needs input. Supply each input" in told
    tail = "record it under missing and ask the user." if on_sheet else "ask the user for it."
    assert told.endswith(tail)


@pytest.mark.parametrize("on_sheet", [True, False])
@pytest.mark.parametrize("error,shown", [
    ({"weights": 110}, "{'weights': 110}"),
    (7, "7"),
    ("x" * 10 ** 5, "x" * 10 ** 5),
    ("line one\nline two, see bid_weighted_totals", "line one\nline two, see bid_weighted_totals"),
    ("  padded reason  \n", "padded reason"),
], ids=["dict", "number", "long", "line-break-and-identifier", "padded"])
def test_render_calculation_degenerate_reasons_do_not_raise(on_sheet, error, shown):
    envelope = {"calculation": CALC, "status": "error", "error": error}
    assert render.render_calculation(envelope, {}, on_sheet=on_sheet) == f"{HEAD}: did not run. Its reason: {shown}"


@pytest.mark.parametrize("on_sheet", [True, False])
def test_render_calculation_a_blank_missing_entry_is_no_ask(on_sheet):
    for missing in ([""], ["  "]):
        envelope = {"calculation": CALC, "status": "error", "missing": missing, "error": "Weights add to 90."}
        assert render.render_calculation(envelope, {}, on_sheet=on_sheet).endswith("Its reason: Weights add to 90.")


# --- the chain: the loop's own tool message (loop.stream) ---------------------

def _agent():
    from app.agents.runtime import Agent

    return Agent(name="refusal-probe", description="probe", system_prompt="", allowed_blocks=[])


def _calls(params, sheet_mode):
    """The model's calls: off the sheet the calculator itself; on a sheet
    turn the sheet's own door (a plan step for the formula, then run_step),
    because the calculator is not offered beside it there."""
    if not sheet_mode:
        return [{"id": "c1", "type": "function", "function": {
            "name": "construction_calc", "arguments": json.dumps({"calculation": CALC, "params": params})}}]
    plan = {"plan": [{"id": "s1", "entry": f"formula:{CALC}", "output": "weight_sum", "inputs": params}]}
    return [{"id": "c1", "type": "function", "function": {"name": "sheet_update", "arguments": json.dumps(plan)}},
            {"id": "c2", "type": "function", "function": {"name": "run_step", "arguments": json.dumps({"step": "s1"})}}]


def _turn(monkeypatch, params, sheet_mode, cid):
    """The tool message the model reads back for the call that ran the formula."""
    seen = []
    replies = [
        {"content": "", "tool_calls": _calls(params, sheet_mode)},
        {"content": "The calculator refused the weights."},
        {"content": "The calculator refused the weights."},
    ]

    async def fake_call(agent, messages, offered, model="", timeout=120.0):
        seen.append([dict(m) for m in messages])
        return {"status": "success", "message": replies.pop(0)}

    monkeypatch.setattr(llm, "call", fake_call)

    async def go():
        return [e async for e in loop.stream(_agent(), user_message="Weighted totals of the two bids, please.",
                                             conversation_id=cid, project_id=None, sheet_mode=sheet_mode)]
    asyncio.run(go())
    tool_msgs = [m["content"] for m in seen[1] if m.get("role") == "tool"]
    assert len(tool_msgs) == len(_calls(params, sheet_mode))
    return tool_msgs[-1]


@pytest.mark.parametrize("sheet_mode", [True, False])
@pytest.mark.parametrize("weights", [(60, 30, 20), (70, 30, 20)])
def test_the_model_receives_the_formulas_refusal_through_the_loop(monkeypatch, weights, sheet_mode):
    params = _params(*weights)
    reason = _refusal(params)["error"]
    told = _turn(monkeypatch, params, sheet_mode, f"ws-refusal-{sum(weights)}-{int(sheet_mode)}")
    assert reason in told
    if sheet_mode:
        step = json.loads(told)["step"]
        assert step["status"] == "failed" and step["error"] == reason and "result" not in step
    else:
        assert told.startswith(f"{HEAD}: did not run.")
    for words in RETRY_WORDS:
        assert words not in told


@pytest.mark.parametrize("weights", [(60, 25, 15), (50, 30, 20)])
def test_weights_that_add_to_100_still_run_through_the_loop(monkeypatch, weights):
    told = _turn(monkeypatch, _params(*weights), False, f"ws-run-{weights[1]}")
    assert "did not run" not in told and "Its reason" not in told
    assert "Bidder North" in told and "Bidder South" in told


@pytest.mark.parametrize("weights", [(60, 25, 15), (50, 30, 20)])
def test_weights_that_add_to_100_still_run_as_a_sheet_step(monkeypatch, weights):
    told = _turn(monkeypatch, _params(*weights), True, f"ws-step-{weights[1]}")
    step = json.loads(told)["step"]
    assert step["status"] == "done" and "error" not in step
    assert step["result"]["name"] == "weight_sum" and step["result"]["value"] == 100
    assert step["inputs"]["weights"] == _params(*weights)["weights"]
