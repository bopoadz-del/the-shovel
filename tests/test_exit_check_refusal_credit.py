"""The exit check credits the figures a registered calculator's refusal writes.

A calculator that declines its inputs says why in an ``error`` sentence (e.g.
weights that do not add to 100 are named with their sum). That sentence is
what the calculator said, so ``loop.exit_check`` (through
``app.agents.citation_provenance.figure_provenance`` and its ``_refusal_credits``)
keeps a figure the answer
quotes from it. It is a direct match only: the refusal is no result, so no
pairwise working (a sum, difference, product or quotient) is built on its
figures, and a figure in neither the sentence, the user's words nor a passage
is still removed. A successful calculator turn is credited as before.

The refusals here come from the REAL calculator through the agent's own tool
call; the bidders, scores and weights are invented.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from app.agents.driver import loop

CALC = "bid_weighted_totals"
BIDDERS = [{"name": "Bidder A", "technical": 80, "price": 70, "programme": 60},
           {"name": "Bidder B", "technical": 65, "price": 90, "programme": 75}]


def _weights(technical, price, programme) -> dict:
    return {"technical": technical, "price": price, "programme": programme}


def _calc_turn(weights: dict) -> list[dict]:
    """Run the real calculator through the agent's tool call and return the
    turn's messages as the driver hands them to the exit check."""
    from app.agents.runtime import Agent

    args = {"calculation": CALC, "params": {"bidders": BIDDERS, "weights": weights}}
    agent = Agent(name="test-agent", description="t", system_prompt="t", allowed_blocks=[])
    call = {"function": {"name": "construction_calc", "arguments": json.dumps(args)}}
    result = asyncio.run(agent._run_tool_call(call, project_id="p"))
    ask = ("Rank the two bidders with weights " + ", ".join(f"{k} {v}" for k, v in weights.items())
           + ".")
    return _messages(ask, "construction_calc", args, result)


def _messages(ask: str, name: str, args: dict, result: dict) -> list[dict]:
    return [
        {"role": "user", "content": ask},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}]},
        {"role": "tool", "name": name, "tool_call_id": "c1",
         "content": json.dumps(result, default=str)},
    ]


# (weights, their sum as the refusal writes it, a sum of two of the
# refusal's own figures (sum + 100), a figure in no source)
REFUSED = [(_weights(60, 30, 20), "110", "210", "77"),
           (_weights(70, 30, 20), "120", "220", "83")]


def _refusal(msgs: list[dict]) -> dict:
    env = json.loads(msgs[-1]["content"])["result"]
    assert env["status"] == "error" and env["calculation"] == CALC
    return env


@pytest.mark.parametrize("weights, total, _pair, _none", REFUSED)
def test_the_refusals_own_figure_is_kept(weights, total, _pair, _none):
    msgs = _calc_turn(weights)
    assert f"add to {total}," in _refusal(msgs)["error"]
    written = f"{total}%"
    answer = f"The weights add to {written}, not 100%, so no totals were computed."
    out, trail, report = loop.exit_check(answer, msgs)
    assert written in out and report["figures_removed"] == []
    credited = [e for e in trail if e.get("figure") == written]
    assert credited and credited[0]["source"] == "calculator" and credited[0]["formula"] == CALC


@pytest.mark.parametrize("weights, total, _pair, unsourced", REFUSED)
def test_a_figure_in_no_source_is_still_removed(weights, total, _pair, unsourced):
    msgs = _calc_turn(weights)
    assert unsourced not in _refusal(msgs)["error"]
    out, _trail, report = loop.exit_check(
        f"The weights add to {total}%. Bidder A would score {unsourced}%.", msgs)
    assert f"{total}%" in out and f"{unsourced}%" not in out
    assert report["figures_removed"] == [f"{unsourced}%"]


@pytest.mark.parametrize("weights, total, pair, _none", REFUSED)
def test_no_pairwise_working_is_built_on_a_refusal(weights, total, pair, _none):
    msgs = _calc_turn(weights)
    assert pair not in _refusal(msgs)["error"]
    out, _trail, report = loop.exit_check(
        f"The weights add to {total}%. With 100% that is {pair}%.", msgs)
    assert f"{total}%" in out and f"{pair}%" not in out
    assert report["figures_removed"] == [f"{pair}%"]


# Successful runs: credited exactly as on main (these pass on main too).
SUCCEEDED = [(_weights(50, 30, 20), "73", "74.5"), (_weights(40, 40, 20), "72", "77")]


@pytest.mark.parametrize("weights, a_total, b_total", SUCCEEDED)
def test_a_successful_calculator_turn_is_credited_as_before(weights, a_total, b_total):
    msgs = _calc_turn(weights)
    result = json.loads(msgs[-1]["content"])["result"]
    assert result["status"] == "success"
    answer = f"Bidder A scores {a_total}% and Bidder B scores {b_total}%."
    out, trail, report = loop.exit_check(answer, msgs)
    assert f"{a_total}%" in out and f"{b_total}%" in out and report["figures_removed"] == []
    assert {e["figure"] for e in trail if e.get("source") == "calculator"} >= {f"{a_total}%", f"{b_total}%"}
    # Working on a result is still allowed there: the two totals' sum.
    both = f"{float(a_total) + float(b_total):g}"
    kept, _t, kept_report = loop.exit_check(f"Together they make {both}%.", msgs)
    assert f"{both}%" in kept and kept_report["figures_removed"] == []


# Where the credit must not fire. Hand-built envelopes: the real calculators
# never return these shapes, and the check runs on every answer.

def _refused_by(env: dict, ask: str = "Rank the bidders.") -> list[dict]:
    return _messages(ask, "construction_calc", {"calculation": CALC},
                     {"name": "construction_calc", "ok": False, "result": env})


@pytest.mark.parametrize("figure", ["110", "135"])
def test_a_refusal_from_no_registered_calculator_credits_nothing(figure):
    env = {"status": "error", "calculation": "no_such_calculator",
           "error": f"The weights add to {figure}, not 100."}
    out, _trail, report = loop.exit_check(f"The weights add to {figure}%.", _refused_by(env))
    assert f"{figure}%" not in out and report["figures_removed"] == [f"{figure}%"]


@pytest.mark.parametrize("figure", ["110", "135"])
@pytest.mark.parametrize("key", ["reason", "error"])
def test_a_not_run_envelope_is_not_credited(figure, key):
    """A ``not_run`` envelope is no refusal: its words credit nothing, under
    its own ``reason`` key or under an ``error`` key."""
    env = {"status": "not_run", "calculation": CALC, key: f"The weights add to {figure}, not 100."}
    out, _trail, report = loop.exit_check(f"The weights add to {figure}%.", _refused_by(env))
    assert f"{figure}%" not in out and report["figures_removed"] == [f"{figure}%"]


@pytest.mark.parametrize("error", [None, "", "   ", 110, ["110"], {"sum": 110}],
                         ids=["none", "empty", "blank", "number", "list", "dict"])
def test_an_error_that_is_no_sentence_credits_nothing_and_never_raises(error):
    env = {"status": "error", "calculation": CALC, "error": error}
    out, _trail, report = loop.exit_check("The weights add to 110%.", _refused_by(env))
    assert "110%" not in out and report["figures_removed"] == ["110%"]


@pytest.mark.parametrize("figure", ["110", "4,321"])
def test_a_very_long_reason_is_read_whole_and_never_raises(figure):
    reason = "x " * 50_000 + f"The weights add to {figure}."
    assert len(reason) >= 10**5
    env = {"status": "error", "calculation": CALC, "error": reason}
    out, _trail, report = loop.exit_check(f"They add to {figure}%. Bidder A has 999%.",
                                          _refused_by(env))
    assert f"{figure}%" in out and "999%" not in out and report["figures_removed"] == ["999%"]


@pytest.mark.parametrize("digits", ["9" * 400, "1" * 320])
def test_a_run_of_digits_too_long_for_a_number_credits_nothing(digits):
    """Read as a float, a run of 309 digits or more is infinite: it credits
    nothing, the sentence's other figures are credited, and an unsourced
    figure is still removed."""
    env = {"status": "error", "calculation": CALC,
           "error": f"The weights add to {digits}, and to 110."}
    out, _trail, report = loop.exit_check("They add to 110%. Bidder A has 999%.", _refused_by(env))
    assert "110%" in out and "999%" not in out and report["figures_removed"] == ["999%"]
