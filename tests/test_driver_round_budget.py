"""Off the sheet, every round the model is told the round and the ceiling.

A sheet turn gets the budget sentence with its sheet each round
(``loop._sheet_note``); a turn off the sheet got nothing, so a model that
needed twelve rounds could not know it had them. Now the same budget
sentence (``loop._round_note``, built by the one ``loop._budget_sentence``
the sheet note also uses) goes out as a system message every round,
read from the same setting the loop enforces (``driver.max_steps()``). It
is a fact, not routing: no seconds ceiling exists off the sheet, so none is
named, and the sheet's rules stay on the sheet.

Every turn goes through the real HTTP route with the model stubbed at its
last hop (``llm_client.provider_stream``). Invented words only; two inputs
per decision.
"""
from __future__ import annotations

import math

import pytest

from app.agents.driver import loop
from app.core import llm_client
from tests._dev_key import DEV_KEY
from tests.test_driver_end_agrees_with_words import text_reply, tool_reply

BUDGET = "This is round {r} of {n} for this turn"
SHEET_RULE = "Working sheet for this turn"
SHEET_TAIL = "write what you found onto the sheet as you go."
OFF_SHEET_TAIL = "plan the rest of the turn inside the rounds left."


def _system(messages):
    return "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "system")


def _turn(monkeypatch, user, replies, driver="on"):
    """One turn through POST /v1/chat/stream. Returns the messages each
    model call received, one list per call, in order."""
    from fastapi.testclient import TestClient

    from app.main import app
    from tests.test_driver_mode import _no_retrieval

    _no_retrieval(monkeypatch)
    monkeypatch.setenv("DRIVER_MODE", "request")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "invented-key")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("USAGE_DAILY_CAP_USD", raising=False)
    replies = list(replies)
    calls = []

    async def provider_stream(url, payload, headers, *, timeout=None, provider="", model="",
                              user_id=None, agent_name=""):
        calls.append([dict(m) for m in payload.get("messages") or []])
        for line in (replies.pop(0) if replies else text_reply("", finish=None)):
            yield line
        yield "data: [DONE]"

    monkeypatch.setattr(llm_client, "provider_stream", provider_stream)
    with TestClient(app) as client:
        client.post("/v1/chat/stream", json={"message": user, "history": []},
                    headers={"Authorization": "Bearer " + DEV_KEY, "X-Fork-Driver": driver})
    assert calls, "the model was never called"
    return calls


# -- the sentence itself ---------------------------------------------------------

@pytest.mark.parametrize("round_no,rounds,tail,want", [
    (1, 3, "alpha tail.", "This is round 1 of 3 for this turn; no tool round starts "
                          "after round 3, so alpha tail."),
    (4, 9, "beta tail.", "This is round 4 of 9 for this turn; no tool round starts "
                         "after round 9, so beta tail."),
])
def test_budget_sentence_without_a_seconds_ceiling(round_no, rounds, tail, want):
    assert loop._budget_sentence(round_no, 5.0, rounds, math.inf, tail) == want


@pytest.mark.parametrize("elapsed,seconds,left", [(10.2, 90.9, 80), (200.0, 400.0, 200)])
def test_budget_sentence_with_a_seconds_ceiling(elapsed, seconds, left):
    got = loop._budget_sentence(2, elapsed, 6, seconds, "tail.")
    assert got == (f"This is round 2 of 6 for this turn, with {left} of {math.floor(seconds)} "
                   "seconds left; no tool round starts after round 6 or once the seconds have run "
                   "out, whichever comes first, so tail.")


@pytest.mark.parametrize("steps,round_no", [("4", 2), ("7", 3)])
def test_round_note_reads_the_setting_the_loop_enforces(monkeypatch, steps, round_no):
    monkeypatch.setenv("DRIVER_MAX_STEPS", steps)
    note = loop._round_note(round_no, 0.0)
    assert note.startswith(BUDGET.format(r=round_no, n=int(steps)) + ";")
    assert note.endswith(OFF_SHEET_TAIL)
    assert "seconds left" not in note


# -- through the route -----------------------------------------------------------

@pytest.mark.parametrize("user,steps", [
    ("How are the plank rows laid out?", "3"),
    ("When do the larch boards arrive?", "5"),
])
def test_off_the_sheet_every_round_is_told_the_round_and_the_ceiling(monkeypatch, user, steps):
    monkeypatch.setenv("DRIVER_MAX_STEPS", steps)
    calls = _turn(monkeypatch, user, [tool_reply("list_memory", {}),
                                      text_reply("The plank rows are read from the delivery note.")])
    assert len(calls) >= 2
    n = int(steps)
    first, second = _system(calls[0]), _system(calls[1])
    assert BUDGET.format(r=1, n=n) in first
    assert BUDGET.format(r=2, n=n) in second  # handed back every round, not only the first
    for seen in (first, second):
        assert "seconds left" not in seen  # no seconds ceiling off the sheet: none is named
        assert SHEET_RULE not in seen  # the sheet's rules stay on the sheet
        assert OFF_SHEET_TAIL in seen


@pytest.mark.parametrize("user,reply", [
    ("How are the plank rows laid out?", "The plank rows run along the north bay."),
    ("When do the larch boards arrive?", "The larch boards arrive with the second delivery."),
])
def test_on_the_sheet_the_note_is_the_same_as_before(monkeypatch, user, reply):
    monkeypatch.setenv("DRIVER_SHEET_MAX_ROUNDS", "7")
    calls = _turn(monkeypatch, user, [text_reply(reply)], driver="sheet")
    first = _system(calls[0])
    assert SHEET_RULE in first
    assert BUDGET.format(r=1, n=7) in first
    assert "seconds left" in first  # the sheet turn names both ceilings, as before
    assert SHEET_TAIL in first
    assert OFF_SHEET_TAIL not in first  # the off-sheet sentence never reaches a sheet turn
