"""No round tells the model how many it may take: the model decides when it is
done, on the sheet and off it. (It used to be told the round, the round ceiling
and the seconds left, every round.)

Every turn goes through the real HTTP route with the model stubbed at its
last hop (``llm_client.provider_stream``). Invented words only; two inputs
per decision.
"""
from __future__ import annotations

import pytest

from app.agents import driver
from app.core import llm_client
from tests._dev_key import DEV_KEY
from tests.test_driver_end_agrees_with_words import text_reply, tool_reply

LIMITS = ("This is round", "seconds left", "tool round", "rounds left")
SHEET_RULE = "Working sheet for this turn"
SHEET_TAIL = "Write what you found onto the sheet as you go."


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


# -- the ceilings are for a loop, and are the last thing to be reached -----------

@pytest.mark.parametrize("raw,rounds", [("", 50), ("80", 80)])
def test_the_safety_ceiling_is_far_past_the_old_cap(monkeypatch, raw, rounds):
    monkeypatch.setenv("DRIVER_SAFETY_MAX_ROUNDS", raw)
    assert driver.safety_max_rounds() == rounds > 12


@pytest.mark.parametrize("raw", ["", "900"])
def test_a_turn_has_time_left_for_its_closing_reply(monkeypatch, raw):
    monkeypatch.setenv("DRIVER_SAFETY_MAX_SECONDS", raw)
    assert driver.turn_seconds() >= driver.safety_max_seconds() + 120  # one model call's own timeout


@pytest.mark.parametrize("gone", ["sheet_max_rounds", "sheet_max_seconds", "max_steps"])
def test_the_fixed_caps_are_gone(gone):
    assert not hasattr(driver, gone)


# -- through the route -----------------------------------------------------------

@pytest.mark.parametrize("user", ["How are the plank rows laid out?", "When do the larch boards arrive?"])
def test_off_the_sheet_no_round_is_told_a_limit(monkeypatch, user):
    calls = _turn(monkeypatch, user, [tool_reply("list_memory", {}),
                                      text_reply("The plank rows are read from the delivery note.")])
    assert len(calls) >= 2
    for seen in map(_system, calls):
        assert not [words for words in LIMITS if words in seen]
        assert SHEET_RULE not in seen  # the sheet's rules stay on the sheet


@pytest.mark.parametrize("user,reply", [
    ("How are the plank rows laid out?", "The plank rows run along the north bay."),
    ("When do the larch boards arrive?", "The larch boards arrive with the second delivery."),
])
def test_on_the_sheet_no_round_is_told_a_limit(monkeypatch, user, reply):
    first = _system(_turn(monkeypatch, user, [text_reply(reply)], driver="sheet")[0])
    assert SHEET_RULE in first and SHEET_TAIL in first
    assert not [words for words in LIMITS if words in first]
