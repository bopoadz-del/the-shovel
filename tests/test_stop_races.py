"""Stop pressed at the moments a turn is easiest to lose or to store twice.

Real turns through ``POST /v1/chat/stream`` and ``POST /v1/chat/stop`` with
only the model scripted: a turn that waits for a real slot, one whose question
is being stored, several presses at once, a Stop between the stored answer and
the end of the stream, and the question asked after a stopped one. What is
right is read from the conversation as it is opened again.
"""
import asyncio
import threading

import pytest

from app.core import agent_memory, turn_gate
from tests.test_stop_keeps_the_words import _ask, _rows, _stop, _until, client, world  # noqa: F401  (fixtures)

_ANSWER = "The slab is cast in two pours, the first one from the core to the grid line."


def _model(monkeypatch, holds=0):
    """A model that answers ``_ANSWER``; its first ``holds`` replies never end
    by themselves. Returns the list that grows with each reply begun."""
    from app.agents.driver import llm

    begun = []

    async def stream(_agent, _messages, _offered, model="", timeout=120.0):
        begun.append(1)
        yield "content", _ANSWER
        if len(begun) <= holds:
            await asyncio.sleep(60)
        yield "done", {"status": "success", "message": {"content": _ANSWER}}

    monkeypatch.setattr(llm, "stream", stream)
    return begun


def _another(world, name):
    """The same user in another conversation of the project."""
    conv = f"{world['conv']}{name}"
    return {**world, "conv": conv, "key": turn_gate.turn_key(world["key"][1], conv)}


@pytest.mark.parametrize("slots", [1, 2])
def test_a_turn_stopped_while_every_slot_is_taken_never_runs_and_costs_no_slot(client, world, monkeypatch, slots):  # noqa: F811
    monkeypatch.setenv("CHAT_MAX_CONCURRENT_TURNS", str(slots))
    monkeypatch.setattr(turn_gate, "_SEM", None)
    begun = _model(monkeypatch, holds=slots)
    running = [_another(world, n) for n in range(1, slots + 1)]
    askers = []
    for nth, place in enumerate(running, 1):
        askers.append(_ask(client, place, "How is the slab cast?")[0])
        _until(lambda: len(begun) == nth)
    queued, out = _ask(client, world, "Who signs the pour card?")
    _until(lambda: turn_gate.in_flight(world["key"]) is not None)

    assert _stop(client, world).json() == {"conversation_id": world["conv"], "stopped": True}
    assert turn_gate.in_flight(world["key"]) is None
    for place in running:
        assert _stop(client, place).json()["stopped"] is True
    for asker in (*askers, queued):
        asker.join(20)
    assert out["status"] == 409 and len(begun) == slots
    assert _rows(client, world) == []

    # Every slot is free again: the same chat answers its next question.
    after, out = _ask(client, world, "What is the pour card?")
    after.join(30)
    assert out["status"] == 200
    assert [content for _role, content in _rows(client, world)][0] == "What is the pour card?"
    assert _rows(client, world)[1][1].startswith(_ANSWER)
    turn_gate._SEM = None                       # the next test counts its own slots


@pytest.mark.parametrize("held_at, kept", [
    # The question is being written: it is kept, and the stopped line under it.
    ("append_message", [("user", "How is the slab cast?"), ("assistant", "You stopped this answer.")]),
    # It is not written yet: a stopped turn writes nothing afterwards either.
    ("get_or_create_conversation", [])])
def test_a_stop_while_the_question_is_being_stored(client, world, monkeypatch, held_at, kept):  # noqa: F811
    begun = _model(monkeypatch)
    inside, go_on, real = threading.Event(), threading.Event(), getattr(agent_memory, held_at)

    def slow(*args, **kwargs):
        if not inside.is_set():
            inside.set()
            assert go_on.wait(20)
        return real(*args, **kwargs)

    monkeypatch.setattr(agent_memory, held_at, slow)
    asker, _out = _ask(client, world, "How is the slab cast?")
    assert inside.wait(30)
    said = {}
    presser = threading.Thread(target=lambda: said.update(_stop(client, world).json()), daemon=True)
    presser.start()
    _until(lambda: getattr(turn_gate.at_door(world["key"]), "stopped", True))
    go_on.set()
    presser.join(20), asker.join(20)
    assert said["stopped"] is True and begun == []
    assert ("message_id" in said) is bool(kept)
    assert _rows(client, world) == kept


@pytest.mark.parametrize("presses", [2, 4])
def test_presses_at_the_same_moment_store_one_stopped_answer(client, world, monkeypatch, presses):  # noqa: F811
    begun, real, together = _model(monkeypatch, holds=1), agent_memory.append_message, threading.Barrier(presses)

    def slow(conversation_id, role, content, *rest):
        if role == "assistant":
            threading.Event().wait(0.3)         # time for the others to arrive
        return real(conversation_id, role, content, *rest)

    monkeypatch.setattr(agent_memory, "append_message", slow)
    asker, _out = _ask(client, world, "How is the slab cast?")
    _until(lambda: begun)
    said = []

    def press():
        together.wait(20)
        said.append(_stop(client, world))

    pressers = [threading.Thread(target=press, daemon=True) for _ in range(presses)]
    for thread in pressers:
        thread.start()
    for thread in (*pressers, asker):
        thread.join(20)
    assert [r.status_code for r in said] == [200] * presses
    named = [r.json()["message_id"] for r in said if "message_id" in r.json()]
    stored = [m for m in agent_memory.get_messages(world["conv"]) if m["role"] == "assistant"]
    assert named == [m["id"] for m in stored] and len(stored) == 1
    assert stored[0]["content"].endswith("You stopped this answer._") or stored[0]["content"] == "You stopped this answer."


@pytest.mark.parametrize("question", ["How is the slab cast?", "Who signs the pour card?"])
def test_a_stop_between_the_stored_answer_and_the_end_adds_nothing(client, world, monkeypatch, question):  # noqa: F811
    from app.agents import answer_exit

    _model(monkeypatch)
    ending, go_on, real = threading.Event(), threading.Event(), answer_exit.check_end_event

    def slow(*args, **kwargs):
        ending.set()
        assert go_on.wait(20)
        return real(*args, **kwargs)

    monkeypatch.setattr(answer_exit, "check_end_event", slow)
    asker, _out = _ask(client, world, question)
    assert ending.wait(30)
    whole = _rows(client, world)
    assert [role for role, _content in whole] == ["user", "assistant"]
    assert _stop(client, world).json() == {"conversation_id": world["conv"], "stopped": True}
    go_on.set()
    asker.join(20)
    assert _rows(client, world) == whole and "You stopped" not in whole[1][1]


@pytest.mark.parametrize("next_question", ["And the second pour?", "Then who signs the card?"])
def test_the_question_after_a_stopped_one_is_answered(client, world, monkeypatch, next_question):  # noqa: F811
    begun = _model(monkeypatch, holds=1)
    asker, _out = _ask(client, world, "How is the slab cast?")
    _until(lambda: begun)
    assert _stop(client, world).json()["stopped"] is True
    asker.join(20)
    after, out = _ask(client, world, next_question)
    after.join(30)
    assert out["status"] == 200 and turn_gate.at_door(world["key"]) is None
    rows = _rows(client, world)
    assert [role for role, _content in rows] == ["user", "assistant"] * 2
    assert rows[0][1] == "How is the slab cast?" and "You stopped this answer." in rows[1][1]
    assert rows[2][1] == next_question and rows[3][1].startswith(_ANSWER)
