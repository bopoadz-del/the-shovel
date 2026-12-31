"""Where a phone's question belongs and how it ends (app/core/whatsapp): its
place, its answer, a Stop, a wait for a project, and who may take the phone off."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import delete, update

from app.core import agent_memory, ask, deliveries, turn_gate
from app.core.db import SessionLocal
from app.core.models import Delivery, Project, WhatsAppInbound, WhatsAppLink
from app.core.whatsapp import service, store
from app.routers import chat as chat_door
from tests import whatsapp_support as wa
from tests.whatsapp_steps import QUESTIONS, arrived, change, chat_of, meta, on, phone, web  # noqa: F401 -- fixtures
from tests.whatsapp_support import work


def _row(message_id):
    return store.inbound(WhatsAppInbound.message_id == message_id)[0]


@pytest.fixture
def answers(monkeypatch):
    """The door of a turn, scripted: what was put to it, and an answer stored."""
    seen = []

    async def put(auth, words, project, chat, history, each):
        seen.append((words, project, chat))
        agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=auth["user_id"])
        agent_memory.append_message(chat, "user", words)
        agent_memory.append_message(chat, "assistant", f"Answer to {words}")
        return "", False
    monkeypatch.setattr(ask, "put", put)
    monkeypatch.setattr(service, "PRESS_S", 0.02)
    service._locks.clear()
    return seen


# -- the question's own place ---------------------------------------------------------

@pytest.mark.parametrize("then", ["another project", "a new chat"])
def test_a_question_is_asked_where_the_phone_was_when_it_came(meta, answers, then):
    """store.receive, store.choose_project, store.new_chat"""
    user, project, held = phone()
    first = arrived(held, QUESTIONS[0])
    other = wa.project_of(user, "Another")
    store.choose_project(held["id"], other) if then == "another project" else store.new_chat(held["id"])
    second = arrived(held, QUESTIONS[1])
    now = store.link(held["id"])
    assert (first["project_id"], first["conversation_id"]) == (project, held["conversation_id"])
    assert (second["project_id"], second["conversation_id"]) == (now["project_id"], now["conversation_id"])
    assert second["conversation_id"] != first["conversation_id"]
    work(looks=2)
    assert answers == [(QUESTIONS[0], project, first["conversation_id"]),
                       (QUESTIONS[1], other if then == "another project" else project, second["conversation_id"])]
    sent = deliveries.rows(Delivery.target == held["id"], Delivery.message_id.is_not(None), Delivery.part == "")
    assert sorted((d["project_id"], d["conversation_id"]) for d in sent) == sorted((p, c) for _w, p, c in answers)
    assert store.link(held["id"])["conversation_id"] == now["conversation_id"]  # an older question moves nothing


@pytest.mark.parametrize("state", [store.NEW, store.HELD])
def test_a_question_that_came_before_any_choice_goes_where_the_user_chose(state):
    """store.choose_project"""
    user, _none, held = phone(project=False)
    waits, over = arrived(held, QUESTIONS[0], state), arrived(held, QUESTIONS[1], store.DONE)
    project = wa.project_of(user)
    store.choose_project(held["id"], project)
    store.choose_project("nobody", project)
    chat = store.link(held["id"])["conversation_id"]
    assert [(r["state"], r["project_id"], r["conversation_id"]) for r in map(_row, (waits["message_id"], over["message_id"]))] == [
        (store.NEW, project, chat), (store.DONE, None, None)]


@pytest.mark.parametrize("has", [True, False])
def test_a_new_chat_is_of_the_chosen_project(has):
    """store.new_chat"""
    _user, project, held = phone(project=has)
    store.new_chat(held["id"])
    now = store.link(held["id"])["conversation_id"]
    assert (now is None) is (not has) and (not has or now.startswith(f"ws-{project}-") and now != held["conversation_id"])


@pytest.mark.parametrize("state", [store.NEW, store.HELD])
def test_what_waits_in_a_chat_that_is_deleted_goes_in_a_new_one(state):
    """store.forget_chat"""
    _user, project, held = phone()
    waits = arrived(held, QUESTIONS[0], state)
    over = arrived(held, QUESTIONS[1], store.RUNNING, said_id="q")
    store.forget_chat(held["conversation_id"])
    now, after = store.link(held["id"]), _row(waits["message_id"])
    assert after["state"] == state and store.unseal(after["body_enc"]) == QUESTIONS[0]
    assert after["conversation_id"] == now["conversation_id"] != held["conversation_id"]
    assert now["conversation_id"].startswith(f"ws-{project}-") and _row(over["message_id"])["state"] == store.DONE


@pytest.mark.parametrize("question", QUESTIONS)
def test_a_question_that_waits_is_asked_when_its_project_opens_again(meta, answers, question):
    """service._held_no_more"""
    user, project, held = phone()
    store.allow_project(project, user["id"], False)
    came = arrived(held, question)
    work(looks=2)
    assert _row(came["message_id"])["state"] == store.HELD and answers == [] and len(meta.sent) == 1
    store.allow_project(project, user["id"], True)
    work()
    assert answers == [(question, project, held["conversation_id"])]


@pytest.mark.parametrize("state", [store.NEW, store.HELD])
@pytest.mark.parametrize("wrote_since", [True, False])
def test_a_question_older_than_a_day_is_closed_and_not_paid_for(meta, answers, state, wrote_since):
    """service._next_question, service._held_no_more"""
    _user, _project, held = phone()
    old = f"{datetime.now(timezone.utc) - timedelta(hours=25):%Y-%m-%dT%H:%M:%S.%fZ}"
    came = arrived(held, QUESTIONS[0], state, sent_at=old)
    if not wrote_since:
        change(WhatsAppLink, WhatsAppLink.id == held["id"], last_inbound_at=old)
    work(looks=2)
    after = _row(came["message_id"])
    assert (after["state"], after["body_enc"], answers) == (store.DONE, None, [])
    assert ["was not asked" in wa.words(m) for m in meta.sent] == [True] * wrote_since


def _button(held, pressed):
    message = wa.message(held["wa_user_id"], button=pressed)
    service.take_in(wa.payload([message]))


@pytest.mark.parametrize("press", ["project", "chat"])
def test_a_question_written_after_a_press_goes_where_the_press_leads(meta, answers, press):
    """store._asked_since, store.choose_project, store.new_chat, service._press"""
    user, project, held = phone()
    other = wa.project_of(user, "Another")
    arrived(held, QUESTIONS[0])
    _button(held, f"project:{other}" if press == "project" else "chat:new")
    arrived(held, QUESTIONS[1])
    work(looks=2)
    now = store.link(held["id"])
    assert answers == [(QUESTIONS[0], project, held["conversation_id"]),
                       (QUESTIONS[1], other if press == "project" else project, now["conversation_id"])]
    assert now["conversation_id"] != held["conversation_id"]


@pytest.mark.parametrize("sent,asked", [(timedelta(hours=25), False), (timedelta(days=5), False), (timedelta(hours=23), True), (None, True)])
def test_a_message_that_comes_late_is_as_old_as_when_it_was_sent(meta, answers, sent, asked):
    """service._message, service.take_in, store.receive"""
    _user, _project, held = phone()
    change(WhatsAppLink, WhatsAppLink.id == held["id"], last_inbound_at="2026-01-01T00:00:00Z")
    at = "soon" if sent is None else str(int((datetime.now(timezone.utc) - sent).timestamp()))
    service.take_in(wa.payload([wa.message(held["wa_user_id"], text=QUESTIONS[0], timestamp=at)]))
    service.take_in(wa.payload([wa.message("P.late", text="hello", phone="1", timestamp=at)]))
    assert service._window_open(store.link(held["id"]), service._clock()) is asked
    work(looks=2)
    assert len(answers) == int(asked) and (len(meta.to("P.late")) == 1) is asked
    assert bool(meta.to(held["wa_user_id"])) is asked  # Meta takes nothing for a phone that wrote so long ago


@pytest.mark.parametrize("what", ["password", "number"])
def test_a_phone_whose_connection_just_ended_connects_to_another_account(what):
    """store.receive"""
    from app.core import users

    user, _project, held = phone()
    if what == "password":
        users.set_password(user["id"], "another-long-one")
    another = wa.person()
    code = store.new_code(another["id"], "mark", "UTC")
    number = "971500007777" if what == "number" else "971500001234"
    service.take_in(wa.payload([wa.message(held["wa_user_id"], text=f"Connect {code}", phone=number)]))
    now = store.link_of(another["id"])
    assert (now["wa_user_id"], now["shown_tail"]) == (held["wa_user_id"], number[-4:]) and store.link_of(user["id"]) is None


# -- its answer -------------------------------------------------------------------------

def _tied(chat, *said):
    """Messages of one request each, as its turn stores them."""
    import contextvars

    def one(question, answer):
        agent_memory.one_question()
        asked = agent_memory.append_message(chat, "user", question)["id"]
        yield asked
        yield agent_memory.append_message(chat, "assistant", answer)["id"]
    turns = [(contextvars.copy_context(), one(q, a)) for q, a in said]
    return [ctx.run(next, turn) for ctx, turn in turns], [ctx.run(next, turn) for ctx, turn in turns]


@pytest.mark.parametrize("which", [0, 1])
def test_an_answer_is_found_by_its_question_whatever_stands_between(which):
    """agent_memory.answer_under, agent_memory.append_message"""
    user, project, _held = phone()
    chat, _ids = chat_of(user, project)
    asked, answered = _tied(chat, ("One?", "It is 1."), ("Two?", "It is 2."))
    assert agent_memory.answer_under(chat, asked[which]) == answered[which]
    alone = agent_memory.append_message(chat, "user", "Three?")["id"]
    assert agent_memory.answer_under(chat, alone) is None and agent_memory.answer_under(chat, "none") is None
    stopped = agent_memory.append_message(chat, "assistant", "You stopped this answer.")["id"]
    assert agent_memory.answer_under(chat, alone) == stopped


@pytest.mark.parametrize("other", ["asked", "answered"])
def test_another_questions_answer_is_not_taken_for_this_ones(other):
    """agent_memory.answer_under"""
    user, project, _held = phone()
    chat, (mine,) = chat_of(user, project, ("user", QUESTIONS[0]))
    asked, answers = _tied(chat, ("Another?", "It is another."))
    if other == "answered":  # its question was taken out: its answer stands right under mine
        from app.core.models import Message

        with SessionLocal() as s:
            s.execute(delete(Message).where(Message.id == asked[0]))
            s.commit()
    assert agent_memory.answer_under(chat, mine) is None


@pytest.mark.parametrize("page_asks", [True, False])
def test_the_page_asking_in_between_costs_the_phone_no_answer(monkeypatch, meta, page_asks):
    """service._question, service._asked_and_answered"""
    user, project, held = phone()

    async def put(auth, words, _project, chat, _history, _each):
        agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=user["id"])
        agent_memory.one_question()
        agent_memory.append_message(chat, "user", words)
        if page_asks:
            await asyncio.to_thread(lambda: __import__("contextvars").Context().run(
                agent_memory.append_message, chat, "user", "From the page?"))
        agent_memory.append_message(chat, "assistant", "It is 42 days.")
        return "", False
    monkeypatch.setattr(ask, "put", put)
    arrived(held, QUESTIONS[0])
    work()
    said = [wa.words(m) for m in meta.sent]
    assert "It is 42 days." in said and not any("No answer came" in s for s in said)


@pytest.mark.parametrize("times", [1, 2])
def test_a_note_that_fails_does_not_cost_the_turn(monkeypatch, meta, times):
    """``note_the_question`` in service._question"""
    user, project, held = phone()
    came, tries, said = arrived(held, QUESTIONS[0]), [], store.said

    def broken(*args):
        tries.append(args)
        if len(tries) <= times:
            raise RuntimeError("the database stumbled")
        return said(*args)

    async def put(_auth, words, _project, chat, _history, each):
        agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=user["id"])
        agent_memory.one_question()
        agent_memory.append_message(chat, "user", words)
        for _ in range(3):
            await each()
        assert _row(came["message_id"])["said_id"]
        agent_memory.append_message(chat, "assistant", "It is 42 days.")
        return "", False
    monkeypatch.setattr(store, "said", broken)
    monkeypatch.setattr(ask, "put", put)
    work()
    assert "It is 42 days." in [wa.words(m) for m in meta.sent] and len(tries) == times + 1


@pytest.mark.parametrize("here", [True, False])
def test_a_running_question_is_read_back_only_when_no_turn_of_its_chat_is_here(monkeypatch, here):
    """service._next_question"""
    user, _project, held = phone()
    row, read = arrived(held, QUESTIONS[0], store.RUNNING), []

    async def recover(_held, found, _clock):
        read.append(found["message_id"])
    monkeypatch.setattr(service, "_recover", recover)
    monkeypatch.setattr(turn_gate, "at_door", lambda _key: object() if here else None)
    found = asyncio.run(service._next_question(held, [row], {"user_id": user["id"]}, service._clock))
    assert (found, read) == ((row, []) if here else (None, [row["message_id"]]))


@pytest.mark.parametrize("why", ["allowance", "access"])
def test_an_answer_that_may_not_go_any_more_is_told_to_the_phone_once(monkeypatch, meta, why):
    """service._say_why"""
    user, project, held = phone()

    async def put(auth, words, _project, chat, _history, _each):
        agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=user["id"])
        agent_memory.append_message(chat, "user", words)
        agent_memory.append_message(chat, "assistant", "It is 42 days.")
        if why == "allowance":
            store.allow_project(project, user["id"], False)
        else:
            change(Project, Project.id == project, user_id=wa.person()["id"])
        return "", False
    monkeypatch.setattr(ask, "put", put)
    arrived(held, QUESTIONS[0])
    work(looks=2)
    code = service.NOT_ALLOWED if why == "allowance" else service.NO_ACCESS
    assert [wa.words(m) for m in meta.sent] == ["Working on it.", service.WORDS[code]]


# -- Stop --------------------------------------------------------------------------------

@pytest.mark.parametrize("when", ["before the turn", "before its first word", "the page's own"])
def test_a_stop_counts_from_the_moment_the_phone_can_press_it(monkeypatch, meta, when):
    """service._question, its each_frame, service._stop_turn"""
    user, _project, held = phone()
    row, asked, stops = arrived(held, QUESTIONS[0]), [], []

    async def stop_turn(auth, chat):
        stops.append((auth["user_id"], chat))
        return {"stopped": len(stops) > 1}  # the first time the turn is not there yet

    async def put(_auth, _words, _project, _chat, _history, each):
        asked.append(when)
        if when == "the page's own":
            return "", True
        service._stops.add(row["message_id"])
        for _ in range(4):
            await each()
        return "The turn was cancelled.", False
    monkeypatch.setattr(chat_door, "stop_turn", stop_turn)
    monkeypatch.setattr(ask, "put", put)
    monkeypatch.setattr(service, "_stops", {row["message_id"]} if when == "before the turn" else set())
    assert asyncio.run(service._question(held, dict(row), {"user_id": user["id"]}, service._clock))
    assert [wa.words(m) for m in meta.sent] == ["Working on it.", "Stopped."] and _row(row["message_id"])["state"] == store.DONE
    assert asked == ([] if when == "before the turn" else [when])
    assert stops == ([(user["id"], row["conversation_id"])] * 2 if when == "before its first word" else [])


@pytest.mark.parametrize("runs", [True, False])
def test_a_stop_is_kept_for_the_question_that_runs_and_ends_one_that_waits(monkeypatch, meta, runs):
    """service._press"""
    from fastapi import HTTPException

    user, _project, held = phone()
    row = arrived(held, QUESTIONS[0], store.RUNNING if runs else store.NEW)

    async def none_yet(_auth, _chat):
        raise HTTPException(404, "no such chat")
    monkeypatch.setattr(chat_door, "stop_turn", none_yet)
    monkeypatch.setattr(service, "_stops", set())
    monkeypatch.setattr(service, "_turns", {held["id"]: row["message_id"]} if runs else {})
    press = {"message_id": "m." + held["id"], "body_enc": store.seal(f"stop:{row['message_id']}")}
    for _ in range(2):
        asyncio.run(service._press(held, press, {"user_id": user["id"]}, datetime.now(timezone.utc)))
    assert service._stops == ({row["message_id"]} if runs else set())
    assert [wa.words(m) for m in meta.sent] == ([] if runs else ["Stopped."])
    assert _row(row["message_id"])["state"] == (store.RUNNING if runs else store.DONE)


@pytest.mark.parametrize("pressed", [True, False])
def test_a_stop_as_the_wait_for_room_ends_is_kept(monkeypatch, meta, pressed):
    """service._question"""
    from fastapi import HTTPException

    user, _project, held = phone()
    row, move = arrived(held, QUESTIONS[0]), store.move

    async def full(*_):
        raise HTTPException(503, "No room.")

    def moved(message_id, was, **values):
        done = move(message_id, was, **values)
        if pressed and was == store.RUNNING and values["state"] == store.NEW:
            service._stops.add(message_id)  # the press comes while the row goes back
        return done
    monkeypatch.setattr(ask, "put", full)
    monkeypatch.setattr(store, "move", moved)
    monkeypatch.setattr(service, "_stops", set())
    assert asyncio.run(service._question(held, dict(row), {"user_id": user["id"]}, service._clock)) is pressed
    assert _row(row["message_id"])["state"] == (store.DONE if pressed else store.NEW)
    assert [wa.words(m) for m in meta.sent] == ["Working on it.", "Stopped."][:1 + pressed]


@pytest.mark.parametrize("when", ["before it is stored", "while it is answered", "as the answer is read", "with the phone"])
def test_a_chat_cleared_while_its_question_runs_leaves_no_silence(monkeypatch, meta, when):
    """store.forget_chat, service._question"""
    user, project, held = phone()
    came, read = arrived(held, QUESTIONS[0]), service._asked_and_answered

    async def put(_auth, words, _project, chat, _history, each):
        agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=user["id"])
        agent_memory.one_question()
        if when == "before it is stored":
            agent_memory.clear_conversation(chat)
        agent_memory.append_message(chat, "user", words)
        await each()
        if when in ("while it is answered", "with the phone"):
            agent_memory.clear_conversation(chat)
        agent_memory.append_message(chat, "assistant", "It is 42 days.")
        if when == "with the phone":
            store.unlink(user["id"])
        return "", False

    def then_cleared(row):
        found = read(row)
        agent_memory.clear_conversation(row["conversation_id"])
        return found
    monkeypatch.setattr(ask, "put", put)
    if when == "as the answer is read":
        monkeypatch.setattr(service, "_asked_and_answered", then_cleared)
    if when == "with the phone":
        asyncio.run(service._question(held, dict(came), {"user_id": user["id"]}, service._clock))
    else:
        work()
    said = [wa.words(m) for m in meta.sent][1:]
    if when == "before it is stored":
        assert "It is 42 days." in said
    else:
        assert ["was cleared or deleted" in s for s in said] == [True] * (when != "with the phone")


@pytest.mark.parametrize("state", [store.INTERRUPTED, store.DONE])
def test_an_answer_another_process_has_taken_over_is_left_to_it(monkeypatch, meta, state):
    """service._question"""
    user, project, held = phone()
    row = arrived(held, QUESTIONS[0])

    async def put(_auth, words, _project, chat, _history, each):
        agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=user["id"])
        agent_memory.append_message(chat, "user", words)
        agent_memory.append_message(chat, "assistant", "It is 42 days.")
        store.move(row["message_id"], store.RUNNING, state=state)
        return "", False
    monkeypatch.setattr(ask, "put", put)
    assert asyncio.run(service._question(held, dict(row), {"user_id": user["id"]}, service._clock))
    assert [wa.words(m) for m in meta.sent] == ["Working on it."] and _row(row["message_id"])["state"] == state


@pytest.mark.parametrize("most,people", [(1, 4), (2, 6)])
def test_no_more_turns_run_at_once_than_the_limit(monkeypatch, meta, most, people):
    """service._serve, service._busy, service._turn"""
    monkeypatch.setenv("WHATSAPP_MAX_TURNS", str(most))
    peak = []

    async def put(_auth, _words, _project, _chat, _history, _each):
        peak.append(len(service._turns))
        await asyncio.sleep(0.2)
        return "none", False
    monkeypatch.setattr(ask, "put", put)
    waits = [arrived(phone()[2], QUESTIONS[0]) for _ in range(people)]

    # All of them look in the same moment: the last read of each ends together.
    ready, real = [], service._next_question

    async def together(held, rows, auth, clock):
        found = await real(held, rows, auth, clock)
        ready.append(held["id"])
        while len(set(ready)) < people:
            await asyncio.sleep(0)
        return found
    monkeypatch.setattr(service, "_next_question", together)
    work(looks=people + 2)
    assert max(peak) == most and len(peak) == people and service._turns == {}
    assert {_row(r["message_id"])["state"] for r in waits} == {store.DONE}


@pytest.mark.parametrize("began", [True, False])
def test_a_turn_that_is_cut_off_gives_its_place_back(monkeypatch, began):
    """service._serve, service._turn"""
    _user, _project, held = phone()
    arrived(held, QUESTIONS[0])
    beat = asyncio.Event()

    async def lost(_link, _clock):
        await beat.wait()

    async def forever(*_):
        await asyncio.sleep(60)
    monkeypatch.setattr(service, "_keep_lease", lost)
    monkeypatch.setattr(service, "_question", forever)

    async def go():
        served = asyncio.create_task(service._serve(held["id"], service._clock))
        while not service._turns:
            await asyncio.sleep(0)
        if began:
            await asyncio.sleep(0.05)
        served.cancel()
        await asyncio.wait({served}, timeout=5)
        await asyncio.sleep(0)
        assert service._turns == {}
    asyncio.run(asyncio.wait_for(go(), 20))


@pytest.mark.parametrize("stopped", [True, False])
def test_the_doors_word_on_a_stop_is_passed_on(monkeypatch, stopped):
    """service._stop_turn"""
    async def stop_turn(_auth, _chat):
        return {"stopped": stopped}
    monkeypatch.setattr(chat_door, "stop_turn", stop_turn)
    assert asyncio.run(service._stop_turn({}, "c")) is stopped


# -- whose phone it is ---------------------------------------------------------------------

@pytest.mark.parametrize("state", [store.ACTIVE, store.SUSPENDED])
def test_not_me_takes_the_phone_off_at_any_time(meta, state):
    """store.refuse, store.receive, service._press, service._not_theirs"""
    user, _project, held = phone()
    if state != store.ACTIVE:
        store.move_link(held["id"], store.ACTIVE, state=state)
    for pressed in ("another", held["id"]):  # a button of an older code says nothing of this one
        store.receive({"id": f"wamid.{pressed}", "sender": held["wa_user_id"], "kind": store.BUTTON,
                       "words": f"notme:{pressed}", "moved": False}, "", service.today(service._clock()), 100)
        work()
        assert (store.link_of(user["id"]) is None) is (pressed == held["id"])
    assert service._fixed_reply() in [wa.words(m) for m in meta.to(held["wa_user_id"])]


@pytest.mark.parametrize("presses", [1, 2])
def test_a_second_yes_on_the_phone_is_answered_like_the_first(meta, presses):
    """service._connecting"""
    user, now = wa.person(), datetime.now(timezone.utc)
    store.new_code(user["id"], "mark", "UTC", now)
    change(WhatsAppLink, WhatsAppLink.user_id == user["id"], wa_user_id=f"P.{user['id'][:9]}")
    for n in range(presses):
        held = store.link_of(user["id"])
        asyncio.run(service._connecting(held, {"message_id": f"m{n}.{held['id']}", "body_enc": store.seal(f"connect:{held['id']}")}, now))
    assert store.link_of(user["id"])["state"] == store.CLAIMED
    assert [wa.words(m) for m in meta.sent] == ["Now press Yes on the page to finish."] * presses


@pytest.mark.parametrize("words", ["Connect {}", "{} please"])
def test_another_accounts_code_from_a_connected_phone_is_no_question(meta, answers, words):
    """store.receive, service._quick"""
    _user, _project, held = phone()
    another = wa.person()
    code = store.new_code(another["id"], "mark", "UTC")
    arrived(held, words.format(code))
    work()
    assert answers == [] and ["already connected to an account" in wa.words(m) for m in meta.sent] == [True]
    waits = store.link_of(another["id"])
    assert (waits["state"], waits["wa_user_id"], bool(waits["code_hash"])) == (store.PENDING, None, True)
    assert {r["body_enc"] for r in store.inbound(WhatsAppInbound.link_id == held["id"])} == {None}


@pytest.mark.parametrize("state,asked", [(store.PENDING, 1), (store.SUSPENDED, 0)])
def test_only_a_connection_that_waits_is_asked_for(meta, state, asked):
    """service._quick"""
    _user, _project, held = phone()
    store.move_link(held["id"], store.ACTIVE, state=state)
    row = {"message_id": "m." + held["id"], "kind": store.CONNECT, "body_enc": None}
    asyncio.run(service._quick(store.link(held["id"]), row, {}, service._clock()))
    assert [list(wa.buttons(m)) for m in meta.sent] == [["Connect", "Not me"]] * asked


# -- nobody waits for another, and Meta's id stays in its own row ----------------------------

@pytest.mark.parametrize("slow", ["a stranger", "whether to ask again"])
def test_a_slow_reply_to_one_holds_up_no_other(monkeypatch, answers, meta, slow):
    """service._start, service.look, service.stop"""
    _user, _project, held = phone()
    if slow == "a stranger":
        store.receive({"id": "wamid.slow", "sender": "P.slow", "kind": store.TEXT, "words": "hello", "moved": False}, "",
                      service.today(service._clock()), 100)
    else:
        _other, _place, theirs = phone()
        arrived(theirs, QUESTIONS[1], store.INTERRUPTED)
    arrived(held, QUESTIONS[0])
    begun = []

    async def slowly(*_):
        begun.append(slow)
        await asyncio.sleep(60)
    monkeypatch.setattr(service, "_send_fixed", slowly)
    monkeypatch.setattr(service, "_ask_again", slowly)

    async def go():
        for _ in range(2):
            await asyncio.wait_for(service.look(), 5)
            while service._serving or service._sending:
                await asyncio.sleep(0.01)
        assert len(service._replying) == 1 and begun == [slow]
        await service.stop()
        await asyncio.sleep(0)
        assert service._replying == {}
    asyncio.run(asyncio.wait_for(go(), 20))
    assert answers and any("Answer to" in wa.words(m) for m in meta.sent)


@pytest.mark.parametrize("message_id", ["wamid.HBgMOTcxNTAwMDAxMjM0", "wamid.HBgMOTcxNTAwMDA5OTk5"])
def test_metas_id_of_a_message_is_in_its_own_row_alone(meta, monkeypatch, caplog, message_id):
    """store.about, store.again_key"""
    _user, _project, held = phone()

    async def broken(*_):
        raise RuntimeError("a press that broke")
    for kind, words in ((store.OTHER, ""), (store.TEXT, QUESTIONS[0])):
        with SessionLocal() as s:
            s.execute(delete(WhatsAppInbound))
            s.commit()
        store.receive({"id": message_id, "sender": held["wa_user_id"], "kind": kind, "words": words, "moved": False}, "", "2026-03-02", 100)
        if kind == store.TEXT:
            assert store.interrupted({**_row(message_id), "state": store.RUNNING}, held, None) is False
            store.move(message_id, store.NEW, state=store.RUNNING)
            assert store.interrupted(_row(message_id), held, None)
        work()
    monkeypatch.setattr(service, "_quick", broken)
    with SessionLocal() as s:
        s.execute(update(WhatsAppInbound).values(kind=store.OTHER, state=store.NEW))
        s.commit()
    work()
    keys = [r["key"] for r in deliveries.rows(Delivery.target == held["id"])]
    assert len(keys) == 2 and not any(message_id in k for k in keys)
    assert "broke off" in caplog.text and message_id not in caplog.text
    assert store.about(message_id) != store.about(message_id + "x") and store.again_key(message_id).startswith(store.about(message_id))


@pytest.mark.parametrize("payload", [{"entry": 5}, {"entry": [5, {"changes": [7, {"value": "x"}]}]}, {"entry": {"changes": []}}])
def test_a_webhook_of_another_shape_stores_nothing_and_breaks_nothing(payload):
    """service.take_in, service._list, service._part"""
    before = store.inbound()
    service.take_in(payload)
    good = wa.payload([wa.message("P.shape", text="hello"), 4], [6])
    good["entry"][0]["changes"][0]["value"]["contacts"] = "none"
    service.take_in(good)
    service.take_in(wa.payload([{"id": "wamid.odd", "type": "text", "text": "words", "from": "1"},
                                {"id": "wamid.odd2", "type": "interactive", "interactive": [1], "from": "1"}]))
    assert len(store.inbound()) == len(before) + 3
