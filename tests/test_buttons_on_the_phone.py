"""Buttons of ours on the phone (app/core/whatsapp/service.py): Stop, a new chat,
and the confirm step a turn prepared."""
from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from fastapi import HTTPException

from app.core import agent_memory, ask, confirm, deliveries, timed_actions, turn_gate, users
from app.core.models import Project, WhatsAppInbound
from app.core.whatsapp import client, service, store
from app.routers import chat as chat_door
from tests import meta_on_this_machine as wa
from tests._fixture_values import PASSWORD
from tests.whatsapp_people import QUESTIONS, arrived, change, chat_of, connected, person, phone, project_of
from tests.whatsapp_steps import stored_answer, wholes, work
from tests.whatsapp_people import kept  # noqa: F401 -- a fixture
from tests.whatsapp_steps import meta, model, on, web  # noqa: F401 -- fixtures

pytestmark = pytest.mark.usefixtures("on")


@pytest.fixture(autouse=True)
def a_block_with_cards(on, monkeypatch):
    monkeypatch.setenv("SCHEDULER_ENABLED", "true")


@pytest.fixture
def told(monkeypatch):
    """The messages of the service itself: what each is about, and its words."""
    said = []

    async def tell(_held, about, message, _place=None):
        said.append((about, *await message("P.1", "mark")))
        return True

    async def text(_to, words, _mark=None):
        return (words, [])

    async def buttons(_to, words, given, _mark=None):
        return (words, list(given))

    async def listed(_to, words, _button, rows, _mark=None):
        return (words, list(rows))
    monkeypatch.setattr(service, "_tell", tell)
    monkeypatch.setattr(client, "send_text", text)
    monkeypatch.setattr(client, "send_buttons", buttons)
    monkeypatch.setattr(client, "send_list", listed)
    return said


def _chat(user, project):
    return chat_of(user, project, ("user", QUESTIONS[0]), ("assistant", "It is 42 days."))


def prepared(user, project, question="List the late submittals."):
    """What a turn leaves when it prepared a timed question."""
    from app.agents.base.timed_action_tools import card_for

    chat, _answer = stored_answer(user, project, "Press Start.")
    fields = {"title": "Late", "question": question.strip(), "first_local": f"{datetime.now() + timedelta(days=30):%Y-%m-%d}T08:00",
              "repeat_rule": "FREQ=DAILY", "time_zone": "Asia/Dubai"}
    return confirm.propose("timed_action", user["id"], project, chat, {
        "project_id": project, "fields": fields, "replaces": "", "deliver_to": []}, card_for(fields, [], ""))


def show(user, card):
    asyncio.run(service._show_cards(store.link_of(user["id"])["id"], user["id"], card["conversation_id"]))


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


def _button(held, pressed):
    message = wa.message(held["wa_user_id"], button=pressed)
    service.take_in(wa.payload([message]))


@pytest.mark.parametrize("stale", [False, True])
def test_stop_stops_the_turn_it_names_and_no_other(web, meta, model, stale):
    user = person()
    sender = connected(user, project_of(user))
    old = None
    if stale:
        wa.post(web, wa.message(sender, text="An earlier question?"))
        work()
        old = wa.buttons(meta.to(sender)[0])["Stop"]

    async def press():
        starts = [m for m in meta.to(sender) if "Stop" in wa.buttons(m)]
        button = old or wa.buttons(starts[-1])["Stop"]
        await asyncio.to_thread(service.take_in, wa.payload([wa.message(sender, button=button)]))
        await asyncio.sleep(1.5 if stale else 60)  # Stop ends this wait, however late a busy machine reads it
    model.hold = press
    wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    work()
    said = [wa.words(m) for m in meta.to(sender)]
    if stale:
        assert "That answer is already over." in said and len(wholes(user)) == 2
        assert sum(f"Answer for {user['id']}." in s for s in said) == 2
    else:
        assert not any(f"Answer for {user['id']}." in s for s in said)
        assert any("stopped" in s.lower() for s in said)


@pytest.mark.parametrize("which", ["yes", "no"])
def test_another_users_phone_cannot_press_a_card(web, meta, which):
    user, other = person(), person()
    project = project_of(user)
    sender = connected(other, project_of(other))
    card = confirm.propose("timed_action", user["id"], project, "c", {"project_id": project}, {"title": "t"})
    wa.post(web, wa.message(sender, button=f"card:{which}:{card['id']}:{card['version']}"))
    work()
    assert confirm.get(card["id"], user["id"])["state"] == "waiting"


@pytest.mark.parametrize("question", ["List the late submittals.", "List each late submittal. " * 90])
@pytest.mark.parametrize("press", ["yes", "no"])
def test_a_card_is_shown_whole_and_pressed_once(web, meta, question, press):
    user = person()
    project = project_of(user)
    sender = connected(user, project)
    card = prepared(user, project, question)
    for _ in range(2):  # a second look shows it no second time
        show(user, card)
    shown = meta.to(sender)
    text = " ".join(wa.words(m) for m in shown)
    assert text.count("submittal") >= question.count("submittal") and (len(shown) > 1) is (len(question) > 1024)
    yes, no = [wa.buttons(shown[-1])[k] for k in ("Start", "Cancel")]
    assert yes == f"card:yes:{card['id']}:{card['version']}" and "Late" in wa.words(shown[-1])
    wa.post(web, wa.message(sender, button=f"card:yes:{card['id']}:old"))
    work()
    assert timed_actions.listing(user["id"], project) == []
    for _ in range(2):
        wa.post(web, wa.message(sender, button=yes if press == "yes" else no))
    work()
    assert len(timed_actions.listing(user["id"], project)) == (1 if press == "yes" else 0)
    assert confirm.get(card["id"], user["id"])["state"] == ("done" if press == "yes" else "cancelled")


@pytest.mark.parametrize("nth", [1, 2])
@pytest.mark.parametrize("how", ["refused", "lost"])
def test_a_card_that_did_not_go_whole_gets_no_buttons(meta, nth, how):
    user = person()
    project = project_of(user)
    sender = connected(user, project)
    card = prepared(user, project, "List each late submittal. " * 300)
    meta.reply = lambda m: (wa.refusal(5) if how == "refused" else "lost") if f"({nth}/" in wa.words(m) else None
    show(user, card)
    meta.reply = None
    show(user, card)
    assert not any(wa.buttons(m) for m in meta.to(sender)) and "waits for you on the page" in wa.words(meta.to(sender)[-1])


@pytest.mark.parametrize("done", [1, 2])
def test_a_card_cut_off_between_two_pieces_goes_on(monkeypatch, meta, done):
    user = person()
    project = project_of(user)
    sender = connected(user, project)
    card = prepared(user, project, "List each late submittal. " * 300)
    real, left = service._tell, [None] * done

    async def dies(*args):
        if not left:
            raise SystemExit
        left.pop()
        return await real(*args)
    monkeypatch.setattr(service, "_tell", dies)
    with pytest.raises(SystemExit):
        show(user, card)
    monkeypatch.setattr(service, "_tell", real)
    show(user, card)
    said = meta.to(sender)
    assert [wa.words(m)[:4] for m in said[:-1]] == [f"({n}/{len(said) - 1}"[:4] for n in range(1, len(said))]
    assert "Start" in wa.buttons(said[-1])


@pytest.mark.parametrize("ends", ["allowance", "access", "phone", "password"])
def test_a_card_does_not_go_to_a_phone_that_may_no_longer_have_it(meta, ends):
    user = person()
    project = project_of(user)
    sender = connected(user, project)
    card = prepared(user, project)
    link = store.link_of(user["id"])["id"]
    if ends == "allowance":
        store.allow_project(project, user["id"], False)
    elif ends == "access":
        change(Project, Project.id == project, user_id=person()["id"])
    elif ends == "phone":
        store.unlink(user["id"])
    else:
        users.set_password(user["id"], "another-" + PASSWORD)
    asyncio.run(service._show_cards(link, user["id"], card["conversation_id"]))
    assert meta.to(sender) == [] and confirm.get(card["id"], user["id"])["state"] == "waiting"


@pytest.mark.parametrize("taken,of,shown", [(True, "m", True), (True, "item", False), (False, "m", False)])
def test_what_waits_for_a_press_follows_the_answer_to_the_phone_that_asked(monkeypatch, taken, of, shown):
    """service.deliver, service._asked_here: a timed result, keyed by its item, brings no card"""
    did, row = [], {"target": "l", "user_id": "u", "conversation_id": "c", "message_id": "m", "key": f"{of}:l"}

    async def send(_row):
        did.append("sent")

    async def show(*at):
        did.append(at)
    monkeypatch.setattr(deliveries, "take", lambda _row, _now: taken)
    monkeypatch.setattr(service, "_send", send)
    monkeypatch.setattr(service, "_show_cards", show)
    asyncio.run(service.deliver(row))
    assert did == ["sent"] * taken + [("l", "u", "c")] * shown


@pytest.mark.parametrize("question,pieces", [("List the late submittals.", 0), ("List each late submittal. " * 80, 2)])
@pytest.mark.parametrize("arrives", [True, False])
def test_a_card_is_shown_whole_or_said_to_wait_on_the_page(monkeypatch, told, question, pieces, arrives):
    """service._show_card and its tell"""
    user, project, held = phone()
    chat, _ids = _chat(user, project)
    row = {"id": "c1", "version": "v" * 20, "project_id": project, "conversation_id": chat,
           "card": {"title": "Late", "button": "Start", "lines": [["Question", question.strip()]]}}
    tell = service._tell

    async def lost(*args):
        await tell(*args)
        return arrives
    monkeypatch.setattr(service, "_tell", lost)
    monkeypatch.setattr(service.render, "card", lambda card: [question[:900]] if not pieces else [question[:900], question[900:]])
    assert asyncio.run(service._show_card(row, held["id"], user["id"]))
    if not arrives:
        assert [t[0].split(":")[-1] for t in told] == (["1", "page"] if pieces else ["v" * 12, "page"])
        return
    assert len(told) == pieces + 1 and told[-1][2] == [(f"card:yes:c1:{'v' * 20}", "Start"), ("card:no:c1", "Cancel")]
    assert ("The buttons are for: Late" == told[-1][1]) is bool(pieces)


@pytest.mark.parametrize("rest,outcome,said", [
    ("no:c1", True, "Cancelled. Nothing was done."), ("no:c1", False, "This was already pressed or is over."),
    ("yes:c1:v", {"state": confirm.DONE, "result": {"said": "It starts tomorrow."}}, "It starts tomorrow."),
    ("yes:c1:v", {"state": confirm.DONE, "result": None}, "Done."),
    ("yes:c1:v", {"state": "failed", "result": {"reason": "No room."}}, "No room."),
    ("yes:c1:v", {"state": "working", "result": None}, "It is still being done. The page shows how it ends."),
    ("yes:c1:old", HTTPException(409, "It changed."), "It changed.")])
def test_a_press_is_the_pages_own_confirm_step(monkeypatch, rest, outcome, said):
    """service._press_card"""
    asked = []

    async def pressed(*args):
        asked.append(args)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    monkeypatch.setattr(confirm, "cancel", lambda *args: asked.append(args) or outcome)
    monkeypatch.setattr(confirm, "confirm", pressed)
    monkeypatch.setattr(confirm, "shown", lambda card: card)
    auth = {"user_id": "u"}
    assert asyncio.run(service._press_card(rest, auth)) == said
    assert asked == [("c1", "u") if rest.startswith("no") else ("c1", rest.split(":")[2], auth)]


@pytest.mark.parametrize("states,shown", [(["done", confirm.WAITING, "cancelled"], [1]), ([confirm.WAITING] * 3, [0, 1])])
def test_only_what_still_waits_is_shown_and_a_refusal_ends_it(monkeypatch, states, shown):
    seen = []

    async def show(card, _link, _user):
        seen.append(card["id"])
        if len(seen) == 2:
            raise deliveries.NotNow("whatsapp", "not now")
        return True
    monkeypatch.setattr(confirm, "listing", lambda _user, _chat: [{"id": n, "state": s} for n, s in enumerate(states)])
    monkeypatch.setattr(service, "_show_card", show)
    asyncio.run(service._show_cards("l", "u", "c"))
    assert seen == shown


@pytest.mark.parametrize("room,chat", [(True, "c-1"), (True, None), (False, "c-1")])
def test_a_turn_ends_with_what_waits_for_the_users_press(monkeypatch, room, chat):
    seen, held = [], {"id": "l", "user_id": "u"}

    async def question(_held, _row, _auth, _clock):
        seen.append(list(service._turns))
        return room

    async def show(*at):
        seen.append(at)
    monkeypatch.setattr(service, "_question", question)
    monkeypatch.setattr(service, "_show_cards", show)
    row = {"message_id": "m", "conversation_id": chat}
    monkeypatch.setattr(service, "_turns", {"l": row})
    assert asyncio.run(service._turn(held, row, {}, service._clock)) is room
    assert seen == [["l"]] + [("l", "u", "c-1")] * (room and chat is not None) and service._turns == {}


@pytest.mark.parametrize("has", [True, False])
def test_a_new_chat_is_of_the_chosen_project(has):
    """store.new_chat"""
    _user, project, held = phone(project=has)
    store.new_chat(held["id"])
    now = store.link(held["id"])["conversation_id"]
    assert (now is None) is (not has) and (not has or now.startswith(f"ws-{project}-") and now != held["conversation_id"])


@pytest.mark.parametrize("press", ["project", "chat"])
def test_a_question_written_after_a_press_goes_where_the_press_leads(meta, answers, press):
    """store._asked_since, store.choose_project, store.new_chat, service._press"""
    user, project, held = phone()
    other = project_of(user, "Another")
    arrived(held, QUESTIONS[0])
    _button(held, f"project:{other}" if press == "project" else "chat:new")
    arrived(held, QUESTIONS[1])
    work(looks=2)
    now = store.link(held["id"])
    assert answers == [(QUESTIONS[0], project, held["conversation_id"]),
                       (QUESTIONS[1], other if press == "project" else project, now["conversation_id"])]
    assert now["conversation_id"] != held["conversation_id"]


@pytest.mark.parametrize("when", ["before the turn", "before its first word", "the page's own"])
def test_a_stop_counts_from_the_moment_the_phone_can_press_it(monkeypatch, meta, when):
    """service._question, service._stop_turn"""
    user, _project, held = phone()
    row, asked, stops = arrived(held, QUESTIONS[0]), [], []

    async def put(_auth, _words, _project, _chat, _history, each):
        asked.append(when)
        if when == "the page's own":
            return "", True
        turn_gate.arrive(turn_gate.turn_key(user["id"], _chat), _words)
        await service._stop_turn(row)
        await each()
        return "The turn was cancelled.", turn_gate.MINE.get().door.stopped
    monkeypatch.setattr(chat_door, "_keep_stopped_answer", lambda door, chat, words: stops.append((door.stopped, chat)))
    monkeypatch.setattr(ask, "put", put)
    row["turn"] = turn_gate.Mine(stopped=when == "before the turn")
    assert asyncio.run(service._question(held, row, {"user_id": user["id"]}, service._clock))
    assert [wa.words(m) for m in meta.sent] == ["Working on it.", "Stopped."] and _row(row["message_id"])["state"] == store.DONE
    assert asked == ([] if when == "before the turn" else [when])
    assert stops == ([(True, row["conversation_id"])] if when == "before its first word" else [])


@pytest.mark.parametrize("runs,waits", [(True, None), (False, store.NEW), (False, store.HELD)])
def test_a_stop_is_kept_for_the_question_that_runs_and_ends_one_that_waits(monkeypatch, meta, runs, waits):
    """service._press"""
    user, _project, held = phone()
    row = {**arrived(held, QUESTIONS[0], store.RUNNING if runs else waits), "turn": turn_gate.Mine()}
    monkeypatch.setattr(service, "_turns", {held["id"]: row} if runs else {})
    press = {"message_id": "m." + held["id"], "body_enc": store.seal(f"stop:{row['message_id']}")}
    for _ in range(2):
        asyncio.run(service._press(held, press, {"user_id": user["id"]}, datetime.now(timezone.utc)))
    assert row["turn"].stopped is runs
    assert [wa.words(m) for m in meta.sent] == ([] if runs else ["Stopped."])
    assert _row(row["message_id"])["state"] == (store.RUNNING if runs else store.DONE)


@pytest.mark.parametrize("pressed", [True, False])
def test_a_stop_as_the_wait_for_room_ends_is_kept(monkeypatch, meta, pressed):
    """service._question"""
    user, _project, held = phone()
    row, move = arrived(held, QUESTIONS[0]), store.move

    async def full(*_):
        raise HTTPException(503, "No room.")

    def moved(message_id, was, **values):
        done = move(message_id, was, **values)
        if pressed and was == store.RUNNING and values["state"] == store.NEW:
            row["turn"].stop()  # the press comes while the row goes back
        return done
    monkeypatch.setattr(ask, "put", full)
    monkeypatch.setattr(store, "move", moved)
    row["turn"] = turn_gate.Mine()
    assert asyncio.run(service._question(held, row, {"user_id": user["id"]}, service._clock)) is pressed
    assert _row(row["message_id"])["state"] == (store.DONE if pressed else store.NEW)
    assert [wa.words(m) for m in meta.sent] == ["Working on it.", "Stopped."][:1 + pressed]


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


@pytest.mark.parametrize("page_asks", ["before", "after"])
def test_stop_leaves_the_pages_own_question_in_the_same_chat_alone(monkeypatch, meta, page_asks):
    """service._press, turn_gate.Mine"""
    user, project, held = phone()
    came, ended = arrived(held, QUESTIONS[0]), {}
    key = turn_gate.turn_key(user["id"], held["conversation_id"])

    async def frames(name):
        try:
            await asyncio.sleep(60 if name == "phone" else 0.6)  # the phone's ends by Stop alone
            ended[name] = "answered"
        except asyncio.CancelledError:
            ended[name] = "stopped"
            raise
        yield name

    async def page():
        turn_gate.MINE.set(None)
        async for _ in turn_gate.hold_until_done(frames("page"), lambda: None, key, turn_gate.arrive(key, "On the page?")):
            pass

    async def put(_auth, words, _project, _chat, _history, _each):
        other = asyncio.create_task(page()) if page_asks == "before" else None
        await asyncio.sleep(0.02)
        monkeypatch.setattr(service, "_in_a_turn", lambda *_: False)
        reader = turn_gate.hold_until_done(frames("phone"), lambda: None, key, turn_gate.arrive(key, words))
        other = other or asyncio.create_task(page())
        await asyncio.sleep(0.02)
        await asyncio.to_thread(_button, held, f"stop:{came['message_id']}")
        async for _ in reader:
            pass
        await other
        return "", turn_gate.MINE.get().door.stopped
    monkeypatch.setattr(ask, "put", put)
    monkeypatch.setattr(service, "PRESS_S", 0.02)
    work()
    assert ended == {"phone": "stopped", "page": "answered"}
    assert [wa.words(m) for m in meta.sent] == ["Working on it.", "Stopped."]


@pytest.mark.parametrize("question", ["List the late submittals.", "List each late submittal. " * 80])
@pytest.mark.parametrize("how", ["refused", "lost"])
def test_a_card_whose_buttons_did_not_go_is_said_to_wait_on_the_page(meta, question, how):
    """service._show_card: the last message counts like the others"""
    user = person()
    project = project_of(user)
    sender = connected(user, project)
    card = prepared(user, project, question)
    meta.reply = lambda m: (wa.refusal(5) if how == "refused" else "lost") if wa.buttons(m) else None
    show(user, card)
    assert "waits for you on the page" in wa.words(meta.to(sender)[-1])
    before = len(meta.sent)
    meta.reply = None
    show(user, card)
    assert len(meta.sent) == before


@pytest.mark.parametrize("both", ["one process", "another process"])
def test_two_that_show_a_card_at_once_show_it_once(monkeypatch, meta, both):
    """service._show_cards, service._tell"""
    user = person()
    project = project_of(user)
    sender = connected(user, project)
    card = prepared(user, project, "List each late submittal. " * 80)
    real = client.send_text

    async def slow(*args):
        await asyncio.sleep(0.1)
        return await real(*args)
    monkeypatch.setattr(client, "send_text", slow)

    async def go():
        link = store.link_of(user["id"])["id"]

        async def one(after):
            await asyncio.sleep(after)
            if both == "another process":
                service._locks.clear()  # it knows nothing of this one's locks
            await service._show_cards(link, user["id"], card["conversation_id"])
        await asyncio.gather(one(0), one(0.05))
    asyncio.run(go())
    said = [wa.words(m) for m in meta.to(sender)]
    assert not any("on the page" in s for s in said) and len(said) == len(set(said)) and "Start" in wa.buttons(meta.to(sender)[-1])


@pytest.mark.parametrize("asked_by,died", [
    ("the phone", "before the card"), ("the phone", "between its pieces"), ("the page", "before the card")])
def test_a_card_is_shown_by_the_next_process_when_the_first_one_died(monkeypatch, meta, asked_by, died):
    """service._cards_owed, service.look"""
    user = person()
    project = project_of(user)
    sender = connected(user, project)
    card = prepared(user, project, "List each late submittal. " * 80)
    held, answer = store.link_of(user["id"]), agent_memory.get_messages(card["conversation_id"], limit=None)[-1]["id"]
    if asked_by == "the phone":
        whole = deliveries.add(deliveries.row_of(f"{answer}:whatsapp:{held['id']}", "whatsapp", user["id"], project_id=project,
                                                 conversation_id=card["conversation_id"], message_id=answer, target=held["id"]))
        assert deliveries.take(whole) and service._cards_owed(service._clock()) == []  # its answer goes first
        deliveries.split(whole, ["1"])
        assert service._cards_owed(service._clock()) == []
        for part in deliveries.parts(whole):
            deliveries.take(part), deliveries.change(part, state=deliveries.READ)
        deliveries.settle(whole["key"])
    if died == "between its pieces":
        real = service._tell

        async def dies(*args):
            await real(*args)
            raise SystemExit
        monkeypatch.setattr(service, "_tell", dies)
        with pytest.raises(SystemExit):
            show(user, card)
        monkeypatch.setattr(service, "_tell", real)
    service._locks.clear()
    work(looks=3)
    said = meta.to(sender)
    if asked_by == "the page":
        assert said == []
        return
    assert [bool(wa.buttons(m)) for m in said].count(True) == 1 and "Start" in wa.buttons(said[-1])
    assert len({wa.words(m) for m in said}) == len(said)
    service._shown.clear()  # one more process: Meta has it already
    work()
    assert len(meta.to(sender)) == len(said)


@pytest.mark.parametrize("callers", [2, 4])
def test_first_calls_at_the_same_moment_create_the_table_one_after_another(monkeypatch, callers):
    """confirm.init_db"""
    inside, most = [], []

    def create(**_how):
        inside.append(1)
        most.append(len(inside))
        time.sleep(0.05)
        inside.pop()
    monkeypatch.setattr(confirm.Confirmation.__table__, "create", create)
    monkeypatch.setattr(confirm, "_initialized_for_url", None)
    with ThreadPoolExecutor(callers) as pool:
        list(pool.map(lambda _n: confirm.init_db(), range(callers)))
    assert set(most) == {1}


@pytest.mark.parametrize("waiting", [store.NEW, store.HELD])
def test_end_waiting_ends_this_links_waiting_question_once(waiting):
    """store.end_waiting: only the phone that asked, only a message that is
    still waiting, and only the first time."""
    user = person()
    connected(user, project_of(user))
    a = store.link_of(user["id"])["id"]
    other = person()
    connected(other, project_of(other))
    b = store.link_of(other["id"])["id"]
    m = arrived(store.link_of(user["id"]), QUESTIONS[0], state=waiting)["message_id"]

    assert store.end_waiting(b, m) is False  # another phone cannot end it
    assert store.end_waiting(a, "wamid.not-a-message") is False  # nothing waits under that id
    assert store.end_waiting(a, m) is True  # its own phone ends it
    row = _row(m)
    assert row["state"] == store.DONE and row["body_enc"] is None
    assert store.end_waiting(a, m) is False  # it is already ended


@pytest.mark.parametrize("waiting", [store.NEW, store.HELD])
def test_stop_pressed_on_a_waiting_question_says_stopped(web, meta, waiting):
    """service._press over store.end_waiting: Stop on a question that only
    waits (no turn runs) ends the wait and says so."""
    user = person()
    sender = connected(user)  # connected, no project chosen: a question only waits
    held = store.link_of(user["id"])
    m = arrived(held, QUESTIONS[0], state=waiting)["message_id"]

    _button(held, f"stop:{m}")
    work(looks=2)
    assert any(wa.words(msg) == "Stopped." for msg in meta.to(sender))
    assert _row(m)["state"] == store.DONE
