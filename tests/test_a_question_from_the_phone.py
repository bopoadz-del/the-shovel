"""A question from the phone (app/core/whatsapp/service.py): asked once, in its
place, by one process, and answered or closed in words."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from sqlalchemy import delete
from sqlalchemy.exc import OperationalError

from app.core import agent_memory, ask, deliveries, privileges, projects, turn_facts, turn_gate, users
from app.agents.driver import llm
from app.core.db import SessionLocal
from app.core.models import Delivery, Project, WhatsAppInbound, WhatsAppLink
from app.core.whatsapp import service, store
from app.routers import chat as chat_door
from tests import meta_on_this_machine as wa
from tests._fixture_values import PASSWORD
from tests.whatsapp_people import NOW, QUESTIONS, arrived, change, chat_of, connected, person, phone, place, project_of, rows_of
from tests.whatsapp_steps import died, signed_in, to_deliver, wholes, work
from tests.whatsapp_people import kept  # noqa: F401 -- a fixture
from tests.whatsapp_steps import meta, model, on, web  # noqa: F401 -- fixtures

pytestmark = pytest.mark.usefixtures("on")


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


@pytest.mark.parametrize("question", QUESTIONS)
def test_the_same_message_three_times_is_one_question_and_one_answer(web, meta, model, question):
    user = person()
    sender = connected(user, project_of(user))
    message = wa.message(sender, text=question)
    for _ in range(3):
        assert wa.post(web, message).json() == {"status": "ok"}
        work()
    assert model.asked() == [question]
    (whole,) = wholes(user)
    kept = agent_memory.get_messages(whole["conversation_id"])
    assert [m["role"] for m in kept] == ["user", "assistant"] and kept[0]["content"] == question
    said = [wa.words(m) for m in meta.to(sender)]
    assert [f"Answer for {user['id']}." in s for s in said] == [False, True, False] and "Synthetic" in said[-1]
    (row,) = [r for r in rows_of(WhatsAppInbound) if r["message_id"] == store.about(message["id"])]
    assert (row["state"], row["body_enc"], row["said_id"]) == ("done", None, kept[0]["id"])


@pytest.mark.parametrize("order", [1, -1])
def test_two_users_at_once_stay_apart(web, meta, model, order):
    people = [person() for _ in range(2)]
    places = [project_of(u, f"Synthetic {n}") for n, u in enumerate(people)]
    phones = [connected(u, p) for u, p in zip(people, places)]
    for sender, question in list(zip(phones, QUESTIONS))[::order]:
        wa.post(web, wa.message(sender, text=question))
    work()
    assert sorted(model.asked()) == sorted(QUESTIONS) and privileges.caller_user() is None
    for n, (user, sender) in enumerate(zip(people, phones)):
        said = " ".join(wa.words(m) for m in meta.to(sender))
        other = people[1 - n]["id"]
        assert f"Answer for {user['id']}." in said and other not in said and f"Project: Synthetic {n}" in said
        (whole,) = wholes(user)
        assert agent_memory.get_messages(whole["conversation_id"])[0]["content"] == QUESTIONS[n]


@pytest.mark.parametrize("facts,safe", [("project_corpus", True), ("general_knowledge", True)])
def test_a_turn_from_a_phone_says_so_and_never_teaches(web, model, meta, facts, safe):
    seen = []
    user = person()
    sender = connected(user, project_of(user))

    async def look():
        seen.append(turn_facts.current())
    model.hold = look
    wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    work()
    (now,) = seen
    assert (now.channel, now.zone) == ("whatsapp", "Asia/Dubai")
    from app.core.rag import dataset_log

    record = dataset_log.DatasetRecord(question="q", answer="a", verdict=facts, evidence_plan=(), retrieved_ids=(), citations=())
    before = turn_facts.current()
    try:
        turn_facts.set(now)
        assert dataset_log.append_dataset_record("p", record) is None
        turn_facts.set(turn_facts.Facts())
        assert (dataset_log.append_dataset_record("p", record) is not None) is safe
    finally:
        turn_facts.set(before)


@pytest.mark.parametrize("late", [1, 3])
def test_what_is_sent_while_a_question_runs_is_the_next_question_in_order(web, meta, model, late):
    user = person()
    sender = connected(user, project_of(user))
    more = [f"And number {n}?" for n in range(late)]

    async def another():
        if model.hold:
            model.hold = None
            for words in more:
                await asyncio.to_thread(service.take_in, wa.payload([wa.message(sender, text=words)]))
            await asyncio.sleep(0.3)
    model.hold = another
    wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    work()
    assert model.asked() == [QUESTIONS[0], *more]
    assert len({w["conversation_id"] for w in wholes(user)}) == 1 and len(wholes(user)) == late + 1
    assert len([m for m in model.sent[-1] if m["role"] == "user"]) == late + 1  # the chat so far goes with it


@pytest.mark.parametrize("cap", ["2", "9"])
def test_the_platforms_daily_limit_is_asked_first(monkeypatch, web, meta, model, cap):
    from app.core import usage_tracker

    monkeypatch.setenv("USAGE_DAILY_CAP_USD", cap)
    user = person()
    monkeypatch.setattr(usage_tracker, "is_over_cap", lambda who, most: (who, most) == (user["id"], 2.0))
    sender = connected(user, project_of(user))
    wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    work()
    assert len(model.sent) == (0 if cap == "2" else 1)
    assert ("limit" in wa.words(meta.to(sender)[0])) is (cap == "2")


@pytest.mark.parametrize("stored", ["answer", "question", "nothing"])
@pytest.mark.parametrize("question", QUESTIONS)
def test_after_a_process_died_the_chat_is_read_before_anything_is_paid_again(web, meta, model, stored, question):
    """service._recover"""
    user = person()
    project = project_of(user)
    sender = connected(user, project)
    message = wa.message(sender, text=question)
    wa.post(web, message)
    chat = agent_memory.new_workspace_chat_id(project)
    held = store.link_of(user["id"])
    place(held["id"], project, chat)
    store.move(store.about(message["id"]), store.NEW, state=store.RUNNING, conversation_id=chat)
    agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=user["id"])
    asked = agent_memory.append_message(chat, "user", question)["id"] if stored != "nothing" else None
    if stored == "answer":
        agent_memory.append_message(chat, "assistant", "It is 42 days.")
    work(looks=2)
    said = meta.to(sender)
    assert model.sent == []
    if stored == "answer":
        assert "It is 42 days." in wa.words(said[0]) and len(wholes(user)) == 1
        assert _row(store.about(message["id"]))["said_id"] == asked  # so that no equal question takes it for its own
        return
    (over,) = said
    assert "Send it again" in wa.words(over)
    work()
    assert model.sent == [] and wholes(user) == [] and rows_of(WhatsAppInbound)[-1]["state"] == store.DONE


@pytest.mark.parametrize("silent,taken", [(timedelta(minutes=1), False), (timedelta(minutes=4), True)])
def test_one_process_answers_one_user_until_it_goes_silent(web, model, silent, taken):
    user = person()
    sender = connected(user, project_of(user))
    now = datetime.now(timezone.utc)
    held = store.link_of(user["id"])
    assert store.take_lease(held["id"], "another process", now)
    wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    work(lambda: now + silent)
    assert len(model.sent) == (1 if taken else 0)


@pytest.mark.parametrize("code,words", [(190, "sign-in"), (131042, "payment method"), (131047, "24 hours"), (5, "did not take")])
def test_a_refusal_is_told_and_the_answer_stays_on_the_page(web, meta, code, words):
    user, admin = person(), person("admin")
    connected(user, project_of(user))
    meta.reply = lambda _m: wa.refusal(code)
    row = to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.")
    work(looks=2)
    (whole,) = wholes(user)
    assert whole["state"] == "failed" and words in deliveries.reason(whole)
    assert agent_memory.get_message(row["conversation_id"], row["message_id"])["content"] == "It is 42 days."
    trouble = web.get("/v1/whatsapp", headers=signed_in(admin)).json()["trouble"]
    assert (trouble is None) if code == 131047 else words in trouble["reason"]
    assert "trouble" not in web.get("/v1/whatsapp", headers=signed_in(user)).json()


@pytest.mark.parametrize("failures", [1, 3])
def test_a_database_that_stumbles_does_not_cost_the_running_answer(monkeypatch, web, meta, model, failures):
    user = person()
    sender = connected(user, project_of(user))
    real, left = store.link, []

    def stumbles(link_id):
        if left:
            left.pop()
            raise RuntimeError("the database is away")
        return real(link_id)
    monkeypatch.setattr(store, "link", stumbles)

    async def meanwhile():
        left.extend([None] * failures)
        await asyncio.sleep(0.6)
    model.hold = meanwhile
    wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    work()
    assert not left and len(model.sent) == 1 and len(wholes(user)) == 1


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("when", ["the first word is out", "the turn has just ended"])
def test_what_comes_at_the_very_end_of_an_answer_is_asked_next_once(monkeypatch, web, meta, model, when, count):
    user = person()
    sender = connected(user, project_of(user))
    more = [f"And number {n}?" for n in range(count)]
    left = [more]

    def arrive():
        for words in left.pop() if left else []:
            service.take_in(wa.payload([wa.message(sender, text=words)]))
    if when.startswith("the first"):
        real = llm.stream

        async def stream(*args, **kw):
            async for piece in real(*args, **kw):
                yield piece
                await asyncio.to_thread(arrive)
        monkeypatch.setattr(llm, "stream", stream)
    else:
        real_answered = store.answered

        def answered(*args):
            done = real_answered(*args)
            arrive()
            return done
        monkeypatch.setattr(store, "answered", answered)
    wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    work()
    assert model.asked() == [QUESTIONS[0], *more]
    assert len(wholes(user)) == count + 1 and len({w["conversation_id"] for w in wholes(user)}) == 1


@pytest.mark.parametrize("question", QUESTIONS)
def test_a_chat_deleted_while_its_question_runs_is_told_to_the_phone(web, meta, model, question):
    """service._chat_went"""
    from app.core import agent_memory

    user = person()
    sender = connected(user, project_of(user))
    chat = store.link_of(user["id"])["conversation_id"]

    async def deleted():
        agent_memory.delete_conversation(chat)
    model.hold = deleted
    wa.post(web, wa.message(sender, text=question))
    work(looks=2)
    (_start, end) = [wa.words(m) for m in meta.to(sender)]
    assert "was cleared or deleted" in end and wholes(user) == []


@pytest.mark.parametrize("ends", ["allowance", "access"])
def test_a_project_no_longer_open_is_not_asked_in(web, meta, model, ends):
    user = person()
    project = project_of(user)
    sender = connected(user, project)
    if ends == "allowance":
        store.allow_project(project, user["id"], False)
    else:
        change(Project, Project.id == project, user_id=person()["id"])
    wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    work(looks=2)
    assert model.sent == [] and [wa.words(m) for m in meta.to(sender)][0].startswith("None of your projects")


@pytest.mark.parametrize("words", [["a voice note"], ["one", "two"]])
def test_what_is_not_text_is_answered_in_words_and_starts_nothing(web, meta, model, words):
    user = person()
    sender = connected(user, project_of(user))
    for _ in words:
        wa.post(web, wa.message(sender, type="audio", audio={"id": "1"}))
    work()
    assert [wa.words(m) for m in meta.to(sender)] == ["I can read text here, nothing else yet."] * len(words)
    assert model.sent == []


@pytest.mark.parametrize("change", ["phone", "password"])
def test_a_phone_taken_off_while_its_question_runs_stops_the_question(web, meta, model, change, caplog):
    user = person()
    sender = connected(user, project_of(user))
    ended = []

    async def taken_off():
        change_it = (lambda: store.unlink(user["id"])) if change == "phone" else (
            lambda: users.set_password(user["id"], "another-" + PASSWORD))
        await asyncio.to_thread(change_it)
        try:
            await asyncio.sleep(20)
            ended.append("ran on")
        except asyncio.CancelledError:
            ended.append("stopped")
            raise
    model.hold = taken_off
    wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    work(looks=2)
    assert ended == ["stopped"] and "broke off" not in caplog.text and wholes(user) == []
    assert [list(wa.buttons(m)) for m in meta.to(sender)] == [["Stop"]]


@pytest.mark.parametrize("question", QUESTIONS)
def test_two_equal_questions_are_two(web, meta, model, question):
    user = person()
    connected(user, project_of(user))
    died(user, web, question, [("user", question), ("assistant", "It is 42 days.")])
    work(looks=2)
    second, _chat = died(user, web, question)  # died before it was stored
    work(looks=2)
    (row,) = store.inbound(WhatsAppInbound.message_id == second)
    assert row["state"] == store.DONE and len(wholes(user)) == 1 and model.sent == []


@pytest.mark.parametrize("end", ["deleted", "cleared", "purged"])
@pytest.mark.parametrize("stored", [True, False])
def test_no_word_of_a_chat_that_is_gone_stays(web, meta, end, stored):
    user = person()
    project = project_of(user)
    connected(user, project)
    message, chat = died(user, web, QUESTIONS[0], [("user", QUESTIONS[0])] if stored else [])
    work()
    (row,) = store.inbound(WhatsAppInbound.message_id == message)
    assert row["state"] == store.DONE and row["body_enc"] is None
    if end == "deleted":
        agent_memory.delete_conversation(chat)
    elif end == "cleared":
        agent_memory.clear_conversation(chat)
    else:
        projects.archive_project(project)
        projects.purge_archived_project(project)
    (row,) = store.inbound(WhatsAppInbound.message_id == message)
    assert (row["state"], row["body_enc"]) == ("done", None)


@pytest.mark.parametrize("answered", [True, False])
@pytest.mark.parametrize("known", [True, False])
def test_the_chat_says_whether_a_question_was_answered(answered, known):
    user, project, held = phone()
    row = arrived(held, QUESTIONS[0], store.INTERRUPTED)
    chat, ids = chat_of(user, project, ("user", QUESTIONS[0]), *([("assistant", "Late: S-104.")] if answered else []))
    row.update(conversation_id=chat, said_id=ids[0] if known else None)
    asked, answer = service._asked_and_answered(row)
    assert asked["id"] == ids[0] and (answer["id"] if answer else None) == (ids[1] if answered else None)
    # Another message is known to have asked it: this row's was never stored.
    arrived(held, QUESTIONS[0], store.DONE, conversation_id=chat, said_id=ids[0])
    assert service._asked_and_answered({**row, "said_id": None}) == (None, None)


@pytest.mark.parametrize("here", [True, False])
def test_one_turn_at_a_time_in_a_chat(monkeypatch, here):
    key = turn_gate.turn_key("u", "c")
    monkeypatch.setattr(turn_gate, "at_door", lambda asked: object() if here and asked == key else None)
    assert service._in_a_turn({"user_id": "u"}, {"conversation_id": "c"}) is here


@pytest.mark.parametrize("running,most,alive,room", [(0, 1, True, True), (1, 1, True, False), (1, 2, True, True), (1, 1, False, True)])
def test_there_is_room_for_so_many_questions_whichever_process_asks_them(running, most, alive, room):
    """store.begin"""
    for n in range(running):
        _u, _p, other = phone()
        arrived(other, QUESTIONS[0], store.RUNNING)
        assert store.take_lease(other["id"], f"process {n}", NOW if alive else NOW - 2 * store.LEASE)
    _user, _project, held = phone()
    row = arrived(held, QUESTIONS[1])
    if not room:
        with pytest.raises(store.NoRoom):
            store.begin(row["message_id"], most, NOW)
        assert _row(row["message_id"])["state"] == store.NEW
        return
    assert store.begin(row["message_id"], most, NOW) == {**row, "state": store.RUNNING}
    assert store.begin(row["message_id"], most + 1, NOW) is None


@pytest.mark.parametrize("processes", [2, 4])
def test_many_that_begin_at_once_never_pass_the_limit(processes):
    """store.begin, also on a database with more than one writer"""
    rows = []
    for n in range(processes):
        _u, _p, held = phone()
        store.take_lease(held["id"], str(n), NOW)
        rows.append(arrived(held, QUESTIONS[0]))

    def one(row):
        try:
            return store.begin(row["message_id"], 1, NOW) is not None
        except (store.NoRoom, OperationalError):
            return False
    with ThreadPoolExecutor(processes) as pool:
        list(pool.map(one, rows))
    assert [_row(r["message_id"])["state"] for r in rows].count(store.RUNNING) == 1


@pytest.mark.parametrize("fault", [RuntimeError("one"), ValueError("two")])
def test_a_look_that_fails_with_no_question_running_ends_and_frees_the_phone(monkeypatch, fault):
    _user, _project, held = phone()

    def broken(_link):
        raise fault
    assert store.take_lease(held["id"], service._WORKER, NOW)
    monkeypatch.setattr(store, "link", broken)
    with pytest.raises(type(fault), match=str(fault)):
        asyncio.run(asyncio.wait_for(service._serve(held["id"], service._clock), 10))
    assert store.take_lease(held["id"], "another", NOW)


@pytest.mark.parametrize("ends", ["the phone", "the lease"])
def test_a_question_does_not_run_on_when_the_phone_or_its_lease_is_gone(monkeypatch, ends):
    user, _project, held = phone()
    row, seen, looks = arrived(held, QUESTIONS[0], conversation_id="c-" + held["id"]), [], []

    async def turn(*_):
        try:
            seen.append("runs")
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            seen.append("stopped")
            raise

    async def waiting(*_):
        looks.append(1)
        return [row], {} if ends == "the phone" and len(looks) > 2 else {"user_id": user["id"]}

    async def lease(*_):
        while ends == "the phone" or len(looks) < 3:
            await asyncio.sleep(0.01)

    async def go():
        await asyncio.wait_for(service._serve(held["id"], service._clock), 10)
        await asyncio.sleep(0)
        assert seen == ["runs", "its turn", "stopped"]
    monkeypatch.setattr(service, "PRESS_S", 0.01)
    monkeypatch.setattr(service, "_turn", turn)
    monkeypatch.setattr(service, "_waiting", waiting)
    monkeypatch.setattr(service, "_keep_lease", lease)
    monkeypatch.setattr(turn_gate.Mine, "stop", lambda _self: seen.append("its turn"))
    asyncio.run(go())


@pytest.mark.parametrize("then", ["another project", "not me"])
def test_what_waits_is_read_again_after_each_button(meta, then):
    """service._waiting"""
    user, _project, held = phone()
    other = project_of(user, "Another")
    pressed = f"project:{other}" if then == "another project" else f"notme:{held['id']}"
    arrived(held, pressed, kind=store.BUTTON)
    arrived(held, QUESTIONS[0])
    rows, auth = asyncio.run(service._waiting(held, service._clock))
    if then == "not me":
        assert (rows, auth) == ([], {})
        return
    assert [(r["kind"], r["project_id"]) for r in rows] == [(store.TEXT, other)] and auth["user_id"] == user["id"]


@pytest.mark.parametrize("ends", ["deleted", "cleared"])
@pytest.mark.parametrize("stored", [True, False])
def test_a_question_whose_chat_goes_is_stopped_and_sends_nothing_of_it(monkeypatch, meta, ends, stored):
    """service._serve: also while the turn waits for its place, when nothing is stored yet"""
    user, project, held = phone()
    agent_memory.get_or_create_conversation(held["conversation_id"], "project-assistant", project, owner_id=user["id"])
    came, ran_on = arrived(held, QUESTIONS[0]), []

    async def put(auth, words, project, chat, _history, _each):
        door_key = turn_gate.turn_key(auth["user_id"], chat)
        leave = turn_gate.arrive(door_key, words)
        if stored:
            agent_memory.append_message(chat, "user", words)
        (agent_memory.delete_conversation if ends == "deleted" else agent_memory.clear_conversation)(chat)
        try:
            for _ in range(200):
                if turn_gate.at_door(door_key).stopped:
                    return "", True
                await asyncio.sleep(0.02)
            ran_on.append(1)
            return "", False
        finally:
            leave()
    monkeypatch.setattr(ask, "put", put)
    monkeypatch.setattr(service, "PRESS_S", 0.02)
    work()
    assert not ran_on and _row(came["message_id"])["state"] == store.DONE and wholes(user) == []
    assert ["was cleared or deleted" in wa.words(m) for m in meta.sent] == [False, True]


@pytest.mark.parametrize("deleted", [True, False])
def test_the_question_after_one_that_broke_off_is_asked_where_it_belongs_by_then(monkeypatch, meta, answers, deleted):
    """service._next_question: the rows are read again after a recovery"""
    user, project, held = phone()
    chat, _ids = chat_of(user, project)
    place(held["id"], project, chat)
    held = store.link(held["id"])
    arrived(held, "The one before.", store.RUNNING)
    arrived(held, QUESTIONS[1])
    if deleted:
        def reply(_message):
            meta.reply = None
            agent_memory.delete_conversation(chat)
        meta.reply = reply
    work()
    ((words, _project, asked_in),) = answers
    assert words == QUESTIONS[1] and (asked_in == chat) is not deleted
    assert (agent_memory.get_conversation(chat) is None) is deleted


@pytest.mark.parametrize("channel,kept", [(turn_facts.WHATSAPP, 0), (None, 1)])
def test_a_calculation_nobody_has_leaves_no_words_of_a_phone(monkeypatch, channel, kept):
    """runtime._nudge_for_failed_tool"""
    from types import SimpleNamespace

    from app.agents import runtime
    from app.lib import new_domain_candidates

    seen = []
    monkeypatch.setattr(new_domain_candidates, "log_new_domain_candidate", lambda *a, **_k: seen.append(a))
    if channel:
        monkeypatch.setattr(turn_facts, "may_teach", lambda: turn_facts.Facts(channel=channel).channel != channel)
    said = runtime._nudge_for_failed_tool(
        {"name": "construction_calc", "result": {"status": "error", "error": "Unknown calculation"}},
        SimpleNamespace(can_delegate=True, name="a"), "p", [{"role": "user", "content": QUESTIONS[0]}])
    assert said and len(seen) == kept


@pytest.mark.parametrize("beats", [1, 3])
def test_the_lease_is_kept_until_another_has_it(monkeypatch, beats):
    asked = []

    def take(link, worker, _now):
        asked.append((link, worker))
        if len(asked) == 1 and beats > 1:
            raise RuntimeError("one missed beat")
        return len(asked) < beats
    monkeypatch.setattr(service, "BEAT_S", 0.001)
    monkeypatch.setattr(store, "take_lease", take)
    asyncio.run(asyncio.wait_for(service._keep_lease("l", service._clock), 5))
    assert asked == [("l", service._WORKER)] * beats


@pytest.mark.parametrize("words", QUESTIONS)
def test_a_question_is_known_by_its_id_while_its_turn_runs(monkeypatch, meta, words):
    """``note_the_question`` in service._question."""
    user, project, held = phone()
    row, seen = arrived(held, words), []

    async def put(_auth, asked, _project, chat, _history, noted):
        agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=user["id"])
        kept = agent_memory.append_message(chat, "user", asked)["id"]
        monkeypatch.setattr(agent_memory, "question_stored", lambda at: kept if at == chat else None)
        await noted()
        seen.append((kept, *store.inbound(WhatsAppInbound.message_id == row["message_id"])))
        return "", False
    monkeypatch.setattr(ask, "put", put)
    assert asyncio.run(service._question(held, dict(row), {"user_id": user["id"]}, service._clock))
    ((kept, during),) = seen
    assert (during["state"], during["said_id"], during["body_enc"]) == (store.RUNNING, kept, None)
    assert [wa.words(m) for m in meta.sent] == ["Working on it.", "No answer came."]


@pytest.mark.parametrize("then", ["another project", "a new chat"])
def test_a_question_is_asked_where_the_phone_was_when_it_came(meta, answers, then):
    """store.receive, store.choose_project, store.new_chat"""
    user, project, held = phone()
    first = arrived(held, QUESTIONS[0])
    other = project_of(user, "Another")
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


@pytest.mark.parametrize("state", [store.DONE, store.RUNNING])
def test_a_question_that_does_not_wait_any_more_is_not_asked(meta, answers, state):
    """service._question: it was ended, or another process took it, after this one read it"""
    user, _project, held = phone()
    row = arrived(held, QUESTIONS[0])
    change(WhatsAppInbound, WhatsAppInbound.message_id == row["message_id"], state=state)
    auth = {"user_id": user["id"], "role": "user"}
    assert asyncio.run(service._question(held, row, auth, lambda: NOW)) is True
    assert answers == [] and meta.sent == [] and _row(row["message_id"])["state"] == state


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
            change(Project, Project.id == project, user_id=person()["id"])
        return "", False
    monkeypatch.setattr(ask, "put", put)
    arrived(held, QUESTIONS[0])
    work(looks=2)
    code = service.NOT_ALLOWED if why == "allowance" else service.NO_ACCESS
    assert [wa.words(m) for m in meta.sent] == ["Working on it.", service.WORDS[code]]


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
    """service._serve, service._question, store.begin"""
    monkeypatch.setenv("WHATSAPP_MAX_TURNS", str(most))
    peak, here = [], []

    async def put(_auth, _words, _project, _chat, _history, _each):
        here.append(1)
        peak.append(len(here))
        await asyncio.sleep(0.2)
        here.pop()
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


@pytest.mark.parametrize("frames,reason", [
    (['data: {"type": "token", "content": "x"}\n\n', "data: [DONE]\n\n"], ""),
    (['data: {"type": "error", "message": "No room now."}\n\n', ": wait\n\n"], "No room now."),
    (['data: {"type": "error", "error": "Gone."}\n\n', "data: [1]\n\n"], "Gone.")])
@pytest.mark.parametrize("stopped", [True, False])
def test_a_question_put_with_no_page_there_says_how_it_ended(monkeypatch, frames, reason, stopped):
    asked, looked = [], []

    async def open_turn(auth, body, headers):
        asked.append((auth, body, headers))
        turn_gate.arrive(turn_gate.turn_key(auth["user_id"], body["conversation_id"]), body["message"])

        async def each():
            for frame in frames:
                yield frame
            if stopped:
                turn_gate.at_door(turn_gate.turn_key("u-1", "c-1")).stopped = True
        return each()

    async def look():
        looked.append(1)
    monkeypatch.setattr(chat_door, "open_turn", open_turn)
    assert asyncio.run(ask.put({"user_id": "u-1"}, QUESTIONS[0], "p-1", "c-1", None, look)) == (reason, stopped)
    assert len(looked) == len(frames) and asked[0][1] == {
        "message": QUESTIONS[0], "project_id": "p-1", "conversation_id": "c-1", "history": []}


@pytest.mark.parametrize("when", ["before it arrives", "while it waits", "while it runs"])
def test_one_turn_is_stopped_and_not_the_other_of_its_chat(when):
    """turn_gate.Mine"""
    key, ran = turn_gate.turn_key("u-9", "c-9"), []

    async def frames(name):
        ran.append(name)
        await asyncio.sleep(60 if name == "phone" else 0)  # the phone's ends by Stop alone, however slow the machine
        yield name

    async def page():
        leave = turn_gate.arrive(key, "On the page?")
        return [f async for f in turn_gate.hold_until_done(frames("page"), lambda: None, key, leave)]

    async def go():
        mine = turn_gate.Mine()
        turn_gate.MINE.set(mine)
        if when == "before it arrives":
            mine.stop()
        leave = turn_gate.arrive(key, QUESTIONS[0])
        if when == "while it waits":
            mine.stop()
        if when != "while it runs":
            leave()
            turn_gate.MINE.set(None)
            return mine, await page()
        reader = turn_gate.hold_until_done(frames("phone"), lambda: None, key, leave)
        await asyncio.sleep(0.01)
        turn_gate.MINE.set(None)
        other = asyncio.create_task(page())
        await asyncio.sleep(0.01)
        mine.stop()
        assert [f async for f in reader] == []
        return mine, await other
    mine, seen = asyncio.run(go())
    assert mine.door.stopped and seen == ["page"] and ran == (["phone", "page"] if when == "while it runs" else ["page"])
