"""What is done with a phone's message (app/core/whatsapp/service.py), one step at a time.
tests/test_whatsapp.py runs the steps together, from the webhook to what reaches the phone."""
from __future__ import annotations

import asyncio
import io
from datetime import datetime, timedelta, timezone

import pytest

from app.core import agent_memory, ask, confirm, deliveries, turn_gate, users
from app.core.models import Delivery, Project, WhatsAppInbound, WhatsAppLink
from app.core.whatsapp import service, store
from tests import whatsapp_support as wa
from tests._fixture_values import PASSWORD
from tests.whatsapp_steps import NOW, QUESTIONS, arrived, change, chat_of, meta, on, phone, delivery  # noqa: F401 -- on, meta and web are fixtures


@pytest.mark.parametrize("what,may", [("connected", True), ("suspended", False), ("password", False), ("none", False)])
def test_a_phone_may_be_used_while_connected_and_the_password_stands(what, may):
    user, _project, held = phone()
    if what == "suspended":
        store.move_link(held["id"], store.ACTIVE, state=store.SUSPENDED)
    elif what == "password":
        users.set_password(user["id"], "another-" + PASSWORD)
    found = store.may_use("none" if what == "none" else held["id"])
    assert (found is not None) is may and (not may or found["id"] == held["id"])
    assert store.link(held["id"])["state"] == (store.ACTIVE if what in ("connected", "none") else store.SUSPENDED)
    place = service._place(user["id"])
    if what in ("connected", "none"):
        assert (place.target, place.name, place.shown) == (held["id"], "WhatsApp", "WhatsApp, the phone ending 1234")
    else:
        assert place is None


@pytest.mark.parametrize("most,to", [(5, "P.no"), (0, None)])
def test_a_phone_that_says_not_me_ends_the_code(most, to):
    user = wa.person()
    assert service._place(user["id"]) is None
    store.new_code(user["id"], "mark", "UTC")
    held = store.link_of(user["id"])
    assert store.refuse(held["id"], "2026-03-02", most) is None  # no phone sent the code yet
    change(WhatsAppLink, WhatsAppLink.id == held["id"], wa_user_id="P.no")
    try:
        assert store.refuse(held["id"], "2026-03-02", most) == to and store.link_of(user["id"]) is None
        assert store.refuse(held["id"], "2026-03-02", most) is None
    finally:
        store.unlink(user["id"])


@pytest.mark.parametrize("allowed", [True, False])
def test_only_an_allowed_project_is_open_to_the_phone(allowed):
    user = wa.person()
    project = wa.project_of(user, allowed=allowed)
    assert (project in store.allowed_projects()) is allowed is store.allowed(project)
    assert [p["id"] for p in service.open_projects(user["id"])] == ([project] if allowed else [])
    assert service.open_projects(wa.person()["id"]) == []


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


@pytest.mark.parametrize("ends,state,words", [
    ("answered", store.RUNNING, None), ("asked", store.NEW, QUESTIONS[0]), ("never stored", store.NEW, QUESTIONS[1])])
def test_asked_again_reads_back_an_answer_that_came_after_all(ends, state, words):
    user, project, held = phone()
    if ends == "never stored":
        row = arrived(held, QUESTIONS[1], store.INTERRUPTED)
    else:
        chat, ids = chat_of(user, project, ("user", QUESTIONS[0]), *([("assistant", "x")] if ends == "answered" else []))
        row = arrived(held, QUESTIONS[0], store.INTERRUPTED, conversation_id=chat, said_id=ids[0], body_enc=None)
    assert not service._again({"id": "another"}, row["message_id"])
    assert service._again(held, row["message_id"]) and not service._again(held, row["message_id"])
    (after,) = store.inbound(WhatsAppInbound.message_id == row["message_id"])
    assert after["state"] == state and (words is None or store.unseal(after["body_enc"]) == words)


@pytest.mark.parametrize("role", ["user", "admin"])
def test_what_is_sent_is_sent_as_the_user_is_now(role):
    user = wa.person(role)
    auth = asyncio.run(service._user_of(user["id"]))
    assert (auth["user_id"], auth["role"]) == (user["id"], role)
    with pytest.raises(deliveries.NotNow) as stop:
        asyncio.run(service._user_of("nobody" + role))
    assert stop.value.code == service.NO_ACCESS


@pytest.mark.parametrize("words,from_phone", [("Late: S-104.", True), ("متأخر: S-105.", False)])
def test_an_answers_messages_end_with_its_project_and_what_to_do_next(monkeypatch, meta, words, from_phone):
    monkeypatch.setattr(service, "site", lambda: "https://site.example")
    user, project, _held = phone()
    chat, (_asked, answer) = chat_of(user, project, ("user", QUESTIONS[0]), ("assistant", words))
    row = delivery(user=user["id"], chat=chat, key=f"{answer}:1" if from_phone else f"run-{answer}:1",
                 message_id=answer, project_id=project)
    assert service._asked_here(row) is from_phone
    for message in asyncio.run(service._messages(row)):
        asyncio.run(message("P.1", None))
    first, last = meta.to("P.1")
    assert wa.words(first) == words and "Project: " in wa.words(last) and f"https://site.example/projects/{project}?chat={chat}" in wa.words(last)
    assert (last["type"] == "interactive") is from_phone
    with pytest.raises(deliveries.NotNow) as stop:
        asyncio.run(service._messages({**row, "message_id": "gone"}))
    assert stop.value.code == service.ANSWER_GONE


@pytest.mark.parametrize("line", ["The slab of block C waits for its test.", "بلاطة المبنى ج تنتظر الاختبار."])
def test_a_long_answer_is_its_opening_and_a_file_that_holds_it_whole(meta, line):
    """``file`` in service._messages."""
    from docx import Document

    said = [f"{n}. {line}" for n in range(1, 900)]
    user, project, _held = phone()
    chat, (answer,) = chat_of(user, project, ("assistant", "\n\n".join(said)))
    row = delivery(user=user["id"], chat=chat, message_id=answer, project_id=project)
    for message in asyncio.run(service._messages(row)):
        asyncio.run(message("P.1", "mark"))
    opening, held, _last = meta.to("P.1")
    assert said[0] in wa.words(opening) and said[-1] not in wa.words(opening)
    assert held["type"] == "document" and held["biz_opaque_callback_data"] == "mark"
    (sent,) = meta.files
    inside = sent[sent.index(b"PK\x03\x04"):sent.rindex(b"\r\n--")]
    whole = "\n".join(p.text for p in Document(io.BytesIO(inside)).paragraphs)
    assert line in whole and whole.count(line) == len(said)


@pytest.mark.parametrize("running", [True, False])
def test_what_comes_in_wakes_the_loop_when_there_is_one(monkeypatch, running):
    async def go():
        woken = asyncio.Event() if running else None
        monkeypatch.setattr(service, "_woken", woken)
        service.wake()
        return woken is not None and woken.is_set()
    assert asyncio.run(go()) is running


@pytest.mark.parametrize("site", ["", "https://site.example"])
def test_the_fixed_reply_says_how_to_connect(monkeypatch, meta, site):
    monkeypatch.setattr(service, "site", lambda: site)
    asyncio.run(service._send_fixed("P.9"))
    (sent,) = meta.to("P.9")
    assert wa.words(sent) == service._fixed_reply() and "To connect this phone, sign in" in wa.words(sent)
    assert (f"at {site}," in wa.words(sent)) is bool(site)


@pytest.mark.parametrize("states,shown", [(["done", confirm.WAITING, "cancelled"], [1]), ([confirm.WAITING] * 3, [0, 1])])
def test_only_what_still_waits_is_shown_and_a_refusal_ends_it(monkeypatch, states, shown):
    seen = []

    async def show(card, _link, _user):
        seen.append(card["id"])
        if len(seen) == 2:
            raise deliveries.NotNow("whatsapp", "not now")
    monkeypatch.setattr(confirm, "listing", lambda _user, _chat: [{"id": n, "state": s} for n, s in enumerate(states)])
    monkeypatch.setattr(service, "_show_card", show)
    asyncio.run(service._show_cards("l", "u", "c"))
    assert seen == shown


@pytest.mark.parametrize("answered", [True, False])
def test_a_question_whose_process_died_is_answered_from_its_chat_or_asked_about(meta, answered):
    user, project, held = phone()
    came = arrived(held, QUESTIONS[0])  # before its chat was written
    chat, ids = chat_of(user, project, ("user", QUESTIONS[0]), *([("assistant", "Late: S-104.")] if answered else []))
    assert store.move(came["message_id"], store.NEW, state=store.RUNNING, conversation_id=chat)
    (row,) = store.inbound(WhatsAppInbound.message_id == came["message_id"])
    asyncio.run(service._recover(held, dict(row), service._clock))
    (after,) = store.inbound(WhatsAppInbound.message_id == row["message_id"])
    assert (after["state"], after["said_id"]) == (store.DONE if answered else store.INTERRUPTED, ids[0])
    assert [wa.buttons(m) for m in meta.sent] == ([] if answered else [{"Ask again": f"again:{row['message_id']}"}])
    sent = deliveries.rows(Delivery.target == held["id"], Delivery.message_id == ids[-1])
    assert [d["state"] for d in sent] == [deliveries.WAITING] * answered


@pytest.mark.parametrize("missing", ["the question", "the phone", "the 24 hours"])
def test_whether_to_ask_again_is_asked_only_where_it_can_go(meta, missing):
    user, project, held = phone()
    row = arrived(held, QUESTIONS[0], store.RUNNING, conversation_id="c")
    if missing != "the question":
        assert store.interrupted(row, held, None)
    if missing == "the phone":
        change(WhatsAppLink, WhatsAppLink.id == held["id"], state=store.SUSPENDED)
    late = timedelta(hours=25 if missing == "the 24 hours" else 0)
    asyncio.run(service._ask_again(row, datetime.now(timezone.utc) + late))
    assert meta.sent == []


@pytest.mark.parametrize("room,chat", [(True, "c-1"), (True, None), (False, "c-1")])
def test_a_turn_ends_with_what_waits_for_the_users_press(monkeypatch, room, chat):
    seen, held = [], {"id": "l", "user_id": "u"}

    async def question(_held, _row, _auth, _clock):
        seen.append(dict(service._turns))
        return room

    async def show(*at):
        seen.append(at)
    monkeypatch.setattr(service, "_question", question)
    monkeypatch.setattr(service, "_show_cards", show)
    monkeypatch.setattr(service, "_turns", {"l": "m"})
    assert asyncio.run(service._turn(held, {"message_id": "m", "conversation_id": chat}, {}, service._clock)) is room
    assert seen == [{"l": "m"}] + [("l", "u", "c-1")] * (room and chat is not None) and service._turns == {}


@pytest.mark.parametrize("running,most,here,busy", [(0, 1, False, False), (1, 1, False, True), (1, 2, False, False),
                                                    (0, 1, True, True)])
def test_there_is_room_for_so_many_turns_and_one_in_a_chat(monkeypatch, running, most, here, busy):
    monkeypatch.setenv("WHATSAPP_MAX_TURNS", str(most))
    monkeypatch.setattr(service, "_turns", {str(n): "m" for n in range(running)})
    key = turn_gate.turn_key("u", "c")
    monkeypatch.setattr(turn_gate, "at_door", lambda asked: object() if here and asked == key else None)
    assert service._busy({"id": "l", "user_id": "u"}, {"conversation_id": "c"}) is busy
    assert service._in_a_turn({"user_id": "u"}, {"conversation_id": "c"}) is here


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
    key = turn_gate.turn_key(user["id"], row["conversation_id"])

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
        assert seen == ["runs", key, "stopped"] and key is not None
    monkeypatch.setattr(service, "PRESS_S", 0.01)
    monkeypatch.setattr(service, "_turn", turn)
    monkeypatch.setattr(service, "_waiting", waiting)
    monkeypatch.setattr(service, "_keep_lease", lease)
    monkeypatch.setattr(turn_gate, "stop", lambda key: seen.append(key))
    asyncio.run(go())


@pytest.mark.parametrize("kinds,asked", [([store.TEXT], 0), ([store.TEXT, store.TEXT], 0), ([store.TEXT, store.BUTTON], None),
                                         ([store.BUTTON, store.TEXT], None)])
def test_the_next_question_waits_until_the_buttons_are_taken(kinds, asked):
    user, _project, held = phone()
    rows = [{**arrived(held, words, store.NEW), "kind": kind} for words, kind in zip(QUESTIONS, kinds)]
    found = asyncio.run(service._next_question(held, rows, {"user_id": user["id"]}, service._clock))
    assert found is (None if asked is None else rows[asked])


@pytest.mark.parametrize("pressed,late,ends", [("connect", 0, store.CLAIMED), ("connect", 60, None), ("notme", 0, None),
                                               ("connect:another", 0, store.PENDING)])
def test_what_the_phone_says_before_it_is_connected(meta, pressed, late, ends):
    user = wa.person()
    now = datetime.now(timezone.utc)
    code = store.new_code(user["id"], "mark", "UTC", now)
    held = store.link_of(user["id"])
    assert code and held["state"] == store.PENDING
    change(WhatsAppLink, WhatsAppLink.id == held["id"], wa_user_id=f"P.{held['id'][:8]}")
    held = store.link_of(user["id"])
    row = {"message_id": "m." + held["id"], "body_enc": store.seal(pressed if ":" in pressed else f"{pressed}:{held['id']}")}
    asyncio.run(service._connecting(held, row, now + timedelta(minutes=late)))
    after = store.link_of(user["id"])
    assert (after and after["state"]) == ends  # "Not me", and a yes that comes too late, end the code with the one fixed reply
    assert [wa.words(m) for m in meta.to(held["wa_user_id"])] == {
        store.CLAIMED: ["Now press Yes on the page to finish."], store.PENDING: [], None: [service._fixed_reply()]}[ends]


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


@pytest.mark.parametrize("where", ["_serving", "_sending"])
def test_stopping_waits_for_what_runs_to_end(monkeypatch, where):
    ended = []

    async def work():
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0.01)
            ended.append(where)

    async def go():
        monkeypatch.setattr(service, "_task", asyncio.create_task(work()))
        monkeypatch.setattr(service, where, {"a": asyncio.create_task(work())})
        await asyncio.sleep(0)
        await service.stop()
        assert ended == [where] * 2 and service._task is None
    asyncio.run(go())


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


@pytest.mark.parametrize("sent,kind,words", [
    ("Late\0 ones?", store.TEXT, "Late ones?"), ("المتأخرة \ud83d؟ 🏗", store.TEXT, "المتأخرة ؟ 🏗"),
    ("\0", store.OTHER, ""), ("\udfff ", store.OTHER, "")])
def test_what_no_database_can_hold_is_left_out_of_a_message(sent, kind, words):
    message, _phone = service._message({"id": "wamid.1", "from": "971500001234", "type": "text", "text": {"body": sent}}, {})
    assert (message["kind"], message["words"]) == (kind, words)


@pytest.mark.parametrize("switch", [True, False])
def test_the_loop_runs_while_the_block_is_on_and_outlives_a_bad_look(monkeypatch, switch):
    """service.start, service._loop"""
    looks = []

    async def bad():
        looks.append(1)
        service._woken.set()
        if len(looks) == 1:
            raise RuntimeError("the database stumbled")
        await asyncio.sleep(0)
    monkeypatch.setenv("WHATSAPP_ENABLED", str(switch).lower())
    monkeypatch.setattr(service, "look", bad)
    monkeypatch.setattr(service, "_task", None)

    async def go():
        service.start()
        first = service._task
        service.start()
        assert service._task is first and (first is not None) is switch
        for _ in range(200):
            await asyncio.sleep(0)
        await service.stop()
        assert service._task is None and (len(looks) > 2) is switch
    asyncio.run(asyncio.wait_for(go(), 20))
