"""A question whose process died (app/core/whatsapp/service.py): read back from its
chat, or asked again only at the user's press."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from app.core import agent_memory, deliveries, projects
from app.core.models import Delivery, WhatsAppInbound, WhatsAppLink
from app.core.whatsapp import service, store
from tests import meta_on_this_machine as wa
from tests.whatsapp_people import QUESTIONS, arrived, change, chat_of, connected, person, phone, place, project_of
from tests.whatsapp_steps import died, wholes, work
from tests.whatsapp_people import kept  # noqa: F401 -- a fixture
from tests.whatsapp_steps import meta, model, on, web  # noqa: F401 -- fixtures

pytestmark = pytest.mark.usefixtures("on")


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
        (row,) = store.inbound(WhatsAppInbound.message_id == store.about(message["id"]))
        assert row["said_id"] == asked  # so that no equal question takes it for its own
        return
    (again,) = said
    assert "Ask again" in wa.buttons(again)
    for _ in range(2):  # pressed twice
        wa.post(web, wa.message(sender, button=wa.buttons(again)["Ask again"]))
    work()
    assert model.asked() == [question] and len(wholes(user)) == 1
    assert "already asked again" in " ".join(wa.words(m) for m in meta.to(sender))


@pytest.mark.parametrize("question", QUESTIONS)
def test_two_equal_questions_are_two(web, meta, model, question):
    user = person()
    connected(user, project_of(user))
    died(user, web, question, [("user", question), ("assistant", "It is 42 days.")])
    work(looks=2)
    second, _chat = died(user, web, question)  # died before it was stored
    work(looks=2)
    (row,) = store.inbound(WhatsAppInbound.message_id == second)
    assert row["state"] == "interrupted" and len(wholes(user)) == 1 and model.sent == []


@pytest.mark.parametrize("answer", ["It is 42 days.", "المدة ٤٢ يومًا."])
def test_ask_again_sends_the_answer_that_came_after_all(web, meta, model, answer):
    user = person()
    sender = connected(user, project_of(user))
    _message, chat = died(user, web, QUESTIONS[0], [("user", QUESTIONS[0])])
    work()
    agent_memory.append_message(chat, "assistant", answer)
    wa.post(web, wa.message(sender, button=wa.buttons(meta.to(sender)[-1])["Ask again"]))
    work(looks=2)
    assert model.sent == [] and any(answer in wa.words(m) for m in meta.to(sender))


@pytest.mark.parametrize("how,again", [("refused", True), ("lost", False)])
def test_the_question_whether_to_ask_again_is_repeated_only_when_it_did_not_go(web, meta, how, again):
    user = person()
    sender = connected(user, project_of(user))
    died(user, web, QUESTIONS[0])
    meta.reply = lambda _m: wa.refusal(5) if how == "refused" else "lost"
    work(looks=2)
    meta.reply = None
    before = len(meta.to(sender))
    now = datetime.now(timezone.utc)
    work(lambda: now + timedelta(minutes=5))
    assert len(meta.to(sender)) == before
    work(lambda: now + timedelta(minutes=11), looks=2)
    assert len(meta.to(sender)) - before == int(again)


@pytest.mark.parametrize("end", ["deleted", "cleared", "purged"])
@pytest.mark.parametrize("stored", [True, False])
def test_no_word_of_a_chat_that_is_gone_stays(web, meta, end, stored):
    user = person()
    project = project_of(user)
    connected(user, project)
    message, chat = died(user, web, QUESTIONS[0], [("user", QUESTIONS[0])] if stored else [])
    work()
    (row,) = store.inbound(WhatsAppInbound.message_id == message)
    assert row["state"] == "interrupted" and (row["body_enc"] is None) is stored
    if end == "deleted":
        agent_memory.delete_conversation(chat)
    elif end == "cleared":
        agent_memory.clear_conversation(chat)
    else:
        projects.archive_project(project)
        projects.purge_archived_project(project)
    (row,) = store.inbound(WhatsAppInbound.message_id == message)
    assert (row["state"], row["body_enc"]) == ("done", None)


@pytest.mark.parametrize("ends,state,words", [
    ("answered", store.RUNNING, None), ("asked", store.NEW, QUESTIONS[0]), ("never stored", store.NEW, QUESTIONS[1])])
def test_asked_again_reads_back_an_answer_that_came_after_all(ends, state, words):
    user, project, held = phone()
    if ends == "never stored":
        row = arrived(held, QUESTIONS[1], store.INTERRUPTED)
    else:
        chat, ids = chat_of(user, project, ("user", QUESTIONS[0]), *([("assistant", "x")] if ends == "answered" else []))
        row = arrived(held, QUESTIONS[0], store.INTERRUPTED, conversation_id=chat, said_id=ids[0], body_enc=None)
    assert "no longer here" in service._again({"id": "another"}, row["message_id"])
    assert service._again(held, row["message_id"]) == ""
    assert "already asked again" in service._again(held, row["message_id"])
    (after,) = store.inbound(WhatsAppInbound.message_id == row["message_id"])
    assert after["state"] == state and (words is None or store.unseal(after["body_enc"]) == words)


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


@pytest.mark.parametrize("missing", ["the question", "the phone", "the 24 hours", "the project", "nothing"])
def test_whether_to_ask_again_is_asked_only_where_it_can_go(meta, missing):
    user, project, held = phone()
    row = arrived(held, QUESTIONS[0], store.RUNNING, conversation_id="c", project_id=project)
    if missing != "the question":
        assert store.interrupted(row, held, None)
    if missing == "the phone":
        change(WhatsAppLink, WhatsAppLink.id == held["id"], state=store.SUSPENDED)
    if missing == "the project":
        store.allow_project(project, user["id"], False)
    late = timedelta(hours=25 if missing == "the 24 hours" else 0)
    asyncio.run(service._ask_again(row, datetime.now(timezone.utc) + late))
    assert len(meta.sent) == (missing == "nothing")


@pytest.mark.parametrize("end", ["deleted", "cleared"])
@pytest.mark.parametrize("when", ["before it is read back", "after it was asked about"])
def test_a_question_whose_chat_goes_is_not_asked_about_or_asked_again(web, meta, model, end, when):
    user = person()
    sender = connected(user, project_of(user))
    message, chat = died(user, web, QUESTIONS[0], [("user", QUESTIONS[0])])
    if when == "after it was asked about":
        work()
    (agent_memory.delete_conversation if end == "deleted" else agent_memory.clear_conversation)(chat)
    before = meta.to(sender)
    work(looks=2)
    (row,) = store.inbound(WhatsAppInbound.message_id == message)
    assert (row["state"], row["body_enc"]) == ("done", None) and meta.to(sender) == before
    wa.post(web, wa.message(sender, button=f"again:{message}"))
    work(looks=2)
    assert model.sent == [] and "no longer here" in wa.words(meta.to(sender)[-1]) and agent_memory.get_messages(chat) == []


@pytest.mark.parametrize("hours", [7, 9])
def test_whether_to_ask_again_is_not_asked_hours_later(meta, hours):
    """deliveries.clean_up closes it as too late: Meta did not refuse it"""
    user, project, held = phone()
    row, now = arrived(held, QUESTIONS[0], store.RUNNING, conversation_id="c", project_id=project), datetime.now(timezone.utc)
    assert store.interrupted(row, held, None)
    change(WhatsAppLink, WhatsAppLink.id == held["id"], last_inbound_at=deliveries.utc(now))
    assert deliveries.clean_up(now + timedelta(hours=hours))["too_late"] == 1
    asyncio.run(service._ask_again(row, now + timedelta(hours=hours + 1)))
    assert meta.sent == []
