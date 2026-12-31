"""One step at a time, with no server: who a message may go to, what a card
shows and what its buttons do (app/core/whatsapp/service.py), and what the
rest of the app keeps of a chat and of a turn."""
from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

from app.agents.driver import trace_record
from app.core import agent_memory, confirm, deliveries
from app.core.models import WhatsAppLink
from app.core.whatsapp import client, service, store
from app.routers import exports
from tests import whatsapp_support as wa
from tests.whatsapp_steps import QUESTIONS, change, chat_of, delivery, on, phone  # noqa: F401 -- on is a fixture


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


@pytest.mark.parametrize("gone,why", [(None, None), ("phone", service.NOT_CONNECTED), ("another's", service.NOT_CONNECTED),
                                      ("project", service.NO_ACCESS), ("chat", service.NO_ACCESS), ("allowance", service.NOT_ALLOWED)])
def test_something_of_a_chat_goes_only_to_who_may_have_it_now(gone, why):
    """service._open_to"""
    user, project, held = phone()
    chat, _ids = _chat(user, project)
    asks, auth = user["id"], asyncio.run(service._user_of(user["id"]))
    if gone == "phone":
        store.unlink(user["id"])
    elif gone == "another's":
        asks = "someone else"
    elif gone == "project":
        project = wa.project_of(wa.person())
    elif gone == "chat":
        chat = _chat(user, wa.project_of(user))[0]
    elif gone == "allowance":
        store.allow_project(project, user["id"], False)
    going = service._open_to(held["id"], asks, project, chat, auth)
    if why is None:
        assert asyncio.run(going)["id"] == held["id"]
        return
    with pytest.raises(deliveries.NotNow) as refused:
        asyncio.run(going)
    assert refused.value.code == why


@pytest.mark.parametrize("key,window,template,why", [
    ("m", True, "", None), ("m", False, "ready", None), ("m", False, "", client.WINDOW_CLOSED), ("no such run", True, "", service.NO_ITEM)])
def test_a_delivery_goes_while_its_item_and_its_time_allow_it(monkeypatch, key, window, template, why):
    """service._may_go"""
    user, project, held = phone()
    chat, _ids = _chat(user, project)
    monkeypatch.setenv("WHATSAPP_READY_TEMPLATE", template)
    if not window:
        change(WhatsAppLink, WhatsAppLink.id == held["id"], last_inbound_at="2026-01-01T00:00:00Z")
    row = delivery(user=user["id"], chat=chat, key=f"{key}:whatsapp:{held['id']}", project_id=project, target=held["id"])
    going = service._may_go(row, asyncio.run(service._user_of(user["id"])))
    if why is None:
        assert asyncio.run(going)["id"] == held["id"]
        return
    with pytest.raises(deliveries.NotNow) as refused:
        asyncio.run(going)
    assert refused.value.code == why


@pytest.mark.parametrize("asked_here,window", [(True, True), (True, False), (False, True)])
def test_the_phone_is_told_why_only_of_what_it_asked_for(monkeypatch, told, asked_here, window):
    """service._say_why"""
    _user, _project, held = phone()
    monkeypatch.setattr(service, "_asked_here", lambda _row: asked_here)
    monkeypatch.setattr(service, "_window_open", lambda _held, _now: window)
    asyncio.run(service._say_why({"id": "d", "target": held["id"]}, service.NOT_ALLOWED))
    assert told == [("d:why", service.WORDS[service.NOT_ALLOWED], [])] * (asked_here and window)


@pytest.mark.parametrize("taken,asked_here", [(True, True), (True, False), (False, True)])
def test_what_waits_for_a_press_follows_the_answer_to_the_phone_that_asked(monkeypatch, taken, asked_here):
    """service.deliver"""
    did, row = [], {"target": "l", "user_id": "u", "conversation_id": "c"}

    async def send(_row):
        did.append("sent")

    async def show(*at):
        did.append(at)
    monkeypatch.setattr(deliveries, "take", lambda _row, _now: taken)
    monkeypatch.setattr(service, "_asked_here", lambda _row: asked_here)
    monkeypatch.setattr(service, "_send", send)
    monkeypatch.setattr(service, "_show_cards", show)
    asyncio.run(service.deliver(row))
    assert did == (["sent"] + [("l", "u", "c")] * asked_here if taken else [])


@pytest.mark.parametrize("count", [0, 2, client.MAX_LIST + 1])
def test_the_projects_offered_are_those_allowed(monkeypatch, told, count):
    """service._offer_projects"""
    found = [{"id": f"p{n}", "name": f"Tower {n}"} for n in range(count)]
    monkeypatch.setattr(service, "open_projects", lambda _user: found)
    asyncio.run(service._offer_projects({"user_id": "u"}, "m"))
    ((about, words, rows),) = told
    assert about == "m" and rows == [(f"project:{p['id']}", p["name"]) for p in found]
    assert words.startswith("None of your projects" if not count else "Which project")
    assert (f"of your {count}" in words) is (count > client.MAX_LIST)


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
    asyncio.run(service._show_card(row, held["id"], user["id"]))
    if pieces and not arrives:
        assert [t[0].split(":")[-1] for t in told] == ["1", "page"]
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


@pytest.mark.parametrize("times,ends", [(1, True), (3, False)])
def test_a_message_too_soon_is_tried_again_and_then_given_up(monkeypatch, times, ends):
    """service._go"""
    monkeypatch.setattr(service, "PAIR_S", 0)
    row, left = delivery(state=deliveries.WRITING), [client.TOO_FAST] * times

    async def message(_to, _mark):
        if left:
            raise client.Refused(left.pop())
        return "wamid.1"
    assert asyncio.run(service._go(row, message, "P.1")) is ends
    now = deliveries.get(row["id"], row["user_id"])
    assert (now["state"], now["outside_id"]) == ((deliveries.WRITING, "wamid.1") if ends else (deliveries.FAILED, None))


@pytest.mark.parametrize("address", ["https://a.example", "https://b.example"])
def test_a_link_leads_to_the_pages_own_address(monkeypatch, address):
    """service.site"""
    monkeypatch.setattr(exports, "_public_base_url", lambda: address)
    assert service.site() == address


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_a_message_moves_its_chat_to_the_top(role):
    """agent_memory.append_message"""
    user, project, _held = phone()
    chat, _ids = chat_of(user, project)
    before = agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=user["id"])["updated_at"]
    said = agent_memory.append_message(chat, role, QUESTIONS[0])
    after = agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=user["id"])["updated_at"]
    assert after == said["created_at"] > before


@pytest.mark.parametrize("wrong", [{"ended": "somehow"}, {"question_set": "mine"}])
@pytest.mark.parametrize("channel", ["", "whatsapp"])
def test_a_turns_record_names_its_channel_and_refuses_what_it_does_not_know(channel, wrong):
    """trace_record.build"""
    given = {"turn": "t", "question": QUESTIONS[0], "rounds": [], "final_answer": "It is 42 days.", "ended": "answer",
             "question_set": trace_record.UNSET, "channel": channel, "figures": [], "seconds": 1.0, "provider": "p", "model": "m", "private_tools": ["earlier_chats"],
             "target_calls": [{"tool": "earlier_chats", "args": {"q": "x"}, "result": "y"}]}
    kept = trace_record.build(**given)
    assert kept.get("channel", "") == channel and kept["private"] is True and "private" in trace_record.gate_failures(kept)
    assert ("channel" in trace_record.gate_failures(kept)) is bool(channel) and "'q': 'x'" not in str(kept)
    with pytest.raises(ValueError):
        trace_record.build(**{**given, **wrong})
