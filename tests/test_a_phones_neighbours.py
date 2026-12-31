"""What the rest of the app does for WhatsApp: a timed result's places, one door
for a question, the page's own document of an answer, a purge."""
from __future__ import annotations

import asyncio
import contextvars
import io
from datetime import datetime, timedelta, timezone

import pytest

from app.blocks import learning_engine, ml_loop
from app.core import agent_memory, ask, project_purge, timed_actions, turn_facts, turn_gate
from app.core.db import SessionLocal
from app.core.models import WhatsAppInbound
from app.core.whatsapp import store
from app.routers import chat as chat_door, exports
from tests import whatsapp_support as wa
from tests.whatsapp_steps import QUESTIONS, arrived, on, phone, web  # noqa: F401 -- on, meta and web are fixtures


@pytest.mark.parametrize("kinds,ends", [(None, "nowhere"), ([], "nowhere"), (["whatsapp", "whatsapp"], "phone"),
                                        (["fax"], "refused"), ("whatsapp", "refused")])
def test_a_place_is_one_the_user_connected(kinds, ends):
    user, _project, held = phone()
    if ends == "refused":
        with pytest.raises(timed_actions.NotPossible, match="Connected: whatsapp"):
            timed_actions.places_for(user["id"], kinds)
        with pytest.raises(timed_actions.NotPossible, match="None is connected"):
            timed_actions.places_for(wa.person()["id"], kinds)
        return
    found = timed_actions.places_for(user["id"], kinds)
    assert [p["target"] for p in found] == ([held["id"]] if ends == "phone" else [])
    # None named: the item's own, without one that is not connected any more.
    own, gone = {"kind": "whatsapp", "target": held["id"], "shown": "x"}, {"kind": "whatsapp", "target": "before", "shown": "x"}
    assert timed_actions.places_for(user["id"], kinds, {"deliver_to": [own, gone]}) == ([own] if kinds is None else found)


@pytest.mark.parametrize("then,still", [("on", True), ("paused", False), ("elsewhere", False), ("gone", False)])
def test_a_result_goes_only_where_its_item_still_sends(then, still):
    user, project, held = phone()
    first = f"{datetime.now(timezone.utc) + timedelta(days=2):%Y-%m-%dT08:00}"
    item = timed_actions.save(user["id"], project, {"title": "t", "question": QUESTIONS[0], "first_local": first,
                                                    "repeat_rule": "FREQ=DAILY", "time_zone": "UTC"}, None, None,
                              timed_actions.places_for(user["id"], ["whatsapp"]))
    run = timed_actions.run_now(item["id"], user["id"])
    if then == "paused":
        timed_actions.pause(item["id"], user["id"])
    target = "another" if then == "elsewhere" else held["id"]
    assert timed_actions.still_goes_to("none" if then == "gone" else run["id"], "whatsapp", target) is still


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


@pytest.mark.parametrize("channel,may", [("page", True), ("timed", True), ("whatsapp", False)])
def test_what_came_over_whatsapp_teaches_nothing(channel, may):
    async def go():
        turn_facts.set(turn_facts.Facts(channel=channel))
        return turn_facts.may_teach()
    assert asyncio.run(go()) is may


@pytest.mark.parametrize("channel,held", [("page", ["record_correction", "record_route_correction"]), ("whatsapp", [])])
def test_the_learning_loop_is_handed_only_what_may_teach(monkeypatch, channel, held):
    class Block:
        def dispatch(self, given):
            handed.append(given["operation"])
            return {"status": "kept"}
    handed = []
    monkeypatch.setattr(ml_loop, "_shared_block", Block())
    ctx = contextvars.copy_context()
    ctx.run(turn_facts.set, turn_facts.Facts(channel=channel))
    ctx.run(learning_engine._forward_correction, {"project_id": "p"}, {}, "beam", 2.0, 3.0)
    ctx.run(learning_engine._forward_route_correction, "p", "routing_decisions",
            {"corrected": True, "text": QUESTIONS[0], "action": "find"}, "user")
    assert handed == held


@pytest.mark.parametrize("channels,mark", [
    ([], ""), ([turn_facts.PAGE], ""), ([turn_facts.TIMED, turn_facts.PAGE], ""), ([turn_facts.WHATSAPP], "whatsapp"),
    ([turn_facts.WHATSAPP, turn_facts.PAGE], "whatsapp"), ([turn_facts.PAGE, turn_facts.WHATSAPP], "whatsapp")])
def test_a_chat_remembers_that_a_question_came_over_whatsapp(channels, mark):
    """agent_memory.append_message, agent_memory.taught_nothing"""
    user = wa.person()
    chat, other = (agent_memory.new_workspace_chat_id(wa.project_of(user)) for _ in range(2))
    for held in (chat, other):
        agent_memory.get_or_create_conversation(held, "project-assistant", owner_id=user["id"])
    agent_memory.append_message(other, "user", QUESTIONS[0])

    def asked(channel):
        turn_facts.set(turn_facts.Facts(channel=channel))
        agent_memory.append_message(chat, "user", QUESTIONS[1])
        agent_memory.append_message(chat, "assistant", "It is 42 days.", turn_end={"complete": True, "ended": None})
    for channel in channels:
        contextvars.copy_context().run(asked, channel)
    assert agent_memory.taught_nothing(chat) == mark and agent_memory.taught_nothing(other) == ""
    assert agent_memory.taught_nothing(None) == ""


@pytest.mark.parametrize("name,words", [("Pile report.pdf", "The pile is 18.5 m long."), ("مواصفات.pdf", "الطول ١٨ م.")])
def test_an_answers_document_and_its_sources_are_the_pages_own(name, words):
    from docx import Document

    cited = [{"document": name, "section": "p. 4", "marker": 1}]
    assert [name in line for line in exports.cited_lines(cited)] == [True] and exports.cited_lines(None) == []
    data, file = exports.answer_as_word("Synthetic", f"# Lengths\n\n{words}", cited, "c-1")
    held = "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)
    assert file == "Lengths.docx" and words in held and name in held


@pytest.mark.parametrize("words", QUESTIONS)
def test_a_purged_project_leaves_no_words_and_keeps_the_persons_phone(web, words):
    user, project, held = phone()
    other = wa.project_of(user, "Another")
    chats = {p: f"ws-{p}-1700000000000" for p in (project, other)}
    rows = {p: arrived(held, words, store.HELD, project_id=p, conversation_id=c) for p, c in chats.items()}
    wa.place(held["id"], project, chats[project])
    agent_memory.init_db()
    with SessionLocal() as s:
        project_purge.delete_project_rows(s, project, [chats[project]])
        s.commit()
    left = {p: store.inbound(WhatsAppInbound.message_id == r["message_id"])[0] for p, r in rows.items()}
    assert [(left[p]["state"], store.unseal(left[p]["body_enc"])) for p in (project, other)] == [
        (store.DONE, ""), (store.HELD, words)]
    now = store.link(held["id"])
    assert (now["state"], now["project_id"], now["conversation_id"]) == (store.ACTIVE, None, None)
    assert store.allowed_projects() & {project, other} == {other}
