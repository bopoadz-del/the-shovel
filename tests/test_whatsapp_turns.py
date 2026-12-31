"""WhatsApp from end to end, the longer ways through: whole turns, several users,
several processes. The shorter ones are in test_whatsapp.py."""
from __future__ import annotations

import asyncio
import io
import json
import os
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agents.driver import llm
from app.core import agent_memory, confirm, deliveries, privileges, timed_actions, turn_facts, users
from app.core.db import get_engine
from app.core.models import Confirmation, WhatsAppInbound
from app.core.whatsapp import client as meta_client, render, service, store
from tests import whatsapp_support as wa
from tests.whatsapp_turns import (ARABIC, LONG, NOW, QUESTIONS, WIDE, _head, _item, _rows, _run_due, _to_deliver,  # noqa: F401 -- meta, model and web are fixtures
                                  _wholes, meta, model, web)


# -- the webhook -----------------------------------------------------------------

@pytest.mark.parametrize("question", QUESTIONS)
def test_the_same_message_three_times_is_one_question_and_one_answer(web, meta, model, question):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    message = wa.message(sender, text=question)
    for _ in range(3):
        assert wa.post(web, message).json() == {"status": "ok"}
        wa.work()
    assert model.asked() == [question]
    (whole,) = _wholes(user)
    kept = agent_memory.get_messages(whole["conversation_id"])
    assert [m["role"] for m in kept] == ["user", "assistant"] and kept[0]["content"] == question
    said = [wa.words(m) for m in meta.to(sender)]
    assert [f"Answer for {user['id']}." in s for s in said] == [False, True, False] and "Synthetic" in said[-1]
    (row,) = [r for r in _rows(WhatsAppInbound) if r["message_id"] == message["id"]]
    assert (row["state"], row["body_enc"], row["said_id"]) == ("done", None, kept[0]["id"])


# -- connecting --------------------------------------------------------------------

@pytest.mark.parametrize("times", [1, 2])
def test_signing_out_of_the_page_leaves_the_phone_connected(web, model, times):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    for _ in range(times):
        assert web.post("/v1/users/logout", headers=_head(users.get_user_by_id(user["id"]))).status_code == 200
    wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    wa.work()
    assert store.link_of(user["id"])["state"] == "active" and model.asked() == [QUESTIONS[0]]


# -- a question ----------------------------------------------------------------------------

@pytest.mark.parametrize("order", [1, -1])
def test_two_users_at_once_stay_apart(web, meta, model, order):
    people = [wa.person() for _ in range(2)]
    places = [wa.project_of(u, f"Synthetic {n}") for n, u in enumerate(people)]
    phones = [wa.connected(u, p) for u, p in zip(people, places)]
    for phone, question in list(zip(phones, QUESTIONS))[::order]:
        wa.post(web, wa.message(phone, text=question))
    wa.work()
    assert sorted(model.asked()) == sorted(QUESTIONS) and privileges.caller_user() is None
    for n, (user, phone) in enumerate(zip(people, phones)):
        said = " ".join(wa.words(m) for m in meta.to(phone))
        other = people[1 - n]["id"]
        assert f"Answer for {user['id']}." in said and other not in said and f"Project: Synthetic {n}" in said
        (whole,) = _wholes(user)
        assert agent_memory.get_messages(whole["conversation_id"])[0]["content"] == QUESTIONS[n]


@pytest.mark.parametrize("answer", [
    "## Cover\n\nThe cover shall be **75 mm** and the class C40/50.",
    "| Item | Qty | Rate |\n|---|---|---|\n| Raft | 945 m³ | 412.50 |\n| Blinding | 60 m³ | 310.00 |",
    "Volume = 30 × 20 × 1.5 = 900 m³. With 5% waste it is 945 m³."])
def test_the_whole_chain_through_the_webhook_and_the_running_loop(monkeypatch, meta, model, answer):
    from app.main import app

    monkeypatch.setattr(service, "LOOK_S", 0.2)
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://shovel.example")
    user = wa.person()
    project = wa.project_of(user)
    sender = wa.connected(user, project)
    model.replies = [{"content": answer}]
    with TestClient(app) as web:  # its start starts the loop
        wa.post(web, wa.message(sender, text=QUESTIONS[0]))
        until = time.monotonic() + 40
        while time.monotonic() < until and len(meta.to(sender)) < 3:
            time.sleep(0.1)
        (whole,) = _wholes(user)
        shown = web.get(f"/v1/agents/conversations/{whole['conversation_id']}/messages", headers=_head(user))
    kept = agent_memory.get_message(whole["conversation_id"], whole["message_id"])
    said = [wa.words(m) for m in meta.to(sender)]
    figures = re.findall(r"\d[\d.,/]*", kept["content"])
    assert len(said) == 3 and figures and sorted(re.findall(r"\d[\d.,/]*", said[1])) == sorted(figures) or "|" in answer
    assert set(figures) == set(re.findall(r"\d[\d.,/]*", said[1]))
    link = f"/projects/{project}?chat={whole['conversation_id']}"
    assert said[2].endswith(link) and (shown.status_code, answer.split()[-1] in kept["content"]) == (200, True)


@pytest.mark.parametrize("facts,safe", [("project_corpus", True), ("general_knowledge", True)])
def test_a_turn_from_a_phone_says_so_and_never_teaches(web, model, meta, facts, safe):
    seen = []
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))

    async def look():
        seen.append(turn_facts.current())
    model.hold = look
    wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    wa.work()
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


@pytest.mark.parametrize("count", [2, 11])
def test_without_a_project_the_phone_is_asked_which_one_and_the_question_waits(web, meta, model, count):
    user = wa.person()
    names = [f"Synthetic number {n} with a longer name" for n in range(count)]
    made = [wa.project_of(user, n) for n in names]
    wa.project_of(user, "Not allowed", allowed=False)
    sender = wa.connected(user)
    wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    wa.work(looks=2)
    (asked,) = meta.to(sender)
    rows = asked["interactive"]["action"]["sections"][0]["rows"]
    assert len(rows) == min(count, 10) and model.sent == [] and "Not allowed" not in json.dumps(rows)
    assert ("10 of your 11" in wa.words(asked)) is (count > 10)
    pick = rows[1]["id"].partition(":")[2]
    assert pick in made
    other = wa.project_of(wa.person(), "Another user's")
    wa.post(web, wa.message(sender, button=f"project:{other}"))
    wa.work()
    assert model.sent == [] and store.link_of(user["id"])["project_id"] is None
    wa.post(web, wa.message(sender, button=f"project:{pick}"))
    wa.work()
    assert model.asked() == [QUESTIONS[0]] and _wholes(user)[0]["project_id"] == pick


@pytest.mark.parametrize("late", [1, 3])
def test_what_is_sent_while_a_question_runs_is_the_next_question_in_order(web, meta, model, late):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    more = [f"And number {n}?" for n in range(late)]

    async def another():
        if model.hold:
            model.hold = None
            for words in more:
                await asyncio.to_thread(service.take_in, wa.payload([wa.message(sender, text=words)]))
            await asyncio.sleep(0.3)
    model.hold = another
    wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    wa.work()
    assert model.asked() == [QUESTIONS[0], *more]
    assert len({w["conversation_id"] for w in _wholes(user)}) == 1 and len(_wholes(user)) == late + 1
    assert len([m for m in model.sent[-1] if m["role"] == "user"]) == late + 1  # the chat so far goes with it


@pytest.mark.parametrize("cap", ["2", "9"])
def test_the_platforms_daily_limit_is_asked_first(monkeypatch, web, meta, model, cap):
    from app.core import usage_tracker

    monkeypatch.setenv("USAGE_DAILY_CAP_USD", cap)
    user = wa.person()
    monkeypatch.setattr(usage_tracker, "is_over_cap", lambda who, most: (who, most) == (user["id"], 2.0))
    sender = wa.connected(user, wa.project_of(user))
    wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    wa.work()
    assert len(model.sent) == (0 if cap == "2" else 1)
    assert ("limit" in wa.words(meta.to(sender)[0])) is (cap == "2")


# -- Stop, and a process that dies -------------------------------------------------------

@pytest.mark.parametrize("stale", [False, True])
def test_stop_stops_the_turn_it_names_and_no_other(web, meta, model, stale):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    old = None
    if stale:
        wa.post(web, wa.message(sender, text="An earlier question?"))
        wa.work()
        old = wa.buttons(meta.to(sender)[0])["Stop"]

    async def press():
        starts = [m for m in meta.to(sender) if "Stop" in wa.buttons(m)]
        button = old or wa.buttons(starts[-1])["Stop"]
        await asyncio.to_thread(service.take_in, wa.payload([wa.message(sender, button=button)]))
        await asyncio.sleep(1.5)
    model.hold = press
    wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    wa.work()
    said = [wa.words(m) for m in meta.to(sender)]
    if stale:
        assert "That answer is already over." in said and len(_wholes(user)) == 2
        assert sum(f"Answer for {user['id']}." in s for s in said) == 2
    else:
        assert not any(f"Answer for {user['id']}." in s for s in said)
        assert any("stopped" in s.lower() for s in said)


@pytest.mark.parametrize("stored", ["answer", "question", "nothing"])
@pytest.mark.parametrize("question", QUESTIONS)
def test_after_a_process_died_the_chat_is_read_before_anything_is_paid_again(web, meta, model, stored, question):
    user = wa.person()
    project = wa.project_of(user)
    sender = wa.connected(user, project)
    message = wa.message(sender, text=question)
    wa.post(web, message)
    chat = agent_memory.new_workspace_chat_id(project)
    held = store.link_of(user["id"])
    wa.place(held["id"], project, chat)
    store.move(message["id"], store.NEW, state=store.RUNNING, conversation_id=chat)
    agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=user["id"])
    if stored != "nothing":
        agent_memory.append_message(chat, "user", question)
    if stored == "answer":
        agent_memory.append_message(chat, "assistant", "It is 42 days.")
    wa.work(looks=2)
    said = meta.to(sender)
    assert model.sent == []
    if stored == "answer":
        assert "It is 42 days." in wa.words(said[0]) and len(_wholes(user)) == 1
        return
    (again,) = said
    assert "Ask again" in wa.buttons(again)
    for _ in range(2):  # pressed twice
        wa.post(web, wa.message(sender, button=wa.buttons(again)["Ask again"]))
    wa.work()
    assert model.asked() == [question] and len(_wholes(user)) == 1
    assert "already asked again" in " ".join(wa.words(m) for m in meta.to(sender))


@pytest.mark.parametrize("silent,taken", [(timedelta(minutes=1), False), (timedelta(minutes=4), True)])
def test_one_process_answers_one_user_until_it_goes_silent(web, model, silent, taken):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    now = datetime.now(timezone.utc)
    held = store.link_of(user["id"])
    assert store.take_lease(held["id"], "another process", now)
    wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    wa.work(lambda: now + silent)
    assert len(model.sent) == (1 if taken else 0)


# -- what goes out ----------------------------------------------------------------------------

@pytest.mark.parametrize("answer,in_file", [(LONG, True), (WIDE, False), (ARABIC, False)])
def test_every_figure_of_the_answer_reaches_the_phone_and_none_is_new(meta, answer, in_file):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    _to_deliver(user, store.link_of(user["id"])["project_id"], answer)
    wa.work()
    *body, foot = [wa.words(m) for m in meta.to(sender)]
    assert all(len(b) <= meta_client.MAX_TEXT for b in body) and "Synthetic" in foot
    figures = r"[\d٠-٩]+(?:[.,][\d٠-٩]+)*%?"
    if in_file:
        from docx import Document

        assert len(body) == 2 and body[1].endswith(".docx") and len(meta.files) == 1
        held = meta.files[0]
        made = Document(io.BytesIO(held[held.index(b"PK\x03\x04"):]))
        text = "\n".join(p.text for p in made.paragraphs)
        assert set(re.findall(figures, answer)) <= set(re.findall(figures, text)) | set(re.findall(r"(?m)^(\d+)\.", answer))
        assert set(re.findall(figures, body[0])) <= set(re.findall(figures, answer))
    else:
        text = "\n".join(re.sub(r"^\(\d/\d\) ", "", b) for b in body)
        assert 1 < len(body) <= render.MOST or len(answer) < render.SIZE
        assert sorted(re.findall(figures, text)) == sorted(re.findall(figures, answer))
        assert "Rate" not in answer or "Break out slab 7; Unit m²; Qty 91; Rate 7.75; Amount 7001" in text


@pytest.mark.parametrize("states,ends", [
    (["sent", "delivered", "read"], "read"), (["read", "delivered", "sent"], "read"),
    (["delivered", "failed"], "delivered"), (["sent", "failed"], "failed"), (["failed", "delivered"], "delivered")])
def test_a_lost_reply_is_settled_by_metas_reports_in_any_order(web, meta, states, ends):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    meta.reply = lambda _m: "lost"
    _to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.")
    wa.work(looks=3)
    marks = wa.marks(meta, sender)
    assert len(marks) == 2 and _wholes(user)[0]["state"] == "writing"  # nothing went twice
    for state in [s for s in states for _ in range(2)]:
        wa.post(web, statuses=[wa.report(m, state) for m in marks])
    (whole,) = _wholes(user)
    assert whole["state"] == ends and whole["counts"] == {ends: 2}
    assert web.get(f"/v1/deliveries?conversation_id={whole['conversation_id']}",
                   headers=_head(user)).json()["deliveries"][0]["state"] == ends


@pytest.mark.parametrize("missing", [1, 2])
def test_with_no_report_it_is_not_known_and_only_a_press_sends_it_again(web, meta, missing):
    user, stranger = wa.person(), wa.person()
    sender = wa.connected(user, wa.project_of(user))
    _to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.")
    wa.work()
    first = wa.marks(meta, sender)
    wa.post(web, statuses=[wa.report(m, "delivered") for m in first[missing:]])
    now = datetime.now(timezone.utc)
    wa.work(lambda: now + timedelta(minutes=9))
    assert _wholes(user)[0]["state"] == "writing"
    wa.work(lambda: now + timedelta(minutes=11), looks=2)
    (whole,) = _wholes(user)
    assert whole["state"] == "unknown" and len(meta.to(sender)) == 2
    at = f"/v1/deliveries/{whole['id']}"
    shown = web.get(at, headers=_head(user)).json()
    assert shown["again"] and shown["reason"] == "It is not known whether this arrived."
    assert web.get(at, headers=_head(stranger)).status_code == web.post(at + "/again", headers=_head(stranger)).status_code == 404
    service._locks.clear()
    assert web.post(at + "/again", headers=_head(user)).status_code == 200
    assert web.post(at + "/again", headers=_head(user)).status_code == 409
    second = wa.marks(meta, sender)[2:]
    assert [m.split(":")[0] for m in second] == [m.split(":")[0] for m in first[:missing]]
    assert {m.split(":")[1] for m in second} == {"2"}
    wa.post(web, statuses=[wa.report(m, "failed") for m in first[:missing]])  # about the first try: late, and over
    assert _wholes(user)[0]["state"] == "writing"
    wa.post(web, statuses=[wa.report(m, "read") for m in second])
    assert _wholes(user)[0]["state"] == ("read" if missing == 2 else "delivered")


@pytest.mark.parametrize("code,words", [(190, "sign-in"), (131042, "payment method"), (131047, "24 hours"), (5, "did not take")])
def test_a_refusal_is_told_and_the_answer_stays_on_the_page(web, meta, code, words):
    user, admin = wa.person(), wa.person("admin")
    wa.connected(user, wa.project_of(user))
    meta.reply = lambda _m: wa.refusal(code)
    row = _to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.")
    wa.work(looks=2)
    (whole,) = _wholes(user)
    assert whole["state"] == "failed" and words in deliveries.reason(whole)
    assert agent_memory.get_message(row["conversation_id"], row["message_id"])["content"] == "It is 42 days."
    trouble = web.get("/v1/whatsapp", headers=_head(admin)).json()["trouble"]
    assert (trouble is None) if code == 131047 else words in trouble["reason"]
    assert "trouble" not in web.get("/v1/whatsapp", headers=_head(user)).json()


# -- a card on the phone -------------------------------------------------------------------------

@pytest.mark.parametrize("which", ["yes", "no"])
def test_another_users_phone_cannot_press_a_card(web, meta, which):
    user, other = wa.person(), wa.person()
    project = wa.project_of(user)
    sender = wa.connected(other, wa.project_of(other))
    card = confirm.propose("timed_action", user["id"], project, "c", {"project_id": project}, {"title": "t"})
    wa.post(web, wa.message(sender, button=f"card:{which}:{card['id']}:{card['version']}"))
    wa.work()
    assert _rows(Confirmation, Confirmation.id == card["id"])[0]["state"] == "waiting"


# -- the Scheduler's results ----------------------------------------------------------------------

@pytest.mark.parametrize("rule", ["FREQ=DAILY", ""])
def test_only_the_item_with_the_phone_chosen_is_sent(web, meta, rule):
    user = wa.person()
    project = wa.project_of(user)
    sender = wa.connected(user, project)
    chosen, _other = _item(user, project, ["whatsapp"], repeat_rule=rule), _item(user, project)
    assert [p["shown"] for p in chosen["deliver_to"]] == ["WhatsApp, the phone ending 1234"]
    _run_due(), _run_due()
    (whole,) = _wholes(user)
    (run,) = timed_actions.runs(chosen["id"], user["id"])
    assert run["state"] == "done" and whole["message_id"] == run["message_id"] and whole["key"].startswith(run["id"])
    wa.work()
    assert len(meta.to(sender)) == 2 and not wa.buttons(meta.to(sender)[1])
    wa.post(web, statuses=[wa.report(m, "delivered") for m in wa.marks(meta, sender)])
    (run,) = web.get(f"/v1/timed-actions/{chosen['id']}/runs", headers=_head(user)).json()["runs"]
    assert [d["state"] for d in run["deliveries"]] == ["delivered"]


@pytest.mark.parametrize("change", ["allowance", "removed", "stopped", "place", "phone"])
def test_a_result_no_longer_wanted_there_is_not_sent(meta, change):
    user = wa.person()
    project = wa.project_of(user)
    sender = wa.connected(user, project)
    item = _item(user, project, ["whatsapp"])
    _run_due()
    if change == "allowance":
        store.allow_project(project, user["id"], False)
    elif change == "removed":
        timed_actions.remove(item["id"], user["id"])
    elif change == "stopped":
        timed_actions.stop(item["id"], user["id"])
    elif change == "place":
        _item_fields = {k: item[k] for k in ("title", "question", "first_local", "repeat_rule", "time_zone")}
        timed_actions.save(user["id"], project, _item_fields, item["id"], NOW, [])
    else:
        store.unlink(user["id"])
    wa.work()
    assert meta.to(sender) == [] and [w["state"] for w in _wholes(user)] == ["failed"]


# -- what a review found -------------------------------------------------------------------------------

@pytest.mark.parametrize("same", [True, False])
def test_a_project_chosen_on_the_page_releases_what_waited_in_order(web, meta, model, same):
    user = wa.person()
    project, other = wa.project_of(user), wa.project_of(user, "Another")
    sender = wa.connected(user, project if same else None)
    if same:
        store.allow_project(project, user["id"], False)
    for words in QUESTIONS:
        wa.post(web, wa.message(sender, text=words))
        wa.work()
    assert model.sent == [] and len(meta.to(sender)) == 2
    store.allow_project(project, user["id"], True)
    chosen = project if same else other
    assert web.patch("/v1/whatsapp", json={"project_id": chosen}, headers=_head(user)).json()["project_id"] == chosen
    wa.work()
    assert model.asked() == QUESTIONS and {w["project_id"] for w in _wholes(user)} == {chosen}


@pytest.mark.parametrize("failures", [1, 3])
def test_a_database_that_stumbles_does_not_cost_the_running_answer(monkeypatch, web, meta, model, failures):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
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
    wa.work()
    assert not left and len(model.sent) == 1 and len(_wholes(user)) == 1


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("when", ["the first word is out", "the turn has just ended"])
def test_what_comes_at_the_very_end_of_an_answer_is_asked_next_once(monkeypatch, web, meta, model, when, count):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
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
    wa.work()
    assert model.asked() == [QUESTIONS[0], *more]
    assert len(_wholes(user)) == count + 1 and len({w["conversation_id"] for w in _wholes(user)}) == 1


@pytest.mark.parametrize("question", QUESTIONS)
def test_a_chat_deleted_while_its_question_runs_is_told_to_the_phone(web, meta, model, question):
    from app.core import agent_memory

    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    chat = store.link_of(user["id"])["conversation_id"]

    async def deleted():
        agent_memory.delete_conversation(chat)
    model.hold = deleted
    wa.post(web, wa.message(sender, text=question))
    wa.work(looks=2)
    (_start, end) = [wa.words(m) for m in meta.to(sender)]
    assert "was cleared or deleted" in end and _wholes(user) == []


@pytest.mark.parametrize("phone_first", [True, False])
def test_what_was_asked_by_phone_teaches_nothing_later_on_the_page(web, meta, model, monkeypatch, phone_first):
    from app.agents.driver import trace_record
    from app.core import agent_memory

    kept, build = [], trace_record.build
    monkeypatch.setattr(trace_record, "build", lambda **given: kept.append(build(**given)) or kept[-1])
    user = wa.person()
    project = wa.project_of(user)
    sender = wa.connected(user, project)
    chat = store.link_of(user["id"])["conversation_id"]
    if phone_first:
        wa.post(web, wa.message(sender, text=QUESTIONS[0]))
        wa.work()
    history = [{"role": m["role"], "content": m["content"]} for m in agent_memory.get_messages(chat, None)]
    got = web.post("/v1/chat/stream", headers={**_head(user), "X-Fork-Driver": "sheet"}, json={
        "message": QUESTIONS[1], "project_id": project, "conversation_id": chat, "history": history})
    assert got.status_code == 200
    assert kept[-1]["question"] == QUESTIONS[1] and kept[-1].get("channel") == ("whatsapp" if phone_first else None)
    assert ("channel" in trace_record.gate_failures(kept[-1])) is phone_first


@pytest.mark.timeout(150)
@pytest.mark.parametrize("each", [1, 2])
def test_two_server_processes_on_one_database_do_everything_once(meta, tmp_path, each):
    people = [wa.person() for _ in range(2)]
    phones = [wa.connected(u, wa.project_of(u, f"Synthetic {n}")) for n, u in enumerate(people)]
    questions = {phone: [f"Question {n} of phone {p}?" for n in range(each)] for p, phone in enumerate(phones)}
    log = tmp_path / "asked.jsonl"
    log.touch()
    env = {**os.environ, "DATABASE_URL": get_engine().url.render_as_string(hide_password=False)}
    ports = []
    for _ in range(2):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            ports.append(free.getsockname()[1])
    running = []
    servers = [httpx.Client(base_url=f"http://127.0.0.1:{p}", trust_env=False, timeout=30) for p in ports]

    def until(there, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if there():
                return True
            time.sleep(0.2)
        return False

    def up(server):
        try:
            return server.get("/livez").status_code == 200
        except httpx.TransportError:
            return False
    try:
        for port, server in zip(ports, servers):  # one after the other: the first makes a new SQLite file's tables
            running.append(subprocess.Popen([sys.executable, "-m", "tests.whatsapp_process", str(port), meta.url, str(log)],
                                            env=env, cwd=Path(__file__).parents[1]))
            assert until(lambda: up(server), 50)
        messages = [wa.message(phone, text=questions[phone][n]) for n in range(each) for phone in phones]
        messages.append(wa.message(stranger := f"P.{os.urandom(4).hex()}", text="hello"))
        for message in messages:
            for server in servers:  # Meta may send one message twice, to either
                assert wa.post(server, message).status_code == 200
        assert until(lambda: meta.to(stranger) and all(
            sum("Project: Synthetic" in wa.words(m) for m in meta.to(p)) >= each for p in phones), 40)
        time.sleep(2)  # one more look of both
    finally:
        for server in servers:
            server.close()
        for process in running:
            process.terminate()
            process.wait(20)
    asked = [json.loads(line)[1:] for line in log.read_text(encoding="utf-8").splitlines()]
    assert sorted(asked) == sorted([u["id"], q] for u, p in zip(people, phones) for q in questions[p])
    assert len(meta.to(stranger)) == 1
    for n, (user, phone) in enumerate(zip(people, phones)):
        said = "\n".join(wa.words(m) for m in meta.to(phone))
        assert [said.count(f"Answer for {user['id']}: {q}") for q in questions[phone]] == [1] * each
        assert people[1 - n]["id"] not in said and said.count(f"Project: Synthetic {n}") == each
        assert [w["state"] for w in _wholes(user)] == ["writing"] * each
