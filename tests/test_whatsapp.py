"""WhatsApp from end to end: what comes in through the webhook, the turn it
starts, and what goes out. Meta is a server on this machine
(tests/whatsapp_support.py) and the model is scripted; the webhook, the loop,
the turn, its checks and its store are the real ones."""
from __future__ import annotations

import asyncio
import contextvars
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException

from app.agents.driver import trace_record
from app.core import (agent_memory, cleanup, confirm, deliveries, features, project_identity, projects,
                      timed_actions, turn_facts, users)
from app.core.models import Delivery, Project, WhatsAppInbound, WhatsAppLink, WhatsAppStranger
from app.core.whatsapp import render, service, store
from tests import whatsapp_support as wa
from tests._fixture_values import PASSWORD
from tests.whatsapp_turns import (NOW, QUESTIONS, WIDE, _card, _died, _head, _item, _rows, _run_due, _set, _show,  # noqa: F401 -- meta, model and web are fixtures
                                  _to_deliver, _wholes, meta, model, web)


# -- connecting --------------------------------------------------------------------

@pytest.mark.parametrize("what", ["used", "expired", "guessed", "not me"])
def test_a_code_that_does_not_work_gets_the_fixed_reply_and_connects_nobody(web, meta, what):
    user, sender = wa.person(), f"P.{os.urandom(4).hex()}"
    code = store.new_code(user["id"], users.password_fingerprint(user), "UTC")
    if what == "used":
        wa.post(web, wa.message("P.first", text=code))
    elif what == "expired":
        _set(WhatsAppLink, WhatsAppLink.user_id == user["id"], code_expires_at="2020-01-01T00:00:00Z")
    elif what == "guessed":
        code = "ABCDE-FGHJK"
    wa.post(web, wa.message(sender, text=code))
    wa.work()
    if what == "not me":
        (asked,) = meta.to(sender)
        wa.post(web, wa.message(sender, button=wa.buttons(asked)["Not me"]))
        wa.work()
        assert store.link_of(user["id"]) is None
    assert wa.words(meta.to(sender)[-1]) == service._fixed_reply() and not store.connect(user["id"])
    assert all(r["wa_user_id"] != sender for r in _rows(WhatsAppLink))


@pytest.mark.parametrize("what", ["number", "moved", "password"])
def test_a_changed_number_or_password_suspends_the_phone(web, meta, model, what):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    if what == "password":
        users.set_password(user["id"], "another-" + PASSWORD)
        user = users.get_user_by_id(user["id"])
        wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    elif what == "number":
        wa.post(web, wa.message(sender, text=QUESTIONS[0], phone="971509999999"))
    else:
        wa.post(web, wa.message(sender, type="system", system={"type": "user_changed_user_id"}))
    wa.work(looks=2)
    assert store.link_of(user["id"])["state"] == "suspended" and model.sent == []
    assert deliveries.places(user["id"]) == []
    assert web.get("/v1/whatsapp", headers=_head(user)).json()["state"] == "suspended"
    assert [wa.words(m) for m in meta.to(sender)] == ([] if what == "moved" else [service._fixed_reply()])


# -- unknown senders ------------------------------------------------------------------

@pytest.mark.parametrize("words", ["ten times a secret word", "سؤال من شخص غريب"])
def test_an_unknown_sender_gets_one_reply_that_day_and_nothing_of_theirs_is_kept(web, meta, model, caplog, words):
    sender = f"P.{os.urandom(4).hex()}"
    now = datetime(2026, 3, 2, 6, tzinfo=timezone.utc)
    messages = [wa.message(sender, text=f"{words} {n}") for n in range(10)]
    everything = [m for m in messages for _ in range(3)]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda m: service.take_in(wa.payload([m]), now), everything))
    wa.work(lambda: now)
    service.take_in(wa.payload(messages), now)  # after a restart, again
    wa.work(lambda: now)
    assert [wa.words(m) for m in meta.to(sender)] == [service._fixed_reply()] and model.sent == []
    kept = json.dumps([_rows(t) for t in (WhatsAppInbound, WhatsAppStranger, Delivery)], default=str, ensure_ascii=False)
    assert words not in kept and words not in caplog.text and sender not in kept and sender not in caplog.text
    assert "971500001234" not in kept and all(r["reply_to_enc"] is None for r in _rows(WhatsAppInbound))
    service.take_in(wa.payload([wa.message(sender, text="tomorrow")]), now + timedelta(days=1))
    wa.work(lambda: now + timedelta(days=1))
    assert len(meta.to(sender)) == 2


@pytest.mark.parametrize("most", [2, 5])
def test_many_unknown_senders_stop_at_the_total_of_the_day(monkeypatch, web, meta, most):
    monkeypatch.setenv("WHATSAPP_UNKNOWN_REPLIES_PER_DAY", str(most))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda n: wa.post(web, wa.message(f"P.many{n}", text="hello")), range(most + 4)))
    wa.work()
    assert len(meta.sent) == most == len(_rows(WhatsAppStranger))


@pytest.mark.parametrize("silent,state", [(timedelta(minutes=1), "running"), (timedelta(minutes=5), "done")])
def test_a_process_that_died_over_the_fixed_reply_sends_no_second_one(web, meta, silent, state):
    message = wa.message("P.died", text="hello")
    wa.post(web, message)
    store.move(message["id"], store.NEW, state=store.RUNNING)
    wa.work(lambda: datetime.now(timezone.utc) + silent)
    (row,) = _rows(WhatsAppInbound)
    assert row["state"] == state and meta.sent == [] and (row["reply_to_enc"] is None) is (state == "done")


# -- a question ----------------------------------------------------------------------------

@pytest.mark.parametrize("channel,fails", [("whatsapp", True), ("", False)])
def test_the_training_gate_knows_the_channel(channel, fails):
    failed = trace_record.gate_failures({"channel": channel} if channel else {})
    assert failed == ["verified", "path_right", "figures_from_tools", "question_set"] + ["channel"] * fails


@pytest.mark.parametrize("change", ["allowance", "access"])
def test_a_project_no_longer_open_is_not_asked_in(web, meta, model, change):
    user = wa.person()
    project = wa.project_of(user)
    sender = wa.connected(user, project)
    if change == "allowance":
        store.allow_project(project, user["id"], False)
    else:
        _set(Project, Project.id == project, user_id=wa.person()["id"])
    wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    wa.work(looks=2)
    assert model.sent == [] and [wa.words(m) for m in meta.to(sender)][0].startswith("None of your projects")


@pytest.mark.parametrize("words", [["a voice note"], ["one", "two"]])
def test_what_is_not_text_is_answered_in_words_and_starts_nothing(web, meta, model, words):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    for _ in words:
        wa.post(web, wa.message(sender, type="audio", audio={"id": "1"}))
    wa.work()
    assert [wa.words(m) for m in meta.to(sender)] == ["I can read text here, nothing else yet."] * len(words)
    assert model.sent == []


# -- what goes out ----------------------------------------------------------------------------

@pytest.mark.parametrize("name,file", [("Harbour HTQ Works", "HTQ_BOQ_rev3.xlsx"), ("Desert XKV Depot", "XKV-Spec-02.pdf")])
def test_a_projects_own_names_reach_the_phone_as_they_reach_the_page(web, meta, name, file, tmp_path):
    user = wa.person()
    project = wa.project_of(user, name)
    path = tmp_path / file
    path.write_text("Concrete is C40.")
    doc = projects.add_document(project, file, stored_as=file, file_path=str(path))["id"]
    project_identity.refresh(project)
    sender = wa.connected(user, project)
    cited = [{"marker": 1, "document": file, "section": "p. 4", "doc_id": doc}]
    row = _to_deliver(user, project, f"By {file} the concrete is C40 [1].", cited)
    wa.work()
    rule = project_identity.for_project(project)
    body, foot = [wa.words(m) for m in meta.to(sender)]
    assert body == rule.text(f"By {file} the concrete is C40 [1].") and file not in body
    assert file not in foot and rule.deep(cited)[0]["document"] in foot and "p. 4" in foot
    assert file in agent_memory.get_message(row["conversation_id"], row["message_id"])["content"]


@pytest.mark.parametrize("late", ["delivered", "failed"])
def test_a_report_after_the_ten_minutes_still_counts(web, meta, late):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    _to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.")
    wa.work()
    deliveries.clean_up(datetime.now(timezone.utc) + timedelta(minutes=11))
    assert _wholes(user)[0]["state"] == "unknown"
    wa.post(web, statuses=[wa.report(m, late, code=131042) for m in wa.marks(meta, sender)])
    (whole,) = _wholes(user)
    assert whole["state"] == late and (deliveries.reason(whole) or "").endswith("payment method.") is (late == "failed")


@pytest.mark.parametrize("done", [1, 2])
def test_a_sender_killed_between_two_parts_sends_the_rest_and_nothing_twice(monkeypatch, meta, done):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    _to_deliver(user, store.link_of(user["id"])["project_id"], WIDE + "\n\n" + "It is 42 days. " * 200)
    real, went = service._go, []

    async def dies(row, message, to):
        if len(went) == done:
            raise SystemExit  # the process is gone
        went.append(row["key"])
        return await real(row, message, to)
    monkeypatch.setattr(service, "_go", dies)
    with pytest.raises(SystemExit):
        wa.work()
    monkeypatch.setattr(service, "_go", real)
    service._serving.clear(), service._sending.clear(), service._locks.clear()
    (whole,) = _wholes(user)
    parts = deliveries.parts(whole)
    assert len(meta.to(sender)) == done and [p["state"] for p in parts[:done + 1]] == ["writing"] * (done + 1)
    wa.work()
    assert len(meta.to(sender)) == done  # it may still be alive
    wa.work(lambda: datetime.now(timezone.utc) + timedelta(minutes=4))
    marks = [m.split(":")[0] for m in wa.marks(meta, sender)]
    # The part it died over is left to Meta's report; the rest goes, once.
    assert marks == [p["id"] for n, p in enumerate(parts) if n != done]


@pytest.mark.parametrize("processes", [2, 4])
def test_two_processes_send_one_answer_once(meta, processes):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    row = _to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.")

    async def all_at_once():
        await asyncio.gather(*(service.deliver(dict(row)) for _ in range(processes)))
    asyncio.run(all_at_once())
    assert len(meta.to(sender)) == 2
    with ThreadPoolExecutor(processes) as pool:
        waiting = deliveries.add(deliveries.row_of("k", "whatsapp", user["id"], project_id=None, conversation_id=None,
                                                   message_id=None, target="t"))
        assert sum(pool.map(lambda _n: deliveries.take(dict(waiting)), range(processes))) == 1


@pytest.mark.parametrize("hours,state", [(5, "writing"), (7, "failed")])
def test_what_waited_too_long_is_closed_and_never_sent(monkeypatch, meta, hours, state):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    monkeypatch.setenv("WHATSAPP_ENABLED", "false")
    now = datetime.now(timezone.utc)
    _to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.", now=now - timedelta(hours=hours))
    monkeypatch.setenv("WHATSAPP_ENABLED", "true")
    wa.work()
    (whole,) = _wholes(user)
    assert whole["state"] == state and bool(meta.to(sender)) is (state != "failed")
    assert (deliveries.reason(whole) is not None) is (state == "failed")


@pytest.mark.parametrize("times,ends", [(1, "writing"), (5, "failed")])
def test_too_many_messages_a_moment_are_tried_again_a_little_later(meta, times, ends):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    left = [None] * times

    def reply(_message):
        if left:
            left.pop()
            return wa.refusal(131056)
        return None
    meta.reply = reply
    _to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.")
    wa.work()
    parts = deliveries.parts(_wholes(user)[0])
    assert parts[0]["state"] == ends and len(meta.to(sender)) == (2 if times == 1 else 1)


@pytest.mark.parametrize("template", ["", "ready_notice"])
def test_after_24_hours_only_the_approved_notice_goes(monkeypatch, meta, template):
    monkeypatch.setenv("WHATSAPP_READY_TEMPLATE", template)
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    _set(WhatsAppLink, WhatsAppLink.user_id == user["id"], last_inbound_at="2026-01-01T00:00:00Z")
    _to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.")
    wa.work()
    (whole,) = _wholes(user)
    if template:
        (sent,) = meta.to(sender)
        assert sent["template"] == {"name": template, "language": {"code": "en"}} and "42 days" not in json.dumps(sent)
    else:
        assert meta.to(sender) == [] and (whole["state"], whole["error_code"]) == ("failed", "window_closed")


@pytest.mark.parametrize("change,code", [
    ("allowance", "project_not_allowed"), ("access", "no_access"), ("phone", "not_connected"), ("chat", "chat_deleted")])
def test_what_may_no_longer_go_does_not(meta, change, code):
    user = wa.person()
    project = wa.project_of(user)
    sender = wa.connected(user, project)
    row = _to_deliver(user, project, "It is 42 days.")
    if change == "allowance":
        store.allow_project(project, user["id"], False)
    elif change == "access":
        _set(Project, Project.id == project, user_id=wa.person()["id"])
    elif change == "phone":
        store.unlink(user["id"])
        wa.connected(user, project)  # another phone since then is not the one that was agreed
    else:
        agent_memory.delete_conversation(row["conversation_id"])
    wa.work()
    (whole,) = _wholes(user)
    # The phone the question came from is told why, once, as long as it is that phone.
    assert [wa.words(m) for m in meta.to(sender)] == ([service.WORDS[code]] if change in ("allowance", "access") else [])
    assert (whole["state"], whole["error_code"]) == ("failed", code)


# -- a card on the phone -------------------------------------------------------------------------

@pytest.mark.parametrize("question", ["List the late submittals.", "List each late submittal. " * 90])
@pytest.mark.parametrize("press", ["yes", "no"])
def test_a_card_is_shown_whole_and_pressed_once(web, meta, question, press):
    user = wa.person()
    project = wa.project_of(user)
    sender = wa.connected(user, project)
    card = _card(user, project, question)
    for _ in range(2):  # a second look shows it no second time
        _show(user, card)
    shown = meta.to(sender)
    text = " ".join(wa.words(m) for m in shown)
    assert text.count("submittal") >= question.count("submittal") and (len(shown) > 1) is (len(question) > 1024)
    yes, no = [wa.buttons(shown[-1])[k] for k in ("Start", "Cancel")]
    assert yes == f"card:yes:{card['id']}:{card['version']}" and "Late" in wa.words(shown[-1])
    wa.post(web, wa.message(sender, button=f"card:yes:{card['id']}:old"))
    wa.work()
    assert timed_actions.listing(user["id"], project) == []
    for _ in range(2):
        wa.post(web, wa.message(sender, button=yes if press == "yes" else no))
    wa.work()
    assert len(timed_actions.listing(user["id"], project)) == (1 if press == "yes" else 0)
    assert confirm.get(card["id"], user["id"])["state"] == ("done" if press == "yes" else "cancelled")


# -- the Scheduler's results ----------------------------------------------------------------------

@pytest.mark.parametrize("state", ["needs_you", "failed", "stopped", "done"])
def test_only_a_run_that_is_done_is_delivered(state):
    user = wa.person()
    project = wa.project_of(user)
    wa.connected(user, project)
    _item(user, project, ["whatsapp"])
    timed_actions.claim_due(NOW + timedelta(hours=1))
    run = timed_actions.take_run(NOW + timedelta(hours=1), "w")
    assert timed_actions.finish(run, state, message_id="m", now=NOW)
    assert len(_wholes(user)) == (1 if state == "done" else 0)


@pytest.mark.parametrize("kinds", [["email"], ["whatsapp", "telegram"], "whatsapp"])
def test_a_place_that_is_not_connected_is_refused(kinds):
    user = wa.person()
    wa.connected(user, wa.project_of(user))
    with pytest.raises(timed_actions.NotPossible) as no:
        timed_actions.places_for(user["id"], kinds)
    assert "whatsapp" in str(no.value)
    assert timed_actions.places_for(user["id"], None) == [] and timed_actions.places_for(user["id"], []) == []


@pytest.mark.parametrize("before", [None, ["whatsapp"]])
def test_a_run_now_on_a_paused_item_delivers_nowhere(meta, before):
    user = wa.person()
    project = wa.project_of(user)
    wa.connected(user, project)
    item = _item(user, project, before)
    timed_actions.pause(item["id"], user["id"])
    timed_actions.run_now(item["id"], user["id"], NOW)
    _run_due()
    assert timed_actions.runs(item["id"], user["id"])[0]["state"] == "done" and _wholes(user) == []


# -- which projects, and what is kept -----------------------------------------------------------------

@pytest.mark.parametrize("on", ["true", "false"])
def test_old_rows_go_after_thirty_days_on_or_off(monkeypatch, web, on):
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    for days in (31, 29):
        service.take_in(wa.payload([wa.message(f"P.{days}", message_id=f"m{days}", text="hello")]), now - timedelta(days=days))
    monkeypatch.setenv("WHATSAPP_ENABLED", on)
    assert dict(cleanup._PARTS)["whatsapp"](now) == {"inbound": 1, "strangers": 1}
    assert [r["message_id"] for r in _rows(WhatsAppInbound)] == ["m29"] and len(_rows(WhatsAppStranger)) == 1


@pytest.mark.parametrize("own", [True, False])
def test_a_project_removed_for_good_leaves_the_phone_connected(own):
    user = wa.person()
    project = wa.project_of(user)
    wa.connected(user, project if own else wa.project_of(user, "Another"))
    asks_in = store.link_of(user["id"])["project_id"]
    projects.archive_project(project)
    projects.purge_archived_project(project)
    held = store.link_of(user["id"])
    assert held["state"] == "active" and held["project_id"] == (None if own else asks_in)
    assert not store.allowed(project)


# -- what a review found -------------------------------------------------------------------------------

@pytest.mark.parametrize("recorder,given", [
    ("capture_qa_defects", {"defects": [{"type": "crack", "severity": "minor"}]}),
    ("capture_from_action", {"status": "success", "defects": [{"type": "void", "severity": "major"}]})])
def test_nothing_from_a_phone_is_learned_whoever_records_it(monkeypatch, recorder, given):
    from app.core import learning_capture

    monkeypatch.setenv("FORK_LEARNING_CAPTURE", "1")
    asked = []
    monkeypatch.setattr(learning_capture, "_engine", lambda: asked.append(1) or (_ for _ in ()).throw(RuntimeError("asked")))
    args = (given,) if recorder == "capture_qa_defects" else ("qa_qc_inspection", given)

    def record(channel):
        turn_facts.set(turn_facts.Facts(channel=channel))
        return getattr(learning_capture, recorder)(*args)
    for channel, reached in (("whatsapp", False), ("page", True)):
        asked.clear()
        contextvars.copy_context().run(record, channel)
        assert bool(asked) is reached, channel


@pytest.mark.parametrize("markdown,text", [
    ("Area is `3**2 + 4**2` = 25", "Area is `3**2 + 4**2` = 25"), ("See HTQ__A__1.pdf", "See HTQ__A__1.pdf"),
    ("It is 3**2 and 4**2", "It is 3**2 and 4**2"), ("**Total:** 25 and __net__", "*Total:* 25 and *net*"),
    ("## The `a**b` rule **now**", "*The `a**b` rule now*"), ("| A | B |\n|---|---|\n| **x** | `2**3` |", "A\n*x*: B `2**3`"),
    ("```\n# a\n| 1 | 2 |\n**x**\n```\n**y**", "```\n# a\n| 1 | 2 |\n**x**\n```\n*y*")])
def test_marks_become_bold_only_where_they_are_marks(markdown, text):
    assert render.as_text(markdown) == text


@pytest.mark.parametrize("nth", [1, 2])
@pytest.mark.parametrize("how", ["refused", "lost"])
def test_a_card_that_did_not_go_whole_gets_no_buttons(meta, nth, how):
    user = wa.person()
    project = wa.project_of(user)
    sender = wa.connected(user, project)
    card = _card(user, project, "List each late submittal. " * 300)
    meta.reply = lambda m: (wa.refusal(5) if how == "refused" else "lost") if f"({nth}/" in wa.words(m) else None
    _show(user, card)
    meta.reply = None
    _show(user, card)
    assert not any(wa.buttons(m) for m in meta.to(sender)) and "waits for you on the page" in wa.words(meta.to(sender)[-1])


@pytest.mark.parametrize("done", [1, 2])
def test_a_card_cut_off_between_two_pieces_goes_on(monkeypatch, meta, done):
    user = wa.person()
    project = wa.project_of(user)
    sender = wa.connected(user, project)
    card = _card(user, project, "List each late submittal. " * 300)
    real, left = service._tell, [None] * done

    async def dies(*args):
        if not left:
            raise SystemExit
        left.pop()
        return await real(*args)
    monkeypatch.setattr(service, "_tell", dies)
    with pytest.raises(SystemExit):
        _show(user, card)
    monkeypatch.setattr(service, "_tell", real)
    _show(user, card)
    said = meta.to(sender)
    assert [wa.words(m)[:4] for m in said[:-1]] == [f"({n}/{len(said) - 1}"[:4] for n in range(1, len(said))]
    assert "Start" in wa.buttons(said[-1])


@pytest.mark.parametrize("change", ["allowance", "access", "phone", "password"])
def test_a_card_does_not_go_to_a_phone_that_may_no_longer_have_it(meta, change):
    user = wa.person()
    project = wa.project_of(user)
    sender = wa.connected(user, project)
    card = _card(user, project)
    link = store.link_of(user["id"])["id"]
    if change == "allowance":
        store.allow_project(project, user["id"], False)
    elif change == "access":
        _set(Project, Project.id == project, user_id=wa.person()["id"])
    elif change == "phone":
        store.unlink(user["id"])
    else:
        users.set_password(user["id"], "another-" + PASSWORD)
    asyncio.run(service._show_cards(link, user["id"], card["conversation_id"]))
    assert meta.to(sender) == [] and confirm.get(card["id"], user["id"])["state"] == "waiting"


@pytest.mark.parametrize("change", ["phone", "password"])
def test_a_phone_taken_off_while_its_question_runs_stops_the_question(web, meta, model, change, caplog):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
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
    wa.work(looks=2)
    assert ended == ["stopped"] and "broke off" not in caplog.text and _wholes(user) == []
    assert [list(wa.buttons(m)) for m in meta.to(sender)] == [["Stop"]]


@pytest.mark.parametrize("change,code", [("allowance", "project_not_allowed"), ("phone", "not_connected")])
def test_what_changes_between_two_parts_stops_the_rest(meta, change, code):
    user = wa.person()
    project = wa.project_of(user)
    sender = wa.connected(user, project)

    def reply(_message):
        if change == "allowance":
            store.allow_project(project, user["id"], False)
        else:
            store.unlink(user["id"])
        return None
    meta.reply = reply
    _to_deliver(user, project, "It is 42 days.")
    wa.work()
    (whole,) = _wholes(user)
    assert [wa.words(m) for m in meta.to(sender)[1:]] == ([service.WORDS[code]] if change == "allowance" else [])
    assert [(p["state"], p["error_code"]) for p in deliveries.parts(whole)] == [("writing", None), ("failed", code)]


@pytest.mark.parametrize("question", QUESTIONS)
def test_two_equal_questions_are_two(web, meta, model, question):
    user = wa.person()
    wa.connected(user, wa.project_of(user))
    _died(user, web, question, [("user", question), ("assistant", "It is 42 days.")])
    wa.work(looks=2)
    second, _chat = _died(user, web, question)  # died before it was stored
    wa.work(looks=2)
    (row,) = _rows(WhatsAppInbound, WhatsAppInbound.message_id == second)
    assert row["state"] == "interrupted" and len(_wholes(user)) == 1 and model.sent == []


@pytest.mark.parametrize("answer", ["It is 42 days.", "المدة ٤٢ يومًا."])
def test_ask_again_sends_the_answer_that_came_after_all(web, meta, model, answer):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    _message, chat = _died(user, web, QUESTIONS[0], [("user", QUESTIONS[0])])
    wa.work()
    agent_memory.append_message(chat, "assistant", answer)
    wa.post(web, wa.message(sender, button=wa.buttons(meta.to(sender)[-1])["Ask again"]))
    wa.work(looks=2)
    assert model.sent == [] and any(answer in wa.words(m) for m in meta.to(sender))


@pytest.mark.parametrize("how,again", [("refused", True), ("lost", False)])
def test_the_question_whether_to_ask_again_is_repeated_only_when_it_did_not_go(web, meta, how, again):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    _died(user, web, QUESTIONS[0])
    meta.reply = lambda _m: wa.refusal(5) if how == "refused" else "lost"
    wa.work(looks=2)
    meta.reply = None
    before = len(meta.to(sender))
    now = datetime.now(timezone.utc)
    wa.work(lambda: now + timedelta(minutes=5))
    assert len(meta.to(sender)) == before
    wa.work(lambda: now + timedelta(minutes=11), looks=2)
    assert len(meta.to(sender)) - before == int(again)


@pytest.mark.parametrize("end", ["deleted", "cleared", "purged"])
@pytest.mark.parametrize("stored", [True, False])
def test_no_word_of_a_chat_that_is_gone_stays(web, meta, end, stored):
    user = wa.person()
    project = wa.project_of(user)
    wa.connected(user, project)
    message, chat = _died(user, web, QUESTIONS[0], [("user", QUESTIONS[0])] if stored else [])
    wa.work()
    (row,) = _rows(WhatsAppInbound, WhatsAppInbound.message_id == message)
    assert row["state"] == "interrupted" and (row["body_enc"] is None) is stored
    if end == "deleted":
        agent_memory.delete_conversation(chat)
    elif end == "cleared":
        agent_memory.clear_conversation(chat)
    else:
        projects.archive_project(project)
        projects.purge_archived_project(project)
    (row,) = _rows(WhatsAppInbound, WhatsAppInbound.message_id == message)
    assert (row["state"], row["body_enc"]) == ("done", None)


@pytest.mark.parametrize("ends", ["delivered", "read"])
def test_a_process_that_died_after_the_last_report_leaves_nothing_open(monkeypatch, meta, ends):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    _to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.")
    wa.work()
    with monkeypatch.context() as died:
        died.setattr(deliveries, "settle", lambda _key: None)
        for mark in wa.marks(meta, sender):
            ours, _, attempt = mark.partition(":")
            deliveries.report(ours, int(attempt), ends)
    assert _wholes(user)[0]["state"] == "writing"
    deliveries.clean_up(datetime.now(timezone.utc) + timedelta(minutes=4))
    assert _wholes(user)[0]["state"] == ends


@pytest.mark.parametrize("parts", [1, 2])
def test_a_press_to_send_again_is_all_or_nothing(monkeypatch, meta, parts):
    user = wa.person()
    sender = wa.connected(user, wa.project_of(user))
    _to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.")
    left = [None] * parts
    meta.reply = lambda _m: (left.pop(), wa.refusal(5))[1] if left else None
    wa.work()
    for mark in wa.marks(meta, sender):
        deliveries.report(mark.split(":")[0], 1, "delivered")
    (whole,) = _wholes(user)
    assert whole["state"] == "failed"

    async def dies(_row):
        raise SystemExit
    sender_of = deliveries._SENDERS["whatsapp"]
    monkeypatch.setitem(deliveries._SENDERS, "whatsapp", type(sender_of)(**{**sender_of.__dict__, "send": dies}))
    with pytest.raises(SystemExit):
        asyncio.run(deliveries.again(whole["id"], {"user_id": user["id"], "role": "user"}))
    before = len(meta.to(sender))
    wa.work(lambda: datetime.now(timezone.utc) + timedelta(minutes=4))  # taken up by the next process
    assert len(meta.to(sender)) - before == parts


@pytest.mark.parametrize("sender", ["P.first-person", "P.second-person"])
def test_a_database_error_never_writes_who_wrote(monkeypatch, web, caplog, sender):
    from sqlalchemy.exc import OperationalError

    def fails(*_a, **_k):
        raise OperationalError(f"SELECT {sender}", {"id": sender}, Exception(sender))
    monkeypatch.setattr(store, "receive", fails)
    assert wa.post(web, wa.message(sender, text="hello")).status_code == 503
    assert sender not in caplog.text and "OperationalError" in caplog.text


@pytest.mark.parametrize("how,outcome", [(None, "sent"), ("lost", "lost"), (5, "refused")])
def test_every_fixed_reply_is_in_the_audit_log(monkeypatch, web, meta, how, outcome):
    from app.core import audit

    seen = []

    async def keep(what, **more):
        seen.append((what, more.get("outcome")))
    monkeypatch.setattr(audit, "arecord", keep)
    wa.post(web, wa.message("P.audited", text="hello"))
    user, sender = wa.person(), f"P.{os.urandom(4).hex()}"
    code = store.new_code(user["id"], users.password_fingerprint(user), "UTC")
    wa.post(web, wa.message(sender, text=code))
    meta.reply = lambda m: None if wa.buttons(m) else how if how in (None, "lost") else wa.refusal(how)
    wa.work()
    wa.post(web, wa.message(sender, button=wa.buttons(meta.to(sender)[0])["Not me"]))
    wa.work()
    assert [s for s in seen if s[0] == "whatsapp_fixed_reply"] == [("whatsapp_fixed_reply", outcome)] * 2


@pytest.mark.parametrize("name", ["WHATSAPP_ACCESS_TOKEN", "WHATSAPP_APP_SECRET"])
def test_on_premise_it_is_never_on_and_its_token_stops_the_start(monkeypatch, name):
    from app.core import deployment_profile

    assert features.on("whatsapp")
    monkeypatch.setenv("DEPLOYMENT_PROFILE", "onprem")
    assert not features.on("whatsapp")
    clean = {o.setting for o in deployment_profile.check_onprem_ready({"DEPLOYMENT_PROFILE": "onprem"})}
    found = {o.setting for o in deployment_profile.check_onprem_ready({"DEPLOYMENT_PROFILE": "onprem", name: "x"})}
    assert found - clean == {name}


@pytest.mark.parametrize("ending", ["1234", "9876"])
def test_the_tool_names_the_place_the_card_names_the_phone(ending):
    from tests.test_timed_actions import _call

    user = wa.person()
    project = wa.project_of(user)
    listed = _call("timed_actions", user["id"], project, {})
    assert "connected" not in listed["result"]
    wa.connected(user, project, phone=f"97150000{ending}")
    listed = _call("timed_actions", user["id"], project, {})
    assert listed["result"]["connected"] == [{"kind": "whatsapp", "name": "WhatsApp"}]
    args = {"title": "Late", "question": QUESTIONS[0], "first_local": f"{NOW + timedelta(days=2):%Y-%m-%dT%H:%M}",
            "repeat_rule": "FREQ=DAILY"}
    plain = confirm.get(_call("set_timed_action", user["id"], project, args)["confirm"], user["id"])
    assert plain["payload"]["deliver_to"] == [] and "Also goes to" not in dict(map(tuple, plain["card"]["rows"]))
    out = _call("set_timed_action", user["id"], project, {**args, "deliver_to": ["whatsapp"]})
    assert ending not in json.dumps(out["result"])
    card = confirm.get(out["confirm"], user["id"])
    assert dict(map(tuple, card["card"]["rows"]))["Also goes to"] == f"WhatsApp, the phone ending {ending}, after every run"


@pytest.mark.parametrize("since", ["none", "another"])
def test_a_card_for_a_phone_that_is_gone_starts_nothing(since):
    from tests.test_timed_actions import _call

    user = wa.person()
    project = wa.project_of(user)
    wa.connected(user, project)
    out = _call("set_timed_action", user["id"], project, {
        "title": "Late", "question": QUESTIONS[0], "first_local": f"{NOW + timedelta(days=2):%Y-%m-%dT%H:%M}",
        "repeat_rule": "", "deliver_to": ["whatsapp"]})
    store.unlink(user["id"])
    if since == "another":
        wa.connected(user, project)
    card = confirm.get(out["confirm"], user["id"])
    with pytest.raises(HTTPException) as no:
        asyncio.run(confirm.confirm(card["id"], card["version"], {"user_id": user["id"]}))
    assert no.value.status_code == 409 and timed_actions.listing(user["id"], project) == []


@pytest.mark.parametrize("sent,kept", [(["whatsapp"], 1), ([], 0), (None, 1)])
def test_the_page_says_where_a_result_goes(web, sent, kept):
    user = wa.person()
    project, head = wa.project_of(user), _head(user)
    fields = {"title": "Late", "question": QUESTIONS[0], "first_local": f"{NOW + timedelta(days=2):%Y-%m-%dT%H:%M}",
              "repeat_rule": "FREQ=DAILY", "time_zone": "Asia/Dubai"}
    new = {"project_id": project, **fields}
    assert web.post("/v1/timed-actions", json={**new, "deliver_to": ["whatsapp"]}, headers=head).status_code == 422
    wa.connected(user, project)
    assert web.post("/v1/timed-actions", json=new, headers=head).json()["deliver_to"] == []
    item = web.post("/v1/timed-actions", json={**new, "deliver_to": ["whatsapp"]}, headers=head).json()
    listed = web.get("/v1/timed-actions", headers=head).json()
    assert [(p["kind"], p["shown"]) for p in listed["places"]] == [("whatsapp", "WhatsApp, the phone ending 1234")]
    assert listed["places"][0]["target"] == item["deliver_to"][0]["target"]
    body = {**fields, "title": "Two", **({"deliver_to": sent} if sent is not None else {})}
    changed = web.put(f"/v1/timed-actions/{item['id']}", json=body, headers=head).json()
    assert changed["title"] == "Two" and len(changed["deliver_to"]) == kept
