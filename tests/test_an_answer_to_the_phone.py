"""A stored answer goes to the phone (app/core/whatsapp/service.py): what it is
made of, when it may go, and that it goes once."""
from __future__ import annotations

import asyncio
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from app.core import agent_memory, confirm, deliveries, project_identity, projects
from app.core.db import SessionLocal
from app.core.models import Conversation, Delivery, Project, User, WhatsAppLink
from app.core.whatsapp import client, render, service, store
from app.routers import exports
from app.routers import whatsapp as door
from tests import meta_on_this_machine as wa
from tests.whatsapp_people import QUESTIONS, change, chat_of, connected, person, phone, project_of
from tests.whatsapp_steps import delivery, marks, signed_in, to_deliver, wholes, work
from tests.whatsapp_people import kept  # noqa: F401 -- a fixture
from tests.whatsapp_steps import meta, on, web  # noqa: F401 -- fixtures

pytestmark = pytest.mark.usefixtures("on")


LONG = "\n\n".join(f"{n}. The beam B{n} spans {n * 3 + 0.25} m and carries {n * 7} kN." for n in range(1, 620))


WIDE = ("| Ref | Work | Unit | Qty | Rate | Amount |\n|---|---|---|---:|---:|---:|\n"
        + "\n".join(f"| D{n} | Break out slab {n} | m² | {n * 13} | {n}.75 | {n * 1000 + 1} |" for n in range(1, 40)))


ARABIC = "الخلاصة: مدة العقد ٤٢٠ يومًا، وغرامة التأخير 0.1% عن كل يوم.\n\n" * 30


def _chat(user, project):
    return chat_of(user, project, ("user", QUESTIONS[0]), ("assistant", "It is 42 days."))


def _whole(state=deliveries.WAITING, answer="It is 42 days."):
    user, project, held = phone()
    chat, (_asked, said) = chat_of(user, project, ("user", QUESTIONS[0]), ("assistant", answer))
    row = delivery(user=user["id"], chat=chat, key=f"{said}:whatsapp:{held['id']}", state=state, message_id=said,
                   project_id=project, target=held["id"], created_at=confirm.utc())
    return user, held, row


@pytest.mark.parametrize("answer,in_file", [(LONG, True), (WIDE, False), (ARABIC, False)])
def test_every_figure_of_the_answer_reaches_the_phone_and_none_is_new(meta, answer, in_file):
    user = person()
    sender = connected(user, project_of(user))
    to_deliver(user, store.link_of(user["id"])["project_id"], answer)
    work()
    *body, foot = [wa.words(m) for m in meta.to(sender)]
    assert all(len(b) <= client.MAX_TEXT for b in body) and "Synthetic" in foot
    figures = r"[\d٠-٩]+(?:[.,][\d٠-٩]+)*%?"
    if in_file:
        from docx import Document

        assert len(body) == 2 and body[1].endswith(".docx") and len(meta.files) == 1
        held = meta.files[0]
        made = Document(io.BytesIO(held[held.index(b"PK\x03\x04"):]))
        text = "\n".join(p.text for p in made.paragraphs)
        assert set(re.findall(figures, answer)) <= set(re.findall(figures, text))
        assert set(re.findall(figures, body[0])) <= set(re.findall(figures, answer))
    else:
        text = "\n".join(re.sub(r"^\(\d/\d\) ", "", b) for b in body)
        assert 1 < len(body) <= render.MOST or len(answer) < render.SIZE
        assert sorted(re.findall(figures, text)) == sorted(re.findall(figures, answer))
        assert "Rate" not in answer or "Break out slab 7; Unit: m²; Qty: 91; Rate: 7.75; Amount: 7001" in text


@pytest.mark.parametrize("states,ends", [
    (["sent", "delivered", "read"], "read"), (["read", "delivered", "sent"], "read"),
    (["delivered", "failed"], "delivered"), (["sent", "failed"], "failed"), (["failed", "delivered"], "delivered")])
def test_a_lost_reply_is_settled_by_metas_reports_in_any_order(web, meta, states, ends):
    user = person()
    sender = connected(user, project_of(user))
    meta.reply = lambda _m: "lost"
    to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.")
    work(looks=3)
    went = marks(meta, sender)
    assert len(went) == 2 and wholes(user)[0]["state"] == "writing"  # nothing went twice
    for state in [s for s in states for _ in range(2)]:
        wa.post(web, statuses=[wa.report(m, state) for m in went])
    (whole,) = wholes(user)
    assert whole["state"] == ends and whole["counts"] == {ends: 2}


@pytest.mark.parametrize("name,file", [("Harbour HTQ Works", "HTQ_BOQ_rev3.xlsx"), ("Desert XKV Depot", "XKV-Spec-02.pdf")])
def test_a_projects_own_names_reach_the_phone_as_they_reach_the_page(web, meta, name, file, tmp_path):
    user = person()
    project = project_of(user, name)
    path = tmp_path / file
    path.write_text("Concrete is C40.")
    doc = projects.add_document(project, file, stored_as=file, file_path=str(path))["id"]
    project_identity.refresh(project)
    sender = connected(user, project)
    cited = [{"marker": 1, "document": file, "section": "p. 4", "doc_id": doc}]
    row = to_deliver(user, project, f"By {file} the concrete is C40 [1].", cited)
    work()
    rule = project_identity.for_project(project)
    body, foot = [wa.words(m) for m in meta.to(sender)]
    assert body == rule.text(f"By {file} the concrete is C40 [1].") and file not in body
    assert file not in foot and rule.deep(cited)[0]["document"] in foot and "p. 4" in foot
    assert file in agent_memory.get_message(row["conversation_id"], row["message_id"])["content"]


@pytest.mark.parametrize("late", ["delivered", "failed"])
def test_a_report_after_the_ten_minutes_still_counts(web, meta, late):
    user = person()
    sender = connected(user, project_of(user))
    to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.")
    work()
    deliveries.clean_up(datetime.now(timezone.utc) + timedelta(minutes=11))
    assert wholes(user)[0]["state"] == "unknown"
    wa.post(web, statuses=[wa.report(m, late, code=131042) for m in marks(meta, sender)])
    (whole,) = wholes(user)
    assert whole["state"] == late and (deliveries.reason(whole) or "").endswith("payment method.") is (late == "failed")


@pytest.mark.parametrize("done", [1, 2])
def test_a_sender_killed_between_two_parts_sends_the_rest_and_nothing_twice(monkeypatch, meta, done):
    user = person()
    sender = connected(user, project_of(user))
    to_deliver(user, store.link_of(user["id"])["project_id"], WIDE + "\n\n" + "It is 42 days. " * 200)
    real, went = service._go, []

    async def dies(row, message, to, still=None):
        if len(went) == done:
            raise SystemExit  # the process is gone
        went.append(row["key"])
        return await real(row, message, to, still)
    monkeypatch.setattr(service, "_go", dies)
    with pytest.raises(SystemExit):
        work()
    monkeypatch.setattr(service, "_go", real)
    service._serving.clear(), service._sending.clear(), service._locks.clear()
    (whole,) = wholes(user)
    parts = deliveries.parts(whole)
    assert len(meta.to(sender)) == done and [p["state"] for p in parts[:done + 1]] == ["writing"] * (done + 1)
    work()
    assert len(meta.to(sender)) == done  # it may still be alive
    work(lambda: datetime.now(timezone.utc) + timedelta(minutes=4))
    went = [m.split(":")[0] for m in marks(meta, sender)]
    # The part it died over is left to Meta's report; the rest goes, once.
    assert went == [p["id"] for n, p in enumerate(parts) if n != done]


@pytest.mark.parametrize("processes", [2, 4])
def test_two_processes_send_one_answer_once(meta, processes):
    user = person()
    sender = connected(user, project_of(user))
    row = to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.")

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
    user = person()
    sender = connected(user, project_of(user))
    monkeypatch.setenv("WHATSAPP_ENABLED", "false")
    now = datetime.now(timezone.utc)
    to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.", now=now - timedelta(hours=hours))
    monkeypatch.setenv("WHATSAPP_ENABLED", "true")
    work()
    (whole,) = wholes(user)
    assert whole["state"] == state and bool(meta.to(sender)) is (state != "failed")
    assert (deliveries.reason(whole) is not None) is (state == "failed")


@pytest.mark.parametrize("times,ends", [(1, "writing"), (5, "failed")])
def test_too_many_messages_a_moment_are_tried_again_a_little_later(meta, times, ends):
    user = person()
    sender = connected(user, project_of(user))
    left = [None] * times

    def reply(_message):
        if left:
            left.pop()
            return wa.refusal(131056)
        return None
    meta.reply = reply
    to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.")
    work()
    parts = deliveries.parts(wholes(user)[0])
    assert parts[0]["state"] == ends and len(meta.to(sender)) == (2 if times == 1 else 1)


@pytest.mark.parametrize("template", ["", "ready_notice"])
def test_after_24_hours_only_the_approved_notice_goes(monkeypatch, meta, template):
    monkeypatch.setenv("WHATSAPP_READY_TEMPLATE", template)
    user = person()
    sender = connected(user, project_of(user))
    change(WhatsAppLink, WhatsAppLink.user_id == user["id"], last_inbound_at="2026-01-01T00:00:00Z")
    to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.")
    work()
    (whole,) = wholes(user)
    assert (whole["state"], whole["error_code"]) == (("writing", None) if template else ("failed", "window_closed"))
    if template:
        (sent,) = meta.to(sender)
        assert sent["template"] == {"name": template, "language": {"code": "en"}} and "42 days" not in json.dumps(sent)
    else:
        assert meta.to(sender) == []


@pytest.mark.parametrize("ends,code", [
    ("allowance", "project_not_allowed"), ("access", "no_access"), ("phone", "not_connected"), ("chat", "chat_deleted")])
def test_what_may_no_longer_go_does_not(meta, ends, code):
    user = person()
    project = project_of(user)
    sender = connected(user, project)
    row = to_deliver(user, project, "It is 42 days.")
    if ends == "allowance":
        store.allow_project(project, user["id"], False)
    elif ends == "access":
        change(Project, Project.id == project, user_id=person()["id"])
    elif ends == "phone":
        store.unlink(user["id"])
        connected(user, project)  # another phone since then is not the one that was agreed
    else:
        agent_memory.delete_conversation(row["conversation_id"])
    work()
    (whole,) = wholes(user)
    # The phone the question came from is told why, once, as long as it is that phone.
    assert [wa.words(m) for m in meta.to(sender)] == ([service.WORDS[code]] if ends in ("allowance", "access") else [])
    assert (whole["state"], whole["error_code"]) == ("failed", code)


@pytest.mark.parametrize("ends,code", [("allowance", "project_not_allowed"), ("phone", "not_connected")])
def test_what_changes_between_two_parts_stops_the_rest(meta, ends, code):
    user = person()
    project = project_of(user)
    sender = connected(user, project)

    def reply(_message):
        if ends == "allowance":
            store.allow_project(project, user["id"], False)
        else:
            store.unlink(user["id"])
        return None
    meta.reply = reply
    to_deliver(user, project, "It is 42 days.")
    work()
    (whole,) = wholes(user)
    assert [wa.words(m) for m in meta.to(sender)[1:]] == ([service.WORDS[code]] if ends == "allowance" else [])
    assert [(p["state"], p["error_code"]) for p in deliveries.parts(whole)] == [("writing", None), ("failed", code)]


@pytest.mark.parametrize("ends,code", [
    ("allowance", "project_not_allowed"), ("phone", "not_connected"), ("chat", "answer_gone"), ("window", "window_closed")])
def test_what_changes_before_a_second_try_stops_it(monkeypatch, meta, ends, code):
    """service._go: ``still``"""
    monkeypatch.setenv("WHATSAPP_READY_TEMPLATE", "ready")
    user, held, row = _whole()

    def reply(message):
        if meta.sent[1:]:
            return None
        if ends == "allowance":
            store.allow_project(row["project_id"], user["id"], False)
        elif ends == "phone":
            store.unlink(user["id"])
        elif ends == "chat":
            agent_memory.delete_conversation(row["conversation_id"])
        else:
            change(WhatsAppLink, WhatsAppLink.id == held["id"], last_inbound_at="2026-01-01T00:00:00Z")
        return wa.refusal(131056)
    meta.reply = reply
    work()
    assert "42 days" not in "".join(wa.words(m) for m in meta.sent[1:])
    assert {p["state"] for p in deliveries.parts(row)} == {"failed"}
    assert deliveries.parts(row)[0]["error_code"] == code


@pytest.mark.parametrize("again", [False, True])
def test_a_role_taken_away_between_two_messages_or_two_tries_stops_the_rest(meta, again):
    """service._send_parts: an admin sends a chat another user wrote, and is no admin any more"""
    admin, owner = person("admin"), person()
    project = project_of(admin)
    sender = connected(admin, project)
    row = to_deliver(admin, project, "It is 42 days.")
    change(Project, Project.id == project, user_id=owner["id"], origin="admin_drive_approved", is_approved=True)
    change(Conversation, Conversation.id == row["conversation_id"], owner_id=owner["id"])
    asked = []

    def reply(message):
        asked.append(wa.words(message))
        change(User, User.id == admin["id"], role="user")
        return wa.refusal(131056) if again and not asked[1:] else None
    meta.reply = reply
    work()
    first, *rest = asked
    assert "42 days" in first and rest == [service.WORDS["no_access"]] and len(meta.to(sender)) == (1 if again else 2)
    assert deliveries.parts(row)[0 if again else 1]["error_code"] == "no_access"


@pytest.mark.parametrize("template,kinds", [("ready", ["text", "template"]), ("", ["text"])])
def test_when_the_24_hours_end_between_two_parts_only_the_notice_goes(monkeypatch, meta, template, kinds):
    """service._send_parts"""
    monkeypatch.setenv("WHATSAPP_READY_TEMPLATE", template)
    _user, held, row = _whole()

    def reply(_message):
        change(WhatsAppLink, WhatsAppLink.id == held["id"], last_inbound_at="2026-01-01T00:00:00Z")
        return None
    meta.reply = reply
    work()
    assert [m["type"] for m in meta.sent] == kinds
    parts = {p["part"]: (p["state"], p["error_code"]) for p in deliveries.parts(row)}
    assert parts["1"] == ("writing", None) and parts["2"] == ("failed", client.WINDOW_CLOSED)
    assert (service.NOTICE in parts) is bool(template)


@pytest.mark.parametrize("ends", ["delivered", "read"])
def test_a_process_that_died_after_the_last_report_leaves_nothing_open(monkeypatch, meta, ends):
    user = person()
    sender = connected(user, project_of(user))
    to_deliver(user, store.link_of(user["id"])["project_id"], "It is 42 days.")
    work()
    with monkeypatch.context() as died:
        died.setattr(deliveries, "settle", lambda _key: None)
        for mark in marks(meta, sender):
            ours, _, attempt = mark.partition(":")
            deliveries.report(ours, int(attempt), ends)
    assert wholes(user)[0]["state"] == "writing"
    deliveries.clean_up(datetime.now(timezone.utc) + timedelta(minutes=4))
    assert wholes(user)[0]["state"] == ends


@pytest.mark.parametrize("gone,why", [(None, None), ("phone", service.NOT_CONNECTED), ("another's", service.NOT_CONNECTED),
                                      ("project", service.NO_ACCESS), ("chat", service.NO_ACCESS), ("chat deleted", service.ANSWER_GONE), ("allowance", service.NOT_ALLOWED)])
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
        project = project_of(person())
    elif gone == "chat":
        chat = _chat(user, project_of(user))[0]
    elif gone == "chat deleted":  # the project is theirs, so what it left behind could still be exported
        agent_memory.delete_conversation(chat)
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
    ("m", True, "", None), ("m", False, "ready", None), ("m", False, "", client.WINDOW_CLOSED)])
def test_a_delivery_goes_while_its_time_allows_it(monkeypatch, key, window, template, why):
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


@pytest.mark.parametrize("window", [True, False])
def test_the_phone_is_told_why_while_it_may_be_written_to(monkeypatch, meta, window):
    """service._say_why"""
    _user, _project, held = phone()
    monkeypatch.setattr(service, "_window_open", lambda _held, _now: window)
    asyncio.run(service._say_why({"id": "d", "key": "m:whatsapp:l", "message_id": "m", "target": held["id"], "project_id": None, "conversation_id": None}, service.NOT_ALLOWED))
    assert [wa.words(m) for m in meta.sent] == [service.WORDS[service.NOT_ALLOWED]] * window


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


@pytest.mark.parametrize("role", ["user", "admin"])
def test_what_is_sent_is_sent_as_the_user_is_now(role):
    user = person(role)
    auth = asyncio.run(service._user_of(user["id"]))
    assert (auth["user_id"], auth["role"]) == (user["id"], role)
    with pytest.raises(deliveries.NotNow) as stop:
        asyncio.run(service._user_of("nobody" + role))
    assert stop.value.code == service.NO_ACCESS


@pytest.mark.parametrize("words", ["Late: S-104.", "متأخر: S-105."])
def test_an_answers_messages_end_with_its_project_and_what_to_do_next(monkeypatch, meta, words):
    monkeypatch.setattr(service, "site", lambda: "https://site.example")
    user, project, _held = phone()
    chat, (_asked, answer) = chat_of(user, project, ("user", QUESTIONS[0]), ("assistant", words))
    row = delivery(user=user["id"], chat=chat, key=f"{answer}:whatsapp:l", message_id=answer, project_id=project)
    for message in asyncio.run(service._messages(row)):
        asyncio.run(message("P.1", None))
    first, last = meta.to("P.1")
    assert wa.words(first) == words and "Project: " in wa.words(last) and f"https://site.example/projects/{project}?chat={chat}" in wa.words(last)
    assert wa.buttons(last) == {"New chat": "chat:new", "Other project": "projects:"}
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
    row = delivery(user=user["id"], chat=chat, key=f"{answer}:whatsapp:l", message_id=answer, project_id=project)
    for message in asyncio.run(service._messages(row)):
        asyncio.run(message("P.1", "mark"))
    opening, held, _last = meta.to("P.1")
    assert said[0] in wa.words(opening) and said[-1] not in wa.words(opening)
    assert held["type"] == "document" and held["biz_opaque_callback_data"] == "mark"
    (sent,) = meta.files
    inside = sent[sent.index(b"PK\x03\x04"):sent.rindex(b"\r\n--")]
    whole = "\n".join(p.text for p in Document(io.BytesIO(inside)).paragraphs)
    assert line in whole and whole.count(line) == len(said)


@pytest.mark.parametrize("faults", [1, 2])
def test_a_message_that_could_not_be_made_waits_and_goes_later(monkeypatch, meta, faults):
    """service._go, service._send"""
    user, held, row = _whole()
    first, tries = service._messages, []

    async def messages(of):
        async def broken(_to, _mark):
            tries.append(1)
            if len(tries) <= faults:
                raise RuntimeError("the file could not be made")
            return await client.send_text(_to, "made", _mark)
        return [*(await first(of))[:1], broken]
    monkeypatch.setattr(service, "_messages", messages)
    later = datetime.now(timezone.utc)
    for n in range(faults + 1):
        work(lambda: later)
        change(Delivery, Delivery.id == row["id"], beat_at="2026-01-01T00:00:00Z")
        states = [p["state"] for p in deliveries.parts(row)]
        assert states == ["writing", "waiting" if n < faults else "writing"]
    assert [wa.words(m) for m in meta.sent] == ["It is 42 days.", "made"] and len(tries) == faults + 1
    assert deliveries.reason(deliveries.get(row["id"], user["id"])) is None


@pytest.mark.parametrize("fault", [RuntimeError("the file could not be made"), ValueError("no such document")])
def test_what_stopped_a_message_is_told_as_it_was(on, fault):
    """service._go"""
    row = delivery(state=deliveries.WRITING)

    async def broken(_to, _mark):
        raise fault
    with pytest.raises(type(fault), match=str(fault)):
        asyncio.run(service._go(row, broken, "someone"))
    with SessionLocal() as session:
        assert session.get(Delivery, row["id"]).state == deliveries.WAITING


@pytest.mark.parametrize("hours,state", [(5, "writing"), (7, "failed")])
def test_what_can_never_be_made_is_given_up_after_its_time(monkeypatch, meta, hours, state):
    """deliveries.clean_up"""
    user, _held, row = _whole()

    async def broken(_row):
        raise RuntimeError("no answer can be read")
    monkeypatch.setattr(service, "_messages", broken)
    work()
    change(Delivery, Delivery.id == row["id"], beat_at="2026-01-01T00:00:00Z",
           created_at=confirm.utc(datetime.now(timezone.utc) - timedelta(hours=hours)))
    deliveries.clean_up()
    now = deliveries.get(row["id"], user["id"])
    assert (now["state"], now["error_code"]) == (state, "too_late" if state == "failed" else None)
    if state == "failed":  # agreed again now: its time begins again
        assert deliveries._take_again(now)
        change(Delivery, Delivery.id == row["id"], beat_at="2026-01-01T00:00:00Z")
        deliveries.clean_up()
        assert deliveries.get(row["id"], user["id"])["state"] == "writing"


@pytest.mark.parametrize("first,then", [("notice", "answer"), ("answer", "notice")])
def test_what_is_sent_again_is_what_may_go_today(monkeypatch, meta, first, then):
    """service._send_parts, deliveries.split"""
    monkeypatch.setenv("WHATSAPP_READY_TEMPLATE", "answer_ready")
    user, held, row = _whole()

    def window(of):
        at = confirm.utc() if of == "answer" else "2026-01-01T00:00:00Z"
        change(WhatsAppLink, WhatsAppLink.id == held["id"], last_inbound_at=at)
    window(first)
    work()
    before = deliveries.parts(row)
    assert [p["part"] for p in before] == ["1", "2"] + [service.NOTICE] * (first == "notice")
    deliveries.report(before[2 if first == "notice" else 0]["id"], 1, deliveries.FAILED if first == "notice" else deliveries.READ)
    if first == "answer":
        deliveries.report(before[1]["id"], 1, deliveries.FAILED)
    window(then)
    meta.sent.clear()
    asyncio.run(deliveries.again(row["id"], {"user_id": user["id"]}))
    def arrive():
        for part in deliveries.parts(row):
            if part["state"] == deliveries.WRITING:
                deliveries.report(part["id"], part["attempt"], deliveries.DELIVERED)
        return deliveries.shown(deliveries.get(row["id"], user["id"]))
    assert [p["part"] for p in deliveries.parts(row)] == (["1", "2"] if then == "answer" else ["1", "2", service.NOTICE])
    assert [m["type"] for m in meta.sent] == (["text", "interactive"] if then == "answer" else ["template"])
    now = arrive()
    if then == "answer":
        assert now["state"] == deliveries.DELIVERED
        return
    # The part that could not go is not called delivered, and goes once the phone has written again.
    assert (now["state"], now["error_code"], now["again"]) == (deliveries.FAILED, client.WINDOW_CLOSED, True)
    window("answer")
    meta.sent.clear()
    asyncio.run(deliveries.again(row["id"], {"user_id": user["id"]}))
    assert [m["type"] for m in meta.sent] == ["interactive"] and arrive()["state"] == deliveries.DELIVERED


@pytest.mark.parametrize("state,attempt,counts", [
    (deliveries.DELIVERED, 1, True), (deliveries.READ, 1, True), (deliveries.SENT, 1, False), (deliveries.FAILED, 1, False),
    (deliveries.DELIVERED, 3, False), (deliveries.SENT, 2, True)])
@pytest.mark.parametrize("now", [deliveries.WAITING, deliveries.WRITING])
def test_one_that_arrived_has_arrived_whichever_try_it_was(state, attempt, counts, now):
    """deliveries.report"""
    row = delivery(now, attempt=2, worker="w" if now == deliveries.WRITING else None)
    counts = counts and not (state == deliveries.SENT and now == deliveries.WAITING)
    assert deliveries.report(row["id"], attempt, state) is counts
    assert deliveries.get(row["id"], row["user_id"])["state"] == (state if counts else now)


@pytest.mark.parametrize("breaks", ["before the notice goes", "after"])
def test_what_breaks_off_beside_the_notice_loses_no_part(monkeypatch, meta, breaks):
    """service._send_parts"""
    monkeypatch.setenv("WHATSAPP_READY_TEMPLATE", "answer_ready")
    user, held, row = _whole()
    work()
    for part in deliveries.parts(row):
        deliveries.report(part["id"], 1, deliveries.FAILED)
    change(WhatsAppLink, WhatsAppLink.id == held["id"], last_inbound_at="2026-01-01T00:00:00Z")
    real = (client.send_notice, deliveries.ended)

    async def broken(*_):
        raise RuntimeError("the process went")
    monkeypatch.setattr(*((client, "send_notice", broken) if breaks != "after" else (deliveries, "ended", broken)))
    asyncio.run(deliveries.again(row["id"], {"user_id": user["id"]}))
    monkeypatch.setattr(client, "send_notice", real[0])
    monkeypatch.setattr(deliveries, "ended", real[1])
    assert [p["state"] for p in deliveries.parts(row)][:2] == [deliveries.WAITING] * 2
    change(WhatsAppLink, WhatsAppLink.id == held["id"], last_inbound_at=confirm.utc())
    change(Delivery, Delivery.id == row["id"], beat_at="2026-01-01T00:00:00Z")
    meta.sent.clear()
    work()
    assert [m["type"] for m in meta.sent] == ["text", "interactive"]


@pytest.mark.parametrize("name,words", [("Pile report.pdf", "The pile is 18.5 m long."), ("مواصفات.pdf", "الطول ١٨ م.")])
def test_an_answers_document_and_its_sources_are_the_pages_own(name, words):
    from docx import Document

    cited = [{"document": name, "section": "p. 4", "marker": 1}]
    assert [name in line for line in exports.cited_lines(cited)] == [True] and exports.cited_lines(None) == []
    data, file = exports.answer_as_word("Synthetic", f"# Lengths\n\n{words}", cited, "c-1")
    held = "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)
    assert file == "Lengths.docx" and words in held and name in held


@pytest.mark.parametrize("name,offer", [("Spec.pdf", "Would you like me to price the 45 m2 slab?"), ("مواصفات.pdf", "هل أسعّر البلاطة ٤٥ م٢؟")])
def test_the_file_of_a_long_answer_leaves_no_line_and_no_number_out(name, offer):
    """exports.answer_as_word, app.lib.markdown_docx.render_markdown_into_docx"""
    from docx import Document

    lines = ["Order of work:", "1. Dig.", "2. Blind.", f"The cover is 50 mm [{name}, p. 12].", "5. Pour.", "6. Cure.", f"Source: {name} p. 77", offer]
    data, _file = exports.answer_as_word("Synthetic", "\n\n".join(["## Slab", *lines]), [{"document": name, "section": "p. 4", "marker": 1}], "c-1")
    of = Document(io.BytesIO(data)).paragraphs
    held = [p.text for p in of]
    assert ("Slab", "Heading 2") in [(p.text, p.style.name) for p in of] and [line for line in held if line in lines] == lines and any(name in h and "p. 4" in h for h in held)


@pytest.mark.parametrize("line", ["Pour: 13*20*1.5 = 390 m3", "- 7*(8)*9 and 2**3**4", "| Bay | 30*20*1.5 |", "| 5\\|6 | 71 |", "(4)**2**(3) and [6]*5*[7]"])
def test_a_long_answers_file_and_the_phone_have_the_figures_and_signs_as_they_were_written(line):
    """exports.answer_as_word, render.as_text"""
    from docx import Document

    table = line.startswith("|")
    data, _file = exports.answer_as_word("Synthetic", f"Volumes\n\n| 1 | 2 |\n|---|---|\n{line}" if table else f"Volumes\n\n{line}", None, "c-1")
    made = Document(io.BytesIO(data))
    held = [[c.text for c in row.cells] for row in made.tables[0].rows][1] if table else [p.text for p in made.paragraphs]
    said = {"| Bay | 30*20*1.5 |": ["Bay", "30*20*1.5"], "| 5\\|6 | 71 |": ["5|6", "71"]}.get(line, line.removeprefix("- "))
    assert held == said if table else said in held
    assert table or line in render.as_text(line)


#: A mark between two figures that the figure holds itself says nothing of where one ends.
RUNS = [(mark, figure) for figure in ["1000.75", "SAR5.25", "٤٢٠٫٧٥", "5%", "45°", "300mm", "€1,200.50"]
        for mark in [";", "|", ",", "/", "*", " ", "-", "=", "x", "_", "+", ":", " and "] if mark not in figure]
HELD = [(mark, figure) for figure in ["12 345", "1,234,567", "-5", "$5", "(4)", "1.234.567,89"]
        for mark in [";", "/", "*", "=", "|", "x", "_", "+", " "] if mark not in figure and (mark, figure[0]) != ("+", "-")]


@pytest.mark.parametrize("mark,figure", RUNS)
@pytest.mark.parametrize("size", [64, 101, 3500])
def test_a_long_run_of_figures_is_cut_between_two_and_never_inside_one(mark, figure, size):
    """render.cut"""
    whole = "abc" + mark.join([figure] * (size * 3 // len(figure + mark) + 50))
    pieces = render.cut(whole, size)
    assert all(len(p) <= size for p in pieces) and "".join(pieces).replace(" ", "") == whole.replace(" ", "")
    assert sum(p.count(figure) for p in pieces) == whole.count(figure)


@pytest.mark.parametrize("mark,figure", HELD)
@pytest.mark.parametrize("size", [64, 101, 3500])
def test_a_figure_with_a_space_a_comma_or_a_sign_in_it_is_not_cut(mark, figure, size):
    """render.cut"""
    whole = "abc" + mark.join([figure] * (size * 3 // len(figure + mark) + 50))
    pieces = render.cut(whole, size)
    assert all(len(p) <= size for p in pieces) and sum(p.count(figure) for p in pieces) == whole.count(figure)


@pytest.mark.parametrize("line", [
    "10%*$5,000 + 20%*$6,000 = $1,700", "5%*20%*$1000", "12'*8'*$5", "10%**$5 + 20%**$6", '6"*4"*2', "45°*2*3°",
    "-5*-6*-7", "€5*€6*€7", "5m*6m*7m = 210 m3", "| Bay | 10%*$5,000 + 20%*$6,000 |"])
def test_a_sum_with_signs_beside_its_stars_is_sent_as_it_was_written(line):
    """render.as_text, markdown_docx.strip_inline_markdown, exports.answer_as_word"""
    from docx import Document

    from app.lib.markdown_docx import strip_inline_markdown

    table = line.startswith("|")
    sum_ = line.split("|")[2].strip() if table else line
    assert strip_inline_markdown(sum_) == sum_
    assert sum_ in render.as_text(f"| 1 | 2 |\n|---|---|\n{line}" if table else line)
    data, _file = exports.answer_as_word("Synthetic", f"Sums\n\n| 1 | 2 |\n|---|---|\n{line}" if table else f"Sums\n\n{line}", None, "c-1")
    made = Document(io.BytesIO(data))
    held = [c.text for c in made.tables[0].rows[1].cells] if table else [p.text for p in made.paragraphs]
    assert sum_ in held


@pytest.mark.parametrize("line,said", [
    ("**Total**: 5%", "*Total*: 5%"), ("is **$5,000**.", "is *$5,000*."), ("**5%** of **$6**", "*5%* of *$6*"),
    ("(**C40**) and \"**q**\"", "(*C40*) and \"*q*\""), ("**A**/**B**=**5**", "*A*/*B*=*5*"),
    ("The retention is **5%**[1].", "The retention is *5%*[1]."), ("**5%**،", "*5%*،"), ("**5%**؛ **6%**؟", "*5%*؛ *6%*؟"),
    ("غرامة التأخير **0.1%**، والمدة **420** يومًا.", "غرامة التأخير *0.1%*، والمدة *420* يومًا."), ("**5%**+**6%**", "*5%*+*6%*"),
    ("≈**$5** and ±**5%**", "≈*$5* and ±*5%*"), ("و**5 m3**؛ ثم **12'**→**45°**", "و*5 m3*؛ ثم *12'*→*45°*"),
    ("**net**: 10%*$5 and L*W*H, 5m*6m*7m", "*net*: 10%*$5 and L*W*H, 5m*6m*7m")])
def test_bold_beside_a_sign_is_still_bold_on_the_phone(line, said):
    """render.as_text, markdown_docx.strip_inline_markdown"""
    from app.lib.markdown_docx import strip_inline_markdown

    assert render.as_text(line) == said
    assert strip_inline_markdown(line) == line.replace("**", "")


APART = {
    "SAR 1,248": ", ".join(f"SAR {1000 + n},{n % 900 + 100}" for n in range(1200)), "1387 mm": ", ".join(f"{1000 + n} mm" for n in range(1500)),
    "51 %": ", ".join(f"{n % 90 + 10} %" for n in range(2500)), "₹1581": "+".join(f"₹{1000 + n}" for n in range(1800)),
    "1436 mm 1437 mm": " ".join(f"{1000 + n} mm" for n in range(1500)), "SAR 1388 SAR 1389": " ".join(f"SAR {1000 + n}" for n in range(1500)),
    "1317 ريال": "، ".join(f"{1000 + n} ريال" for n in range(1500)), "$ 184.50": "; ".join(f"{n} m² at $ {n}.50" for n in range(900)),
    "- 514": ", ".join(f"- {n}" for n in range(2000)), "﷼ 1500": "; ".join(f"﷼ {1000 + n}" for n in range(1500)),
}
#: One figure with its currency or unit a space away, as each of the runs above writes it.
_WHOLE = re.compile(r"SAR \d+,\d+|SAR \d+|\d+ mm|\d+ %|₹\d+|\d+ ريال|\d+ m²|\$ \d+\.50|- \d+|﷼ \d+")


@pytest.mark.parametrize("run", sorted(APART))
@pytest.mark.parametrize("size", [64, 257, render.SIZE])
def test_a_figure_is_not_parted_from_a_currency_or_a_unit_a_space_away(run, size):
    """render.cut"""
    whole = "Payments: " + APART[run]
    pieces = render.cut(whole, size)
    assert all(len(p) <= size for p in pieces) and len(pieces) > 2
    assert sum(len(_WHOLE.findall(p)) for p in pieces) == len(_WHOLE.findall(whole))


#: Ways to write a quantity, and what may stand between two of them. The rule knows none of them: it reads words and figures.
FORMS = ["{}", "{}€", "$ {}", "$-{}", "-{}", "SAR {}", "SAR -{}", "SAR{}", "US${}", "Rs. {}", "{} mm", "{}mm", "{} m3", "{} m²", "{} kN/m²",
         "{}°C", "{} °C", "{} %", "{}%", "{}'", '{}"', "({})", "{} ريال", "1,{}", "{}.25", "{} 248", "٤{}٫٥", "*{}* mm", "SAR *{}*", "≈ {}",
         "± {}", "{} m/s", "AED {}/m2", "{} no."]
JOINS = [" ", ", ", "; ", " and ", "+", "-", "*", "/", "=", "x", "_", "|", ";", ",", " + ", " x ", " - ", " / ", " = "]
SIZES = [64, 75, 101, render.SIZE]
#: Text that can be read in two ways; each has its own test below.
TWO_WAYS = {("{} 248", " "), ("{} 248", ","), ("*{}* mm", "*")}


def _cut(form: str, join: str, size: int) -> tuple[list[str], list[str]]:
    """The pieces of a run of quantities, with nothing lost, and the quantities that a piece's end parted."""
    each = [form.format(300 + n % 600) for n in range(size * 5 // (2 * len(form.format(300) + join)) + 20)]
    whole = "Sum: " + join.join(each)
    pieces = render.cut(whole, size)
    assert len(pieces) > 2 and max(map(len, pieces)) <= size and "".join(pieces).replace(" ", "") == whole.replace(" ", "")
    ends, at = set(), 0
    for piece in pieces[:-1]:
        at = whole.index(piece, at) + len(piece)
        ends.add(at)
    parted, at = [], len("Sum: ")
    for one in each:
        parted += [one] if ends & set(range(at + 1, at + len(one))) else []
        at += len(one) + len(join)
    return pieces, parted


@pytest.mark.parametrize("form", FORMS)
def test_a_message_ends_between_two_quantities_and_not_inside_one(form):
    """render.cut, render._end, render._quantities, render._kinds"""
    assert {(join, size): parted for join in JOINS for size in SIZES
            if (form, join) not in TWO_WAYS and (parted := _cut(form, join, size)[1])} == {}


@pytest.mark.parametrize("ways,sizes,runs", [(set(), 4, 2584), (TWO_WAYS, 1, 643)])
def test_the_sweep_holds_each_way_to_write_a_quantity_with_each_join_at_each_size(ways, sizes, runs):
    """render.cut: 34 x 19 x 4 runs, and the pairings that can be read in one way only"""
    held = {(form, join, size) for form in FORMS for join in JOINS for size in SIZES[:sizes] if (form, join) not in ways}
    assert (len(FORMS), len(JOINS), len(SIZES), len(held)) == (34, 19, 4, runs)


def _figures_are_whole(pieces: list[str]) -> bool:
    return all(300 <= int(n) < 900 or n == "248" for piece in pieces for n in re.findall(r"\d+", piece))


@pytest.mark.parametrize("size", SIZES)
def test_two_quantities_with_nothing_between_may_be_cut_between_them(size):
    """render.cut: "*300* mm**301* mm", where a star can be a sign or a mark of bold"""
    pieces, _parted = _cut("*{}* mm", "*", size)
    assert _figures_are_whole(pieces) and all(re.search(r" mm\*+$", p) for p in pieces[:-1])


@pytest.mark.parametrize("size", SIZES)
def test_figures_with_only_spaces_between_may_be_cut_at_one_of_them(size):
    """render.cut: "300 248 301 248", four figures or two"""
    pieces, _parted = _cut("{} 248", " ", size)
    assert _figures_are_whole(pieces) and all(re.match(r"\d{3}\b", p) for p in pieces[1:])


@pytest.mark.parametrize("size", SIZES)
def test_figures_with_a_space_or_a_comma_between_may_be_cut_at_one_of_them(size):
    """render.cut: "300 248,301 248", where "248,301" can be one figure"""
    pieces, _parted = _cut("{} 248", ",", size)
    assert _figures_are_whole(pieces) and all(re.match(r"\d{3}\b", p) for p in pieces[1:])


@pytest.mark.parametrize("size", SIZES)
def test_a_word_between_two_figures_goes_with_the_second_where_the_first_has_its_own(size):
    """render.cut: "Rs. 300 Rs. 301", and "300 KN 301 KN" the other way round"""
    pieces, parted = _cut("Rs. {}", " ", size)
    assert parted == [] and all(p.startswith("Rs. ") for p in pieces[1:])
    pieces, parted = _cut("{} KN", " ", size)
    assert parted == [] and all(p.endswith(" KN") for p in pieces)


@pytest.mark.parametrize("size", SIZES)
def test_an_x_between_two_quantities_ends_the_first_message(size):
    """render.cut: "*300* mmx*301* mm\""""
    pieces, parted = _cut("*{}* mm", "x", size)
    assert parted == [] and all(p.endswith(" mmx") for p in pieces[:-1])


@pytest.mark.parametrize("size,prose", [(size, prose) for size in range(60, 110, 7) for prose in [
    "The retention under clause 14.3 is 5 % of SAR 1,250,000 until 42 days after taking over and the cover is 50 mm at 20 °C ",
    "about 16 mm at 200 mm centres giving 5.03 cm2 per m for a cost of $ 5.20 per kg or US$ 1,300 per m3 ",
    "UPVC 110 mm pipe then 10-12 mm and 14-16 mm of gravel ", "القيمة ٤٢٠٫٧٥ ريال والمدة ٤٢ يومًا "]])
def test_in_prose_a_message_ends_between_two_words_and_not_beside_a_figure(size, prose):
    """render.cut, render._quantities"""
    pieces = render.cut(prose * 12, size)
    assert " ".join(pieces) == (prose * 12).strip() and len(pieces) > 2
    for one, following in zip(pieces, pieces[1:]):
        last, first = one.split()[-1], following.split()[0]
        assert not (last[-1].isdecimal() and last[0].isdecimal()) and not first[0].isdecimal(), (last, first)


@pytest.mark.parametrize("text,ends", [
    ("5 mm 6 mm", ([], [5], [], [])), ("SAR 5 SAR 6", ([], [6], [], [])), ("5+6", ([], [], [2], [])), ("5x6", ([], [], [2], [])),
    ("5 + 6", ([], [4], [], [])), ("5+$ 6", ([], [2], [], [])), ("5m6m", ([], [], [], [2])), ("the long way", ([4, 9], [], [], [])),
    ("12 345", ([], [], [], [])), ("1,234 345", ([], [6], [], [])), ("5 m2 and 6 m2", ([5], [], [], [])), ("5 %+6 %", ([], [3], [], [])),
    ("5SAR6", ([], [], [1], [])), ("Rs735+Rs736", ([], [], [6], [])), ("is 5 of the", ([8], [], [], []))])
def test_where_a_piece_may_end(text, ends):
    """render._quantities, render._beside, render._kinds"""
    assert render._quantities(text) == ends


@pytest.mark.parametrize("arrived_as", [deliveries.SENT, deliveries.READ])
@pytest.mark.parametrize("words,kinds", [("It is 42 days.", 2), ("S-104 is late. " * 600, 3)])
def test_an_answer_of_which_only_the_notice_arrived_did_not_arrive(monkeypatch, meta, arrived_as, words, kinds):
    """service._send_parts, service._may_go_again"""
    monkeypatch.setenv("WHATSAPP_READY_TEMPLATE", "answer_ready")
    user = person()
    project = project_of(user)
    sender = connected(user, project)
    change(WhatsAppLink, WhatsAppLink.user_id == user["id"], last_inbound_at="2026-01-01T00:00:00Z")
    row, auth = to_deliver(user, project, words), {"user_id": user["id"]}
    work()
    (notice,) = [p for p in deliveries.parts(row) if p["part"] == service.NOTICE]
    deliveries.report(notice["id"], 1, arrived_as)
    now = deliveries.get(row["id"], user["id"])
    assert (now["state"], now["error_code"]) == (deliveries.FAILED, client.WINDOW_CLOSED)
    with pytest.raises(deliveries.NotNow):  # a second notice says nothing new
        asyncio.run(deliveries.again(row["id"], auth))
    assert len(meta.to(sender)) == 1 and deliveries.get(row["id"], user["id"]) == now
    change(WhatsAppLink, WhatsAppLink.user_id == user["id"], last_inbound_at=confirm.utc())
    asyncio.run(deliveries.again(row["id"], auth))
    assert len(meta.to(sender)) == 1 + len(deliveries.parts(row)) - 1 >= kinds
    for part in deliveries.parts(row):
        deliveries.report(part["id"], part["attempt"], deliveries.READ)
    assert deliveries.get(row["id"], user["id"])["state"] == deliveries.READ


@pytest.mark.parametrize("tail,shown", [("1234", "WhatsApp, the phone ending 1234"), (None, "WhatsApp")])
def test_the_place_an_answer_goes_to_is_the_phone_in_use(tail, shown):
    """service._place"""
    user, _project, held = phone()
    change(WhatsAppLink, WhatsAppLink.id == held["id"], shown_tail=tail)
    assert service._place(user["id"]) == deliveries.Place("whatsapp", held["id"], shown, "WhatsApp")
    change(WhatsAppLink, WhatsAppLink.id == held["id"], state=store.PENDING)
    assert service._place(user["id"]) is None is service._place(person()["id"])


@pytest.mark.parametrize("code,told", [(client.NO_TOKEN, True), (client.NO_PAYMENT, True), (client.WINDOW_CLOSED, False)])
def test_an_admin_is_told_what_whatsapp_refused_last(web, code, told):
    """whatsapp._trouble: what only the owner of the number can put right"""
    admin, user = person("admin"), person()
    project = project_of(user)
    connected(user, project)
    row = to_deliver(user, project, "It is 42 days.")
    at = "2099-01-01T00:00:00+00:00"
    change(Delivery, Delivery.id == row["id"], state=deliveries.FAILED, error_code=code, updated_at=at)
    said = web.get("/v1/whatsapp", headers=signed_in(admin)).json()["trouble"]
    assert (said == {"reason": service.WORDS[code], "at": at}) is told
    assert "trouble" not in web.get("/v1/whatsapp", headers=signed_in(user)).json() and (door._trouble() == said)


@pytest.mark.parametrize("case,code", [
    ("item_gone", service.NO_ITEM),          # a timed result whose run is gone
    ("window_closed", client.WINDOW_CLOSED),  # 24h over and no approved template
    ("ok", None),                             # the item still sends and the window is open
])
def test__may_go_stops_a_timed_result_or_a_shut_window_and_passes_a_live_one(monkeypatch, case, code):
    """service._may_go"""
    user, held, row = _whole()
    if case == "item_gone":
        row = dict(row, key=f"gone-run:whatsapp:{held['id']}")  # not this message: a timed run, now gone
    if case == "window_closed":
        monkeypatch.delenv("WHATSAPP_READY_TEMPLATE", raising=False)
        change(WhatsAppLink, WhatsAppLink.id == held["id"], last_inbound_at="2026-01-01T00:00:00Z")

    async def go():
        return await service._may_go(row, await service._user_of(user["id"]))

    if code is None:
        assert asyncio.run(go())["id"] == held["id"]
    else:
        with pytest.raises(deliveries.NotNow) as raised:
            asyncio.run(go())
        assert raised.value.code == code
