"""Connecting a phone on WhatsApp (app/core/whatsapp/service.py): what comes in
through the webhook and what goes out. Meta is a server on this machine; the
webhook, the loop and the store are the real ones."""
from __future__ import annotations

import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from app.core import deliveries, features, users
from app.core.models import Delivery, WhatsAppInbound, WhatsAppLink, WhatsAppStranger
from app.core.whatsapp import client, service, store
from tests import meta_on_this_machine as wa
from tests._fixture_values import PASSWORD
from tests.whatsapp_people import (QUESTIONS, arrived, change, connected, kept, person, phone, rows_of)  # noqa: F401 -- kept is a fixture
from tests.whatsapp_steps import meta, on, signed_in, web, work  # noqa: F401 -- fixtures

pytestmark = pytest.mark.usefixtures("on")


@pytest.mark.parametrize("what", ["used", "expired", "guessed", "not me"])
def test_a_code_that_does_not_work_gets_the_fixed_reply_and_connects_nobody(web, meta, what):
    user, sender = person(), f"P.{os.urandom(4).hex()}"
    code = store.new_code(user["id"], users.password_fingerprint(user), "UTC")
    if what == "used":
        wa.post(web, wa.message("P.first", text=code))
    elif what == "expired":
        change(WhatsAppLink, WhatsAppLink.user_id == user["id"], code_expires_at="2020-01-01T00:00:00Z")
    elif what == "guessed":
        code = "ABCDE-FGHJK"
    wa.post(web, wa.message(sender, text=code))
    work()
    if what == "not me":
        (asked,) = meta.to(sender)
        wa.post(web, wa.message(sender, button=wa.buttons(asked)["Not me"]))
        work()
        assert store.link_of(user["id"]) is None
    assert wa.words(meta.to(sender)[-1]) == service._fixed_reply() and not store.connect(user["id"])
    assert all(r["wa_user_id"] != sender for r in rows_of(WhatsAppLink))


@pytest.mark.parametrize("what", ["number", "moved", "password"])
def test_a_changed_number_or_password_suspends_the_phone(web, meta, what):
    user = person()
    sender = connected(user)
    if what == "password":
        users.set_password(user["id"], "another-" + PASSWORD)
        user = users.get_user_by_id(user["id"])
        wa.post(web, wa.message(sender, text=QUESTIONS[0]))
    elif what == "number":
        wa.post(web, wa.message(sender, text=QUESTIONS[0], phone="971509999999"))
    else:
        wa.post(web, wa.message(sender, type="system", system={"type": "user_changed_user_id"}))
    work(looks=2)
    assert store.link_of(user["id"])["state"] == "suspended"
    assert web.get("/v1/whatsapp", headers=signed_in(user)).json()["state"] == "suspended"
    assert [wa.words(m) for m in meta.to(sender)] == ([] if what == "moved" else [service._fixed_reply()])


@pytest.mark.parametrize("words", ["ten times a secret word", "سؤال من شخص غريب"])
def test_an_unknown_sender_gets_one_reply_that_day_and_nothing_of_theirs_is_kept(web, meta, caplog, words):
    sender = f"P.{os.urandom(4).hex()}"
    now = datetime(2026, 3, 2, 6, tzinfo=timezone.utc)
    messages = [wa.message(sender, text=f"{words} {n}") for n in range(10)]
    everything = [m for m in messages for _ in range(3)]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda m: service.take_in(wa.payload([m]), now), everything))
    work(lambda: now)
    service.take_in(wa.payload(messages), now)  # after a restart, again
    work(lambda: now)
    assert [wa.words(m) for m in meta.to(sender)] == [service._fixed_reply()]
    kept = json.dumps([rows_of(t) for t in (WhatsAppInbound, WhatsAppStranger, Delivery)], default=str, ensure_ascii=False)
    assert words not in kept and words not in caplog.text and sender not in kept and sender not in caplog.text
    assert wa.number_of(sender) not in kept and all(r["reply_to_enc"] is None for r in rows_of(WhatsAppInbound))
    service.take_in(wa.payload([wa.message(sender, text="tomorrow")]), now + timedelta(days=1))
    work(lambda: now + timedelta(days=1))
    assert len(meta.to(sender)) == 2


@pytest.mark.parametrize("most", [2, 5])
def test_many_unknown_senders_stop_at_the_total_of_the_day(monkeypatch, web, meta, most):
    monkeypatch.setenv("WHATSAPP_UNKNOWN_REPLIES_PER_DAY", str(most))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda n: wa.post(web, wa.message(f"P.many{n}", text="hello")), range(most + 4)))
    work()
    assert len(meta.sent) == most == len(rows_of(WhatsAppStranger))


@pytest.mark.parametrize("silent,state", [(timedelta(minutes=1), "running"), (timedelta(minutes=5), "done")])
def test_a_process_that_died_over_the_fixed_reply_sends_no_second_one(web, meta, silent, state):
    message = wa.message("P.died", text="hello")
    wa.post(web, message)
    store.move(store.about(message["id"]), store.NEW, state=store.RUNNING)
    work(lambda: datetime.now(timezone.utc) + silent)
    (row,) = rows_of(WhatsAppInbound)
    assert row["state"] == state and meta.sent == [] and (row["reply_to_enc"] is None) is (state == "done")


@pytest.mark.parametrize("hours,replies", [(1, 1), (20, 0)])
def test_a_fixed_reply_that_could_not_go_on_its_day_does_not_go_on_the_next(web, meta, hours, replies):
    """service.look: one reply a day, also after a stop of the server"""
    came = datetime.now(timezone.utc).replace(hour=12, minute=0)
    store.receive({"id": "late", "sender": "P.late", "kind": store.TEXT, "words": "hello", "moved": False}, "", service.today(came), 100, came)
    work(lambda: came + timedelta(hours=hours))
    (row,) = rows_of(WhatsAppInbound)
    assert len(meta.sent) == replies and (row["state"], row["reply_to_enc"]) == (store.DONE, None)


@pytest.mark.parametrize("times", [1, 2])
def test_a_message_waits_while_the_database_is_away(monkeypatch, meta, caplog, times):
    """service._serve"""
    from sqlalchemy.exc import OperationalError

    _user, _project, held = phone()
    row, real, faults = arrived(held, "", kind=store.OTHER), deliveries.add, []

    def add(made):
        if len(faults) < times:
            faults.append(1)
            raise OperationalError("INSERT", {"id": "P.not-told"}, Exception("away"))
        return real(made)
    monkeypatch.setattr(deliveries, "add", add)
    work(looks=times)
    assert meta.sent == [] and store.inbound(WhatsAppInbound.message_id == row["message_id"])[0]["state"] == store.NEW
    work()
    assert len(meta.to(held["wa_user_id"])) == 1 and "P.not-told" not in caplog.text
    assert store.inbound(WhatsAppInbound.message_id == row["message_id"])[0]["state"] == store.DONE


@pytest.mark.parametrize("first,second,state", [("connect", "notme", None), ("notme", "connect", None), ("connect", "connect", "claimed")])
def test_each_press_sees_what_the_one_before_it_did(meta, first, second, state):
    """service._serve: the link is read again for each row"""
    user = person()
    code = store.new_code(user["id"], users.password_fingerprint(user), "")
    store.receive({"id": "m0", "sender": "P.quick", "kind": store.TEXT, "words": code, "moved": False}, "", "2026-03-02", 100)
    held = store.link_of(user["id"])
    work()
    for nth, press in enumerate((first, second), 1):
        store.receive({"id": f"m{nth}", "sender": "P.quick", "kind": store.BUTTON, "words": f"{press}:{held['id']}", "moved": False},
                      "", "2026-03-02", 100)
    work()
    left = store.link_of(user["id"])
    assert (left and left["state"]) == state
    store.unlink(user["id"])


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
    user, sender = person(), f"P.{os.urandom(4).hex()}"
    code = store.new_code(user["id"], users.password_fingerprint(user), "UTC")
    wa.post(web, wa.message(sender, text=code))
    meta.reply = lambda m: None if wa.buttons(m) else how if how in (None, "lost") else wa.refusal(how)
    work()
    wa.post(web, wa.message(sender, button=wa.buttons(meta.to(sender)[0])["Not me"]))
    work()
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


@pytest.mark.parametrize("pressed,late,ends", [("connect", 0, store.CLAIMED), ("connect", 60, None), ("notme", 0, None),
                                               ("connect:another", 0, store.PENDING)])
def test_what_the_phone_says_before_it_is_connected(meta, pressed, late, ends):
    user = person()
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


@pytest.mark.parametrize("keys,ran", [(("a", "a"), ["a"]), (("a", "b"), ["a", "b"])])
def test_what_is_still_at_work_is_not_started_a_second_time(keys, ran):
    """service._start"""
    began, held = [], {}

    async def work(key):
        began.append(key)
        await asyncio.sleep(0)

    async def go():
        for key in keys:
            service._start(held, key, work(key))
        await asyncio.gather(*held.values())
        await asyncio.sleep(0)
    asyncio.run(go())
    assert began == ran and held == {}


@pytest.mark.parametrize("host", ["https://shovel.example", "https://other.example"])
def test_the_fixed_reply_names_the_page_to_connect_on(monkeypatch, host):
    """service.site, service._fixed_reply"""
    monkeypatch.setenv("PUBLIC_BASE_URL", host)
    assert service.site() == host and f" at {host}, open WhatsApp there" in service._fixed_reply()


@pytest.mark.parametrize("where", ["_serving", "_replying"])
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


@pytest.mark.parametrize("what,words_back", [("code", "already connected to an account"), ("image", "I can read text here")])
def test_a_connected_phone_is_answered_once_in_words(web, meta, caplog, what, words_back):
    """service._serve, service._quick, service._tell"""
    user, _project, held = phone()
    text = f"Connect {store.new_code(person()['id'], 'mark', '')}" if what == "code" else QUESTIONS[0]
    came = wa.message(held["wa_user_id"], text=text) if what == "code" else wa.message(held["wa_user_id"], type="image")
    for _ in range(2):
        wa.post(web, came)
        work(looks=2)
    (said,) = meta.to(held["wa_user_id"])
    assert words_back in wa.words(said) and store.link(held["id"])["turn_owner"] is None and "broke off" not in caplog.text
    assert [(r["state"], r["body_enc"]) for r in store.inbound(WhatsAppInbound.message_id == store.about(came["id"]))] == [(store.DONE, None)]
    (row,) = deliveries.rows(Delivery.user_id == user["id"])
    assert (row["state"], row["outside_id"]) == (deliveries.WRITING, "wamid.out1") and said["biz_opaque_callback_data"] == f"{row['id']}:1"
    service.take_in(wa.payload(statuses=[wa.report(f"{row['id']}:1", "read"), wa.report("x", "read"), wa.report(f"{row['id']}:1", "seen")]))
    assert deliveries.get(row["id"], user["id"])["state"] == deliveries.READ


@pytest.mark.parametrize("how,state,code", [
    ("lost", deliveries.WRITING, None), (131042, deliveries.FAILED, client.NO_PAYMENT), (131056, deliveries.FAILED, client.TOO_FAST)])
def test_a_message_that_did_not_go_is_kept_as_it_ended(meta, how, state, code):
    """service._go, service._tell"""
    user, _project, held = phone()
    tries = []
    meta.reply = lambda m: tries.append(1) or (how if how == "lost" else wa.refusal(how))
    for _ in range(2):
        assert not asyncio.run(service._tell(held, "about", service._text("Hello.")))
    (row,) = deliveries.rows(Delivery.user_id == user["id"])
    assert (row["state"], row["error_code"], len(tries)) == (state, code, 3 if code == client.TOO_FAST else 1)
    meta.reply = None
    assert asyncio.run(service._tell(held, "another", service._text("Hello."))) and asyncio.run(service._tell(held, "another", None))


@pytest.mark.parametrize("fault", [RuntimeError("could not be made"), ValueError("no such thing")])
def test_a_message_that_broke_off_holds_up_nothing(monkeypatch, meta, caplog, fault):
    """service._go, service._serve"""
    user, _project, held = phone()
    for _ in QUESTIONS:
        arrived(held, "", kind=store.OTHER)
    real, broken = service._text, []

    def text(said):
        async def breaks(_to, _mark):
            raise fault
        return real(said) if broken else broken.append(1) or breaks
    monkeypatch.setattr(service, "_text", text)
    work()
    assert len(meta.to(held["wa_user_id"])) == 1 and "broke off" in caplog.text and "wamid." not in caplog.text
    assert f"{type(fault).__name__}: {fault}" in caplog.text
    assert sorted(r["state"] for r in deliveries.rows(Delivery.user_id == user["id"])) == [deliveries.WAITING, deliveries.WRITING]


@pytest.mark.parametrize("workers", [2, 3])
def test_a_phone_another_process_serves_is_left_to_it(meta, workers):
    """service.look"""
    _user, _project, held = phone()
    arrived(held, "", kind=store.OTHER)
    now = datetime.now(timezone.utc)
    assert store.take_lease(held["id"], "another", now)
    work(looks=workers)
    assert meta.sent == []
    work(lambda: now + timedelta(minutes=4))
    assert len(meta.sent) == 1


@pytest.mark.parametrize("value,number", [("7", 7), ("", 100), ("many", 100), ("-3", 0)])
def test_a_setting_that_is_no_number_is_not_used(monkeypatch, value, number):
    monkeypatch.setenv("WHATSAPP_UNKNOWN_REPLIES_PER_DAY", value)
    assert service._number("WHATSAPP_UNKNOWN_REPLIES_PER_DAY", 100) == number


@pytest.mark.parametrize("raw,read", [
    ({"id": "m", "from": "97150", "timestamp": "1772431200"}, ("P.book", store.OTHER, "", False, "97150")),
    ({"id": "m", "from_user_id": "P.1", "from": "name", "timestamp": "soon", "type": "interactive",
      "interactive": {"list_reply": {"id": "x:1"}}}, ("P.1", store.BUTTON, "x:1", False, "")),
    ({"id": "m", "from": "1", "type": "system", "system": {"type": "user_changed_number"}}, ("", store.OTHER, "", True, "1")),
    ({"id": "m", "from": "1", "type": "text", "text": "not an object"}, ("", store.OTHER, "", False, "1"))])
def test_metas_message_is_read_whatever_is_missing(raw, read):
    """service._message, service._part, service._list"""
    said, number = service._message(raw, {"97150": {"user_id": "P.book"}})
    assert (said["sender"], said["kind"], said["words"], said["moved"], number) == read
    assert (said["sent"] is not None) is (raw.get("timestamp") == "1772431200")
    assert service._list({"a": [1, {"b": 2}], "c": "no"}, "a") == [{"b": 2}] and service._list({"c": "no"}, "c") == []
