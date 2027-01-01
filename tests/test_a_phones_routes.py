"""The page's and Meta's addresses (app/routers/whatsapp.py), one request at a time."""
from __future__ import annotations

import asyncio
import time
import json
import logging
import os
from urllib.parse import quote, unquote

import pytest
from sqlalchemy.exc import IntegrityError, OperationalError

from app.core import deliveries, features, users
from app.core.db import SessionLocal
from app.core.models import Delivery, WhatsAppInbound, WhatsAppLink, WhatsAppStranger
from app.core.whatsapp import client, service, store
from app.routers import whatsapp as door
from tests import meta_on_this_machine as wa
from tests._dev_key import DEV_KEY
from tests._fixture_values import PASSWORD
from tests._routes import served
from tests.whatsapp_people import QUESTIONS, change, connected, kept, person, phone, project_of, rows_of  # noqa: F401 -- kept is a fixture
from tests.whatsapp_steps import delivery, meta, on, signed_in, to_deliver, web, work  # noqa: F401 -- fixtures

pytestmark = pytest.mark.usefixtures("on")


@pytest.mark.parametrize("function,method,path,asks", [
    (door.webhook_check, "GET", "/v1/whatsapp/webhook", door._on),
    (door.webhook, "POST", "/v1/whatsapp/webhook", door._on),
    (door.read, "GET", "/v1/whatsapp", door._connected),
    (door.choose_project, "PATCH", "/v1/whatsapp", door._connected),
    (door.read_project, "GET", "/v1/projects/{project_id}/whatsapp", door._connected),
    (door.allow_project, "PUT", "/v1/projects/{project_id}/whatsapp", door._connected),
    (door.begin, "POST", "/v1/whatsapp/link", door._connected),
    (door.finish, "POST", "/v1/whatsapp/link/confirm", door._connected),
    (door.disconnect, "DELETE", "/v1/whatsapp/link", door._connected),
    (door.list_deliveries, "GET", "/v1/deliveries", door._of_deliveries),
    (door.read_delivery, "GET", "/v1/deliveries/{delivery_id}", door._of_deliveries),
    (door.send_again, "POST", "/v1/deliveries/{delivery_id}/again", door._of_deliveries)])
def test_each_route_is_where_it_is_asked_for_and_asks_who_is_there(function, method, path, asks):
    from app.main import app

    assert served(app, function) == (method, path, {asks})


@pytest.mark.parametrize("method,allowed", [("jwt", True), ("api_key", False)])
def test_a_key_has_no_phone_and_off_is_not_there(monkeypatch, method, allowed):
    auth = {"user_id": "u", "auth_method": method}
    if allowed:
        assert asyncio.run(door._person(auth)) is auth is asyncio.run(door._connected(None, auth))
    else:
        with pytest.raises(door.HTTPException) as stop:
            asyncio.run(door._person(auth))
        assert stop.value.status_code == 403
    monkeypatch.setenv("WHATSAPP_ENABLED", "false")
    with pytest.raises(door.HTTPException) as stop:
        door._on()
    assert stop.value.status_code == 404
    assert not features.on("whatsapp")


@pytest.mark.parametrize("ends", ["password", "none"])
def test_the_page_reads_how_the_phone_stands(ends):
    user, project, held = phone()
    shown = door._shown(user["id"])
    assert shown == {"state": "active", "phone_ending": "1234", "code_expires_at": None, "project_id": project,
                     "projects": [{"id": project, "name": "Synthetic"}]}
    if ends == "password":
        users.set_password(user["id"], "another-" + PASSWORD)
    assert door._shown(user["id"])["state"] == ("suspended" if ends == "password" else "active")
    assert door._shown("nobody") == {"state": None, "phone_ending": None, "code_expires_at": None, "project_id": None, "projects": []}


@pytest.mark.parametrize("missing", ["WHATSAPP_ASK_ENABLED", *features.get("whatsapp").needs])
def test_with_asking_off_the_number_takes_messages_in_and_nothing_else_is_there(web, meta, monkeypatch, missing):
    """door._asking, store.receive"""
    user = person("admin")
    mine = connected(user)
    monkeypatch.delenv(missing)
    head = signed_in(user)
    assert web.get("/v1/whatsapp/webhook", params={"hub.mode": "subscribe", "hub.verify_token": "asked-by-the-test",
                                                   "hub.challenge": "7"}).status_code == 200
    for sender in (mine, "P.unknown"):  # the first is the user's connected phone, the second nobody's
        assert wa.post(web, wa.message(sender, text="hello")).status_code == 200
    work()
    assert meta.sent == []  # no answer, and no fixed reply to an unknown sender
    for method, path, body in [("get", "/v1/whatsapp", None), ("patch", "/v1/whatsapp", {"project_id": "p"}),
                               ("get", "/v1/projects/p/whatsapp", None), ("put", "/v1/projects/p/whatsapp", {"allowed": True}),
                               ("post", "/v1/whatsapp/link", {}), ("delete", "/v1/whatsapp/link", None),
                               ("post", "/v1/whatsapp/link/confirm", {})]:
        reply = getattr(web, method)(path, headers=head, **({"json": body} if body is not None else {}))
        assert reply.status_code == 404, path


@pytest.mark.parametrize("missing", ["WHATSAPP_ENABLED", *features.get("whatsapp_line").needs])
def test_off_or_with_one_setting_missing_there_is_nothing(web, monkeypatch, missing):
    user = person("admin")
    connected(user)
    monkeypatch.delenv(missing)
    head = signed_in(user)
    assert wa.post(web, wa.message("P.1", text="hello")).status_code == 404
    assert web.get("/v1/whatsapp/webhook").status_code == 404
    for method, path, body in [("get", "/v1/whatsapp", None), ("patch", "/v1/whatsapp", {"project_id": "p"}),
                               ("get", "/v1/projects/p/whatsapp", None), ("put", "/v1/projects/p/whatsapp", {"allowed": True}),
                               ("post", "/v1/whatsapp/link", {}), ("delete", "/v1/whatsapp/link", None),
                               ("post", "/v1/whatsapp/link/confirm", {})]:
        reply = getattr(web, method)(path, headers=head, **({"json": body} if body is not None else {}))
        assert reply.status_code == 404, path


@pytest.mark.parametrize("asked,status", [("asked-by-the-test", 200), ("something else", 403), ("", 403)])
def test_meta_checks_the_address_once(web, asked, status):
    reply = web.get("/v1/whatsapp/webhook", params={"hub.mode": "subscribe", "hub.verify_token": asked, "hub.challenge": "778"})
    assert reply.status_code == status and (reply.text == "778") is (status == 200)


@pytest.mark.parametrize("question", QUESTIONS)
def test_only_what_meta_signed_for_our_number_is_stored(web, question):
    message = wa.message("P.stranger", text=question)
    assert wa.post(web, message, secret="another").status_code == 401
    assert web.post("/v1/whatsapp/webhook", content=b"{}").status_code == 401
    assert wa.post(web, message, number="999").status_code == 200
    service.take_in(wa.payload([message], account="another"))  # our number, not our account
    body = b" " * (3 * 1024 * 1024 + 1)
    assert web.post("/v1/whatsapp/webhook", content=body, headers=wa.signed(body)).status_code == 413
    assert rows_of(WhatsAppInbound) == [] and rows_of(WhatsAppStranger) == []


@pytest.mark.parametrize("zone,shown", [("Asia/Dubai", "Asia/Dubai"), ("Mars/Base", "")])
def test_a_phone_is_connected_only_when_both_sides_said_yes(web, meta, zone, shown):
    user, sender = person(), f"P.{os.urandom(4).hex()}"
    head = signed_in(user)
    begun = web.post("/v1/whatsapp/link", json={"time_zone": zone}, headers=head).json()
    assert begun["url"].startswith("https://wa.me/97140000000?text=Connect%20") and begun["minutes"] == 10
    assert begun["code"] not in json.dumps(rows_of(WhatsAppLink), default=str)
    assert web.post("/v1/whatsapp/link/confirm", headers=head).status_code == 409
    wa.post(web, wa.message(sender, text=f"Connect {begun['code']}"))
    work()
    (asked,) = meta.to(sender)
    name, host = user["email"].split("@")
    assert f"{name[0]}***@{host}?" in wa.words(asked) and name not in wa.words(asked)
    assert web.post("/v1/whatsapp/link/confirm", headers=head).status_code == 409  # the phone has not said yes
    wa.post(web, wa.message(sender, button=wa.buttons(asked)["Connect"]))
    work()
    assert web.get("/v1/whatsapp", headers=head).json()["state"] == "claimed"
    assert web.post("/v1/whatsapp/link/confirm", headers=signed_in(person())).status_code == 409
    done = web.post("/v1/whatsapp/link/confirm", headers=head).json()
    assert (done["state"], done["phone_ending"]) == ("active", "1234")
    (held,) = rows_of(WhatsAppLink)
    number = wa.number_of(sender)
    assert held["time_zone"] == shown and store.unseal(held["phone_enc"]) == number not in json.dumps(held, default=str)
    assert web.post("/v1/whatsapp/link", json={}, headers=head).status_code == 409
    assert web.delete("/v1/whatsapp/link", headers=head).status_code == 200
    assert web.get("/v1/whatsapp", headers=head).json()["state"] is None
    assert web.delete("/v1/whatsapp/link", headers=head).status_code == 404


@pytest.mark.parametrize("fault", [OperationalError("words of a person", {}, Exception("x")), IntegrityError("words of a person", {}, Exception("x"))])
def test_a_webhook_that_cannot_be_stored_is_sent_again_and_logs_no_words(web, monkeypatch, caplog, fault):
    def broken(_payload):
        raise fault
    monkeypatch.setattr(service, "take_in", broken)
    assert wa.post(web, wa.message("P.1", text="hello")).status_code == 503
    assert "words of a person" not in caplog.text and type(fault).__name__ in caplog.text
    for body, status in ((b"no json", 400), (b"[]", 200)):
        assert web.post("/v1/whatsapp/webhook", content=body, headers=wa.signed(body)).status_code == status


@pytest.mark.parametrize("address,shown", [
    ("/v1/whatsapp/webhook%3Fhub.verify_token=WORD", "/v1/whatsapp/webhook"), ("/v1/whatsapp/webhook%253Fa=WORD", "/v1/whatsapp/webhook"),
    ("/v1//whatsapp/%77ebhook/?a=WORD", "/v1//whatsapp/webhook/"), ("/v1/whatsapp/webhook&hub%252Everify_token=WORD", "/v1/whatsapp/webhook&"),
    ("/whatsapp/webhook?hub.mode=s&hub.verify_token=WORD%26MORE&c=1", "/whatsapp/webhook?hub.mode=s&"), ("/v1/whatsapp/webhook", "/v1/whatsapp/webhook"),
    ("/v1/whatsapp/webhook///?a=WORD", "/v1/whatsapp/webhook///"), ("/V1/WhatsApp/WebHook?a=WORD", "/V1/WhatsApp/WebHook"),
    ("/v1/whatsapp/webhook/other?hub.verify_token=WORD&p=2", "/v1/whatsapp/webhook/other?"),
    ("/v1/whatsapp/webhook%" + "25" * 5 + "3Fa=WORD", "/v1/whatsapp/webhook"), ("/v1/whatsapp/webhook%" + "25" * 40 + "3Fa=WORD", "/v1/whatsapp/webhook"),
    ("/v1/projects%" + "25" * 5 + "3Fa=1", "/v1/projects%" + "25" * 5 + "3Fa=1"),
    ("/v1/projects%" + "25" * 40 + "3Fa=1", "/v1/projects"),
    *((same, same) for same in ("/v1/projects?url=https://github.com/a/b", "/v1/projects?q=Hub.pdf&n=100%25", "/v1/whatsapp/webhooks?page=2",
                                "/v1/whatsapp/webhook-help?page=2", "/v1/projects?at=/v1/whatsapp/webhook", "GET", "1.1",
                                "/v1/whatsapp/webhook/other?p=2", "/v1/whatsapp/webhook.json?p=2", "/v1/whatsapp/webhook;x?p=2",
                                "/v1/whatsapp/webhook~?p=2", "/v1/whatsapp/webhook/./?p=2", "/v1/whatsapp/webhook%20?p=2", "/x/v1/whatsapp/webhook?p=2",
                                "/v1/whatsapp/webhook/other/?p=2", "/v1/whatsapp/webhook:8?p=2"))])
def test_an_address_is_logged_without_metas_check_word_and_any_other_whole(address, shown):
    """door._logged"""
    assert door._logged(address) == shown


def _escaped(text: str, times: int) -> str:
    for _ in range(times):
        text = quote(text, safe="")
    return text


@pytest.mark.parametrize("deep", [1, 7, door._DEEP, door._DEEP + 1, door._DEEP + 6])
@pytest.mark.parametrize("address", ["/v1/projects", "/v1/whatsapp/webhook/other"])
def test_an_address_escaped_up_to_the_depth_that_is_read_keeps_its_query_and_a_deeper_one_shows_no_word(deep, address):
    """door._logged, at the limit itself"""
    plain = address + "?" + _escaped("p=2&q=é", deep)
    assert door._logged(plain) == (plain if deep <= door._DEEP else plain.partition("%")[0])
    for asked in (address + _escaped("?hub.verify_token=WORD", deep), address + "?hub.verify_token=WORD&z=" + _escaped("%", deep),
                  address + "?hub.verify_token=" + _escaped("WO%RD", deep), "/v1/whatsapp/webhook?a=" + _escaped("WO%RD", deep)):
        shown = door._logged(asked)
        for _ in range(deep + 2):
            shown = unquote(shown)
        assert "RD" not in shown and shown.startswith(("/v1/projects", "/v1/whatsapp/webhook"))


@pytest.mark.parametrize("layers", [2_000, 60_000])
def test_an_address_escaped_many_times_over_costs_the_log_no_more_than_its_length(layers):
    """door._logged"""
    began = time.perf_counter()
    assert door._logged("/v1/whatsapp/webhook%" + "25" * layers + "3Fhub.verify_token=WORD") == "/v1/whatsapp/webhook"
    assert time.perf_counter() - began < 2


HALF = "\ud83d"  # half of a character pair: JSON can hold it, a database cannot


@pytest.mark.parametrize("odd,kept_as", [
    ({"id": f"wamid.{HALF}1"}, 1), ({"id": HALF}, 0), ({"id": {"a": 1}}, 0), ({"id": 7}, 1), ({"from_user_id": f"P{HALF}\0"}, 1),
    ({"from_user_id": ["P"]}, 1), ({"from": HALF}, 1), ({"timestamp": {"a": HALF}}, 1), ({"timestamp": "9" * 5000}, 1), ({"timestamp": -1}, 1), ({"id": ""}, 0),
    ({"text": {"body": [HALF]}}, 1),
    ({"type": "interactive", "interactive": {"button_reply": {"id": f"project:{HALF}\0"}}}, 1)])
def test_a_signed_message_in_an_odd_shape_is_answered(web, odd, kept_as):
    """service._said, service._message"""
    assert wa.post(web, {**wa.message("P.1", text="hello"), **odd}).status_code == 200
    assert len(rows_of(WhatsAppInbound)) == kept_as


@pytest.mark.parametrize("about", [f"d:{HALF}", "d:²", "d:" + "9" * 30, {"d": 1}, f"{HALF}:1"])
def test_a_report_on_nothing_of_ours_is_answered(web, about):
    """service.take_in"""
    body = json.dumps(wa.payload([], [{"id": HALF, "status": "sent", "biz_opaque_callback_data": about}])).encode()
    assert web.post("/v1/whatsapp/webhook", content=body, headers=wa.signed(body)).status_code == 200


@pytest.mark.parametrize("name", ["id", "from", "from_user_id", "timestamp", "text", "type"])
@pytest.mark.parametrize("digits", [19, 20, 5000])
def test_a_whole_number_of_any_length_in_any_field_is_answered(web, name, digits):
    """door._whole"""
    body = json.dumps(wa.payload([{**wa.message("P.1", text="hello"), name: "@"}])).replace('"@"', "9" * digits).encode()
    assert web.post("/v1/whatsapp/webhook", content=body, headers=wa.signed(body)).status_code == 200
    assert len(rows_of(WhatsAppInbound)) == 1 and type(door._whole("9" * digits)) is (int if digits < 20 else str)


@pytest.mark.parametrize("name", ["from", "from_user_id"])
@pytest.mark.parametrize("length", [service.MAX_NAME, service.MAX_NAME + 1])
def test_a_name_longer_than_any_of_metas_is_nobodys(web, name, length):
    """service._who"""
    read, phone_of = service._message({"id": "1", name: "9" * length}, {})
    assert (phone_of if name == "from" else read["sender"]) == ("9" * length if length == service.MAX_NAME else "")


@pytest.mark.parametrize("deep", [b"[" * 200_000, b'{"entry":' * 200_000], ids=["lists", "objects"])
def test_what_is_too_deep_to_read_is_refused(web, deep):
    assert web.post("/v1/whatsapp/webhook", content=deep, headers=wa.signed(deep)).status_code == 400


@pytest.mark.parametrize("path,counted", [("/v1/whatsapp/webhook", False), ("/v1/whatsapp", True), ("/v1/whatsapp/link", True)])
def test_metas_address_is_not_counted_against_a_visitors_limit(monkeypatch, web, path, counted):
    from app.core import rate_limit

    monkeypatch.setattr(rate_limit, "check_and_record", lambda _who: False)
    assert (web.post(path, content=b"{}").status_code == 429) is counted


@pytest.mark.parametrize("is_on", [True, False])
@pytest.mark.parametrize("words", QUESTIONS)
def test_a_failed_statement_prints_its_values_only_while_whatsapp_is_off(monkeypatch, words, is_on):
    """store._no_words_in_an_error"""
    monkeypatch.setenv("WHATSAPP_ENABLED", str(is_on).lower())
    monkeypatch.delenv("WHATSAPP_ASK_ENABLED")  # the number alone decides it: a site log's words come in without asking
    assert features.on("whatsapp_line") is is_on and not features.on("whatsapp")
    from sqlalchemy import text
    from sqlalchemy.exc import SQLAlchemyError

    with pytest.raises(SQLAlchemyError) as failed, SessionLocal() as s:
        s.execute(text("INSERT INTO no_such_table (words) VALUES (:words)"), {"words": words})
    assert (words in str(failed.value)) is not is_on and "no_such_table" in str(failed.value)


@pytest.mark.parametrize("state,again", [(deliveries.SENT, 409), (deliveries.FAILED, 409)])
def test_a_user_reads_their_own_deliveries_and_no_others(web, state, again):
    user, chat = person(), f"c{os.urandom(4).hex()}"
    row = delivery(state, user=user["id"], chat=chat, error_code=client.NO_PAYMENT if state == deliveries.FAILED else None)
    at, theirs = f"/v1/deliveries/{row['id']}", signed_in(person())
    shown = web.get(at, headers=signed_in(user)).json()
    assert shown == {**deliveries.shown(deliveries.get(row["id"], user["id"])), "again": False} and shown["state"] == state
    listed = f"/v1/deliveries?conversation_id={chat}"
    assert web.get(listed, headers=signed_in(user)).json() == {"deliveries": [shown]}
    assert web.get(listed, headers=theirs).json() == {"deliveries": []}
    assert web.get(at, headers=theirs).status_code == web.post(f"{at}/again", headers=theirs).status_code == 404
    assert web.post(f"{at}/again", headers=signed_in(user)).status_code == again  # sent, or with no phone to go to


@pytest.mark.parametrize("asker", ["nobody", "a key"])
def test_while_off_no_route_tells_who_may_ask(monkeypatch, web, asker):
    head = {} if asker == "nobody" else {"Authorization": f"Bearer {DEV_KEY}"}
    monkeypatch.setenv("WHATSAPP_ENABLED", "false")
    for method, path in (("GET", "/v1/whatsapp"), ("POST", "/v1/whatsapp/link"), ("POST", "/v1/whatsapp/link/confirm"),
                         ("DELETE", "/v1/whatsapp/link"), ("GET", "/v1/deliveries?conversation_id=c"),
                         ("GET", "/v1/deliveries/d"), ("POST", "/v1/deliveries/d/again")):
        assert web.request(method, path, headers=head, json={}).status_code == 404


@pytest.mark.parametrize("asked", ["/v1/whatsapp/webhook?hub.verify_token=told-by-meta", "/v1/whatsapp?chat=1",
                                   "/v1/whatsapp/webhook/?hub.verify_token=told-by-meta", "/v1/WhatsApp/webhook?hub%2Everify_token=told-by-meta",
                                   "//v1/whatsapp/webhook?hub.verify_token=told-by-meta"])
def test_the_servers_log_does_not_hold_what_meta_asks_with(caplog, asked):
    """door._without_the_query"""
    log = logging.getLogger("uvicorn.access")
    with caplog.at_level(logging.INFO, "uvicorn.access"):
        before, log.propagate = log.propagate, True
        try:
            log.info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:1", "GET", asked, "1.1", 200)
            log.info("started")
        finally:
            log.propagate = before
    assert "told-by-meta" not in caplog.text and "started" in caplog.text and asked.split("hub")[0].rstrip("?") in caplog.text
    assert ("chat=1" in caplog.text) is ("chat" in asked)


@pytest.mark.parametrize("path", ["/v1/deliveries?conversation_id={chat}", "/v1/deliveries/{id}"])
def test_where_answers_went_is_not_there_while_nothing_sends(monkeypatch, web, path):
    """door._something_sends"""
    user, chat = person(), f"c{os.urandom(4).hex()}"
    row = delivery(deliveries.FAILED, user=user["id"], chat=chat)
    at = path.format(chat=chat, id=row["id"])
    assert web.get(at, headers=signed_in(user)).status_code == 200
    monkeypatch.setenv("WHATSAPP_ENABLED", "false")
    assert web.get(at, headers=signed_in(user)).status_code == 404
    assert web.post(f"/v1/deliveries/{row['id']}/again", headers=signed_in(user)).status_code == 404


@pytest.mark.parametrize("template", ["", "answer_ready"])
def test_after_the_24_hours_send_again_sends_the_notice_when_there_is_one(monkeypatch, web, meta, template):
    """deliveries.shown_to"""
    monkeypatch.setenv("WHATSAPP_READY_TEMPLATE", template)
    user = person()
    project = project_of(user)
    connected(user, project)
    row = to_deliver(user, project, "It is 42 days.")
    change(Delivery, Delivery.id == row["id"], state=deliveries.FAILED)
    change(WhatsAppLink, WhatsAppLink.user_id == user["id"], last_inbound_at="2026-01-01T00:00:00Z")
    (listed,) = web.get(f"/v1/deliveries?conversation_id={row['conversation_id']}", headers=signed_in(user)).json()["deliveries"]
    assert listed["again"] is bool(template)
    assert web.post(f"/v1/deliveries/{row['id']}/again", headers=signed_in(user)).status_code == (200 if template else 409)
    work()
    assert [m["type"] for m in meta.sent] == (["template"] if template else [])


@pytest.mark.parametrize("ends", [None, "allowance", "phone", "another phone", "the 24 hours"])
def test_send_again_is_offered_exactly_where_the_press_is_taken(web, meta, ends):
    """deliveries.shown_to"""
    user = person()
    project = project_of(user)
    connected(user, project)
    row = to_deliver(user, project, "It is 42 days.")
    change(Delivery, Delivery.id == row["id"], state=deliveries.FAILED)
    if ends == "allowance":
        store.allow_project(project, user["id"], False)
    elif ends and "phone" in ends:
        store.unlink(user["id"])
        if ends == "another phone":
            connected(user, project)
    elif ends:
        change(WhatsAppLink, WhatsAppLink.user_id == user["id"], last_inbound_at="2026-01-01T00:00:00Z")
    (listed,) = web.get(f"/v1/deliveries?conversation_id={row['conversation_id']}", headers=signed_in(user)).json()["deliveries"]
    assert listed["again"] is (ends is None)
    assert web.post(f"/v1/deliveries/{row['id']}/again", headers=signed_in(user)).status_code == (409 if ends else 200)
