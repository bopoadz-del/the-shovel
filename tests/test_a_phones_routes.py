"""The pages' and Meta's addresses (app/routers/whatsapp.py), one request at a time."""
from __future__ import annotations

import asyncio
import json
import os

import pytest
from sqlalchemy import delete
from sqlalchemy.exc import IntegrityError, OperationalError

from app.core import deliveries, features, users
from app.core.db import SessionLocal
from app.core.models import Delivery, Project, WhatsAppInbound, WhatsAppLink, WhatsAppProject, WhatsAppStranger
from app.core.whatsapp import client, service, store
from app.routers import whatsapp as door
from tests import whatsapp_support as wa
from tests._fixture_values import PASSWORD
from tests._routes import served
from tests.whatsapp_steps import QUESTIONS, change, meta, on, phone, rows_of, signed_in, web, delivery  # noqa: F401 -- on, meta and web are fixtures


@pytest.mark.parametrize("function,method,path,asks", [
    (door.webhook_check, "GET", "/v1/whatsapp/webhook", door._on),
    (door.webhook, "POST", "/v1/whatsapp/webhook", door._on),
    (door.read, "GET", "/v1/whatsapp", door._connected),
    (door.choose_project, "PATCH", "/v1/whatsapp", door._connected),
    (door.begin, "POST", "/v1/whatsapp/link", door._connected),
    (door.finish, "POST", "/v1/whatsapp/link/confirm", door._connected),
    (door.disconnect, "DELETE", "/v1/whatsapp/link", door._connected),
    (door.read_project, "GET", "/v1/projects/{project_id}/whatsapp", door._connected),
    (door.allow_project, "PUT", "/v1/projects/{project_id}/whatsapp", door._connected),
    (door.list_deliveries, "GET", "/v1/deliveries", door._person),
    (door.read_delivery, "GET", "/v1/deliveries/{delivery_id}", door._person),
    (door.send_again, "POST", "/v1/deliveries/{delivery_id}/again", door._person)])
def test_each_route_is_where_it_is_asked_for_and_asks_who_is_there(function, method, path, asks):
    from app.main import app

    assert served(app, function) == (method, path, {asks})


@pytest.mark.parametrize("method,allowed", [("jwt", True), ("api_key", False)])
def test_a_key_has_no_phone_and_off_is_not_there(monkeypatch, method, allowed):
    auth = {"user_id": "u", "auth_method": method}
    if allowed:
        assert asyncio.run(door._person(auth)) is auth is asyncio.run(door._connected(auth))
    else:
        with pytest.raises(door.HTTPException) as stop:
            asyncio.run(door._person(auth))
        assert stop.value.status_code == 403
    monkeypatch.setenv("WHATSAPP_ENABLED", "false")
    for asked in (door._on, lambda: asyncio.run(door._connected(auth))):
        with pytest.raises(door.HTTPException) as stop:
            asked()
        assert stop.value.status_code == 404
    assert not features.on("whatsapp")


@pytest.mark.parametrize("role,may", [("owner", True), ("stranger", None)])
def test_the_page_reads_the_phone_and_who_may_allow_the_project(role, may):
    user, project, held = phone()
    shown = door._shown(user["id"])
    assert (shown["state"], shown["phone_ending"], shown["project_id"]) == ("active", "1234", project)
    assert shown["projects"] == [{"id": project, "name": "Synthetic"}]
    who = {"user_id": user["id"] if may else wa.person()["id"], "role": "user"}
    if may:
        assert asyncio.run(door._project(project, who)) is True
    else:
        with pytest.raises(door.HTTPException) as stop:
            asyncio.run(door._project(project, who))
        assert stop.value.status_code == 404
    users.set_password(user["id"], "another-" + PASSWORD)
    assert door._shown(user["id"])["state"] == "suspended" and door._shown("nobody")["state"] is None


@pytest.mark.parametrize("code,words", [(client.NO_PAYMENT, "payment method"), (client.NO_TOKEN, "sign-in")])
def test_an_admin_is_told_what_whatsapp_refused_last(code, words):
    with SessionLocal() as s:
        s.execute(delete(Delivery))
        s.commit()
    assert door._trouble() is None
    delivery(deliveries.FAILED, error_code=deliveries.TOO_LATE_CODE)
    assert door._trouble() is None  # ours, not theirs
    delivery(deliveries.FAILED, error_code=code, updated_at="2026-03-02T07:00:00Z")
    told = door._trouble()
    assert words in told["reason"] and told["at"] == "2026-03-02T07:00:00Z"
    json.dumps(told)


@pytest.mark.parametrize("missing", ["WHATSAPP_ENABLED", *features.get("whatsapp").needs])
def test_off_or_with_one_setting_missing_there_is_nothing(web, monkeypatch, missing):
    user = wa.person("admin")
    project = wa.project_of(user)
    wa.connected(user, project)
    monkeypatch.delenv(missing)
    head = signed_in(user)
    assert wa.post(web, wa.message("P.1", text="hello")).status_code == 404
    assert web.get("/v1/whatsapp/webhook").status_code == 404
    for method, path, body in [("get", "/v1/whatsapp", None), ("patch", "/v1/whatsapp", {"project_id": project}),
                               ("post", "/v1/whatsapp/link", {}), ("delete", "/v1/whatsapp/link", None),
                               ("post", "/v1/whatsapp/link/confirm", {}),
                               ("get", f"/v1/projects/{project}/whatsapp", None),
                               ("put", f"/v1/projects/{project}/whatsapp", {"allowed": True})]:
        reply = getattr(web, method)(path, headers=head, **({"json": body} if body is not None else {}))
        assert reply.status_code == 404, path
    assert deliveries.places(user["id"]) == [] and "places" not in web.get("/v1/timed-actions", headers=head).json()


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
    body = b" " * (3 * 1024 * 1024 + 1)
    assert web.post("/v1/whatsapp/webhook", content=body, headers=wa.signed(body)).status_code == 413
    assert rows_of(WhatsAppInbound) == [] and rows_of(WhatsAppStranger) == []


@pytest.mark.parametrize("zone,shown", [("Asia/Dubai", "Asia/Dubai"), ("Mars/Base", "")])
def test_a_phone_is_connected_only_when_both_sides_said_yes(web, meta, zone, shown):
    user, sender = wa.person(), f"P.{os.urandom(4).hex()}"
    project, head = wa.project_of(user), signed_in(user)
    begun = web.post("/v1/whatsapp/link", json={"time_zone": zone}, headers=head).json()
    assert begun["url"].startswith("https://wa.me/97140000000?text=Connect%20") and begun["minutes"] == 10
    assert begun["code"] not in json.dumps(rows_of(WhatsAppLink), default=str)
    assert web.post("/v1/whatsapp/link/confirm", headers=head).status_code == 409
    wa.post(web, wa.message(sender, text=f"Connect {begun['code']}"))
    wa.work()
    (asked,) = meta.to(sender)
    name, host = user["email"].split("@")
    assert f"{name[0]}***@{host}?" in wa.words(asked) and name not in wa.words(asked)
    assert web.post("/v1/whatsapp/link/confirm", headers=head).status_code == 409  # the phone has not said yes
    wa.post(web, wa.message(sender, button=wa.buttons(asked)["Connect"]))
    wa.work()
    assert web.get("/v1/whatsapp", headers=head).json()["state"] == "claimed"
    assert web.post("/v1/whatsapp/link/confirm", headers=signed_in(wa.person())).status_code == 409
    done = web.post("/v1/whatsapp/link/confirm", headers=head).json()
    assert (done["state"], done["phone_ending"]) == ("active", "1234")
    assert done["projects"] == [{"id": project, "name": "Synthetic"}]
    (held,) = rows_of(WhatsAppLink)
    assert held["time_zone"] == shown and "971500001234" not in json.dumps(held, default=str)
    assert web.post("/v1/whatsapp/link", json={}, headers=head).status_code == 409
    assert web.delete("/v1/whatsapp/link", headers=head).status_code == 200
    assert web.get("/v1/whatsapp", headers=head).json()["state"] is None
    assert web.delete("/v1/whatsapp/link", headers=head).status_code == 404


@pytest.mark.parametrize("role,shared,status", [("user", False, 404), ("admin", False, 404), ("user", True, 403),
                                               ("admin", True, 200)])
def test_the_owner_or_an_admin_who_can_open_it_allows_a_project(web, role, shared, status):
    owner, other = wa.person(), wa.person(role)
    project = wa.project_of(owner, allowed=False)
    if shared:  # a project every user may open
        change(Project, Project.id == project, origin="admin_drive_approved", is_approved=True)
    at = f"/v1/projects/{project}/whatsapp"
    assert web.get(at, headers=signed_in(owner)).json() == {"allowed": False, "may_change": True}
    assert web.put(at, json={"allowed": True}, headers=signed_in(other)).status_code == status
    assert store.allowed(project) is (status == 200)
    assert web.put(at, json={"allowed": True}, headers=signed_in(owner)).json() == {"allowed": True, "may_change": True}
    assert (project, (other if status == 200 else owner)["id"]) in {
        (r["project_id"], r["allowed_by"]) for r in rows_of(WhatsAppProject)}
    if shared:
        assert web.get(at, headers=signed_in(other)).json() == {"allowed": True, "may_change": status == 200}
    assert web.put(at, json={"allowed": False}, headers=signed_in(owner)).json()["allowed"] is False and not store.allowed(project)


@pytest.mark.parametrize("known", [True, False])
def test_the_page_chooses_the_project_the_phone_asks_in(web, known):
    user, project, held = phone()
    other = wa.project_of(user, "Another", allowed=known)
    wa.place(held["id"], project, "chat-1")
    reply = web.patch("/v1/whatsapp", json={"project_id": other}, headers=signed_in(user))
    now = store.link(held["id"])
    if known:
        assert reply.json() == web.get("/v1/whatsapp", headers=signed_in(user)).json()
        assert reply.json()["project_id"] == now["project_id"] == other and now["conversation_id"].startswith(f"ws-{other}-")
    else:
        assert reply.status_code == 404 and now["project_id"] == project
    assert web.patch("/v1/whatsapp", json={"project_id": other}, headers=signed_in(wa.person())).status_code == 409


@pytest.mark.parametrize("state,again", [(deliveries.SENT, 409), (deliveries.FAILED, 409)])
def test_a_user_reads_their_own_deliveries_and_no_others(web, state, again):
    user, chat = wa.person(), f"c{os.urandom(4).hex()}"
    row = delivery(state, user=user["id"], chat=chat, error_code=client.NO_PAYMENT if state == deliveries.FAILED else None)
    at, theirs = f"/v1/deliveries/{row['id']}", signed_in(wa.person())
    shown = web.get(at, headers=signed_in(user)).json()
    assert shown == deliveries.shown(deliveries.get(row["id"], user["id"])) and shown["state"] == state
    listed = f"/v1/deliveries?conversation_id={chat}"
    assert web.get(listed, headers=signed_in(user)).json() == {"deliveries": [shown]}
    assert web.get(listed, headers=theirs).json() == {"deliveries": []}
    assert web.get(at, headers=theirs).status_code == web.post(f"{at}/again", headers=theirs).status_code == 404
    assert web.post(f"{at}/again", headers=signed_in(user)).status_code == again  # sent, or with no phone to go to


@pytest.mark.parametrize("role,told", [("admin", True), ("user", False)])
def test_only_an_admin_reads_what_whatsapp_refused(web, role, told):
    delivery(deliveries.FAILED, error_code=client.NO_PAYMENT, updated_at="2090-01-01T00:00:00Z")
    shown = web.get("/v1/whatsapp", headers=signed_in(wa.person(role))).json()
    assert ("trouble" in shown) is told and (not told or shown["trouble"]["at"] == "2090-01-01T00:00:00Z")


@pytest.mark.parametrize("fault", [OperationalError("words of a person", {}, Exception("x")), IntegrityError("words of a person", {}, Exception("x"))])
def test_a_webhook_that_cannot_be_stored_is_sent_again_and_logs_no_words(web, monkeypatch, caplog, fault):
    def broken(_payload):
        raise fault
    monkeypatch.setattr(service, "take_in", broken)
    assert wa.post(web, wa.message("P.1", text="hello")).status_code == 503
    assert "words of a person" not in caplog.text and type(fault).__name__ in caplog.text
    for body, status in ((b"no json", 400), (b"[]", 200)):
        assert web.post("/v1/whatsapp/webhook", content=body, headers=wa.signed(body)).status_code == status
