"""A Meta that runs on this machine, and what a test does with it.

It is a real HTTP server: the service's own client talks to it. It keeps each
message it was sent, and a test says what it answers and which reports follow.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from sqlalchemy import update

from app.core import projects, users
from app.core.db import SessionLocal
from app.core.models import WhatsAppLink
from app.core.whatsapp import client, service, store
from tests._fixture_values import PASSWORD

NUMBER_ID = "1000200030004"
SETTINGS = {"WHATSAPP_ENABLED": "true", "WHATSAPP_PHONE_NUMBER_ID": NUMBER_ID,
            "WHATSAPP_BUSINESS_ACCOUNT_ID": "55", "WHATSAPP_NUMBER": "+971 4 000 0000",
            "WHATSAPP_ACCESS_TOKEN": "held-by-the-test", "WHATSAPP_APP_SECRET": "signed-by-the-test",
            "WHATSAPP_VERIFY_TOKEN": "asked-by-the-test", "WHATSAPP_GRAPH_VERSION": "v0"}


class Meta:
    def __init__(self):
        self.sent, self.files, self.reply, self._n = [], [], None, 0
        meta = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 -- the server's own name
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if self.path.endswith("/media"):
                    meta.files.append(body)
                    return self._answer(200, {"id": f"media-{len(meta.files)}"})
                message = json.loads(body)
                said = meta.reply(message) if meta.reply else None
                if said is None or said == "lost":
                    meta.sent.append(message)
                if said == "lost":
                    self.close_connection = True
                    return None
                if said is not None:
                    return self._answer(*said)
                meta._n += 1
                return self._answer(200, {"messages": [{"id": f"wamid.out{meta._n}"}]})

            def _answer(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_args):
                return None

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def to(self, sender):
        return [m for m in self.sent if m["recipient"] == sender]


def refusal(code):
    return 400, {"error": {"code": code, "message": "no"}}


def words(message):
    """What the person reads of one message."""
    if message["type"] == "text":
        return message["text"]["body"]
    if message["type"] == "interactive":
        return message["interactive"]["body"]["text"]
    return message[message["type"]].get("filename") or message[message["type"]].get("name")


def buttons(message):
    """The ids of a message's buttons or rows, by their words."""
    action = message.get("interactive", {}).get("action", {})
    if "sections" in action:
        return {r["title"]: r["id"] for r in action["sections"][0]["rows"]}
    return {b["reply"]["title"]: b["reply"]["id"] for b in action.get("buttons", [])}


# -- what Meta posts to us --------------------------------------------------

def message(sender, message_id=None, text=None, button=None, phone="971500001234", **more):
    raw = {"from": phone, "from_user_id": sender, "id": message_id or f"wamid.{os.urandom(6).hex()}", "timestamp": str(int(time.time()))}
    if text is not None:
        raw.update(type="text", text={"body": text})
    elif button is not None:
        raw.update(type="interactive", interactive={"type": "button_reply", "button_reply": {"id": button, "title": "x"}})
    return {**raw, **more}


def report(mark, state, outside_id="wamid.x", code=None):
    return {"id": outside_id, "status": state, "biz_opaque_callback_data": mark,
            **({"errors": [{"code": code}]} if code else {})}


def payload(messages=(), statuses=(), number=NUMBER_ID):
    return {"object": "whatsapp_business_account", "entry": [{"id": "55", "changes": [{"field": "messages", "value": {
        "messaging_product": "whatsapp", "metadata": {"phone_number_id": number},
        **({"messages": list(messages)} if messages else {}), **({"statuses": list(statuses)} if statuses else {})}}]}]}


def signed(body, secret="signed-by-the-test"):
    return {"X-Hub-Signature-256": "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()}


def post(web, *messages, statuses=(), secret="signed-by-the-test", number=NUMBER_ID):
    body = json.dumps(payload(messages, statuses, number)).encode()
    return web.post("/v1/whatsapp/webhook", content=body, headers=signed(body, secret))


# -- people and their phones --------------------------------------------------

_HASHED = users.hash_password(PASSWORD)


def person(role="user"):
    with mock.patch.object(users, "hash_password", lambda *_: _HASHED):  # the same password: worked out once
        row = users.create_user(f"w{os.urandom(5).hex()}@example.com", PASSWORD, role=role, email_verified=True)
    return users.get_user_by_id(row["id"])


def project_of(user, name="Synthetic", allowed=True):
    made = projects.create_project(name, user_id=user["id"])["id"]
    if allowed:
        store.allow_project(made, user["id"], True)
    return made


def connected(user, project=None, phone="971500001234", now=None):
    """The user's phone, connected; what Meta calls the person."""
    sender = f"P.{os.urandom(5).hex()}"
    code = store.new_code(user["id"], users.password_fingerprint(user), "Asia/Dubai", now)
    store.receive({"id": f"wamid.{os.urandom(6).hex()}", "sender": sender, "kind": store.TEXT, "words": f"Connect {code}",
                   "moved": False}, phone, "2026-01-01", 100, now)
    held = store.link_of(user["id"])
    for row in store.inbound(store.Inbound.link_id == held["id"]):
        store.move(row["message_id"], store.NEW, state=store.DONE)
    assert store.move_link(held["id"], store.PENDING, state=store.CLAIMED) and store.connect(user["id"], now)
    if project:
        store.choose_project(held["id"], project)
    return sender


def place(link_id, project, chat):
    """The project and the chat the phone asks in from now on."""
    with SessionLocal() as s:
        s.execute(update(WhatsAppLink).where(WhatsAppLink.id == link_id).values(project_id=project, conversation_id=chat))
        s.commit()


def work(clock=None, looks=1):
    """``looks`` looks, each to the end of what it started."""
    clock = clock or (lambda: datetime.now(timezone.utc))

    async def go():
        for _ in range(looks):
            await service.look(clock)
            while running := [*service._serving.values(), *service._sending.values(), *service._replying.values()]:
                await asyncio.wait(running)
                await asyncio.sleep(0)
    asyncio.run(asyncio.wait_for(go(), 30))  # work that starts itself again without end is a fault, not a wait


def marks(meta, sender):
    """Our own mark on each message that went to a person, in order."""
    return [m["biz_opaque_callback_data"] for m in meta.to(sender) if "biz_opaque_callback_data" in m]


__all__ = [n for n in dir() if not n.startswith("_")] + ["client"]
