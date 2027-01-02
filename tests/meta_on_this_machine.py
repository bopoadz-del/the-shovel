"""A Meta that runs on this machine.

It is a real HTTP server: the service's own client talks to it. It keeps each
message it was sent, and a test says what it answers and which reports follow.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

NUMBER_ID = "1000200030004"
SETTINGS = {"WHATSAPP_ENABLED": "true", "WHATSAPP_ASK_ENABLED": "true", "WHATSAPP_PHONE_NUMBER_ID": NUMBER_ID,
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
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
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

def number_of(sender):
    """Each person has a number of their own, as on WhatsApp."""
    return f"971{int(hashlib.sha256(sender.encode()).hexdigest()[:8], 16) % 10 ** 8:08d}1234"


def message(sender, message_id=None, text=None, button=None, phone=None, **more):
    raw = {"from": number_of(sender) if phone is None else phone, "from_user_id": sender, "id": message_id or f"wamid.{os.urandom(6).hex()}", "timestamp": str(int(time.time()))}
    if text is not None:
        raw.update(type="text", text={"body": text})
    elif button is not None:
        raw.update(type="interactive", interactive={"type": "button_reply", "button_reply": {"id": button, "title": "x"}})
    return {**raw, **more}


def report(mark, state, outside_id="wamid.x", code=None):
    return {"id": outside_id, "status": state, "biz_opaque_callback_data": mark,
            **({"errors": [{"code": code}]} if code else {})}


def payload(messages=(), statuses=(), number=NUMBER_ID, account="55"):
    return {"object": "whatsapp_business_account", "entry": [{"id": account, "changes": [{"field": "messages", "value": {
        "messaging_product": "whatsapp", "metadata": {"phone_number_id": number},
        **({"messages": list(messages)} if messages else {}), **({"statuses": list(statuses)} if statuses else {})}}]}]}


def signed(body, secret="signed-by-the-test"):
    return {"X-Hub-Signature-256": "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()}


def post(web, *messages, statuses=(), secret="signed-by-the-test", number=NUMBER_ID):
    body = json.dumps(payload(messages, statuses, number)).encode()
    return web.post("/v1/whatsapp/webhook", content=body, headers=signed(body, secret))
