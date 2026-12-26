"""An admin adds a user while open registration is closed: the account is
created without a password anyone knows, and the person chooses one from the
link they are mailed. Synthetic addresses only; no message leaves the test."""
from __future__ import annotations

import re
import uuid
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import app.core.email  # dotted token so CI-M selects this file
import app.routers.admin  # dotted token so CI-M selects this file
import app.routers.users  # noqa: F401  dotted token so CI-M selects this file
from app.core import audit, jwt_auth
from app.core import email as email_service
from app.core import users as users_store
from app.routers import admin as admin_routes
from app.routers import users as accounts
from tests._fixture_values import OTHER_PASSWORD, PASSWORD

BASE = "https://app.example.test"


def _address(name: str) -> str:
    return f"{name}-{uuid.uuid4().hex[:10]}@example.test"


def _headers(role: str) -> dict[str, str]:
    uid = f"adds-{role}"
    users_store.ensure_user_exists(uid, role=role, email=f"{uid}@example.test")
    return {"Authorization": f"Bearer {jwt_auth.create_token(uid)}"}


@pytest.fixture
def client():
    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def sent(client, monkeypatch):
    """Mail configured, registration closed as on a server; every message kept."""
    monkeypatch.setenv("RESEND_API_KEY", uuid.uuid4().hex)
    monkeypatch.setenv("EMAIL_FROM", "noreply@example.test")
    monkeypatch.setenv("PUBLIC_BASE_URL", BASE)
    monkeypatch.delenv("FRONTEND_URL", raising=False)
    monkeypatch.setenv("ENV", "production")
    monkeypatch.setenv("ALLOW_OPEN_REGISTRATION", "false")
    mail = AsyncMock(return_value="message-id")
    monkeypatch.setattr(email_service, "send_email", mail)
    return mail


def _link(mail: AsyncMock) -> str:
    return re.search(r'href="([^"]+)"', mail.await_args.kwargs["html"]).group(1)


@pytest.mark.parametrize("name, role", [("Site Engineer", "user"), (None, "admin")])
def test_an_added_person_chooses_a_password_and_signs_in_while_registration_is_closed(client, sent, name, role):
    email = _address("new")
    closed = client.post("/v1/users/register", json={"email": email, "password": PASSWORD})
    assert closed.status_code == 403
    assert users_store.get_user_by_email(email) is None

    r = client.post("/v1/admin/users", headers=_headers("admin"),
                    json={"email": f" {email.upper()} ", "display_name": name, "role": role})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["invitation_sent"] is True
    assert body["user"] == {"id": users_store.get_user_by_email(email)["id"], "email": email,
                            "display_name": name or email, "role": role}

    assert sent.await_count == 1 and sent.await_args.kwargs["to"] == email
    link = _link(sent)
    assert link.startswith(f"{BASE}/?reset=")
    token = link.partition("?reset=")[2]
    assert token not in r.text
    chosen = client.post("/v1/users/reset-password", json={"token": token, "new_password": OTHER_PASSWORD})
    assert chosen.status_code == 200, chosen.text
    signed_in = client.post("/v1/users/login", json={"email": email, "password": OTHER_PASSWORD})
    assert signed_in.status_code == 200 and signed_in.json()["user"]["role"] == role
    again = client.post("/v1/users/reset-password", json={"token": token, "new_password": PASSWORD})
    assert again.status_code == 400, "a used invitation worked twice"


@pytest.mark.parametrize("caller, status", [("nobody", 401), ("user", 403)])
def test_only_an_admin_adds_a_user(client, sent, caller, status):
    email = _address("refused")
    r = client.post("/v1/admin/users", json={"email": email},
                    headers={} if caller == "nobody" else _headers(caller))
    assert r.status_code == status
    assert users_store.get_user_by_email(email) is None and sent.await_count == 0


@pytest.mark.parametrize("same", [str, str.upper])
def test_an_address_with_an_account_is_refused_and_left_as_it_is(client, sent, same):
    email = _address("twice")
    before = users_store.create_user(email, PASSWORD, email_verified=True)
    r = client.post("/v1/admin/users", json={"email": same(email), "role": "admin"}, headers=_headers("admin"))
    assert r.status_code == 409 and sent.await_count == 0
    assert users_store.get_user_by_id(before["id"])["role"] == "user"
    assert users_store.verify_password(PASSWORD, *(users_store.get_user_by_email(email)[k]
                                                   for k in ("password_hash", "salt")))


@pytest.mark.parametrize("name", ["first", "second"])
def test_an_address_taken_between_the_read_and_the_write_is_refused(client, sent, monkeypatch, name):
    email = _address(name)
    users_store.create_user(email, PASSWORD)
    read = users_store.get_user_by_email
    seen = []

    def missed_once(address):
        seen.append(address)
        return None if len(seen) == 1 else read(address)

    monkeypatch.setattr(users_store, "get_user_by_email", missed_once)
    r = client.post("/v1/admin/users", json={"email": email}, headers=_headers("admin"))
    assert r.status_code == 409 and sent.await_count == 0


@pytest.mark.parametrize("body", [
    {"email": "no-at-sign"}, {"email": "two@@example.test"}, {"email": "a b@example.test"},
    {"email": "x@nodot"}, {"email": ""}, {"email": "ok@example.test", "role": "superuser"},
])
def test_a_bad_address_or_role_is_refused(client, sent, body):
    r = client.post("/v1/admin/users", json=body, headers=_headers("admin"))
    assert r.status_code == 422 and sent.await_count == 0


@pytest.mark.parametrize("missing", ["RESEND_API_KEY", "EMAIL_FROM", "PUBLIC_BASE_URL"])
def test_nothing_is_created_when_no_invitation_could_be_sent(client, sent, monkeypatch, missing):
    monkeypatch.delenv(missing)
    monkeypatch.delenv("RENDER_EXTERNAL_URL", raising=False)
    assert accounts.can_invite() is False
    email = _address("nomail")
    r = client.post("/v1/admin/users", json={"email": email}, headers=_headers("admin"))
    assert r.status_code == 503
    assert users_store.get_user_by_email(email) is None


@pytest.mark.parametrize("failure", [email_service.EmailSendFailed, email_service.EmailNotConfigured])
def test_a_refused_message_is_told_and_forgot_password_still_lets_the_person_in(client, sent, failure):
    email = _address("bounced")
    sent.side_effect = failure("refused")
    r = client.post("/v1/admin/users", json={"email": email}, headers=_headers("admin"))
    assert r.status_code == 201 and r.json()["invitation_sent"] is False
    sent.side_effect = None
    client.post("/v1/users/forgot-password", json={"email": email})
    token = _link(sent).partition("?reset=")[2]
    client.post("/v1/users/reset-password", json={"token": token, "new_password": OTHER_PASSWORD})
    assert client.post("/v1/users/login", json={"email": email, "password": OTHER_PASSWORD}).status_code == 200


@pytest.mark.parametrize("role", ["user", "admin"])
def test_the_audit_line_names_the_admin_and_holds_no_address(client, sent, monkeypatch, role):
    lines = []
    monkeypatch.setattr(audit, "record", lambda event, **details: lines.append((event, details)))
    email = _address("audited")
    r = client.post("/v1/admin/users", json={"email": email, "role": role}, headers=_headers("admin"))
    assert ("user.added", {"user_id": r.json()["user"]["id"], "role": role, "actor": "adds-admin"}) in lines
    assert email not in repr(lines)


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["user", "admin"])
async def test_the_route_itself_creates_the_role_asked_for_and_only_for_an_admin(sent, role):
    email = _address("direct")
    body = admin_routes.AddUserRequest(email=email, role=role)
    with pytest.raises(HTTPException) as refused:
        await admin_routes.admin_add_user(body, auth={"role": "user", "user_id": "u"})
    assert refused.value.status_code == 403 and users_store.get_user_by_email(email) is None
    out = await admin_routes.admin_add_user(body, auth={"role": "admin", "user_id": "a"})
    assert out["user"]["email"] == email and users_store.get_user_by_email(email)["role"] == role
    with pytest.raises(HTTPException) as twice:
        await admin_routes.admin_add_user(body, auth={"role": "admin", "user_id": "a"})
    assert twice.value.status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize("host", [BASE, "https://second.example.test"])
async def test_forgot_password_mails_only_a_known_address_and_only_with_somewhere_to_go(sent, monkeypatch, host):
    email = _address("forgot")
    users_store.create_user(email, PASSWORD, email_verified=True)
    ask = accounts.ForgotPasswordRequest(email=email)
    monkeypatch.setenv("PUBLIC_BASE_URL", "")
    monkeypatch.delenv("RENDER_EXTERNAL_URL", raising=False)
    nowhere = await accounts.forgot_password(ask)
    unknown = await accounts.forgot_password(accounts.ForgotPasswordRequest(email=_address("nobody")))
    assert sent.await_count == 0
    monkeypatch.setenv("PUBLIC_BASE_URL", host)
    known = await accounts.forgot_password(ask)
    assert sent.await_count == 1 and _link(sent).startswith(f"{host}/?reset=")
    assert known == unknown == nowhere and known["status"] == "accepted"


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["gone", "never"])
async def test_no_invitation_goes_to_an_unknown_account(monkeypatch, name):
    mail = AsyncMock()
    monkeypatch.setattr(email_service, "send_email", mail)
    assert await accounts.send_invitation(f"{name}-{uuid.uuid4().hex}") is False
    assert mail.await_count == 0


@pytest.mark.parametrize("ttl", [60, 7200])
def test_the_password_link_lives_as_long_as_it_is_told(monkeypatch, ttl):
    user = {"id": f"u{ttl}", "salt": "s", "password_hash": f"h{ttl}"}
    made = []
    monkeypatch.setattr(jwt_auth, "create_purpose_token", lambda *a: made.append(a) or "TOKEN")
    link = accounts._password_link(user, BASE, ttl)
    assert made == [(user["id"], jwt_auth.PASSWORD_RESET_TYP, ttl)]
    assert link == f"{BASE}/?reset=TOKEN.{users_store.password_fingerprint(user)}"


@pytest.mark.parametrize("frontend, public, want", [
    ("https://web.example.test/", BASE, "https://web.example.test"), ("", f"{BASE}/", BASE)])
def test_links_open_the_web_app(monkeypatch, frontend, public, want):
    monkeypatch.setenv("FRONTEND_URL", frontend)
    monkeypatch.setenv("PUBLIC_BASE_URL", public)
    assert accounts._app_base_url() == want


@pytest.mark.parametrize("link", [f"{BASE}/?reset=a.b", "https://other.example.test/?reset=c.d"])
def test_the_invitation_shows_the_link_twice(link):
    assert email_service.invitation_html(link).count(link) == 2
