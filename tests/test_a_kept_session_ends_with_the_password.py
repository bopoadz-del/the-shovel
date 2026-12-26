"""A password change, a reset and a sign-out end every session issued before.

The audit's proof (25 Dec), with an invented account: sign in, keep the
token, reset the password; the kept token is refused on GET /v1/users/me."""

import re
import sqlite3
import uuid

import pytest
from fastapi.testclient import TestClient

from app.core import jwt_auth, users
from app.main import app
from tests._dev_key import DEV_KEY
from tests._fixture_values import PW_10

OTHER_PW = PW_10 + "-changed"


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def account():
    email = f"session-{uuid.uuid4().hex[:8]}@nowhere.example"
    return users.create_user(email, PW_10, email_verified=True)


def _login(client, email, password=PW_10):
    res = client.post("/v1/users/login", json={"email": email, "password": password})
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['token']}"}


def _reset(client, account, monkeypatch):
    """The reset route, with the token a reset link carries."""
    user = users.get_user_by_id(account["id"])
    link = jwt_auth.create_purpose_token(user["id"], jwt_auth.PASSWORD_RESET_TYP, 600)
    res = client.post("/v1/users/reset-password", json={
        "token": f"{link}.{users.password_fingerprint(user)}", "new_password": OTHER_PW})
    assert res.status_code == 200, res.text


def _change(client, account, monkeypatch):
    assert users.set_password(account["id"], OTHER_PW) is True


def _sign_out(client, account, monkeypatch):
    elsewhere = _login(client, account["email"])
    assert client.post("/v1/users/logout", headers=elsewhere).json() == {"status": "signed_out"}


@pytest.mark.parametrize("end, changed", [(_reset, True), (_change, True), (_sign_out, False)])
def test_a_token_kept_from_before_is_refused(client, account, monkeypatch, end, changed):
    kept = _login(client, account["email"])
    assert client.get("/v1/users/me", headers=kept).status_code == 200
    end(client, account, monkeypatch)
    assert client.get("/v1/users/me", headers=kept).status_code == 401
    fresh = _login(client, account["email"], OTHER_PW if changed else PW_10)
    assert client.get("/v1/users/me", headers=fresh).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("dependency", ["require_user", "require_api_key"])
@pytest.mark.parametrize("ended", [False, True])
async def test_each_sign_in_dependency_refuses_an_ended_session(account, dependency, ended):
    from fastapi import HTTPException
    from fastapi.security import HTTPAuthorizationCredentials

    from app import dependencies

    token = jwt_auth.create_token(account["id"])
    held = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)
    if not ended:
        assert (await getattr(dependencies, dependency)(held))["user_id"] == account["id"]
        return
    assert users.end_sessions(account["id"]) is True
    with pytest.raises(HTTPException) as refused:
        await getattr(dependencies, dependency)(held)
    assert (refused.value.status_code, "ended" in refused.value.detail) == (401, True)


@pytest.mark.parametrize("name", ["neighbour", "colleague"])
def test_another_users_session_is_untouched(client, account, name):
    other = users.create_user(f"{name}-{uuid.uuid4().hex[:8]}@nowhere.example", PW_10, email_verified=True)
    theirs = _login(client, other["email"])
    users.set_password(account["id"], OTHER_PW)
    client.post("/v1/users/logout", headers=_login(client, account["email"], OTHER_PW))
    assert client.get("/v1/users/me", headers=theirs).status_code == 200


@pytest.mark.parametrize("payload, version, current", [
    ({}, 0, True), ({}, 1, False), ({"pv": 2}, 2, True), ({"pv": 2}, 3, False), ({"pv": 3}, 2, False),
    ({"pv": None}, 0, False),
])
def test_a_token_counts_only_under_the_version_it_was_issued_under(payload, version, current):
    assert jwt_auth.session_is_current(payload, {"pw_version": version}) is current


@pytest.mark.parametrize("version", [0, 7])
def test_the_token_carries_its_version(version):
    assert jwt_auth.decode_token(jwt_auth.create_token("u-invented", pw_version=version))["pv"] == version


@pytest.mark.parametrize("raise_it", [lambda uid: users.end_sessions(uid), lambda uid: users.set_password(uid, OTHER_PW)])
def test_each_change_raises_the_version_by_one(account, raise_it):
    before = users.get_user_by_id(account["id"])["pw_version"]
    raise_it(account["id"])
    raise_it(account["id"])
    assert users.get_user_by_id(account["id"])["pw_version"] == before + 2
    assert raise_it("no-such-user") is False


@pytest.mark.parametrize("path", ["/v1/users/me", "/v1/projects"])
def test_an_api_key_is_no_session_and_ends_none(client, path):
    key = {"Authorization": f"Bearer {DEV_KEY}"}
    before = users.get_user_by_id(users.SYSTEM_USER_ID)["pw_version"]
    assert client.post("/v1/users/logout", headers=key).status_code == 400
    assert users.get_user_by_id(users.SYSTEM_USER_ID)["pw_version"] == before
    assert client.get(path, headers=key).status_code == 200


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer not-a-session"}])
def test_signing_out_needs_a_session(client, headers):
    assert client.post("/v1/users/logout", headers=headers).status_code == 401


def test_the_version_is_not_shown_to_callers(client, account):
    me = client.get("/v1/users/me", headers=_login(client, account["email"])).json()
    assert not [k for k in {**me, **account} if re.search("version|hash|salt", k)]


@pytest.mark.parametrize("email, older", [
    ("old-a@nowhere.example", ", driver_mode BOOLEAN NOT NULL DEFAULT 0"), ("old-b@nowhere.example", "")])
def test_a_database_made_before_a_column_gets_it(tmp_path, monkeypatch, email, older):
    from sqlalchemy import create_engine

    path = tmp_path / "old.db"
    with sqlite3.connect(path) as db:
        db.execute(f"CREATE TABLE users (id TEXT PRIMARY KEY, email TEXT{older})")
        db.execute("INSERT INTO users (id, email) VALUES ('u1', ?)", (email,))
    monkeypatch.setattr(users, "engine", create_engine(f"sqlite:///{path}"))
    users._add_missing_sqlite_columns(f"sqlite:///{path}")
    users._add_missing_sqlite_columns(f"sqlite:///{path}")
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT email, driver_mode, pw_version FROM users").fetchall() == [(email, 0, 0)]


@pytest.mark.parametrize("ended", [1, 3])
def test_an_ended_session_spends_none_of_the_owners_request_limit(ended):
    from starlette.requests import Request

    from app.main import _rate_limit_identity

    def caller(version):
        token = jwt_auth.create_token("u-invented", pw_version=version)
        return _rate_limit_identity(Request({
            "type": "http", "headers": [(b"authorization", f"Bearer {token}".encode())], "client": ("10.0.0.1", 1)}))

    assert caller(ended) != caller(ended + 1)
    assert caller(ended) == caller(ended)


@pytest.mark.asyncio
@pytest.mark.parametrize("known, right, status", [(True, True, None), (True, False, 401), (False, True, 401)])
async def test_signing_in_gives_a_session_of_the_current_version(account, known, right, status):
    from fastapi import HTTPException

    from app.routers.users import LoginRequest, login

    users.end_sessions(account["id"])
    asked = LoginRequest(email=account["email"] if known else f"no-{account['email']}",
                         password=PW_10 if right else OTHER_PW)
    if status:
        with pytest.raises(HTTPException) as refused:
            await login(asked)
        assert refused.value.status_code == status
        return
    payload = jwt_auth.decode_token((await login(asked))["token"])
    assert (payload["user_id"], payload["pv"]) == (account["id"], 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("signed_in_by, ended", [("jwt", 1), ("api_key", 0), (None, 0)])
async def test_signing_out_ends_the_sessions_of_a_signed_in_user_only(account, signed_in_by, ended):
    from fastapi import HTTPException

    from app.routers.users import logout

    caller = {"user_id": account["id"], "auth_method": signed_in_by}
    if ended:
        assert await logout(caller) == {"status": "signed_out"}
    else:
        with pytest.raises(HTTPException) as refused:
            await logout(caller)
        assert refused.value.status_code == 400
    assert users.get_user_by_id(account["id"])["pw_version"] == ended


@pytest.mark.asyncio
@pytest.mark.parametrize("dependency", ["require_user", "require_api_key"])
async def test_a_session_of_a_user_who_is_gone_is_refused(dependency):
    from fastapi import HTTPException
    from fastapi.security import HTTPAuthorizationCredentials

    from app import dependencies

    held = HTTPAuthorizationCredentials(scheme="Bearer", credentials=jwt_auth.create_token("no-such-user"))
    with pytest.raises(HTTPException) as refused:
        await getattr(dependencies, dependency)(held)
    assert (refused.value.status_code, "no longer exists" in refused.value.detail) == (401, True)


@pytest.mark.parametrize("url", ["postgresql://nowhere.example/x", ""])
def test_a_database_that_is_not_sqlite_is_left_to_its_migrations(monkeypatch, url):
    class Untouched:
        def connect(self):
            raise AssertionError("opened")

    monkeypatch.setattr(users, "engine", Untouched())
    assert users._add_missing_sqlite_columns(url) is None
