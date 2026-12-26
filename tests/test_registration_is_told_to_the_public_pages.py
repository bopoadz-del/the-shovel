"""The public pages ask whether a visitor can create an account, and the
answer agrees with what registering would do."""
from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

from app.routers import users as accounts
from tests._fixture_values import PASSWORD


@pytest.fixture
def server(monkeypatch):
    from app.main import app

    monkeypatch.delenv("ENVIRONMENT", raising=False)
    with TestClient(app) as c:
        monkeypatch.setenv("ENV", "production")
        for name in ("RESEND_API_KEY", "EMAIL_FROM", "ALLOW_OPEN_REGISTRATION"):
            monkeypatch.delenv(name, raising=False)
        yield c


def _mail(monkeypatch):
    monkeypatch.setenv("RESEND_API_KEY", uuid.uuid4().hex)
    monkeypatch.setenv("EMAIL_FROM", "noreply@example.test")


@pytest.mark.parametrize("flag, mail, is_open", [
    ("true", True, True), ("1", True, True), ("false", True, False), ("", True, False),
    ("true", False, False), ("false", False, False),
])
def test_the_answer_agrees_with_registering(server, monkeypatch, flag, mail, is_open):
    monkeypatch.setenv("ALLOW_OPEN_REGISTRATION", flag)
    if mail:
        _mail(monkeypatch)
    told = server.get("/v1/users/registration")
    assert told.status_code == 200 and told.json() == {"open": is_open} == accounts.registration()

    async def not_sent(user):
        return False

    monkeypatch.setattr(accounts, "_send_verification", not_sent)
    tried = server.post("/v1/users/register",
                        json={"email": f"{uuid.uuid4().hex[:10]}@example.test", "password": PASSWORD})
    assert (tried.status_code == 201) is is_open


@pytest.mark.parametrize("env", ["development", "testing"])
def test_a_local_server_takes_registrations_without_mail(server, monkeypatch, env):
    monkeypatch.setenv("ENV", env)
    assert accounts.registration() == {"open": True}
