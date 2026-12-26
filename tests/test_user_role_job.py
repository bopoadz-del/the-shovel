"""An account's role is changed from the maintenance job or the Admin page.
The job runs here against the app's own routes; its public log names nobody.
Synthetic addresses only."""
from __future__ import annotations

import importlib.util
import json
import sys
import urllib.error
import uuid
from io import BytesIO
from pathlib import Path

import pytest
import yaml
from fastapi import HTTPException
from fastapi.testclient import TestClient

import app.routers.admin  # noqa: F401  dotted token so CI-M selects this file
from app.core import auth as service_auth
from app.core import users as users_store
from app.routers import admin as admin_routes

_ROOT = Path(__file__).resolve().parents[1]
_HOST = "service.example.test"


@pytest.fixture(scope="module")
def job():
    scripts = str(_ROOT / "scripts")
    sys.path.insert(0, scripts)
    try:
        spec = importlib.util.spec_from_file_location("user_role", _ROOT / "scripts" / "user_role.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(scripts)
    return module


@pytest.fixture
def call(monkeypatch):
    """The app itself, called with the service's own key."""
    from app.main import app

    key = uuid.uuid4().hex
    monkeypatch.setenv("CEREBRUM_MASTER_KEY", key)
    monkeypatch.setattr(service_auth.auth, "_keys", service_auth.auth._load_keys())
    with TestClient(app) as client:
        def _call(method, path, body):
            answer = client.request(method, path, json=body, headers={"Authorization": f"Bearer {key}"})
            assert answer.status_code == 200, answer.text
            return answer.json()
        yield _call


def _account(role: str, domain: str = "example.test") -> dict:
    tag = uuid.uuid4().hex[:10]
    return users_store.create_user(f"person-{tag}@{domain}", uuid.uuid4().hex, display_name=f"Name {tag}", role=role)


@pytest.mark.parametrize("before, after", [("user", "admin"), ("admin", "user")])
def test_the_job_sets_one_account_and_no_other(job, call, before, after):
    target, other = _account(before), _account(before)
    assert job.set_role(call, target["id"], after) is True
    assert users_store.get_user_by_id(target["id"])["role"] == after
    assert users_store.get_user_by_id(other["id"])["role"] == before
    assert job.set_role(call, target["id"], after) is False     # a second run changes nothing


@pytest.mark.parametrize("user_id, role, why", [
    ("no-such-account", "admin", "no account has this id"),
    (None, "owner", "role must be one of"),
])
def test_a_wrong_id_or_role_writes_nothing(job, call, user_id, role, why):
    target = _account("user")
    with pytest.raises(job.Refused, match=why):
        job.set_role(call, user_id or target["id"], role)
    assert users_store.get_user_by_id(target["id"])["role"] == "user"


def test_a_write_the_read_back_does_not_show_is_refused(job):
    page = {"users": [{"id": "a-1", "role": "user"}], "total": 1}
    with pytest.raises(job.Refused, match="after the write"):
        job.set_role(lambda method, _path, _body: page if method == "GET" else {"changed": True}, "a-1", "admin")


@pytest.mark.parametrize("count", [0, 1, 50, 51, 120])
def test_every_page_of_accounts_is_read(job, count):
    people = [{"id": f"a-{n}"} for n in range(count)]

    def pages(_method, path, _body):
        offset = int(path.rpartition("offset=")[2])
        return {"users": people[offset:offset + 50], "total": count}

    assert job.accounts(pages) == people


@pytest.mark.parametrize("domain, own", [(_HOST, "true"), ("elsewhere.example", "false")])
def test_the_public_line_names_nobody(job, domain, own):
    account = _account("admin", domain)
    line = job.public_line(users_store.get_user_by_id(account["id"]), _HOST)
    assert f"id={account['id']} role=admin" in line and f"own_domain={own}" in line
    assert f"address_length={len(account['email'])}" in line
    for private in (account["email"], account["email"].split("@")[0], domain, account["display_name"], "@"):
        assert private not in line


@pytest.mark.parametrize("argv, code, said", [
    ([], 0, "own_domain="),
    (["--user-id", "ID", "--role", "admin", "--execute"], 0, "role written and read back"),
    (["--role", "admin", "--execute"], 1, "needs both"),
    (["--user-id", "ID", "--execute"], 1, "needs both"),
])
def test_the_command_reports_and_writes_only_when_told(job, call, monkeypatch, capsys, argv, code, said):
    target = _account("user")
    monkeypatch.setenv("BASE_URL", f"https://{_HOST}")
    monkeypatch.setattr(job, "caller", lambda _base, _key: call)
    assert job.main([target["id"] if a == "ID" else a for a in argv]) == code
    out = capsys.readouterr().out
    assert said in out and target["email"] not in out and "@" not in out
    wrote = code == 0 and "--execute" in argv
    assert users_store.get_user_by_id(target["id"])["role"] == ("admin" if wrote else "user")


@pytest.mark.parametrize("made", [("2026-03-01", "2026-01-01", "2026-02-01"), ("2026-01-05", "2026-01-05", "2026-01-01")])
def test_the_listing_is_not_in_the_order_of_the_addresses(job, monkeypatch, capsys, made):
    people = [{"id": f"a-{n}", "email": f"{letter}@example.test", "role": "user", "created_at": day}
              for n, (letter, day) in enumerate(zip("abc", made))]
    monkeypatch.setenv("BASE_URL", f"https://{_HOST}")
    monkeypatch.setenv("CEREBRUM_MASTER_KEY", "k")
    monkeypatch.setattr(job, "caller", lambda _base, _key: lambda *_: {"users": people, "total": len(people)})
    assert job.main([]) == 0
    shown = [line.split("id=")[1].split()[0] for line in capsys.readouterr().out.splitlines()]
    assert shown == [p["id"] for p in sorted(people, key=lambda p: (p["created_at"], p["id"]))] != ["a-0", "a-1", "a-2"]


@pytest.mark.parametrize("status", [403, 500])
def test_a_failed_call_tells_its_status_and_not_its_words(job, monkeypatch, status):
    def refuse(request, timeout):
        raise urllib.error.HTTPError(request.full_url, status, "no", {}, BytesIO(b"person@example.test"))

    monkeypatch.setattr(job.urllib.request, "urlopen", refuse)
    with pytest.raises(job.Refused) as told:
        job.caller("https://service.example.test/", "k")("GET", "/v1/admin/users", None)
    assert str(told.value) == f"GET answered HTTP {status}"


@pytest.mark.parametrize("method, body", [("GET", None), ("POST", {"role": "admin"})])
def test_a_call_carries_the_key_and_the_body(job, monkeypatch, method, body):
    seen = []

    def answer(request, timeout):
        seen.append(request)
        return BytesIO(b'{"ok": true}')

    monkeypatch.setattr(job.urllib.request, "urlopen", answer)
    assert job.caller("https://service.example.test/", "k")(method, "/v1/x", body) == {"ok": True}
    assert (seen[0].full_url, seen[0].method) == ("https://service.example.test/v1/x", method)
    assert seen[0].get_header("Authorization") == "Bearer k"
    assert (json.loads(seen[0].data) if seen[0].data else None) == body


@pytest.mark.parametrize("condition, writes", [("${{ inputs.execute }}", True), ("${{ !inputs.execute }}", False)])
def test_the_workflow_writes_only_with_execute_and_asks_for_no_address(condition, writes):
    doc = yaml.safe_load((_ROOT / ".github/workflows/user-role.yml").read_text(encoding="utf-8"))
    inputs = doc[True]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"user_id", "role", "execute"}
    assert "PUBLIC" in inputs["user_id"]["description"] and inputs["execute"]["default"] is False
    steps = doc["jobs"]["role"]["steps"]
    assert not any("${{" in s.get("run", "") or "upload-artifact" in str(s.get("uses")) for s in steps)
    (step,) = [s for s in steps if s.get("if") == condition]
    assert "scripts/user_role.py" in step["run"] and ("--execute" in step["run"]) is writes


@pytest.mark.parametrize("role", ["user", "admin"])
def test_the_route_is_for_admins_and_is_recorded(monkeypatch, role):
    from app.core import audit
    kept = []
    monkeypatch.setattr(audit, "record", lambda event, **fields: kept.append((event, fields)))
    target = _account("admin" if role == "user" else "user")
    with pytest.raises(HTTPException) as refused:
        admin_routes.admin_set_user_role(target["id"], {"role": role}, {"role": "user", "user_id": "someone"})
    assert refused.value.status_code == 403 and kept == []
    answer = admin_routes.admin_set_user_role(target["id"], {"role": role}, {"role": "admin", "user_id": "boss"})
    assert answer == {"user_id": target["id"], "role": role, "changed": True}
    assert kept == [("user.role_changed", {"user_id": target["id"], "role": role,
                                           "previous_role": target["role"], "actor": "boss"})]
