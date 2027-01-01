"""A project's site log: phones with no account write to it over WhatsApp, the
project reads it. Meta is a server on this machine (tests/meta_on_this_machine.py);
the webhook, the store and the loop are the real ones."""
from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select

from app.core import features, projects
from app.core.db import SessionLocal
from app.core.models import Project, SiteEntry, SiteLog, SiteSender, WhatsAppInbound
from app.core.whatsapp import service, site_log, store
from tests import meta_on_this_machine as wa
from tests.whatsapp_people import QUESTIONS, change, connected, kept, person, project_of  # noqa: F401 -- a fixture
from tests.whatsapp_steps import meta, model, on, signed_in, web, work  # noqa: F401 -- fixtures


@pytest.fixture(autouse=True)
def switched_on(monkeypatch, model):
    monkeypatch.setenv("SITE_LOG_ENABLED", "true")


def _rows(table, *where):
    store.init_db()
    with SessionLocal() as s:
        return [{c.name: getattr(r, c.name) for c in table.__table__.columns}
                for r in s.execute(select(table).where(*where)).scalars()]


def _open(web, user, project):
    got = web.put(f"/v1/projects/{project}/site-log", json={"open": True}, headers=signed_in(user))
    assert got.status_code == 200, got.text
    return got.json()


def _code(url):
    return url.rpartition("Site%20log%20")[2]


def _join(web, sender, code, **more):
    wa.post(web, wa.message(sender, text=f"Site log {code}", **more))
    work()


def _someone():
    return f"P.{os.urandom(4).hex()}"


def post_from(web, sender, name, text, phone="971507654321"):
    """A message as Meta posts it when it sends the person's WhatsApp name along."""
    body = wa.payload([wa.message(sender, text=text, phone=phone)])
    body["entry"][0]["changes"][0]["value"]["contacts"] = [{"wa_id": phone, "profile": {"name": name}}]
    raw = json.dumps(body).encode()
    return web.post("/v1/whatsapp/webhook", content=raw, headers=wa.signed(raw))


@pytest.mark.parametrize("texts", [["Pour of slab L3 done 14:20."], ["صب البلاطة انتهى", "Rebar delivery late, 2 trucks."]])
def test_a_phone_with_no_account_joins_by_the_link_and_what_it_sends_is_logged(web, meta, model, texts):
    owner = person()
    project = project_of(owner, "Tower B", allowed=False)
    held = _open(web, owner, project)
    sender = _someone()
    post_from(web, sender, "Ali Hassan", f"Site log {_code(held['url'])}")
    work()
    (joined,) = meta.to(sender)
    assert "Tower B" in wa.words(joined) and list(wa.buttons(joined)) == ["Leave"]
    for text in texts:
        post_from(web, sender, "Ali Hassan", text)
    work()
    assert [wa.words(m) for m in meta.to(sender)[1:]] == ["Logged."] * len(texts)
    got = web.get(f"/v1/projects/{project}/site-log/entries", headers=signed_in(owner)).json()
    assert [e["words"] for e in got["entries"]] == texts and got["count"] == len(texts)
    assert {(e["from"]["name"], e["from"]["phone_ending"]) for e in got["entries"]} == {("Ali Hassan", "4321")}
    assert model.sent == []  # nothing is asked of the model
    assert all(r["body_enc"] is None for r in _rows(WhatsAppInbound))  # the words are in the log alone
    assert all(text.encode() not in repr(_rows(SiteEntry)).encode() for text in texts)  # and encrypted there


@pytest.mark.parametrize("times", [2, 3])
def test_a_message_that_comes_twice_is_one_entry_and_one_reply(web, meta, times):
    owner = person()
    project = project_of(owner, allowed=False)
    sender = _someone()
    _join(web, sender, _code(_open(web, owner, project)["url"]))
    one = wa.message(sender, text="Crane 2 down since 09:00.")
    for _ in range(times):
        wa.post(web, one)
    work()
    assert len(_rows(SiteEntry, SiteEntry.project_id == project)) == 1 and len(meta.to(sender)) == 2


@pytest.mark.parametrize("how", ["blocked", "closed", "new link", "left", "never joined", "wrong code"])
def test_a_phone_that_may_not_write_is_an_unknown_sender(web, meta, how):
    owner = person()
    project = project_of(owner, allowed=False)
    held = _open(web, owner, project)
    sender, code = _someone(), _code(held["url"])
    if how not in ("never joined", "wrong code"):
        _join(web, sender, code)
    if how == "blocked":
        (one,) = web.get(f"/v1/projects/{project}/site-log", headers=signed_in(owner)).json()["senders"]
        assert web.put(f"/v1/projects/{project}/site-log/senders/{one['id']}", json={"blocked": True},
                       headers=signed_in(owner)).status_code == 200
        _join(web, sender, code)  # the link does not bring a blocked phone back
    elif how == "closed":
        web.put(f"/v1/projects/{project}/site-log", json={"open": False}, headers=signed_in(owner))
        _open(web, owner, project)  # open again, with a new link: who wrote before writes no more
    elif how == "new link":
        fresh = web.post(f"/v1/projects/{project}/site-log/link", headers=signed_in(owner)).json()
        assert _code(fresh["url"]) != code
        sender = _someone()
        _join(web, sender, code)  # the old link
    elif how == "left":
        wa.post(web, wa.message(sender, button=wa.buttons(meta.to(sender)[0])["Leave"]))
        work()
        assert wa.words(meta.to(sender)[-1]) == site_log.WORDS[site_log.LEFT_NOW]
    elif how == "wrong code":
        _join(web, sender, "SITE-ABCD-EFGH")
    before = len(meta.to(sender))
    wa.post(web, wa.message(sender, text="Formwork struck on grid C."))
    work()
    assert _rows(SiteEntry, SiteEntry.project_id == project) == []
    said = [wa.words(m) for m in meta.to(sender)[before:]]
    assert said in ([service._fixed_reply()], [])  # the one fixed reply of the day, or it already went
    assert service._fixed_reply() in [wa.words(m) for m in meta.to(sender)]


@pytest.mark.parametrize("how", ["wrong code", "old link", "closed", "blocked", "its own old link", "project deleted"])
def test_a_phone_that_asks_for_another_project_and_does_not_get_in_writes_to_none(web, meta, how):
    """site_log.take, site_log._leave, site_log._asks_to_join"""
    owner = person()
    first, second = (project_of(owner, name, allowed=False) for name in ("Tower B", "Tower C"))
    sender, links = _someone(), {p: _code(_open(web, owner, p)["url"]) for p in (first, second)}
    code = {"wrong code": "SITE-ABCD-EFGH", "its own old link": links[first]}.get(how, links[second])
    if how == "blocked":
        _join(web, sender, code)
        (one,) = site_log.senders(second)
        site_log.set_blocked(second, one["id"], True)
    _join(web, sender, links[first])
    if how in ("old link", "its own old link"):
        web.post(f"/v1/projects/{second if how == 'old link' else first}/site-log/link", headers=signed_in(owner))
    elif how == "closed":
        web.put(f"/v1/projects/{second}/site-log", json={"open": False}, headers=signed_in(owner))
    elif how == "project deleted":
        projects.archive_project(second)
    _join(web, sender, code)
    assert wa.words(meta.to(sender)[-1]) == site_log.WORDS[site_log.LEFT_NOW]
    wa.post(web, wa.message(sender, text="For Tower C only: pour failed."))
    work()
    assert wa.words(meta.to(sender)[-1]) == service._fixed_reply() and _rows(SiteEntry, SiteEntry.project_id.in_([first, second])) == []


@pytest.mark.parametrize("text", ["See drawing SITE-PLAN-REV2 for grid C.", "Site log of today: 3 trucks."])
def test_a_report_that_only_looks_like_a_link_is_logged(web, meta, text):
    """site_log._asks_to_join"""
    owner = person()
    project = project_of(owner, allowed=False)
    sender = _someone()
    _join(web, sender, _code(_open(web, owner, project)["url"]))
    wa.post(web, wa.message(sender, text=text))
    work()
    assert wa.words(meta.to(sender)[-1]) == "Logged." and [e["words"] for e in site_log.entries(project)["entries"]] == [text]


@pytest.mark.parametrize("back", [False, True])
def test_a_deleted_project_takes_no_entry_until_it_is_restored(web, meta, back):
    """site_log._open_logs"""
    owner = person()
    project = project_of(owner, allowed=False)
    sender = _someone()
    _join(web, sender, _code(_open(web, owner, project)["url"]))
    projects.archive_project(project)
    if back:
        change(Project, Project.id == project, status="active")
    wa.post(web, wa.message(sender, text="Formwork struck on grid C."))
    work()
    assert len(_rows(SiteEntry, SiteEntry.project_id == project)) == int(back)
    assert wa.words(meta.to(sender)[-1]) == ("Logged." if back else service._fixed_reply())


@pytest.mark.parametrize("requests", [2, 4])
def test_a_log_opened_by_many_at_once_has_one_link(monkeypatch, requests):
    """site_log.set_open"""
    owner = person()
    project = project_of(owner, allowed=False)
    site_log.state(project)
    together, new = threading.Barrier(requests, timeout=5), site_log._new_code

    def code():
        try:
            together.wait()
        except threading.BrokenBarrierError:
            pass
        return new()
    monkeypatch.setattr(site_log, "_new_code", code)
    with ThreadPoolExecutor(requests) as pool:
        shown = list(pool.map(lambda _n: site_log.set_open(project, owner["id"], True), range(requests)))
    assert {one["url"] for one in shown} == {site_log.state(project)["url"]}


@pytest.mark.parametrize("second", ["Tower C", "Villa 7"])
def test_a_phone_writes_to_one_project_at_a_time(web, meta, second):
    owner = person()
    first, other = project_of(owner, "Tower B", allowed=False), project_of(owner, second, allowed=False)
    sender = _someone()
    _join(web, sender, _code(_open(web, owner, first)["url"]))
    wa.post(web, wa.message(sender, text="To the first."))
    _join(web, sender, _code(_open(web, owner, other)["url"]))
    wa.post(web, wa.message(sender, text="To the second."))
    work()
    assert [e["words"] for e in site_log.entries(first)["entries"]] == ["To the first."]
    assert [e["words"] for e in site_log.entries(other)["entries"]] == ["To the second."]
    assert sum(second in wa.words(m) for m in meta.to(sender)) == 1


@pytest.mark.parametrize("most", [1, 3])
def test_one_phone_is_logged_so_many_times_a_day_and_told_once(monkeypatch, web, meta, most):
    monkeypatch.setenv("SITE_LOG_MAX_A_DAY", str(most))
    owner = person()
    project = project_of(owner, allowed=False)
    sender = _someone()
    _join(web, sender, _code(_open(web, owner, project)["url"]))
    for n in range(most + 3):
        wa.post(web, wa.message(sender, text=f"Note {n}."))
    work()
    assert len(site_log.entries(project)["entries"]) == most
    assert [wa.words(m) for m in meta.to(sender)[1:]] == ["Logged."] * most + [site_log.WORDS[site_log.FULL]]


@pytest.mark.parametrize("button", ["chat:new", "projects:"])
def test_what_is_not_text_is_not_logged_and_the_phone_is_told(web, meta, button):
    owner = person()
    project = project_of(owner, allowed=False)
    sender = _someone()
    _join(web, sender, _code(_open(web, owner, project)["url"]))
    wa.post(web, wa.message(sender, button=button), wa.message(sender, type="image", image={"id": "1"}))
    work()
    assert site_log.entries(project)["entries"] == []
    assert [wa.words(m) for m in meta.to(sender)[1:]] == [site_log.WORDS[site_log.NOT_TEXT]] * 2


@pytest.mark.parametrize("question", QUESTIONS)
def test_a_connected_phone_asks_and_joins_no_site_log(web, meta, model, question):
    owner = person()
    project = project_of(owner)
    sender = connected(owner, project)
    code = _code(_open(web, owner, project)["url"])
    wa.post(web, wa.message(sender, text=f"Site log {code}"))
    work()
    assert wa.words(meta.to(sender)[-1]) == site_log.WORDS[site_log.CONNECTED] and model.sent == []
    wa.post(web, wa.message(sender, text=question))
    work(looks=2)
    assert model.asked() == [question] and _rows(SiteSender) == [] and site_log.entries(project)["entries"] == []


@pytest.mark.parametrize("role", ["user", "admin"])
@pytest.mark.parametrize("call", [("get", ""), ("put", ""), ("post", "/link"), ("get", "/entries"), ("put", "/senders/x")])
def test_who_cannot_open_the_project_finds_no_site_log_there(web, meta, role, call):
    owner, other = person(), person(role)
    project = project_of(owner, allowed=False)
    path = f"/v1/projects/{project}/site-log"
    opened = _open(web, owner, project)
    assert opened["url"].startswith("https://wa.me/97140000000?text=Site%20log%20SITE-") and opened["senders"] == []
    assert opened["qr"].startswith("<?xml") and "<svg" in opened["qr"]
    how, tail = call
    got = web.request(how.upper(), path + tail, headers=signed_in(other), json={"open": False, "blocked": True})
    assert got.status_code == 404 and site_log.state(project)["open"]


@pytest.mark.parametrize("switch", ["SITE_LOG_ENABLED", "WHATSAPP_ENABLED"])
def test_off_it_takes_nothing_and_its_routes_are_not_there(monkeypatch, web, meta, switch):
    owner = person()
    project = project_of(owner, allowed=False)
    sender = _someone()
    code = _code(_open(web, owner, project)["url"])
    _join(web, sender, code)
    monkeypatch.setenv(switch, "false")
    assert not features.on("site_log")
    assert web.get(f"/v1/projects/{project}/site-log", headers=signed_in(owner)).status_code == 404
    if switch == "SITE_LOG_ENABLED":
        wa.post(web, wa.message(sender, text="While it is off."))
        work()
        assert site_log.entries(project)["entries"] == []


@pytest.mark.parametrize("days", [2, 9])
def test_a_message_that_comes_days_late_is_logged_under_when_it_was_sent_and_gets_no_reply(web, meta, days):
    owner = person()
    project = project_of(owner, allowed=False)
    sender = _someone()
    _join(web, sender, _code(_open(web, owner, project)["url"]))
    sent = datetime.now(timezone.utc) - timedelta(days=days)
    wa.post(web, wa.message(sender, text="Sent with no signal.", timestamp=str(int(sent.timestamp()))))
    work()
    (entry,) = site_log.entries(project)["entries"]
    assert entry["sent_at"][:10] == sent.strftime("%Y-%m-%d") and len(meta.to(sender)) == 1


@pytest.mark.parametrize("entries", [1, 3])
def test_a_project_removed_for_good_takes_its_site_log_with_it(web, meta, entries):
    owner = person()
    project, other = project_of(owner, allowed=False), project_of(owner, "Another", allowed=False)
    for one in (project, other):
        sender = _someone()
        _join(web, sender, _code(_open(web, owner, one)["url"]))
        for n in range(entries):
            wa.post(web, wa.message(sender, text=f"Note {n}."))
    work()
    projects.archive_project(project)
    projects.purge_archived_project(project)
    for table in (SiteLog, SiteSender, SiteEntry):
        assert _rows(table, table.project_id == project) == []
    assert len(_rows(SiteEntry, SiteEntry.project_id == other)) == entries
