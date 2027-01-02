"""A project's site log: phones with no account write to it over WhatsApp, the
project reads it. Meta is a server on this machine (tests/meta_on_this_machine.py);
the webhook, the store and the loop are the real ones."""
from __future__ import annotations

import asyncio
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import select

from app.agents.base import site_log_tools
from app.agents.core import tool_registry
from app.agents.driver import context
from app.core import agent_memory, features, projects, turn_facts, users
from app.core.confirm import utc
from app.core.db import SessionLocal
from app.core.models import Project, SiteEntry, SiteLog, SiteSender, WhatsAppInbound
from app.core.whatsapp import service, site_log, store
from app.routers import site_log as door
from tests import meta_on_this_machine as wa
from tests._fixture_values import PASSWORD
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


def _ago(hours):
    """A moment ``hours`` ago, as Meta writes when a message was sent."""
    return str(int((datetime.now(timezone.utc) - timedelta(hours=hours)).timestamp()))


def _logged(project):
    return [e["words"] for e in site_log.entries(project)["entries"]]


def _said(meta, sender):
    """The words of everything that was sent to the phone, by anything."""
    return [wa.words(m) for m in meta.to(sender)]


def _became(project):
    """What became of each message the site log took for the project."""
    return sorted(r["kind"] for r in _rows(WhatsAppInbound, WhatsAppInbound.project_id == project))


def _connects(user, sender):
    """The phone sends the account's code, as ``tests.whatsapp_people.connected``
    has a new phone do, and stops before the account takes it."""
    code = store.new_code(user["id"], users.password_fingerprint(user), "Asia/Dubai")
    store.receive({"id": f"wamid.{os.urandom(6).hex()}", "sender": sender, "kind": store.TEXT, "words": f"Connect {code}",
                   "moved": False}, wa.number_of(sender), "2026-01-01", 100)
    held = store.link_of(user["id"])
    for row in store.inbound(WhatsAppInbound.link_id == held["id"]):
        store.move(row["message_id"], store.NEW, state=store.DONE)
    return held


def post_from(web, sender, name, text, phone="971507654321"):
    """A message as Meta posts it when it sends the person's WhatsApp name along."""
    body = wa.payload([wa.message(sender, text=text, phone=phone)])
    body["entry"][0]["changes"][0]["value"]["contacts"] = [{"wa_id": phone, "profile": {"name": name}}]
    raw = json.dumps(body).encode()
    return web.post("/v1/whatsapp/webhook", content=raw, headers=wa.signed(raw))


@pytest.mark.parametrize("texts", [["Pour of slab L3 done 14:20."], ["صب البلاطة انتهى", "Rebar delivery late, 2 trucks."]])
def test_a_phone_with_no_account_joins_by_the_link_and_what_it_sends_is_logged(web, meta, model, texts):
    """site_log.take, site_log._its, door.entries"""
    owner = person()
    project = project_of(owner, "Tower B", allowed=False)
    held = _open(web, owner, project)
    sender = _someone()
    post_from(web, sender, "Ali Hassan", f"Site log {_code(held['url'])}")
    work()
    assert _became(project) == [site_log.JOINED] and meta.to(sender) == []
    for text in texts:
        post_from(web, sender, "Ali Hassan", text)
    work()
    assert _became(project) == [site_log.ENTRY] * len(texts) + [site_log.JOINED]
    assert meta.to(sender) == []  # the site log collects: nothing goes back to the phone
    got = web.get(f"/v1/projects/{project}/site-log/entries", headers=signed_in(owner)).json()
    assert [e["words"] for e in got["entries"]] == texts and got["count"] == len(texts)
    assert {(e["from"]["name"], e["from"]["phone_ending"]) for e in got["entries"]} == {("Ali Hassan", "4321")}
    assert model.sent == []  # nothing is asked of the model
    assert all(r["body_enc"] is None for r in _rows(WhatsAppInbound))  # the words are in the log alone
    assert all(text.encode() not in repr(_rows(SiteEntry)).encode() for text in texts)  # and encrypted there


@pytest.mark.parametrize("times", [2, 3])
def test_a_message_that_comes_twice_is_one_entry(web, meta, times):
    owner = person()
    project = project_of(owner, allowed=False)
    sender = _someone()
    _join(web, sender, _code(_open(web, owner, project)["url"]))
    one = wa.message(sender, text="Crane 2 down since 09:00.")
    for _ in range(times):
        wa.post(web, one)
    work()
    assert len(_rows(SiteEntry, SiteEntry.project_id == project)) == 1 and meta.to(sender) == []


@pytest.mark.parametrize("how", ["blocked", "closed", "new link", "never joined", "wrong code"])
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
    """site_log.take, site_log.leave, site_log._asked"""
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
    assert [r["state"] for r in _rows(SiteSender, SiteSender.project_id == first)] == [site_log.LEFT]
    assert meta.to(sender) == []
    wa.post(web, wa.message(sender, text="For Tower C only: pour failed."))
    work()
    assert wa.words(meta.to(sender)[-1]) == service._fixed_reply() and _rows(SiteEntry, SiteEntry.project_id.in_([first, second])) == []


@pytest.mark.parametrize("text", ["See drawing SITE-PLAN-REV2 for grid C.", "Site log of today: 3 trucks."])
def test_a_report_that_only_looks_like_a_link_is_logged(web, meta, text):
    """site_log._asked"""
    owner = person()
    project = project_of(owner, allowed=False)
    sender = _someone()
    _join(web, sender, _code(_open(web, owner, project)["url"]))
    wa.post(web, wa.message(sender, text=text))
    work()
    assert meta.to(sender) == [] and [e["words"] for e in site_log.entries(project)["entries"]] == [text]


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
    assert _said(meta, sender) == ([] if back else [service._fixed_reply()])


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
    assert meta.to(sender) == []


@pytest.mark.parametrize("most", [1, 3])
def test_one_phone_is_logged_so_many_times_a_day(monkeypatch, web, meta, most):
    monkeypatch.setenv("SITE_LOG_MAX_A_DAY", str(most))
    owner = person()
    project = project_of(owner, allowed=False)
    sender = _someone()
    _join(web, sender, _code(_open(web, owner, project)["url"]))
    for n in range(most + 3):
        wa.post(web, wa.message(sender, text=f"Note {n}."))
    work()
    assert len(site_log.entries(project)["entries"]) == most
    assert _became(project).count(site_log.FULL) == 3 and meta.to(sender) == []


@pytest.mark.parametrize("button", ["chat:new", "projects:"])
def test_what_is_not_text_is_not_logged(web, meta, button):
    owner = person()
    project = project_of(owner, allowed=False)
    sender = _someone()
    _join(web, sender, _code(_open(web, owner, project)["url"]))
    wa.post(web, wa.message(sender, button=button), wa.message(sender, type="image", image={"id": "1"}))
    work()
    assert site_log.entries(project)["entries"] == []
    assert _became(project).count(site_log.NOT_TEXT) == 2 and meta.to(sender) == []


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
    """door._project, door.set_open, door._drawn"""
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
    offered = "read_site_log" not in tool_registry.unavailable()
    monkeypatch.setenv(switch, "false")
    assert not features.on("site_log") and offered and "read_site_log" in tool_registry.unavailable()
    assert web.get(f"/v1/projects/{project}/site-log", headers=signed_in(owner)).status_code == 404
    if switch == "SITE_LOG_ENABLED":
        wa.post(web, wa.message(sender, text="While it is off."))
        work()
        assert site_log.entries(project)["entries"] == []


@pytest.mark.parametrize("days", [2, 9])
def test_a_message_that_comes_days_late_is_logged_under_when_it_was_sent_and_gets_no_reply(web, meta, days):
    """site_log.take"""
    owner = person()
    project = project_of(owner, allowed=False)
    sender = _someone()
    _join(web, sender, _code(_open(web, owner, project)["url"]), timestamp=_ago(24 * days + 1))  # it wrote here by then
    sent = datetime.now(timezone.utc) - timedelta(days=days)
    wa.post(web, wa.message(sender, text="Sent with no signal.", timestamp=str(int(sent.timestamp()))))
    work()
    (entry,) = site_log.entries(project)["entries"]
    assert entry["sent_at"][:10] == sent.strftime("%Y-%m-%d") and meta.to(sender) == []


WRONG = ["Site log SITE-AB0D-EFGH", "SITE-AB1D-EFGH", "Site log SITE-ABCD-EFG", "Site log SITE-ABCDEFGH", "SITE-ABCD-EFGH.",
         "Site log: SITE-ABCD-EFGH", "site log site-abcd-efgh please", "Site log nothing"]


@pytest.mark.parametrize("written", WRONG)
def test_a_links_message_whose_code_opens_nothing_takes_the_phone_out_of_its_log(web, meta, written):
    """site_log.take, site_log._asked, site_log.log_of_code, site_log.leave"""
    owner = person()
    first, second = (project_of(owner, name, allowed=False) for name in ("Tower B", "Tower C"))
    sender, links = _someone(), {p: _code(_open(web, owner, p)["url"]) for p in (first, second)}
    _join(web, sender, links[first])
    wa.post(web, wa.message(sender, text=written))
    work()
    assert _became(first) == [site_log.JOINED, site_log.LEFT_NOW] and meta.to(sender) == []
    wa.post(web, wa.message(sender, text="For Tower C only."))
    work()
    assert (_logged(first), _logged(second)) == ([], []) and wa.words(meta.to(sender)[-1]) == service._fixed_reply()


@pytest.mark.parametrize("written", ["{code}", "site log: {code}.", "SITE LOG {code}", "Site log {code} thanks", "{lower}",
                                     "Site log\n{code}"])
def test_a_links_message_with_the_projects_code_joins_in_each_form_it_is_written_in(web, meta, written):
    """site_log._asked, site_log.log_of_code, site_log.take"""
    owner = person()
    first, second = (project_of(owner, name, allowed=False) for name in ("Tower B", "Tower C"))
    sender, links = _someone(), {p: _code(_open(web, owner, p)["url"]) for p in (first, second)}
    _join(web, sender, links[first])
    wa.post(web, wa.message(sender, text=written.format(code=links[second], lower=links[second].lower())))
    work()
    assert _became(second) == [site_log.JOINED] and meta.to(sender) == []
    wa.post(web, wa.message(sender, text="To the second."))
    work()
    assert (_logged(first), _logged(second)) == ([], ["To the second."])


@pytest.mark.parametrize("hours,where", [(2, "first"), (0.5, "second"), (5, None)])
def test_a_report_that_comes_late_is_logged_where_its_phone_wrote_when_it_was_sent(web, meta, hours, where):
    """site_log.take, site_log._wrote_to"""
    owner = person()
    first, second = (project_of(owner, name, allowed=False) for name in ("Tower B", "Tower C"))
    sender, links = _someone(), {p: _code(_open(web, owner, p)["url"]) for p in (first, second)}
    _join(web, sender, links[first], timestamp=_ago(3))
    _join(web, sender, links[second], timestamp=_ago(1))
    before = len(meta.to(sender))
    wa.post(web, wa.message(sender, text="For Tower B: claim against C.", timestamp=_ago(hours)))
    work()
    kept_in = {"first": first, "second": second}.get(where)
    assert {p: _logged(p) for p in (first, second)} == {
        p: ["For Tower B: claim against C."] if p == kept_in else [] for p in (first, second)}
    assert _said(meta, sender)[before:] == ([] if where else [service._fixed_reply()])


@pytest.mark.parametrize("how", ["closed", "blocked", "deleted", "joined again"])
def test_a_late_report_for_a_log_that_takes_nothing_from_its_phone_any_more_is_logged_nowhere(web, meta, how):
    """site_log._wrote_to, site_log.set_blocked, site_log.set_open"""
    owner = person()
    first, second = (project_of(owner, name, allowed=False) for name in ("Tower B", "Tower C"))
    sender, links = _someone(), {p: _code(_open(web, owner, p)["url"]) for p in (first, second)}
    _join(web, sender, links[first], timestamp=_ago(3))
    _join(web, sender, links[second], timestamp=_ago(1))
    if how == "joined again":  # a log keeps one time of joining for a phone: what it sent before it left is not placed
        _join(web, sender, links[first], timestamp=_ago(0.5))
    elif how == "closed":
        assert site_log.set_open(first, owner["id"], False) == {"open": False, "url": None, "opened_at": None}
    elif how == "blocked":
        (one,) = site_log.senders(first)
        assert site_log.set_blocked(first, one["id"], True)
    else:
        projects.archive_project(first)
    wa.post(web, wa.message(sender, text="For Tower B: claim against C.", timestamp=_ago(2)))
    work()
    assert (_rows(SiteEntry), wa.words(meta.to(sender)[-1])) == ([], service._fixed_reply())


@pytest.mark.parametrize("hours", [2, 2.5])
def test_a_link_older_than_what_the_phone_did_since_changes_nothing(web, meta, hours):
    """site_log.take, site_log._changed_last"""
    owner = person()
    first, second = (project_of(owner, name, allowed=False) for name in ("Tower B", "Tower C"))
    sender, links = _someone(), {p: _code(_open(web, owner, p)["url"]) for p in (first, second)}
    _join(web, sender, links[first], timestamp=_ago(3))
    _join(web, sender, links[second], timestamp=_ago(1))
    wa.post(web, wa.message(sender, text=f"Site log {links[first]}", timestamp=_ago(hours)))
    wa.post(web, wa.message(sender, text="For C now."))
    work()
    assert (_logged(first), _logged(second)) == ([], ["For C now."]) and meta.to(sender) == []


@pytest.mark.parametrize("then", ["asked for an account", "connected", "let go by the account", "password changed"])
def test_a_phone_that_ties_itself_to_an_account_writes_to_no_site_log_from_then_on(web, meta, model, then):
    """store.receive, site_log.leave, site_log.take"""
    owner, user = person(), person()
    project = project_of(owner, "Tower B", allowed=False)
    sender, code = _someone(), _code(_open(web, owner, project)["url"])
    _join(web, sender, code)
    held = _connects(user, sender)
    assert [r["state"] for r in _rows(SiteSender)] == [site_log.LEFT]
    if then != "asked for an account":
        assert store.move_link(held["id"], store.PENDING, state=store.CLAIMED) and store.connect(user["id"])
    if then == "let go by the account":
        assert store.unlink(user["id"])
    elif then == "password changed":
        users.set_password(user["id"], "another-" + PASSWORD)
    for text in ("How late is the slab on L3?", f"Site log {code}", "And the rebar?"):
        wa.post(web, wa.message(sender, text=text))
        work()
    joined_again = then == "let go by the account"  # no account holds it: it is a phone like any other again
    assert [r["state"] for r in _rows(SiteSender)] == [site_log.ACTIVE if joined_again else site_log.LEFT]
    assert _logged(project) == (["And the rebar?"] if joined_again else [])


@pytest.mark.parametrize("call", [("put", "", {"open": False}), ("post", "/link", None), ("put", "/senders/x", {"blocked": True})])
def test_who_can_read_the_project_but_not_change_it_sees_no_link_and_changes_nothing(web, meta, call):
    """door._owned, door._whole, door.read, door._project"""
    owner, reader = person(), person()
    project = project_of(owner, allowed=False)
    change(Project, Project.id == project, origin="admin_drive_approved", is_approved=True)
    path, opened = f"/v1/projects/{project}/site-log", _open(web, owner, project)
    got = web.get(path, headers=signed_in(reader))
    assert (got.status_code, got.json()) == (200, {"open": True, "may_change": False})
    how, tail, body = call
    assert web.request(how.upper(), path + tail, headers=signed_in(reader), json=body).status_code == 403
    assert web.get(path, headers=signed_in(owner)).json()["url"] == opened["url"]


@pytest.mark.parametrize("phones", [1, 2])
def test_the_owner_reads_the_link_its_code_to_print_and_the_phones_that_write(web, meta, phones):
    """door.read, door._whole, door._drawn, site_log.senders"""
    owner = person()
    project = project_of(owner, allowed=False)
    opened = _open(web, owner, project)
    senders = [_someone() for _ in range(phones)]
    for sender in senders:
        _join(web, sender, _code(opened["url"]))
    got = web.get(f"/v1/projects/{project}/site-log", headers=signed_in(owner)).json()
    assert (got["open"], got["may_change"], got["url"]) == (True, True, opened["url"])
    assert got["qr"].startswith("<?xml") and "<svg" in got["qr"] and got["qr"] == door._drawn(opened["url"])
    assert sorted(one["phone"] for one in got["senders"]) == sorted(wa.number_of(sender) for sender in senders)
    assert {one["state"] for one in got["senders"]} == {site_log.ACTIVE}


@pytest.mark.parametrize("is_open", [True, False])
def test_a_new_link_is_given_for_an_open_log_alone_and_the_old_one_stops(web, meta, is_open):
    """door.new_link, site_log.new_link"""
    owner = person()
    project = project_of(owner, allowed=False)
    path, old = f"/v1/projects/{project}/site-log", _open(web, owner, project)["url"]
    if not is_open:
        web.put(path, json={"open": False}, headers=signed_in(owner))
    got = web.post(path + "/link", headers=signed_in(owner))
    assert got.status_code == (200 if is_open else 409)
    assert (site_log.new_link(project) is None) == (not is_open)
    if is_open:
        assert got.json()["url"] != old and got.json()["url"].startswith(old[:old.index("SITE-")])
        assert site_log.state(project)["url"] not in (old, got.json()["url"])  # the second call above gave another


@pytest.mark.parametrize("whom", ["its phone", "no phone of this log", "a phone of another log"])
def test_the_owner_blocks_a_phone_of_this_log_and_no_other(web, meta, whom):
    """door.block, site_log.set_blocked"""
    owner = person()
    project, other = project_of(owner, allowed=False), project_of(owner, "Another", allowed=False)
    here, there = _someone(), _someone()
    _join(web, here, _code(_open(web, owner, project)["url"]))
    _join(web, there, _code(_open(web, owner, other)["url"]))
    (mine,), (theirs,) = site_log.senders(project), site_log.senders(other)
    sender_id = {"its phone": mine["id"], "no phone of this log": "x", "a phone of another log": theirs["id"]}[whom]
    got = web.put(f"/v1/projects/{project}/site-log/senders/{sender_id}", json={"blocked": True}, headers=signed_in(owner))
    assert got.status_code == (200 if whom == "its phone" else 404)
    assert [one["state"] for one in site_log.senders(project)] == [site_log.BLOCKED if whom == "its phone" else site_log.ACTIVE]
    assert [one["state"] for one in site_log.senders(other)] == [site_log.ACTIVE]
    if whom == "its phone":
        assert [one["state"] for one in got.json()["senders"]] == [site_log.BLOCKED]


@pytest.mark.parametrize("entries", [0, 1, 3])
def test_the_summary_of_a_log_is_how_many_entries_it_has_and_when_the_last_was_sent(web, meta, entries):
    """site_log.summary"""
    owner = person()
    project = project_of(owner, allowed=False)
    sender = _someone()
    _join(web, sender, _code(_open(web, owner, project)["url"]), timestamp=_ago(10))
    for n in range(entries):
        wa.post(web, wa.message(sender, text=f"Note {n}.", timestamp=_ago(entries - n)))
    work()
    last = max((e["sent_at"] for e in site_log.entries(project)["entries"]), default=None)
    assert site_log.summary(project) == ({"count": entries, "last_sent_at": last} if entries else None)
    assert site_log.summary("") is None and site_log.summary(None) is None


@pytest.mark.parametrize("hours", [1, 30])
def test_a_log_is_opened_and_a_phone_blocked_at_the_moment_given(hours):
    """site_log._now, site_log.set_open, site_log.set_blocked"""
    owner = person()
    project = project_of(owner, allowed=False)
    then = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(hours=hours)
    assert site_log.set_open(project, owner["id"], True, now=then)["opened_at"] == utc(then)
    assert site_log.set_open(project, owner["id"], False, now=then) == {"open": False, "url": None, "opened_at": None}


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


# -- the model reads it -------------------------------------------------------------

def _call(name, **args):
    return {"content": "", "tool_calls": [{"id": "c1", "type": "function",
                                            "function": {"name": name, "arguments": json.dumps(args)}}]}


@pytest.mark.parametrize("report,figure", [("2 trucks of rebar came late, at 14:20.", "2"), ("Slab L3: 185 m3 poured.", "185")])
def test_the_model_reads_the_log_and_its_answer_keeps_the_reported_figure(web, meta, model, report, figure):
    owner = person()
    project = project_of(owner, "Tower B")
    code = _code(_open(web, owner, project)["url"])
    site = _someone()
    post_from(web, site, "Ali Hassan", f"Site log {code}")
    post_from(web, site, "Ali Hassan", report)
    work()
    asker = connected(owner, project)
    model.replies = [_call("read_site_log"), {"content": f"The site log has this from Ali Hassan: {report}"}]
    wa.post(web, wa.message(asker, text="What came in from site today?"))
    work(looks=3)
    read = [m for turn in model.sent for m in turn if m.get("role") == "tool"]
    assert read and report in read[-1]["content"] and "Not verified" in read[-1]["content"]
    assert '"from": "Ali Hassan"' in read[-1]["content"] and '"phone_ending": "4321"' in read[-1]["content"]
    held = store.link_of(owner["id"])
    said = [m for m in agent_memory.get_messages(held["conversation_id"], limit=None) if m["role"] == "assistant"][-1]
    assert figure in said["content"] and "Ali Hassan" in said["content"]
    assert said["content"].endswith(report)  # no line is added under it: the answer credits the report in its own words
    assert "Reported from site" not in said["content"] and "Calculated with" not in said["content"]


@pytest.mark.parametrize("answer", ["The specification limits a free fall to 1.8 m.", "Fresh concrete is placed at no more than 32 degrees."])
def test_an_answer_that_read_the_log_and_does_not_name_it_is_not_credited_to_it(web, meta, model, answer):
    """sources.tool_credit_lines"""
    owner = person()
    project = project_of(owner, "Tower B")
    site = _someone()
    post_from(web, site, "Ali Hassan", f"Site log {_code(_open(web, owner, project)['url'])}")
    post_from(web, site, "Ali Hassan", "Crane 2 is down.")
    work()
    asker = connected(owner, project)
    model.replies = [_call("read_site_log"), {"content": answer}]
    wa.post(web, wa.message(asker, text="What does the specification say?"))
    work(looks=3)
    assert [m for turn in model.sent for m in turn if m.get("role") == "tool"]  # the log was read
    held = store.link_of(owner["id"])
    said = [m for m in agent_memory.get_messages(held["conversation_id"], limit=None) if m["role"] == "assistant"][-1]
    assert answer in said["content"] and "Reported from site" not in said["content"] and "Site log" not in said["content"]


@pytest.mark.parametrize("zone,local", [("Asia/Dubai", "10:29"), ("America/New_York", "01:29"), ("", "06:29")])
def test_a_time_is_read_on_the_users_clock(web, meta, zone, local):
    """site_log_tools.handle_read_site_log, site_log_tools._utc"""
    owner = person()
    project = project_of(owner)
    code = _code(_open(web, owner, project)["url"])
    site, sent = _someone(), datetime(2027, 1, 4, 6, 29, tzinfo=timezone.utc)
    _join(web, site, code)
    wa.post(web, wa.message(site, text="Slab L3: 185 m3 poured."))
    change(SiteEntry, SiteEntry.project_id == project, sent_at="2027-01-04T06:29:00Z")
    assert local == (sent.astimezone(ZoneInfo(zone)) if zone else sent).strftime("%H:%M")
    hour, minute = int(local[:2]), local[3:]
    before, after = (f"2027-01-04T{hour + step:02}:{minute}" for step in (-1, 1))

    def count(**args):
        token = turn_facts.set(turn_facts.Facts(zone=zone))
        try:
            got = asyncio.run(site_log_tools.handle_read_site_log(tool_registry.ToolCall(
                agent=None, name="read_site_log", args=args, project_id=project)))
        finally:
            turn_facts._CURRENT.reset(token)
        return got["result"].get("count", "refused")
    assert count(since=before) == count(until=after) == count(since=before, until=after) == 1
    assert count(since=after) == count(until=before) == 0
    assert count(since="2027-01-04T07:29+01:00", until="2027-01-04T07:30+01:00") == 1
    assert count(until="2027-01-04T06:29:00Z#0") == 1  # none of that second read yet
    assert count(until="2027-01-04T06:29:00Z#1") == count(until="2027-01-04T06:29:00Z#7") == 0  # never more than it holds
    assert count(until="2027-01-04T06:29:00Z#one") == count(until="#1") == count(until="9999-12-31T23:59:59Z#1") == "refused"
    for not_one in ("2027-01-04T06:29:00Z#one", "#1", "2027-01-04T06:29:00Z#" + "1" * 10):  # refused in the tool's own words, which name what to pass
        assert "is not a `read_earlier_until` as a read gave it. Nothing was read." in _read(project, zone, until=not_one)["result"]["error"]
    assert count(since="last week") == "refused"
    assert count(since="0001-01-01T00:00+14:00") == "refused"


@pytest.mark.parametrize("entries", [0, 1, 2])
def test_a_turn_is_told_that_there_is_a_site_log_only_when_something_is_in_it(web, meta, model, entries):
    owner = person()
    project = project_of(owner, "Tower B")
    site = _someone()
    _join(web, site, _code(_open(web, owner, project)["url"]))
    for n in range(entries):
        wa.post(web, wa.message(site, text=f"Note {n}."))
    work()
    asker = connected(owner, project)
    wa.post(web, wa.message(asker, text=QUESTIONS[0]))
    work(looks=3)
    system = "\n".join(m["content"] for m in model.sent[0] if m["role"] == "system")
    assert (f"This project has a site log: {entries} {'entry' if entries == 1 else 'entries'} sent" in system) == bool(entries)
    assert "Note 0." not in system


@pytest.mark.parametrize("zone,shown", [("Asia/Dubai", "Monday 2027-01-04 10:29"), ("", "Monday 2027-01-04 06:29 UTC")])
def test_a_stored_time_is_shown_on_the_users_clock_or_in_utc(zone, shown):
    """site_log_tools._shown"""
    assert site_log_tools._shown("2027-01-04T06:29:00Z", ZoneInfo(zone) if zone else None) == shown


@pytest.mark.parametrize("switch,offered", [("true", True), ("false", False)])
def test_the_read_tool_is_offered_only_while_the_site_log_is_on(monkeypatch, switch, offered):
    """site_log_tools._available"""
    monkeypatch.setenv("SITE_LOG_ENABLED", switch)
    assert site_log_tools._available() is offered


@pytest.mark.parametrize("project", [None, ""])
def test_a_chat_in_no_project_reads_no_site_log(project):
    """site_log_tools.handle_read_site_log"""
    got = asyncio.run(site_log_tools.handle_read_site_log(tool_registry.ToolCall(
        agent=None, name="read_site_log", args={}, project_id=project)))
    assert got["ok"] is False and got["result"]["error"].startswith("This chat is in no project")


@pytest.mark.parametrize("entries", [1, 3])
def test_the_line_of_a_turn_says_how_many_entries_there_are_and_when_the_last_was_sent(web, meta, entries):
    """context.site_log_line"""
    owner = person()
    project = project_of(owner)
    site = _someone()
    _join(web, site, _code(_open(web, owner, project)["url"]))
    for n in range(entries):
        wa.post(web, wa.message(site, text=f"Note {n}."))
    last = site_log.summary(projects.storage_project_id(project))["last_sent_at"]
    line = context.site_log_line(project)
    assert line.startswith(f"This project has a site log: {entries} {'entry' if entries == 1 else 'entries'} sent")
    assert f"the last one sent {last} (UTC)" in line and "Note 0." not in line


@pytest.mark.parametrize("switch", ["SITE_LOG_ENABLED", "WHATSAPP_ENABLED"])
def test_a_turn_gets_no_line_while_the_site_log_is_off(monkeypatch, web, meta, switch):
    """context.site_log_line"""
    owner = person()
    project = project_of(owner)
    site = _someone()
    _join(web, site, _code(_open(web, owner, project)["url"]))
    wa.post(web, wa.message(site, text="Note 0."))
    on = context.site_log_line(project)
    monkeypatch.setenv(switch, "false")
    assert on.startswith("This project has a site log: 1 entry") and context.site_log_line(project) == ""



@pytest.mark.parametrize("entries", [60, 130])
def test_the_model_reads_the_whole_log_when_no_time_is_given(web, meta, entries):
    """site_log_tools.handle_read_site_log"""
    owner = person()
    project = project_of(owner)
    site = _someone()
    _join(web, site, _code(_open(web, owner, project)["url"]))
    for n in range(entries):
        wa.post(web, wa.message(site, text=f"Note {n}."))
    got = asyncio.run(site_log_tools.handle_read_site_log(tool_registry.ToolCall(
        agent=None, name="read_site_log", args={}, project_id=project)))["result"]
    assert (got["count"], got["returned"], "left_out" in got) == (entries, entries, False)
    assert {e["words"] for e in got["entries"]} == {f"Note {n}." for n in range(entries)}


@pytest.mark.parametrize("most", [3, 4])
def test_a_log_longer_than_one_read_returns_its_newest_and_says_how_many_are_left_out(monkeypatch, web, meta, most):
    """site_log_tools.handle_read_site_log"""
    monkeypatch.setattr(site_log_tools, "MOST", most)
    owner = person()
    project = project_of(owner)
    site = _someone()
    _join(web, site, _code(_open(web, owner, project)["url"]), timestamp=_ago(8))
    for n in range(6):
        wa.post(web, wa.message(site, text=f"Note {n}.", timestamp=_ago(6 - n)))
    got = asyncio.run(site_log_tools.handle_read_site_log(tool_registry.ToolCall(
        agent=None, name="read_site_log", args={}, project_id=project)))["result"]
    assert (got["count"], got["returned"], got["left_out"]) == (6, most, 6 - most)
    assert [e["words"] for e in got["entries"]] == [f"Note {n}." for n in range(6 - most, 6)]


@pytest.mark.parametrize("missing", ["WHATSAPP_ASK_ENABLED", "WHATSAPP_ACCESS_TOKEN"])
def test_the_site_log_takes_reports_with_asking_from_the_phone_off_and_nothing_is_sent_to_anyone(web, meta, monkeypatch, missing):
    """store.receive, site_log.take"""
    owner = person()
    project = project_of(owner, "Tower B", allowed=False)
    code = _code(_open(web, owner, project)["url"])
    monkeypatch.delenv(missing)
    assert features.on("site_log") and not features.on("whatsapp")
    site, stranger = _someone(), _someone()
    post_from(web, site, "Ali Hassan", f"Site log {code}")
    post_from(web, site, "Ali Hassan", "Crane 2 is down.")
    wa.post(web, wa.message(stranger, text="Who is this?"))
    work()
    assert _logged(project) == ["Crane 2 is down."] and meta.sent == []


@pytest.mark.parametrize("missing", ["WHATSAPP_ASK_ENABLED", "WHATSAPP_ACCESS_TOKEN"])
def test_a_turn_is_told_the_day_while_the_site_log_is_on_with_asking_from_the_phone_off(monkeypatch, missing):
    """turn_facts.dated_by"""
    monkeypatch.delenv(missing)
    monkeypatch.delenv("SCHEDULER_ENABLED", raising=False)
    monkeypatch.delenv("EARLIER_CHATS_ENABLED", raising=False)
    assert features.on("site_log") and not features.on("whatsapp")
    told = turn_facts.block()  # a turn on the page
    monkeypatch.setenv("SITE_LOG_ENABLED", "false")
    assert told and turn_facts.block() == ""


def _long(n, length, letter="x"):
    return f"Update {n:03d}: " + letter * length


@pytest.mark.parametrize("length,letter", [(160, "x"), (260, "x"), (160, "°")])
def test_what_the_model_is_sent_of_a_long_log_is_not_cut_and_holds_the_newest_entries(web, meta, model, length, letter):
    """site_log_tools._first_that_fits, site_log_tools._size, site_log_tools.handle_read_site_log"""
    owner = person()
    project = project_of(owner, "Tower B")
    site = _someone()
    _join(web, site, _code(_open(web, owner, project)["url"]), timestamp=_ago(3))
    for n in range(130):
        wa.post(web, wa.message(site, text=_long(n, length, letter), timestamp=_ago(2 - n / 100)))
    work()
    asker = connected(owner, project)
    model.replies = [_call("read_site_log"), {"content": "The site log has it."}]
    wa.post(web, wa.message(asker, text="What came in from site?"))
    work(looks=3)
    (sent,) = [m["content"] for turn in model.sent[-1:] for m in turn if m.get("role") == "tool"]
    got = json.loads(sent)  # as the model is given it: whole, and not an outline of a cut result
    read = got["result"]
    assert "truncated" not in got and (read["count"], read["returned"] + read["left_out"]) == (130, 130)
    assert [e["words"] for e in read["entries"]] == [_long(n, length, letter) for n in range(read["left_out"], 130)]
    assert 0 < read["left_out"] < 130 and read["read_earlier_until"]


def _read(project, zone="", **args):
    token = turn_facts.set(turn_facts.Facts(zone=zone))
    try:
        return asyncio.run(site_log_tools.handle_read_site_log(tool_registry.ToolCall(
            agent=None, name="read_site_log", args=args, project_id=project)))
    finally:
        turn_facts._CURRENT.reset(token)


@pytest.mark.parametrize("room,zone,most", [(700, "", 2000), (2500, "", 2000), (700, "America/New_York", 2000), (2500, "", 3)])
def test_a_long_log_read_in_parts_gives_every_entry_once(monkeypatch, web, meta, room, zone, most):
    """site_log_tools._first_that_fits, site_log_tools._earlier, site_log.entries"""
    monkeypatch.setattr(site_log_tools, "ROOM", room)
    monkeypatch.setattr(site_log_tools, "MOST", most)  # 3: one read looks at less than one second holds
    owner = person()
    project = project_of(owner)
    site = _someone()
    _join(web, site, _code(_open(web, owner, project)["url"]), timestamp=_ago(3))
    for n in range(40):  # four a second: a part may end between two of one second
        wa.post(web, wa.message(site, text=f"Note {n}.", timestamp=_ago(2 - (n // 4) / 3600)))
    change(SiteEntry, SiteEntry.project_id == projects.storage_project_id(project), received_at="2027-01-01T00:00:00Z")
    stored = site_log.entries(projects.storage_project_id(project), limit=40)["entries"]
    assert [(e["sent_at"], e["id"]) for e in stored] == sorted((e["sent_at"], e["id"]) for e in stored)  # one order
    whole = [e["words"] for e in stored]
    parts, until = [], None
    while True:
        got = _read(project, zone, **({"until": until} if until else {}))["result"]
        parts.insert(0, [e["words"] for e in got["entries"]])
        assert got["count"] == 40 - sum(len(p) for p in parts[1:]) and got["returned"] == len(parts[0])
        until = got.get("read_earlier_until")
        if not until:
            break
        assert got["left_out"] == 40 - sum(len(p) for p in parts)
    assert len(parts) > 1 and [w for p in parts for w in p] == whole and sorted(whole) == sorted(f"Note {n}." for n in range(40))
    assert any(len(p) % 4 for p in parts)  # a part did end inside a second


@pytest.mark.parametrize("letter", ["x", "°"])
def test_an_entry_longer_than_one_read_comes_with_its_first_words_and_says_so(web, meta, letter):
    """site_log_tools._whole_or_cut"""
    from app.agents.driver import loop

    owner = person()
    project = project_of(owner)
    site = _someone()
    _join(web, site, _code(_open(web, owner, project)["url"]))
    wa.post(web, wa.message(site, text="Pour done."))
    wa.post(web, wa.message(site, text=letter * store.MAX_WORDS))  # the longest message that is taken in
    got = _read(project)
    out = json.dumps(got, default=str)  # as a turn writes a tool result out
    read, (entry,) = got["result"], got["result"]["entries"]
    assert loop._shown_to_model(out) == out and (read["count"], read["returned"], read["left_out"]) == (2, 1, 1)
    kept = len(entry["words"])
    assert 0 < kept < store.MAX_WORDS and entry["words"] == letter * kept
    assert entry["words_cut"] == f"the first {kept} of {store.MAX_WORDS} characters"
    (earlier,) = _read(project, until=read["read_earlier_until"])["result"]["entries"]
    assert earlier["words"] == "Pour done." and "words_cut" not in earlier


@pytest.mark.parametrize("said", ["The site log has this from Ali Hassan: 185 m3.", "The site-log entry of 2 January says 185 m3.",
                                  "The composite log of borehole 3 says 4.", "Ali Hassan reported from site: 185 m3."])
def test_no_line_is_added_for_a_read_of_the_site_log_however_the_answer_is_worded(switched_on, said):
    """sources.tool_credit_lines"""
    from app.agents.driver import sources

    assert sources.tool_credit_lines([("read_site_log", {})], said) == ""
