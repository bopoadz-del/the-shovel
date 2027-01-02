"""Which projects a phone may ask in: their owner allows them, and the user
chooses one on the page or on the phone."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import delete

from app.core.db import SessionLocal
from app.core.models import Project, WhatsAppProject
from app.core.whatsapp import client, service, store
from app.routers import whatsapp as door
from tests import meta_on_this_machine as wa
from tests.whatsapp_people import QUESTIONS, change, kept, person, phone, place, project_of, rows_of  # noqa: F401 -- kept is a fixture
from tests.whatsapp_steps import meta, on, signed_in, web, work  # noqa: F401 -- fixtures

pytestmark = pytest.mark.usefixtures("on")


@pytest.mark.parametrize("role,shared,status", [("user", False, 404), ("admin", False, 404), ("user", True, 403),
                                               ("admin", True, 200)])
def test_the_owner_or_an_admin_who_can_open_it_allows_a_project(web, role, shared, status):
    """app.routers.whatsapp: read_project, allow_project"""
    owner, other = person(), person(role)
    project = project_of(owner, allowed=False)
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
    """app.routers.whatsapp: choose_project"""
    user, project, held = phone()
    other = project_of(user, "Another", allowed=known)
    place(held["id"], project, "chat-1")
    reply = web.patch("/v1/whatsapp", json={"project_id": other}, headers=signed_in(user))
    now = store.link(held["id"])
    if known:
        assert reply.json() == web.get("/v1/whatsapp", headers=signed_in(user)).json()
        assert reply.json()["project_id"] == now["project_id"] == other and now["conversation_id"].startswith(f"ws-{other}-")
    else:
        assert reply.status_code == 404 and now["project_id"] == project
    assert web.patch("/v1/whatsapp", json={"project_id": other}, headers=signed_in(person())).status_code == 409


@pytest.mark.parametrize("allowed", [True, False])
def test_only_an_allowed_project_is_open_to_the_phone(allowed):
    user = person()
    project = project_of(user, allowed=allowed)
    assert (project in store.allowed_projects()) is allowed is store.allowed(project)
    assert [p["id"] for p in service.open_projects(user["id"])] == ([project] if allowed else [])
    assert service.open_projects(person()["id"]) == []


@pytest.mark.parametrize("allowed", [True, False])
def test_an_allowed_project_that_the_list_leaves_out_is_open_to_the_phone(allowed):
    user = person()
    project = project_of(user, allowed=allowed)
    change(Project, Project.id == project, hidden_from_sidebar=True)
    assert [p["id"] for p in service.open_projects(user["id"])] == ([project] if allowed else [])


@pytest.mark.parametrize("names,offered", [([("a", "a"), ("b", "b")], ["a", "b"]), ([("alias", "a"), ("a", "a")], ["alias"])])
def test_one_project_under_two_names_is_offered_once(monkeypatch, names, offered):
    """service.open_projects"""
    monkeypatch.setattr(service.projects, "list_projects", lambda *_a, **_k: [{"id": name} for name, _stored in names])
    monkeypatch.setattr(service.projects, "storage_project_id", dict(names).get)
    monkeypatch.setattr(store, "allowed_projects", lambda: {"a", "b"})
    assert [p["id"] for p in service.open_projects("u")] == offered


@pytest.mark.parametrize("wishes", [[True], [False], [True, False]])
def test_an_allowance_changed_many_times_at_once_breaks_none(wishes):
    """store.allow_project"""
    user = person()
    project = project_of(user, allowed=wishes == [False])
    with ThreadPoolExecutor(8) as many:
        assert all(many.map(lambda n: store.allow_project(project, user["id"], wishes[n % len(wishes)]), range(40)))
    assert len(rows_of(WhatsAppProject)) in ([1] if wishes == [True] else [0] if wishes == [False] else [0, 1])


@pytest.mark.parametrize("wish", [True, False])
@pytest.mark.parametrize("goes_after", [None, "can_access_project", "may_change_calendar"])
def test_a_project_gone_meanwhile_is_not_found(web, monkeypatch, wish, goes_after):
    """door._project, door.allow_project"""
    owner = person()
    project = project_of(owner, allowed=False)
    if goes_after:
        step = getattr(door.projects, goes_after)

        def then_it_goes(*args):
            said = step(*args)
            with SessionLocal() as s:
                s.execute(delete(Project).where(Project.id == project))
                s.commit()
            return said
        monkeypatch.setattr(door.projects, goes_after, then_it_goes)
    reply = web.put(f"/v1/projects/{project}/whatsapp", json={"allowed": wish}, headers=signed_in(owner))
    assert reply.status_code == (404 if goes_after else 200) and store.allowed(project) is (wish and not goes_after)


@pytest.mark.parametrize("theirs", [True, False])
def test_only_who_can_open_a_project_is_told_of_it(theirs):
    """door._project"""
    user, project, _held = phone()
    who = {"user_id": user["id"] if theirs else person()["id"], "role": "user"}
    if theirs:
        assert asyncio.run(door._project(project, who)) is True
        return
    with pytest.raises(door.HTTPException) as stop:
        asyncio.run(door._project(project, who))
    assert stop.value.status_code == 404


@pytest.mark.parametrize("count", [0, 2, client.MAX_LIST + 1])
def test_a_phone_with_no_project_is_offered_those_allowed(monkeypatch, meta, count):
    """service._offer_projects, service._quick"""
    _user, _none, held = phone(project=False)
    found = [{"id": f"p{n}", "name": f"Tower {n}"} for n in range(count)]
    monkeypatch.setattr(service, "open_projects", lambda _user: found)
    service.take_in(wa.payload([wa.message(held["wa_user_id"], text=QUESTIONS[0])]))
    work()
    (said,) = meta.to(held["wa_user_id"])
    assert wa.buttons(said) == {p["name"]: f"project:{p['id']}" for p in found[:client.MAX_LIST]}
    assert wa.words(said).startswith("None of your projects" if not count else "Which project")
    assert ("under Calendar, on the project's page" in wa.words(said)) is (not count)
    assert (f"of your {count}" in wa.words(said)) is (count > client.MAX_LIST)


@pytest.mark.parametrize("open_still", [True, False])
def test_a_project_is_chosen_on_the_phone_while_it_is_allowed(meta, open_still):
    """service._press"""
    user, project, held = phone()
    other = project_of(user, "Another")
    store.allow_project(other, user["id"], open_still)
    service.take_in(wa.payload([wa.message(held["wa_user_id"], button=f"project:{other}")]))
    work()
    assert store.link(held["id"])["project_id"] == (other if open_still else project)
    assert [wa.words(m) for m in meta.sent] == ["This phone asks in Another now." if open_still else service.WORDS[service.NOT_ALLOWED]]


@pytest.mark.parametrize("pressed,connected", [("notme:", False), ("notme:another", True), ("nothing:yes", True)])
def test_a_phone_is_taken_off_by_its_own_not_me_alone(meta, pressed, connected):
    """service._press"""
    user, _project, held = phone()
    service.take_in(wa.payload([wa.message(held["wa_user_id"], button=pressed if connected else pressed + held["id"])]))
    work()
    assert (store.link_of(user["id"]) is not None) is connected
    assert [wa.words(m) for m in meta.sent] == ([] if connected else [service._fixed_reply()])


@pytest.mark.parametrize("ends", ["allowance", "access", None])
def test_a_project_that_closed_is_not_asked_in(monkeypatch, meta, ends):
    """service._in_an_open_project"""
    user, project, held = phone()
    if ends == "allowance":
        store.allow_project(project, user["id"], False)
    elif ends == "access":
        change(Project, Project.id == project, user_id=person()["id"])
    assert asyncio.run(service._in_an_open_project(project, user["id"])) is (ends is None)
    assert not asyncio.run(service._in_an_open_project(None, user["id"]))
    asked = []

    async def turn(*args):
        asked.append(args[1]["message_id"])
        store.move(asked[0], store.NEW, state=store.DONE)
        return True
    monkeypatch.setattr(service, "_turn", turn)
    came = wa.message(held["wa_user_id"], text=QUESTIONS[1])
    service.take_in(wa.payload([came]))
    work()
    assert (asked == [store.about(came["id"])]) is (ends is None) and len(meta.sent) == (ends is not None)
