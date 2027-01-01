"""A timed question's result also goes to the user's phone (app/core/timed_actions.py,
its tools and its page): the places a user chose, and what a place that is gone or off does."""
from __future__ import annotations

import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException

from app.agents.base import timed_action_tools as tools
from app.agents.core import tool_registry
from app.core import confirm, db, deliveries, timed_actions, timed_runner
from app.core.models import Delivery
from app.core.whatsapp import store
from app.lib.formula_registry import Param
from tests import meta_on_this_machine as wa
from tests.test_timed_actions import _call
from tests.whatsapp_people import QUESTIONS, connected, kept, person, phone, project_of  # noqa: F401 -- kept is a fixture
from tests.whatsapp_steps import marks, meta, model, on, signed_in, web, wholes, work  # noqa: F401 -- fixtures

pytestmark = pytest.mark.usefixtures("on")
NOW = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)


@pytest.fixture(autouse=True)
def scheduler(monkeypatch):
    monkeypatch.setenv("SCHEDULER_ENABLED", "true")


def _item(user, project, to=None, **more):
    fields = {"title": "Late", "question": QUESTIONS[0], "first_local": f"{NOW + timedelta(hours=5):%Y-%m-%dT%H:%M}",
              "repeat_rule": "FREQ=DAILY", "time_zone": "Asia/Dubai", **more}
    return timed_actions.save(user["id"], project, fields, now=NOW,
                              deliver_to=timed_actions.places_for(user["id"], to))


def _run_due():
    async def go():
        await timed_runner.look(lambda: NOW + timedelta(hours=1))
        while timed_runner._runs:
            await asyncio.wait(set(timed_runner._runs), timeout=60)
            await asyncio.sleep(0)
    asyncio.run(go())


@pytest.mark.parametrize("kinds,ends", [(None, "nowhere"), ([], "nowhere"), (["whatsapp", "whatsapp"], "phone"),
                                        (["fax"], "refused"), ("whatsapp", "refused")])
def test_a_place_is_one_the_user_connected(kinds, ends):
    user, _project, held = phone()
    if ends == "refused":
        with pytest.raises(timed_actions.NotPossible, match="Connected: whatsapp"):
            timed_actions.places_for(user["id"], kinds)
        with pytest.raises(timed_actions.NotPossible, match="None is connected"):
            timed_actions.places_for(person()["id"], kinds)
        return
    found = timed_actions.places_for(user["id"], kinds)
    assert [p["target"] for p in found] == ([held["id"]] if ends == "phone" else [])
    # None named: the item's own, without one that is not connected any more.
    own, gone = {"kind": "whatsapp", "target": held["id"], "shown": "x"}, {"kind": "whatsapp", "target": "before", "shown": "x"}
    assert timed_actions.places_for(user["id"], kinds, {"deliver_to": [own, gone]}) == ([own] if kinds is None else found)


@pytest.mark.parametrize("then,still", [("on", True), ("paused", False), ("elsewhere", False), ("gone", False)])
def test_a_result_goes_only_where_its_item_still_sends(then, still):
    user, project, held = phone()
    first = f"{datetime.now(timezone.utc) + timedelta(days=2):%Y-%m-%dT08:00}"
    item = timed_actions.save(user["id"], project, {"title": "t", "question": QUESTIONS[0], "first_local": first,
                                                    "repeat_rule": "FREQ=DAILY", "time_zone": "UTC"}, None, None,
                              timed_actions.places_for(user["id"], ["whatsapp"]))
    run = timed_actions.run_now(item["id"], user["id"])
    if then == "paused":
        timed_actions.pause(item["id"], user["id"])
    target = "another" if then == "elsewhere" else held["id"]
    assert timed_actions.still_goes_to("none" if then == "gone" else run["id"], "whatsapp", target) is still


@pytest.mark.parametrize("change_places", [None, []])
def test_an_items_phone_is_kept_and_neither_told_nor_used_while_it_is_off(monkeypatch, web, change_places):
    """timed_actions._of_blocks_on, timed_actions._dict, timed_actions.save, timed_actions.finish"""
    user, project, held = phone()
    item = _item(user, project, ["whatsapp"])
    assert item["deliver_to"][0]["target"] == held["id"]
    monkeypatch.setenv("WHATSAPP_ENABLED", "false")
    at = f"/v1/timed-actions/{item['id']}"
    (shown,) = web.get("/v1/timed-actions", headers=signed_in(user)).json()["items"]
    assert "deliver_to" not in shown and "deliver_to" not in str(_call("timed_actions", user["id"], project, {})["result"])
    timed_actions.run_now(item["id"], user["id"])
    while (due := timed_actions.take_run(None, "w")) and due["action_id"] != item["id"]:
        pass
    timed_actions.finish(due, timed_actions.DONE, None, "m-" + item["id"])
    assert deliveries.rows(Delivery.message_id == "m-" + item["id"]) == []
    (run,) = web.get(f"{at}/runs", headers=signed_in(user)).json()["runs"]
    assert "deliveries" not in run
    timed_actions.save(user["id"], project, {k: item[k] for k in tools._FIELDS}, item["id"], None, change_places)
    monkeypatch.setenv("WHATSAPP_ENABLED", "true")
    assert timed_actions.get(item["id"], user["id"])["deliver_to"] == item["deliver_to"]


@pytest.mark.parametrize("is_on", [True, False])
def test_the_model_is_told_of_places_only_while_there_can_be_one(monkeypatch, is_on):
    """tool_registry.params_of, tool_registry.schema_of, tool_registry.params_off"""
    from app.agents.driver import catalogue

    if not is_on:
        monkeypatch.setenv("WHATSAPP_ENABLED", "false")
    tool_registry.load()
    spec, listing = tool_registry.get("set_timed_action"), tool_registry.get("timed_actions")
    offered = tool_registry.schema_of(spec)["function"]["parameters"]
    assert ("deliver_to" in offered["properties"]) is ("deliver_to" in tool_registry.params_of(spec)) is is_on
    assert {"title", "question", "replaces"} <= set(offered["properties"]) and offered["required"] == ["title", "question", "first_local"]
    assert ("set_timed_action:deliver_to" in tool_registry.params_off()) is not is_on
    told = json.dumps(tool_registry.schema_of(spec)) + json.dumps(tool_registry.schema_of(listing))
    assert ("connected" in told) is is_on and "deliver_to" in json.dumps(spec.schema)
    (entry,) = [e for e in catalogue._tool_entries() if e["code"] == {"tool": "set_timed_action"}]
    assert ("deliver_to" in [i["name"] for i in entry["inputs"]]) is is_on


@pytest.mark.parametrize("there", [True, False])
def test_a_parameter_of_a_block_is_offered_while_the_block_is_there(there):
    """tool_registry.schema_of"""
    schema = {"type": "function", "function": {"name": "t", "parameters": {"type": "object", "properties": {"a": {}, "b": {}}}}}
    spec = tool_registry.ToolSpec("t", "base", None, schema=schema,
                                  params={"a": Param(), "b": Param(available=lambda: there)})
    assert list(tool_registry.params_of(spec)) == ["a", "b"][:1 + there]
    assert list(tool_registry.schema_of(spec)["function"]["parameters"]["properties"]) == ["a", "b"][:1 + there]
    assert list(schema["function"]["parameters"]["properties"]) == ["a", "b"]
    assert tool_registry.params_of(None) == {} and tool_registry.schema_of(None) is None


@pytest.mark.parametrize("since", ["none", "another"])
def test_an_item_whose_phone_is_gone_is_changed_from_the_chat_and_says_so(monkeypatch, since):
    """timed_actions.places_for, timed_action_tools.card_for"""
    user, project, held = phone()
    item = _item(user, project, ["whatsapp"])
    store.unlink(user["id"])
    if since == "another":
        connected(user, project, phone="971500009876")
    out = _call("set_timed_action", user["id"], project, {
        "title": "Late", "question": QUESTIONS[0], "first_local": item["first_local"], "repeat_rule": "FREQ=WEEKLY",
        "time_zone": "UTC", "replaces": item["id"]})
    card = confirm.get(out["confirm"], user["id"])
    rows = [tuple(r) for r in card["card"]["rows"]]
    assert ("No longer goes to", "WhatsApp, the phone ending 1234") in rows and "Also goes to" not in dict(rows)
    done = asyncio.run(confirm.confirm(card["id"], card["version"], {"user_id": user["id"]}))
    assert done["state"] == confirm.DONE
    now = timed_actions.get(item["id"], user["id"])
    assert (now["repeat_rule"], now["deliver_to"]) == ("FREQ=WEEKLY", [])


GONE = {"kind": "whatsapp", "target": "gone", "shown": "WhatsApp, the phone ending 0000"}


@pytest.mark.parametrize("payload,places", [({}, []), ({"deliver_to": None}, []), ({"deliver_to": [GONE]}, [GONE]),
                                            ({"deliver_to": None, "kept": [GONE]}, [GONE])])
def test_a_card_from_before_there_were_places_still_starts(payload, places):
    """timed_action_tools._promised"""
    assert tools._promised(payload) == places
    user, project, _held = phone()
    first = f"{datetime.now(timezone.utc) + timedelta(days=2):%Y-%m-%dT08:00}"
    fields = {"title": "Late", "question": QUESTIONS[0], "first_local": first, "repeat_rule": "", "time_zone": "UTC"}
    row = confirm.propose(tools.CARD_KIND, user["id"], project, "c-old", {
        "project_id": project, "fields": fields, "replaces": "", **payload}, tools.card_for(fields, [], ""))
    if places:
        with pytest.raises(HTTPException):
            asyncio.run(confirm.confirm(row["id"], row["version"], {"user_id": user["id"]}))
        return
    done = asyncio.run(confirm.confirm(row["id"], row["version"], {"user_id": user["id"]}))
    assert done["state"] == confirm.DONE and len(timed_actions.listing(user["id"], project)) == 1


@pytest.mark.parametrize("url,missing", [("sqlite", True), ("sqlite", False), ("postgresql", True)])
def test_an_older_file_gets_the_column_it_lacks(monkeypatch, tmp_path, url, missing):
    """db.add_missing_columns"""
    from sqlalchemy import create_engine, text

    held = create_engine(f"sqlite:///{tmp_path}/old.db")
    with held.begin() as conn:
        conn.execute(text(f"CREATE TABLE timed_actions (id TEXT{'' if missing else ', deliver_to TEXT'})"))
        conn.execute(text("INSERT INTO timed_actions (id) VALUES ('one')"))
    monkeypatch.setattr(db, "get_database_url", lambda: f"{url}://x")
    monkeypatch.setattr(db, "get_engine", lambda: held)
    db.add_missing_columns("timed_actions", deliver_to="TEXT NOT NULL DEFAULT '[]'")
    db.add_missing_columns("not_there", deliver_to="TEXT")
    with held.begin() as conn:
        (row,) = conn.execute(text("SELECT * FROM timed_actions")).mappings()
    assert dict(row) == {"id": "one", **({"deliver_to": "[]"} if missing and url == "sqlite" else {} if missing else {"deliver_to": None})}


@pytest.mark.parametrize("state", ["needs_you", "failed", "stopped", "done"])
def test_only_a_run_that_is_done_is_delivered(state):
    user = person()
    project = project_of(user)
    connected(user, project)
    _item(user, project, ["whatsapp"])
    timed_actions.claim_due(NOW + timedelta(hours=1))
    run = timed_actions.take_run(NOW + timedelta(hours=1), "w")
    assert timed_actions.finish(run, state, message_id="m", now=NOW)
    assert len(wholes(user)) == (1 if state == "done" else 0)


@pytest.mark.parametrize("before", [None, ["whatsapp"]])
def test_a_run_now_on_a_paused_item_delivers_nowhere(meta, model, before):
    user = person()
    project = project_of(user)
    connected(user, project)
    item = _item(user, project, before)
    timed_actions.pause(item["id"], user["id"])
    timed_actions.run_now(item["id"], user["id"], NOW)
    _run_due()
    assert timed_actions.runs(item["id"], user["id"])[0]["state"] == "done" and wholes(user) == []


@pytest.mark.parametrize("ending", ["1234", "9876"])
def test_the_tool_names_the_place_the_card_names_the_phone(ending):
    user = person()
    project = project_of(user)
    listed = _call("timed_actions", user["id"], project, {})
    assert "connected" not in listed["result"]
    connected(user, project, phone=f"97150000{ending}")
    listed = _call("timed_actions", user["id"], project, {})
    assert listed["result"]["connected"] == [{"kind": "whatsapp", "name": "WhatsApp"}]
    args = {"title": "Late", "question": QUESTIONS[0], "first_local": f"{NOW + timedelta(days=2):%Y-%m-%dT%H:%M}",
            "repeat_rule": "FREQ=DAILY"}
    plain = confirm.get(_call("set_timed_action", user["id"], project, args)["confirm"], user["id"])
    assert plain["payload"]["deliver_to"] is None and "Also goes to" not in dict(map(tuple, plain["card"]["rows"]))
    out = _call("set_timed_action", user["id"], project, {**args, "deliver_to": ["whatsapp"]})
    assert ending not in json.dumps(out["result"])
    card = confirm.get(out["confirm"], user["id"])
    assert dict(map(tuple, card["card"]["rows"]))["Also goes to"] == f"WhatsApp, the phone ending {ending}, after every run"


@pytest.mark.parametrize("since", ["none", "another"])
def test_a_card_for_a_phone_that_is_gone_starts_nothing(since):
    user = person()
    project = project_of(user)
    connected(user, project)
    out = _call("set_timed_action", user["id"], project, {
        "title": "Late", "question": QUESTIONS[0], "first_local": f"{NOW + timedelta(days=2):%Y-%m-%dT%H:%M}",
        "repeat_rule": "", "deliver_to": ["whatsapp"]})
    store.unlink(user["id"])
    if since == "another":
        connected(user, project)
    card = confirm.get(out["confirm"], user["id"])
    with pytest.raises(HTTPException) as no:
        asyncio.run(confirm.confirm(card["id"], card["version"], {"user_id": user["id"]}))
    assert no.value.status_code == 409 and timed_actions.listing(user["id"], project) == []


@pytest.mark.parametrize("sent,left", [(["whatsapp"], 1), ([], 0), (None, 1)])
def test_the_page_says_where_a_result_goes(web, sent, left):
    user = person()
    project, head = project_of(user), signed_in(user)
    fields = {"title": "Late", "question": QUESTIONS[0], "first_local": f"{NOW + timedelta(days=2):%Y-%m-%dT%H:%M}",
              "repeat_rule": "FREQ=DAILY", "time_zone": "Asia/Dubai"}
    new = {"project_id": project, **fields}
    assert web.post("/v1/timed-actions", json={**new, "deliver_to": ["whatsapp"]}, headers=head).status_code == 422
    connected(user, project)
    assert web.post("/v1/timed-actions", json=new, headers=head).json()["deliver_to"] == []
    item = web.post("/v1/timed-actions", json={**new, "deliver_to": ["whatsapp"]}, headers=head).json()
    listed = web.get("/v1/timed-actions", headers=head).json()
    assert [(p["kind"], p["shown"]) for p in listed["places"]] == [("whatsapp", "WhatsApp, the phone ending 1234")]
    assert listed["places"][0]["target"] == item["deliver_to"][0]["target"]
    body = {**fields, "title": "Two", **({"deliver_to": sent} if sent is not None else {})}
    changed = web.put(f"/v1/timed-actions/{item['id']}", json=body, headers=head).json()
    assert changed["title"] == "Two" and len(changed["deliver_to"]) == left


@pytest.mark.parametrize("rule", ["FREQ=DAILY", ""])
def test_only_the_item_with_the_phone_chosen_is_sent(web, meta, model, rule):
    user = person()
    project = project_of(user)
    sender = connected(user, project)
    chosen, _other = _item(user, project, ["whatsapp"], repeat_rule=rule), _item(user, project)
    assert [p["shown"] for p in chosen["deliver_to"]] == ["WhatsApp, the phone ending 1234"]
    _run_due(), _run_due()
    (whole,) = wholes(user)
    (run,) = timed_actions.runs(chosen["id"], user["id"])
    assert run["state"] == "done" and whole["message_id"] == run["message_id"] and whole["key"].startswith(run["id"])
    work()
    assert len(meta.to(sender)) == 2 and not wa.buttons(meta.to(sender)[1])
    wa.post(web, statuses=[wa.report(m, "delivered") for m in marks(meta, sender)])
    (run,) = web.get(f"/v1/timed-actions/{chosen['id']}/runs", headers=signed_in(user)).json()["runs"]
    assert [d["state"] for d in run["deliveries"]] == ["delivered"]


@pytest.mark.parametrize("change", ["allowance", "removed", "stopped", "place", "phone"])
def test_a_result_no_longer_wanted_there_is_not_sent(meta, model, change):
    user = person()
    project = project_of(user)
    sender = connected(user, project)
    item = _item(user, project, ["whatsapp"])
    _run_due()
    if change == "allowance":
        store.allow_project(project, user["id"], False)
    elif change == "removed":
        timed_actions.remove(item["id"], user["id"])
    elif change == "stopped":
        timed_actions.stop(item["id"], user["id"])
    elif change == "place":
        _item_fields = {k: item[k] for k in ("title", "question", "first_local", "repeat_rule", "time_zone")}
        timed_actions.save(user["id"], project, _item_fields, item["id"], NOW, [])
    else:
        store.unlink(user["id"])
    work()
    assert meta.to(sender) == [] and [w["state"] for w in wholes(user)] == ["failed"]


def _press_start(user, card_id):
    card = confirm.get(card_id, user["id"])
    return asyncio.run(confirm.confirm(card["id"], card["version"], {"user_id": user["id"]}))


def _change_card(user, project, item, **more):
    return _call("set_timed_action", user["id"], project, {
        "title": "Late", "question": QUESTIONS[0], "first_local": item["first_local"], "repeat_rule": "FREQ=WEEKLY",
        "time_zone": "UTC", "replaces": item["id"], **more})["confirm"]


@pytest.mark.parametrize("since", ["off when it was made", "chosen on the page", "an old card"])
def test_a_card_that_names_no_place_leaves_the_items_places_alone(monkeypatch, since):
    """timed_action_tools._do, timed_actions.save"""
    user, project, held = phone()
    item = _item(user, project, ["whatsapp"] if since == "off when it was made" else None)
    if since == "an old card":
        fields = {**{k: item[k] for k in tools._FIELDS}, "repeat_rule": "FREQ=WEEKLY"}
        card = confirm.propose(tools.CARD_KIND, user["id"], project, "c-old", {
            "project_id": project, "fields": fields, "replaces": item["id"]}, {"title": "Late"})["id"]
    else:
        with monkeypatch.context() as while_made:
            if since == "off when it was made":
                while_made.setenv("WHATSAPP_ENABLED", "false")
            card = _change_card(user, project, item)
    if since != "off when it was made":
        timed_actions.save(user["id"], project, {k: item[k] for k in tools._FIELDS}, item["id"], None,
                           timed_actions.places_for(user["id"], ["whatsapp"]))
    assert _press_start(user, card)["state"] == confirm.DONE
    now = timed_actions.get(item["id"], user["id"])
    assert (now["repeat_rule"], [p["target"] for p in now["deliver_to"]]) == ("FREQ=WEEKLY", [held["id"]])


@pytest.mark.parametrize("named,left", [([], 0), (["whatsapp"], 1)])
def test_a_place_the_user_names_or_takes_off_is_what_is_saved(named, left):
    user, project, _held = phone()
    item = _item(user, project, ["whatsapp"])
    card = _change_card(user, project, item, deliver_to=named)
    assert len(confirm.get(card, user["id"])["card"]["edit"]["deliver_to"]) == left
    assert _press_start(user, card)["state"] == confirm.DONE
    assert len(timed_actions.get(item["id"], user["id"])["deliver_to"]) == left


@pytest.mark.parametrize("since", ["taken off on the page", "disconnected"])
def test_a_card_that_says_the_item_keeps_its_phone_does_not_start_without_it(since):
    """timed_action_tools._check"""
    user, project, _held = phone()
    item = _item(user, project, ["whatsapp"])
    card = _change_card(user, project, item)
    rows = dict(map(tuple, confirm.get(card, user["id"])["card"]["rows"]))
    assert "Also goes to" in rows and "deliver_to" not in confirm.get(card, user["id"])["card"]["edit"]
    if since == "disconnected":
        store.unlink(user["id"])
    else:
        timed_actions.save(user["id"], project, {k: item[k] for k in tools._FIELDS}, item["id"], None, [])
    with pytest.raises(HTTPException) as no:
        _press_start(user, card)
    assert no.value.status_code == 409 and timed_actions.get(item["id"], user["id"])["repeat_rule"] == "FREQ=DAILY"


@pytest.mark.parametrize("stopped", [True, False])
def test_a_run_offers_send_again_only_where_it_is_taken(web, meta, model, stopped):
    """routers.timed_actions.list_runs"""
    from tests.whatsapp_people import change

    user = person()
    project = project_of(user)
    connected(user, project)
    item = _item(user, project, ["whatsapp"])
    _run_due()
    (whole,) = wholes(user)
    change(Delivery, Delivery.id == whole["id"], state=deliveries.FAILED)
    if stopped:
        timed_actions.stop(item["id"], user["id"])
    head = signed_in(user)
    (run,) = web.get(f"/v1/timed-actions/{item['id']}/runs", headers=head).json()["runs"]
    assert [d["again"] for d in run["deliveries"]] == [not stopped]
    assert web.post(f"/v1/deliveries/{whole['id']}/again", headers=head).status_code == (409 if stopped else 200)


@pytest.mark.parametrize("callers", [2, 4])
def test_first_calls_at_the_same_moment_create_the_table_one_after_another(monkeypatch, callers):
    """timed_actions.init_db"""
    inside, most = [], []

    def create(**_how):
        inside.append(1)
        most.append(len(inside))
        time.sleep(0.05)
        inside.pop()
    monkeypatch.setattr(timed_actions.TimedAction.__table__, "create", create)
    monkeypatch.setattr(timed_actions, "_initialized_for_url", None)
    with ThreadPoolExecutor(callers) as pool:
        list(pool.map(lambda _n: timed_actions.init_db(), range(callers)))
    assert set(most) == {1}
