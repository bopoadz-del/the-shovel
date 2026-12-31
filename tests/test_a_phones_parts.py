"""What goes to a phone and what is said of it afterwards: an answer's words,
its parts, a second try, and a timed question's place (app/core/whatsapp,
app/core/deliveries.py, app/core/timed_actions.py)."""
from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException

from app.agents.base import timed_action_tools as tools
from app.agents.core import tool_registry
from app.core import confirm, db, deliveries, features, timed_actions
from app.core.models import Delivery, TimedAction, TimedActionRun, WhatsAppLink
from app.core.whatsapp import client, render, service, store
from app.lib.formula_registry import Param
from tests import whatsapp_support as wa
from tests.test_timed_actions import _call
from tests.whatsapp_steps import NOW, QUESTIONS, change, chat_of, delivery, meta, on, phone, signed_in, someone, web  # noqa: F401 -- fixtures
from tests.whatsapp_support import work


# -- the words -------------------------------------------------------------------------

TABLES = {
    "one column": "| Materials |\n|---|\n| Steel B500 |\n| Sand |",
    "no outer bars": "Item | Qty | Rate\n--- | ---: | ---\nSteel | 5 t | 1,250.00\nSand | |\n | 7 | 8",
    "an empty column": "| Item | Note | |\n|:--|--|--|\n| Steel | | 3 |\n| | | |",
    "a longer row": "| الوصف | الكمية |\n|---|---|\n| حديد | 5 | ملاحظة |",
    "heads alone": "| A1 | B2 |\n|---|---|"}


@pytest.mark.parametrize("table", TABLES.values(), ids=TABLES)
def test_every_cell_of_a_table_is_in_the_message(table):
    """render._table, render._is_table, render._cells, render.as_text"""
    text = render.as_text(f"Before\n\n{table}\n\nAfter")
    cells = [c.strip() for line in table.split("\n") if not re.fullmatch(r"[|:\- ]+", line) for c in line.split("|") if c.strip()]
    assert all(c in text for c in cells) and "|" not in text.replace(" | ", "") and "---" not in text
    assert text.startswith("Before") and text.endswith("After")


@pytest.mark.parametrize("text", ["Either a | b\nor c | d", "| 1 | 2 |\n| 3 | 4 |", "Title | x\n---", "- a | b\n--- | ---"])
def test_what_the_page_shows_as_words_is_no_table(text):
    """render._is_table"""
    assert render.as_text(text) == text


@pytest.mark.parametrize("ends", ["- a point", "> said", "## Next"])
def test_a_table_ends_where_another_block_begins(ends):
    said = render.as_text(f"| A | B |\n|---|---|\n| x | 1 |\n{ends}").split("\n")
    assert said[:2] == ["A", "x: B 1"] and len(said) == 3 and ends.lstrip("# ") in said[2]


@pytest.mark.parametrize("markdown,text", [
    ("See [the spec](https://a.example/x_(1)) now", "See the spec (https://a.example/x_(1)) now"),
    ("[https://a.example](https://a.example)", "https://a.example"), ("**[Bill](b.pdf 'its name')**", "*Bill (b.pdf)*"),
    ("![Plan](<p.png>)", "Plan (p.png)"), ("`[a](b)` and [`c`](d)", "`[a](b)` and `c` (d)"),
    ("https://a.example/__x__/y **b**", "https://a.example/__x__/y *b*"), ("Clause [3] (see 4)", "Clause [3] (see 4)"),
    ("\ue0000\ue001 `x` \ue000", "\ue0000\ue001 `x` \ue000"), ("**the `a` of b**", "*the `a` of b*")])
def test_a_link_shows_its_words_and_its_address(markdown, text):
    """render._plain"""
    assert render.as_text(markdown) == text


@pytest.mark.parametrize("figure", ["12 345 678", "1 000 000.50"])
@pytest.mark.parametrize("size", range(60, 75))
def test_a_piece_never_ends_inside_a_figure(figure, size):
    """render.cut"""
    text = "word " * 11 + f"{figure} AED and {figure} USD"
    pieces = render.cut(text, size)
    assert " ".join(pieces) == text and all(len(p) <= size for p in pieces)
    assert sum(p.count(figure) for p in pieces) == 2
    assert render.cut("1 " * 40, 9)[0] == "1 1 1 1"  # nothing but such spaces: still between two of them


# -- the parts ---------------------------------------------------------------------------

def _whole(state=deliveries.WAITING, answer="It is 42 days."):
    user, project, held = phone()
    chat, (_asked, said) = chat_of(user, project, ("user", QUESTIONS[0]), ("assistant", answer))
    row = delivery(user=user["id"], chat=chat, key=f"{said}:whatsapp:{held['id']}", state=state, message_id=said,
                   project_id=project, target=held["id"], created_at=confirm.utc())
    return user, held, row


@pytest.mark.parametrize("faults", [1, 2])
def test_a_message_that_could_not_be_made_waits_and_goes_later(monkeypatch, meta, faults):
    """service._go, service._send"""
    user, held, row = _whole()
    first, tries = service._messages, []

    async def messages(of):
        async def broken(_to, _mark):
            tries.append(1)
            if len(tries) <= faults:
                raise RuntimeError("the file could not be made")
            return await client.send_text(_to, "made", _mark)
        return [*(await first(of))[:1], broken]
    monkeypatch.setattr(service, "_messages", messages)
    later = datetime.now(timezone.utc)
    for n in range(faults + 1):
        work(lambda: later)
        change(Delivery, Delivery.id == row["id"], beat_at="2026-01-01T00:00:00Z")
        states = [p["state"] for p in deliveries.parts(row)]
        assert states == ["writing", "waiting" if n < faults else "writing"]
    assert [wa.words(m) for m in meta.sent] == ["It is 42 days.", "made"] and len(tries) == faults + 1
    assert deliveries.reason(deliveries.get(row["id"], user["id"])) is None


@pytest.mark.parametrize("fault", [RuntimeError("the file could not be made"), ValueError("no such document")])
def test_what_stopped_a_message_is_told_as_it_was(on, fault):
    """service._go"""
    row = delivery(state=deliveries.WRITING)

    async def broken(_to, _mark):
        raise fault
    with pytest.raises(type(fault), match=str(fault)):
        asyncio.run(service._go(row, broken, "someone"))
    with db.SessionLocal() as session:
        assert session.get(Delivery, row["id"]).state == deliveries.WAITING


@pytest.mark.parametrize("hours,state", [(5, "writing"), (7, "failed")])
def test_what_can_never_be_made_is_given_up_after_its_time(monkeypatch, meta, hours, state):
    """deliveries.clean_up"""
    user, _held, row = _whole()

    async def broken(_row):
        raise RuntimeError("no answer can be read")
    monkeypatch.setattr(service, "_messages", broken)
    work()
    change(Delivery, Delivery.id == row["id"], beat_at="2026-01-01T00:00:00Z",
           created_at=confirm.utc(datetime.now(timezone.utc) - timedelta(hours=hours)))
    deliveries.clean_up()
    now = deliveries.get(row["id"], user["id"])
    assert (now["state"], now["error_code"]) == (state, "too_late" if state == "failed" else None)
    if state == "failed":  # agreed again now: its time begins again
        assert deliveries._take_again(now)
        change(Delivery, Delivery.id == row["id"], beat_at="2026-01-01T00:00:00Z")
        deliveries.clean_up()
        assert deliveries.get(row["id"], user["id"])["state"] == "writing"


@pytest.mark.parametrize("first,then", [("notice", "answer"), ("answer", "notice")])
def test_what_is_sent_again_is_what_may_go_today(monkeypatch, meta, first, then):
    """service._send_parts, deliveries.split"""
    monkeypatch.setenv("WHATSAPP_READY_TEMPLATE", "answer_ready")
    user, held, row = _whole()

    def window(of):
        at = confirm.utc() if of == "answer" else "2026-01-01T00:00:00Z"
        change(WhatsAppLink, WhatsAppLink.id == held["id"], last_inbound_at=at)
    window(first)
    work()
    before = deliveries.parts(row)
    assert [p["part"] for p in before] == ([service.NOTICE] if first == "notice" else ["1", "2"])
    deliveries.report(before[0]["id"], 1, deliveries.FAILED if first == "notice" else deliveries.READ)
    if first == "answer":
        deliveries.report(before[1]["id"], 1, deliveries.FAILED)
    window(then)
    meta.sent.clear()
    asyncio.run(deliveries.again(row["id"], {"user_id": user["id"]}))
    def arrive():
        for part in deliveries.parts(row):
            if part["state"] == deliveries.WRITING:
                deliveries.report(part["id"], part["attempt"], deliveries.DELIVERED)
        return deliveries.shown(deliveries.get(row["id"], user["id"]))
    assert [p["part"] for p in deliveries.parts(row)] == (["1", "2"] if then == "answer" else ["1", "2", service.NOTICE])
    assert [m["type"] for m in meta.sent] == (["text", "interactive"] if then == "answer" else ["template"])
    now = arrive()
    if then == "answer":
        assert now["state"] == deliveries.DELIVERED
        return
    # The part that could not go is not called delivered, and goes once the phone has written again.
    assert (now["state"], now["error_code"], now["again"]) == (deliveries.FAILED, client.WINDOW_CLOSED, True)
    window("answer")
    meta.sent.clear()
    asyncio.run(deliveries.again(row["id"], {"user_id": user["id"]}))
    assert [m["type"] for m in meta.sent] == ["interactive"] and arrive()["state"] == deliveries.DELIVERED


@pytest.mark.parametrize("state,attempt,counts", [
    (deliveries.DELIVERED, 1, True), (deliveries.READ, 1, True), (deliveries.SENT, 1, False), (deliveries.FAILED, 1, False),
    (deliveries.DELIVERED, 3, False), (deliveries.SENT, 2, True)])
@pytest.mark.parametrize("now", [deliveries.WAITING, deliveries.WRITING])
def test_one_that_arrived_has_arrived_whichever_try_it_was(state, attempt, counts, now):
    """deliveries.report"""
    row = delivery(now, attempt=2, worker="w" if now == deliveries.WRITING else None)
    counts = counts and not (state == deliveries.SENT and now == deliveries.WAITING)
    assert deliveries.report(row["id"], attempt, state) is counts
    assert deliveries.get(row["id"], someone())["state"] == (state if counts else now)


@pytest.mark.parametrize("breaks", ["before the notice goes", "after"])
def test_what_breaks_off_beside_the_notice_loses_no_part(monkeypatch, meta, breaks):
    """service._send_parts"""
    monkeypatch.setenv("WHATSAPP_READY_TEMPLATE", "answer_ready")
    user, held, row = _whole()
    work()
    for part in deliveries.parts(row):
        deliveries.report(part["id"], 1, deliveries.FAILED)
    change(WhatsAppLink, WhatsAppLink.id == held["id"], last_inbound_at="2026-01-01T00:00:00Z")
    real = (client.send_notice, deliveries.ended)

    async def broken(*_):
        raise RuntimeError("the process went")
    monkeypatch.setattr(*((client, "send_notice", broken) if breaks != "after" else (deliveries, "ended", broken)))
    asyncio.run(deliveries.again(row["id"], {"user_id": user["id"]}))
    monkeypatch.setattr(client, "send_notice", real[0])
    monkeypatch.setattr(deliveries, "ended", real[1])
    assert [p["state"] for p in deliveries.parts(row)][:2] == [deliveries.WAITING] * 2
    change(WhatsAppLink, WhatsAppLink.id == held["id"], last_inbound_at=confirm.utc())
    change(Delivery, Delivery.id == row["id"], beat_at="2026-01-01T00:00:00Z")
    meta.sent.clear()
    work()
    assert [m["type"] for m in meta.sent] == ["text", "interactive"]


# -- off ------------------------------------------------------------------------------------

def _off(monkeypatch):
    monkeypatch.setenv("WHATSAPP_ENABLED", "false")


def _item(user, project, places):
    first = f"{datetime.now(timezone.utc) + timedelta(days=2):%Y-%m-%dT08:00}"
    return timed_actions.save(user["id"], project, {"title": "Late", "question": QUESTIONS[0], "first_local": first,
                                                    "repeat_rule": "FREQ=DAILY", "time_zone": "UTC"}, None, None, places)


@pytest.mark.parametrize("state", [deliveries.FAILED, deliveries.DELIVERED])
def test_while_it_is_off_nothing_of_it_is_shown_or_sent(monkeypatch, web, state):
    """deliveries.on, deliveries.any_on, deliveries.of_answers, deliveries.again"""
    user, held, row = _whole(state)
    head, at = signed_in(user), f"/v1/deliveries/{row['id']}"
    listed = f"/v1/deliveries?conversation_id={row['conversation_id']}"
    assert deliveries.any_on() and deliveries.on("whatsapp") and not deliveries.on("fax")
    assert [d["again"] for d in web.get(listed, headers=head).json()["deliveries"]] == [state == deliveries.FAILED]
    _off(monkeypatch)
    assert not deliveries.any_on() and web.get(listed, headers=head).json() == {"deliveries": []}
    assert web.get(at, headers=head).status_code == 404 and deliveries.shown(row)["again"] is False
    refused = web.post(f"{at}/again", headers=head)
    assert (refused.status_code, refused.json()["detail"]) == (409, "This is switched off.")


@pytest.mark.parametrize("change_places", [None, []])
def test_an_items_phone_is_kept_and_neither_told_nor_used_while_it_is_off(monkeypatch, web, change_places):
    """timed_actions._of_blocks_on, timed_actions._dict, timed_actions.save, timed_actions.finish"""
    user, project, held = phone()
    item = _item(user, project, timed_actions.places_for(user["id"], ["whatsapp"]))
    assert item["deliver_to"][0]["target"] == held["id"]
    _off(monkeypatch)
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
        _off(monkeypatch)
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


# -- a timed question's place -----------------------------------------------------------------

@pytest.mark.parametrize("since", ["none", "another"])
def test_an_item_whose_phone_is_gone_is_changed_from_the_chat_and_says_so(monkeypatch, since):
    """timed_actions.places_for, timed_action_tools.card_for"""
    user, project, held = phone()
    item = _item(user, project, timed_actions.places_for(user["id"], ["whatsapp"]))
    store.unlink(user["id"])
    if since == "another":
        wa.connected(user, project, phone="971500009876")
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


@pytest.mark.parametrize("payload,places", [({}, []), ({"deliver_to": None}, []), ({"deliver_to": [GONE]}, [GONE])])
def test_a_card_from_before_there_were_places_still_starts(payload, places):
    """timed_action_tools._places"""
    assert tools._places(payload) == places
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


# -- what no other test asked -----------------------------------------------------------------

@pytest.mark.parametrize("path,counted", [("/v1/whatsapp/webhook", False), ("/v1/whatsapp", True), ("/v1/whatsapp/link", True)])
def test_metas_address_is_not_counted_against_a_visitors_limit(monkeypatch, web, path, counted):
    from app.core import rate_limit

    monkeypatch.setattr(rate_limit, "check_and_record", lambda _who: False)
    assert (web.post(path, content=b"{}").status_code == 429) is counted


@pytest.mark.parametrize("is_on", [True, False])
@pytest.mark.parametrize("words", QUESTIONS)
def test_a_failed_statement_prints_its_values_only_while_whatsapp_is_off(monkeypatch, words, is_on):
    """store._no_words_in_an_error"""
    monkeypatch.setenv("WHATSAPP_ENABLED", str(is_on).lower())
    from sqlalchemy import text
    from sqlalchemy.exc import SQLAlchemyError

    with pytest.raises(SQLAlchemyError) as failed, db.SessionLocal() as s:
        s.execute(text("INSERT INTO no_such_table (words) VALUES (:words)"), {"words": words})
    assert (words in str(failed.value)) is not is_on and "no_such_table" in str(failed.value)


@pytest.mark.parametrize("is_on", [True, False])
def test_a_turn_on_the_page_carries_the_date_while_whatsapp_is_on(monkeypatch, is_on):
    from app.core import turn_facts

    for name in features.names():
        monkeypatch.setenv(features.get(name).switch, str(is_on and name == "whatsapp").lower())
    assert turn_facts.block(NOW).startswith("Now it is") is is_on
