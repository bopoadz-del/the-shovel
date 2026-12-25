"""A user's own earlier chats of the open project, read live.

What a chat said is never a source: a figure found only there is dated, not
credited. Nothing of another user's, another project's, an ownerless or a
deleted chat is found, read or listed. With the switch off the tools are not
offered and the model reads what it read before. Every name, document and
figure here is invented; the model is scripted.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import uuid

import pytest

from app.agents import citation_provenance as cp
from app.agents import provenance_trail as pt
from app.agents.base import earlier_chats as chat_tools
from app.agents.core import tool_registry
from app.agents.core.tool_registry import ToolCall
from app.agents.driver import context, llm, loop, trace_record, trace_store
from app.core import agent_memory, earlier_chats, features, turn_facts
from app.core import projects as store
from app.core import users
from app.core.privileges import set_caller_user
from app.core.users import SYSTEM_USER_ID
from tests._fixture_values import PASSWORD
from tests.lane5_core_support import install_driver_stream

SWITCH = earlier_chats.FEATURE.switch
TOOLS = ("read_earlier_chat", "search_earlier_chats")

# (the user's words, the answer, a word to search by, the figure of the answer)
SUBJECTS = [
    ("What pile length did we settle for the north abutment?",
     "The north abutment piles are 18.5 m long.", "abutment", "18.5 m"),
    ("How wide is the culvert headwall footing?",
     "The headwall footing is 2400 mm wide.", "headwall", "2400 mm"),
]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("DRIVER_MODE", raising=False)
    monkeypatch.setenv(SWITCH, "true")
    install_driver_stream(monkeypatch)
    trace_store.forget_held()
    token = turn_facts.set(turn_facts.Facts())
    # The record of the answer last finished in this task: a request starts
    # with none, and the tests of one run share a task.
    finished = pt.LAST_PROVENANCE.set(None)
    yield
    pt.LAST_PROVENANCE.reset(finished)
    turn_facts._CURRENT.reset(token)
    set_caller_user(None)
    trace_store.forget_held()


def _user():
    return users.create_user(f"u{uuid.uuid4().hex[:10]}@example.com", PASSWORD)["id"]


def _project(owner, origin="user_create"):
    return store.create_project(f"Synthetic {uuid.uuid4().hex[:6]}", user_id=owner, origin=origin)["id"]


def _chat(project_id, owner, *turns):
    """A stored chat: (user words, answer[, provenance]) per turn. Returns its id."""
    chat = f"ws-{project_id}-{uuid.uuid4().int % 10**13}"
    agent_memory.get_or_create_conversation(chat, "project-assistant", project_id, owner_id=owner)
    for said, answer, *rest in turns:
        agent_memory.append_message(chat, "user", said)
        agent_memory.append_message(chat, "assistant", answer, rest[0] if rest else None)
    return chat


def _found(result):
    return [c["id"] for c in result["chats"]]


def _passages(result):
    return [p["text"] for c in result["chats"] for p in c["passages"]]


# -- find, read, the recent list ------------------------------------------------

@pytest.mark.parametrize("said,answer,word,figure", SUBJECTS)
def test_the_owner_finds_and_reads_their_own_chat(said, answer, word, figure):
    owner = _user()
    project = _project(owner)
    chat = _chat(project, owner, (said, answer))
    result = earlier_chats.find(project, owner, word, leave_out="ws-new")
    assert _found(result) == [chat]
    assert any(figure in text or word in text for text in _passages(result))
    assert result["note"] == earlier_chats.NOTE
    read = earlier_chats.read(project, owner, chat, current="ws-new")
    assert [(m["number"], m["who"], m["text"]) for m in read["messages"]] == [
        (1, "user", said), (2, "the Shovel", answer)]
    assert read["messages"][1]["figures_from"] == earlier_chats.NOT_RECORDED
    assert chat in earlier_chats.recent_block(project, owner, "ws-new")


@pytest.mark.parametrize("said,answer,word,figure", SUBJECTS)
def test_with_no_words_the_newest_chat_comes_first(said, answer, word, figure):
    owner = _user()
    project = _project(owner)
    older = _chat(project, owner, (said, answer))
    newer = _chat(project, owner, ("Another matter entirely.", "Noted."))
    assert _found(earlier_chats.find(project, owner, "", leave_out=None)) == [newer, older]
    assert _found(earlier_chats.find(project, owner, word, leave_out=None)) == [older]


@pytest.mark.parametrize("said,answer,word,figure", SUBJECTS)
def test_the_chat_being_written_is_left_out(said, answer, word, figure):
    owner = _user()
    project = _project(owner)
    chat = _chat(project, owner, (said, answer))
    assert _found(earlier_chats.find(project, owner, word, leave_out=chat)) == []
    assert chat not in earlier_chats.recent_block(project, owner, chat)


def _nothing_for(project, reader, chat, word, current=None):
    assert earlier_chats.find(project, reader, word, leave_out=current)["chats"] == []
    assert earlier_chats.find(project, reader, "", leave_out=current)["chats"] == []
    read = earlier_chats.read(project, reader, chat, current=current)
    assert read["messages"] == [] and "error" in read and "title" not in read
    assert earlier_chats.recent_block(project, reader, current) == ""


@pytest.mark.parametrize("said,answer,word,figure", SUBJECTS)
def test_two_users_on_one_shared_project_never_see_each_others_chats(said, answer, word, figure):
    first, second = _user(), _user()
    shared = _project(first, origin="system_seed")
    assert store.can_access_project(shared, user_id=second, include_admin_approved=True)
    chat = _chat(shared, first, (said, answer))
    _nothing_for(shared, second, chat, word)
    assert _found(earlier_chats.find(shared, first, word, leave_out=None)) == [chat]


@pytest.mark.parametrize("said,answer,word,figure", SUBJECTS)
def test_another_project_the_api_key_user_nobody_and_an_ownerless_chat_have_nothing(said, answer, word, figure):
    owner = _user()
    project, other = _project(owner), _project(owner)
    chat = _chat(project, owner, (said, answer))
    _nothing_for(other, owner, chat, word)                       # the user's own other project
    _nothing_for(project, SYSTEM_USER_ID, chat, word)            # an API key
    _nothing_for(project, None, chat, word)                      # a turn with no user
    _nothing_for(_project(_user()), owner, chat, word)           # a project the user cannot open
    ownerless = _chat(project, None, (said, answer))
    assert ownerless not in _found(earlier_chats.find(project, owner, word, leave_out=None))
    assert "error" in earlier_chats.read(project, owner, ownerless)
    assert ownerless not in earlier_chats.recent_block(project, owner, None)


@pytest.mark.parametrize("current_owner", ["another", None])
def test_a_current_chat_that_is_someone_elses_or_nobodys_gets_nothing(current_owner):
    owner = _user()
    project = _project(owner)
    said, answer, word, _figure = SUBJECTS[0]
    chat = _chat(project, owner, (said, answer))
    current = _chat(project, _user() if current_owner else None, ("x", "y"))
    _nothing_for(project, owner, chat, word, current=current)
    # A current chat with no row yet is the first question of a new chat.
    assert _found(earlier_chats.find(project, owner, word, leave_out="ws-not-stored-yet")) == [chat]


@pytest.mark.parametrize("said,answer,word,figure", SUBJECTS)
def test_a_deleted_chat_is_gone_at_the_next_question(said, answer, word, figure):
    owner = _user()
    project = _project(owner)
    chat = _chat(project, owner, (said, answer))
    assert _found(earlier_chats.find(project, owner, word, leave_out=None)) == [chat]
    assert agent_memory.delete_conversation(chat)
    _nothing_for(project, owner, chat, word)


@pytest.mark.parametrize("stored,asked", [
    ("تم اعتماد الخرسانة بمقاومة ٤٠ نيوتن", "خرسانة"),      # the article attached, Arabic-Indic digits
    ("طول الركيزة ١٨ متراً في الجسر", "الركيزة 18"),         # searched with Latin digits
    ("Cover to the PILE CAP is 75 mm", "pile cap"),          # case
])
def test_words_match_across_the_article_digits_and_case(stored, asked):
    owner = _user()
    project = _project(owner)
    chat = _chat(project, owner, (stored, "Recorded."))
    other = _chat(project, owner, ("Formwork striking times.", "Recorded."))
    assert _found(earlier_chats.find(project, owner, asked, leave_out=None)) == [chat]
    assert other not in _found(earlier_chats.find(project, owner, asked, leave_out=None))


@pytest.mark.parametrize("stored,asked", [("the recap of the pour", "cap"), ("an uncovered trench", "cover")])
def test_a_latin_word_matches_only_at_the_start_of_a_word(stored, asked):
    owner = _user()
    project = _project(owner)
    _chat(project, owner, (stored, "Recorded."))
    assert earlier_chats.find(project, owner, asked, leave_out=None)["chats"] == []


@pytest.mark.parametrize("turns,size", [(5, 6000), (9, 4000)])
def test_a_chat_longer_than_one_read_comes_in_parts(turns, size):
    owner = _user()
    project = _project(owner)
    chat = _chat(project, owner, *[(f"Question {i} " + "w " * (size // 2), f"Answer {i}.") for i in range(turns)])
    seen, start = [], None
    for _ in range(turns * 2 + 2):
        part = earlier_chats.read(project, owner, chat, start)
        assert sum(len(m["text"]) for m in part["messages"]) <= earlier_chats.READ_CHARS
        seen.extend(m["number"] for m in part["messages"])
        start = part.get("next")
        if not start:
            break
    assert seen == list(range(1, turns * 2 + 1))


@pytest.mark.parametrize("limit,stored", [(2, 3), (4, 6)])
def test_the_result_says_when_older_messages_were_not_searched(monkeypatch, limit, stored):
    owner = _user()
    project = _project(owner)
    for i in range(stored):
        _chat(project, owner, (f"Matter {i} quarry", "Recorded."))
    monkeypatch.setattr(earlier_chats, "MAX_MESSAGES", limit)
    assert "not_searched" in earlier_chats.find(project, owner, "quarry", leave_out=None)
    monkeypatch.setattr(earlier_chats, "MAX_MESSAGES", stored * 2)
    assert "not_searched" not in earlier_chats.find(project, owner, "quarry", leave_out=None)


@pytest.mark.parametrize("since,until,want", [("2000-01-01", "2000-12-31", 0), (None, None, 1),
                                              ("2000-01-01", None, 1), (None, "2000-12-31", 0)])
def test_dates_bound_what_is_found(since, until, want):
    owner = _user()
    project = _project(owner)
    _chat(project, owner, SUBJECTS[0][:2])
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    result = earlier_chats.find(project, owner, "", leave_out=None, since=since, until=until)
    assert len(result["chats"]) == want
    assert len(earlier_chats.find(project, owner, "", leave_out=None, since=today, until=today)["chats"]) == 1


# -- where an earlier answer's figures and documents stand today ------------------

def _document(project, name, **meta):
    return store.add_document(project, name, metadata=meta or None)["id"]


@pytest.mark.parametrize("name,page", [("Bridge Piling Specification.pdf", 7), ("Culvert Schedule.xlsx", 2)])
def test_read_says_where_each_figure_came_from_and_how_each_document_stands(name, page):
    owner = _user()
    project = _project(owner)
    kept, old, new = _document(project, name), _document(project, "rev A " + name), _document(project, "rev B " + name)
    sent = _document(project, "sent in chat " + name, session_id="ws-some-chat")
    gone = _document(project, "removed " + name)
    store.supersede_document(old, new)
    provenance = [
        {"figure": "18.5 m", "source": pt.SOURCE_PROJECT, "doc_id": kept, "doc_name": name, "page": page},
        {"figure": "4 nr", "source": pt.SOURCE_CALCULATOR, "formula": "pile_count",
         "inputs": [{"name": "length", "value": 74, "unit": "m"}]},
        {"figure": "3 days", "source": pt.SOURCE_USER},
        {"figure": "9 kN", "source": None},
        {"figure": "1 m", "source": pt.SOURCE_PROJECT, "doc_id": old, "doc_name": "old"},
        {"figure": "2 m", "source": pt.SOURCE_PROJECT, "doc_id": sent, "doc_name": "sent"},
        {"figure": "5 m", "source": pt.SOURCE_PROJECT, "doc_id": gone, "doc_name": "gone"},
    ]
    chat = _chat(project, owner, ("How long?", "18.5 m, 4 nr, 3 days, 9 kN.", provenance))
    store.delete_document(gone)
    answer = earlier_chats.read(project, owner, chat)["messages"][1]
    assert answer["figures_from"][0] == {"figure": "18.5 m", "from": f"document {name}, page {page}"}
    assert answer["figures_from"][1]["from"] == "calculator pile_count with length=74 m"
    assert answer["figures_from"][2]["from"] == "the user"
    assert answer["figures_from"][3]["from"] == earlier_chats.NOT_RECORDED
    states = {d["id"]: d["state"] for d in answer["documents"]}
    assert states == {kept: "in the project", old: "superseded by a newer version",
                      sent: "attached only to the chat it was sent in, not a project document",
                      gone: "no longer there"}
    assert "documents_note" in answer  # no record of the documents read: not known to be whole


@pytest.mark.parametrize("ids,complete", [(["d1", "d2"], True), ([], False)])
def test_the_record_of_documents_read_is_stored_once_and_never_returned_by_the_messages_api(ids, complete):
    owner = _user()
    project = _project(owner)
    chat = _chat(project, owner, ("q", "a"))
    (answer,) = [m for m in agent_memory.get_messages(chat, limit=None) if m["role"] == "assistant"]
    assert agent_memory.attach_read_documents(answer["id"], ids, complete) is True
    assert agent_memory.attach_read_documents(answer["id"], ["other"], not complete) is False  # once
    assert agent_memory.attach_read_documents(None, ids, complete) is False
    assert all("read_documents" not in m for m in agent_memory.get_messages(chat, limit=None))
    (row,) = [m for m in agent_memory.own_messages([project], owner, None) if m["role"] == "assistant"]
    assert row["read_documents"] == {"ids": ids, "complete": complete}
    # A whole record takes the "not known to be whole" note off the answer when it is read.
    assert ("documents_note" in earlier_chats.read(project, owner, chat)["messages"][1]) is (not complete)


def _tool_messages(*calls):
    out = []
    for i, (name, result) in enumerate(calls):
        out.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "function": {"name": name}}]})
        out.append({"role": "tool", "tool_call_id": f"c{i}", "content": json.dumps(result)})
    return out


@pytest.mark.parametrize("doc", ["specdoc1", "notedoc2"])
def test_the_list_of_documents_read_is_whole_only_when_every_tool_says_what_it_read(doc):
    search = ("search_project_documents", {"ok": True, "result": {"results": [{"document_id": doc, "snippet": "x"}]}})
    own = ("run_step", {"ok": True, "step": {}})
    known = ("read_earlier_chat", {"ok": True, "result": {
        earlier_chats.DOCUMENTS_KNOWN: True, "messages": [{"documents": [{"id": "olddoc"}]}]}})
    unknown = ("read_earlier_chat", {"ok": True, "result": {earlier_chats.DOCUMENTS_KNOWN: False, "messages": []}})
    undeclared = ("some_tool_declaring_nothing", {"ok": True, "result": {"doc_id": "x9"}})
    owns = ["run_step"]
    assert earlier_chats.documents_read(_tool_messages(search, own), [{"doc_id": f"{doc}#4"}], owns) == ([doc], True)
    assert earlier_chats.documents_read(_tool_messages(search, known), [], owns) == ([doc, "olddoc"], True)
    assert earlier_chats.documents_read(_tool_messages(search, unknown), [], owns) == ([doc], False)
    assert earlier_chats.documents_read(_tool_messages(search, undeclared), [], owns) == ([doc, "x9"], False)
    assert earlier_chats.documents_read(_tool_messages(own), [], []) == ([], False)  # not the loop's own here
    assert earlier_chats.documents_read([], [], owns) == ([], True)


# -- the tools ------------------------------------------------------------------

def _run_tool(handler, name, args, project, chat="ws-new"):
    return asyncio.run(handler(ToolCall(agent=None, name=name, args=args, project_id=project, conversation_id=chat)))


@pytest.mark.parametrize("said,answer,word,figure", SUBJECTS)
def test_the_tools_answer_for_the_signed_in_user_only(said, answer, word, figure):
    owner, other = _user(), _user()
    project = _project(owner, origin="system_seed")
    chat = _chat(project, owner, (said, answer))
    set_caller_user(owner)
    found = _run_tool(chat_tools.handle_search_earlier_chats, "search_earlier_chats", {"query": word}, project)
    assert found["ok"] and [c["id"] for c in found["result"]["chats"]] == [chat]
    assert "results" not in found["result"] and "told_by_user" not in json.dumps(found)
    read = _run_tool(chat_tools.handle_read_earlier_chat, "read_earlier_chat", {"chat": chat}, project)
    assert read["ok"] and read["result"]["messages"][1]["text"] == answer
    assert read["result"]["note"] == earlier_chats.NOTE == found["result"]["note"]
    set_caller_user(other)
    assert _run_tool(chat_tools.handle_search_earlier_chats, "search_earlier_chats",
                     {"query": word}, project)["result"]["chats"] == []
    denied = _run_tool(chat_tools.handle_read_earlier_chat, "read_earlier_chat", {"chat": chat}, project)
    assert not denied["ok"] and denied["result"]["messages"] == [] and answer not in json.dumps(denied)


@pytest.mark.parametrize("name", TOOLS)
def test_both_tools_declare_notes_private_and_the_one_text(name):
    spec = tool_registry.result_spec(name)
    assert (spec.kind, spec.private, spec.stores, spec.owner) == ("notes", True, False, "base")
    assert earlier_chats.NOTE in spec.schema["function"]["description"]
    assert name in tool_registry.tools_of("base")


# -- the switch -----------------------------------------------------------------

def _agent():
    from app.agents.runtime import Agent

    return Agent(name="chats-probe", description="probe", system_prompt="", allowed_blocks=[])


def _call(name, args, cid):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _scripted(monkeypatch, replies):
    seen = []

    async def fake_call(agent, messages, offered, model="", timeout=120.0):
        seen.append({"messages": [dict(m) for m in messages], "tools": [t["function"]["name"] for t in offered]})
        return {"status": "success", "message": replies.pop(0)}

    monkeypatch.setattr(llm, "call", fake_call)
    return seen


def _run(agent, **kw):
    async def go():
        return [e async for e in loop.stream(agent, **kw)]
    return asyncio.run(go())


@pytest.mark.parametrize("value", ["false", "", "0", None])
def test_off_the_tools_are_not_offered_not_run_and_the_model_reads_what_it_read_before(monkeypatch, value):
    owner = _user()
    project = _project(owner)
    _chat(project, owner, SUBJECTS[0][:2])
    monkeypatch.delenv(SWITCH, raising=False)
    before_tools = tool_registry.driver_tools()
    before = context.messages("What now?", None, project, owner, None, "ws-new")
    if value is not None:
        monkeypatch.setenv(SWITCH, value)
    assert not features.on("earlier_chats")
    assert tool_registry.driver_tools() == before_tools and not set(TOOLS) & set(before_tools)
    assert set(TOOLS) <= set(tool_registry.unavailable())
    assert context.messages("What now?", None, project, owner, None, "ws-new") == before
    assert earlier_chats.recent_block(project, owner, "ws-new") == "" and turn_facts.block() == ""
    for name in TOOLS:
        assert "switched off" in tool_registry.driver_refusal(name)
        assert "switched off" in tool_registry.unavailable_refusal(name)
    # A call the model makes anyway is refused before it runs, and reads nothing.
    seen = _scripted(monkeypatch, [
        {"content": "", "tool_calls": [_call("search_earlier_chats", {"query": "abutment"}, "c1")]},
        {"content": "I cannot look at earlier chats here."}])
    agent = _agent()

    async def never(call, *a, **k):
        raise AssertionError("a switched-off tool ran")

    monkeypatch.setattr(agent, "_run_tool_call", never)
    _run(agent, user_message="What did we settle?", project_id=project, user_id=owner, conversation_id="ws-new")
    assert not set(TOOLS) & set(seen[0]["tools"])
    refusal = [m for m in seen[1]["messages"] if m.get("role") == "tool"][0]["content"]
    assert "switched off" in refusal and "18.5" not in refusal


@pytest.mark.parametrize("value", ["true", "1", "on", "YES"])
def test_on_the_tools_are_offered_and_the_first_question_carries_the_recent_list(monkeypatch, value):
    owner = _user()
    project = _project(owner)
    chat = _chat(project, owner, SUBJECTS[0][:2])
    monkeypatch.setenv(SWITCH, value)
    assert features.on("earlier_chats") and set(TOOLS) <= set(tool_registry.driver_tools())
    assert not set(TOOLS) & set(tool_registry.unavailable())
    seen = _scripted(monkeypatch, [
        {"content": "", "tool_calls": [_call("search_earlier_chats", {"query": "abutment"}, "c1")]},
        {"content": "An earlier chat mentions the abutment; open the specification to confirm."}])
    agent = _agent()
    set_caller_user(owner)

    async def real(call, api_key=None, project_id=None, conversation_id=None, **kw):
        fn = call["function"]
        return await chat_tools.handle_search_earlier_chats(ToolCall(
            agent=agent, name=fn["name"], args=json.loads(fn["arguments"]),
            project_id=project_id, conversation_id=conversation_id))

    monkeypatch.setattr(agent, "_run_tool_call", real)
    new = f"ws-{project}-{uuid.uuid4().int % 10**13}"  # no row yet: the first question of a new chat
    _run(agent, user_message="What did we settle?", project_id=project, user_id=owner, conversation_id=new)
    system = [m["content"] for m in seen[0]["messages"] if m.get("role") == "system"]
    assert set(TOOLS) <= set(seen[0]["tools"])
    assert sum(earlier_chats.is_recent_block(text) for text in system) == 1 and any(chat in text for text in system)
    assert not earlier_chats.is_recent_block(system[0])  # its own message, never the shared prefix
    result = json.loads([m for m in seen[1]["messages"] if m.get("role") == "tool"][0]["content"])
    assert [c["id"] for c in result["result"]["chats"]] == [chat]


@pytest.mark.parametrize("on_premise,want", [(True, True), (False, True)])
def test_a_block_that_needs_nothing_outside_is_on_wherever_its_switch_is(monkeypatch, on_premise, want):
    monkeypatch.setattr(features, "on_premise", lambda: on_premise)
    assert features.on("earlier_chats") is want
    assert "earlier_chats" in features.all_on()
    row = next(r for r in features.report() if r["name"] == "earlier_chats")
    assert row["switch"] == SWITCH and row["on"] is True
    monkeypatch.setenv(SWITCH, "false")
    assert "earlier_chats" not in features.all_on()


# -- figures: an earlier chat dates a figure and is never its source --------------

def _chat_call(name, args, result, cid):
    return [
        {"role": "assistant", "content": "", "tool_calls": [_call(name, args, cid)]},
        {"role": "tool", "name": name, "tool_call_id": cid, "content": json.dumps({"ok": True, "result": result})}]


def _read_result(chat, on, said, answer):
    return {"chat": chat, "messages": [{"number": 1, "who": "user", "date": on, "text": said},
                                       {"number": 2, "who": "the Shovel", "date": on, "text": answer}]}


def _doc_hit(doc_id, name, text):
    return {"ok": True, "result": {"results": [
        {"document_id": doc_id, "filename": name, "snippet": text, "page": 3, "layer": "own"}]}}


OLD = [("ws-old-1", "2026-12-03", "18.5 m", "specdoc1", "Bridge Piling Specification.pdf",
        "Piles to the north abutment shall be 18.5 m long."),
       ("ws-old-2", "2026-11-19", "2400 mm", "notedoc2", "Culvert General Notes.pdf",
        "Headwall footing width: 2400 mm.")]


@pytest.mark.parametrize("chat,on,figure,doc,name,passage", OLD)
def test_a_figure_only_an_earlier_answer_holds_has_no_source_and_is_dated(chat, on, figure, doc, name, passage):
    messages = [{"role": "user", "content": "What did we settle last time?"}] + _chat_call(
        "read_earlier_chat", {"chat": chat}, _read_result(chat, on, "How big?", f"It is {figure}."), "c1")
    (entry,) = cp.figure_marks([f"Last time it was {figure} [source: {name}]."], messages, None)
    assert entry["source"] is None and entry["flag"] == pt.FLAG_NONE
    assert entry["said_in"] == {"chat": chat, "on": on}


@pytest.mark.parametrize("chat,on,figure,doc,name,passage", OLD)
def test_the_same_figure_read_again_from_its_document_is_the_documents(chat, on, figure, doc, name, passage):
    messages = [{"role": "user", "content": "What did we settle last time?"}] + _chat_call(
        "read_earlier_chat", {"chat": chat}, _read_result(chat, on, "How big?", f"It is {figure}."), "c1")
    messages += [
        {"role": "assistant", "content": "", "tool_calls": [_call("search_project_documents", {"query": "it"}, "c2")]},
        {"role": "tool", "name": "search_project_documents", "tool_call_id": "c2",
         "content": json.dumps(_doc_hit(doc, name, passage))}]
    (entry,) = cp.figure_marks([f"It is {figure} ({name})."], messages, None)
    assert entry["source"] == pt.SOURCE_PROJECT and entry["doc_id"] == doc
    assert "said_in" not in entry


@pytest.mark.parametrize("chat,on,figure,doc,name,passage", OLD)
def test_a_figure_in_the_users_own_earlier_words_is_the_users_dated(chat, on, figure, doc, name, passage):
    messages = [{"role": "user", "content": "What did I tell you last time?"}] + _chat_call(
        "read_earlier_chat", {"chat": chat}, _read_result(chat, on, f"Use {figure} for it.", "Noted."), "c1")
    (entry,) = cp.figure_marks([f"You said {figure}."], messages, None)
    assert entry["source"] == pt.SOURCE_USER and entry["said_in"] == {"chat": chat, "on": on}


@pytest.mark.parametrize("chat,on,figure,doc,name,passage", OLD)
def test_a_search_result_dates_a_figure_the_same_way(chat, on, figure, doc, name, passage):
    found = {"chats": [{"id": chat, "title": "t", "date": on, "passages": [
        {"who": "the Shovel", "date": on, "text": f"It is {figure}."}]}]}
    messages = [{"role": "user", "content": "And before?"}] + _chat_call(
        "search_earlier_chats", {"query": "it"}, found, "c1")
    (entry,) = cp.figure_marks([f"Before, it was {figure}."], messages, None)
    assert (entry["source"], entry["said_in"]) == (None, {"chat": chat, "on": on})


@pytest.mark.parametrize("length,chat,on", [(42.5, "ws-old-1", "2026-12-03"), (17.25, "ws-old-2", "2026-11-19")])
def test_an_old_figure_passed_straight_to_the_calculator_is_named_and_dated_under_the_result(length, chat, on):
    said = fs_holders(chat, on, "How long is the trench?", f"The trench is {length} m long.")
    rows = cp._input_rows("excavation_volume", {"length_m": length, "width_m": 3}, [], None, said)
    by_name = {r["name"]: r for r in rows}
    assert by_name["length_m"]["source"] == "unresolved"
    assert by_name["length_m"]["said_in"] == {"chat": chat, "on": on}
    assert "said_in" not in by_name["width_m"] and by_name["width_m"]["source"] == "unresolved"
    # The user's own earlier words make it the user's, with the date.
    own = fs_holders(chat, on, f"The trench is {length} m long.", "Noted.")
    (row,) = cp._input_rows("excavation_volume", {"length_m": length}, [], None, own)
    assert (row["source"], row["said_in"]) == ("user_text", {"chat": chat, "on": on})
    # Read again from its document in this turn, it is the document's: no date.
    from app.agents import figure_sources as fs
    passage = fs.Holder("passage", {"source": pt.SOURCE_PROJECT, "doc_id": "d7", "doc_name": "Trench.pdf",
                                    "chunk_index": 2}, text=f"Trench length {length} m.")
    (row,) = cp._input_rows("excavation_volume", {"length_m": length}, [passage], None, said)
    assert row["source"].startswith("document:d7") and "said_in" not in row


def fs_holders(chat, on, said, answer):
    from app.agents import figure_sources as fs

    ev = cp.build_evidence(None, [{"role": "user", "content": "q"}] + _chat_call(
        "read_earlier_chat", {"chat": chat}, _read_result(chat, on, said, answer), "c1"), tool_passages=True)
    return fs.said_before(ev)


@pytest.mark.parametrize("chat,on,figure,doc,name,passage", OLD)
def test_an_earlier_chat_backs_no_given_and_is_in_no_holder(chat, on, figure, doc, name, passage):
    from app.agents import figure_sources as fs

    messages = [{"role": "user", "content": "q"}] + _chat_call(
        "read_earlier_chat", {"chat": chat}, _read_result(chat, on, f"Use {figure}.", f"It is {figure}."), "c1")
    ev = cp.build_evidence(None, messages, tool_passages=True)
    assert len(fs.said_before(ev)) == 2 and fs.said_before(ev)[0].entry["by_user"] is True
    assert all(h.kind != "said" and "said_in" not in h.entry for h in fs.holders(ev))
    value, unit = figure.split()
    # The user's words of an earlier chat are not this turn's: nobody gave the quantity here.
    assert cp.given_check(messages)(float(value), unit) == ""
    assert cp.given_check([{"role": "user", "content": f"Use {figure}."}])(float(value), unit) == "user"


# -- a source mark copied from an earlier chat -------------------------------------

def _exit_turn(*tool_messages):
    from app.agents import answer_exit

    turn = answer_exit.Turn(question="q")
    for call_message, tool_message in zip(tool_messages[::2], tool_messages[1::2]):
        answer_exit.note_tool_message(call_message["tool_calls"][0], tool_message, turn)
    return turn


@pytest.mark.parametrize("chat,on,figure,doc,name,passage", OLD)
def test_a_source_mark_only_an_earlier_chat_holds_is_removed_and_the_sentence_stays(
        chat, on, figure, doc, name, passage):
    from app.agents import answer_exit

    old = _read_result(chat, on, "How big?", f"It is {figure} [1].")
    old["messages"][1]["figures_from"] = [{"figure": figure, "from": f"document {name}, page 3"}]
    read = _chat_call("read_earlier_chat", {"chat": chat}, old, "c1")
    answer = f"Last time it was {figure} [source: {name}]."
    checked = answer_exit.check_text(answer, turn=_exit_turn(*read), sources=[])
    assert name not in checked and "source" not in checked.lower() and figure in checked
    # With no earlier chat read, the same answer leaves as it does today.
    plain = answer_exit.check_text(answer, turn=_exit_turn(), sources=[])
    assert plain == answer_exit.check_text(answer, turn=answer_exit.Turn(question="q"), sources=[])
    assert name in plain
    # A mark for a document the old chat never named is not the chat's: untouched.
    other = f"It is {figure} [source: Some Other Register.pdf]."
    assert answer_exit.check_text(other, turn=_exit_turn(*read), sources=[]) == \
        answer_exit.check_text(other, turn=_exit_turn(), sources=[])


@pytest.mark.parametrize("chat,on,figure,doc,name,passage", OLD)
def test_the_mark_stays_when_the_turn_opened_the_document_again(chat, on, figure, doc, name, passage):
    from app.agents import answer_exit

    old = _read_result(chat, on, "How big?", f"It is {figure} (see {name}).")
    read = _chat_call("read_earlier_chat", {"chat": chat}, old, "c1")
    turn = _exit_turn(*read)
    rows = [{"doc_id": doc, "doc_name": name, "page": 3, "snippet": passage}]
    answer = f"It is {figure} [source: {name}]."
    checked = answer_exit.check_text(answer, turn=turn, sources=rows)
    assert name in checked
    assert checked == answer_exit.check_text(answer, turn=_exit_turn(), sources=rows)


# -- the record of a turn ---------------------------------------------------------

def _today():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")


@pytest.mark.parametrize("said,answer,word,figure", SUBJECTS)
def test_a_private_tools_query_and_result_are_in_no_form_of_the_record(monkeypatch, said, answer, word, figure):
    owner = _user()
    project = _project(owner)
    chat = _chat(project, owner, (said, answer))
    seen = _scripted(monkeypatch, [
        {"content": "", "tool_calls": [_call("search_earlier_chats", {"query": word}, "c1")]},
        {"content": "", "tool_calls": [_call("read_earlier_chat", {"chat": chat}, "c2")]},
        {"content": "An earlier chat covers it; open the specification to confirm the size."}])
    agent = _agent()
    set_caller_user(owner)
    handlers = {"search_earlier_chats": chat_tools.handle_search_earlier_chats,
                "read_earlier_chat": chat_tools.handle_read_earlier_chat}

    async def real(call, api_key=None, project_id=None, conversation_id=None, **kw):
        fn = call["function"]
        return await handlers[fn["name"]](ToolCall(
            agent=agent, name=fn["name"], args=json.loads(fn["arguments"]),
            project_id=project_id, conversation_id=conversation_id))

    monkeypatch.setattr(agent, "_run_tool_call", real)
    new = f"ws-{project}-{uuid.uuid4().int % 10**13}"
    events = _run(agent, user_message="Remind me of the earlier matter.", project_id=project, user_id=owner,
                  conversation_id=new, sheet_mode=True)
    # The model itself read the chat ...
    assert answer in json.dumps(seen[2]["messages"], ensure_ascii=False)
    (row,) = trace_store.records(_today(), new)
    (masked,) = trace_store.masked_records(_today(), new)
    for form in (row, masked):
        text = json.dumps(form, ensure_ascii=False, default=str)
        # ... and no form of the record holds what it was asked or returned,
        assert answer not in text and said not in text and figure not in text
        assert f'"{word}"' not in text and earlier_chats.RECENT_HEAD not in text
        # but that the tools ran is kept.
        assert [c["tool"] for r in form["rounds"] for c in r.get("calls") or []][:2] == [
            "search_earlier_chats", "read_earlier_chat"]
    assert row["private"] is True and "private" in trace_record.gate_failures(row)
    # What the answer itself says stays in the record, like every answer.
    assert "open the specification" in json.dumps(row, ensure_ascii=False)
    assert [e for e in events if e.get("type") == "end"]


@pytest.mark.parametrize("tool,args", [("search_project_documents", {"query": "slump"}),
                                       ("construction_calc", {"calculation": "x", "a": 2})])
def test_a_turn_with_no_private_tool_keeps_its_record_as_before(tool, args):
    rounds = [{"calls": [{"tool": tool, "args": args, "result": "the result text"}]}]
    calls = [{"tool": tool, "args": args}]
    messages = [{"role": "user", "content": "q"}, {"role": "tool", "name": tool, "content": "the result text"}]
    assert trace_record.without_private(rounds, calls, messages, [], []) == (rounds, calls, messages)
    hidden = trace_record.without_private(rounds, calls, messages, [tool], ["q"])
    assert hidden[0][0]["calls"][0] == {"tool": tool, "args": {}, "result": "", "result_chars": 15, "private": True}
    assert hidden[1] == [{"tool": tool, "args": {}, "private": True}]
    assert hidden[2] == [{"role": "tool", "name": tool, "content": ""}]
    assert rounds[0]["calls"][0]["result"] == "the result text"  # the turn's own lists are not changed


# -- what kind of turn this is ----------------------------------------------------

@pytest.mark.parametrize("zone,now,shown", [
    ("Asia/Riyadh", dt.datetime(2026, 12, 3, 22, 30, tzinfo=dt.timezone.utc), "2026-12-04"),
    ("America/Vancouver", dt.datetime(2026, 12, 4, 3, 0, tzinfo=dt.timezone.utc), "2026-12-03"),
])
def test_the_date_is_said_in_the_users_zone_when_it_is_known(zone, now, shown):
    turn_facts.set(turn_facts.Facts(zone=turn_facts.known_zone(zone)))
    assert shown in turn_facts.block(now) and zone in turn_facts.block(now)
    turn_facts.set(turn_facts.Facts(zone=turn_facts.known_zone("Not/AZone")))
    assert now.strftime("%Y-%m-%d") in turn_facts.block(now) and "Not/AZone" not in turn_facts.block(now)


@pytest.mark.parametrize("name", ["", None, 7, "Mars/Olympus", "../../etc/passwd"])
def test_an_unknown_zone_is_not_known_and_never_guessed(name):
    assert turn_facts.known_zone(name) == ""
    assert turn_facts.known_zone("Asia/Dubai") == "Asia/Dubai"


@pytest.mark.parametrize("channel", ["fax", "", "PAGE"])
def test_a_turn_names_a_channel_the_platform_knows(channel):
    with pytest.raises(ValueError):
        turn_facts.set(turn_facts.Facts(channel=channel))
    assert turn_facts.Facts(channel=turn_facts.TIMED, present=False).present is False


@pytest.mark.parametrize("present,listed", [(True, True), (False, False)])
def test_a_turn_nobody_is_present_at_carries_no_recent_list(present, listed):
    owner = _user()
    project = _project(owner)
    chat = _chat(project, owner, SUBJECTS[1][:2])
    turn_facts.set(turn_facts.Facts(channel=turn_facts.PAGE if present else turn_facts.TIMED, present=present))
    system = [m["content"] for m in context.messages("What now?", None, project, owner, None, "ws-new")
              if m["role"] == "system"]
    assert any(chat in text for text in system) is listed
    assert sum(text == turn_facts.block() for text in system) >= 1 or not turn_facts.block()


@pytest.mark.parametrize("beyond", [3, 40])
def test_a_read_past_the_end_of_a_chat_says_how_long_the_chat_is(beyond):
    owner = _user()
    pid = _project(owner)
    chat = _chat(pid, owner, SUBJECTS[0][:2])
    got = earlier_chats.read(pid, owner, chat, beyond)
    assert got["messages"] == [] and "2 messages" in got["error"] and str(beyond) in got["error"]
    assert "error" not in earlier_chats.read(pid, owner, chat, 2)


# -- the small rules, each asked directly ----------------------------------------

@pytest.mark.parametrize("name", TOOLS)
def test_a_tool_is_private_only_when_it_says_so(name):
    assert tool_registry.is_private(name) is True
    others = [t for t in tool_registry.driver_tools() if t not in TOOLS]
    assert others and not any(tool_registry.is_private(t) for t in others)
    assert tool_registry.is_private(name + "-not-a-tool") is False and tool_registry.is_private(None) is False


@pytest.mark.parametrize("value,want", [("true", True), ("false", False)])
def test_the_tools_ask_the_switch_each_time(monkeypatch, value, want):
    monkeypatch.setenv(SWITCH, value)
    assert chat_tools._available() is want
    assert all(tool_registry.is_available(tool_registry.result_spec(t)) is want for t in TOOLS)


@pytest.mark.parametrize("given,unit,number", [(18.5, "m", "18.5 m"), ("2400 mm", "", "2400 mm")])
def test_a_calculators_input_said_before_is_dated_and_one_never_said_is_not(given, unit, number):
    from app.agents import figure_sources

    where = {"chat": "ws-p-1", "on": "2026-12-03"}
    for by_user in (False, True):
        said = [figure_sources.Holder("said", {"said_in": where, "by_user": by_user}, text=f"It was {number} there.")]
        marks = figure_sources.said_of_input(given, unit, said)
        assert marks["said_in"] == where
        assert marks.get("source") == (pt.SOURCE_USER if by_user else None)
        assert figure_sources.said_of_input(77.25, "m", said) == {}
        assert figure_sources.said_of_input("no figure here", "m", said) == {}


@pytest.mark.parametrize("chat,on,figure,doc,name,passage", OLD)
def test_a_mark_another_tools_result_names_is_not_the_chats_to_remove(chat, on, figure, doc, name, passage):
    from app.agents import answer_exit

    listed = _chat_call("list_project_files", {}, {"files": [name]}, "c9")
    answer = f"It is {figure} [source: {name}]. Another sentence stays."
    turn = _exit_turn(*listed)
    assert answer_exit._private_notes(turn) == ""
    assert name in answer_exit.check_text(answer, turn=turn, sources=[])
    # Two marks copied from the chat both go, and every word between them stays.
    old = _read_result(chat, on, "How big?", f"It is {figure} (see {name}).")
    read = _exit_turn(*_chat_call("read_earlier_chat", {"chat": chat}, old, "c1"))
    twice = f"First {figure} [source: {name}], then the middle, then {figure} [source: {name}] and the end."
    checked = answer_exit.check_text(twice, turn=read, sources=[])
    assert name not in checked
    assert all(word in checked for word in ("First", "then the middle", "and the end")) and checked.count(figure) == 2


@pytest.mark.parametrize("said,answer,word,figure", SUBJECTS)
def test_the_date_of_a_chat_is_the_day_it_was_written(said, answer, word, figure):
    owner = _user()
    pid = _project(owner)
    chat = _chat(pid, owner, (said, answer))
    found = earlier_chats.find(pid, owner, word, leave_out=None)["chats"][0]
    assert found["date"] == _today() and {p["date"] for p in found["passages"]} == {_today()}
    assert {m["date"] for m in earlier_chats.read(pid, owner, chat)["messages"]} == {_today()}
    assert f"- {_today()}: " in earlier_chats.recent_block(pid, owner, None)


@pytest.mark.parametrize("nobody", [None, "", SYSTEM_USER_ID])
def test_a_caller_who_is_no_real_user_has_no_project_here(nobody):
    owner = _user()
    pid, shared = _project(owner), _project(SYSTEM_USER_ID, origin="system_seed")
    assert earlier_chats._project_ids(pid, owner) == [pid]
    assert earlier_chats._project_ids(pid, nobody) == [] == earlier_chats._project_ids(shared, nobody)
    assert earlier_chats._project_ids(None, owner) == []


@pytest.mark.parametrize("private", [True, False])
def test_the_record_of_a_turn_is_marked_private_only_when_a_private_thing_was_used(private):
    tool, told = "read_earlier_chat", "the user's own list"

    def record(**kw):
        return trace_record.build(
            turn="t1", question="q", rounds=[{"calls": [{"tool": tool, "args": {"chat": "c9"}, "result": "old words"}]}],
            final_answer="a", figures=[], ended="answer", question_set="teaching", seconds=1.0, provider="p",
            model="m", messages=[{"role": "system", "content": told}, {"role": "user", "content": "q"}],
            target_calls=[{"tool": tool, "args": {"chat": "c9"}}], **kw)

    for kw in ({"private_tools": [tool]}, {"private_messages": [told]}):
        row = record(**(kw if private else {}))
        text = json.dumps(row)
        assert ("private" in row) is private is ("private" in trace_record.gate_failures(row))
        hidden = "old words" if "private_tools" in kw else told
        assert (hidden not in text) is private


@pytest.mark.parametrize("name", ["kite", "harbour"])
def test_a_block_that_needs_the_date_puts_it_on_a_page_turn_while_it_is_on(monkeypatch, name):
    monkeypatch.setattr(features, "_FEATURES", {})
    monkeypatch.setattr(turn_facts, "_DATED_BY", set())
    switch = f"{name.upper()}_ENABLED"
    features.register(features.Feature(name, switch))
    monkeypatch.setenv(switch, "true")
    assert turn_facts.block() == ""  # on, and it never asked for the date
    turn_facts.dated_by(name)
    assert _today() in turn_facts.block()
    monkeypatch.setenv(switch, "false")
    assert turn_facts.block() == ""


@pytest.mark.parametrize("doc", ["specdoc1", "notedoc2"])
def test_the_loops_own_tools_leave_the_stored_list_of_documents_whole(doc):
    from app.agents.driver import tools as driver_tools
    from app.routers.exit_frames import _store_read_documents

    owner = _user()
    pid = _project(owner)
    search = _chat_call("search_project_documents", {}, {"results": [{"document_id": doc}]}, "c1")

    def stored(*more):
        chat = _chat(pid, owner, ("q", "It is set out there."))
        answer = agent_memory.get_messages(chat)[-1]["id"]
        turn = _exit_turn(*search, *more)
        assert _store_read_documents(answer, turn) is True
        assert _store_read_documents("no-such-answer", turn) is False
        return agent_memory.own_messages([pid], owner, only=chat)[0]["read_documents"]

    assert len(driver_tools.own()) == 4
    for name in driver_tools.own():
        assert stored(*_chat_call(name, {}, {"done": True}, "c2")) == {"ids": [doc], "complete": True}
    assert stored(*_chat_call("a_tool_that_does_not_say", {}, {}, "c2")) == {"ids": [doc], "complete": False}
