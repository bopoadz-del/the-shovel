"""Earlier chats through ``POST /v1/chat/stream``, the door the page uses.

The model is scripted; the access checks, the tools, the documents on disk,
the exit checks and the store are the real ones. What an inner function does
alone is in ``tests/test_earlier_chats.py``.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agents import answer_exit
from app.agents import provenance_trail as pt
from app.agents.driver import llm, trace_store
from app.core import agent_memory, earlier_chats, jwt_auth, users
from app.core import projects as store
from tests.conftest import is_construction_kit_enabled
from tests._fixture_values import PASSWORD
from tests.lane5_core_support import install_driver_stream

FIXTURES = Path(__file__).parent / "fixtures"
SWITCH = earlier_chats.FEATURE.switch
#: The page's own turn, and one with an agent picked: two ways through the route.
AGENTS = [None, "project-assistant"]
# (what is asked about, the figure, the file, what the file says)
SUBJECTS = [
    ("north abutment piles", "18.5 m", "Bridge Piling Specification.txt",
     "Piles to the north abutment shall be 18.5 m long."),
    ("culvert headwall footing", "2400 mm", "Culvert General Notes.txt",
     "The headwall footing width shall be 2400 mm throughout."),
]


@pytest.fixture(autouse=True)
def _driven(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DRIVER_MODE", "request")
    monkeypatch.setenv(SWITCH, "true")
    install_driver_stream(monkeypatch)
    trace_store.forget_held()
    yield
    trace_store.forget_held()


@pytest.fixture(scope="module")
def client():
    from app.main import app

    with TestClient(app) as held:
        yield held


class Seat:
    """One signed-in user, their project, and one readable document in it."""

    def __init__(self, tmp_path, name, says):
        self.user = users.create_user(f"r{uuid.uuid4().hex[:10]}@example.com", PASSWORD)["id"]
        self.project = store.create_project(f"Synthetic {uuid.uuid4().hex[:6]}", user_id=self.user)["id"]
        path = tmp_path / name
        path.write_text(says)
        self.doc = store.add_document(self.project, name, stored_as=name, file_path=str(path))["id"]
        self.name = name

    def new_chat(self):
        return f"ws-{self.project}-{uuid.uuid4().int % 10**13}"

    def earlier(self, said, answer, provenance=None):
        chat = self.new_chat()
        agent_memory.get_or_create_conversation(chat, "project-assistant", self.project, owner_id=self.user)
        agent_memory.append_message(chat, "user", said)
        agent_memory.append_message(chat, "assistant", answer, provenance)
        return chat


def _calls(*named):
    return {"content": "", "tool_calls": [
        {"id": f"c{uuid.uuid4().hex[:6]}", "type": "function",
         "function": {"name": name, "arguments": json.dumps(args)}} for name, args in named]}


def ask(monkeypatch, client, seat, message, replies, agent=None, chat=None):
    """One turn through the route. Returns (end event, stored answer, what the
    model was sent at each step)."""
    seen, left = [], list(replies)

    async def scripted(_agent, messages, offered, model="", timeout=120.0):
        seen.append([dict(m) for m in messages])
        return {"status": "success", "message": left.pop(0)}

    monkeypatch.setattr(llm, "call", scripted)
    chat = chat or seat.new_chat()
    body = {"message": message, "project_id": seat.project, "conversation_id": chat}
    reply = client.post("/v1/chat/stream", json={**body, **({"agent": agent} if agent else {})}, headers={
        "Authorization": f"Bearer {jwt_auth.create_token(seat.user)}", "X-Fork-Driver": "sheet"})
    assert reply.status_code == 200, reply.text
    events = [json.loads(line[6:]) for line in reply.text.splitlines() if line.startswith("data: {")]
    (end,) = [e for e in events if e.get("type") == "end"]
    assert not left, "the model was not asked for every scripted reply"
    rows = agent_memory.own_messages([seat.project], seat.user, limit=None, only=chat)
    shown = end.get("content") or "".join(e.get("content", "") for e in events if e.get("type") == "token")
    return {**end, "content": shown}, rows[0], seen


@pytest.mark.parametrize("agent", AGENTS)
@pytest.mark.parametrize("about,figure,name,says", SUBJECTS)
def test_a_document_opened_again_keeps_its_mark_and_owns_the_figure(
        monkeypatch, tmp_path, client, about, figure, name, says, agent):
    seat = Seat(tmp_path, name, says)
    old = seat.earlier(f"What is it for the {about}?", f"It is {figure} [source: {name}].")
    end, _row, _seen = ask(monkeypatch, client, seat, f"What did we settle for the {about}?", [
        _calls(("read_earlier_chat", {"chat": old})), _calls(("fetch_document", {"filename": name})),
        {"content": f"For the {about} it is {figure} [source: {name}]."}], agent)
    # The answer leaves as it does when no earlier chat was read at all.
    plain, _row, _seen = ask(monkeypatch, client, seat, f"What did we settle for the {about}?", [
        _calls(("fetch_document", {"filename": name})),
        {"content": f"For the {about} it is {figure} [source: {name}]."}], agent)
    assert end["content"] == plain["content"] and "[1]" in end["content"]
    assert end["citations"] == plain["citations"] and len(end["citations"]) == 1
    (entry,) = [e for e in end["provenance"] if e["figure"] == figure]
    assert (entry["source"], entry["doc_id"]) == (pt.SOURCE_PROJECT, seat.doc) and "said_in" not in entry


@pytest.mark.parametrize("agent", AGENTS)
@pytest.mark.parametrize("about,figure,name,says", SUBJECTS)
def test_a_document_only_the_earlier_chat_names_loses_its_mark(
        monkeypatch, tmp_path, client, about, figure, name, says, agent):
    seat = Seat(tmp_path, name, says)
    old = seat.earlier(f"What is it for the {about}?", f"It is {figure} [source: {name}].")
    end, _row, _seen = ask(monkeypatch, client, seat, f"What did we settle for the {about}?", [
        _calls(("read_earlier_chat", {"chat": old})),
        {"content": f"For the {about} it was {figure} [source: {name}]."}], agent)
    assert name not in end["content"] and "[" not in end["content"] and figure in end["content"]
    (entry,) = [e for e in end["provenance"] if e["figure"] == figure]
    assert entry["source"] is None and entry["said_in"]["chat"] == old


@pytest.mark.parametrize("switch", ["true", "false"])
@pytest.mark.parametrize("agent", AGENTS)
@pytest.mark.parametrize("about,figure,name,says", SUBJECTS)
def test_the_answer_records_the_document_it_read_with_the_block_on_or_off(
        monkeypatch, tmp_path, client, about, figure, name, says, agent, switch):
    monkeypatch.setenv(SWITCH, switch)
    seat = Seat(tmp_path, name, says)
    _end, row, _seen = ask(monkeypatch, client, seat, f"What is it for the {about}?", [
        _calls(("fetch_document", {"filename": name})), {"content": f"It is {figure} [source: {name}]."}], agent)
    assert row["read_documents"] == {"ids": [seat.doc], "complete": True}
    # A turn that read nothing says so, and it is the whole of it.
    _end, row, _seen = ask(monkeypatch, client, seat, "Thanks.", [{"content": "You are welcome."}], agent)
    assert row["read_documents"] == {"ids": [], "complete": True}


@pytest.mark.parametrize("length,width,depth", [(42.5, 3, 2), (17.25, 4, 1.5)])
def test_an_old_figure_given_to_the_calculator_is_dated_under_its_result(
        monkeypatch, tmp_path, client, length, width, depth):
    seat = Seat(tmp_path, *SUBJECTS[0][2:])
    old = seat.earlier("How long is the trench?", f"The trench is {length} m long.")
    volume = f"{length * width * depth:g} m3"
    end, _row, _seen = ask(monkeypatch, client, seat, f"Dig it {width} m wide and {depth} m deep.", [
        _calls(("read_earlier_chat", {"chat": old})),
        _calls(("construction_calc", {"calculation": "excavation_volume", "length_m": length, "width_m": width,
                                      "depth_m": depth})),
        {"content": f"The volume is {volume}."}])
    (entry,) = [e for e in end["provenance"] if e["figure"] == volume]
    inputs = {i["name"]: i for i in entry["inputs"]}
    assert inputs["length_m"]["said_in"]["chat"] == old and inputs["length_m"]["source"] == "unresolved"
    assert "said_in" not in inputs["width_m"] and "said_in" not in inputs["depth_m"]


@pytest.mark.parametrize("about,figure,name,says", SUBJECTS)
def test_a_record_that_cannot_be_stored_leaves_the_answer_as_it_is(
        monkeypatch, tmp_path, client, about, figure, name, says):
    def broken(*_a, **_k):
        raise RuntimeError("the store is down")

    monkeypatch.setattr(agent_memory, "attach_read_documents", broken)
    seat = Seat(tmp_path, name, says)
    end, row, _seen = ask(monkeypatch, client, seat, f"What is it for the {about}?", [
        _calls(("fetch_document", {"filename": name})), {"content": f"It is {figure} [source: {name}]."}])
    assert figure in end["content"] and end["message_id"] == row["id"] and row["read_documents"] is None


@pytest.mark.skipif(not is_construction_kit_enabled(), reason="requires the construction kit")
@pytest.mark.parametrize("agent", AGENTS)
@pytest.mark.parametrize("fixture,name", [("resource_loaded.xer", "Works Programme.xer"),
                                          ("resource_loaded_mixed.xer", "Recovery Programme.xer")])
def test_a_programme_run_again_keeps_the_mark(monkeypatch, tmp_path, client, fixture, name, agent):
    """A tool that names its file in a field of its own, with the real file."""
    seat = Seat(tmp_path, name, (FIXTURES / fixture).read_text(encoding="utf-8", errors="replace"))
    old = seat.earlier("What comes next?", f"Three weeks of work [source: {name}].")
    ahead = _calls(("look_ahead", {"schedule_file": name}))
    said = {"content": f"These are the next weeks [source: {name}]."}
    end, _row, seen = ask(monkeypatch, client, seat, "And now?", [
        _calls(("read_earlier_chat", {"chat": old})), ahead, said], agent)
    (result,) = [json.loads(m["content"]) for m in seen[-1] if m.get("name") == "look_ahead"]
    assert result["ok"] is True, result
    plain, _row, _seen = ask(monkeypatch, client, seat, "And now?", [ahead, said], agent)
    assert "[1]" in plain["content"] and end["content"] == plain["content"]
    assert end["citations"] == plain["citations"]


@pytest.mark.parametrize("agent", AGENTS)
@pytest.mark.parametrize("about,figure,name,says", SUBJECTS)
def test_after_a_hand_off_the_users_turn_goes_on_with_its_own_record(
        monkeypatch, tmp_path, client, about, figure, name, says, agent):
    from app.agents.runtime import AGENT_REGISTRY

    async def specialist(self, message, **_kwargs):
        answer_exit.open_turn(message)  # as a turn of its own does
        answer_exit.note_tool_message({"id": "s1", "function": {"name": "fetch_document", "arguments": "{}"}}, {
            "role": "tool", "tool_call_id": "s1", "content": json.dumps({"ok": True, "result": {"document_id": "theirs"}})})
        return {"status": "success", "answer": "Nothing on that."}

    monkeypatch.setattr(type(AGENT_REGISTRY["bim-analyst"]), "chat", specialist)
    seat = Seat(tmp_path, name, says)
    old = seat.earlier(f"What is it for the {about}?", f"It is {figure} [source: {name}].")
    end, row, _seen = ask(monkeypatch, client, seat, f"What did we settle for the {about}?", [
        _calls(("read_earlier_chat", {"chat": old})),
        _calls(("delegate_to_agent", {"agent_name": "bim-analyst", "message": "Is there a model?"})),
        _calls(("fetch_document", {"filename": name})),
        {"content": f"For the {about} it is {figure} [source: {name}]."}], agent)
    assert "[1]" in end["content"] and seat.doc in row["read_documents"]["ids"]
    # The specialist read something the record does not name, so it is not whole.
    assert "theirs" not in row["read_documents"]["ids"] and row["read_documents"]["complete"] is False
