"""An answer's download and feedback name it by the id it was stored under.

Live (REPORT_TESTER_1322Z, 10 Dec): the first question stalled past the
client's wait, the second was sent while it still ran, and the Word and
Excel buttons under the second answer gave no file. The screen numbered the
answer among EVERY assistant bubble (the stalled one included); the store
numbered it among the answers it held, in its newest-200 window. The two
counts disagreed, the export said "out of range", and no file came. The same
disagreement can export a DIFFERENT answer than the one pressed.

The rules held here:

* The stream's ``end`` frame carries ``message_id``: the id the answer was
  stored under.
* The export and the feedback route take ``message_id`` and resolve exactly
  that stored answer, whatever errored, stalled or ran before it, and however
  long the conversation is.
* An id that is not an answer of this conversation (another conversation's,
  a user turn's, an unknown one) is a 404, never some other answer.
* Without ``message_id`` the routes still take ``message_index`` as before.

Every question and answer is invented by the test; what is expected is read
off the test's own input.
"""
from __future__ import annotations

import asyncio
import io
import json
import uuid

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routers import exports
from tests._fixture_values import PW_06

_RUN = uuid.uuid4().hex[:8]


# ── the end frame carries the stored id ─────────────────────────────────

def _frame(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


def _events(frames: list[str]) -> list[dict]:
    out = []
    for raw in frames:
        if isinstance(raw, str) and raw.startswith("data: "):
            out.append(json.loads(raw[len("data: "):].strip()))
    return out


@pytest.mark.parametrize("answer", [
    "Gate 2 opens at 6am for deliveries.",
    "The podium slab is 300 mm thick.",
])
def test_the_end_frame_carries_the_id_the_answer_was_stored_under(answer):
    from app.core import agent_memory
    from app.core.offload import off_loop
    from app.routers.exit_frames import with_answer_exit

    cid = f"conv-endid-{uuid.uuid4().hex[:8]}"
    agent_memory.get_or_create_conversation(cid, "project_assistant", None)
    stored_rows: list[dict] = []

    async def turn():
        # As the driver does: the answer is stored (off the loop), then the
        # end frame leaves.
        yield _frame({"type": "token", "content": answer})
        stored_rows.append(await off_loop(agent_memory.append_message, cid, "assistant", answer))
        yield _frame({"type": "end", "content": answer, "complete": True})

    async def collect():
        return [f async for f in with_answer_exit(turn(), "a question")]

    events = _events(asyncio.run(collect()))
    ends = [e for e in events if e.get("type") == "end"]
    assert len(ends) == 1, events
    assert ends[0]["message_id"] == stored_rows[0]["id"]


@pytest.mark.parametrize("content", [
    "Nothing was stored for this turn.",
    "The answer was shown but never saved.",
])
def test_an_end_frame_with_no_stored_answer_names_none(content):
    from app.routers.exit_frames import with_answer_exit

    async def turn():
        yield _frame({"type": "end", "content": content, "complete": True})

    async def collect():
        return [f async for f in with_answer_exit(turn(), "a question")]

    ends = [e for e in _events(asyncio.run(collect())) if e.get("type") == "end"]
    assert len(ends) == 1
    assert "message_id" not in ends[0]


# ── the export resolves the named answer ────────────────────────────────

@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _register(client, suffix: str) -> dict:
    email = f"storedid-{suffix}-{_RUN}@x.com"
    reg = client.post("/v1/users/register", json={"email": email, "password": PW_06})
    assert reg.status_code in (200, 201, 409), reg.text
    token = client.post("/v1/users/login", json={"email": email, "password": PW_06}).json()["token"]
    return {"Authorization": f"Bearer {token}"}


def _project(client, headers, name: str) -> str:
    res = client.post("/v1/projects", json={"name": name}, headers=headers)
    assert res.status_code in (200, 201), res.text
    return res.json()["id"]


def _turn(cid: str, pid: str, ask: str, answer: str) -> dict:
    from app.core import agent_memory

    agent_memory.get_or_create_conversation(cid, "project_assistant", pid)
    agent_memory.append_message(cid, "user", ask)
    return agent_memory.append_message(cid, "assistant", answer)


def _export(client, headers, pid, cid, query: str):
    path = app.url_path_for(
        exports.export_conversation_message.__name__, project_id=pid, conversation_id=cid,
    )
    return client.post(f"{path}?{query}", headers=headers)


def _docx_title(raw: bytes) -> str:
    from docx import Document

    paras = [p for p in Document(io.BytesIO(raw)).paragraphs if p.text.strip()]
    assert paras and paras[0].style.name == "Title", [(p.style.name, p.text) for p in paras[:2]]
    return paras[0].text.strip()


# What the tester's run left: a stalled first turn whose answer was never
# stored, then a second answer. The screen counts both bubbles; the store
# holds one. (screen bubbles before the pressed answer, stored answers before it)
STALLED_THEN_ANSWERED = {
    "stalled_first": (1, []),
    "earlier_answer_then_stalled": (2, [("When is the pour?", "## Pour Date\n\nThe pour is on Tuesday.")]),
}


@pytest.mark.parametrize("case", sorted(STALLED_THEN_ANSWERED))
@pytest.mark.parametrize("fmt", ["docx", "xlsx"])
def test_the_pressed_answer_downloads_after_a_stalled_turn(client, case, fmt):
    screen_index, earlier = STALLED_THEN_ANSWERED[case]
    headers = _register(client, f"stall-{case}-{fmt}")
    pid = _project(client, headers, f"StoredId-{case}-{fmt}-{_RUN}")
    cid = f"ws-{pid}-2000"
    for ask, answer in earlier:
        _turn(cid, pid, ask, answer)
    tag = f"Block {screen_index + len(earlier)}"
    pressed = _turn(cid, pid, "Put the crane schedule in a document",
                    f"## Crane Schedule {tag}\n\nTower crane 1 is erected in week 3.")

    by_id = _export(client, headers, pid, cid,
                    f"format={fmt}&scope=document&message_id={pressed['id']}")
    assert by_id.status_code == 200, by_id.text
    # A produced document is named after its title.
    assert f"Crane_Schedule_{tag.replace(' ', '_')}.{fmt}" in by_id.headers.get("content-disposition", "")
    if fmt == "docx":
        assert _docx_title(by_id.content) == f"Crane Schedule {tag}"

    # The position the screen counted names no stored answer: the old
    # request is what failed live.
    by_screen = _export(client, headers, pid, cid,
                        f"format={fmt}&scope=document&message_index={screen_index}")
    assert by_screen.status_code == 404, by_screen.text


@pytest.mark.parametrize("turns", [110, 130])
def test_an_answer_older_than_the_read_window_still_downloads(client, turns):
    headers = _register(client, f"long-{turns}")
    pid = _project(client, headers, f"StoredId-long-{turns}-{_RUN}")
    cid = f"ws-{pid}-3000"
    first = _turn(cid, pid, "Name the first document", f"## Opening Note {turns}\n\nThe site opens in March.")
    for i in range(turns - 1):
        _turn(cid, pid, f"Follow-up {i}", f"Answer {i}.")

    res = _export(client, headers, pid, cid, f"format=docx&scope=document&message_id={first['id']}")
    assert res.status_code == 200, res.text
    assert _docx_title(res.content) == f"Opening Note {turns}"


@pytest.mark.parametrize("which", ["other_conversation", "user_turn", "unknown"])
def test_an_id_that_is_not_an_answer_here_is_404_never_another_answer(client, which):
    headers = _register(client, f"foreign-{which}")
    pid = _project(client, headers, f"StoredId-foreign-{which}-{_RUN}")
    cid = f"ws-{pid}-4000"
    other = f"ws-{pid}-4001"
    _turn(cid, pid, "What is the slab grade?", "## Slab Grade\n\nC40.")
    other_answer = _turn(other, pid, "What is the wall grade?", "## Wall Grade\n\nC32.")
    from app.core import agent_memory

    user_row = next(m for m in agent_memory.get_messages(cid, limit=None) if m["role"] == "user")
    named = {
        "other_conversation": other_answer["id"],
        "user_turn": user_row["id"],
        "unknown": str(uuid.uuid4()),
    }[which]

    res = _export(client, headers, pid, cid, f"format=docx&scope=document&message_id={named}")
    assert res.status_code == 404, res.text


@pytest.mark.parametrize("index, title", [(0, "First Answer"), (-1, "Second Answer")])
def test_without_an_id_the_index_still_works(client, index, title):
    headers = _register(client, f"index{index}")
    pid = _project(client, headers, f"StoredId-index{index}-{_RUN}")
    cid = f"ws-{pid}-5000"
    _turn(cid, pid, "First", "## First Answer\n\nOne.")
    _turn(cid, pid, "Second", "## Second Answer\n\nTwo.")

    res = _export(client, headers, pid, cid, f"format=docx&scope=document&message_index={index}")
    assert res.status_code == 200, res.text
    assert _docx_title(res.content) == title


# ── the store's lookup ──────────────────────────────────────────────────

@pytest.mark.parametrize("text", ["The basement is 2 levels deep.", "The roof is a green roof."])
def test_get_message_returns_that_row_of_that_conversation_only(text):
    from app.core import agent_memory

    cid = f"conv-get-{uuid.uuid4().hex[:8]}"
    other = f"conv-get-{uuid.uuid4().hex[:8]}"
    for c in (cid, other):
        agent_memory.get_or_create_conversation(c, "project_assistant", None)
    agent_memory.append_message(cid, "user", "a question")
    row = agent_memory.append_message(cid, "assistant", text)
    elsewhere = agent_memory.append_message(other, "assistant", text)

    got = agent_memory.get_message(cid, row["id"])
    assert got is not None
    assert (got["id"], got["role"], got["content"]) == (row["id"], "assistant", text)
    assert agent_memory.get_message(cid, elsewhere["id"]) is None
    assert agent_memory.get_message(other, row["id"]) is None
    assert agent_memory.get_message(cid, str(uuid.uuid4())) is None
    assert agent_memory.get_message(cid, "") is None


# ── feedback resolves the named answer ──────────────────────────────────

@pytest.mark.parametrize("pick", [0, 1])
def test_feedback_records_the_named_answer(tmp_path, monkeypatch, pick):
    import importlib

    from fastapi import FastAPI
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    import app.blocks.ml_loop as ml_loop_mod
    from app.blocks.ml_loop import MLLoopBlock
    from app.core.ml_loop.settings import MLLoopSettings
    from app.core.ml_loop.store import MLLoopRepository, create_tables

    engine = create_engine(f"sqlite:///{tmp_path / 'ml.db'}")
    create_tables(engine)
    factory = sessionmaker(bind=engine)
    MLLoopBlock.configure(MLLoopSettings(build_sha="sha-storedid", session_factory=factory))
    ml_loop_mod._shared_block = None
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    import app.core.agent_memory as am

    importlib.reload(am)
    from app.core import projects as projects_store

    monkeypatch.setattr(projects_store, "can_access_project", lambda *_a, **_k: True)
    monkeypatch.setattr(projects_store, "storage_project_id", lambda pid: pid)
    monkeypatch.setattr(projects_store, "project_owner", lambda _pid: "owner")
    monkeypatch.setattr(projects_store, "_master_corpus_source", lambda _pid: None)
    try:
        from app.dependencies import require_user
        from app.routers import feedback

        api = FastAPI()
        api.include_router(feedback.router)
        api.dependency_overrides[require_user] = lambda: {"user_id": "owner", "role": "user"}
        am.get_or_create_conversation("conv-sid", "scout", project_id="proj-sid", owner_id="owner")
        rows = []
        for text in ("The lift core is 400 mm.", "The rebar lap is 50 bar diameters."):
            am.append_message("conv-sid", "user", "a question")
            rows.append(am.append_message("conv-sid", "assistant", text))
        target = rows[pick]

        # Addressed by its handler, so the request provably reaches
        # feedback.submit_answer_feedback. message_index points elsewhere on
        # purpose: the id decides.
        path = api.url_path_for(feedback.submit_answer_feedback.__name__)
        resp = TestClient(api).post(path, json={
            "project_id": "proj-sid", "conversation_id": "conv-sid",
            "message_id": target["id"], "message_index": 1 - pick, "kind": "correct",
            "answer_head": target["content"],
        })
        assert resp.status_code == 200, resp.text
        assert resp.json()["message_id"] == target["id"]

        foreign = TestClient(api).post(path, json={
            "project_id": "proj-sid", "conversation_id": "conv-sid",
            "message_id": str(uuid.uuid4()), "kind": "correct",
        })
        assert foreign.status_code == 404, foreign.text
        assert MLLoopRepository(factory).rows("ml_feedback", project_id="proj-sid")[0]["message_id"] == target["id"]
    finally:
        MLLoopBlock.configure(None)
        ml_loop_mod._shared_block = None
        engine.dispose()
