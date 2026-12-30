"""The steps a run of the Scheduler shares with every other turn, each asked
directly: storing an answer, bringing an old database up to date, declaring a
tool, offering tools and workflows, and running one."""
from __future__ import annotations

import asyncio
import contextvars
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import create_engine, text

from app.agents.core import tool_registry
from app.agents.driver import catalogue, context, loop, routes, tools as driver_tools
from app.agents.provenance_trail import LAST_PROVENANCE
from app.containers.construction import ConstructionContainer
from app.core import agent_memory, turn_facts
from tests.lane5_core_support import Param, construction_agent, drive, install_driver_stream, registered


def _alone(fn, *args, **kwargs):
    """``fn`` in a turn of the Scheduler: nobody is there."""
    ctx = contextvars.Context()
    ctx.run(turn_facts.set, turn_facts.Facts(channel=turn_facts.TIMED, present=False))
    return ctx.run(fn, *args, **kwargs)


# -- storing -------------------------------------------------------------

@pytest.mark.parametrize("figure,doc", [("40 mm", "d-1"), ("12 days", "d-2")])
def test_an_answer_is_stored_with_the_record_of_its_own_turn(figure, doc):
    chat = f"shared-{uuid.uuid4().hex}"
    created = agent_memory.get_or_create_conversation(chat, "driver", None)
    record = [{"figure": figure, "doc_id": doc}]
    token = LAST_PROVENANCE.set(record)
    try:
        agent_memory.append_message(chat, "user", "How much?")
        agent_memory.append_message(chat, "assistant", figure)
    finally:
        LAST_PROVENANCE.reset(token)
    assert [m["provenance"] for m in agent_memory.get_messages(chat)] == [None, record]
    assert agent_memory.get_or_create_conversation(chat, "driver", None)["updated_at"] > created["updated_at"]


@pytest.mark.parametrize("lacks", ["owner_id", "turn_end"])
def test_an_older_database_gains_the_column_it_lacks_and_only_on_sqlite(tmp_path, monkeypatch, lacks):
    url = f"sqlite:///{(tmp_path / 'old.db').as_posix()}"
    old = create_engine(url)
    with old.begin() as conn:
        for table, column in (("conversations", "owner_id"), ("messages", "turn_end")):
            conn.execute(text(f"CREATE TABLE {table} (id TEXT PRIMARY KEY{'' if column == lacks else f', {column} TEXT'})"))
    monkeypatch.setattr(agent_memory, "engine", old)

    def columns():
        with old.connect() as conn:
            return {r[1] for t in ("conversations", "messages") for r in conn.execute(text(f"PRAGMA table_info({t})"))}
    agent_memory._patch_conversation_columns("postgresql://another-server")  # Alembic's, never patched here
    assert lacks not in columns()
    agent_memory._patch_conversation_columns(url)
    agent_memory._patch_conversation_columns(url)  # a second start changes nothing
    assert {"owner_id", "turn_end"} <= columns()
    old.dispose()


# -- declaring, offering and running -------------------------------------

@pytest.mark.parametrize("name", ["shared_twice_a", "shared_twice_b"])
def test_a_tool_has_a_known_owner_and_one_handler(name):
    async def first(_call):
        return {}

    async def second(_call):
        return {}

    def declare(fn, owner="base"):
        return tool_registry.tool(name, owner=owner, display_name="Shared", stores=True,
                                  params={})(fn)
    with pytest.raises(ValueError, match="unknown tool owner"):
        declare(first, owner="nobody")
    try:
        assert declare(first) is first and declare(first) is first
        with pytest.raises(ValueError, match="registered twice"):
            declare(second)
        assert tool_registry.get(name).handler is first
        assert "nobody is here" in _alone(tool_registry.unavailable_refusal, name)
        assert tool_registry.unavailable_refusal(name) == ""
    finally:
        tool_registry._TOOLS.pop(name, None)


@pytest.mark.parametrize("nth", [0, 1])
def test_a_tool_named_like_a_workflow_is_offered_once(monkeypatch, nth):
    def names():
        offered = driver_tools.offered(construction_agent(), None, None, [])
        return [t["function"]["name"] for t in offered]
    plain = [n for n in names() if tool_registry.get(n)]
    listed = routes.catalogue()
    monkeypatch.setattr(routes, "catalogue", lambda: [*listed, plain[nth]])
    after = names()
    assert plain[nth] not in after and routes.RUN_WORKFLOW in after


@pytest.mark.parametrize("name,stores", [("shared_sends", True), ("shared_reads", False)])
def test_a_workflow_that_stores_is_held_back_only_when_nobody_is_there(monkeypatch, name, stores):
    monkeypatch.setattr(routes, "cards", lambda: {name: {"stores": stores}})
    assert routes.held_back(name) is False
    assert _alone(routes.held_back, name) is stores


@pytest.mark.parametrize("name", ["no_such_workflow", "nor_this_one"])
def test_an_unknown_workflow_is_said_to_be_unknown(name):
    said = asyncio.run(routes.run({"workflow": name}, "Do it.", None, None, None))
    assert said == {"ok": False, "error": f"No workflow named {name!r}."}
    box = ConstructionContainer()
    assert asyncio.run(box.route("", {}, {})) == {"status": "error", "error": "No action specified"}
    unknown = asyncio.run(box.route(name, {}, {}))
    assert unknown["status"] == "error" and name in unknown["error"]


@pytest.mark.parametrize("word", ["Qxnet", "Vrbol"])
def test_the_turn_tells_the_model_which_calculator_the_ask_names(monkeypatch, word):
    assert loop.stream  # what ``drive`` runs
    install_driver_stream(monkeypatch)
    display = f"{word} blend gate"
    with registered(f"lane5_{word.lower()}_gate", lambda blend: {"value": blend * 2}, display,
                    {"blend": Param("ratio", lo=0, hi=1, label="blend")}, {"value": "ratio"}):
        _events, seen = drive(monkeypatch, f"What is the {display.lower()} for a blend of 0.4?", [{"content": "It needs a run."}] * 3)
    first = seen[0]["messages"]
    assert [m["role"] for m in first if f"names the platform calculator {display}" in str(m["content"])] == ["system"]
    assert first[-1]["role"] == "user"


# -- several turns that start at once ------------------------------------

@pytest.mark.parametrize("ask", [catalogue._built, catalogue.switched_off, context.pack_teaching, context.file_teaching,
                                 lambda: catalogue._stored_entries("kernel", catalogue.kernel_entries),
                                 lambda: catalogue._stored_entries("sheet", catalogue.sheet_entries)])
def test_one_turn_at_a_time_fills_what_all_turns_read(ask):
    alone = ask()
    with ThreadPoolExecutor(1) as other:
        with catalogue._CACHE_LOCK:
            asked = other.submit(ask)
            with pytest.raises(TimeoutError):
                asked.result(timeout=0.2)
        assert asked.result(timeout=30) == alone


@pytest.mark.parametrize("given,more", [(2, {}), (3, {"plus": 4})])
def test_one_thread_changes_nothing_of_what_it_runs(given, more):
    def twice(n, plus=0):
        """Said twice."""
        return 2 * n + plus
    held = catalogue.one_thread(twice)
    assert held(given, **more) == twice(given, **more) and (held.__name__, held.__doc__) == ("twice", "Said twice.")
