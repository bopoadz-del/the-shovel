"""Everything the platform holds is within the model's reach, or says why not
(config/not_offered.yaml, read by ``app.agents.driver.reach``).

The checks hold no list of names: what is held and what is offered are the
platform's own answers, and the file is the only place a name is written.
"""
from __future__ import annotations

import pytest

from app.agents.core import tool_registry
from app.agents.driver import reach, routes
from tests.conftest import requires_construction_kit

#: Still to decide in steps 2 to 4 of the 27 Dec order (production profile):
#: 14 container actions and 26 blocks. Removed in the last step.
STILL_TO_DECIDE = 40


@pytest.mark.xfail(strict=True, reason=f"{STILL_TO_DECIDE} held, not offered and not yet decided (steps 2 to 4)")
def test_everything_held_is_offered_or_named():
    assert reach.out_of_reach() == {"actions": [], "blocks": []}


@requires_construction_kit
def test_every_name_the_file_gives_is_held():
    assert reach.unknown() == {"actions": [], "blocks": []}


@requires_construction_kit
@pytest.mark.parametrize("kind", ["actions", "blocks"])
def test_nothing_is_both_offered_and_named(kind):
    named, now = reach.not_offered(), reach.held()
    assert named[kind], f"the file names no {kind}"
    assert [n for n in named[kind] if now[kind].get(n)] == []


@requires_construction_kit
@pytest.mark.parametrize("kind", ["actions", "blocks"])
def test_what_is_out_of_reach_is_held_and_not_offered(kind):
    now, named = reach.held(), reach.not_offered()
    for name in reach.out_of_reach()[kind]:
        assert now[kind][name] is False and name not in named[kind]


@requires_construction_kit
@pytest.mark.parametrize("door", ["tools", "workflows"])
def test_what_is_offered_is_the_platforms_own_answer(door):
    got = reach.offered()
    assert got[door], f"no {door} offered"
    assert got["workflows"] == set(routes.catalogue())
    assert got["tools"] <= set(tool_registry.driver_tools())
    assert not got["tools"] & got["workflows"]


@requires_construction_kit
@pytest.mark.parametrize("kind", ["actions", "blocks"])
def test_a_container_and_its_offered_workflows_are_held_as_offered(kind):
    now, doors = reach.held(), reach.offered()
    assert any(now[kind].values()) and not all(now[kind].values())
    assert all(not n.startswith("_") for n in now[kind])
    if kind == "actions":
        assert all(now[kind][w] for w in doors["workflows"] if w in now[kind])
        assert "route" not in now[kind] and "process" not in now[kind]
    else:
        assert now[kind]["construction"] is True


# The file's rules, on a held and offered world written here.

HELD = {"actions": {"shown": True, "hidden": False, "twin": False},
        "blocks": {"reader": True, "engine": False, "spare": False}}
DOORS = {"tools": {"read_tool"}, "workflows": {"shown"}}


def _world(monkeypatch, entries):
    monkeypatch.setattr(reach, "held", lambda: HELD)
    monkeypatch.setattr(reach, "offered", lambda: DOORS)
    monkeypatch.setattr(reach, "_load", lambda: {"actions": {}, "blocks": {}, **entries})


@pytest.mark.parametrize("entries, says", [
    ({"actions": {"hidden": {"because": "forgotten"}}}, "is not one of"),
    ({"blocks": {"engine": {"because": ""}}}, "is not one of"),
    ({"actions": {"shown": {"because": "plumbing"}}}, "the model is offered it"),
    ({"blocks": {"reader": {"because": "infrastructure"}}}, "the model is offered it"),
    ({"actions": {"hidden": {"because": "owner_dropped"}}}, "says when"),
    ({"blocks": {"engine": {"because": "owner_dropped", "said": ""}}}, "says when"),
    ({"actions": {"hidden": {"because": "read_by", "tool": "no_such_tool"}}}, "which is not offered"),
    ({"actions": {"hidden": {"because": "read_by", "workflow": "read_tool"}}}, "which is not offered"),
    ({"blocks": {"engine": {"because": "read_by", "tool": "read_tool", "at": "app/agents/driver/reach.py:1"}}},
     "no line that names it"),
    ({"blocks": {"engine": {"because": "read_by", "tool": "read_tool", "at": "nowhere"}}}, "no line that names it"),
    ({"actions": {"hidden": {"because": "same_as", "action": "twin"}}}, "which is not offered"),
    ({"blocks": {"engine": {"because": "same_as", "block": "spare"}}}, "which is not offered"),
])
def test_the_file_is_refused_when_it_says_what_is_not_so(monkeypatch, entries, says):
    _world(monkeypatch, entries)
    with pytest.raises(reach.ReachError, match=says):
        reach.not_offered()


@pytest.mark.parametrize("entries, out", [
    ({"actions": {"hidden": {"because": "same_as", "action": "shown"}, "twin": {"because": "plumbing"}}},
     {"actions": [], "blocks": ["engine", "spare"]}),
    ({"actions": {"hidden": {"because": "read_by", "tool": "read_tool"}},
      "blocks": {"engine": {"because": "same_as", "block": "reader"},
                 "spare": {"because": "owner_dropped", "said": "27 Dec"}}},
     {"actions": ["twin"], "blocks": []}),
    # a name the platform does not hold here is not checked: it is unknown
    ({"actions": {"elsewhere": {"because": "forgotten"}}},
     {"actions": ["hidden", "twin"], "blocks": ["engine", "spare"]}),
])
def test_out_of_reach_is_what_is_held_not_offered_and_not_named(monkeypatch, entries, out):
    _world(monkeypatch, entries)
    assert reach.out_of_reach() == out
    assert reach.unknown()["actions"] == sorted(set(entries.get("actions", {})) - set(HELD["actions"]))


@pytest.mark.parametrize("at, block, names", [
    ("app/agents/driver/reach.py:1", "Everything", True),
    ("config/not_offered.yaml:1", "not offered", True),
    ("app/agents/driver/reach.py:1", "nothing here", False),
    ("app/agents/driver/reach.py:99999", "Everything", False),
    ("app/agents/driver/reach.py:x", "Everything", False),
    ("no/such/file.py:1", "Everything", False),
    ("", "Everything", False),
])
def test_a_read_by_line_names_its_block(at, block, names):
    assert reach._names_the_block(at, block) is names


@pytest.mark.parametrize("kind", ["actions", "blocks"])
def test_the_file_reads_as_two_lists_with_a_reason_each(kind):
    loaded = reach._load()
    assert set(loaded) == {"actions", "blocks"} and loaded[kind]
    assert all((entry or {}).get("because") in reach.BECAUSE for entry in loaded[kind].values())
