"""Everything the platform holds is within the model's reach, or says why not
(config/not_offered.yaml, read by ``app.agents.driver.reach``).

The checks hold no list of names: what is held and what is offered are the
platform's own answers, and the file is the only place a name is written.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.agents.core import tool_registry
from app.agents.driver import catalogue, reach, routes
from app.core.universal_base import UniversalContainer
from tests.conftest import requires_construction_kit


@requires_construction_kit
@pytest.mark.parametrize("kind", ["actions", "blocks"])
def test_everything_held_is_offered_or_named(kind):
    assert reach.out_of_reach()[kind] == []


@requires_construction_kit
@pytest.mark.parametrize("kind", ["actions", "blocks"])
def test_every_name_the_file_gives_is_held(kind):
    assert reach.unknown()[kind] == []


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


def _world(monkeypatch, entries, absent=None):
    monkeypatch.setattr(reach, "held", lambda: HELD)
    monkeypatch.setattr(reach, "offered", lambda: DOORS)
    monkeypatch.setattr(reach, "_declared_doors", lambda: absent or {"tools": set(), "workflows": set()})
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
    ({"actions": {"hidden": {"because": "same_as", "action": "twin"}}}, "not offered or read by one"),
    ({"blocks": {"engine": {"because": "same_as", "block": "spare"}}}, "not offered or read by one"),
    ({"actions": {"hidden": {"because": "same_as", "action": "twin"}, "twin": {"because": "plumbing"}}},
     "not offered or read by one"),
    ({"blocks": {"engine": {"because": "same_as", "block": "spare"},
                 "spare": {"because": "same_as", "block": "reader"}}}, "not offered or read by one"),
    ({"blocks": {"engine": {"because": "switched_off", "switch": "NO_SUCH_FEATURE_ENABLED"}}},
     "no registered feature's"),
    ({"actions": {"hidden": {"because": "switched_off"}}}, "no registered feature's"),
    ({"actions": {"hidden": {"because": "model_does_it"}}}, "says why the model does it"),
    ({"blocks": {"engine": {"because": "model_does_it", "said": ""}}}, "says why the model does it"),
    ({"blocks": {"engine": {"because": "same_as", "tool": "no_such_tool"}}}, "which is not offered"),
    ({"actions": {"hidden": {"because": "same_as", "workflow": "read_tool"}}}, "which is not offered"),
])
def test_the_file_is_refused_when_it_says_what_is_not_so(monkeypatch, entries, says):
    _world(monkeypatch, entries)
    with pytest.raises(reach.ReachError, match=says):
        reach.not_offered()


@pytest.mark.parametrize("tool, at, on, says", [
    ("no_such_tool", "nowhere", False, None),
    ("no_such_tool", "nowhere", True, "which is not offered"),
    ("read_tool", "nowhere", True, "no line that names it"),
])
def test_a_switched_off_entry_answers_for_its_tool_once_the_switch_is_on(monkeypatch, tool, at, on, says):
    from app.core import features

    feature = features.Feature("reach_test_feature", "REACH_TEST_FEATURE_ENABLED")
    monkeypatch.setitem(features._FEATURES, feature.name, feature)
    monkeypatch.setenv(feature.switch, "true" if on else "false")
    _world(monkeypatch, {"blocks": {"engine": {"because": "switched_off", "switch": feature.switch,
                                               "tool": tool, "at": at}}}, absent={"tools": {tool} - {"read_tool"}, "workflows": set()})
    if says is None:
        assert "engine" in reach.not_offered()["blocks"]
    else:
        with pytest.raises(reach.ReachError, match=says):
            reach.not_offered()


@pytest.mark.parametrize("module, switch", [
    ("app.core.projects", "SOURCE_READS_ENABLED"),
    ("app.core.earlier_chats", "EARLIER_CHATS_ENABLED"),
])
def test_a_block_switched_off_by_a_registered_feature_is_named(monkeypatch, module, switch):
    import importlib

    importlib.import_module(module)
    _world(monkeypatch, {"blocks": {"engine": {"because": "switched_off", "switch": switch},
                                    "spare": {"because": "model_does_it", "said": "the model reads it"}}})
    assert reach.not_offered()["blocks"]["engine"]["switch"] == switch
    assert reach.out_of_reach() == {"actions": ["hidden", "twin"], "blocks": []}


@pytest.mark.parametrize("entries, out", [
    ({"actions": {"hidden": {"because": "same_as", "action": "shown"}, "twin": {"because": "plumbing"}}},
     {"actions": [], "blocks": ["engine", "spare"]}),
    ({"actions": {"hidden": {"because": "read_by", "tool": "read_tool"}},
      "blocks": {"engine": {"because": "same_as", "block": "reader"},
                 "spare": {"because": "owner_dropped", "said": "27 Dec"}}},
     {"actions": ["twin"], "blocks": []}),
    # the same as one an offered door reads for
    ({"actions": {"twin": {"because": "read_by", "tool": "read_tool"},
                  "hidden": {"because": "same_as", "action": "twin"}}},
     {"actions": [], "blocks": ["engine", "spare"]}),
    ({"actions": {"twin": {"because": "read_by", "workflow": "shown"},
                  "hidden": {"because": "same_as", "action": "twin"}},
      "blocks": {"engine": {"because": "plumbing"}, "spare": {"because": "infrastructure"}}},
     {"actions": [], "blocks": []}),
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


# What is held and offered, on containers, blocks and tools written here.

class _Mixin:
    def mixed_in(self):
        return "mixed"

    def _helper(self):
        return "private"


class _Box(_Mixin, UniversalContainer):
    __module__ = "pkg.box"

    async def process(self, input_data, params=None):
        return {}

    async def route(self, action, input_data, params):
        return {}

    def own_one(self):
        return "own"

    def get_actions(self):
        return {"shown": self.own_one, "chat": self.mixed_in}


class _Bare(UniversalContainer):
    __module__ = "pkg.bare"

    async def process(self, input_data, params=None):
        return {}

    async def route(self, action, input_data, params):
        return {}

    def _only_private(self):
        return None


@pytest.mark.parametrize("cls, own", [
    (_Box, ["get_actions", "mixed_in", "own_one"]),
    (_Bare, []),
])
def test_a_containers_actions_are_the_public_methods_its_own_classes_define(cls, own):
    assert sorted(reach._own_actions(cls())) == own


@pytest.mark.parametrize("registry, made", [
    ({"box": _Box, "plain": type("Plain", (), {}), "maker": len}, ["box"]),
    ({"zeta": _Box, "alpha": _Bare}, ["alpha", "zeta"]),
])
def test_the_containers_are_the_loaded_blocks_that_are_containers(monkeypatch, registry, made):
    import app.blocks
    import app.dependencies

    monkeypatch.setattr(app.blocks, "BLOCK_REGISTRY", registry)
    monkeypatch.setattr(app.dependencies, "get_block_instance", lambda name: f"made {name}")
    assert reach._containers() == [f"made {name}" for name in made]


_READER = type("Reader", (), {"__module__": "pkg.reader"})
_SPARE = type("Spare", (), {"__module__": "pkg.spare"})


@pytest.mark.parametrize("doors, actions, blocks", [
    ({"tools": {"read_tool"}, "workflows": {"shown"}},
     {"get_actions": False, "mixed_in": False, "own_one": True},
     {"box": True, "reader": True, "spare": False}),
    ({"tools": {"mixed_in"}, "workflows": set()},
     {"get_actions": False, "mixed_in": True, "own_one": False},
     {"box": True, "reader": False, "spare": False}),
    ({"tools": {"other_tool"}, "workflows": set()},
     {"get_actions": False, "mixed_in": False, "own_one": False},
     {"box": False, "reader": False, "spare": False}),
])
def test_held_says_what_is_offered_by_the_doors_open(monkeypatch, doors, actions, blocks):
    import app.blocks

    handlers = {"read_tool": "pkg.reader", "other_tool": "pkg.other", "mixed_in": "pkg.mixed"}
    monkeypatch.setattr(reach, "_containers", lambda: [_Box()])
    monkeypatch.setattr(reach, "offered", lambda: doors)
    monkeypatch.setattr(app.blocks, "BLOCK_REGISTRY", {"box": _Box, "reader": _READER, "spare": _SPARE})
    monkeypatch.setattr(tool_registry, "get", lambda name: SimpleNamespace(
        handler=SimpleNamespace(__module__=handlers[name])) if name in handlers else None)
    assert reach.held() == {"actions": actions, "blocks": blocks}


@pytest.mark.parametrize("off, tools, workflows", [
    (set(), {"t1", "t2"}, {"w1", "w2", "both"}),
    ({"workflow:w2", "tool:t2", "workflow:both"}, {"t1", "both"}, {"w1"}),
])
def test_offered_is_the_tools_and_workflows_less_what_is_switched_off(monkeypatch, off, tools, workflows):
    monkeypatch.setattr(catalogue, "switched_off", lambda: off)
    monkeypatch.setattr(routes, "catalogue", lambda: ["w1", "w2", "both"])
    monkeypatch.setattr(tool_registry, "driver_tools", lambda: ["t1", "t2", "both"])
    assert reach.offered() == {"tools": tools, "workflows": workflows}


@pytest.mark.parametrize("entries, out", [
    ({"blocks": {"engine": {"because": "same_as", "tool": "read_tool"}}},
     {"actions": ["hidden", "twin"], "blocks": ["spare"]}),
    ({"actions": {"hidden": {"because": "same_as", "workflow": "shown"},
                  "twin": {"because": "same_as", "tool": "read_tool"}}},
     {"actions": [], "blocks": ["engine", "spare"]}),
])
def test_the_same_work_as_an_offered_tool_or_workflow_is_named(monkeypatch, entries, out):
    _world(monkeypatch, entries)
    assert reach.out_of_reach() == out


@pytest.mark.parametrize("entries, absent", [
    ({"blocks": {"engine": {"because": "read_by", "tool": "kit_tool", "at": "nowhere"}}},
     {"tools": {"kit_tool"}, "workflows": set()}),
    ({"blocks": {"engine": {"because": "same_as", "workflow": "kit_flow"}}},
     {"tools": set(), "workflows": {"kit_flow"}}),
])
def test_an_entry_whose_door_this_profile_does_not_load_does_not_hold_here(monkeypatch, entries, absent):
    _world(monkeypatch, entries, absent)
    assert reach.not_offered()["blocks"] == {}
    assert "engine" in reach.out_of_reach()["blocks"]


@pytest.mark.parametrize("off, cards, listed, absent", [
    (["kit_tool"], {"flow_a": {}, "flow_b": {}}, ["flow_a"], {"tools": {"kit_tool"}, "workflows": {"flow_b"}}),
    ([], {"flow_a": {}}, ["flow_a"], {"tools": set(), "workflows": set()}),
])
def test_the_declared_doors_not_loaded_are_the_registrys_and_the_cards_own(monkeypatch, off, cards, listed, absent):
    monkeypatch.setattr(tool_registry, "unavailable", lambda: off)
    monkeypatch.setattr(routes, "cards", lambda: cards)
    monkeypatch.setattr(routes, "catalogue", lambda: listed)
    assert reach._declared_doors() == absent


@pytest.mark.parametrize("place, block, names", [
    ("reads_it", "engine", True), ("reads_it", "other", False), ("BLOCK", "engine", True),
    ("says_it_only", "engine", False), ("missing", "engine", False), ("", "engine", False),
])
@pytest.mark.parametrize("lines_added_above", [0, 7])
def test_a_place_named_by_its_function_holds_when_the_file_moves(
        monkeypatch, tmp_path, place, block, names, lines_added_above):
    (tmp_path / "part.py").write_text("\n" * lines_added_above + (
        'BLOCK = "engine"\n\n\ndef reads_it(self):\n    return self.get("engine")\n\n\n'
        'def says_it_only():\n    # engine\n    return None\n'), encoding="utf-8")
    monkeypatch.setattr(reach, "_ROOT", tmp_path)
    assert reach._names_the_block(f"part.py:{place}", block) is names


@requires_construction_kit
@pytest.mark.parametrize("value, on", [(None, False), ("false", False), ("true", True)])
def test_progress_by_photo_is_named_while_off_and_offered_while_on(monkeypatch, value, on):
    monkeypatch.delenv("PHOTO_PROGRESS_ENABLED", raising=False)
    if value is not None:
        monkeypatch.setenv("PHOTO_PROGRESS_ENABLED", value)
    assert ("track_progress" in reach.offered()["workflows"]) is on
    assert ("track_progress" in reach.not_offered()["actions"]) is not on
    assert reach.out_of_reach()["actions"] == []
