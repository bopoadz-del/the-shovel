"""The teaching a turn carries is built once per state of its sources, not
on every turn: the same state gives the stored text, a new state, a new
loader or a build that failed builds again. Each test builds its own
stand-in teaching and its own stand-in state."""
from __future__ import annotations

import pytest

from app.agents.driver import catalogue, catalogue_files, context, kernel_packs

DOORS = [("packs", kernel_packs, "pack_teaching"), ("files", catalogue_files, "file_teaching")]


@pytest.fixture
def state(monkeypatch):
    """A stand-in catalogue state the test moves by hand."""
    now = {"key": ("state", 1)}
    monkeypatch.setattr(catalogue, "_state_key", lambda: now["key"])
    monkeypatch.setattr(context, "_TEACHING", {})
    return now


def _counting(monkeypatch, module, texts):
    """``module.teaching_block`` as a stand-in giving ``texts`` in turn; the
    list of calls made."""
    calls: list = []

    def build():
        calls.append(1)
        return texts[len(calls) - 1]

    monkeypatch.setattr(module, "teaching_block", build)
    return calls


@pytest.mark.parametrize("which,module,door", DOORS)
@pytest.mark.parametrize("texts", [["teaching one", "teaching two"], ["alpha line", "beta line"]])
def test_the_same_state_builds_once(monkeypatch, state, which, module, door, texts):
    calls = _counting(monkeypatch, module, texts)
    got = [getattr(context, door)() for _ in range(4)]
    assert got == [texts[0]] * 4
    assert len(calls) == 1


@pytest.mark.parametrize("which,module,door", DOORS)
@pytest.mark.parametrize("texts", [["teaching one", "teaching two"], ["alpha line", "beta line"]])
def test_a_new_state_builds_again(monkeypatch, state, which, module, door, texts):
    calls = _counting(monkeypatch, module, texts)
    assert getattr(context, door)() == texts[0]
    state["key"] = ("state", 2)
    assert getattr(context, door)() == texts[1]
    assert getattr(context, door)() == texts[1]
    assert len(calls) == 2
    # Only the newest state is kept for each door.
    assert [k for k in context._TEACHING if k[0] == which] == [(which, module.load, ("state", 2))]


@pytest.mark.parametrize("which,module,door", DOORS)
def test_a_new_loader_builds_again(monkeypatch, state, which, module, door):
    calls = _counting(monkeypatch, module, ["from the shipped loader", "from another loader"])
    assert getattr(context, door)() == "from the shipped loader"
    monkeypatch.setattr(module, "load", lambda root=None: {})
    assert getattr(context, door)() == "from another loader"
    assert len(calls) == 2


@pytest.mark.parametrize("which,module,door,fault", [
    ("packs", kernel_packs, "pack_teaching", kernel_packs.KernelPackError("bad pack")),
    ("files", catalogue_files, "file_teaching", catalogue_files.CatalogueFileError("bad file")),
])
def test_a_failed_build_is_not_stored(monkeypatch, state, which, module, door, fault):
    calls: list = []

    def build():
        calls.append(1)
        if len(calls) == 1:
            raise fault
        return "built after the fault"

    monkeypatch.setattr(module, "teaching_block", build)
    assert getattr(context, door)() == ""
    assert which not in [k[0] for k in context._TEACHING]
    assert getattr(context, door)() == "built after the fault"
    assert len(calls) == 2


@pytest.mark.parametrize("packs,files", [
    (["pack text", "pack text again"], ["file text", "file text again"]),
    (["kernel one", "kernel two"], ["catalogue one", "catalogue two"]),
])
def test_the_two_doors_keep_their_own_text(monkeypatch, state, packs, files):
    _counting(monkeypatch, kernel_packs, packs)
    _counting(monkeypatch, catalogue_files, files)
    assert context.pack_teaching() == packs[0]
    assert context.file_teaching() == files[0]
    # A rebuild of one door after a state change keeps neither door's old key.
    state["key"] = ("state", 9)
    assert context.pack_teaching() == packs[1]
    assert context.file_teaching() == files[1]
    assert sorted(k[0] for k in context._TEACHING) == ["files", "packs"]


@pytest.mark.parametrize("which,module,door", DOORS)
def test_the_shipped_teaching_is_the_same_text_stored_or_built(monkeypatch, which, module, door):
    """The stored text is the text a fresh build of the shipped files gives,
    for each door."""
    monkeypatch.setattr(context, "_TEACHING", {})
    stored = getattr(context, door)()
    again = getattr(context, door)()
    fresh = module.teaching_block()
    assert stored == again == fresh
    assert stored
    assert [k[0] for k in context._TEACHING] == [which]


@pytest.mark.parametrize("which,module,door", DOORS)
def test_a_state_that_comes_back_is_built_again_not_served_from_long_ago(monkeypatch, state, which, module,
                                                                          door):
    """Do, undo, do again: state 1, then 2, then 1 again builds three times,
    since only the newest state is kept."""
    calls = _counting(monkeypatch, module, ["first build", "second build", "third build"])
    got = []
    for key in (("state", 1), ("state", 2), ("state", 1)):
        state["key"] = key
        got.append(getattr(context, door)())
    assert got == ["first build", "second build", "third build"]
    assert len(calls) == 3
