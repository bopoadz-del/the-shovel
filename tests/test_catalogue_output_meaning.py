"""``hints.output_meaning``: hand-written words for what each output figure is.

The checker (``catalogue_files.problems`` / ``load``) refuses a name that is
not one of the file's own ``facts.outputs`` and blank words; an approved
file's words reach the call card (``catalogue_lookup``) on the output of
that name; and every meaning a shipped file holds names an output its
formula returns when it is run, on two inputs.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil

import pytest

from app.agents.driver import catalogue_files as cf


@pytest.fixture(scope="module")
def shipped():
    return cf.load()


@pytest.fixture(scope="module")
def capabilities():
    return cf.capabilities()


@pytest.fixture()
def copy_dir(tmp_path):
    root = tmp_path / "catalogue"
    shutil.copytree(cf.files_dir(), root)
    return str(root)


def _formulas_with_outputs(shipped, count):
    """Formula files with at least two outputs, in id order."""
    return [shipped[i] for i in sorted(shipped)
            if shipped[i]["kind"] == "formula" and len(shipped[i]["facts"]["outputs"]) >= 2][:count]


def _copy(doc):
    return json.loads(json.dumps(doc))


def _rewrite(root, doc):
    with open(os.path.join(root, cf.path_of(doc["kind"], doc["id"])), "w", encoding="utf-8") as f:
        json.dump(doc, f)


# -- the checker ----------------------------------------------------------------------

@pytest.mark.parametrize("index", [0, 1])
def test_problems_takes_words_for_the_files_own_outputs_only(shipped, index):
    doc = _copy(_formulas_with_outputs(shipped, 2)[index])
    first, second = [o["name"] for o in doc["facts"]["outputs"][:2]]
    doc["hints"]["output_meaning"] = {first: "the first figure", second: "the second figure"}
    assert cf.problems(doc) == []
    # No meaning at all, or an empty one, is not a fault: the words are optional.
    doc["hints"]["output_meaning"] = {}
    assert cf.problems(doc) == []
    del doc["hints"]["output_meaning"]
    assert cf.problems(doc) == []
    # A name that is not one of this file's outputs is refused, by name.
    stranger = first + "_elsewhere"
    doc["hints"]["output_meaning"] = {first: "the first figure", stranger: "a figure it does not have"}
    assert cf.problems(doc) == [
        f"hints/output_meaning: names {stranger!r}, which is not one of this file's outputs"]
    # An input of the formula is not an output.
    an_input = doc["facts"]["inputs"][0]["name"]
    if an_input not in {o["name"] for o in doc["facts"]["outputs"]}:
        doc["hints"]["output_meaning"] = {an_input: "the figure handed in"}
        assert cf.problems(doc)[0].startswith(f"hints/output_meaning: names {an_input!r}")
    # Blank words are refused; an empty string by the schema, spaces by the check.
    doc["hints"]["output_meaning"] = {second: "   "}
    assert cf.problems(doc) == [f"hints/output_meaning: the words for {second!r} are blank"]
    doc["hints"]["output_meaning"] = {second: ""}
    assert cf.problems(doc)[0].startswith("hints/output_meaning/" + second)


@pytest.mark.parametrize("bad", [7, ["words"], None])
def test_problems_refuses_words_that_are_not_text(shipped, bad):
    doc = _copy(_formulas_with_outputs(shipped, 1)[0])
    name = doc["facts"]["outputs"][0]["name"]
    doc["hints"]["output_meaning"] = {name: bad}
    assert cf.problems(doc)[0].startswith("hints/output_meaning/" + name)
    doc["hints"]["output_meaning"] = [name]
    assert cf.problems(doc)[0].startswith("hints/output_meaning")


@pytest.mark.parametrize("index", [0, 1])
def test_load_refuses_a_file_whose_meaning_names_no_output(shipped, copy_dir, index):
    doc = _copy(_formulas_with_outputs(shipped, 2)[index])
    name = doc["facts"]["outputs"][0]["name"]
    doc["hints"]["output_meaning"] = {name: "the figure", "not_an_output_" + str(index): "nothing"}
    _rewrite(copy_dir, doc)
    with pytest.raises(cf.CatalogueFileError) as err:
        cf.load(copy_dir)
    assert f"{cf.path_of('formula', doc['id'])}: hints/output_meaning: names 'not_an_output_{index}'" in str(err.value)
    doc["hints"]["output_meaning"] = {name: "the figure"}
    _rewrite(copy_dir, doc)
    assert cf.load(copy_dir)[doc["id"]]["hints"]["output_meaning"] == {name: "the figure"}


# -- the call card --------------------------------------------------------------------

@pytest.mark.parametrize("index", [0, 1])
def test_enrich_puts_approved_words_beside_the_named_output_only(shipped, capabilities, index):
    held = {e["id"]: e for _k, e in capabilities}
    doc = _copy(_formulas_with_outputs(shipped, 2)[index])
    names = [o["name"] for o in held[doc["id"]]["outputs"]]
    named, unnamed = names[0], names[1:]
    doc["hints"].update(approved=True, output_meaning={named: f"what {named} is ({index})"})
    files = {doc["id"]: doc}
    plain = [held[doc["id"]]]
    out = cf.enrich(plain, files)[0]["outputs"]
    assert {o["name"]: o.get("meaning") for o in out} == {named: f"what {named} is ({index})",
                                                           **{n: None for n in unnamed}}
    # Units and every other field of each output are as the code gave them.
    assert [{k: v for k, v in o.items() if k != "meaning"} for o in out] == plain[0]["outputs"]
    assert all("meaning" not in o for o in plain[0]["outputs"])
    # Not approved: no words. Approved over facts that moved on: no words.
    doc["hints"]["approved"] = False
    assert all("meaning" not in o for o in cf.enrich(plain, files)[0]["outputs"])
    doc["hints"]["approved"] = True
    doc["facts"]["described_as"] = "what the code said once"
    assert all("meaning" not in o for o in cf.enrich(plain, files)[0]["outputs"])


@pytest.mark.parametrize("index", [0, 1])
def test_catalogue_lookup_shows_the_approved_words_on_its_output(shipped, copy_dir, monkeypatch, index):
    from app.agents.driver import catalogue
    monkeypatch.setattr(cf, "files_dir", lambda: copy_dir)
    shown, hidden = _copy(_formulas_with_outputs(shipped, 4)[index]), _copy(_formulas_with_outputs(shipped, 4)[index + 2])
    for doc, approved in ((shown, True), (hidden, False)):
        name = doc["facts"]["outputs"][-1]["name"]
        doc["hints"].update(approved=approved, output_meaning={name: f"the words for {name}"})
        _rewrite(copy_dir, doc)
    got = {e["id"]: e for e in catalogue.lookup([shown["id"], hidden["id"]])["entries"]}
    name = shown["facts"]["outputs"][-1]["name"]
    assert [o.get("meaning") for o in got[shown["id"]]["outputs"]] == [
        f"the words for {name}" if o["name"] == name else None for o in got[shown["id"]]["outputs"]]
    assert all("meaning" not in o for o in got[hidden["id"]]["outputs"])


# -- every shipped meaning names an output the formula returns ------------------------

def _smoke_inputs():
    path = os.path.join(os.path.dirname(__file__), "test_construction_formulas.py")
    spec = importlib.util.spec_from_file_location("_construction_formula_smoke", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._SMOKE_INPUTS


def _scaled(inputs):
    return {k: (v * 1.1 if isinstance(v, float) else v + 1 if isinstance(v, int) and not isinstance(v, bool) else v)
            for k, v in inputs.items()}


@pytest.mark.parametrize("scale", [False, True])
def test_every_shipped_meaning_names_an_output_its_formula_returns(shipped, scale):
    """Run on the smoke input, and on it with every number scaled up."""
    from app.lib import formula_registry as fr
    smoke = _smoke_inputs()
    with_words = {i: d for i, d in shipped.items() if d["hints"].get("output_meaning")}
    assert with_words, "no shipped file holds output meanings: nothing to check"
    missing, ran = [], 0
    for entry_id, doc in sorted(with_words.items()):
        name = entry_id.partition(":")[2]
        assert doc["kind"] == "formula" and name in smoke, f"{entry_id}: no input to run it on"
        inputs = _scaled(smoke[name]) if scale else smoke[name]
        result = fr.get(name).fn(**inputs)
        if not isinstance(result, dict) or result.get("error") or result.get("status") == "out_of_range":
            continue
        ran += 1
        missing += [f"{entry_id}: {k}" for k in doc["hints"]["output_meaning"] if k not in result]
    assert ran == len(with_words), "a formula with output meanings refused its input: not checked"
    assert missing == []
