"""Links between catalogue entries written as data: a catalogue file's
``hints.links`` (where an input comes from, what a result feeds) and a
playbook procedure's ``runs_on``. ``catalogue_files.problems`` checks a
file's links against the file itself, ``catalogue_files.enrich`` applies an
approved file's links beside the code's own and ``_both_ways`` makes every
link readable from both ends; ``catalogue._skill_entries`` shows a
procedure's ``runs_on`` as the skill's ``fed_by``. Every test builds its own
entries or files; the last ones read the shipped data."""
from __future__ import annotations

import asyncio
import copy
import json

import pytest

from app.agents.driver import catalogue, llm, loop
from app.agents.driver import catalogue_files as cf


def _formula(key, feeds=(), fed_by=(), inputs=("a", "b")):
    e = catalogue._entry("formula", key, inputs=[{"name": n} for n in inputs])
    e["feeds"], e["fed_by"] = list(feeds), list(fed_by)
    return e


def _doc(entry_id, links, approved=True, inputs=("a", "b")):
    return {"schema": "catalogue-file/1", "id": entry_id, "kind": "formula",
            "facts": {"inputs": [{"name": n} for n in inputs]},
            "hints": {"approved": approved, "purpose": "", "not_to_be_confused_with": [], "links": links}}


def _link(id_, role, how="A figure that comes from there.", input=None):
    d = {"id": id_, "role": role, "how": how}
    if input:
        d["input"] = input
    return d


@pytest.fixture
def facts_agree(monkeypatch):
    # enrich applies a file only when its facts are the code's; these files
    # are built here, so their facts are taken as the code's.
    monkeypatch.setattr(cf, "facts", lambda kind, entry: {"inputs": [{"name": i["name"]} for i in entry["inputs"]]})


# -- problems: what a file's links may say ------------------------------------

def _shipped_with_links(count=2):
    found = [d for _, d in sorted(cf.load().items()) if d["hints"].get("links")]
    assert len(found) >= count
    return [copy.deepcopy(d) for d in (found[0], found[-1])]


@pytest.mark.parametrize("which", [0, 1])
def test_a_shipped_file_with_links_has_no_problem(which):
    assert cf.problems(_shipped_with_links()[which]) == []


@pytest.mark.parametrize("which", [0, 1])
def test_a_link_to_the_file_itself_is_a_problem(which):
    doc = _shipped_with_links()[which]
    doc["hints"]["links"].append(_link(doc["id"], "feeds"))
    assert "hints/links: names the file itself" in cf.problems(doc)


@pytest.mark.parametrize("which", [0, 1])
def test_the_same_link_twice_is_a_problem(which):
    doc = _shipped_with_links()[which]
    doc["hints"]["links"].append(dict(doc["hints"]["links"][0]))
    assert any("twice" in p for p in cf.problems(doc))


@pytest.mark.parametrize("which", [0, -1])
def test_the_same_id_on_two_inputs_is_not_twice(which):
    taking_two = [d for _, d in sorted(cf.load().items()) if len(d["facts"]["inputs"]) >= 2]
    assert len(taking_two) >= 2
    doc = copy.deepcopy(taking_two[which])
    names = [i["name"] for i in doc["facts"]["inputs"]]
    doc["hints"]["links"] = [_link("tool:bill_rows_aggregate", "fed_by", input=names[0]),
                             _link("tool:bill_rows_aggregate", "fed_by", input=names[1])]
    assert cf.problems(doc) == []


@pytest.mark.parametrize("name", ["not_an_input", "zz"])
def test_a_link_naming_an_input_the_file_does_not_take_is_a_problem(name):
    doc = _shipped_with_links()[0]
    doc["hints"]["links"] = [_link("tool:bill_rows_aggregate", "fed_by", input=name)]
    assert cf.problems(doc) == [f"hints/links: names {name!r}, which is not one of this file's inputs"]


@pytest.mark.parametrize("which", [0, 1])
def test_an_input_on_a_feeds_link_is_a_problem(which):
    doc = _shipped_with_links()[which]
    name = doc["facts"]["inputs"][0]["name"] if doc["facts"]["inputs"] else "x"
    doc["hints"]["links"] = [_link("tool:bill_rows_aggregate", "feeds", input=name)]
    assert cf.problems(doc) == ["hints/links: 'tool:bill_rows_aggregate' names an input on a feeds link"]


@pytest.mark.parametrize("bad", [{"role": "uses"}, {"id": "project:anything"}, {"how": "short"}])
def test_the_schema_refuses_a_bad_link(bad):
    doc = _shipped_with_links()[0]
    doc["hints"]["links"] = [{**_link("tool:bill_rows_aggregate", "fed_by"), **bad}]
    assert any(p.startswith("hints/links/0") for p in cf.problems(doc))


# -- enrich: an approved file's links, from both ends -------------------------

@pytest.mark.parametrize("role,reverse", [("fed_by", "feeds"), ("feeds", "fed_by")])
def test_an_approved_link_is_applied_and_read_from_both_ends(facts_agree, role, reverse):
    entries = [_formula("x"), _formula("y"), _formula("z")]
    files = {"formula:x": _doc("formula:x", [_link("formula:z", role, input="a" if role == "fed_by" else None)])}
    by_id = {e["id"]: e for e in cf.enrich(entries, files)}
    assert by_id["formula:x"][role] == ["formula:z"]
    assert by_id["formula:z"][reverse] == ["formula:x"]
    assert by_id["formula:y"]["feeds"] == [] and by_id["formula:y"]["fed_by"] == []
    assert by_id["formula:x"]["links"] == files["formula:x"]["hints"]["links"]
    assert "links" not in by_id["formula:z"]


@pytest.mark.parametrize("approved", [False, None])
def test_an_unapproved_or_absent_file_adds_no_link(facts_agree, approved):
    entries = [_formula("x"), _formula("z")]
    files = {} if approved is None else {"formula:x": _doc("formula:x", [_link("formula:z", "feeds")], approved=False)}
    out = cf.enrich(entries, files)
    assert [(e["feeds"], e["fed_by"]) for e in out] == [([], []), ([], [])]
    assert all("links" not in e for e in out)


@pytest.mark.parametrize("missing", ["formula:gone", "knowledge:never.written"])
def test_a_link_to_an_id_that_is_no_entry_is_not_applied(facts_agree, missing):
    entries = [_formula("x"), _formula("z")]
    files = {"formula:x": _doc("formula:x", [_link(missing, "fed_by"), _link("formula:z", "feeds")])}
    x = {e["id"]: e for e in cf.enrich(entries, files)}["formula:x"]
    assert x["fed_by"] == [] and x["feeds"] == ["formula:z"]
    assert [link["id"] for link in x["links"]] == ["formula:z"]


@pytest.mark.parametrize("code_link", ["formula:a", "formula:b"])
def test_the_codes_own_links_are_kept_and_not_repeated(facts_agree, code_link):
    entries = [_formula("x", feeds=[code_link]), _formula("a", fed_by=["formula:x"] if code_link == "formula:a" else []),
               _formula("b", fed_by=["formula:x"] if code_link == "formula:b" else []), _formula("z")]
    files = {"formula:x": _doc("formula:x", [_link(code_link, "feeds"), _link("formula:z", "feeds")])}
    by_id = {e["id"]: e for e in cf.enrich(entries, files)}
    assert by_id["formula:x"]["feeds"] == sorted([code_link, "formula:z"])
    assert by_id[code_link]["fed_by"] == ["formula:x"]


@pytest.mark.parametrize("role,reverse", [("feeds", "fed_by"), ("fed_by", "feeds")])
def test_both_ways_writes_the_reverse_of_each_link_and_sorts(role, reverse):
    entries = [_formula("m"), _formula("k"), _formula("b"), _formula("a")]
    by_id = {e["id"]: e for e in entries}
    by_id["formula:m"][role] = ["formula:k", "formula:b"]
    cf._both_ways(entries)
    assert by_id["formula:m"][role] == ["formula:b", "formula:k"]
    assert by_id["formula:k"][reverse] == ["formula:m"] and by_id["formula:b"][reverse] == ["formula:m"]
    assert by_id["formula:k"][role] == [] and by_id["formula:a"]["feeds"] == by_id["formula:a"]["fed_by"] == []


@pytest.mark.parametrize("role", ["feeds", "fed_by"])
def test_both_ways_writes_a_link_already_read_both_ways_once(role):
    reverse = "fed_by" if role == "feeds" else "feeds"
    entries = [_formula("m"), _formula("k")]
    entries[0][role], entries[1][reverse] = ["formula:k"], ["formula:m"]
    cf._both_ways(entries)
    assert entries[0][role] == ["formula:k"] and entries[1][reverse] == ["formula:m"]


@pytest.mark.parametrize("unknown", ["formula:elsewhere", "tool:not_in_this_list"])
def test_both_ways_leaves_an_id_outside_the_list_alone(unknown):
    entries = [_formula("m", feeds=[unknown, "formula:k"]), _formula("k")]
    cf._both_ways(entries)
    assert entries[0]["feeds"] == sorted([unknown, "formula:k"]) and entries[1]["fed_by"] == ["formula:m"]


# -- a playbook procedure's runs_on --------------------------------------------

def _hat_with(procs):
    from app.agents import catalog

    hat = next(h for h in catalog.list_hats() if h.playbook and h.playbook.procedures)
    hat = hat.model_copy(deep=True)
    hat.playbook.procedures = [hat.playbook.procedures[0].model_copy(update=p) for p in procs]
    return hat


@pytest.mark.parametrize("runs_on", [["formula:b", "formula:a"], ["document_type:x", "tool:y", "formula:a", "tool:y"]])
def test_a_procedures_runs_on_is_the_skills_fed_by(monkeypatch, runs_on):
    from app.agents import catalog

    hat = _hat_with([{"id": "p1", "runs_on": runs_on}, {"id": "p2"}])
    monkeypatch.setattr(catalog, "list_hats", lambda: [hat])
    first, second = catalogue._skill_entries()
    assert first["fed_by"] == sorted(set(runs_on))
    assert second["fed_by"] == []


@pytest.mark.parametrize("words", ["Invented: a bill row of 400 m3 at 50 per m3 is 20000.",
                                   "Invented: 10 days of float on a 3-day delay leave 7 days."])
def test_a_procedures_example_is_shown_on_its_skill_as_invented_and_not_run(monkeypatch, words):
    from app.agents import catalog

    hat = _hat_with([{"id": "p1", "example": "  " + words + " "}, {"id": "p2", "example": "   "}])
    monkeypatch.setattr(catalog, "list_hats", lambda: [hat])
    first, second = catalogue._skill_entries()
    assert first["examples"] == [{"invented": True, "run": False, "chain": words}]
    assert second["examples"] == []


# -- the shipped data -----------------------------------------------------------

@pytest.mark.parametrize("source", ["files", "playbooks"])
def test_every_shipped_link_and_runs_on_names_an_entry(source):
    from app.agents import catalog

    known = {e["id"] for e in catalogue.registry_entries()}
    if source == "files":
        named = [(d["id"], link["id"]) for d in cf.load().values() for link in d["hints"].get("links") or []]
    else:
        named = [(f"skill:{h.discipline.value}.{p.id}", i) for h in catalog.list_hats() if h.playbook
                 for p in h.playbook.procedures or [] for i in p.runs_on]
    assert len(named) >= 2
    assert [pair for pair in named if pair[1] not in known] == []


def test_every_linked_entry_still_fits_one_lookup():
    sizes = [len(json.dumps(e, default=str)) for e in catalogue.entries() if e["feeds"] or e["fed_by"]]
    assert len(sizes) >= 2 and max(sizes) <= catalogue.LOOKUP_CHARS


# -- the public path: a lookup through the driver loop ---------------------------

def _agent():
    from app.agents.runtime import Agent

    return Agent(name="links-probe", description="probe", system_prompt="", allowed_blocks=[])


def _looked_up(monkeypatch, ids):
    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        reply = await llm.call(agent, messages, offered, model=model)
        if reply.get("status") == "success" and reply["message"].get("content"):
            yield "content", reply["message"]["content"]
        yield "done", reply

    seen = []
    replies = [{"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
        "name": catalogue.LOOKUP, "arguments": json.dumps({"ids": ids})}}]}, {"content": "Read it."}]

    async def fake_call(agent, messages, offered, model="", timeout=120.0):
        seen.append([dict(m) for m in messages])
        return {"status": "success", "message": replies.pop(0)}

    monkeypatch.setattr(llm, "stream", fake_stream)
    monkeypatch.setattr(llm, "call", fake_call)

    async def go():
        return [e async for e in loop.stream(_agent(), user_message="Where does this figure come from?")]
    asyncio.run(go())
    return {e["id"]: e for e in json.loads(seen[1][-1]["content"])["entries"]}


@pytest.mark.parametrize("pick", [(0, 1), (-1, -2)])
def test_a_looked_up_entry_hands_the_model_its_written_links(monkeypatch, pick):
    linked = sorted(d["id"] for d in cf.load().values() if d["hints"]["approved"] and d["hints"].get("links"))
    assert len(linked) >= 4
    ids = [linked[i] for i in pick]
    got = _looked_up(monkeypatch, ids)
    for i in ids:
        written = cf.load()[i]["hints"]["links"]
        assert got[i]["links"] == written
        for link in written:
            assert link["id"] in got[i][link["role"]]


# -- what a pack line about a skill is written against ---------------------------

@pytest.mark.parametrize("runs_on", [[], ["formula:a", "document_type:b"]])
def test_the_procedure_behind_a_skill_leaves_runs_on_to_the_entrys_fed_by(monkeypatch, runs_on):
    from app.agents import catalog
    from app.agents.driver import kernel_packs

    hat = _hat_with([{"id": "p1", "runs_on": runs_on, "title": "First"}, {"id": "p2", "title": "Second"}])
    monkeypatch.setattr(catalog, "list_hats", lambda: [hat])
    for entry, title in zip(catalogue._skill_entries(), ("First", "Second")):
        behind = kernel_packs.procedure_behind(entry)
        assert "runs_on" not in behind
        assert behind["title"] == title and behind["steps"] == list(hat.playbook.procedures[0].steps)
    assert kernel_packs.code_facts(catalogue._skill_entries()[0])["catalogue"]["fed_by"] == sorted(set(runs_on))
