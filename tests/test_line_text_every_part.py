"""A pack line reaches the model with every word field it holds: each field
the pack schema declares for a line, in the schema's order, under the label
the schema annotates it with (``x-label``); only the fields named in
``NOT_SENT`` stay out. An approved line also fills a catalogue entry's
``when_not`` with its own "not for" words first, then its neighbours. Every
test builds its own invented line; two inputs per decision."""
from __future__ import annotations

import json
import os

import pytest

from app.agents.driver import catalogue_files, kernel_packs as kp


def _schema_props():
    with open(os.path.join(kp.packs_dir(), kp.SCHEMA_FILE), encoding="utf-8") as f:
        return json.load(f)["definitions"]["line"]["properties"]


def _line(tag, **extra):
    line = {"id": f"formula:invented_{tag}", "fingerprint": "0" * 64, "approved": True,
            "purpose": f"invented purpose {tag}",
            "not_to_be_confused_with": [{"id": f"formula:other_{tag}", "difference": f"invented difference {tag}"}]}
    line.update(extra)
    return line


def _full(tag):
    return _line(tag, stage=50,
                 when_not=f"invented not-for {tag}",
                 fed_by=[{"id": f"formula:up_{tag}", "what": f"invented feed {tag}"}],
                 feeds=[{"id": f"formula:down_{tag}", "what": f"invented output use {tag}"}],
                 informs=[f"knowledge:inf_{tag}"],
                 question_kinds=[f"invented question {tag}"],
                 steps=[f"invented step one {tag}", f"invented step two {tag}"],
                 done_when=f"invented done {tag}",
                 refusals=[f"invented refusal {tag}"],
                 example={"given": f"invented given {tag}", "result": f"invented result {tag}"},
                 # P9 (12 Dec policy): every line says how it was verified.
                 verified_by="read" if tag in ("b", "e") else "run")


# -- the schema is the one list of what is sent ------------------------------------

@pytest.mark.parametrize("name", list(_schema_props()))
def test_every_shipped_line_field_is_labelled_or_named_not_sent(name):
    # One case per shipped field: each is labelled XOR listed as not sent.
    assert ("x-label" in _schema_props()[name]) != (name in kp.NOT_SENT)


@pytest.mark.parametrize("name", kp.NOT_SENT)
def test_every_not_sent_name_is_a_shipped_field(name):
    assert name in _schema_props()


@pytest.mark.parametrize("added", ["invented_field_a", "invented_field_b"])
def test_line_fields_follow_the_schema_as_declared(monkeypatch, added):
    schema = kp._line_schema()[0]
    props = dict(_schema_props())
    props[added] = {"x-label": f"label of {added}", "$ref": "#/definitions/text"}
    monkeypatch.setattr(kp, "_line_schema", lambda: (schema, props))
    fields = kp.line_fields()
    assert [name for name, _, _ in fields] == [n for n in props if n not in kp.NOT_SENT]
    assert fields[-1][:2] == (added, f"label of {added}") and fields[-1][2]["type"] == "string"
    assert f"  label of {added}: words {added}" in kp.line_text(dict(_line(added), **{added: f"words {added}"}))


def test_a_field_with_no_label_is_refused(monkeypatch):
    props = _schema_props()
    bare = {k: {kk: vv for kk, vv in v.items() if kk != "x-label"} if k == "done_when" else v
            for k, v in props.items()}
    schema = kp._line_schema()[0]
    monkeypatch.setattr(kp, "_line_schema", lambda: (schema, bare))
    with pytest.raises(kp.KernelPackError, match="done_when"):
        kp.line_fields()


# -- what a line reads as --------------------------------------------------------

def _leaves(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _leaves(v)
    elif isinstance(value, list):
        for v in value:
            yield from _leaves(v)


@pytest.mark.parametrize("tag", ["a", "b"])
def test_every_word_reaches_the_text_in_schema_order(tag):
    line = _full(tag)
    text = kp.line_text(line)
    assert text.startswith(f"- {line['id']}: {line['purpose']}\n")
    order = [n for n in _schema_props() if n not in kp.NOT_SENT]
    at = []
    for name in order:
        for words in _leaves(line[name]):
            assert words in text, (name, words)
            at.append(text.index(words))
    assert at == sorted(at)


@pytest.mark.parametrize("tag", ["a", "b"])
def test_each_field_is_under_its_schema_label(tag):
    line = _full(tag)
    text = kp.line_text(line).split("\n")
    assert f"  not to be confused with formula:other_{tag}: invented difference {tag}" in text
    assert f"  not for: invented not-for {tag}" in text
    assert f"  fed by formula:up_{tag}: invented feed {tag}" in text
    assert f"  feeds formula:down_{tag}: invented output use {tag}" in text
    assert f"  informs: knowledge:inf_{tag}" in text
    assert f"  step: invented step one {tag}" in text
    assert f"  done when: invented done {tag}" in text
    assert f"  refuses: invented refusal {tag}" in text
    assert f"  example given: invented given {tag}" in text
    assert f"  example result: invented result {tag}" in text
    assert f"  verified by: {'read' if tag == 'b' else 'run'}" in text


@pytest.mark.parametrize("stage", [10, 100])
def test_not_sent_fields_stay_out(stage):
    line = _full("c")
    line["stage"] = stage
    text = kp.line_text(line)
    assert kp.line_text(dict(line, stage=50, approved=False, fingerprint="f" * 64)) == text
    assert "f" * 64 not in text and "0" * 64 not in text and str(stage) not in text


@pytest.mark.parametrize("tag", ["d", "e"])
def test_a_line_with_only_its_required_fields_is_one_row_per_neighbour(tag):
    line = _line(tag, steps=[], refusals=[], fed_by=[])
    assert kp.line_text(line) == (f"- formula:invented_{tag}: invented purpose {tag}\n"
                                  f"  not to be confused with formula:other_{tag}: invented difference {tag}")
    assert kp.line_text(dict(line, not_to_be_confused_with=[])) == f"- formula:invented_{tag}: invented purpose {tag}"


@pytest.mark.parametrize("empty", ["", {}, None])
def test_an_empty_field_adds_no_row(empty):
    line = _line("e", when_not=empty, done_when=empty, example=empty)
    assert kp.line_text(line) == ("- formula:invented_e: invented purpose e\n"
                                  "  not to be confused with formula:other_e: invented difference e")


@pytest.mark.parametrize("kid", ["kernel:x", "kernel:y"])
def test_the_preamble_names_the_parts_it_now_carries(kid):
    pack = {"formulas": [], "knowledge": [], "skills": [], "chains": []}
    assert kp.teaching_block({kid: pack}, {}) == ""
    from unittest import mock

    with mock.patch.object(kp, "kernel_teaching", lambda p, e, *split: [f"- formula:{kid}: y"]), \
            mock.patch.object(kp, "base_kernel_id", lambda: kid):
        block = kp.teaching_block({kid: pack}, {})
    assert f"{kid}\n- formula:{kid}: y" in block
    for words in ("when it is not for the job", "what feeds it and what it feeds",
                  "its steps", "when it is done", "what it refuses", "worked example"):
        assert words in block


# -- the entry a line fills ----------------------------------------------------------

def _entry(eid, when_not=""):
    return {"id": eid, "kind": "formula", "when_to_use": "", "when_not": when_not, "for": "",
            "gaps": ["when_not"] if not when_not else []}


def _fill(monkeypatch, line, when_not=""):
    entry = _entry(line["id"], when_not)
    monkeypatch.setattr(kp, "stale", lambda pack, basis: [])
    pack = {"formulas": [line], "knowledge": [], "skills": [], "chains": []}
    return catalogue_files.apply_pack_lines([entry], {"kernel:x": pack})[0]


@pytest.mark.parametrize("tag", ["f", "g"])
def test_an_entry_takes_the_lines_own_not_for_before_its_neighbours(monkeypatch, tag):
    line = _line(tag, when_not=f"invented not-for {tag}")
    got = _fill(monkeypatch, line)["when_not"]
    assert got.startswith(f"invented not-for {tag}")
    assert f"formula:other_{tag} (invented difference {tag})" in got
    assert got.index("invented not-for") < got.index(f"formula:other_{tag}")


@pytest.mark.parametrize("tag", ["h", "i"])
def test_an_entry_with_no_own_not_for_takes_the_neighbours_only(monkeypatch, tag):
    got = _fill(monkeypatch, _line(tag))["when_not"]
    assert got == f"Not to be confused with formula:other_{tag} (invented difference {tag})."
    assert _fill(monkeypatch, _line(tag, not_to_be_confused_with=[]))["when_not"] == ""


@pytest.mark.parametrize("tag", ["j", "k"])
def test_an_entry_that_declares_its_own_not_for_keeps_it(monkeypatch, tag):
    line = _line(tag, when_not=f"invented not-for {tag}")
    assert _fill(monkeypatch, line, when_not=f"registry words {tag}")["when_not"] == f"registry words {tag}"


@pytest.mark.parametrize("tag,approved,stale", [("l", False, False), ("m", True, True)])
def test_a_line_not_approved_or_stale_fills_nothing(monkeypatch, tag, approved, stale):
    line = _line(tag, when_not=f"invented not-for {tag}", approved=approved)
    entry = _entry(line["id"])
    monkeypatch.setattr(kp, "stale", lambda pack, basis: [f"formulas/{line['id']}"] if stale else [])
    pack = {"formulas": [line], "knowledge": [], "skills": [], "chains": []}
    got = catalogue_files.apply_pack_lines([entry], {"kernel:x": pack})[0]
    assert (got["when_not"], got["when_to_use"], got["for"], got.get("teaching")) == ("", "", "", None)


# -- the shipped packs ---------------------------------------------------------------

def test_every_shipped_line_reads_whole():
    """Every word of two shipped lines (that hold more than a purpose and
    neighbours) is in what the model is handed."""
    lines = [line for pack in kp.load().values() for part in kp.LINE_PARTS for line in pack.get(part) or []
             if any(line.get(n) for n in ("when_not", "steps", "example", "refusals"))]
    assert len(lines) >= 2
    for line in lines[:2] + lines[-2:]:
        text = kp.line_text(line)
        for name, value in line.items():
            if name in kp.NOT_SENT:
                continue
            for words in _leaves(value):
                assert words in text, (line["id"], name)


# -- told once, on every word ----------------------------------------------------------

@pytest.mark.parametrize("tag", ["m", "n"])
def test_sent_words_are_the_purpose_then_every_rendered_word(tag):
    line = _full(tag)
    words = kp.sent_words(line)
    assert words[0] == line["purpose"]
    text = kp.line_text(line)
    assert all(w in text for w in words)
    assert f"invented step two {tag}" in words and f"formula:other_{tag}" not in words
    assert kp.sent_words(_line(tag, not_to_be_confused_with=[])) == [f"invented purpose {tag}"]


@pytest.mark.parametrize("tag", ["p", "q"])
def test_a_line_whose_purpose_and_neighbours_are_told_still_adds_its_other_words(tag):
    line = _line(tag, when_not=f"invented not-for {tag}")
    told_part = f"invented purpose {tag} invented difference {tag}"
    entry = {"teaching": [told_part]}
    catalogue_files._add_teaching(entry, line, kp.line_text(line))
    assert entry["teaching"] == [told_part, kp.line_text(line)]
    whole = {"teaching": [told_part + f" invented not-for {tag}"]}
    catalogue_files._add_teaching(whole, line, kp.line_text(line))
    assert whole["teaching"] == [told_part + f" invented not-for {tag}"]
