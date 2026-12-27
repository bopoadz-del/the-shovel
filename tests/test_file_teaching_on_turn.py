"""Every turn, hat or no hat, carries the switched-on hints of every catalogue
file that the message carries (``catalogue_files.carried_every_turn``: every
kind but a formula's and a knowledge file's, and any file that declares its
hint a rule for every turn) whole: purpose, each neighbour, when it is not for the job, each
question kind, each output's meaning, each link and the worked example, word
for word from the file, after the standing rules and before the index. A
file whose hints are not switched on sends nothing. Each rule is checked on
two different files."""
from __future__ import annotations

import copy
import re

import pytest

from app.agents.driver import catalogue_files as cf
from app.agents.driver import context


def _norm(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _parts(doc):
    hints = doc["hints"]
    out = [hints.get("purpose") or ""]
    out += [n["difference"] for n in hints.get("not_to_be_confused_with") or []]
    out += [hints.get("when_not") or ""]
    out += [q["how"] for q in hints.get("question_kinds") or []]
    out += list((hints.get("output_meaning") or {}).values())
    out += [link.get("how") or "" for link in hints.get("links") or []]
    for shown in cf.example_shown(doc):
        out += [shown.get(k) or "" for k in ("given", "result", "chain")]
    return [_norm(p) for p in out if _norm(p)]


@pytest.fixture(scope="module")
def files():
    return cf.load()


def _kind_is_carried(doc):
    return doc["kind"] not in cf.OPENED_ON_LOOKUP or doc.get("every_turn") is True


def _two(files, on, carried=None):
    """Two files whose hints are switched ``on``; with ``carried`` given,
    only files the message carries (True) or that open on lookup (False)."""
    picked = [d for _, d in sorted(files.items()) if bool(d["hints"].get("approved")) is on
              and len(_parts(d)) >= 2 and carried in (None, _kind_is_carried(d))]
    if len(picked) < 2:
        pytest.fail("fewer than two such catalogue files")
    return picked[0], picked[-1]


@pytest.mark.parametrize("which", [0, 1])
def test_a_switched_on_file_is_told_whole(files, which):
    doc = _two(files, True)[which]
    text = _norm(cf.teaching_text(doc))
    assert text.startswith(f"- {doc['id']}: ")
    assert all(part in text for part in _parts(doc))


@pytest.mark.parametrize("which", [0, 1])
def test_only_switched_on_files_are_in_the_block(files, which):
    on, off = _two(files, True, carried=True)[which], _two(files, False)[which]
    block = cf.teaching_block(files)
    assert f"- {on['id']}:" in block
    assert f"- {off['id']}:" not in block
    flipped = copy.deepcopy(files)
    flipped[on["id"]]["hints"]["approved"] = False
    flipped[off["id"]]["hints"]["approved"] = True
    flipped[off["id"]]["every_turn"] = True   # carried whatever its kind
    block = cf.teaching_block(flipped)
    assert f"- {on['id']}:" not in block
    assert f"- {off['id']}:" in block


@pytest.mark.parametrize("which", [0, 1])
def test_a_switched_on_file_that_opens_on_lookup_is_in_no_turn(files, which):
    doc = _two(files, True, carried=False)[which]
    assert doc["kind"] in cf.OPENED_ON_LOOKUP
    assert f"- {doc['id']}:" not in cf.teaching_block(files)
    assert f"- {doc['id']}:" not in context.system_message(None, None, None)["content"].split("Table of contents")[0]
    declared = copy.deepcopy(files)
    declared[doc["id"]]["every_turn"] = True
    assert cf.teaching_text(doc) in cf.teaching_block(declared)


@pytest.mark.parametrize("switch", [True, False])
def test_nothing_switched_on_sends_nothing(files, switch):
    docs = copy.deepcopy(files)
    for doc in docs.values():
        doc["hints"]["approved"] = switch
    assert bool(cf.teaching_block(docs)) is switch


@pytest.mark.parametrize("hat", [None, "commercial", "safety"])
def test_every_turn_carries_it_after_the_rules_and_before_the_table(files, hat):
    block = cf.teaching_block(files)
    content = context.system_message(None, None, hat)["content"]
    assert block and block in content
    assert content.index("Standing rules") < content.index(block) < content.index("Table of contents")
    for doc in _two(files, True, carried=True):
        assert all(part in _norm(content) for part in _parts(doc))


@pytest.mark.parametrize("fault", [OSError("unreadable"), ValueError("broken file")])
def test_unreadable_files_send_no_teaching(monkeypatch, fault):
    def boom(root=None):
        raise fault

    monkeypatch.setattr(cf, "load", boom)
    assert context.file_teaching() == ""
    assert "Teaching, item by item" not in context.system_message(None, None, None)["content"]


@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize("blank", [None, ""])
def test_a_file_with_no_when_not_gets_no_not_for_line(files, which, blank):
    doc = copy.deepcopy(_two(files, True)[which])
    doc["hints"]["when_not"] = blank
    assert "not for:" not in cf.teaching_text(doc)
    doc["hints"]["when_not"] = f"a job unlike {doc['id']}"
    assert f"  not for: a job unlike {doc['id']}" in cf.teaching_text(doc).splitlines()
