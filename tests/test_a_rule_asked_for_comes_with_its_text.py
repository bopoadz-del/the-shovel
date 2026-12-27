"""A knowledge file asked for never comes with no text.

The file's text takes whole parts in what is free when the lookup reaches it,
never fewer than one. The entries after it that no longer fit are named under
``not_returned``, and a file whose shell and first part would pass the loop's
limit is itself named there, so it gets its room on the next call. LOOKUP_CHARS
and MAX_LOOKUP are unchanged: a reply passes LOOKUP_CHARS only by the file's
shell and first part, and never passes the loop's limit.
"""
from __future__ import annotations

import json

import pytest

from app.agents.driver import catalogue
from app.agents.driver.catalogue_knowledge import with_own_text

RULE = "knowledge:evm_thresholds_and_traffic_lights"
CALCULATORS = ("formula:calculate_evm", "formula:progress_kpi")


def _first_other_file() -> str:
    """The first knowledge file in the catalogue, other than RULE, whose text
    comes in more than one part."""
    return next(e["id"] for e in catalogue.entries()
                if catalogue.is_file(e) and e["id"] != RULE and len(with_own_text(e).get("states") or []) > 1)


def _checked(ids):
    """The lookup of ``ids``, held to the limits every reply keeps: never past
    the loop's limit; past LOOKUP_CHARS by no more than the shell and first
    part of the file that forced it; every id asked returned or named."""
    got = catalogue.lookup(ids)
    size = len(json.dumps(got, default=str))
    assert size <= catalogue._result_limit()
    files = [e for e in got["entries"] if catalogue.is_file(e)]
    over = size - catalogue.LOOKUP_CHARS
    if over > 0:
        assert files and over <= max(catalogue._bare_size(f) + catalogue._first_part_chars(f, 0) for f in files)
    assert [e["id"] for e in got["entries"]] + got.get("not_returned", []) == list(ids)
    return got, over


def _with_text(got, file_id):
    (entry,) = [e for e in got["entries"] if e["id"] == file_id]
    assert entry["parts_returned"] >= 1 and entry["states"]
    reply = json.dumps(got, ensure_ascii=False)
    assert all(json.dumps(part["text"], ensure_ascii=False)[1:-1] in reply for part in entry["states"])
    return entry


@pytest.mark.parametrize("ids", [
    (CALCULATORS[0], RULE, CALCULATORS[1]),   # the C W-16 round 4 shape: 0 of 10 parts before
    (CALCULATORS[0], CALCULATORS[1], RULE),   # the rule last
])
def test_the_rule_asked_with_two_calculators_comes_with_its_text(ids):
    got, over = _checked(ids)
    entry = _with_text(got, RULE)
    if entry["parts_returned"] < entry["parts_total"]:
        assert got["next"] == {"ids": [RULE], "from_part": entry["parts_returned"] + 1}
    # Measured on c6e61e0d's catalogue: in either order the reply passes
    # LOOKUP_CHARS by 74 characters, within the rule's shell and first part.
    assert over <= catalogue._bare_size(entry) + catalogue._first_part_chars(entry, 0)


@pytest.mark.parametrize("order", ["between", "first"])
def test_another_file_beside_two_calculators_comes_with_its_text(order):
    other = _first_other_file()
    ids = (CALCULATORS[0], other, CALCULATORS[1]) if order == "between" else (other, *CALCULATORS)
    got, _over = _checked(ids)
    entry = _with_text(got, other)
    assert entry["parts_total"] > 1


@pytest.mark.parametrize("ids", [
    (CALCULATORS[0], RULE, CALCULATORS[1], "*other"),
    (CALCULATORS[0], CALCULATORS[1], "*other"),
])
def test_an_entry_that_no_longer_fits_is_named_and_none_is_lost(ids):
    ids = tuple(_first_other_file() if i == "*other" else i for i in ids)
    got, _over = _checked(ids)
    assert got.get("not_returned")
    assert all(not catalogue.is_file(e) or e["parts_returned"] >= 1 for e in got["entries"])


@pytest.mark.parametrize("room,fits", [(catalogue.LOOKUP_MARGIN + 10, False), (catalogue.LOOKUP_MARGIN + 3000, True)])
def test_a_file_that_would_pass_the_loops_limit_waits_for_the_next_call(room, fits):
    first = {"id": "formula:zz", "kind": "formula", "teaching": "z" * 40}
    file = {"id": "knowledge:zz", "kind": "knowledge", "source": {"file": "docs/knowledge/zz.md"},
            "states": [{"section": "a", "text": "x" * 1200}, {"section": "b", "text": "y" * 50}]}
    limit = len(json.dumps(first)) + room
    shell_and_part = catalogue._bare_size(file) + catalogue._first_part_chars(file, 0)
    assert (shell_and_part <= limit - catalogue.LOOKUP_MARGIN - len(json.dumps(first))) is fits
    import unittest.mock as mock

    with mock.patch.object(catalogue, "entries", return_value=[first, file]), \
            mock.patch.object(catalogue, "with_own_text", side_effect=lambda e: e):
        got = catalogue.lookup([first["id"], file["id"]], limit=limit)
    assert [e["id"] for e in got["entries"]] == ([first["id"], file["id"]] if fits else [first["id"]])
    assert got.get("not_returned", []) == ([] if fits else [file["id"]])
    if fits:
        assert got["entries"][1]["parts_returned"] >= 1
