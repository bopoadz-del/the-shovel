"""Kernel-pack teaching lines feeding the catalogue, and unit-companion
links in a pack chain (every test builds its own pack / chain from the live
catalogue and breaks one thing; two inputs per decision)."""
from __future__ import annotations

import copy

import pytest

from app.agents.driver import catalogue, catalogue_files, kernel_packs as kp


@pytest.fixture(scope="module")
def entries():
    return kp._entries()


def _line(entries, part, entry_id, purpose, neighbours=(), approved=True):
    """A pack line stamped against ``entries`` as they are now."""
    line = {"id": entry_id, "fingerprint": "", "approved": approved,
            "purpose": purpose, "not_to_be_confused_with": list(neighbours)}
    line["fingerprint"] = kp.line_fingerprint(entries, part, line)
    return line


def _pack(*lines, kernel="kernel:invented"):
    return {"kernel": kernel, "formulas": list(lines),
            "knowledge": [], "skills": [], "chains": []}


def _teachable(entries, count):
    """Formula entries whose registry declares no when_to_use, so a pack
    line has something to fill (two distinct ones for two-input tests)."""
    out = [e for e in entries.values()
           if e["kind"] == "formula" and not e["when_to_use"]]
    assert len(out) >= count
    return out[:count]


# -- teaching lines feeding the catalogue -------------------------------------------

@pytest.mark.parametrize("index,purpose", [
    (0, "Invented teaching text for the first formula: when a sum of two measured "
        "figures is wanted, this is the line that says so."),
    (1, "Invented teaching text for the second formula: it speaks of rates and of "
        "nothing else, invented for this test."),
])
def test_an_approved_line_feeds_the_entry_fields(entries, index, purpose):
    target = _teachable(entries, 2)[index]
    neighbour = _teachable(entries, 2)[1 - index]
    pack = _pack(_line(entries, "formulas", target["id"], purpose,
                       [{"id": neighbour["id"], "difference": "an invented difference"}]))
    out = {e["id"]: e for e in catalogue_files.apply_pack_lines(list(entries.values()), {"kernel:invented": pack})}
    entry = out[target["id"]]
    assert entry["when_to_use"] == purpose
    assert entry["when_not"] == f"Not to be confused with {neighbour['id']} (an invented difference)."
    assert entry["for"] == catalogue._one_line(purpose)
    assert "when_to_use" not in entry["gaps"] and "for" not in entry["gaps"]
    # every other entry is untouched
    assert {i: e for i, e in out.items() if i != target["id"]} == \
           {i: e for i, e in entries.items() if i != target["id"]}


@pytest.mark.parametrize("break_it", ["not_approved", "stale"])
def test_an_unapproved_or_stale_line_has_no_effect(entries, break_it):
    for target in _teachable(entries, 2):
        line = _line(entries, "formulas", target["id"], "Invented purpose that must not show.")
        if break_it == "not_approved":
            line["approved"] = False
        else:
            line["fingerprint"] = "sha256:" + "0" * 16
        out = {e["id"]: e for e in catalogue_files.apply_pack_lines(
            list(entries.values()), {"kernel:invented": _pack(line)})}
        assert out[target["id"]] == target, break_it


@pytest.mark.parametrize("swap", [False, True])
def test_an_earlier_packs_line_never_unapproves_a_later_packs_neighbour_line(entries, swap):
    """Pack A's approved line fills formula X; pack B's approved line for
    formula Y names X as a neighbour. Both application orders must give the
    same taught result: each pack's staleness is judged against the hinted
    basis, never against what an earlier pack wrote."""
    pair = _teachable(entries, 2)
    x, y = (pair[1], pair[0]) if swap else pair
    pack_a = _pack(_line(entries, "formulas", x["id"],
                         "Invented purpose for the formula the other line names."),
                   kernel="kernel:first")
    pack_b = _pack(_line(entries, "formulas", y["id"],
                         "Invented purpose for the formula that names a neighbour.",
                         [{"id": x["id"], "difference": "an invented difference"}]),
                   kernel="kernel:second")
    results = []
    for packs in ({"kernel:first": pack_a, "kernel:second": pack_b},
                  {"kernel:second": pack_b, "kernel:first": pack_a}):
        out = {e["id"]: e for e in catalogue_files.apply_pack_lines(list(entries.values()), packs)}
        assert out[x["id"]]["when_to_use"] == "Invented purpose for the formula the other line names."
        assert out[y["id"]]["when_to_use"] == "Invented purpose for the formula that names a neighbour."
        assert out[y["id"]]["when_not"] == f"Not to be confused with {x['id']} (an invented difference)."
        results.append(out)
    assert results[0] == results[1]


@pytest.mark.parametrize("index", [0, 1])
def test_a_registry_declaration_is_never_replaced(entries, index):
    declared = [e for e in entries.values() if e["kind"] == "formula" and e["when_to_use"]]
    assert len(declared) >= 2
    target = declared[index]
    pack = _pack(_line(entries, "formulas", target["id"], "Invented purpose that must not win."))
    out = {e["id"]: e for e in catalogue_files.apply_pack_lines(
        list(entries.values()), {"kernel:invented": pack})}
    assert out[target["id"]]["when_to_use"] == target["when_to_use"]


@pytest.mark.parametrize("index", [0, 1])
def test_the_public_path_serves_the_lines_and_only_they_do(entries, monkeypatch, index):
    targets = _teachable(entries, 2)
    pack = _pack(*[_line(entries, "formulas", t["id"], f"Invented public-path purpose {n}.")
                   for n, t in enumerate(targets)])
    monkeypatch.setattr(kp, "load", lambda *a, **k: {"kernel:invented": pack})
    catalogue._CACHE.clear()
    try:
        taught = {e["id"]: e for e in catalogue.entries()}
        hinted = {e["id"]: e for e in catalogue.hinted_entries()}
        t = targets[index]
        assert taught[t["id"]]["when_to_use"] == f"Invented public-path purpose {index}."
        assert hinted[t["id"]]["when_to_use"] == t["when_to_use"]
    finally:
        catalogue._CACHE.clear()


# -- unit-companion links in a chain -------------------------------------------------

def _cost_chain(second_step_extra, first=(2, 3), second=1):
    """Two invented steps: a priced quantity (a value in ``currency``) whose
    result feeds the first value of a sum; ``second_step_extra`` says how
    the link is received."""
    return {"id": "invented_cost_sum", "fingerprint": "", "approved": False,
            "purpose": "an invented chain: a priced quantity, then a sum with it",
            "steps": [
                {"formula": "formula:unit_cost_total",
                 "inputs": {"quantity": first[0], "unit_rate": first[1]}},
                {"formula": "formula:arithmetic_step",
                 "inputs": {"operator": "add", "a": {"from": {"step": 0, "output": "total_cost"}},
                            "b": second, **second_step_extra}},
            ],
            "example": [{"step": 0, "output": "total_cost", "value": first[0] * first[1]},
                        {"step": 1, "output": "result", "value": first[0] * first[1] + second}]}


@pytest.mark.parametrize("first,second", [((2, 3), 1), ((4, 5), 2.5)])
def test_a_link_stating_its_unit_through_the_companion_passes_and_runs(entries, first, second):
    chain = _cost_chain({"a_unit": "currency", "b_unit": "currency"}, first, second)
    assert kp._chain_problems(chain, entries) == []
    results = kp.run_chain(chain, entries)
    assert results[1]["result"] == first[0] * first[1] + second
    assert results[1]["result_unit"] == "currency"
    assert kp.example_problems(chain, entries) == []


@pytest.mark.parametrize("first,second", [((2, 3), 1), ((4, 5), 2)])
def test_a_link_without_the_companion_is_still_refused(entries, first, second):
    chain = _cost_chain({"b_unit": "currency"}, first, second)
    found = kp._chain_problems(chain, entries)
    assert [p for p in found if "unit 'currency' of total_cost does not agree with unit 'ratio' of a" in p], found


@pytest.mark.parametrize("given", ["USD", {"from": {"step": 0, "output": "total_cost"}}])
def test_a_companion_that_is_not_the_source_unit_is_refused(entries, given):
    chain = _cost_chain({"a_unit": given, "b_unit": "currency"})
    found = kp._chain_problems(chain, entries)
    assert any("/steps/1/a:" in p and "does not agree" in p for p in found), found


def _volume_into(figure, dest):
    """A chain whose first step gives a volume in m3, linked into ``dest``
    of a priced quantity (whose inputs declare nr and currency)."""
    return {"id": "invented_volume_price", "fingerprint": "", "approved": False,
            "purpose": "an invented chain: a volume, then a price it must not feed",
            "steps": [
                {"formula": "formula:excavation_volume",
                 "inputs": {"length_m": figure, "width_m": 2, "depth_m": 1}},
                {"formula": "formula:unit_cost_total",
                 "inputs": {dest: {"from": {"step": 0, "output": "bank_volume_m3"}},
                            **({"unit_rate": 3} if dest == "quantity" else {"quantity": 2})}},
            ],
            "example": [{"step": 0, "output": "bank_volume_m3", "value": figure * 2}]}


@pytest.mark.parametrize("figure,dest", [(3, "quantity"), (5, "unit_rate")])
def test_a_formula_without_a_companion_unit_input_is_still_refused(entries, figure, dest):
    chain = _volume_into(figure, dest)
    found = kp._chain_problems(chain, entries)
    assert any(f"/steps/1/{dest}:" in p and "does not agree" in p for p in found), found


@pytest.mark.parametrize("figure", [3, 5])
def test_an_undeclared_companion_is_no_statement_of_the_unit(entries, figure):
    # the receiving formula declares no ``quantity_unit``; a step that hands
    # such a name anyway has NOT stated the linked value's unit
    chain = _volume_into(figure, "quantity")
    chain["steps"][1]["inputs"]["quantity_unit"] = "m3"
    found = kp._chain_problems(chain, entries)
    assert any("/steps/1/quantity:" in p and "does not agree" in p for p in found), found


@pytest.mark.parametrize("names", [("one.json", "two.json"), ("alpha.json", "beta.json", "gamma.json")])
def test_identity_reads_every_pack_file(tmp_path, names):
    shipped = kp.identity()
    assert any(name == kp.SCHEMA_FILE for name, _, _ in shipped)
    for name in names:
        (tmp_path / name).write_text("{}", encoding="utf-8")
    assert [name for name, _, _ in kp.identity(str(tmp_path))] == sorted(names)
    assert kp.identity(str(tmp_path / "nowhere")) == ()
