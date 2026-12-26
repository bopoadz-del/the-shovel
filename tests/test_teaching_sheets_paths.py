"""The sheet code's own paths (AGREED_LIST K9): the layout file's identity,
a sheet naming a kernel the packs do not hold, a sheet with nothing switched
on, and a kernel's teaching read whole, by split, with and without a layout
handed in. Everything is read from the shipped packs and layout."""
from __future__ import annotations

import os

import pytest

from app.agents.driver import catalogue, kernel_packs, sheets


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "fake")


_LAYOUT = sheets.load()
_SHEETS = [s["id"] for s in _LAYOUT["sheets"]]
_KERNELS = [kernel_packs.base_kernel_id()] + [k for s in _LAYOUT["sheets"] for k in s["kernels"]]


@pytest.fixture(scope="module")
def shipped():
    return kernel_packs.load(), kernel_packs._entries(), sheets.load()


@pytest.mark.parametrize("exists", [True, False])
def test_identity_is_the_layout_files_mtime_and_size_and_empty_with_no_file(tmp_path, exists):
    f = tmp_path / "teaching_sheets.json"
    if exists:
        f.write_text('{"schema": "x"}')
    want = (os.stat(f).st_mtime_ns, os.stat(f).st_size) if exists else ()
    assert sheets.identity(str(f)) == want


@pytest.mark.parametrize("sheet_id", _SHEETS)
def test_a_sheet_kernel_the_packs_do_not_hold_adds_nothing(shipped, sheet_id):
    packs, basis, layout = shipped
    sheet = sheets.by_id(sheet_id, layout)
    with_ghost = dict(sheet, kernels=["kernel:not_a_pack", *sheet["kernels"]])
    assert kernel_packs.sheet_teaching(with_ghost, packs, basis, layout) == \
        kernel_packs.sheet_teaching(sheet, packs, basis, layout)


@pytest.mark.parametrize("sheet_id", _SHEETS)
def test_lookup_has_an_entry_for_a_sheet_only_when_it_holds_items(shipped, sheet_id):
    packs, basis, layout = shipped
    held = bool(kernel_packs.sheet_teaching(sheets.by_id(sheet_id, layout), packs, basis, layout))
    found = {e["id"] for e in catalogue.sheet_entries()}
    assert (sheet_id in found) is held


@pytest.mark.parametrize("sheet_id", [s["id"] for s in sheets.load()["sheets"]][:2])
def test_a_sheet_with_every_line_off_holds_nothing_and_as_shipped_it_holds_something(shipped, sheet_id):
    """Both sides of the entry check: as shipped (15 Dec) every sheet holds
    switched-on lines; the same sheet with its kernels' lines off holds none."""
    import copy

    packs, basis, layout = shipped
    sheet = sheets.by_id(sheet_id, layout)
    off = copy.deepcopy(packs)
    for kid in sheet["kernels"]:
        for part in kernel_packs.LINE_PARTS + ("chains",):
            for line in off[kid].get(part) or []:
                line["approved"] = False
        for entry in off[kid].get("craft") or []:
            entry["approved"] = False
    assert (bool(kernel_packs.sheet_teaching(sheet, packs, basis, layout)),
            bool(kernel_packs.sheet_teaching(sheet, off, basis, layout))) == (True, False)


@pytest.mark.parametrize("kernel_id", _KERNELS)
def test_a_kernel_read_whole_is_its_every_turn_items_and_its_sheet_items(shipped, kernel_id):
    packs, basis, layout = shipped
    pack = packs[kernel_id]
    split = kernel_packs.kernel_teaching(pack, basis, "every_turn", layout) + \
        kernel_packs.kernel_teaching(pack, basis, "sheet", layout)
    assert sorted(kernel_packs.kernel_teaching(pack, basis)) == sorted(split)


@pytest.mark.parametrize("only", ["every_turn", "sheet"])
def test_a_split_read_with_no_layout_handed_in_uses_the_shipped_layout(shipped, only):
    packs, basis, layout = shipped
    for kernel_id in _KERNELS:
        assert kernel_packs.kernel_teaching(packs[kernel_id], basis, only) == \
            kernel_packs.kernel_teaching(packs[kernel_id], basis, only, layout)


@pytest.mark.parametrize("kernel_id", _KERNELS)
def test_every_turn_teaching_heads_a_kernel_exactly_when_it_has_every_turn_items(shipped, kernel_id):
    packs, basis, layout = shipped
    # what the message carries of it (``in_the_message``): an every-turn item
    # that opens on lookup heads nothing
    held = kernel_packs._held(packs, basis).get(kernel_id)
    has = bool(kernel_packs.kernel_teaching(packs[kernel_id], basis, "every_turn", layout, held, True))
    assert (f"\n{kernel_id}\n" in "\n" + kernel_packs.teaching_block(packs, basis)) is has


def test_some_kernel_is_headed_and_some_kernel_is_not(shipped):
    packs, basis, _layout = shipped
    block = "\n" + kernel_packs.teaching_block(packs, basis)
    headed = [k for k in _KERNELS if f"\n{k}\n" in block]
    assert headed and len(headed) < len(_KERNELS)
