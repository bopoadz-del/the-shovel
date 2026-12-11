"""Teaching sheets by subject (AGREED_LIST K9): a switched-on pack line past
the every-turn stage reaches the model on its kernel's sheet, whole when the
sheet's point of view is picked and whole from catalogue_lookup; the base
kernel and lines up to the every-turn stage stay on every turn. Lines are
picked from the shipped packs by their stage and kernel only."""
from __future__ import annotations

import importlib.util
import json
import os

import pytest

from app.agents.driver import catalogue, context, kernel_packs, sheets

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rt = _script("reach_table")
budget = _script("sheet_budget")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "fake")


def _layout_file(tmp_path, doc):
    f = tmp_path / "teaching_sheets.json"
    f.write_text(json.dumps(doc))
    return str(f)


def _later_lines(layout, on_sheet=True):
    """(kernel id, line) of every pack line past the every-turn stage, on a
    sheet or (``on_sheet=False``) on none."""
    out = []
    for kid, pack in kernel_packs.load().items():
        for part in kernel_packs.LINE_PARTS:
            for line in pack.get(part) or []:
                stage = line.get("stage")
                if stage is not None and stage > layout["every_turn_up_to_stage"] \
                        and stage <= 50 and (sheets.sheet_of(kid, layout) is not None) == on_sheet:
                    out.append((kid, line))
    return out


# -- the layout -------------------------------------------------------------------

def test_shipped_layout_loads_and_every_kernel_is_on_one_sheet_at_most():
    layout = sheets.load()
    kernels = [k for s in layout["sheets"] for k in s["kernels"]]
    assert len(kernels) == len(set(kernels))
    packs = kernel_packs.load()
    assert set(kernels) <= set(packs)
    assert layout["budget_chars"] is None


@pytest.mark.parametrize("doc,fault", [
    ({"schema": "x"}, "schema"),
    ({"schema": sheets.SCHEMA_NAME, "every_turn_up_to_stage": 10, "budget_chars": None,
      "sheets": [{"id": "sheet:a", "title": "A", "kernels": ["kernel:x"]},
                 {"id": "sheet:b", "title": "B", "kernels": ["kernel:x"]}]}, "already on sheet:a"),
    ({"schema": sheets.SCHEMA_NAME, "every_turn_up_to_stage": 10, "budget_chars": 0, "sheets": []}, "budget_chars"),
    ({"schema": sheets.SCHEMA_NAME, "every_turn_up_to_stage": 10, "budget_chars": None,
      "sheets": [{"id": "a", "title": "A", "kernels": ["kernel:x"]}]}, "must start with"),
])
def test_a_broken_layout_is_refused_by_name(tmp_path, doc, fault):
    with pytest.raises(sheets.SheetError) as exc:
        sheets.load(_layout_file(tmp_path, doc))
    assert fault in str(exc.value)


def test_every_turn_by_stage_and_sheet():
    layout = {"every_turn_up_to_stage": 10,
              "sheets": [{"id": "sheet:a", "title": "A", "kernels": ["kernel:on"]}]}
    assert sheets.every_turn("kernel:on", {}, layout)
    assert sheets.every_turn("kernel:on", {"stage": 10}, layout)
    assert not sheets.every_turn("kernel:on", {"stage": 50}, layout)
    assert sheets.every_turn("kernel:off", {"stage": 50}, layout)
    assert sheets.sheet_for_point_of_view("on", layout)["id"] == "sheet:a"
    assert sheets.sheet_for_point_of_view(None, layout) is None
    assert sheets.sheet_for_point_of_view("off", layout) is None


# -- as shipped: nothing past the every-turn stage is switched on ------------------

def test_as_shipped_every_turn_teaching_is_the_whole_teaching_and_no_sheet_holds_anything():
    layout = sheets.load()
    packs = kernel_packs.load()
    basis = kernel_packs._entries()
    for kid, pack in packs.items():
        assert kernel_packs.kernel_teaching(pack, basis, "every_turn", layout) == \
            kernel_packs.kernel_teaching(pack, basis)
    for sheet in layout["sheets"]:
        assert kernel_packs.sheet_block(sheet, packs, basis) == ""
    assert "Teaching sheets by subject" not in kernel_packs.teaching_block(packs, basis)


# -- as if stage 50 were on --------------------------------------------------------

@pytest.fixture
def stage50():
    with rt.as_if_stage(50):
        yield sheets.load()


def test_a_sheet_line_waits_on_its_sheet_and_comes_whole_with_its_point_of_view(stage50):
    later = _later_lines(stage50)
    assert later, "no shipped line past the every-turn stage on a sheet"
    plain = context.system_message(None, None, None)["content"]
    every_turn = kernel_packs.teaching_block()
    for kid, line in later:
        text = kernel_packs.line_text(line)
        # (The same item may also reach every turn as a catalogue file's
        # hints; the packs' every-turn teaching must not carry it.)
        assert text not in every_turn, line["id"]
        sheet = sheets.sheet_of(kid, stage50)
        for discipline in (k.split(":", 1)[1] for k in sheet["kernels"]):
            worn = context.system_message(None, None, discipline)["content"]
            assert text in worn, (line["id"], discipline)
    # Every turn names each sheet that holds switched-on items.
    for sheet in stage50["sheets"]:
        if kernel_packs.sheet_teaching(sheet):
            assert f"- {sheet['id']} ({sheet['title']})" in plain


def test_a_line_of_a_kernel_on_no_sheet_stays_on_every_turn(stage50):
    plain = context.system_message(None, None, None)["content"]
    for _, line in _later_lines(stage50, on_sheet=False):
        assert kernel_packs.line_text(line) in plain, line["id"]


def test_a_point_of_view_carries_only_its_own_sheet(stage50):
    later = _later_lines(stage50)
    for discipline in ("planning", "design"):
        own = sheets.sheet_for_point_of_view(discipline, stage50)
        own_text = "\n".join(kernel_packs.sheet_teaching(own))
        worn = context.system_message(None, None, discipline)["content"]
        plain = context.system_message(None, None, None)["content"]
        for kid, line in later:
            text = kernel_packs.line_text(line)
            # An item on two kernels' packs, or also a catalogue file's
            # switched-on hints, may reach by that other road.
            if sheets.sheet_of(kid, stage50)["id"] != own["id"] and text not in own_text and text not in plain:
                assert text not in worn, (discipline, line["id"])


@pytest.mark.parametrize("limit", [6000, 20000])
def test_a_sheet_lookup_comes_in_whole_parts_and_none_is_cut(stage50, limit):
    for sheet in stage50["sheets"]:
        want = kernel_packs.sheet_teaching(sheet)
        if not want:
            continue
        got, result = [], catalogue.lookup([sheet["id"]], limit=limit)
        while True:
            assert len(json.dumps(result, default=str)) <= limit or len(result["entries"][0]["teaching"]) == 1
            entry = result["entries"][0]
            assert entry["parts_total"] == len(want)
            assert entry["parts_from"] == len(got) + 1
            got += entry["teaching"]
            if not result.get("next"):
                break
            assert result["next"]["from_part"] == len(got) + 1
            result = catalogue.lookup(result["next"]["ids"], limit=limit, from_part=result["next"]["from_part"])
        assert got == want


def test_a_kernel_lookup_still_returns_every_line_of_the_kernel(stage50):
    packs = kernel_packs.load()
    for kid in packs:
        want = kernel_packs.kernel_teaching(packs[kid])
        if not want:
            continue
        got, result = [], catalogue.lookup([kid])
        got += result["entries"][0].get("teaching") or []
        while result.get("next"):
            result = catalogue.lookup(result["next"]["ids"], from_part=result["next"]["from_part"])
            got += result["entries"][0]["teaching"]
        assert got == want, kid


def test_an_unknown_sheet_id_is_unknown():
    result = catalogue.lookup(["sheet:not_a_sheet"])
    assert result["unknown"] == ["sheet:not_a_sheet"] and not result["ok"]


# -- the budget script -------------------------------------------------------------

def test_budget_unset_reports_and_fails_nothing(capsys):
    assert budget.main(["--as-if-stage", "50"]) == 0
    assert "unset (report only)" in capsys.readouterr().out


def test_budget_set_fails_a_sheet_over_it(monkeypatch, capsys):
    real = sheets.load()
    monkeypatch.setattr(sheets, "load", lambda file=None: dict(real, budget_chars=1000))
    assert budget.main(["--as-if-stage", "50"]) == 1
    assert "OVER budget 1000" in capsys.readouterr().out
