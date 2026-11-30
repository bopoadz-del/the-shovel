"""bim_clash_detection files each clash under the disciplines it involves.

A geometric (AABB) clash from bim_extractor names a category per side
(category_a / category_b) and no single "category". Each test builds its own
clash report and runs it through ConstructionContainer.bim_clash_detection.
"""
import asyncio

import pytest

from app.containers.construction import ConstructionContainer


class _FakeBlock:
    def __init__(self, clashes, elements=10):
        self._clashes = clashes
        self._elements = elements

    async def process(self, input_data, params):
        return {
            "status": "success",
            "element_count": self._elements,
            "clash_report": {"detection_method": "aabb_intersection", "clashes": self._clashes},
        }


def _run(clashes):
    c = ConstructionContainer()
    c._get_bim_extractor_block = lambda: _FakeBlock(clashes)
    return asyncio.run(c.bim_clash_detection({"ifc_file": "model.ifc"}, {}))


def _aabb(a, b, cat_a, cat_b, overlap):
    return {
        "type": "aabb_overlap", "element_a": a, "element_b": b,
        "category_a": cat_a, "category_b": cat_b,
        "overlap_mm": overlap, "severity": "warning",
    }


@pytest.mark.parametrize(
    "cat_a,cat_b,overlap",
    [("ducts", "beams", 120.0), ("pipes", "walls", 35.5)],
)
def test_normalize_block_clash_geometric_filed_under_both_side_categories(cat_a, cat_b, overlap):
    out = _run([_aabb("A1", "B1", cat_a, cat_b, overlap)])
    assert out["status"] == "success"
    assert set(out["by_discipline"]) == {cat_a, cat_b}
    assert "unknown" not in out["by_discipline"]
    clash = out["clashes"][0]
    assert clash["involved_disciplines"] == [cat_a, cat_b]
    assert clash["overlap_mm"] == overlap


@pytest.mark.parametrize("x,y,z,w", [("ducts", "beams", "pipes", "walls"), ("trays", "columns", "sprinklers", "slabs")])
def test_normalize_block_clash_counted_per_discipline_across_pairs(x, y, z, w):
    out = _run([
        _aabb("D1", "B1", x, y, 10.0),
        _aabb("D1", "B2", x, y, 20.0),
        _aabb("P1", "W1", z, w, 30.0),
    ])
    counts = {k: len(v) for k, v in out["by_discipline"].items()}
    assert counts == {x: 2, y: 2, z: 1, w: 1}


@pytest.mark.parametrize("a,b,named", [("ducts", "", "ducts"), (None, "beams", "beams")])
def test_normalize_block_clash_one_sided_category_names_only_that_side(a, b, named):
    out = _run([_aabb("A1", "B1", a, b, 5.0)])
    assert out["clashes"][0]["involved_disciplines"] == [named]


@pytest.mark.parametrize("cat", ["slabs", "walls"])
def test_normalize_block_clash_same_category_both_sides_listed_once(cat):
    out = _run([_aabb("A1", "B1", cat, cat, 5.0)])
    assert out["clashes"][0]["involved_disciplines"] == [cat]
    assert {k: len(v) for k, v in out["by_discipline"].items()} == {cat: 1}


@pytest.mark.parametrize("category", ["walls", "doors"])
def test_normalize_block_clash_name_duplicate_keeps_its_single_category(category):
    # Must NOT fire: a clash with one "category" and no per-side ones is
    # filed exactly as before, and carries no overlap.
    clash = {
        "type": "name_duplicate", "element_a": "X1", "element_b": "X2",
        "category": category, "description": "Duplicate name", "severity": "warning",
    }
    out = _run([clash])
    c = out["clashes"][0]
    assert c["involved_disciplines"] == [category]
    assert c["category"] == category
    assert c["overlap_mm"] is None
    assert set(out["by_discipline"]) == {category}


@pytest.mark.parametrize("extra", [{}, {"category_a": "", "category_b": None}])
def test_normalize_block_clash_no_category_at_all_stays_unknown(extra):
    out = _run([{"type": "aabb_overlap", "element_a": "A", "element_b": "B", **extra}])
    assert out["clashes"][0]["involved_disciplines"] == ["unknown"]


@pytest.mark.parametrize("elements", [0, 25])
def test_normalize_block_clash_empty_clash_list_has_no_disciplines(elements):
    c = ConstructionContainer()
    c._get_bim_extractor_block = lambda: _FakeBlock([], elements)
    out = asyncio.run(c.bim_clash_detection({"ifc_file": "model.ifc"}, {}))
    assert out["by_discipline"] == {}
    assert out["clash_summary"]["total_clashes"] == 0


@pytest.mark.parametrize(
    "clash,expected",
    [
        (_aabb("A", "B", "ducts", "beams", 1.0), ["ducts", "beams"]),
        ({"element_a": "A", "element_b": "B", "category": "walls"}, ["walls"]),
    ],
)
def test_normalize_block_clash_direct(clash, expected):
    out = ConstructionContainer()._normalize_block_clash(clash, "m.ifc")
    assert out["involved_disciplines"] == expected
    assert out["model_file"] == "m.ifc"
