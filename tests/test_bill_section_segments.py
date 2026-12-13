"""A bill heading the indexer writes inside a chunk line still opens its section.

A spreadsheet row chunk is one line: ``<label>: <value>`` fields joined by the
row chunker's field separator, the bill field holding the heading path joined
by the bill workbook's path and title separators. The section heading sits
inside that line, after the sheet's field, so a reader that accepts a heading
only at the start of a line maps such a bill to no section at all.

Every line here is synthetic and built from the indexer's own separators.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.core.bill_table_geometry import _PATH_SEP, TITLE_SEP
from app.core.doc_index import ROW_FIELD_SEP, ROW_LABEL_SEP
from app.core.rag.bill_sections import section_map
from app.core.rag.evidence_actions import bill_section_maps


def _row(sheet: str, path: list[str], item: str, qty: str) -> str:
    """One row chunk line, written with the indexer's separators."""
    return ROW_FIELD_SEP.join([
        f"Sheet{ROW_LABEL_SEP}{sheet}",
        f"Bill{ROW_LABEL_SEP}{_PATH_SEP.join(path)}",
        f"Item{ROW_LABEL_SEP}{item}",
        f"Quantity{ROW_LABEL_SEP}{qty}",
    ])


def _bill(first: tuple[str, str], second: tuple[str, str]) -> list[tuple[int, str]]:
    """Two sections, two rows each, every heading behind a sheet field."""
    chunks: list[str] = []
    for number, title in (first, second):
        root = TITLE_SEP.join(["PRICED WORKS", f"BILL NO. {number}", f"Bill No. {number} - {title}"])
        for item, qty in (("Excavate", "10"), ("Backfill", "4")):
            chunks.append(_row("Bills", [root, "General items"], item, qty))
    return list(enumerate(chunks))


BILLS = [
    (("3", "Earthworks"), ("4", "Concrete Works")),
    (("12", "Drainage"), ("12A", "Road Furniture")),
]


@pytest.mark.parametrize(("first", "second"), BILLS)
def test_a_workbook_chunk_with_a_sheet_path_maps_to_its_section(first, second):
    sections = section_map(_bill(first, second))
    assert [(s.number, s.title, s.start, s.end) for s in sections] == [
        (first[0].upper(), first[1], 0, 1),
        (second[0].upper(), second[1], 2, 3),
    ]


@pytest.mark.parametrize("line", [
    "The rates are as in the Bill No. 3 items priced above.",
    _row("Notes", ["General"], "Rates follow Bill No. 4 rules", "1"),
])
def test_a_mid_sentence_mention_is_not_a_heading(line):
    assert section_map([(0, line), (1, line)]) == []


@pytest.mark.parametrize(("first", "second"), BILLS)
def test_bill_section_maps_gets_the_same_sections(first, second):
    chunks = _bill(first, second)
    fetched = [
        SimpleNamespace(doc_id="d1", chunk_index=i, text=t) for i, t in chunks
    ]
    maps = bill_section_maps(lambda _p, _ids: fetched, "p1", ["d1"])
    assert maps["d1"][0] == section_map(chunks)
    assert [s.number for s in maps["d1"][0]] == [first[0].upper(), second[0].upper()]


@pytest.mark.parametrize(("first", "second"), BILLS)
def test_the_title_is_the_segment_not_the_rest_of_the_row(first, second):
    for section in section_map(_bill(first, second)):
        assert ROW_FIELD_SEP not in section.title
        assert _PATH_SEP not in section.title


@pytest.mark.parametrize(("first", "second"), BILLS)
def test_control_without_the_segment_read_the_bill_maps_to_nothing(monkeypatch, first, second):
    """The control: read only at line starts and the same bill has no section.

    This is why the tests above pass: the segment read, not the line read.
    """
    from app.core.rag import bill_sections

    monkeypatch.setattr(bill_sections, "_segment_starts", lambda line: iter([line]))
    assert section_map(_bill(first, second)) == []
