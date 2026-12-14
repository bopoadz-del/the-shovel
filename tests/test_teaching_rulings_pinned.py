"""The owner's teaching rulings, pinned in the two knowledge files the model
reads: the source map (``docs/knowledge/where_to_find_it.md``) and the general
cost build-up norms (``docs/knowledge/cost_buildup_norms.md``).

Each ruling is a sentence or a formula in the file. Deleting or bending one
turns a test here red: the choose rule, the user's figure, the bill rate as a
selling price with the overheads and profit removed by division, the
productivity worked out from the programme, the margin taken on the selling
price, the golden norms cited only as "Shovel golden norm", and no figure in
the prose without its source.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "docs" / "knowledge" / "where_to_find_it.md"
NORMS = ROOT / "docs" / "knowledge" / "cost_buildup_norms.md"


def _flat(path: Path) -> str:
    """The file's text with every run of white space made one space, so a
    sentence wrapped over lines reads as one."""
    return re.sub(r"\s+", " ", path.read_text(encoding="utf-8"))


def _sections(path: Path) -> dict:
    """Numbered ``## n. Title`` sections of the norms file, by number."""
    found = {}
    for block in re.split(r"\n(?=## )", path.read_text(encoding="utf-8")):
        head = re.match(r"## (\d+)\. ", block)
        if head:
            found[head.group(1)] = block
    return found


def _rows(block: str) -> list:
    """The table rows of a block as lists of cells, the header and rule left out."""
    rows = []
    for line in block.splitlines():
        if not line.startswith("|") or set(line) <= set("|-: "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0].lower() in {"item", "kind of figure", "what"}:
            continue
        rows.append(cells)
    return rows


@pytest.mark.parametrize(
    "path,ruling",
    [
        (MAP, "Every figure is the user's to change."),
        (MAP, "When the user gives another figure, work the answer again with it and say what changed."),
        (MAP, "never pick one silently. List each figure with its source"),
        (MAP, "The user's own figure always wins."),
        (MAP, 'cited simply as "Shovel golden norm"'),
        (MAP, "The bill rate is a selling price, not a cost."),
        (MAP, "cost = bill rate ÷ (one plus overheads and profit)"),
        (MAP, "Take the overheads and profit from the project's own contract first"),
        (MAP, "Output a day = quantity ÷ duration."),
        (MAP, "man-hours = manpower × hours a day × duration;"),
        (MAP, "man-hours a unit = man-hours ÷ quantity."),
        (NORMS, "list every one with its source and let the user choose. Never pick one silently."),
        (NORMS, "list all three with their source and let the user choose; never pick one silently."),
        (NORMS, 'cited simply as "Shovel golden norm"'),
        (NORMS, "Each rate is the user's variable."),
        (NORMS, "selling price = (direct + indirects) / (1 - margin)."),
    ],
)
def test_the_ruling_is_written_in_the_file(path, ruling):
    assert ruling in _flat(path), f"{path.name} lost the ruling: {ruling}"


@pytest.mark.parametrize("section", ["1", "2", "3"])
def test_the_margin_row_divides_by_one_less_the_margin(section):
    """A margin of m on the selling price divides by (1 - m): 15% is ÷ 0.85."""
    rows = [r for r in _rows(_sections(NORMS)[section]) if r[0] == "Margin"]
    assert rows, f"section {section} has no margin row"
    for row in rows:
        found = re.search(r"(\d+(?:\.\d+)?)% on the selling price \(÷ (\d+(?:\.\d+)?)\)", row[1])
        assert found, f"section {section}: the margin row does not divide: {row[1]}"
        margin, divisor = float(found.group(1)) / 100, float(found.group(2))
        assert abs((1 - margin) - divisor) < 1e-9


@pytest.mark.parametrize("section", ["1", "2", "3", "4", "5", "6", "7", "8"])
def test_every_figure_row_names_its_source_and_a_golden_row_names_nothing_else(section):
    """A row with a figure has a source. A golden row is cited as exactly
    "Shovel golden norm": no course, code or page."""
    for row in _rows(_sections(NORMS)[section]):
        if len(row) < 3 or not re.search(r"\d", row[1]):
            continue
        assert row[2], f"section {section}: a figure with no source: {row}"
        if "golden" in row[2].lower():
            assert row[2] == "Shovel golden norm", f"section {section}: {row[2]}"


@pytest.mark.parametrize("path", [MAP, NORMS])
def test_no_money_figure_sits_in_the_prose_without_a_table_source(path):
    """Outside the tables the files carry no price: a figure in money (SAR,
    AED, USD or the course's cu) lives only in a table row beside its source."""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("|"):
            continue
        assert not re.search(r"\b(?:SAR|AED|USD|US\$)\s?\d|\d[\d,.]*\s?cu\b", line), (
            f"{path.name}: a money figure in the prose: {line.strip()}"
        )
