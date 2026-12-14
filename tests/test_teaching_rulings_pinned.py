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


# --- R21: a row that has options lists them and leaves the choice to the user ---

_RANGE = re.compile(r"\d[\d,.]*\s*%?\s+to\s+\d")
_BAND = re.compile(r"\b(?:low|mid|high)\b", re.IGNORECASE)
_LISTED = re.compile(r"\blisted\b.*\bthe user chooses\b", re.IGNORECASE)


def _declared_references() -> list:
    """The market rate references the norms file declares in its own prose
    ("the market rate reference for the project's country (today: a / b)")."""
    found = re.search(r"market rate reference for the project's country \(today: ([^)]*)\)", _flat(NORMS))
    assert found, "the norms file no longer declares its market rate reference"
    return [name.strip() for name in found.group(1).split("/") if name.strip()]


def _banded_rows(reference: str) -> list:
    """First cells of the reference's table rows that sit under a header with
    Low, Mid and High columns: the rows that offer the user three figures."""
    path = ROOT / "docs" / "knowledge" / f"{reference}.md"
    names, banded = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            banded = False
            continue
        cells = [c.strip().lower() for c in line.strip().strip("|").split("|")]
        if set(line) <= set("|-: "):
            continue
        if {"low", "mid", "high"} <= set(cells):
            banded = True
            continue
        if banded:
            names.append(cells[0])
    return names


def _offers_options(source: str, references: dict) -> bool:
    """A source offers options when it states a range, names a band (low, mid
    or high), or points at a reference row that carries low, mid and high."""
    if _RANGE.search(source) or _BAND.search(source):
        return True
    for reference, rows in references.items():
        if reference not in source:
            continue
        named = re.search(r",\s*([^,()]+?)\s+row\b", source)
        if named and any(set(named.group(1).lower().split()) <= set(row.split()) for row in rows):
            return True
    return False


def _picks(row: list, references: dict) -> bool:
    """A row picks when its source offers options and its value does not say
    they are listed and the user chooses."""
    if len(row) < 3 or row[2] == "Shovel golden norm":
        return False
    return _offers_options(row[2], references) and not _LISTED.search(row[1])


@pytest.mark.parametrize("section", ["1", "2", "3", "4", "5", "6", "7", "8"])
def test_no_norms_row_picks_one_figure_out_of_the_options_its_source_gives(section):
    """R21: where the source gives a range or low, mid and high, the row lists
    them and the user chooses; it never names one of them as the figure."""
    references = {name: _banded_rows(name) for name in _declared_references()}
    picking = [r for r in _rows(_sections(NORMS)[section]) if _picks(r, references)]
    assert not picking, f"section {section}: a row picks one figure: {picking}"


@pytest.mark.parametrize(
    "value,source,picks",
    [
        ("SAR 3,200 a tonne", "ref_a, rebar row", True),
        ("market rate: low, mid and high listed, the user chooses", "ref_a, rebar row", False),
        ("7%", "norms, waste allowance 5 to 10%", True),
        ("5% to 10%: both ends listed, the user chooses", "norms, waste allowance 5 to 10%", False),
        ("SAR 31 an hour", "ref_a, fixer mid SAR 295 a day", True),
        ("SAR 2,500 a day", "ref_a, plant row", False),
        ("1.25", "formula excavation_volume", False),
    ],
)
def test_the_pick_rule_tells_a_pick_from_a_list(value, source, picks):
    """The rule itself, on rows made up here: a range, a band or a banded
    reference row makes a single figure a pick; a row with no options does not."""
    references = {"ref_a": ["rebar", "insulation waterproofing"]}
    assert _picks(["Item", value, source], references) is picks


# --- The source map's market price row ---


@pytest.mark.parametrize(
    "part",
    [
        "the project's own priced bill or quotations first",
        "the dated market price file for the project's country",
        "publisher and month",
        "always say the month and the basis",
    ],
)
def test_the_map_keeps_the_market_price_row_and_its_order(part):
    """The map has one row for the market price of a material. It sends the
    model to the project's own bill or quotations before the dated market file,
    and makes it say the month and the basis of the price it uses."""
    rows = [r for r in _rows(MAP.read_text(encoding="utf-8")) if r[0].lower().startswith("market price")]
    assert len(rows) == 1, f"the map has {len(rows)} market price rows"
    place = rows[0][1]
    assert part in place, f"the market price row lost: {part}"
    assert place.index("priced bill or quotations") < place.index("market price file")
