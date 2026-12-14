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
import sys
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


# --- R21: where the source offers options, the row lists them and the user chooses ---

_DASH_RANGE = re.compile(r"\d[\d,.]*\s*%?\s*(?:to|-|–|—)\s*\d")
_BAND = re.compile(r"\b(?:low|mid|high)\b", re.IGNORECASE)
_MONEY_OR_SHARE = re.compile(r"\b(?:SAR|AED|USD|cu)\b|US\$|%")
# a figure, not the digit of a unit such as m2 or m3
_NUMBER = re.compile(r"(?<![A-Za-z\d])\d[\d,]*(?:\.\d+)?(?![A-Za-z\d])")
_SPEAKS_OF_A_PRICE = re.compile(r"\b(?:rate|price)\b", re.IGNORECASE)
_USER_CHOOSES = re.compile(r"\bthe user chooses\b", re.IGNORECASE)


def _words(text: str) -> set:
    return set(re.findall(r"[a-z]+", text.lower()))


def _declared_references() -> list:
    """The market rate references the norms file declares in its own prose
    ("the market rate reference for the project's country (today: a / b)")."""
    found = re.search(r"market rate reference for the project's country \(today: ([^)]*)\)", _flat(NORMS))
    assert found, "the norms file no longer declares its market rate reference"
    return [name.strip() for name in found.group(1).split("/") if name.strip()]


def _reference_rows(reference: str) -> list:
    """(first cell, offers options) for each table row of a reference file.
    A row offers options when a cell holds a range, or when it carries two or
    more figures under a header whose figure columns are not periods ("Per day",
    "Per month": one figure for each period is not a choice)."""
    path = ROOT / "docs" / "knowledge" / f"{reference}.md"
    rows, header = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            header = None
            continue
        if set(line) <= set("|-: "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
            continue
        figures = [i for i, c in enumerate(cells[1:], 1) if re.fullmatch(r"[\d,.]+", c)]
        periods = all(i < len(header) and header[i].lower().startswith("per ") for i in figures)
        offers = any(_DASH_RANGE.search(c) for c in cells[1:]) or (len(figures) >= 2 and not periods)
        rows.append((cells[0], offers))
    return rows


def _offers_options(source: str, references: dict) -> bool:
    """A source offers options when it states a range or a band (low, mid or
    high), or names a reference row that offers options. The row named is the
    reference row that shares the most words with the source."""
    if _DASH_RANGE.search(source) or _BAND.search(source):
        return True
    for reference, rows in references.items():
        if reference not in source:
            continue
        said = _words(source.replace(reference, " ")) - {"row", "line", "the", "a", "of", "and"}
        best = max(rows, key=lambda r: len(_words(r[0]) & said), default=None)
        if best is not None and _words(best[0]) & said and best[1]:
            return True
    return False


def _picks(row: list, references: dict) -> bool:
    """A row picks when its source offers options and its value names a single
    figure (a price or a percentage), or names none but speaks of a rate or a
    price without leaving the choice to the user."""
    if len(row) < 3 or row[2] == "Shovel golden norm":
        return False
    if not _offers_options(row[2], references):
        return False
    value = row[1]
    if _MONEY_OR_SHARE.search(value):
        return len(_NUMBER.findall(value)) < 2
    return bool(_SPEAKS_OF_A_PRICE.search(value)) and not _USER_CHOOSES.search(value)


def test_the_norms_file_has_numbered_sections():
    assert len(_sections(NORMS)) >= 2


@pytest.mark.parametrize("section", sorted(_sections(NORMS)))
def test_no_norms_row_picks_one_figure_out_of_the_options_its_source_gives(section):
    """R21: where the source gives a range, low, mid and high, or grades, the
    row lists them and the user chooses; it never names one of them."""
    references = {name: _reference_rows(name) for name in _declared_references()}
    picking = [r for r in _rows(_sections(NORMS)[section]) if _picks(r, references)]
    assert not picking, f"section {section}: a row picks one figure: {picking}"


_MADE_UP = {
    "ref_a": [
        ("rebar", True),
        ("insulation waterproofing", True),
        ("crane mobile", False),
        ("crane operator", True),
    ]
}


@pytest.mark.parametrize(
    "value,source,picks",
    [
        ("SAR 3,200 a tonne", "ref_a, rebar row", True),
        ("SAR 3,200 a tonne (listed, the user chooses)", "ref_a, rebar line", True),
        ("market rate: low, mid and high listed, the user chooses", "ref_a, rebar row", False),
        ("market rate", "ref_a, insulation and waterproofing row", True),
        ("SAR 120 a m2", "ref_a, waterproofing row", True),
        ("market monthly rate for a mobile crane", "ref_a, mobile crane row", False),
        ("market day rate", "ref_a, crane operator row", True),
        ("7%", "norms, waste allowance 5-10%", True),
        ("5% to 10%: both ends listed, the user chooses", "norms, waste allowance 5 to 10%", False),
        ("SAR 370 a tonne", "ref_b, cement 320 — 420 a tonne", True),
        ("SAR 320 to 420 a tonne: the range listed, the user chooses", "ref_b, cement 320 — 420", False),
        ("SAR 31 an hour", "ref_a, fixer mid SAR 295 a day", True),
        ("SAR 37,500 a month", "ref_a, crane mobile row", False),
        ("1.25", "formula excavation_volume", False),
        ("50 kg", "ref_a, rebar row", False),
    ],
)
def test_the_pick_rule_tells_a_pick_from_a_list(value, source, picks):
    """The rule itself, on rows made up here: a single figure out of a range,
    a band or a reference row with options is a pick, whatever words go with
    it; a figure from a row with no options, or a figure that is not a price,
    is not."""
    assert _picks(["Item", value, source], _MADE_UP) is picks


@pytest.mark.parametrize(
    "header,row,offers",
    [
        ("| Trade | Helper | Skilled | Master |", "| carpenter | 220 | 310 | 420 |", True),
        ("| Item | Low | Mid | High |", "| rebar | 2,800 | 3,200 | 3,900 |", True),
        ("| Material | Unit | Price range |", "| cement | /tonne | 320 — 420 |", True),
        ("| Equipment | Per day | Per week | Per month |", "| crane | 2,500 | 12,500 | 37,500 |", False),
        ("| Item | Unit | Price |", "| bag | /bag | 18 |", False),
    ],
)
def test_a_reference_row_offers_options_by_its_own_table(tmp_path, monkeypatch, header, row, offers):
    """Grades, bands and ranges offer the user a choice; one figure for each
    period, or one figure alone, does not."""
    knowledge = tmp_path / "docs" / "knowledge"
    knowledge.mkdir(parents=True)
    (knowledge / "ref_t.md").write_text(f"{header}\n|---|---|---|---|\n{row}\n", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "ROOT", tmp_path)
    assert _reference_rows("ref_t")[0][1] is offers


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
