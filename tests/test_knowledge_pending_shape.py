"""Shape rules for the unapproved teaching files in docs/knowledge_pending/.

Every rule here is structural: it reads tables and the "Read this first"
preamble of each pending file, and never names a file, a task, or a figure.
A changed figure, unit or basis cell must turn one of these tests red.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

PENDING_DIR = Path(__file__).resolve().parents[1] / "docs" / "knowledge_pending"

BASIS_COLUMNS = ("Unit", "Kind of work", "Kind of figure", "Man-day hours")
FACTOR_SLACK = 0.06  # both rates are printed rounded; allow the rounding range plus this


def _is_table_line(line: str) -> bool:
    return line.lstrip().startswith("|")


def _split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _is_separator_row(cells: list[str]) -> bool:
    return all(cell and set(cell) <= set(":- ") and "-" in cell for cell in cells)


def _parse_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    tables: list[tuple[list[str], list[list[str]]]] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if _is_table_line(lines[i]):
            block = []
            while i < len(lines) and _is_table_line(lines[i]):
                block.append(lines[i])
                i += 1
            rows = [_split_row(line) for line in block]
            header, rest = rows[0], rows[1:]
            data = [row for row in rest if not _is_separator_row(row)]
            tables.append((header, data))
        else:
            i += 1
    return tables


def _preamble(text: str) -> str:
    """Everything before the first table: the 'Read this first' section."""
    out = []
    for line in text.splitlines():
        if _is_table_line(line):
            break
        out.append(line)
    return "\n".join(out)


def _as_number(cell: str) -> float | None:
    try:
        return float(cell.replace(",", ""))
    except ValueError:
        return None


def _decimals(cell: str) -> int:
    cell = cell.replace(",", "")
    return len(cell.split(".", 1)[1]) if "." in cell else 0


def _declared_markers(text: str, tables) -> set[str]:
    """Marker phrases the file declares: quoted in the preamble AND used as a
    full table cell in the same file. Read from the file, never listed here."""
    quoted = {m.strip() for m in re.findall(r'"([^"]+)"', _preamble(text))}
    cells = {cell for _, data in tables for row in data for cell in row}
    return {m for m in quoted if m in cells}


def _figure_column_indexes(header: list[str], data: list[list[str]]) -> set[int]:
    """A column is a figure column when at least one data cell is a number and
    at least half of its cells are numbers. Detected from the cells only."""
    indexes = set()
    for col in range(len(header)):
        vals = [row[col] for row in data if col < len(row)]
        if not vals:
            continue
        numeric = sum(1 for v in vals if _as_number(v) is not None)
        if numeric > 0 and numeric * 2 >= len(vals):
            indexes.add(col)
    return indexes


_TABLE_FILES: dict[Path, list[tuple[list[str], list[list[str]]]]] = {}
for _path in sorted(PENDING_DIR.glob("*.md")):
    _tables = _parse_tables(_path.read_text(encoding="utf-8"))
    if _tables:
        _TABLE_FILES[_path] = _tables

assert _TABLE_FILES, "no pending knowledge files with tables found"


def test_every_data_row_matches_its_header_width():
    bad = []
    for path, tables in _TABLE_FILES.items():
        for header, data in tables:
            for row in data:
                if len(row) != len(header):
                    bad.append((path.name, header[0] if header else "?", row))
    assert not bad, f"rows with a cell count != header: {bad}"
    assert len(_TABLE_FILES) >= 2, "rule must cover at least two files"


def test_basis_columns_are_never_empty():
    covered = set()
    bad = []
    for path, tables in _TABLE_FILES.items():
        for header, data in tables:
            for name in BASIS_COLUMNS:
                if name not in header:
                    continue
                covered.add(path.name)
                col = header.index(name)
                for row in data:
                    if col >= len(row) or not row[col]:
                        bad.append((path.name, name, row))
    assert not bad, f"empty basis cells: {bad}"
    assert len(covered) >= 2, f"basis rule must cover at least two files, got {covered}"


def test_figure_cells_are_numbers_or_declared_markers():
    covered = set()
    bad = []
    for path, tables in _TABLE_FILES.items():
        text = path.read_text(encoding="utf-8")
        for header, data in tables:
            markers = _declared_markers(text, [(header, data)])
            figure_cols = _figure_column_indexes(header, data)
            if not figure_cols:
                continue
            covered.add(path.name)
            for row in data:
                for col in figure_cols:
                    if col >= len(row):
                        continue  # width rule reports this
                    cell = row[col]
                    if _as_number(cell) is None and cell not in markers:
                        bad.append((path.name, header[col], cell))
    assert not bad, f"figure cells that are neither numbers nor declared markers: {bad}"
    assert len(covered) >= 2, f"figure rule must cover at least two files, got {covered}"


def test_factor_agrees_with_achieved_over_budget():
    covered = set()
    bad = []
    for path, tables in _TABLE_FILES.items():
        for header, data in tables:
            if not all(name in header for name in ("Budget", "Achieved", "Factor")):
                continue
            covered.add(path.name)
            bi, ai, fi = header.index("Budget"), header.index("Achieved"), header.index("Factor")
            for row in data:
                if max(bi, ai, fi) >= len(row):
                    continue  # width rule reports this
                budget = _as_number(row[bi])
                achieved = _as_number(row[ai])
                factor = _as_number(row[fi])
                if budget is None or achieved is None or factor is None:
                    continue  # marker cells are the figure rule's job
                b_half = 0.5 * 10 ** -_decimals(row[bi])
                a_half = 0.5 * 10 ** -_decimals(row[ai])
                hi_budget = budget + b_half
                lo_budget = budget - b_half
                if hi_budget <= 0 or lo_budget <= 0:
                    continue
                lo = (achieved - a_half) / hi_budget - FACTOR_SLACK
                hi = (achieved + a_half) / lo_budget + FACTOR_SLACK
                if not lo <= factor <= hi:
                    bad.append((path.name, row[bi], row[ai], row[fi]))
    assert not bad, f"Factor outside the rounding range of Achieved / Budget: {bad}"
    assert covered, "no file with Budget/Achieved/Factor was checked"
