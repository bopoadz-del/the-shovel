"""Count and sum bill rows deterministically, over the derived bill sheet (P-B3).

A question that asks how many bill rows match a description, or for the total
quantity or amount of those rows, is answered here and not by the model adding
whichever row chunks retrieval happened to return. Retrieval gives the top K
chunks, so a sum built from them is short by every matching row that was not
retrieved.

The source is the derived spreadsheet ``bill_derived.derive_bill_sheet``
writes: one sheet per heading path, a banner row holding that path (outer to
inner, joined by ``bill_table_geometry._PATH_SEP``), the canonical columns, any
columns the page printed that map to no canonical field, then ``Check`` and
``Source Page``. Every row of that sheet is read; none is sampled.

An item the page break splits is one item. The extractor starts a new item at
a line that prints a reference, but each page starts fresh, so an item whose
description begins at the foot of one page and whose figures (or the rest of
its description) are printed at the head of the next page comes out as two
rows. :func:`join_page_continuations` puts them back together: a row on the
next page with no reference, directly following the previous page's last row
of the same heading path, where one of the two rows carries no figure, is the
rest of that item.

No word selects a row. The model reads the bill (:func:`read_bill`: its
sections, then a section's rows, each with an id) and names the rows the
question means by id; :func:`aggregate_ids` checks every id, sums the rows
named and states what each section it touched holds that was not named.
Nothing here names a bill, a section, a row or a question.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from app.core import bill_table_geometry as g
from app.core import document_ref
from app.core import row_ids

_LOG = logging.getLogger(__name__)

MEASURE_QUANTITY = "quantity"
MEASURE_AMOUNT = "amount"
MEASURES = (MEASURE_QUANTITY, MEASURE_AMOUNT)

_CANONICAL = {label: name for name, label in g._FIELD_LABELS}
_CHECK_LABEL = "Check"
_PAGE_LABEL = "Source Page"
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass
class SheetRow:
    """One item of the derived sheet, with every page it is printed on."""

    path: tuple[str, ...]
    ref: str
    description: str
    unit: str
    quantity: str
    rate: str
    amount: str
    pages: list[int] = field(default_factory=list)
    #: The sheet of the derived copy the row was read from (from 0); -1 for
    #: a row built without one.
    sheet: int = -1

    def figure(self, measure: str) -> float | None:
        text = self.quantity if measure == MEASURE_QUANTITY else self.amount
        return g.parse_number(text)

    def has_figure(self) -> bool:
        return any(g.parse_number(t) is not None for t in (self.quantity, self.rate, self.amount))


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


_PAGE_RE = re.compile(r"\d+(?:\.0+)?")


def _page(value: Any) -> int | None:
    """The page number a ``Source Page`` cell holds; ``None`` when it holds none.

    A blank or non-numeric cell is a row whose page the sheet did not record,
    not an error, so it is told apart by its text rather than by catching.
    """
    text = "" if value is None else str(value).strip()
    if not _PAGE_RE.fullmatch(text):
        return None
    return int(float(text))


def read_sheet_rows(xlsx_path: str) -> list[SheetRow]:
    """Every row of every sheet of a derived bill workbook, in sheet order.

    ``xlsx_path`` is a stored document: ``bill_derived`` writes the sheet
    through the byte store, which encrypts it when a data key is set, so the
    workbook is read from its plaintext (``file_crypto.open_plaintext``).
    """
    from app.core import file_crypto

    with file_crypto.open_plaintext(xlsx_path) as readable:
        return _read_workbook_rows(readable)


def _read_workbook_rows(xlsx_path: str) -> list[SheetRow]:
    import openpyxl

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    out: list[SheetRow] = []
    try:
        for sheet, ws in enumerate(wb.worksheets):
            path: tuple[str, ...] = ()
            header: list[str] | None = None
            for raw in ws.iter_rows(values_only=True):
                cells = [_cell(v) for v in raw]
                if header is None:
                    if "Description" in cells:
                        header = cells
                    elif any(cells):
                        banner = next(c for c in cells if c)
                        path = tuple(p.strip() for p in banner.split(g._PATH_SEP.strip()) if p.strip())
                    continue
                if not any(cells):
                    continue
                named = dict(zip(header, cells))
                # The extra columns sit between the canonical columns and Check,
                # in the order the pages printed them; the reference is the first.
                extras = [h for h in header if h and h not in _CANONICAL
                          and h not in (_CHECK_LABEL, _PAGE_LABEL)]
                page = _page(named.get(_PAGE_LABEL))
                out.append(SheetRow(
                    path=path,
                    ref=named.get(extras[0], "") if extras else "",
                    description=named.get("Description", ""),
                    unit=named.get("Unit", ""),
                    quantity=named.get("Quantity", ""),
                    rate=named.get("Rate", ""),
                    amount=named.get("Amount", ""),
                    pages=[page] if page is not None else [],
                    sheet=sheet,
                ))
    finally:
        wb.close()
    return out


def join_page_continuations(rows: Sequence[SheetRow]) -> list[SheetRow]:
    """Rejoin each item the page break split into two rows (see module doc)."""
    out: list[SheetRow] = []
    for row in rows:
        prev = out[-1] if out else None
        if (
            prev is not None
            and not row.ref
            and row.path == prev.path
            and row.pages and prev.pages
            and row.pages[0] == prev.pages[-1] + 1
            and not (row.has_figure() and prev.has_figure())
            # A line printing only an amount is a page total: it closes its
            # page, so it is never the first half of an item the break split.
            and not _amount_only(prev)
        ):
            prev.description = " ".join(t for t in (prev.description, row.description) if t)
            for attr in ("unit", "quantity", "rate", "amount"):
                if not getattr(prev, attr):
                    setattr(prev, attr, getattr(row, attr))
            prev.pages.append(row.pages[0])
            continue
        out.append(SheetRow(**{**row.__dict__, "pages": list(row.pages)}))
    return out


ROW_ITEM = "item"
ROW_COLLECTION = "collection"
ROW_REPEAT = "repeat"
ROW_KINDS = (ROW_ITEM, ROW_COLLECTION, ROW_REPEAT)


def _amount_only(row: SheetRow) -> bool:
    """A line that prints an amount and neither a quantity nor a rate: the
    shape of a page or section total, read off the cells, not the words."""
    return (g.parse_number(row.amount) is not None
            and g.parse_number(row.quantity) is None
            and g.parse_number(row.rate) is None)


def _last_place(text: str) -> float:
    """One unit in the last decimal place the amount cell prints: the
    rounding the document itself states for that figure (``1,234.50`` ->
    0.01, ``1,234`` -> 1)."""
    t = (text or "").strip().strip("()-").replace(",", "").replace(" ", "")
    if "." not in t:
        return 1.0
    return 10.0 ** -len(t.split(".", 1)[1])


def _same_figure(a: float, b: float, tol: float) -> bool:
    """``a`` and ``b`` agree within ``tol`` (the binary float error of the
    subtraction itself is not a printed difference)."""
    return abs(a - b) <= tol * (1 + 1e-9)


def row_kinds(
    items: Sequence[SheetRow],
    ranges: dict[str, tuple[int, int]] | None = None,
) -> list[str]:
    """The kind of each row, decided by arithmetic, in the order of ``items``.

    Rows are walked page by page (stable, so the sheet order is kept inside a
    page). A line that prints only an amount is

    * a ``collection`` when that amount equals the sum of the lines it follows
      on its page since the last collection, within one unit of the amount
      cell's own last printed place, and those are at least two lines -- or
      one line, when the document restates the figure as an amount-only line
      on a later page of the same bill (brought forward, or listed on the
      bill's collection page). One line equal to the line above it is also
      what two equal lump sums look like; without that later restatement the
      arithmetic cannot tell them apart, so it stays an item and a sum it
      touches can only come out too high (FAILED), never short of a line and
      still RECONCILED;
    * a ``repeat`` when it equals a collection already read on an earlier page
      of the same bill (a figure brought forward, or a page total listed on
      that bill's collection page; the bill is the one the row is placed in,
      :func:`placed_bills` over ``ranges``). A figure equal to another bill's page total is not
      a repeat of it. A repeat is covered by the next collection of its page,
      as an item is.

    Every other row, and every row with no recorded page, is an ``item``. A
    bill's total is the sum of its items; a collection or a repeat restates
    figures that are already in that sum.
    """
    return _classify(items, ranges)[0]


def _classify(
    items: Sequence[SheetRow],
    ranges: dict[str, tuple[int, int]] | None = None,
) -> tuple[list[str], set[int]]:
    """:func:`row_kinds`, plus the indices of the collections whose covered
    lines all print only an amount: a line that adds up other total lines (the
    page totals a collection page lists), i.e. the total the document prints
    for the pages it lists. It is read off the cells, so an item the read got
    wrong does not hide the total it must be checked against."""
    kinds = [ROW_ITEM] * len(items)
    summaries: set[int] = set()
    restated = _restated_later(items, ranges)
    order = sorted((i for i, r in enumerate(items) if r.pages), key=lambda i: items[i].pages[-1])
    # (amount, tolerance, bills) of the collections on earlier pages
    earlier: list[tuple[float, float, frozenset[str]]] = []
    page: int | None = None
    page_collections: list[tuple[float, float, frozenset[str]]] = []
    covered, lines, totals = 0.0, 0, 0
    for i in order:
        row = items[i]
        if row.pages[-1] != page:
            earlier.extend(page_collections)
            page, page_collections, covered, lines, totals = row.pages[-1], [], 0.0, 0, 0
        amount = g.parse_number(row.amount)
        if amount is None:
            continue
        tol = _last_place(row.amount)
        if _amount_only(row):
            bills = frozenset(placed_bills(row, ranges))
            if (lines >= 2 or (lines == 1 and i in restated)) and _same_figure(
                    amount, covered, tol):
                kinds[i] = ROW_COLLECTION
                if totals == lines:
                    summaries.add(i)
                page_collections.append((amount, tol, bills))
                covered, lines, totals = 0.0, 0, 0
                continue
            if any(b == bills and _same_figure(amount, a, max(t, tol))
                   for a, t, b in earlier):
                kinds[i] = ROW_REPEAT
            totals += 1
        covered += amount
        lines += 1
    return kinds, summaries


def _restated_later(
    items: Sequence[SheetRow],
    ranges: dict[str, tuple[int, int]] | None = None,
) -> set[int]:
    """Indices of amount-only rows whose figure an amount-only row of the same
    bill (:func:`placed_bills`) prints again on a later page, within one unit of
    either cell's last printed place."""
    by_bills: dict[frozenset[str], list[tuple[int, int, float, float]]] = {}
    for i, row in enumerate(items):
        amount = g.parse_number(row.amount)
        if row.pages and amount is not None and _amount_only(row):
            by_bills.setdefault(frozenset(placed_bills(row, ranges)), []).append(
                (i, row.pages[-1], amount, _last_place(row.amount)))
    out: set[int] = set()
    for lines in by_bills.values():
        for i, page, amount, tol in lines:
            if any(p > page and _same_figure(amount, a, max(t, tol))
                   for _j, p, a, t in lines):
                out.add(i)
    return out


STATE_RECONCILED = "RECONCILED"
STATE_FAILED = "FAILED"
STATE_UNCHECKED = "UNCHECKED"
STATE_NOT_PRICED = "NOT_PRICED"


MEMBERSHIP_PAGE_RANGE = "page_range"
MEMBERSHIP_NOT_READ = "not_read"


def bill_page_ranges(meta: dict[str, Any] | None) -> dict[str, tuple[int, int]] | None:
    """Each bill's inclusive page range as the derived copy stores it
    (``bill_states.bills[].pages``, read from the document's own summary
    pages); ``None`` when the copy stores none. A bill label that is a page
    label (part/bill/page) is keyed by its bill part."""
    states = (meta or {}).get("bill_states")
    bills = states.get("bills") if isinstance(states, dict) else None
    if not isinstance(bills, list):
        return None
    out: dict[str, tuple[int, int]] = {}
    for bill in bills:
        pages = bill.get("pages") if isinstance(bill, dict) else None
        if not (isinstance(pages, list) and len(pages) == 2
                and all(isinstance(p, int) and not isinstance(p, bool) for p in pages)):
            continue
        label = str(bill.get("label") or "")
        named = _ASK_BILL_RE.search(label)
        page_label = _PAGE_LABEL_RE.search(label)
        key = (_bill_number(named.group(1)) if named
               else page_label.group(2).upper() if page_label else _bill_number(label))
        if key:
            out[key] = (min(pages), max(pages))
    return out or None


def bill_checks(
    items: Sequence[SheetRow],
    bills: Iterable[str],
    ranges: dict[str, tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """The arithmetic check of each bill in ``bills`` over its own rows.

    ``items`` are the rows after :func:`join_page_continuations`. A row is in a
    bill when its first page lies in the bill's page range (``ranges``, from
    :func:`bill_page_ranges`; :func:`placed_bills`). A heading path is never
    trusted for this: a heading carried down from the bill before names the
    wrong bill. The rows are classified (:func:`row_kinds`) under the same
    placement, so a line is a repeat only of its own bill's total. A bill
    with no range has ``membership`` ``not_read``: nothing is summed and the
    state is ``UNCHECKED``, never a verdict on rows that may not be its own.
    Per bill with a range (``membership`` ``page_range``):

    * ``rows_summed`` -- the bill's item rows that carry an amount, and
      ``items_sum`` their sum; ``rows_without_amount`` -- its item rows that
      carry none (they add nothing; they are reported, not guessed);
    * ``rows_without_page`` -- the sheet's item rows that record no page and
      that no path places in an unranged bill: they cannot be placed in any
      ranged bill, so they are in no bill's sum, and this names them instead
      of letting a bill total silently lose them;
    * ``printed_total`` -- the bill's own total line, found by arithmetic: a
      collection whose covered lines all print only an amount (the page
      totals a collection page lists), the last such line of the bill by
      page. No word of the line is read;
    * ``state`` -- ``NOT_PRICED`` when the bill has item rows and not one of
      them prints a rate or an amount: the document prints no item prices for
      this bill, so there is nothing to add up and nothing lost in the read
      (any printed total is still reported). Otherwise ``UNCHECKED`` when the
      bill prints no such line, ``RECONCILED`` when ``items_sum`` equals it
      within one unit of the printed total's own last place, ``FAILED``
      otherwise.

    The sum of a bill that does not reconcile is never stated as the bill's
    total: the state goes with it.
    """
    kinds, summaries = _classify(items, ranges)
    unplaced = sum(1 for row, kind in zip(items, kinds)
                   if kind == ROW_ITEM and not row.pages and not placed_bills(row, ranges))
    out: list[dict[str, Any]] = []
    for bill in sorted({_bill_number(b) for b in bills}):
        span = (ranges or {}).get(bill)
        if span is None:
            out.append({"bill": bill, "membership": MEMBERSHIP_NOT_READ, "rows_summed": 0,
                        "rows_without_amount": 0, "rows_without_page": 0,
                        "items_sum": None, "printed_total": None,
                        "printed_page": None, "state": STATE_UNCHECKED})
            continue
        mine = [i for i, row in enumerate(items) if bill in placed_bills(row, ranges)]
        item_rows = [items[i] for i in mine if kinds[i] == ROW_ITEM]
        amounts = [g.parse_number(row.amount) for row in item_rows]
        priced = any(g.parse_number(row.rate) is not None or a is not None
                     for row, a in zip(item_rows, amounts))
        summed = [a for a in amounts if a is not None]
        total = sum(summed)
        lines = sorted((i for i in mine if i in summaries), key=lambda i: items[i].pages[-1])
        check: dict[str, Any] = {
            "bill": bill,
            "membership": MEMBERSHIP_PAGE_RANGE,
            "rows_summed": len(summed),
            "rows_without_amount": len(amounts) - len(summed),
            "rows_without_page": unplaced,
            "items_sum": total,
            "printed_total": None,
            "printed_page": None,
            "state": STATE_UNCHECKED,
        }
        if lines:
            line = items[lines[-1]]
            printed = g.parse_number(line.amount)
            check["printed_total"] = printed
            check["printed_page"] = line.pages[-1]
            check["state"] = (STATE_RECONCILED if _same_figure(total, printed, _last_place(line.amount))
                              else STATE_FAILED)
        if item_rows and not priced:
            check["state"] = STATE_NOT_PRICED
        out.append(check)
    return out



#: A bill named in an ask: "Bill No. <n>", "bill <n>", "Bill Number <n><a>".
#: A bill number may be grouped like any other number (``Bill No. 1,313``), so
#: the groups are part of the number and never a second bill.
_ASK_BILL_RE = re.compile(
    r"\bbill\s*(?:no\.?|number|#)?\s*(\d{1,3}(?:,\d{3})+[a-z]?|\d+[a-z]?)\b", re.IGNORECASE,
)
#: A bill named by the document's own page label: "Page D/13/2", "D/13/10".
_PAGE_LABEL_RE = re.compile(r"\b([A-Za-z]{1,4})\s*/\s*(\d{1,3}[a-z]?)\s*/\s*\d{1,4}\b")

def _bill_number(text: str) -> str:
    """A bill number as the ask or the heading prints it, its groups joined:
    ``1,313`` and ``1313`` are one bill."""
    return (text or "").replace(",", "").replace(" ", "").upper()


def row_bills(row: SheetRow) -> set[str]:
    """The bill numbers the row's own path names.

    A bill heading (``Bill No. <n> - ...``) or the document's page label
    (``D/13/2``: part, bill, page) printed in one of the row's own heading
    levels. A path that names no bill names none.
    """
    return set().union(*(_level_bills(level) for level in row.path))


def _level_bills(level: str) -> set[str]:
    """The bill numbers one heading level prints (:func:`row_bills`)."""
    found = {_bill_number(m.group(1)) for m in _ASK_BILL_RE.finditer(level or "")}
    found |= {m.group(2).upper() for m in _PAGE_LABEL_RE.finditer(level or "")}
    return found


def placed_bills(row: SheetRow, ranges: dict[str, tuple[int, int]] | None = None) -> set[str]:
    """The bills the row belongs to, one rule for every reader of a bill.

    A bill with a stored page range (``ranges``, :func:`bill_page_ranges`)
    holds the rows whose FIRST page lies in it; its number printed in a
    row's path is not read, because a heading carried down from the bill
    before names the wrong bill. A bill with no stored range is read from the
    row's own path (:func:`row_bills`). A row with no recorded page is in no
    ranged bill; :func:`bill_checks` counts it as ``rows_without_page``.
    """
    ranges = ranges or {}
    found = row_bills(row) - set(ranges)
    if row.pages:
        first = row.pages[0]
        found |= {bill for bill, (low, high) in ranges.items() if low <= first <= high}
    return found


# ── sections, row ids, the read and the sum over named rows ──────────────────
#
# Code never decides which rows a question means. The model reads a section's
# rows (:func:`read_bill`) and names the ones it wants by id; code checks that
# every id exists, sums the rows named, and states what each section touched
# holds that was NOT named (:func:`aggregate_ids`), so a short selection shows.

#: Lines in one page of a read, row ids and the refusal wording are shared
#: with every row-by-row table tool (:mod:`app.core.row_ids`). A repeat is
#: found on the row an id resolves to (:func:`aggregate_ids`), not on its text.
READ_PAGE_LINES = row_ids.READ_PAGE_LINES
_ROW_ID_RE = row_ids.ROW_ID_RE
_READ_TOOL = "bill_rows_read"
_REFUSALS = row_ids.refusals("bill", "section", _READ_TOOL)
REREAD = _REFUSALS["reread"]
UNKNOWN_ID = _REFUSALS["unknown"]
NOT_AN_ID = _REFUSALS["not_an_id"]
NO_IDS = _REFUSALS["no_ids"]
OTHER_BILL = ("this id is of another bill than the document_id given; pass that bill's "
              "document_id, or leave document_id out")
SAME_BILL = ("this bill is in more than one document of the project; pass the document_id "
             "of the one you read")


@dataclass
class Section:
    """One sheet of the derived copy, read as the document prints it: its
    heading path and its rows (indices into the joined rows), in order."""

    number: int
    path: tuple[str, ...]
    rows: list[int]


def sections(items: Sequence[SheetRow]) -> list[Section]:
    """The sections of ``items`` (rows after :func:`join_page_continuations`),
    numbered from 1 in sheet order. A section is one sheet of the copy, or,
    for rows that record no sheet, one run of rows under one heading path."""
    out: list[Section] = []
    key: tuple[int, tuple[str, ...]] | None = None
    for i, row in enumerate(items):
        here = (row.sheet, row.path) if row.sheet < 0 else (row.sheet, ())
        if here != key:
            out.append(Section(number=len(out) + 1, path=row.path, rows=[]))
            key = here
        out[-1].rows.append(i)
    return out


def bill_fingerprint(items: Sequence[SheetRow]) -> str:
    """Six hex digits over every row of the copy (section, path, cells and
    pages): two reads of the same copy give the same fingerprint, a copy
    derived again with any cell changed gives another."""
    return row_ids.fingerprint([[r.sheet, list(r.path), r.ref, r.description, r.unit,
                                 r.quantity, r.rate, r.amount, r.pages] for r in items])


def _pages_text(pages: Sequence[int]) -> str:
    if not pages:
        return "p.-"
    low, high = min(pages), max(pages)
    return f"p.{low}" if low == high else f"p.{low}-{high}"


_page_of = row_ids.page_of
_echoed = row_ids.echoed


def _next_page(page: int, count: int, section: int | None, keep: str = "") -> str:
    return row_ids.next_page(_READ_TOOL, page, count, "section", section, keep)


def read_index(
    items: Sequence[SheetRow],
    ranges: dict[str, tuple[int, int]] | None = None,
    page: int = 1,
    head: Any = None,
) -> dict[str, Any]:
    """The bill's sections, one line each, paged: number, pages, how many
    items and how many total lines (collection or repeat, :func:`row_kinds`)
    it holds, and the kind of its last line -- a section whose last line is a
    collection or a repeat ends by carrying its figure on, read by arithmetic,
    not by its words. The heading is printed once: each line prints only the
    heading levels that differ from the section before it (``depth`` says how
    many outer levels it shares), and the first line of a page prints all of
    them, so a page reads on its own. Each ranged bill's check
    (:func:`bill_checks`) is sent once, ahead of the sections: on page 1, and
    over the following pages when the checks do not fit one."""
    kinds = row_kinds(items, ranges)
    secs = sections(items)
    lines: list[dict[str, Any]] = []
    for sec in secs:
        rows = [items[i] for i in sec.rows]
        sec_kinds = [kinds[i] for i in sec.rows]
        pages = sorted({p for r in rows for p in r.pages})
        lines.append({
            "section": sec.number,
            "path": row_ids.headed(sec.path),
            "pages": _pages_text(pages),
            "items": sum(1 for k in sec_kinds if k == ROW_ITEM),
            "total_lines": sum(1 for k in sec_kinds if k != ROW_ITEM),
            "last_line": sec_kinds[-1] if sec_kinds else None,
        })
    checks = bill_checks(items, sorted(ranges or {}), ranges)

    def printed(line: dict[str, Any], before: dict[str, Any] | None) -> dict[str, Any]:
        if "section" not in line:
            return line
        # Levels are compared as the bill holds them, and printed bounded.
        path = secs[line["section"] - 1].path
        depth = 0
        if before is not None and "section" in before:
            prev = secs[before["section"] - 1].path
            depth = next((d for d, (a, b) in enumerate(zip(path, prev)) if a != b),
                         min(len(path), len(prev)))
        out = {k: v for k, v in line.items() if k != "path"}
        return {**out, "depth": depth, "heading": line["path"][depth:]}

    paged, page, count = _page_of([*checks, *lines], page, head=head, printed=printed)
    shown = [x for x in paged if "section" in x]
    checked = [x for x in paged if "section" not in x]
    out: dict[str, Any] = {
        "bill": bill_fingerprint(items),
        "sections_total": len(secs),
        "page": page,
        "pages": count,
        "sections": shown,
        "next": _next_page(page, count, None),
    }
    if checked or page == 1:
        out["bill_checks"] = checked
    return out


def _row_line(row_id: str, row: SheetRow, kind: str) -> str:
    cells = (row_id, row.ref, _pages_text(row.pages), row.description, row.unit,
             row.quantity, row.rate, row.amount, kind)
    return " | ".join(c if c else "-" for c in cells)


ROW_COLUMNS = "id | ref | page | description | unit | quantity | rate | amount | kind"

ROW_TOO_LARGE = "row_too_large"


def _row_page(rows: Sequence[tuple[str, SheetRow, str]], page: int, fixed: Any,
              head: Any) -> dict[str, Any]:
    """A page of ``(id, row, kind)`` as ``rows`` lines. A bill line ends in its
    figures, so one too long for any page is never cut: it keeps its place in
    the paging and is listed in ``refused`` with none of its cells."""
    room = row_ids.room_beside(fixed, head)
    entries: list[Any] = []
    for rid, row, kind in rows:
        line = _row_line(rid, row, kind)
        if row_ids.cost(line) > room:
            line = {"id": rid, "source_pages": _pages_text(row.pages), "reason": ROW_TOO_LARGE,
                    "error": f"this row is {len(line)} characters long, more than one reply "
                             "holds; none of it is shown, so no figure of it is read here"}
        entries.append(line)
    shown, page, count = _page_of(entries, page, fixed, head)
    refused = [e for e in shown if not isinstance(e, str)]
    return {"page": page, "pages": count, **({"refused": refused} if refused else {}),
            "rows": [e for e in shown if isinstance(e, str)]}


def read_section(
    items: Sequence[SheetRow],
    section: int,
    ranges: dict[str, tuple[int, int]] | None = None,
    page: int = 1,
    head: Any = None,
) -> dict[str, Any]:
    """One section's rows, in sheet order, paged: the heading path once, then
    one line per row (:data:`ROW_COLUMNS`). Every row is printed where it
    stands, a total line too, with its kind (item, collection, repeat), so a
    section that carries its total to a collection page shows it. A section
    number the bill does not have is an error naming how many it has."""
    secs = sections(items)
    if not 1 <= section <= len(secs):
        return {"status": "error",
                "error": f"this bill has sections 1 to {len(secs)}; section {section} is not one of them"}
    fp = bill_fingerprint(items)
    kinds = row_kinds(items, ranges)
    sec = secs[section - 1]
    lines = [(f"{fp}-{section}.{n}", items[i], kinds[i])
             for n, i in enumerate(sec.rows, start=1)]
    heading = row_ids.headed(sec.path)
    paged = _row_page(lines, page, [heading, ROW_COLUMNS], head)
    return {
        "status": "success",
        "bill": fp,
        "section": section,
        "heading": heading,
        "rows_total": len(lines),
        "columns": ROW_COLUMNS,
        **paged,
        "next": _next_page(paged["page"], paged["pages"], section),
    }


def _row_cells(row: SheetRow) -> tuple[str, ...]:
    """The cells of a row the read prints, as text: what a find matches on."""
    return (row.ref, row.description, row.unit, row.quantity, row.rate, row.amount)


#: The headings a text search names, and the sections listed under each.
HEADINGS_NAMED, SECTIONS_NAMED = 10, 12

#: The share of a reply the headings named may take, as serialised: the rows
#: that match are what was asked for, so the headings never push them out.
HEADINGS_ROOM = (row_ids.PAGE_CHARS - row_ids.RESERVE_CHARS) // 4


def _headed_by(secs: Sequence[Section], needle: str, section: int | None) -> dict[str, Any]:
    """The headings that print ``needle`` and the sections under each. A bill
    often prints the item in the heading and only its depth or size in the
    row, so rows alone would read as "the bill does not have it". Facts only:
    no row is chosen by them; empty when no heading prints the text. As many
    are named as :data:`HEADINGS_ROOM` holds; ``headings_total`` counts all."""
    held: dict[str, list[int]] = {}
    for s, sec in enumerate(secs, start=1):
        if section is None or s == section:
            for level in dict.fromkeys(str(h) for h in sec.path):
                if needle in level.casefold():
                    held.setdefault(level, []).append(s)
    if not held:
        return {}
    named = [{"heading": _echoed(level), "sections": found[:SECTIONS_NAMED], "sections_total": len(found)}
             for level, found in list(held.items())[:HEADINGS_NAMED]]
    while len(named) > 1 and 3 * len(json.dumps(named, default=str)) > HEADINGS_ROOM:
        named.pop()
    return {"headings_total": len(held), "headings_with_the_text": named}


def find_rows(
    items: Sequence[SheetRow],
    text: str,
    ranges: dict[str, tuple[int, int]] | None = None,
    section: int | None = None,
    page: int = 1,
    head: Any = None,
) -> dict[str, Any]:
    """The rows one of whose own cells contains ``text`` (plain containment,
    case folded, whitespace as written), over the whole bill or one section:
    one line per row (:data:`ROW_COLUMNS`), paged, with the same ids
    :func:`read_section` prints, so the ids go straight to
    :func:`aggregate_ids`. Nothing but containment decides a match: no word
    list, no likeness score. No match is a success with ``matches_total: 0``
    -- that the bill holds no such row is an answer, not an error. The rows
    are matched on their own cells; the headings that print the text are named
    beside them (:func:`_headed_by`)."""
    needle = str(text or "").strip().casefold()
    if not needle:
        return {"status": "error", "error": "text must be words the bill itself prints"}
    fp = bill_fingerprint(items)
    kinds = row_kinds(items, ranges)
    secs = sections(items)
    if section is not None and not 1 <= section <= len(secs):
        return {"status": "error",
                "error": f"this bill has sections 1 to {len(secs)}; section {section} is not one of them"}
    matches = [
        (f"{fp}-{s}.{n}", items[i], kinds[i])
        for s, sec in enumerate(secs, start=1)
        if section is None or s == section
        for n, i in enumerate(sec.rows, start=1)
        if any(needle in str(c).casefold() for c in _row_cells(items[i]) if c)
    ]
    headed = _headed_by(secs, needle, section)
    paged = _row_page(matches, page, [_echoed(text), ROW_COLUMNS, headed], head)
    return {
        "status": "success",
        "bill": fp,
        "text": _echoed(str(text).strip()),
        "section": section,
        "matches_total": len(matches),
        **headed,
        "columns": ROW_COLUMNS,
        **paged,
        "next": _next_page(paged["page"], paged["pages"], section, "text"),
    }


def read_bill(
    items: Sequence[SheetRow],
    ranges: dict[str, tuple[int, int]] | None = None,
    section: int | None = None,
    page: int = 1,
    text: str | None = None,
    head: Any = None,
) -> dict[str, Any]:
    """:func:`find_rows` with ``text``, :func:`read_index` without ``section``,
    :func:`read_section` with it."""
    if text is not None:
        return find_rows(items, text, ranges, section, page, head)
    if section is None:
        return {"status": "success", **read_index(items, ranges, page, head)}
    return read_section(items, section, ranges, page, head)


def aggregate_ids(
    rows: Sequence[SheetRow],
    row_ids: Iterable[str],
    *,
    measure: str = MEASURE_QUANTITY,
    ranges: dict[str, tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Count and sum the rows named by id (:func:`read_section` gives the ids).

    Code checks and states; it never chooses a row:

    * an id that is malformed, names no row, or was given before the bill was
      derived again is refused BY ID in ``refused`` with what to do; it is
      never matched to another row;
    * an id naming a row already named counts once and is listed in
      ``repeated`` (compared by the row it resolves to);
    * a collection or repeat line named is listed in ``not_items`` and not
      summed (a total line restates figures already in the items);
    * the sum is made by :func:`_measure_totals` (per unit), with
      ``other_measure`` over the same rows;
    * for every section an id falls in, ``not_named`` states the items that
      section holds and that were not named: count, the measure's total per
      unit and the amount total -- a short selection shows;
    * ``bill_checks`` checks each bill a named row is placed in.

    No valid id gives ``status: error`` with words the model can act on, never
    a silent count of 0.
    """
    if measure not in MEASURES:
        raise ValueError(f"measure must be one of {MEASURES}")
    items = join_page_continuations(rows)
    fp = bill_fingerprint(items)
    secs = sections(items)
    kinds = row_kinds(items, ranges)
    refused: list[dict[str, str]] = []
    repeated: list[str] = []
    seen: dict[int, str] = {}
    for raw in row_ids:
        rid = str(raw or "").strip()
        m = _ROW_ID_RE.fullmatch(rid)
        if not m:
            refused.append({"id": rid, "reason": NOT_AN_ID})
            continue
        if m.group(1) != fp:
            refused.append({"id": rid, "reason": REREAD})
            continue
        s, r = int(m.group(2)), int(m.group(3))
        if not (1 <= s <= len(secs) and 1 <= r <= len(secs[s - 1].rows)):
            refused.append({"id": rid, "reason": UNKNOWN_ID})
            continue
        row = secs[s - 1].rows[r - 1]
        if row in seen:
            repeated.append(rid)
            continue
        seen[row] = rid
    if not seen:
        return {"status": "error", "error": NO_IDS, "bill": fp, "refused": refused}
    named = set(seen)
    chosen = [(rid, i) for i, rid in seen.items() if kinds[i] == ROW_ITEM]
    selected = [items[i] for _rid, i in chosen]
    not_items = [{"id": rid, "ref": items[i].ref, "pages": items[i].pages,
                  "section": list(items[i].path),
                  "description": items[i].description, "kind": kinds[i],
                  "amount": g.parse_number(items[i].amount)}
                 for i, rid in seen.items() if kinds[i] != ROW_ITEM]
    touched = sorted({s for s, sec in enumerate(secs, start=1) if named & set(sec.rows)})
    not_named = []
    for s in touched:
        sec = secs[s - 1]
        rest = [items[i] for i in sec.rows if kinds[i] == ROW_ITEM and i not in named]
        held = sum(1 for i in sec.rows if kinds[i] == ROW_ITEM)
        mine = _measure_totals(rest, measure)
        amounts = _measure_totals(rest, MEASURE_AMOUNT)
        pages = [p for i in sec.rows for p in items[i].pages]
        not_named.append({
            "section": s,
            "heading": list(sec.path),
            "pages": [min(pages), max(pages)] if pages else [],
            "items_held": held,
            "items_not_named": len(rest),
            "not_named_" + measure: {"sum": mine["sum"], "unit": mine["unit"],
                                     "sum_by_unit": mine["sum_by_unit"]},
            "not_named_amount": amounts["sum"] if rest else 0.0,
            "not_named_ids": [f"{fp}-{s}.{n}" for n, i in enumerate(sec.rows, start=1)
                              if kinds[i] == ROW_ITEM and i not in named],
        })
    bills = sorted(set().union(*(placed_bills(r, ranges) for r in selected))) if selected else []
    asked = _measure_totals(selected, measure)
    other = next(m for m in MEASURES if m != measure)
    used = [{
        "id": rid,
        "ref": items[i].ref,
        "pages": items[i].pages,
        "section": list(items[i].path),
        "description": items[i].description,
        "unit": items[i].unit,
        MEASURE_QUANTITY: items[i].figure(MEASURE_QUANTITY),
        MEASURE_AMOUNT: items[i].figure(MEASURE_AMOUNT),
    } for rid, i in chosen]
    return {
        "status": "success",
        "bill": fp,
        "measure": measure,
        "rows_scanned": len(items),
        "refused": refused,
        "repeated": repeated,
        "not_items": not_items,
        "not_named": not_named,
        "bill_checks": bill_checks(items, bills, ranges),
        "count": len(used),
        "sum": asked["sum"],
        "unit": asked["unit"],
        "sum_by_unit": asked["sum_by_unit"],
        "without_figure": asked["without_figure"],
        # Before the rows: past the tool-result cap the message keeps the
        # head of the result, and the other measure's total must survive it.
        "other_measure": _other_measure_totals(selected, other),
        "rows": used,
    }


def _other_measure_totals(rows: Sequence[SheetRow], measure: str) -> dict[str, Any]:
    """:func:`_measure_totals` of the measure not asked, over the rows already
    selected. Each row already carries its own figure (or none), so the rows
    without it are counted, not listed again. When no row carries the figure
    there is no total to state: ``sum`` is ``None``, never a 0 read off
    nothing."""
    totals = _measure_totals(rows, measure)
    missing = len(totals.pop("without_figure"))
    if rows and missing == len(rows):
        totals.update(sum=None, unit=None)
    return {"measure": measure, **totals, "rows_without_figure": missing}


def _measure_totals(rows: Sequence[SheetRow], measure: str) -> dict[str, Any]:
    """The total of ``measure`` over ``rows``, the one place a bill result's
    sums are made.

    Quantities are summed per unit (adding cubic metres to metres is not a
    total): a single unit gives ``sum`` and ``unit``, mixed units give
    ``sum_by_unit`` and no single ``sum``. Amounts are one sum. A row without
    the figure adds nothing and is named in ``without_figure``. ``measure``
    is one :func:`aggregate_ids` has already checked.
    """
    sums: dict[str, float] = {}
    without = []
    for row in rows:
        value = row.figure(measure)
        if value is None:
            without.append({"ref": row.ref, "pages": row.pages, "description": row.description})
            continue
        key = row.unit if measure == MEASURE_QUANTITY else ""
        sums[key] = sums.get(key, 0.0) + value
    single = len(sums) <= 1
    return {
        "sum": (next(iter(sums.values()), 0.0) if single else None),
        "unit": (next(iter(sums), "") if single and measure == MEASURE_QUANTITY else None),
        "sum_by_unit": ({u: s for u, s in sums.items()} if measure == MEASURE_QUANTITY else None),
        "without_figure": without,
    }


NO_DERIVED_SHEET = "no_derived_bill_sheet"
NO_READABLE_BYTES = "derived_sheet_has_no_readable_bytes"
UNREADABLE_SHEET = "derived_sheet_is_not_a_readable_workbook"
#: Every reason a bill (or the whole call) did not return; the tool declares
#: these, and they are the only error words of it a user is shown.
REASON_CODES = (NO_DERIVED_SHEET, NO_READABLE_BYTES, UNREADABLE_SHEET,
                document_ref.NO_DOCUMENT)


#: Said with ``NO_READABLE_BYTES``: where the rows still are. A reply that
#: only says the file could not be read is a dead end the model retries;
#: the rows of a bill row copy are in the index whether or not its file is
#: on this disk, and the document reader reads them from there.
NOT_ON_THIS_DISK = ("The file of this bill row copy is not on this platform's disk, so its rows "
                    "cannot be read here by id. The rows are in the index: read them with "
                    "fetch_document and this document_id, or with a search.")


def _unreadable_sheet_errors() -> tuple[type[BaseException], ...]:
    """What reading a stored sheet raises when its bytes are not a workbook
    this key can open: not a zip (or a cut one), not an xlsx inside, or
    encrypted under another key. That is the bill's error, not the turn's."""
    import zipfile

    from openpyxl.utils.exceptions import InvalidFileException

    from app.core import file_crypto

    return (zipfile.BadZipFile, InvalidFileException, file_crypto.DecryptionError)


def derived_bill_documents(project_id: str, document_id: str | None = None) -> list[dict[str, Any]]:
    """The visible derived bill sheets of the project; with ``document_id``,
    only the one derived from (or being) that document."""
    from app.core import bill_derived, projects

    out = []
    for doc in projects.list_documents(project_id):
        if doc.get("retrieval_visible") is False:
            continue
        meta = projects.coerce_document_metadata(doc.get("metadata"))
        if meta.get("derivation") != bill_derived.DERIVATION:
            continue
        if document_id and document_id not in (doc.get("id"), meta.get("derived_from")):
            continue
        out.append(doc)
    return out


#: How many readable bills a refusal names; ``bills_total`` counts them all.
_BILLS_NAMED = 10


def _no_derived_reply(doc: dict[str, Any] | None = None,
                      readable: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The reply when there is no derived bill row copy to read. It states only
    what the code knows -- that this project, or this named document, has no
    derived bill row copy, and the document's stored type -- and names the tool
    that still reads the document whole (``fetch_document``). It does not call a
    document a bill, or promise a copy: a document the derivation would not take
    (not a bill by its own content) never gets one, so saying "not built yet"
    of it would be false. ``readable`` are the bill row copies the same project
    does hold: they are named by id, so a printed bill whose copy carries no
    link back to it is a step to the copy and not a dead end; which of them
    is the document asked for is the caller's to judge."""
    reply: dict[str, Any] = {"status": "error", "reason": NO_DERIVED_SHEET}
    if doc is None:
        reply["message"] = ("No document in this project has a derived bill row copy. "
                            "Read a document whole with fetch_document.")
        return reply
    name = doc.get("original_name") or ""
    doc_type = str(doc.get("doc_type") or "")
    reply["document_id"] = doc.get("id")
    reply["filename"] = name
    reply["doc_type"] = doc_type
    reply["message"] = (f"This document ({name}) has no derived bill row copy"
                        + (f"; it is stored as a {doc_type}" if doc_type else "")
                        + ". Read it whole with fetch_document.")
    if readable:
        reply["bills"] = [{"document_id": d.get("id"), "filename": d.get("original_name")}
                          for d in readable[:_BILLS_NAMED]]
        reply["bills_total"] = len(readable)
        reply["message"] += (" The bill row copies this project holds are listed in bills; "
                             "they are read here by their own document_id.")
    return reply


def _bills_in_scope(
    project_id: str, document_id: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, str, str]:
    """``(derived bills, None, owning project id, layer)`` for the named
    document, else ``([], reply, ...)``: no such document, or no bill sheet.

    A named document is looked for in the project's own documents, then in
    its company's Master Corpus (:func:`app.core.document_ref.locate`), and
    its bills are those of the project that holds it. With no document named
    the project's own bills alone are in scope: a Master Corpus bill is read
    only when it is named."""
    if not document_id:
        docs = derived_bill_documents(project_id)
        reply = None if docs else _no_derived_reply()
        return docs, reply, project_id, document_ref.OWN
    doc, owner, layer = document_ref.locate(project_id, document_id)
    if doc is not None:
        docs = derived_bill_documents(owner, doc.get("id"))
        reply = None if docs else _no_derived_reply(doc, derived_bill_documents(owner))
        return docs, reply, owner, layer
    # A value that resolves to nothing is still tried as it is, in each place
    # in turn: a derived copy may name a source that has no row of its own.
    searched = document_ref.places(project_id)
    for owner, layer in searched:
        docs = derived_bill_documents(owner, document_id)
        if docs:
            return docs, None, owner, layer
    return ([], document_ref.no_such_document(project_id, document_id, searched),
            project_id, document_ref.OWN)


def _load_bill(doc: dict[str, Any]) -> tuple[dict[str, Any], list[SheetRow] | None, Any]:
    """``(head, joined rows or None, ranges)`` for one derived bill document;
    rows is ``None`` and ``head`` carries the reason when it cannot be read."""
    from app.core import projects

    path = projects.materialize_document_path(doc)
    meta = projects.coerce_document_metadata(doc.get("metadata"))
    head = {"document_id": doc.get("id"), "filename": doc.get("original_name"),
            "derived_from": meta.get("derived_from")}
    if not path:
        return {**head, "status": "error", "reason": NO_READABLE_BYTES,
                "message": NOT_ON_THIS_DISK}, None, None
    try:
        rows = read_sheet_rows(path)
    except _unreadable_sheet_errors() as exc:
        _LOG.warning("derived bill sheet %s is not readable: %s", doc.get("id"), type(exc).__name__)
        return {**head, "status": "error", "reason": UNREADABLE_SHEET}, None, None
    return head, rows, bill_page_ranges(meta)


def read_project_bill(
    project_id: str,
    *,
    document_id: str | None = None,
    section: int | None = None,
    page: int = 1,
    text: str | None = None,
) -> dict[str, Any]:
    """:func:`read_bill` over one derived bill of the project. With no
    ``document_id`` and more than one derived bill, nothing is chosen for the
    model: the bills are listed by id, paged, and it names one."""
    docs, missing, _owner, layer = _bills_in_scope(project_id, document_id)
    if missing:
        return missing
    if len(docs) > 1:
        shown, page, count = _page_of(
            [{"document_id": d.get("id"), "filename": d.get("original_name")} for d in docs], page)
        unused = [f"{name} is read only together with document_id"
                  for name, value in (("section", section), ("text", text)) if value is not None]
        return {"status": "error",
                "error": "more than one bill; pass the document_id of the one to read",
                "bills": shown, "bills_total": len(docs), "layer": layer,
                "page": page, "pages": count,
                "next": _next_page(page, count, None),
                **({"not_used": unused} if unused else {})}
    head, rows, ranges = _load_bill(docs[0])
    head = {**head, "layer": layer}
    if rows is None:
        return head
    items = join_page_continuations(rows)
    return {**head, **read_bill(items, ranges, section, page, text, head)}


def aggregate_project_bills(
    project_id: str,
    *,
    row_ids: Iterable[str],
    measure: str = MEASURE_QUANTITY,
    document_id: str | None = None,
) -> dict[str, Any]:
    """:func:`aggregate_ids` over each derived bill of the project that an id
    names (by its fingerprint), one result per bill: two bills are never added
    together. An id is refused, with what to do, when:

    * its fingerprint is that of a bill the ``document_id`` given left out
      (:data:`OTHER_BILL`, naming that bill's document);
    * its fingerprint is that of more than one document in scope, so the
      ids do not say which one was read (:data:`SAME_BILL`, naming them);
      no result is given for either document;
    * its fingerprint is no bill's in the project (:data:`REREAD`), or it is
      not an id (:data:`NOT_AN_ID`)."""
    ids = [str(i or "").strip() for i in row_ids]
    docs, out, owner, layer = _bills_in_scope(project_id, document_id)
    if out:
        _LOG.info("%s", selection_log_line(out, row_ids=ids, measure=measure))
        return out
    bills: list[dict[str, Any]] = []
    loaded = []
    for doc in docs:
        head, rows, ranges = _load_bill(doc)
        head = {**head, "layer": layer}
        fp = bill_fingerprint(join_page_continuations(rows)) if rows is not None else ""
        loaded.append((head, rows, ranges, fp))
    holders: dict[str, list[dict[str, Any]]] = {}
    for head, rows, _ranges, fp in loaded:
        if rows is not None:
            holders.setdefault(fp, []).append(_doc_ref(head))
    claimed: set[str] = set()
    for head, rows, ranges, fp in loaded:
        if rows is None:
            bills.append(head)
            continue
        mine = [i for i in ids if i.startswith(fp + "-")]
        if not mine or len(holders[fp]) > 1:
            continue
        claimed.update(mine)
        bills.append({**head, **aggregate_ids(rows, mine, measure=measure, ranges=ranges)})
    left_out: dict[str, list[dict[str, Any]]] | None = None
    refused = []
    for rid in ids:
        if rid in claimed:
            continue
        m = _ROW_ID_RE.fullmatch(rid)
        if not m:
            refused.append({"id": rid, "reason": NOT_AN_ID})
            continue
        if len(holders.get(m.group(1), [])) > 1:
            refused.append({"id": rid, "reason": SAME_BILL, "documents": holders[m.group(1)]})
            continue
        if document_id and left_out is None:
            left_out = _fingerprint_holders(owner)
        others = (left_out or {}).get(m.group(1))
        if others:
            refused.append({"id": rid, "reason": OTHER_BILL, "documents": others})
            continue
        refused.append({"id": rid, "reason": REREAD})
    ok = any(b.get("status") == "success" for b in bills)
    out: dict[str, Any] = {"status": "success" if ok else "error", "bills": bills, "refused": refused}
    if not ok:
        out["error"] = NO_IDS
    _LOG.info("%s", selection_log_line(out, row_ids=ids, measure=measure))
    return out


def _doc_ref(head: dict[str, Any]) -> dict[str, Any]:
    return {"document_id": head.get("document_id"), "filename": head.get("filename")}


def _fingerprint_holders(project_id: str) -> dict[str, list[dict[str, Any]]]:
    """Fingerprint -> documents, over every readable derived bill of the
    project: where an id given with a ``document_id`` that left its bill out
    can be told apart from an id of no bill. (An id whose bill is in scope
    never gets here: it was claimed, or refused as :data:`SAME_BILL`.)"""
    out: dict[str, list[dict[str, Any]]] = {}
    for doc in derived_bill_documents(project_id):
        head, rows, _ranges = _load_bill(doc)
        if rows is not None:
            out.setdefault(bill_fingerprint(join_page_continuations(rows)), []).append(_doc_ref(head))
    return out


_digest = row_ids.digest


def selection_log_line(
    result: dict[str, Any],
    *,
    row_ids: Sequence[str],
    measure: str,
) -> str:
    """One line naming which ids a call named and which rows it summed.

    The ids are logged as count and digest; each bill as its status, rows
    scanned, rows counted, ids refused and a digest of the summed rows
    (id, reference, pages, in id order). Two calls that summed different rows
    show different row digests; the same rows named in another order show
    the same one. No description text and no figure is written.
    """
    parts = [
        "bill_rows_aggregate",
        f"measure={measure}",
        f"ids={len(row_ids)}:{_digest(sorted(row_ids)) if row_ids else '-'}",
        f"status={result.get('status')}",
        f"refused={len(result.get('refused') or [])}",
    ]
    if result.get("reason"):
        parts.append(f"reason={result['reason']}")
    bills = result.get("bills") or []
    parts.append(f"bills={len(bills)}")
    for bill in bills:
        if bill.get("status") != "success":
            parts.append(f"[{bill.get('document_id')} {bill.get('status')} "
                         f"reason={bill.get('reason') or 'no_valid_id'}]")
            continue
        # Sorted: the same rows named in another order are the same rows.
        selected = sorted([[str(r.get("id")), str(r.get("ref")), r.get("pages")]
                           for r in bill.get("rows") or []], key=json.dumps)
        parts.append(
            f"[{bill.get('document_id')} success scanned={bill.get('rows_scanned')} "
            f"count={bill.get('count')} refused={len(bill.get('refused') or [])} "
            f"rows={_digest(selected) if selected else '-'}]"
        )
    return " ".join(parts)
