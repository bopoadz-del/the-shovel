"""The bill count/sum tool logs which ids each call named and which rows it
summed, as digests only, so two asks can be compared from the log.

Every test builds its own invented bill; nothing here is a real bill, row or
question.
"""

from __future__ import annotations

import logging
import re

import pytest

from app.core import bill_aggregate as agg
from app.core import bill_table_geometry as g


def _row(path, page, ref, desc, unit, qty, amount):
    return g.BillRow(section=path[-1], source_page=page,
                     fields={"description": desc, "unit": unit, "quantity": qty, "total": amount},
                     extra={"Item": ref}, path=tuple(path))


WALLS = ("Masonry", "Walls")
FLOORS = ("Masonry", "Floors")

BILL_A = [
    _row(WALLS, 1, "W1", "Blockwork wall hollow 200 thick", "m2", "120", "4800"),
    _row(WALLS, 1, "W2", "Blockwork wall solid 100 thick", "m2", "35", "1750"),
    _row(FLOORS, 2, "S1", "Screed to floor 50 thick", "m2", "410", "6150"),
]
BILL_B = [
    _row(("Drainage", "Runs"), 3, "D1", "Clay pipe 150 diameter in trench", "m", "73", "2190"),
    _row(("Drainage", "Runs"), 3, "D2", "Clay pipe 225 diameter in trench", "m", "18", "900"),
    _row(("Drainage", "Chambers"), 4, "C1", "Inspection chamber 600 deep", "nr", "6", "3600"),
]

#: Every word and figure the invented bills print: none may reach the log.
_PRINTED = {w for bill in (BILL_A, BILL_B) for r in bill
            for v in (*r.fields.values(), *r.path, *r.extra.values())
            for w in re.findall(r"[^\W_]+", v) if len(w) > 2}


def _rows(tmp_path, bill, name):
    path = tmp_path / f"{name}.xlsx"
    g.write_bill_workbook(bill, str(path))
    return agg.read_sheet_rows(str(path))


def _ids(rows):
    """Every row id of the copy, in sheet order, as the read gives them."""
    items = agg.join_page_continuations(rows)
    fp = agg.bill_fingerprint(items)
    return [f"{fp}-{sec.number}.{n}" for sec in agg.sections(items)
            for n in range(1, len(sec.rows) + 1)]


def _line(rows, *, ids, measure=agg.MEASURE_QUANTITY, doc="d1"):
    result = agg.aggregate_ids(rows, ids, measure=measure)
    out = {"status": result["status"], "bills": [{"document_id": doc, **result}],
           "refused": result.get("refused") or []}
    return agg.selection_log_line(out, row_ids=list(ids), measure=measure)


def _field(line, key):
    return re.search(rf"{key}=(\S+)", line).group(1)


def _rows_digest(line):
    return re.search(r"rows=(\S+?)\]", line).group(1)


@pytest.mark.parametrize("bill, pick", [(BILL_A, [0, 2]), (BILL_B, [2, 0, 1])], ids=["a", "b"])
def test_the_same_ids_in_any_order_log_the_same(tmp_path, bill, pick):
    rows = _rows(tmp_path, bill, "x")
    ids = [_ids(rows)[i] for i in pick]
    a, b = _line(rows, ids=ids), _line(rows, ids=list(reversed(ids)))
    assert _field(a, "ids") == _field(b, "ids") != "-"
    assert _rows_digest(a) == _rows_digest(b) != "-"


@pytest.mark.parametrize("bill, narrow, wide", [
    (BILL_A, [0], [0, 1]),
    (BILL_B, [1], [0, 1, 2]),
], ids=["a", "b"])
def test_a_different_id_set_and_row_set_log_differently(tmp_path, bill, narrow, wide):
    rows = _rows(tmp_path, bill, "x")
    all_ids = _ids(rows)
    a = _line(rows, ids=[all_ids[i] for i in narrow])
    b = _line(rows, ids=[all_ids[i] for i in wide])
    assert _field(a, "ids") != _field(b, "ids")
    assert _rows_digest(a) != _rows_digest(b)
    assert (_field(a, "count"), _field(b, "count")) == (str(len(narrow)), str(len(wide)))
    assert (_field(a, "ids").split(":")[0], _field(b, "ids").split(":")[0]) == (
        str(len(narrow)), str(len(wide)))


@pytest.mark.parametrize("bill, pick", [(BILL_A, [0, 1]), (BILL_B, [2])], ids=["a", "b"])
def test_a_repeated_id_names_the_same_rows(tmp_path, bill, pick):
    """The id list differs (one id twice), the rows summed do not."""
    rows = _rows(tmp_path, bill, "x")
    ids = [_ids(rows)[i] for i in pick]
    a, b = _line(rows, ids=ids), _line(rows, ids=ids + ids[:1])
    assert _field(a, "ids") != _field(b, "ids")
    assert _rows_digest(a) == _rows_digest(b) != "-"


@pytest.mark.parametrize("bill, measure", [
    (BILL_A, agg.MEASURE_AMOUNT),
    (BILL_B, agg.MEASURE_QUANTITY),
], ids=["a", "b"])
def test_the_line_holds_no_printed_word_or_figure(tmp_path, bill, measure):
    rows = _rows(tmp_path, bill, "x")
    line = _line(rows, ids=_ids(rows), measure=measure)
    logged = set(re.findall(r"[^\W_]+", line))
    assert not (logged & _PRINTED), logged & _PRINTED
    assert f"count={len(bill)}" in line


@pytest.mark.parametrize("bill, bad", [(BILL_A, ["nothing"]), (BILL_B, ["000000-1.1", "x"])],
                         ids=["a", "b"])
def test_no_valid_id_is_logged_as_an_error_with_its_refusals(tmp_path, bill, bad):
    line = _line(_rows(tmp_path, bill, "x"), ids=bad)
    assert _field(line, "status") == "error"
    assert _field(line, "refused") == str(len(bad))
    assert "reason=no_valid_id]" in line
    assert "rows=" not in line


@pytest.fixture
def project(tmp_path, monkeypatch):
    from app.core import bill_derived, projects

    derived = {"derivation": bill_derived.DERIVATION}
    docs = []
    for name, bill in (("a", BILL_A), ("b", BILL_B)):
        path = tmp_path / f"{name}.xlsx"
        g.write_bill_workbook(bill, str(path))
        docs.append({"id": f"doc-{name}", "original_name": f"{name}.xlsx", "path": str(path),
                     "metadata": {**derived, "derived_from": f"src-{name}"}})
    docs.append({"id": "doc-gone", "original_name": "gone.xlsx", "path": "",
                 "metadata": {**derived, "derived_from": "src-gone"}})
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs)
    monkeypatch.setattr(projects, "materialize_document_path", lambda d: d["path"])


def _logged(caplog):
    return [r.getMessage() for r in caplog.records
            if r.name == agg.__name__ and r.getMessage().startswith("bill_rows_aggregate ")]


@pytest.mark.parametrize("document_id, bills, statuses", [
    (None, 3, ["doc-a success", "doc-b success", f"doc-gone error reason={agg.NO_READABLE_BYTES}"]),
    ("src-b", 1, ["doc-b success"]),
], ids=["every-bill", "one-bill"])
def test_each_project_call_logs_one_line_naming_every_bill(project, tmp_path, caplog, document_id, bills, statuses):
    caplog.set_level(logging.INFO, logger=agg.__name__)
    ids = [i for name, bill in (("a", BILL_A), ("b", BILL_B))
           for i in _ids(_rows(tmp_path, bill, name))]
    agg.aggregate_project_bills("p", row_ids=ids, document_id=document_id)
    lines = _logged(caplog)
    assert len(lines) == 1
    assert _field(lines[0], "bills") == str(bills)
    for status in statuses:
        assert f"[{status}" in lines[0]


@pytest.mark.parametrize("project_id, document_id, reason", [
    ("p", "src-none", "no_such_document_in_project"),
    ("p", "doc-none", "no_such_document_in_project"),
    ("empty", None, agg.NO_DERIVED_SHEET),
])
def test_a_call_with_no_sheet_in_scope_is_logged_with_its_reason(
        project, monkeypatch, caplog, project_id, document_id, reason):
    from app.core import projects

    held = projects.list_documents
    monkeypatch.setattr(projects, "list_documents",
                        lambda pid, **kw: [] if pid == "empty" else held(pid, **kw))
    caplog.set_level(logging.INFO, logger=agg.__name__)
    out = agg.aggregate_project_bills(project_id, row_ids=["abc123-1.1"], document_id=document_id)
    assert (out["status"], out["reason"]) == ("error", reason)
    lines = _logged(caplog)
    assert len(lines) == 1
    assert f"status=error refused=0 reason={reason} bills=0" in lines[0]
