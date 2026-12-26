"""BOQ Processor Block - Parse Excel/CSV/PDF Bills of Quantities into structured line items"""

import asyncio
import logging
import os
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple
# The app's own database and crypto modules load with the block (the server
# imports both at startup anyway). Their first import -- SQLAlchemy and the
# cryptography extension -- holds the GIL even in a worker thread, and in a
# cold process froze the event loop up to 0.41 s during the first parse (CI
# test-timing). The parse libraries (pandas, pdfplumber) stay lazy: the boot
# check keeps them out of startup.
from app.core import doc_index as _doc_index  # noqa: F401
from app.core import file_crypto as _file_crypto  # noqa: F401
from app.core.boq_validation import DEFAULT_ABS_TOL, DEFAULT_REL_TOL, _math_mismatch
from app.core.universal_base import UniversalBlock
from app.lib.boq_units import canon_unit, in_one_unit, is_unit, reconcile_unit, split_unit_suffix
from app.lib.written_number import figure_in_words, lone_point_reading, point_use, read_number, unit_written

_logger = logging.getLogger(__name__)


def _boq_pdf_max_mb(filename: str = "") -> float:
    """Parse-refuse ceiling, aligned with the OCR plaintext gate.

    A live scanned priced BOQ is ~26.9 MB plaintext / ~28 MB
    recorded — above the old hardcoded ``BOQ_PDF_MAX_MB=20`` and already
    inside the 32 MB OCR gate. Leftover dashboard ``BOQ_PDF_MAX_MB=20``
    or ``PDF_OCR_MAX_SIZE_MB=25`` must not re-refuse it. BOQ-named files
    use ``PDF_OCR_BOQ_MAX_SIZE_MB`` (default ``PDF_MAX_SIZE_MB``). Ops
    may raise the cap via those env vars; they cannot lower it below
    the 32 MB OCR default.
    """
    from app.core.doc_index import (
        _DEFAULT_PDF_OCR_MAX_SIZE_MB,
        pdf_ocr_max_size_mb,
    )

    max_mb = max(pdf_ocr_max_size_mb(filename), _DEFAULT_PDF_OCR_MAX_SIZE_MB)
    raw = (os.getenv("BOQ_PDF_MAX_MB") or "").strip()
    if not raw:
        return max_mb
    try:
        env_max = float(raw)
    except ValueError:
        return max_mb
    return env_max if env_max > max_mb else max_mb


# A chat turn cannot afford to table-parse a whole contract volume. Measured on
# the live priced bill (370 pages): ~3 s per page even with pages released, so
# ~19 minutes -- and 43 MB per page retained without release, which OOM-killed
# the 2 GB web instance 75 s in (21 Sep 2026). Past these budgets the block
# refuses and points at what does work: the indexed text, a specific item, or
# the .xlsx.
_DEFAULT_BOQ_PDF_MAX_PAGES = 60
_DEFAULT_BOQ_PDF_PARSE_SECONDS = 90.0


def _env_number(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _boq_pdf_max_pages() -> int:
    return int(_env_number("BOQ_PDF_MAX_PAGES", _DEFAULT_BOQ_PDF_MAX_PAGES))


def _boq_pdf_parse_seconds() -> float:
    return _env_number("BOQ_PDF_PARSE_SECONDS", _DEFAULT_BOQ_PDF_PARSE_SECONDS)


def _parse_clock() -> float:
    """The clock the PDF parse budget is measured on.

    One named seam, so a test can drive the budget with a fake clock instead
    of real elapsed time (patching ``time.monotonic`` itself would also move
    asyncio's own timers).
    """
    return time.monotonic()


class _ParseBudgetExceeded(Exception):
    pass


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _no_table_observation(pages_read: int, tables_seen: int, pages_with_text: int) -> str:
    """One sentence naming what the PDF table parser saw when it found no
    usable BOQ table. Observations only: the parser cannot tell how a file
    was produced, so the sentence never guesses at it."""
    if tables_seen:
        tables = (
            f"found {_plural(tables_seen, 'table')}, none with a header row, "
            f"two or more columns and a data row"
        )
    else:
        tables = "found no table"
    text = (
        f"{_plural(pages_with_text, 'page')} of {pages_read} "
        f"{'carries' if pages_with_text == 1 else 'carry'} a text layer"
        if pages_with_text
        else "no page carries a text layer"
    )
    return (
        f"The PDF table parser read {_plural(pages_read, 'page')}, "
        f"{tables}; {text}."
    )


def _resolve_via_project(project_id: str, raw: str) -> str:
    """Map a bare filename to the project's stored absolute file_path.

    Layered fallback for callers that hand us a filename instead of a path
    (the LLM typically does this -- it knows the original document name from
    the user, not the disk location). Returns the input unchanged if no
    matching document is found, its bytes cannot be produced, or the project
    store isn't reachable. The matched row goes through
    ``projects.materialize_document_path``: a Drive-ingested document keeps
    no local copy, so its ``file_path`` alone never exists on this disk.
    """
    if not raw or not project_id or not isinstance(raw, str):
        return raw
    try:
        if os.path.isabs(raw) and os.path.exists(raw):
            return raw
    except (TypeError, ValueError):
        return raw
    try:
        from app.core import projects as _projects
        docs = _projects.list_documents(project_id) or []
    except Exception:
        return raw

    needle = os.path.basename(str(raw)).strip().lower()
    if not needle:
        return raw

    # Pass 1: exact (case-insensitive) match.
    for doc in docs:
        on = (doc.get("original_name") or "").strip().lower()
        if on and on == needle:
            fp = _projects.materialize_document_path(doc)
            if fp:
                return fp

    # Pass 2: substring match either direction (LLM truncations / rewordings).
    for doc in docs:
        on = (doc.get("original_name") or "").strip().lower()
        if on and on != needle and (needle in on or on in needle):
            fp = _projects.materialize_document_path(doc)
            if fp:
                return fp

    return raw


def _parse_pdf_in_child(file_path: str, params: Dict) -> Dict:
    return BOQProcessorBlock()._parse_pdf_sync(file_path, params)


def _parse_pdf_isolated(file_path: str, params: Dict) -> Dict:
    """The PDF table parse in the platform's isolated child process
    (app.core.extract_isolated), in-process where fork is unavailable.

    Its parse libraries' first import (numpy / pandas, pdfplumber) holds the
    GIL even in a worker thread; in the child it holds the child's GIL, so the
    server's event loop is never frozen by it (CI test-timing: 0.41 s after
    #1001). The child also caps the parse's memory. Its wall-clock limit is the
    parse's own budget plus a margin, so the budget -- not the kill -- ends a
    long parse; a child that fails is a named error, never partial totals."""
    from app.core import extract_isolated

    fallback = {"status": "error",
                "error": "The PDF could not be parsed on the server. Upload the .xlsx or .csv version of this BOQ."}
    result, diag = extract_isolated.run_isolated(
        _parse_pdf_in_child, (file_path, params), fallback=fallback, label="boq pdf parse",
        timeout_s=_boq_pdf_parse_seconds() + 30.0)
    if diag:
        _logger.warning("boq pdf parse in the isolated child failed: %s", diag)
        return {**fallback, "parse_diag": diag}
    return result


class BOQProcessorBlock(UniversalBlock):
    name = "boq_processor"
    version = "1.1.0"
    description = "Parse Excel/CSV/PDF Bills of Quantities into structured quantities and cost breakdown"
    layer = 3
    tags = ["domain", "construction", "boq", "quantities", "excel", "pdf"]
    requires = []

    default_config = {
        "currency": "",
        "include_zero_qty": False,
    }

    ui_schema = {
        "input": {
            "type": "file",
            "accept": [".xlsx", ".xls", ".csv", ".pdf"],
            "placeholder": "Upload BOQ spreadsheet (.xlsx, .csv) or BOQ PDF...",
        },
        "output": {
            "type": "table",
            "fields": [
                {"name": "item_count", "type": "number", "label": "Line Items"},
                {"name": "total_cost", "type": "number", "unit": "currency", "label": "Total Cost"},
                {"name": "line_items", "type": "list", "label": "Line Items"},
                {"name": "cost_breakdown", "type": "json", "label": "Cost Breakdown"},
            ],
        },
        "quick_actions": [
            {"icon": "", "label": "Parse BOQ", "prompt": "Parse and summarize this Bill of Quantities"},
            {"icon": "", "label": "Cost Summary", "prompt": "Give me a cost breakdown by trade/division"},
        ],
    }

    # Common BOQ column name aliases
    _COL_MAP = {
        "description": ["description", "item_description", "work_item", "item", "activity", "desc", "name"],
        "quantity": ["quantity", "qty", "no", "number", "count"],
        "unit": ["unit", "uom", "u/m", "unit_of_measure", "measure"],
        "rate": ["rate", "unit_cost", "unit_price", "price", "unit_rate", "cost_per_unit", "cost/unit"],
        "total": ["total", "total_cost", "amount", "line_total", "extended_price", "cost", "value"],
        "section": ["section", "division", "trade", "category", "csi_div", "package", "work_package", "bill", "bill_no", "bill_number"],
    }

    async def process(self, input_data: Any, params: Dict = None) -> Dict:
        params = params or {}
        data = input_data if isinstance(input_data, dict) else {}

        file_path = data.get("file_path") or params.get("file_path") or data.get("text") or data.get("input") or (input_data if isinstance(input_data, str) else "")

        # Inline CSV/BOQ pasted in the chat message (no uploaded file).
        inline_boq_csv = False
        raw_text = data.get("text") or data.get("content") or data.get("lines") or params.get("text") or params.get("content") or ""
        if isinstance(input_data, dict):
            raw_text = raw_text or input_data.get("text") or input_data.get("content") or ""
        if (not file_path or ("\n" in str(file_path) and "," in str(file_path))) and raw_text and "," in str(raw_text) and "\n" in str(raw_text):
            import tempfile
            inline_boq_csv = True
            tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8")
            # strip leading instruction lines; keep CSV-looking rows
            body_lines = []
            for ln in str(raw_text if raw_text else file_path).splitlines():
                if "," in ln and not ln.strip().lower().startswith("use boq"):
                    body_lines.append(ln)
            tmp.write("\n".join(body_lines) + "\n")
            tmp.close()
            file_path = tmp.name
        elif isinstance(file_path, str) and "\n" in file_path and "," in file_path:
            import tempfile
            inline_boq_csv = True
            tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8")
            body_lines = [ln for ln in file_path.splitlines() if "," in ln]
            tmp.write("\n".join(body_lines) + "\n")
            tmp.close()
            file_path = tmp.name
        if not file_path:
            return {"status": "error", "error": "No file_path provided. Requires an .xlsx, .csv, or .pdf BOQ file path, or inline CSV lines."}

        # LLM callers typically pass a bare filename ("Demolition BOQ.pdf") rather
        # than the stored absolute path. Try to resolve that against the project's
        # uploaded documents before failing with "File not found".
        if not os.path.exists(str(file_path)):
            project_id = (
                params.get("project_id")
                or (data.get("project_id") if isinstance(data, dict) else None)
            )
            if project_id:
                resolved = _resolve_via_project(str(project_id), str(file_path))
                if resolved and resolved != file_path and os.path.exists(resolved):
                    file_path = resolved

        if not os.path.exists(str(file_path)):
            return {"status": "error", "error": f"File not found: {file_path}"}

        ext = os.path.splitext(file_path)[1].lower()
        # Prefer the caller-supplied name (LLM often passes the original
        # "…BOQ… (Priced).pdf") so the parse cap can use the BOQ OCR
        # ceiling. After resolve, file_path may be a UUID on disk.
        source_name = os.path.basename(
            str(data.get("file_path") or params.get("file_path") or file_path)
        )
        try:
            # Decrypting, measuring and parsing are one blocking job, and so
            # are the first imports they trigger (file_crypto, doc_index,
            # pandas, pdfplumber): all of it runs in one worker thread, never
            # on the event loop (LANE5 #984/#992). Imports stay lazy, so
            # nothing heavy loads at boot.
            return await asyncio.to_thread(self._process_file, file_path, ext, params, source_name)
        except ImportError as e:
            return {
                "status": "error",
                "error": f"Missing dependency: {e}. Run: pip install pandas openpyxl pdfplumber",
            }
        except Exception as e:
            return {"status": "error", "error": f"Parse error: {e}"}

    # Every parser is synchronous, CPU-bound work. The web service runs ONE
    # uvicorn worker, so parsing on the event loop freezes health checks and
    # every other user for the whole parse (the platform then kills the instance as
    # unhealthy). The async wrappers hand the work to a thread.

    async def _parse_csv(self, file_path: str, params: Dict) -> Dict:
        return await asyncio.to_thread(self._parse_csv_sync, file_path, params)

    async def _parse_excel(self, file_path: str, params: Dict) -> Dict:
        return await asyncio.to_thread(self._parse_excel_sync, file_path, params)

    def _parse_csv_sync(self, file_path: str, params: Dict) -> Dict:
        import pandas as pd
        # As written: a point that reads two ways must reach the reader as text.
        df = pd.read_csv(file_path, dtype=str)
        return self._process_dataframe(df, params)

    # How many leading rows to scan for the real column header. Contract
    # volumes open with project/employer/bill-number banner rows; 60 covers
    # every real bill seen while keeping the scan trivial.
    _HEADER_SCAN_ROWS = 60

    def _detect_header_row(self, df_raw) -> int:
        """Row index of the actual column header, or 0.

        A header row is the first row whose cells resolve to at least two
        DISTINCT canonical columns, one of which is `description`. Matching
        through _resolve_columns keeps this in lockstep with the alias map --
        a new alias automatically improves detection too.
        """
        limit = min(self._HEADER_SCAN_ROWS, len(df_raw))
        for i in range(limit):
            if self._is_header([str(c).strip() for c in df_raw.iloc[i].tolist()]):
                return i
        return 0

    def _is_header(self, cells: List[str]) -> bool:
        """True for a row that names a description and at least one more field,
        and more fields than it holds figures: a bill row holds the figures."""
        resolved = self._resolve_columns(cells)
        figures = sum(read_number(c, point_groups=False) is not None for c in cells)
        return "description" in resolved and len(resolved) >= max(2, figures + 1)

    def _parse_excel_sync(self, file_path: str, params: Dict) -> Dict:
        import pandas as pd
        sheet = params.get("sheet_name", 0)
        # Engine by format, not one-size: openpyxl reads only zip-based .xlsx,
        # so the old hardcoded engine="openpyxl" made every legacy BIFF .xls
        # die with "File is not a zip file" -- while the block's own ui_schema
        # advertises ".xls". Real contract-volume BOQs are routinely issued in
        # .xls (found live: 12,971-row Vol III bill). xlrd is the BIFF engine.
        engine = "xlrd" if str(file_path).lower().endswith(".xls") else "openpyxl"
        # Real bills open with banner rows (project, employer, bill number),
        # so the column header is rarely row 0. Read headerless, find the
        # header by alias match, then promote it. Found live: a 12,971-row
        # bill parsed to ZERO items because row 0 was a title fragment.
        raw = pd.read_excel(file_path, sheet_name=sheet, engine=engine, header=None)
        hdr = self._detect_header_row(raw)
        df = raw.iloc[hdr + 1:].reset_index(drop=True)
        df.columns = [str(c).strip() for c in raw.iloc[hdr].tolist()]
        return self._process_dataframe(df, params)

    def _process_file(self, file_path: str, ext: str, params: Dict, source_name: str) -> Dict:
        """Decrypt and parse in the calling worker thread. open_plaintext
        decrypts when DATA_ENCRYPTION_KEY is set (uploads go through
        file_crypto.write_document) and is a no-op for plaintext files."""
        from app.core.file_crypto import open_plaintext

        with open_plaintext(file_path) as plain_path:
            if ext == ".csv":
                return self._parse_csv_sync(plain_path, params)
            if ext in (".xlsx", ".xls"):
                return self._parse_excel_sync(plain_path, params)
            if ext == ".pdf":
                return (self._pdf_too_large(plain_path, source_name)
                        or _parse_pdf_isolated(plain_path, params))
            return {
                "status": "error",
                "error": f"Unsupported format: {ext}. Use .xlsx, .csv, or .pdf",
            }

    async def _parse_pdf(
        self, file_path: str, params: Dict, source_name: str = ""
    ) -> Dict:
        """Extract tabular BOQ data from a PDF via pdfplumber.

        Walks every page, calls ``page.extract_tables()``, treats row 0 of each
        table as a header, then groups tables by header signature so
        continuation pages with identical headers concatenate into a single
        DataFrame. The largest such group is treated as the BOQ and dispatched
        to ``_process_dataframe`` (the same path Excel/CSV use), so the column
        aliasing in ``_resolve_columns`` works for any BOQ table format.

        Returns the standard BOQ result (item_count, total_cost, line_items,
        cost_breakdown). If no extractable tables are found (e.g. a pure-image
        scanned PDF that wasn't OCR'd first), surfaces a clear error pointing
        to that limitation.
        """
        # ── memory guard ────────────────────────────────────────────────
        # pdfplumber loads the entire PDF and builds every page's table grid
        # in memory; on a large priced BOQ this OOM-kills the worker and 502s
        # EVERY concurrent user, not just this request. Align the refuse with
        # the OCR plaintext gate (32 MB / PDF_OCR_BOQ_MAX_SIZE_MB for
        # BOQ-named files) so the live 26.9 MB priced bill is not 413'd
        # after it already OCR'd. Measure plaintext, not Fernet ciphertext
        # (same class as #449). See memory the-fork-boq-always-xlsx.
        refusal = await asyncio.to_thread(self._pdf_too_large, file_path, source_name)
        if refusal:
            return refusal
        return await asyncio.to_thread(self._parse_pdf_sync, file_path, params)

    @staticmethod
    def _pdf_too_large(file_path: str, source_name: str = "") -> Optional[Dict]:
        """The refusal for a PDF too large to table-parse, or None. Blocking
        (it measures the plaintext and imports doc_index): worker thread only."""
        from app.core.doc_index import _document_size_mb

        max_mb = _boq_pdf_max_mb(source_name or os.path.basename(file_path))
        size_mb = _document_size_mb(file_path)
        if size_mb > max_mb:
            return {
                "status": "error",
                "error": (
                    f"This BOQ PDF is too large to parse on the server "
                    f"({size_mb:.1f} MB, limit {max_mb:.0f} MB). PDF table "
                    f"extraction loads the whole file into memory and can crash "
                    f"the server. Please upload the .xlsx or .csv version of "
                    f"this BOQ instead — it parses reliably and computes the "
                    f"totals without the memory risk."
                ),
                "boq_pdf_too_large": True,
                "size_mb": round(size_mb, 1),
                "max_mb": max_mb,
            }
        return None

    def _parse_pdf_sync(self, file_path: str, params: Dict) -> Dict:
        import pdfplumber

        max_pages = _boq_pdf_max_pages()
        budget_s = _boq_pdf_parse_seconds()
        deadline = _parse_clock() + budget_s
        with pdfplumber.open(file_path) as pdf:
            page_count = len(pdf.pages)
        if page_count > max_pages:
            return {
                "status": "error",
                "error": (
                    f"This BOQ PDF has {page_count} pages -- too large to "
                    f"table-parse inside a chat turn (limit {max_pages} pages). "
                    f"Its contents are already indexed: ask about a specific "
                    f"item (e.g. by its item number) and the answer comes from "
                    f"the indexed bill, or upload the .xlsx version of this BOQ "
                    f"to compute full totals."
                ),
                "boq_pdf_too_many_pages": True,
                "page_count": page_count,
                "max_pages": max_pages,
            }
        try:
            return self._parse_pdf_pages(file_path, params, deadline)
        except _ParseBudgetExceeded as exc:
            return {
                "status": "error",
                "error": (
                    f"Parsing this BOQ PDF ran past its {budget_s:.0f} s budget "
                    f"({exc}) and was stopped; no totals are returned because "
                    f"they would be incomplete. Ask about a specific item (its "
                    f"contents are indexed) or upload the .xlsx version."
                ),
                "boq_pdf_parse_timeout": True,
                "page_count": page_count,
                "budget_seconds": budget_s,
            }

    def _parse_pdf_pages(self, file_path: str, params: Dict, deadline: float) -> Dict:
        import pdfplumber
        import pandas as pd

        def check_budget(page_index: int) -> None:
            if _parse_clock() > deadline:
                raise _ParseBudgetExceeded(f"stopped at page {page_index}")

        # Group tables by a canonical "shape" key built from normalized headers
        # so continuation pages merge naturally.
        groups: Dict[Tuple[str, ...], List[List[List[str]]]] = {}
        primary_headers_for: Dict[Tuple[str, ...], List[str]] = {}
        page_table_count = 0
        # The tables that opened with a bill header, the last one first: a page
        # without one may carry it on.
        bill_keys: List[Tuple[str, ...]] = []
        # Every table with where it stands and how many rows it has, so the ones
        # that are not part of the bill are named.
        tables_found: List[Tuple[Optional[Tuple[str, ...]], Dict[str, Any]]] = []
        # The tables read as more of a bill without a header of their own.
        read_on: List[Tuple[Tuple[str, ...], Dict[str, int]]] = []
        # Track pages we silently dropped so the caller knows the BOQ totals
        # may be incomplete. Previously these failures were swallowed, which
        # turned a partial-parse into a wrong client deliverable.
        pages_skipped = 0
        pages_skipped_reasons: List[Dict[str, Any]] = []
        # What the parser saw, so a no-table result reports observations
        # (pages read, raw tables found) instead of a guess about the file.
        pages_read = 0
        tables_seen = 0

        with pdfplumber.open(file_path) as pdf:
            for page_index, page in enumerate(pdf.pages, 1):
                check_budget(page_index)
                pages_read += 1
                try:
                    tables = page.extract_tables() or []
                except Exception as exc:
                    _logger.warning(
                        "boq_processor: page %s extract_tables failed: %s",
                        page_index,
                        exc,
                    )
                    pages_skipped += 1
                    pages_skipped_reasons.append({
                        "page": page_index,
                        "stage": "extract_tables",
                        "error": str(exc),
                    })
                    continue
                finally:
                    # Release the page's parsed layout now: pdfplumber keeps it
                    # otherwise (43 MB/page on the live bill -> 1 MB/page).
                    page.close()
                tables_seen += len(tables)
                for tbl in tables:
                    if not tbl:
                        continue
                    headers_raw = [(str(c or "").strip()) for c in tbl[0]]
                    filled = [row for row in tbl if row and any(str(c or "").strip() for c in row)]
                    if not filled:
                        continue
                    tables_found.append((None, {"page": page_index, "rows": len(filled),
                                                "first_row": " | ".join(str(c or "").strip() for c in filled[0])}))
                    # A page that carries the table on without repeating the
                    # header opens with a bill row, and that row is kept; a
                    # summary of the rows held is no more of them.
                    held = next((k for k in bill_keys if len(k) == len(headers_raw)), None)
                    carried_on = held is not None and not self._is_header(headers_raw) and self._reads_as_bill_row(
                        primary_headers_for[held], groups[held], headers_raw) and self._goes_on(
                        primary_headers_for[held], groups[held], filled)
                    if carried_on:
                        read_on.append((held, {"page": page_index, "rows": len(filled)}))
                        headers_raw = primary_headers_for[held]
                    elif len(tbl) < 2:
                        continue
                    if not any(headers_raw):
                        continue
                    n_cols = len(headers_raw)
                    if n_cols < 2:
                        continue
                    # Canonical shape key: tuple of normalized header tokens so
                    # tables across pages with identical structure merge.
                    key = tuple(self._normalize_col(h) for h in headers_raw)
                    norm_rows: List[List[str]] = []
                    for row in tbl if carried_on else tbl[1:]:
                        if row is None:
                            continue
                        cells = [(str(c) if c is not None else "") for c in row]
                        if len(cells) < n_cols:
                            cells = cells + [""] * (n_cols - len(cells))
                        elif len(cells) > n_cols:
                            cells = cells[:n_cols]
                        if not any(s.strip() for s in cells):
                            continue  # blank row
                        norm_rows.append(cells)
                    if not norm_rows:
                        continue
                    groups.setdefault(key, []).extend(norm_rows)
                    primary_headers_for.setdefault(key, headers_raw)
                    tables_found[-1] = (key, tables_found[-1][1])
                    if self._is_header(headers_raw):
                        bill_keys = [key, *(k for k in bill_keys if k != key)]
                    page_table_count += 1

        if not groups:
            # pdfplumber found no usable table grid. Return per-page text so
            # the caller (typically an LLM agent) can extract line items from
            # it, and say what was seen -- the parser cannot tell how the file
            # was produced, so it does not guess.
            page_texts: List[Dict[str, Any]] = []
            with pdfplumber.open(file_path) as pdf:
                for i, page in enumerate(pdf.pages, 1):
                    check_budget(i)
                    try:
                        t = (page.extract_text() or "").strip()
                    except Exception as exc:
                        _logger.warning(
                            "boq_processor: page %s extract_text failed: %s",
                            i,
                            exc,
                        )
                        pages_skipped += 1
                        pages_skipped_reasons.append({
                            "page": i,
                            "stage": "extract_text",
                            "error": str(exc),
                        })
                        t = ""
                    finally:
                        page.close()
                    if t:
                        page_texts.append({"page": i, "text": t})
            seen = _no_table_observation(pages_read, tables_seen, len(page_texts))
            observed = {
                "pages_read": pages_read,
                "tables_seen": tables_seen,
                "pages_with_text": len(page_texts),
            }
            if page_texts:
                return {
                    "status": "partial",
                    "source_format": "pdf",
                    "note": (
                        f"{seen} Returning the page text for BOQ line-item "
                        f"extraction."
                    ),
                    "page_count": len(page_texts),
                    "page_texts": page_texts,
                    "pages_skipped": pages_skipped,
                    "pages_skipped_reasons": pages_skipped_reasons,
                    **observed,
                }
            return {
                "status": "error",
                "error": (
                    f"{seen} There is nothing to extract line items from: "
                    f"upload the .xlsx/.csv version of this BOQ, or a PDF "
                    f"with a text layer."
                ),
                "pages_skipped": pages_skipped,
                "pages_skipped_reasons": pages_skipped_reasons,
                **observed,
            }

        # Pick the largest group as the BOQ; the other tables (a summary, a
        # plant list, a page's title block) are named, not read.
        best_key = max(groups.keys(), key=lambda k: len(groups[k]))
        df = pd.DataFrame(groups[best_key], columns=primary_headers_for[best_key])

        result = self._process_dataframe(df, params)
        # Surface PDF-specific diagnostics so the caller knows we used the PDF path.
        if isinstance(result, dict):
            result.setdefault("source_format", "pdf")
            result["pdf_tables_total"] = page_table_count
            result["pdf_tables_used"] = len(groups[best_key])
            # Surface dropped pages so callers can flag the BOQ total as
            # potentially incomplete instead of silently shipping a low number.
            result["pages_skipped"] = pages_skipped
            result["pages_skipped_reasons"] = pages_skipped_reasons
            read_without_header = [where for key, where in read_on if key == best_key]
            if read_without_header:
                result["tables_read_without_header"] = read_without_header
                result.setdefault("warnings", []).append(
                    "Read as more lines of the bill, with no header of their own: " + _pages_and_rows(read_without_header) + ".")
            not_read = [where for key, where in tables_found if key != best_key]
            if not_read:
                result["tables_not_read"] = not_read
                result.setdefault("warnings", []).append(
                    f"{_plural(len(not_read), 'table')} in this PDF not read as lines of the bill: "
                    + _pages_and_rows(not_read) + ". See tables_not_read.")
        return result

    def _reads_as_bill_row(self, header: List[str], held_rows: List[List[str]], row: List[str]) -> bool:
        """True when ``row`` is one more row of the bill under ``header``: its
        unit is a known unit or blank, its quantity, rate and amount are numbers
        or blank with at least one number, they agree where all three stand, and
        its description is not a bare figure."""
        columns = self._bill_columns(header, [*held_rows, row])[0]
        at = {field: header.index(names[0]) for field, names in columns.items()}
        cells = {field: row[i] for field, i in at.items()}
        description = cells.get("description", "")
        if not _is_blank(description) and not re.search(r"[^\W\d_]", description):
            return False
        if not _is_blank(cells.get("unit")) and not is_unit(cells["unit"]):
            return False
        point_groups = _point_use_of(at, (*held_rows, row))
        # Whether it is a bill row is asked here, not its figures: any one reading serves.
        read = _row_figures(row, at, bool(point_groups))
        if not read or None in read.values():
            return False
        return len(read) < 3 or not _math_mismatch(
            read["total"], read["quantity"], read["rate"], DEFAULT_REL_TOL, DEFAULT_ABS_TOL)

    def _goes_on(self, header: List[str], held_rows: List[List[str]], rows: List[List[str]]) -> bool:
        """True when a later table with no header, whose rows read as bill rows,
        carries the bill on: its item numbers go on from the rows held, or its
        amounts are not totals of them. With neither numbers nor amounts it does
        only when the bill has none either."""
        columns = self._bill_columns(header, [*held_rows, rows[0]])[0]
        at = {field: header.index(names[0]) for field, names in columns.items()}
        measured = {at[f] for f in ("quantity", "rate", "total", "unit") if f in at}
        # Amounts are held against each other here: any one reading for all of them serves.
        point_groups = bool(point_use(r[i] for r in held_rows for i in measured))

        def amount(row: List[str]) -> Optional[float]:
            read = _row_figures(row, at, point_groups)
            both = (read.get("quantity"), read.get("rate"))
            return read.get("total") or (None if None in both else both[0] * both[1]) or None

        # A table that states the bill's own total is a summary of it, however
        # its rows are numbered and whatever else it lists.
        held = [value for row in held_rows if (value := amount(row))]
        if len(held) > 1 and any(abs((amount(row) or 0.0) - sum(held)) <= DEFAULT_ABS_TOL for row in rows):
            return False
        restarts = False
        for i in range(len(header)):
            numbers = _row_numbers([r[i] for r in held_rows if not _is_blank(r[i])])
            later = [n for r in rows if i < len(r) and (n := _item_number(r[i]))]
            if i in measured or not later or not numbers:
                continue
            if _follows(numbers[-1], later[0]):
                return True
            restarts = True

        # A row with no quantity heads or totals a section: the next row opens another.
        sections: List[List[float]] = [[]]
        name = None
        for row in held_rows:
            blank = "quantity" in at and _is_blank(row[at["quantity"]])
            named = row[at["section"]] if "section" in at else None
            if blank or named != name:
                sections.append([])
            name = named
            if not blank and (value := amount(row)):
                sections[-1].append(value)
        amounts = [value for row in rows if (value := amount(row))]
        if not amounts:
            return not restarts and not any(sections)
        # So is one that carries a section's total as one sum, not as a measured line.
        totals = [sum(s) for s in sections if len(s) > 1]
        sums = [amount(row) for row in rows if at.get("quantity", len(row)) >= len(row) or (
            _is_blank(row[at["quantity"]]) or figure_in_words(row[at["quantity"]]) == 1)]
        if any(abs((a or 0.0) - t) <= DEFAULT_ABS_TOL for a in sums for t in totals):
            return False
        return not _are_totals(amounts, sections, restarts)

    @staticmethod
    def _normalize_col(name: str) -> str:
        """Reduce a raw column header to a canonical token for alias matching.

        Strips parenthesized suffixes (currency / unit hints) and a small set of
        trailing currency tokens, then lowercases and replaces spaces/slashes
        with underscores. Lets us match real BOQ headers like 'Rate (SAR)',
        'Amount (USD)', 'Qty.', 'Item No.' against the short alias list.
        """
        from app.core.currencies import CODE_PATTERN
        n = name.strip()
        # Strip any (...) suffix — usually a currency or unit qualifier.
        n = re.sub(r"\s*\([^)]*\)\s*$", "", n)
        # Strip trailing currency tokens with optional punctuation.
        n = re.sub(
            r"[\s,;:]+" + CODE_PATTERN + r"\b\.?$",
            "",
            n,
            flags=re.IGNORECASE,
        )
        # Drop trailing punctuation ("Qty.", "Item No.").
        n = n.rstrip(" .,:;")
        n = n.lower().replace(".", "").replace(" ", "_").replace("/", "_").replace("-", "_")
        # Collapse repeats of underscore so 'item__no' becomes 'item_no'.
        n = re.sub(r"_+", "_", n).strip("_")
        return n

    @staticmethod
    def _numbers_its_rows(ncol: str) -> bool:
        """True for a header with a numbering word after the word it numbers
        ('item_no', 'drawing_number_ref'): it labels rows. Alone ('no'), leading
        ('no_of_units'), totalled ('total_no') or after a word that is itself a
        quantity ('qty_no'), the same word is a count."""
        first, *rest = ncol.split("_")
        counted = first == "total" or {"quantity", "qty", "count"} & {first, *rest}
        return not counted and any(w in ("no", "number") for w in rest)

    # The fields a bill measures, in the order a header naming two of them is
    # read: "Total Qty" is a quantity, "Unit Rate" a rate, "Bill Amount" an
    # amount. Only then does a header name a section or describe the row.
    _MEASURED = ("quantity", "rate", "total", "unit")
    # The words that close a header of labels, whatever is before them.
    _LABELS = ("code", "ref", "reference", "id")
    # A column named only so labels its row: "Mark" D01, D02, D03.
    _ROW_LABELS = (*_LABELS, "mark", "tag")

    def _field_of(self, ncol: str) -> Optional[Tuple[str, Tuple[int, int]]]:
        """The one field a normalized header answers, and how closely: an exact
        alias before one inside a longer header, a real quantity word before a
        bare 'no'. None when it answers none."""
        words = ncol.split("_")
        named: Dict[str, str] = {}
        for field, names in self._COL_MAP.items():
            aliases = [self._normalize_col(n) for n in names]
            if ncol in aliases:
                weak = field == "quantity" and ncol in ("no", "number")
                return field, ((2, 0) if weak else (0, aliases.index(ncol)))
            inside = [c for c in aliases
                      if c in words or ncol.startswith(c + "_") or ncol.endswith("_" + c)]
            if inside:
                named[field] = max(inside, key=len)
        labels = self._numbers_its_rows(ncol)
        if labels:
            named.pop("quantity", None)
        if words[-1] in self._LABELS:
            named = {f: c for f, c in named.items() if f not in self._MEASURED}
        # "Cost per m2", "SAR/m3": money per something is a rate.
        per = "per" in words[1:] or (len(words) > 1 and canon_unit(words[-1]) in ("m", "m2", "m3", "t", "kg", "nr"))
        if per and "quantity" not in named and ("total" in named or self._is_money(words[0])):
            named["rate"] = ncol
        if words[-1] in ("unit", "uom") and "quantity" in named:
            field = "unit"
        elif named.get("description") in ("description", "desc", "item_description"):
            field = "description"
        elif named.get("rate") == "price" and "total" in named:
            field = "total"
        else:
            field = next((f for f in self._MEASURED if f in named), None)
            if field is None:
                field = max(named, key=lambda f: len(named[f]), default=None)
        if field is None:
            return None
        weak = labels or (field == "quantity" and named[field] in ("no", "number"))
        return field, ((3 if labels else 2) if weak else 1, -len(named.get(field, "")))

    @staticmethod
    def _is_money(word: str) -> bool:
        from app.core.currencies import CODE_OR_SYMBOL_PATTERN
        return re.fullmatch(CODE_OR_SYMBOL_PATTERN, word) is not None

    def _columns_by_field(self, columns: List[str]) -> Dict[str, List[str]]:
        """Each field's columns, the closest named first and then left to right.
        A column answers one field only."""
        found = []
        for i, col in enumerate(columns):
            hit = self._field_of(self._normalize_col(col))
            if hit:
                found.append((hit[1], i, hit[0]))
        by_field: Dict[str, List[str]] = {}
        for (closeness, _), i, field in sorted(found):
            # A row-number column and a bare "No." stand in only when no other does.
            if closeness < 2 or field not in by_field:
                by_field.setdefault(field, []).append(columns[i])
        return by_field

    def _bill_columns(self, columns: List[str], rows: List[List[Any]]) -> Tuple[Dict[str, List[str]], str]:
        """Each field's columns (_columns_by_field), the quantity settled by the
        cells where the header does not name it: a bare "No." may count the
        things measured or only number the rows. With it, what to say of that.

        The bill's own amounts choose first (quantity x rate). Else "No." is the
        item number only when its cells number the rows and no other column
        numbers or labels them; the quantity is then the one other column of
        figures of no other field, or none is read. One line is no proof that
        "No." numbers the rows. Beside a label for every row, a "No." that runs
        1, 2, 3 to the last row may be either: with another column of figures
        none is read, and the question is put."""
        by_field = self._columns_by_field(columns)
        bare = by_field.get("quantity", [""])[0]
        if self._normalize_col(bare) not in ("no", "number"):
            return by_field, ""

        def cells(column: str) -> List[Any]:
            return [row[columns.index(column)] for row in rows]

        def written(column: str) -> List[Any]:
            return [c for c in cells(column) if not _is_blank(c)]

        units = written(by_field["unit"][0]) if "unit" in by_field else []

        def may_hold(column: str) -> bool:
            token = self._normalize_col(column)
            hit = self._field_of(token)
            in_unit = _header_unit(column)
            return (column != bare and (hit is None or hit[0] == "quantity") and "%" not in column
                    and not self._numbers_its_rows(token) and token.split("_")[-1] not in self._LABELS
                    # "Width mm" is no quantity of lines measured in nr.
                    and (not units or not in_unit or any(in_one_unit(1.0, in_unit, str(u))[0] for u in units)))

        money = {field: cells(by_field[field][0]) for field in ("rate", "total") if field in by_field}
        # Which column holds what is asked here, not the figures: any one reading for all serves.
        point_groups = bool(point_use(cell for column in (bare, *filter(may_hold, columns)) for cell in cells(column)))

        def figures(column_cells: List[Any]) -> List[Optional[float]]:
            return [None if _is_blank(c) else figure_in_words(c, point_groups=point_groups) for c in column_cells]

        def agrees(column: str) -> bool:
            """Quantity x rate is the amount in most rows that print all three."""
            if len(money) < 2:
                return False
            rows_read = [r for r in zip(figures(cells(column)), figures(money["rate"]), figures(money["total"]))
                         if None not in r]
            right = sum(not _math_mismatch(t, q, rate, DEFAULT_REL_TOL, DEFAULT_ABS_TOL) for q, rate, t in rows_read)
            return right * 2 > len(rows_read)

        others = [c for c in columns if may_hold(c) and written(c) and None not in figures(written(c))]
        found = [c for c in others if agrees(c)]
        if not found:
            is_label = not any(f is not None for f in figures(cells(bare)))
            numbers = _row_numbers(written(bare))
            numbered_apart = any(
                len(_row_numbers(written(c))) >= max(len(numbers), 1) for c in columns
                if c != bare and c not in (*by_field.get("rate", ()), *by_field.get("total", ())))
            labelled = any(
                self._normalize_col(c) in self._ROW_LABELS and len(set(marks := [str(m).strip() for m in written(c)]))
                == len(rows) and all(m[:1].isalpha() for m in marks) for c in columns)
            both_ways = bool(labelled and others and len(numbers) > 2 and numbers == [(n,) for n in range(1, len(rows) + 1)])
            if both_ways:
                by_field.pop("quantity")
                return by_field, (f"No quantity is read: '{bare}' runs 1, 2, 3 and may number the rows or count them. Say "
                                  f"which holds the quantity: {', '.join(repr(c) for c in (bare, *others))}.")
            if labelled or (len(numbers) == 1 and not others):
                numbers = []
            if agrees(bare) or not (is_label or (numbers and not numbered_apart)):
                unsettled = others if not numbered_apart and not agrees(bare) else []
                return by_field, (f"'{bare}' is read as the quantity: its figures do not number the rows. Not read as "
                                  f"one: {', '.join(repr(c) for c in unsettled)}." if unsettled else "")
            found = others
        if len(found) == 1:
            return {**by_field, "quantity": found}, (
                f"'{bare}' is read as the item number and '{found[0]}' as the quantity, by the figures they hold.")
        by_field.pop("quantity")
        return by_field, (f"No quantity is read: '{bare}' is read as the item number and "
                          + (f"any of {', '.join(repr(c) for c in found)} may hold the quantity." if found
                             else "no other column holds quantities."))

    def _resolve_columns(self, columns: List[str]) -> Dict[str, str]:
        """The actual column each field is read from."""
        return {field: names[0] for field, names in self._columns_by_field(columns).items()}

    def _process_dataframe(self, df, params: Dict) -> Dict:
        df.columns = [str(c).strip() for c in df.columns]
        by_field, quantity_said = self._bill_columns(list(df.columns), df.values.tolist())
        resolved = {field: names[0] for field, names in by_field.items()}
        point_groups = _point_use_of({field: list(df.columns).index(resolved[field]) for field in ("quantity", "rate", "total")
                                      if list(df.columns).count(resolved.get(field)) == 1}, df.values.tolist())

        include_zero = params.get("include_zero_qty", self.config.get("include_zero_qty", False))
        currency = params.get("currency") or self.config.get("currency") or ""

        line_items: List[Dict] = []
        section_totals: Dict[str, float] = {}
        warnings: List[str] = []
        skipped_items: List[Dict] = []
        unread_cells: List[Dict] = []
        left_out: List[Dict] = []

        lone_points: List[Tuple[str, Any]] = []
        no_unit = 0

        quantity_col_resolved = "quantity" in resolved
        if quantity_said:
            warnings.append(quantity_said)
        if not quantity_col_resolved:
            warnings.append(
                "No quantity column detected; zero-quantity filter disabled and all rows retained."
            )

        if "rate" not in resolved:
            warnings.append("No rate column detected; every line's rate reads as 0.")
        for field in ("quantity", "rate", "total"):
            if len(by_field.get(field, ())) > 1:
                first, *others = by_field[field]
                warnings.append(f"More than one {'amount' if field == 'total' else field} column: '{first}' was read; "
                                f"not read: {', '.join(repr(o) for o in others)}.")

        for _, row in df.iterrows():
            description = str(row.get(resolved.get("description", ""), "")).strip()
            if not description or description.lower() == "nan":
                continue

            lone_points += [(f"{description} {'amount' if field == 'total' else field}", row.get(resolved[field]))
                            for field in ("quantity", "rate", "total") if field in resolved]
            raw_qty = row.get(resolved.get("quantity", ""), 0)
            unit_raw = str(row.get(resolved.get("unit", ""), "")).strip()
            try:
                figure, own_unit = _quantity_cell(raw_qty, point_groups)
            except ValueError:
                skipped_items.append({"description": description, "raw_value": raw_qty})
                continue
            qty, unit_raw, why = in_one_unit(figure, own_unit, "" if _is_blank(unit_raw) else unit_raw)
            if why:
                skipped_items.append({"description": description, "raw_value": raw_qty, "why": why})
                continue
            figures = {}
            for field in ("rate", "total"):
                cell = row.get(resolved.get(field, ""), 0)
                try:
                    figures[field] = _to_float(cell, point_groups)
                except ValueError:
                    figures[field] = 0.0
                    unread_cells.append({"description": description, "column": field, "raw_value": str(cell)})
            rate, total = figures["rate"], figures["total"]
            if quantity_col_resolved and not include_zero and qty == 0:
                # A heading prints no figure and no unit; a line that does is reported.
                unit_cell = row.get(resolved.get("unit", ""), "")
                if rate or total or not _is_blank(raw_qty) or not _is_blank(unit_cell):
                    left_out.append({"description": description,
                                     "quantity": "" if _is_blank(raw_qty) else str(raw_qty).strip(),
                                     "unit": "" if _is_blank(unit_cell) else str(unit_cell).strip(),
                                     "rate": rate, "amount": total})
                continue

            if total == 0 and qty > 0 and rate > 0:
                total = qty * rate

            # A stated unit that contradicts the work type (CESMM4/POMI) is kept
            # and flagged; a blank one stays not stated.
            unit, unit_source, unit_suspect, unit_expected = reconcile_unit(
                unit_raw, description
            )
            no_unit += not unit
            section = str(row.get(resolved.get("section", ""), "General")).strip()
            if section.lower() == "nan":
                section = "General"

            item_key = description.lower().replace(" ", "_")[:50]

            line_items.append(
                {
                    "item_key": item_key,
                    "description": description,
                    "quantity": qty,
                    **({"quantity_as_written": str(raw_qty).strip()} if qty != figure else {}),
                    "unit": unit,
                    "unit_source": unit_source,
                    "unit_suspect": unit_suspect,
                    "unit_expected": unit_expected,
                    "unit_cost": rate,
                    "total_cost": round(total, 2),
                    "section": section,
                    "currency": currency,
                }
            )
            section_totals[section] = section_totals.get(section, 0.0) + total

        total_cost = sum(i["total_cost"] for i in line_items)
        cost_breakdown = {
            section: {
                "total": round(v, 2),
                "percentage": round(v / total_cost * 100, 1) if total_cost > 0 else 0,
            }
            for section, v in sorted(section_totals.items(), key=lambda x: x[1], reverse=True)
        }

        result = {
            "status": "success",
            "item_count": len(line_items),
            "total_cost": round(total_cost, 2),
            "currency": currency,
            "line_items": line_items,
            "cost_breakdown": cost_breakdown,
            "sections": list(section_totals.keys()),
            "columns_detected": resolved,
        }
        if unread_cells:
            warnings.append(
                f"{_plural(len(unread_cells), 'rate or amount cell')} could not be read as a number; "
                "each reads as 0 in its line and is listed in unread_cells."
            )
            result["unread_cells"] = unread_cells
        if skipped_items:
            warnings.append(
                f"{_plural(len(skipped_items), 'row')} left out of the lines and the total: the quantity could not be "
                "read as one number, or is in a unit that does not turn into the line's. See skipped_items."
            )
        if left_out:
            warnings.append(
                f"{_plural(len(left_out), 'row')} with a blank or zero quantity left out of the lines and the "
                f"total; their own printed amounts add up to {round(sum(r['amount'] for r in left_out), 2):,.2f}. "
                "See rows_left_out."
            )
            result["rows_left_out"] = left_out
        if no_unit:
            warnings.append(f"{_plural(no_unit, 'line')} with no unit stated: kept as not stated (unit_source), none is "
                            "guessed.")
            result["lines_with_no_unit"] = no_unit
        point_cells, point_note = lone_point_reading(lone_points, point_groups)
        if point_cells:
            warnings.append(point_note)
            result["lone_point_cells"] = point_cells
        if warnings:
            result["warnings"] = warnings
        if skipped_items:
            result["skipped_items"] = skipped_items
        return result


def _header_unit(column: str) -> str:
    """The unit a column header ends with, after its name: "Width mm", "Weight (kg)"."""
    return split_unit_suffix("_".join(re.sub(r"[()\[\]]", " ", column).split()))[1]


_ITEM_NUMBER_RE = re.compile(r"\(?(\d+(?:\.\d+)*)([a-z])?[.):]*", re.IGNORECASE)


def _item_number(cell: Any) -> Tuple[int, ...]:
    """The parts of an item number: 3, 1.2 and 4b are (3,), (1, 2) and (4, 2).
    () for a cell that is none."""
    text = str(int(cell)) if isinstance(cell, float) and cell.is_integer() else str(cell).strip()
    m = _ITEM_NUMBER_RE.fullmatch(text)
    if not m:
        return ()
    return (*map(int, m.group(1).split(".")), *([ord(m.group(2).lower()) - 96] if m.group(2) else []))


def _follows(a: Tuple[int, ...], b: Tuple[int, ...]) -> bool:
    """True when item ``b`` comes right after ``a``: 3 after 2, 2.1 after 1.4 or after 2."""
    def opens(parts: Tuple[int, ...]) -> bool:
        return all(p in (0, 1) for p in parts)

    if not a or not b:
        return False
    return (len(b) > len(a) and b[:len(a)] == a and opens(b[len(a):])) or any(
        b[:k] == a[:k] and len(b) > k and b[k] == a[k] + 1 and opens(b[k + 1:]) for k in range(len(a)))


def _row_numbers(cells: List[Any]) -> List[Tuple[int, ...]]:
    """The item numbers of cells that number the rows: 1, 2, 3 or 1.1, 1.2, 2.1
    in order, over the whole table or again from 1 in each section of it. []
    when they do not. A cell that opens with a letter heads a section."""
    read = [_item_number(c) for c in cells if not str(c).strip()[:1].isalpha()]
    in_order = bool(read) and () not in read and read[0][-1] in (0, 1) and all(
        _follows(a, b) or (a != b and b[-1] == 1) for a, b in zip(read, read[1:]))
    return read if in_order else []


def _are_totals(amounts: List[float], sections: List[List[float]], restarts: bool) -> bool:
    """True when a later table's amounts are totals of the rows already held,
    given section by section: they add up to all of them, or half of them or
    more are totals of sections, or of the rows from the first on, run by run.
    ``restarts`` says that the table numbers its rows from 1 again."""
    held = [a for section in sections for a in section]
    lines = amounts[:-1] if len(amounts) > 1 and abs(amounts[-1] - sum(amounts[:-1])) <= DEFAULT_ABS_TOL else amounts
    if (len(lines) < len(held) or (restarts and len(held) == 1)) and abs(sum(lines) - sum(held)) <= DEFAULT_ABS_TOL:
        return True
    totals = [sum(s) for s in (*sections, held) if len(s) > 1]
    if 2 * sum(any(abs(a - t) <= DEFAULT_ABS_TOL for t in totals) for a in lines) >= max(len(lines), 1):
        return True
    rows_to = {round(sum(held[:n]) * 100): n for n in range(1, len(held) + 1)}
    said = rows = 0
    for n in range(1, len(lines) + 1):
        if round(sum(lines[:n]) * 100) not in rows_to:
            break
        said, rows = n, rows_to[round(sum(lines[:n]) * 100)]
    return rows > said and 2 * said >= len(lines) and (said > 1 or restarts)


#: How many of a list a warning names; the list itself is returned whole.
_NAMED_AT_MOST = 20


def _pages_and_rows(tables: List[Dict[str, Any]]) -> str:
    """Where each table stands and how many rows it has."""
    return ("; ".join(f"page {t['page']}, {_plural(t['rows'], 'row')}" for t in tables[:_NAMED_AT_MOST])
            + ("; ..." if len(tables) > _NAMED_AT_MOST else ""))


def _is_blank(val) -> bool:
    """An empty bill cell: nothing, the 'nan' pandas makes of nothing, or a dash."""
    return val is None or str(val).strip().lower() in ("", "nan", "none", "nat", "-", "\u2013", "\u2014")


def _point_use_of(at: Dict[str, int], rows: Iterable[List[Any]]) -> Optional[bool]:
    """How a bill uses the point: by the figures of its quantity, rate and
    amount columns, which stand ``at``, or by a row whose own sum shows it."""
    rows, columns = list(rows), [at[f] for f in ("quantity", "rate", "total") if f in at]
    return point_use((r[i] for r in rows for i in columns if i < len(r)),
                     (tuple(r[i] for i in columns) for r in rows if len(columns) == 3 and max(columns) < len(r)))


def _to_float(val, point_groups: Optional[bool] = None) -> float:
    """The figure in a bill cell; a blank cell is 0.0. Raises ``ValueError``
    for a cell that holds something else ("Lot", "Provisional Sum"), so a
    caller can tell an unreadable cell from a true zero."""
    if _is_blank(val):
        return 0.0
    number = read_number(val, point_groups=point_groups)
    if number is None:
        raise ValueError(f"not a number: {val!r}")
    return number


def _quantity_cell(val, point_groups: Optional[bool] = None) -> Tuple[float, str]:
    """The figure in a quantity cell and the unit written with it ("5 t"), ""
    when none is. Raises ``ValueError`` as ``_to_float`` does."""
    unit = unit_written(val)
    figure = figure_in_words(val, point_groups=point_groups) if unit else None
    return (_to_float(val, point_groups), "") if figure is None else (figure, unit)


def _row_figures(row: List[Any], at: Dict[str, int], point_groups: Optional[bool] = None) -> Dict[str, Optional[float]]:
    """The quantity, rate and amount of a bill row whose fields stand ``at``:
    those not blank, the quantity in the row's unit, None for one that is not
    one number."""
    cells = {f: row[i] for f, i in at.items() if i < len(row) and not _is_blank(row[i])}
    read: Dict[str, Optional[float]] = {}
    for field in ("quantity", "rate", "total"):
        if field in cells:
            try:
                if field == "quantity":
                    figure, own = _quantity_cell(cells[field], point_groups)
                    read[field] = in_one_unit(figure, own, str(cells.get("unit", "")))[0]
                else:
                    read[field] = _to_float(cells[field], point_groups)
            except ValueError:
                read[field] = None
    return read
