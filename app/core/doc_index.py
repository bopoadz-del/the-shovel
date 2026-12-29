"""Document index — text extraction, chunking, and per-project index persistence.

Roadmap V2 · Stream C — Phase C1.

This module builds a searchable text index for each project's documents.
It reuses file_crypto for transparent decryption and app.core.projects for
document metadata. No TF-IDF or search logic lives here — that is Phase C2.

Public API
----------
* ``extract_document_text(file_path, filename) -> str``
    Extract plaintext from a single document. Returns "" on any error.
* ``chunk_text(text, words_per_chunk=500) -> list[str]``
    Split text into word-count-bounded chunks.
* ``index_project(project_id) -> dict``
    Build (or rebuild) the full index for a project and persist it.
* ``index_document(project_id, document_id) -> dict``
    Incrementally add / replace one document in an existing index.
* ``invalidate_project(project_id) -> None``
    Delete the on-disk index so the next call rebuilds from scratch.
* ``_load_index(project_id) -> dict | None``
    Read a project's stored index; None if absent.
* ``init_db() -> None``
    Ensure the index DB schema exists and import any legacy JSON indexes.
* ``_data_dir() -> str``
    DATA_DIR env at call time, with tempfile fallback.

The index is persisted in the unified The Fork DB (one JSON row per project),
so the read-modify-write in ``index_document`` runs in a real transaction —
concurrent updates, including across worker processes, serialise instead of
overwriting each other.

SQLAlchemy-backed via app.core.db — unified The Fork schema.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import json
import logging
import logging as _logging
import os
import re
import sqlite3
import contextlib
import tempfile
import threading
import zlib
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import delete, func, insert, select, text, update
from sqlalchemy.engine import Connection
from sqlalchemy.orm import Session

from app.core import byte_store
from app.core import file_crypto
from app.core import projects as _projects
from app.core.db import SessionLocal, engine, get_database_url, get_engine
from app.core.models import DocIndex, DocIndexEntry, Project
from app.core.subprocess_env import scrubbed_env

logger = logging.getLogger(__name__)


# Extensions we know how to extract text from.
#
# .kmz/.kml (geospatial containers) are DELIBERATELY EXCLUDED. A 2026-09 RAG
# data-quality incident found 260 .kmz documents had produced 11,630 chunks
# across the index, and auditing them found 146 GIS attribute tables
# (key=value rows with coordinates), 39 pure CAD entity dumps ("Cameras |
# Paths | Model | Polyline [9CA0] | Hatch [771B]"), 34 near-empty fragments,
# and 41 bare name lists -- none of it retrievable prose, at ~45 chunks/doc.
# The owner's ruling was NO kmz in the RAG at all. Reuse this constant rather
# than adding a parallel kmz/kml check elsewhere -- see the matching
# UNSUPPORTED_TYPE guard in app/core/ingest_status.py.
# Derived, never declared here: the RAG ingests text formats only (see
# ingest_status.TEXT_BEARING_EXTS and docs/INGEST_EXCLUSION_RULE.md).
from app.core import text_extractors as _text_extractors  # noqa: E402
from app.core.ingest_status import TEXT_BEARING_EXTS as _TEXT_BEARING_EXTS  # noqa: E402

_SUPPORTED_EXTS = _TEXT_BEARING_EXTS

# A PDF whose recovered text-layer is shorter than this is treated as a
# scanned / image-only PDF and re-extracted via OCR.
_PDF_OCR_THRESHOLD = 30

# Skip PDFs above this size entirely. Multi-hundred-MB scanned drawing sets
# (e.g. 450 MB) OOM the 2 GB worker during fitz load / OCR.
_DEFAULT_PDF_MAX_SIZE_MB = 100.0
# For PDFs above this size, do NOT run OCR — only extract any existing text
# layer. 25 MB was too tight: a live priced BOQ (a scanned ~28 MB
# "...-BOQ-... (Priced).pdf") is a scan, so its item codes
# never entered the search index. 32 MB covers that file
# with headroom; page-at-a-time OCR + isolated children still bound memory.
_DEFAULT_PDF_OCR_MAX_SIZE_MB = 32.0
# Default OCR page budget. 40 left later demolition items unindexed
# ("PARTIAL searchable"). 80 covers a typical bill; BOQ-named files get a
# higher cap via PDF_OCR_BOQ_PAGE_CAP.
_DEFAULT_PDF_OCR_PAGE_CAP = 80
_DEFAULT_PDF_OCR_BOQ_PAGE_CAP = 160
# Admin / force-OCR budget. A live scanned priced BOQ ran to 370 pages;
# 160 left later CESMM rows unindexed even when OCR ran.
_DEFAULT_PDF_OCR_FORCE_PAGE_CAP = 400
# Isolated page-batch size for large scans. A timeout/OOM on pages 41-60
# then keeps pages 1-40 instead of ZERO_CHUNK'ing the whole document.
_DEFAULT_PDF_OCR_BATCH_PAGES = 20
# Files above this size extract in isolated page batches (the old 20 MB
# BOQ parser / OCR-skip cliff).
_DEFAULT_PDF_BATCH_MIN_MB = 20.0

# Ceiling on the TEXT a single document may accumulate. The size guards above
# bound the input; nothing bounded the output, so a long text-layer PDF grew
# `parts` without limit and paid for it twice more in chunking and embedding.
# Set well above anything real in this corpus (the largest Vol 2 specification
# extracts ~2.2M chars) so it only catches runaway documents.
_MAX_EXTRACT_CHARS = int(os.getenv("DOC_MAX_EXTRACT_CHARS", "12000000"))


def _env_float(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value >= 0 else default


def _env_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value >= 0 else default


def pdf_max_size_mb() -> float:
    """Skip-the-whole-PDF ceiling. Read at call time so env changes apply."""
    return _env_float("PDF_MAX_SIZE_MB", _DEFAULT_PDF_MAX_SIZE_MB)


def pdf_ocr_max_size_mb(filename: str = "") -> float:
    """Above this, OCR is skipped (text layer only). Call-time env read.

    BOQ-named files use ``PDF_OCR_BOQ_MAX_SIZE_MB`` (default: the whole-PDF
    ceiling). A leftover dashboard ``PDF_OCR_MAX_SIZE_MB=25`` must not
    re-skip the live priced bill, and Fernet ciphertext (~33% larger than
    the recorded plaintext size) must not be compared against this gate —
    callers must pass ``_document_size_mb``.
    """
    if filename and _BOQ_NAME_RE.search(filename):
        return _env_float("PDF_OCR_BOQ_MAX_SIZE_MB", pdf_max_size_mb())
    return _env_float("PDF_OCR_MAX_SIZE_MB", _DEFAULT_PDF_OCR_MAX_SIZE_MB)


def pdf_ocr_page_cap(filename: str = "") -> int:
    """OCR page budget for this PDF.

    BOQ-named files (priced bills, demolition BOQs) use a higher default so
    later item codes are not dropped by the generic cap. Read at call time
    so a dashboard env change takes effect without re-importing this module.
    """
    if filename and _BOQ_NAME_RE.search(filename):
        return _env_int("PDF_OCR_BOQ_PAGE_CAP", _DEFAULT_PDF_OCR_BOQ_PAGE_CAP)
    return _env_int("PDF_OCR_PAGE_CAP", _DEFAULT_PDF_OCR_PAGE_CAP)


def pdf_ocr_force_page_cap() -> int:
    """Admin reindex budget so a 370-page scanned BOQ is not capped at 160."""
    return _env_int("PDF_OCR_FORCE_PAGE_CAP", _DEFAULT_PDF_OCR_FORCE_PAGE_CAP)


def _document_size_mb(file_path: str) -> float:
    """Plaintext megabytes. ``os.path.getsize`` is ciphertext when encryption
    is on (Fernet base64 inflates ~33%) and is the wrong input to the OCR
    skip — 26.9 MB recorded / ~36 MB on disk sat above the 32 MB gate.
    """
    try:
        return file_crypto.plaintext_size(file_path) / (1024 * 1024)
    except Exception:
        logger.warning(
            "plaintext_size failed for %s; falling back to on-disk size",
            file_path, exc_info=True,
        )
        try:
            return os.path.getsize(file_path) / (1024 * 1024)
        except OSError:
            return 0.0


def pdf_ocr_batch_pages() -> int:
    return max(1, _env_int("PDF_OCR_BATCH_PAGES", _DEFAULT_PDF_OCR_BATCH_PAGES))


def pdf_batch_min_mb() -> float:
    return _env_float("PDF_BATCH_MIN_MB", _DEFAULT_PDF_BATCH_MIN_MB)


# Share of the pages read that must lack a text layer before a PDF counts as
# a scan (``_mostly_without_text``). Below it, empty pages are figures/maps in
# a text document: counted on the row, not a reason to call the body missing.
_DEFAULT_PDF_SCANNED_EMPTY_PAGE_SHARE = 0.5


def pdf_scanned_empty_page_share() -> float:
    """``PDF_SCANNED_EMPTY_PAGE_SHARE`` in (0, 1]; anything else -> default."""
    share = _env_float("PDF_SCANNED_EMPTY_PAGE_SHARE", _DEFAULT_PDF_SCANNED_EMPTY_PAGE_SHARE)
    if not 0 < share <= 1:
        return _DEFAULT_PDF_SCANNED_EMPTY_PAGE_SHARE
    return share


# Whole-document ceiling for admin-added reference works. A reference work is
# uploaded once as one document and always extracts in isolated page batches,
# so it is not held to ``PDF_MAX_SIZE_MB`` (the live-upload skip ceiling).
_DEFAULT_ADMIN_KNOWLEDGE_PDF_MAX_MB = 200.0

#: Document provenances that are processed as whole documents (page batches,
#: own size ceiling) rather than under the per-upload PDF ceiling.
WHOLE_DOCUMENT_PROVENANCES = frozenset({"admin_knowledge"})


def admin_knowledge_pdf_max_mb() -> float:
    """``ADMIN_KNOWLEDGE_PDF_MAX_MB``: skip ceiling for whole reference works."""
    return _env_float("ADMIN_KNOWLEDGE_PDF_MAX_MB", _DEFAULT_ADMIN_KNOWLEDGE_PDF_MAX_MB)


def is_whole_document(doc: dict[str, Any] | None) -> bool:
    """True when ``doc`` is processed as one whole document in page batches."""
    meta = _projects.coerce_document_metadata((doc or {}).get("metadata"))
    return meta.get("provenance") in WHOLE_DOCUMENT_PROVENANCES


# Ingest profiles are chosen by how a document arrives, never by its name.
# ``user_upload`` (a platform user's upload, the default) keeps today's size
# gates. ``corpus_build`` (the Drive walk, the admin re-index) builds the RAG:
# no whole-file size ceiling and no size-based OCR skip. Memory stays bounded
# by the isolated page batches; OCR pages stay bounded by the page budget.
PROFILE_USER_UPLOAD = "user_upload"
PROFILE_CORPUS_BUILD = "corpus_build"
INGEST_PROFILES = frozenset({PROFILE_USER_UPLOAD, PROFILE_CORPUS_BUILD})


def _checked_profile(profile: str) -> str:
    """``profile`` if it is a known ingest profile; raises ValueError otherwise."""
    if profile not in INGEST_PROFILES:
        raise ValueError(f"unknown ingest profile: {profile!r}")
    return profile


def _pdf_hits_size_gate(file_path: str, filename: str) -> bool:
    """True when a size gate (batching, OCR skip, whole-file skip) applies."""
    size_mb = _document_size_mb(file_path)
    gates = [pdf_batch_min_mb(), pdf_ocr_max_size_mb(filename), pdf_max_size_mb()]
    return any(gate > 0 and size_mb > gate for gate in gates)


def _extract_for_profile(
    file_path: str, filename: str, profile: str,
) -> tuple[str, dict[str, Any]]:
    """``_extract_with_meta`` under the gates of ``profile``.

    Under ``corpus_build`` a PDF that any size gate touches is read in
    isolated page batches with no whole-file ceiling and no size-based OCR
    skip; every other document extracts exactly as a user upload does.
    """
    corpus_build = _checked_profile(profile) == PROFILE_CORPUS_BUILD
    if corpus_build and _ext_of(filename) == ".pdf" and _pdf_hits_size_gate(file_path, filename):
        return _extract_with_meta(
            file_path, filename,
            whole_document=True, max_size_mb=0.0, ocr_size_gate=False,
        )
    return _extract_with_meta(file_path, filename)


# How many leading letters/digits of a chunk are matched against the extracted
# text to find the page the chunk starts on (``chunk_start_pages``).
_DEFAULT_CHUNK_PAGE_PROBE_CHARS = 48
_MIN_CHUNK_PAGE_PROBE_CHARS = 8


def chunk_page_probe_chars() -> int:
    return max(_MIN_CHUNK_PAGE_PROBE_CHARS,
               _env_int("CHUNK_PAGE_PROBE_CHARS", _DEFAULT_CHUNK_PAGE_PROBE_CHARS))

# In-process guard around index writes. Cross-process safety comes from the
# SQLite BEGIN IMMEDIATE transaction in _update_index; this lock just avoids
# threads in one process contending on the DB lock unnecessarily.
_INDEX_LOCK = threading.RLock()
_initialized = False
_initialized_for_url: str | None = None


# ── sync → async bridge ────────────────────────────────────────────────────────

def _run_sync(coro):
    """Run an async coroutine to completion from synchronous code.

    ``extract_document_text`` is sync but the OCR block is async. This bridge
    handles both call contexts:

    * No event loop running (plain sync indexing) → ``asyncio.run``.
    * A loop IS already running (``search_project_documents`` lazily triggers
      ``index_project`` → ``extract_document_text`` from inside the running
      loop) → run the coroutine on a FRESH loop inside a worker thread, so we
      never hit "asyncio.run() cannot be called from a running event loop".
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        # No loop running in this thread — safe to drive one directly.
        return asyncio.run(coro)

    # A loop is already running here; offload to a worker thread with its own.
    def _worker():
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_worker).result()


_DEFAULT_IMAGE_OCR_MAX_PIXELS = 6_000_000


# OCR page quality floor (mechanism, not a per-document rule). An OCR'd page
# whose output is below the character floor or carries no alphanumeric density
# is line-work noise, not retrievable text -- the .kmz incident's lesson: a
# chunk that exists but holds nothing usable must not enter the index. Such a
# page is never emitted as a chunk and is counted in ``ocr_unusable_pages``.
# Calibrated so a short real OCR line (an item code, "ocr text 0") counts as
# usable: the floor is a noise backstop, the alphanumeric-density check is the
# primary signal. Env-tunable via OCR_PAGE_MIN_CHARS.
_DEFAULT_OCR_PAGE_MIN_CHARS = 10
_DEFAULT_OCR_PAGE_MIN_ALNUM_SHARE = 0.5


def ocr_page_min_chars() -> int:
    """Character floor for OCR output. Read at call time so env changes apply."""
    return max(0, _env_int("OCR_PAGE_MIN_CHARS", _DEFAULT_OCR_PAGE_MIN_CHARS))


def ocr_page_min_alnum_share() -> float:
    """Minimum share of non-whitespace characters that must be alphanumeric."""
    try:
        value = float(os.getenv("OCR_PAGE_MIN_ALNUM_SHARE", str(_DEFAULT_OCR_PAGE_MIN_ALNUM_SHARE)))
    except ValueError:
        return _DEFAULT_OCR_PAGE_MIN_ALNUM_SHARE
    return max(0.0, min(1.0, value))


def ocr_page_usable(text: str) -> bool:
    """True when OCR output is worth indexing.

    Below the character floor, or without alphanumeric density (a wall of
    separators, boxes or table rules), the page is counted unusable rather
    than emitted -- never silently, the count lands on the ledger.
    """
    if len(text or "") < ocr_page_min_chars():
        return False
    non_space = [ch for ch in text if not ch.isspace()]
    if not non_space:
        return False
    alnum = sum(1 for ch in non_space if ch.isalnum())
    return alnum / len(non_space) >= ocr_page_min_alnum_share()










def _ocr_dpi_for_page(width_pt: float, height_pt: float,
                      base_dpi: int, max_pixels: int) -> int:
    """The dpi to render a page at so the bitmap never exceeds ``max_pixels``.

    F26 (live OOM 2026-08-15): dpi alone does not bound memory — an A1 CAD
    sheet at 150 dpi is a ~35-megapixel bitmap, and rendering one during a
    sync reindex took the box from 585 MB to the 2 GB ceiling in one minute
    and dropped the service. The PIXEL COUNT is the real bound: small pages
    keep the full dpi, large sheets scale down proportionally (floor 50 dpi
    so text stays legible enough for OCR to try).
    """
    w_in = max(float(width_pt), 1.0) / 72.0
    h_in = max(float(height_pt), 1.0) / 72.0
    px = (w_in * base_dpi) * (h_in * base_dpi)
    if px <= max_pixels:
        return base_dpi
    return max(50, int(base_dpi * (max_pixels / px) ** 0.5))


class UnreadPage(str):
    """The empty text of a page whose picture could not be read, with the
    ``reason``. A page that was read and holds nothing is a plain ""."""

    reason: str = ""

    @classmethod
    def because(cls, exc: BaseException) -> "UnreadPage":
        page = cls("")
        page.reason = f"{type(exc).__name__}: {exc}"[:300]
        logger.warning("a page picture was not read: %s", page.reason)
        return page


def _ocr_pdf_page(page) -> str:
    """OCR a single ``fitz`` page via a rendered pixmap.

    MEMORY-BOUNDED twice over: the rendered pixel count is capped via
    ``_ocr_dpi_for_page`` (large CAD sheets scale down instead of ballooning
    — see F26), and the pixmap is dropped and the temp PNG deleted before
    returning, so OCR'ing a long scan one page at a time can never accumulate
    bitmaps and OOM the 2 GB box. Never raises — an error gives an
    ``UnreadPage``: empty like a blank page, but it says why.
    """
    try:
        import pytesseract
        from PIL import Image

        from app.blocks.ocr import _ocr_lang
    except Exception as exc:  # noqa: BLE001
        return UnreadPage.because(exc)
    base_dpi = int(os.getenv("PDF_OCR_DPI", "150"))
    max_px = int(os.getenv("PDF_OCR_MAX_PIXELS", "6000000"))
    tmp_path: str | None = None
    pix = None
    try:
        # Inside the try: an exotic page object without .rect must degrade to
        # "" like every other OCR failure, never raise out of the helper.
        dpi = _ocr_dpi_for_page(page.rect.width, page.rect.height, base_dpi, max_px)
        pix = page.get_pixmap(dpi=dpi)
        fd, tmp_path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        pix.save(tmp_path)
        with Image.open(tmp_path) as img:
            return pytesseract.image_to_string(img, lang=_ocr_lang())
    except Exception as exc:  # noqa: BLE001
        return UnreadPage.because(exc)
    finally:
        pix = None  # free the bitmap immediately
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                logger.warning(
                    "swallowed %s in _ocr_pdf_page() — continuing",
                    "Exception", exc_info=True,
                )


def _pdf_tables_enabled(file_path: str, readable_path: str | None = None) -> bool:
    """Whether to run pdfplumber table extraction on this PDF.

    pdfplumber loads the whole PDF into memory, which is the OOM hazard on the
    2 GB box for large scans. Skip it above ``PDF_TABLES_MAX_MB`` — per-page OCR
    still captures the text, and image-only scans have no extractable tables
    anyway. Digital table BOQs (small files) keep the table extraction.

    F26b (live OOM 2026-08-15, the SECOND one): file size is not the only
    proxy for cost. A 5 MB vector CAD plot carried ~110,000 drawing objects
    PER A1 PAGE; pdfplumber materialises a Python object for every path, and
    the sync reindex took the box down again after the pixmap bound shipped.
    Sheets larger than ``PDF_TABLES_MAX_PAGE_PT`` on their long side (default
    1250 pt ≈ just over A3) are drawings, not table BOQs — table extraction
    is skipped for them outright.

    THIRD instance of the same lesson (2026-08-23): neither gate above catches
    a long ORDINARY document. Vol 2 Specification parts 4 and 8 are plain A4,
    7.5 MB and 12.8 MB — under the size bar, under the page-size bar — but 738
    and 387 pages. Measured on those two files, table extraction is essentially
    the entire cost::

        part 4 (738 pp)   tables on: 4191 MB / 173s     off: 122 MB / 10s
        part 8 (387 pp)   tables on: 2094 MB /  93s     off: 154 MB /  6s

    That is ~97% of peak memory and ~94% of wall-clock, and 4191 MB is what
    OOM-killed a 4 GB instance outright before extraction was isolated. It
    also explains a document that SUCCEEDED: a 36 MB / 419-page file extracted
    in 3s because the size gate had already skipped pdfplumber for it.

    Cost scales with page count at roughly 5.5 MB/page on this corpus, so the
    default of 200 pages holds pdfplumber near 1.1 GB — inside the extraction
    child's 1536 MB budget with room for the text layer (~150 MB) and OCR.
    Losing table extraction on such a document costs structure, not content:
    the cell text is already in the text layer that fitz reads. Digital table
    BOQs, which are what this feature exists for, are tens of pages and are
    unaffected.
    """
    try:
        # Default matches the 32 MB OCR plaintext gate so a 26.9 MB priced
        # BOQ is not skipped on size alone. Measure plaintext — Fernet
        # ciphertext is ~33% larger (same class as #449). An explicit
        # PDF_TABLES_MAX_MB still wins (ops OOM knob). The page-count
        # gate below still skips a 368-page scan.
        raw = (os.getenv("PDF_TABLES_MAX_MB") or "").strip()
        if raw:
            try:
                max_mb = float(raw)
            except ValueError:
                max_mb = _DEFAULT_PDF_OCR_MAX_SIZE_MB
        else:
            max_mb = max(pdf_ocr_max_size_mb(), _DEFAULT_PDF_OCR_MAX_SIZE_MB)
        if max_mb > 0 and _document_size_mb(file_path) > max_mb:
            return False
        max_page_pt = float(os.getenv("PDF_TABLES_MAX_PAGE_PT", "1250"))
        max_pages = int(os.getenv("PDF_TABLES_MAX_PAGES", "200"))
        probe = readable_path or file_path
        try:
            import fitz
            with fitz.open(probe) as _doc:
                if max_pages > 0 and _doc.page_count > max_pages:
                    return False
                for _page in _doc:
                    if max(_page.rect.width, _page.rect.height) > max_page_pt:
                        return False
        except Exception:
            # Unreadable via fitz here — let the main extractor decide; the
            # size gate above still holds. LOGGED, not silent: a probe that
            # always throws would silently disable the page-size half of the
            # OOM guard, which is precisely how the second dense-CAD OOM got
            # through (F26b).
            logger.warning(
                "swallowed %s probing page size in _pdf_tables_enabled(%s) — "
                "size gate still applies",
                "Exception", probe, exc_info=True,
            )
        return True
    except Exception:
        return False


def _pdf_tables_markdown(plumber_page) -> str:
    """Extract a pdfplumber page's tables as pipe-delimited rows so BOQ /
    schedule line items survive as retrievable text. Never raises."""
    try:
        tables = plumber_page.extract_tables() or []
    except Exception:
        return ""
    rows: list[str] = []
    for tbl in tables:
        for row in tbl or []:
            cells = [str(c).strip() if c is not None else "" for c in row]
            for unfolded in _unfold_table_row(cells):
                if any(unfolded):
                    rows.append(" | ".join(unfolded))
    return "\n".join(rows)


def _unfold_table_row(cells: list[str]) -> list[list[str]]:
    """Split one folded pdfplumber row back into the rows it holds.

    A table ruled only at its top, under its header and at its bottom (the
    usual "open" layout) has no horizontal edge between body rows, so
    ``extract_tables`` returns the whole body as ONE row whose cells hold
    every row's value joined by newlines. Joined as-is, the body collapses
    into the header plus a single garbled row and the values pair with the
    wrong labels. When every non-empty cell (at least two) carries the same
    number k > 1 of lines, the cells are line-aligned columns: emit k rows,
    line i of each cell in row i. Any other shape (one wrapped cell, or cells
    with differing line counts) is a genuine multi-line cell and is returned
    as one row, unchanged."""
    split = [c.split("\n") if c else [] for c in cells]
    counts = {len(lines) for lines in split if lines}
    filled = sum(1 for lines in split if lines)
    if filled >= 2 and len(counts) == 1:
        k = next(iter(counts))
        if k > 1:
            return [
                [lines[i].strip() if lines else "" for lines in split]
                for i in range(k)
            ]
    return [cells]


_OOM_MARKERS = (
    "out of memory",
    "cannot allocate",
    "bad_alloc",
    "insufficient memory",
)
_OOM_ALLOC_RE = re.compile(r"\b(?:c|m|re)alloc\b[^:]*fail", re.IGNORECASE)


def _is_memory_exhaustion(exc: BaseException) -> bool:
    """True when ``exc`` -- or anything it wraps -- is an out-of-memory failure.

    ``RLIMIT_AS`` does NOT reliably surface as :class:`MemoryError`. Only
    allocations made through CPython's allocator raise it; native extractors
    call their own C allocators and raise their own types. Observed live on
    2026-08-23, inside the extraction child, on one document::

        RuntimeError: code=2: calloc (4104 x 1 bytes) failed   <- PyMuPDF
        MemoryError                                            <- pdfminer
        pdfplumber.utils.exceptions.PdfminerException          <- the wrapper

    Only the middle one is a ``MemoryError``, and it was re-raised inside a
    ``close()`` during cleanup, so the exception that actually reached the
    handler was a plain ``RuntimeError``. ``except MemoryError: raise`` never
    matched, ``except Exception: return "", {}`` did, and a document that had
    already yielded hundreds of good pages was reported as a *successful empty
    file* -- which then indexed as ZERO_CHUNK.

    Walking ``__cause__``/``__context__`` catches the wrapped case; the text
    markers catch the native case, where there is no ``MemoryError`` anywhere
    in the chain to find.
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, MemoryError):
            return True
        text = f"{type(cur).__name__}: {cur}"
        if _OOM_ALLOC_RE.search(text):
            return True
        if any(marker in text.lower() for marker in _OOM_MARKERS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


_PDF_MAGIC = b"%PDF-"
_ZIP_LOCAL_MAGIC = b"PK\x03\x04"
_QUARANTINE_HEAD = 1024


def _sniff_name(file_path: str, filename: str) -> str:
    return filename or os.path.basename(file_path or "")


def _size_bucket(size: int) -> str:
    if size <= 0:
        return "0 B"
    if size <= 1024:
        return "1 B-1 KB"
    if size <= 100 * 1024:
        return "1-100 KB"
    if size <= 1024 * 1024:
        return "100 KB-1 MB"
    return ">1 MB"


def _sniffed_kind(size: int, head: bytes) -> str:
    if size <= 0 or not head:
        return "empty"
    sample = head.lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    if sample.startswith(b"<!doctype") or sample.startswith(b"<html"):
        return "html"
    return "other"


def _file_head(file_path: str, n: int = _QUARANTINE_HEAD) -> tuple[int, bytes] | None:
    """Size plus the first ``n`` plaintext bytes. None when the path cannot be read."""
    try:
        size = os.path.getsize(file_path)
    except OSError as exc:
        logger.warning("quarantine head size unreadable: %s", type(exc).__name__)
        return None
    if size <= 0:
        return 0, b""
    from app.core import file_crypto

    try:
        if file_crypto.encryption_enabled():
            with file_crypto.open_plaintext(file_path) as readable:
                with open(readable, "rb") as fh:
                    return size, fh.read(n)
        with open(file_path, "rb") as fh:
            return size, fh.read(n)
    except OSError as exc:
        logger.warning("quarantine head read failed: %s", type(exc).__name__)
        return None


def _quarantine_meta(file_path: str, filename: str) -> dict[str, Any] | None:
    """Metadata when this file must not be handed to a parser. None to proceed.

    PDFs are quarantined when they are empty or the first 1024 bytes do not
    contain ``%PDF-``. Office packages are quarantined when they do not open
    with the zip local-file magic. Real PDFs, including ones with junk before
    ``%PDF-`` inside that window, and real zip-based Office files, return None.
    """
    ext = os.path.splitext(_sniff_name(file_path, filename).lower())[1]
    if ext == ".pdf":
        reason = "QUARANTINED_NOT_PDF"
    elif getattr(_text_extractors.extractor_for(ext), "office_package", False):
        reason = "QUARANTINED_NOT_OFFICE"
    else:
        return None
    probed = _file_head(file_path)
    if probed is None:
        return None
    size, head = probed
    if ext == ".pdf":
        blocked = size <= 0 or _PDF_MAGIC not in head
    else:
        blocked = size <= 0 or not head.startswith(_ZIP_LOCAL_MAGIC)
    if not blocked:
        return None
    return {
        "quarantine_reason": reason,
        "size_bucket": _size_bucket(size),
        "sniffed_kind": _sniffed_kind(size, head),
    }


def _quarantine_index_result(
    project_id: str,
    document_id: str,
    filename: str,
    meta: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Log one quarantine line and return the index error, or None to continue."""
    reason = (meta or {}).get("quarantine_reason")
    if not reason:
        return None
    bucket = (meta or {}).get("size_bucket") or ""
    kind = (meta or {}).get("sniffed_kind") or ""
    logging.getLogger(__name__).warning(
        "%s doc_id=%s size_bucket=%s sniffed=%s",
        reason, document_id, bucket, kind,
    )
    _stamp_index_ledger(
        document_id, filename, 0,
        extract_failed=True,
        advance_extractor_version=False,
    )
    return {
        "status": "error",
        "error": reason,
        "project_id": project_id,
        "document_id": document_id,
        "indexed": 0,
        "total_chunks": 0,
        "size_bucket": bucket,
        "sniffed_kind": kind,
    }


def pdf_has_text_layer(
    file_path: str,
    *,
    sample_pages: int = 5,
) -> bool:
    """Whether a PDF carries a digital text layer on a sampled page set.

    Discovery-time companion to ``ingest_status.classify_source_document``: a
    scanned / image-only PDF has NO text layer, so ``fitz`` ``get_text()`` is
    empty on every sampled page. Sample a deterministic spread across the file
    (first, last, and evenly spaced pages in between) rather than only the
    head, so a text cover page in front of a scanned body cannot make the
    whole file look digital. Returns True as soon as any sampled page yields
    non-whitespace text; False only when every sampled page is empty (or the
    file has no pages / cannot be opened).

    Never raises: an unreadable PDF reports no text layer, which routes it to
    the owner's SCANNED_IMAGE list rather than into the corpus.
    """
    import fitz  # PyMuPDF

    try:
        with file_crypto.open_plaintext(file_path) as readable_path:
            doc = fitz.open(readable_path)
            try:
                total = int(getattr(doc, "page_count", 0) or 0)
                for index in _sample_page_indices(total, sample_pages):
                    if (doc[index].get_text() or "").strip():
                        return True
                return False
            finally:
                doc.close()
    except Exception:
        logger.warning(
            "pdf_has_text_layer: unreadable PDF %s treated as no text layer",
            file_path,
        )
        return False


def _sample_page_indices(total: int, count: int) -> list[int]:
    """Deterministic page spread across ``total`` pages, up to ``count``.

    Always includes the first and last page when there are at least two pages;
    evenly spaces the rest in between. Fewer pages than ``count`` returns every
    page. Zero or negative counts return no pages.
    """
    if count == 1:
        return [0] if total > 0 else []
    if total <= 0 or count <= 0:
        return []
    if total <= count:
        return list(range(total))
    step = (total - 1) / (count - 1)
    return sorted({min(total - 1, round(i * step)) for i in range(count)})


def _extract_pdf(
    file_path: str,
    filename: str = "",
    *,
    start_page: int = 0,
    end_page: int | None = None,
    ocr_budget: int | None = None,
    force_ocr: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Per-page PDF extraction.

    For each page: keep its text layer when present, else OCR THAT page. Also
    append pdfplumber table rows. This fixes the cover-page bug where a digital
    cover page (> ``_PDF_OCR_THRESHOLD`` chars) made the WHOLE PDF skip OCR even
    though the body pages were image-only.

    MEMORY-BOUNDED for the 2 GB box: OCR at most ``pdf_ocr_page_cap`` pages
    (sets ``ocr_truncated``), freeing each pixmap + temp file per page. Never
    raises — returns ``("", {})`` on any error.

    ``start_page`` / ``end_page`` / ``ocr_budget`` are the isolated page-batch
    contract: a parent can OCR pages 20-40 with a remaining budget without
    re-applying the whole-file size gate (the parent already decided).

    ``force_ocr`` (admin reindex) ignores the OCR size skip whenever the
    plaintext file is under the whole-PDF ceiling, and uses the force page
    budget so a 370-page scanned BOQ is not capped at 160.
    """
    blocked = _quarantine_meta(file_path, filename)
    if blocked:
        return "", blocked
    import fitz

    parts: list[str] = []
    # [1-based page, offset in "\n".join(parts)] where each page's text
    # starts -- how a chunk is later given the real page it begins on,
    # without putting any marker into the text itself.
    page_starts: list[list[int]] = []
    joined_len = 0

    def _add(part: str, page_index: int) -> None:
        nonlocal joined_len
        start = joined_len + (1 if parts else 0)
        if not page_starts or page_starts[-1][0] != page_index + 1:
            page_starts.append([page_index + 1, start])
        parts.append(part)
        joined_len = start + len(part)

    ocr_pages = 0
    ocr_page_numbers: list[int] = []
    ocr_attempts = 0
    empty_text_pages = 0
    pages_read = 0
    truncated = False
    chars = 0
    text_truncated = False
    ocr_skipped = False
    pages_in_file = 0
    ocr_unusable_pages = 0
    ocr_failed_pages: list[int] = []
    ocr_failed_reason = ""
    try:
        if ocr_budget is None:
            page_cap = pdf_ocr_page_cap(filename)
            size_mb = _document_size_mb(file_path)
            max_mb = pdf_max_size_mb()
            if max_mb > 0 and size_mb > max_mb:
                return "", {"skipped_too_large": True, "size_mb": round(size_mb, 1)}
            # Large scans: disable OCR entirely, rely on text layer only —
            # unless admin reindex asked to OCR anyway (plaintext still under
            # the hard ceiling).
            ocr_max = pdf_ocr_max_size_mb(filename)
            if force_ocr:
                ocr_max = max(ocr_max, max_mb if max_mb > 0 else ocr_max)
                page_cap = max(page_cap, pdf_ocr_force_page_cap())
            if ocr_max > 0 and size_mb > ocr_max:
                page_cap = 0
                ocr_skipped = True
        else:
            page_cap = max(0, int(ocr_budget))
        with file_crypto.open_plaintext(file_path) as readable_path:
            plumber = None
            # Skip pdfplumber on large scans — it loads the whole PDF and is
            # the OOM hazard; per-page OCR still captures the text.
            if _pdf_tables_enabled(file_path, readable_path):
                try:
                    import pdfplumber
                    plumber = pdfplumber.open(readable_path)
                except Exception:
                    plumber = None
            doc = fitz.open(readable_path)
            try:
                pages_in_file = int(getattr(doc, "page_count", 0) or 0)
                for i, page in enumerate(doc):
                    if i < start_page:
                        continue
                    if end_page is not None and i >= end_page:
                        break
                    # Stop accumulating past the text ceiling. Breaking keeps
                    # what was read rather than discarding the document, and
                    # the flag below tells the caller the tail is missing
                    # instead of letting a partial doc look complete.
                    if _MAX_EXTRACT_CHARS > 0 and chars >= _MAX_EXTRACT_CHARS:
                        text_truncated = True
                        break
                    pages_read += 1
                    page_text = (page.get_text() or "").strip()
                    # Always keep any real text layer — never discard digital
                    # text in favour of OCR.
                    if page_text:
                        _add(page_text, i)
                        chars += len(page_text)
                    # A page whose text layer is too thin is image-only (or
                    # near-empty) — OCR it, bounded by the page cap so a long
                    # scan can't OOM the box.
                    if len(page_text) < _PDF_OCR_THRESHOLD:
                        empty_text_pages += 1
                        if page_cap > 0 and ocr_attempts < page_cap:
                            ocr_attempts += 1
                            ocr_text = _ocr_pdf_page(page)
                            if isinstance(ocr_text, UnreadPage):
                                # Not a blank page: on the ledger beside the
                                # pages whose reading was too poor to keep.
                                ocr_failed_pages.append(i + 1)
                                ocr_failed_reason = ocr_failed_reason or ocr_text.reason
                                ocr_unusable_pages += 1
                            elif ocr_text.strip():
                                if ocr_page_usable(ocr_text):
                                    _add(ocr_text, i)
                                    chars += len(ocr_text)
                                    ocr_pages += 1
                                    ocr_page_numbers.append(i + 1)
                                else:
                                    # Below the quality floor: not a chunk,
                                    # counted on the ledger instead of
                                    # silently entering the index.
                                    ocr_unusable_pages += 1
                        elif page_cap > 0:
                            truncated = True
                    if plumber is not None and i < len(plumber.pages):
                        plumber_page = plumber.pages[i]
                        try:
                            table_md = _pdf_tables_markdown(plumber_page)
                        finally:
                            # pdfplumber keeps every page's parsed layout until
                            # the page is closed: unreleased, a 161-page code
                            # book held ~1.3 GB and tripped the memory guard.
                            plumber_page.close()
                        if table_md:
                            _add(table_md, i)
                            chars += len(table_md)
            finally:
                doc.close()
                if plumber is not None:
                    try:
                        plumber.close()
                    except Exception:
                        logger.warning(
                            "swallowed %s in _extract_pdf() — continuing",
                            "Exception", exc_info=True,
                        )
    except MemoryError:
        # NEVER report a memory failure as an empty document. MemoryError is a
        # subclass of Exception, so the handler below used to absorb it and
        # return ("", {}) -- indistinguishable from a genuinely empty file.
        #
        # That is exactly how the isolation rollout broke production silently:
        # the child hit its RLIMIT_AS ceiling, this handler turned it into a
        # clean empty extraction, and every document >= 1 MB indexed as
        # ZERO_CHUNK with no error logged anywhere. Let it propagate so the
        # caller can say what actually happened.
        raise
    except Exception as exc:
        if _is_memory_exhaustion(exc):
            # The child hit its ceiling. Everything already in `parts` was
            # extracted successfully -- discarding it turns a document that is
            # 90% readable into a ZERO_CHUNK failure, which is how a 738-page
            # spec indexed as empty while its first 40 pages sat in memory.
            #
            # Keep the pages we have and SAY the tail is missing. Callers can
            # tell a partial document from a complete one; nothing downstream
            # gets to mistake this for a genuinely empty file.
            if parts:
                logger.warning(
                    "PDF extraction ran out of memory after %d pages (%d chars) "
                    "— keeping the partial text: %s",
                    len(parts), chars, exc,
                )
                partial_meta: dict[str, Any] = {
                    "extract_oom_partial": True,
                    "extract_chars": chars,
                    "extract_parts": len(parts),
                }
                if ocr_pages > 0:
                    partial_meta["ocr_low_quality"] = True
                    partial_meta["ocr_pages"] = ocr_pages
                    partial_meta["ocr_page_numbers"] = ocr_page_numbers
                if ocr_attempts:
                    partial_meta["ocr_attempts"] = ocr_attempts
                if empty_text_pages:
                    partial_meta["empty_text_pages"] = empty_text_pages
                partial_meta["pages_read"] = pages_read
                if page_starts:
                    partial_meta["page_starts"] = page_starts
                if _mostly_without_text(empty_text_pages, pages_read) and ocr_attempts == 0:
                    partial_meta["ocr_required"] = True
                return "\n".join(parts), partial_meta
            # Nothing salvageable. Surface it as the memory failure it is
            # rather than as an empty document -- the ambiguity that hid this
            # bug for two days.
            raise MemoryError(f"PDF extraction exhausted memory: {exc}") from exc
        return "", {
            "extract_failed": type(exc).__name__,
            "extract_failed_detail": str(exc)[:300],
        }
    meta: dict[str, Any] = {}
    if ocr_pages > 0:
        # The doc relied on OCR for some pages — flag for lower confidence.
        meta["ocr_low_quality"] = True
        meta["ocr_pages"] = ocr_pages
        meta["ocr_page_numbers"] = ocr_page_numbers
    if ocr_attempts:
        meta["ocr_attempts"] = ocr_attempts
    if empty_text_pages:
        meta["empty_text_pages"] = empty_text_pages
    meta["pages_read"] = pages_read
    meta["pages_in_file"] = pages_in_file
    meta["pages_ocrd"] = ocr_pages
    meta["ocr_unusable_pages"] = ocr_unusable_pages
    if page_starts:
        meta["page_starts"] = page_starts
    if _mostly_without_text(empty_text_pages, pages_read) and ocr_attempts == 0:
        # Cover-only extract: finer chunker can still emit 6 chunks and look
        # like success. Callers must not report that as an indexed body.
        # A single blank digital page that we *did* OCR (attempted, empty
        # result) is not this failure — that is a real blank, not a skip.
        meta["ocr_required"] = True
    if truncated:
        meta["ocr_truncated"] = True
    if text_truncated:
        meta["text_truncated"] = True
        meta["extract_chars"] = chars
    if ocr_skipped:
        meta["ocr_skipped_too_large"] = True
        meta["ocr_skip_reason"] = "ocr_skipped_over_size_ceiling"
    meta.update(_unread_pages_meta(ocr_failed_pages, ocr_failed_reason, bool(parts)))
    return "\n".join(parts), meta


def _unread_pages_meta(pages: list[int], reason: str, any_text: bool) -> dict[str, Any]:
    """What the ledger is told of pages whose picture could not be read. A
    file that gave no text at all because of them failed; it is not empty."""
    if not pages:
        return {}
    meta: dict[str, Any] = {"ocr_failed_pages": pages, "ocr_failed_reason": reason}
    if not any_text:
        meta["extract_failed"] = "PageReadingFailed"
        meta["extract_failed_detail"] = f"{len(pages)} page(s) are pictures that could not be read ({reason})"[:300]
    return meta


def _pdf_should_batch(file_path: str) -> bool:
    """True when this PDF should extract in isolated page batches.

    The old 20 MB cliff (BOQ parser refuse + OCR skip at 25 MB) is exactly
    the live priced-BOQ size band. Batching keeps each isolated child to
    ``PDF_OCR_BATCH_PAGES`` so a timeout/OOM on a later range does not
    ZERO_CHUNK pages already read.
    """
    size_mb = _document_size_mb(file_path)
    return size_mb > pdf_batch_min_mb()


def _pdf_page_count(file_path: str) -> int:
    """Page count for batching. 0 when the file cannot be opened."""
    try:
        import fitz

        with file_crypto.open_plaintext(file_path) as readable_path:
            doc = fitz.open(readable_path)
            try:
                return int(doc.page_count)
            finally:
                doc.close()
    except Exception:
        logger.warning(
            "could not read PDF page count for %s", file_path, exc_info=True
        )
        return 0


def _extract_pdf_range_job(
    file_path: str,
    filename: str,
    start: int,
    end: int,
    ocr_budget: int,
) -> tuple[str, dict[str, Any]]:
    """Picklable entry point for an isolated page-range extraction."""
    return _extract_pdf(
        file_path,
        filename,
        start_page=start,
        end_page=end,
        ocr_budget=ocr_budget,
    )


def _extract_pdf_batched(
    file_path: str,
    filename: str,
    *,
    force_ocr: bool = False,
    max_size_mb: float | None = None,
    ocr_size_gate: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Extract a large PDF as isolated page batches, keeping prior text.

    Each batch runs in its own RLIMIT_AS child. A timeout or memory failure
    on batch N keeps batches 1..N-1 and flags ``extract_partial`` instead of
    returning an empty document (the isolation fallback that used to wipe a
    28 MB scan that had already OCR'd its first pages).

    ``max_size_mb`` replaces the whole-PDF skip ceiling (``PDF_MAX_SIZE_MB``)
    for callers with their own, e.g. whole reference works.
    ``ocr_size_gate=False`` (the ``corpus_build`` profile) never skips OCR
    for size, and its OCR page budget is the document's own page count, so
    a long image-only volume is not cut at ``pdf_ocr_page_cap``.
    """
    from app.core.extract_isolated import run_isolated

    blocked = _quarantine_meta(file_path, filename)
    if blocked:
        return "", blocked

    size_mb = _document_size_mb(file_path)
    max_mb = pdf_max_size_mb() if max_size_mb is None else max_size_mb
    if max_mb > 0 and size_mb > max_mb:
        return "", {"skipped_too_large": True, "size_mb": round(size_mb, 1)}

    n_pages = _pdf_page_count(file_path)
    if n_pages <= 0:
        (text, meta), diag = run_isolated(
            _extract_pdf,
            (file_path, filename),
            fallback=("", {}),
            label=f"extraction of {filename}",
        )
        if diag:
            meta = {**(meta or {}), **diag}
        return text or "", meta or {}

    ocr_max = pdf_ocr_max_size_mb(filename)
    if force_ocr:
        ocr_max = max(ocr_max, max_mb if max_mb > 0 else ocr_max)
    ocr_skipped = ocr_size_gate and ocr_max > 0 and size_mb > ocr_max
    if ocr_skipped:
        budget = 0
    elif force_ocr:
        budget = max(pdf_ocr_page_cap(filename), pdf_ocr_force_page_cap(), n_pages)
    elif not ocr_size_gate:
        # corpus_build: the budget is the document's own page count.
        budget = max(pdf_ocr_page_cap(filename), n_pages)
    else:
        budget = pdf_ocr_page_cap(filename)
    batch = pdf_ocr_batch_pages()

    parts: list[str] = []
    meta: dict[str, Any] = {}
    page_starts: list[list[int]] = []
    joined_len = 0
    ocr_used = 0
    # Absolute 1-based page numbers (each batch reads the file's own page
    # indices), carried so the chunk writer can stamp ``ocr`` per chunk: a
    # count alone left every chunk of a force-OCR'd scan with ocr=false.
    ocr_page_numbers: list[int] = []
    ocr_attempts = 0
    empty_text_pages = 0
    pages_read = 0
    ocr_unusable_pages = 0
    ocr_failed_pages: list[int] = []
    ocr_failed_reason = ""
    for start in range(0, n_pages, batch):
        end = min(start + batch, n_pages)
        remaining = max(0, budget - ocr_attempts)
        (text, bmeta), diag = run_isolated(
            _extract_pdf_range_job,
            (file_path, filename, start, end, remaining),
            fallback=("", {}),
            label=f"extraction of {filename} pages {start + 1}-{end}",
        )
        if text:
            # Batch offsets are relative to the batch text; shift them to
            # where that text lands in the whole document's "\n".join.
            base = joined_len + (1 if parts else 0)
            for page, offset in (bmeta or {}).get("page_starts") or []:
                page_starts.append([int(page), base + int(offset)])
            parts.append(text)
            joined_len = base + len(text)
        ocr_used += int((bmeta or {}).get("ocr_pages") or 0)
        ocr_page_numbers.extend(
            int(p) for p in (bmeta or {}).get("ocr_page_numbers") or []
        )
        ocr_attempts += int((bmeta or {}).get("ocr_attempts") or 0)
        empty_text_pages += int((bmeta or {}).get("empty_text_pages") or 0)
        pages_read += int((bmeta or {}).get("pages_read") or 0)
        ocr_unusable_pages += int((bmeta or {}).get("ocr_unusable_pages") or 0)
        ocr_failed_pages.extend((bmeta or {}).get("ocr_failed_pages") or [])
        ocr_failed_reason = ocr_failed_reason or str((bmeta or {}).get("ocr_failed_reason") or "")
        for key in (
            "ocr_low_quality",
            "ocr_truncated",
            "text_truncated",
            "extract_oom_partial",
            "extract_chars",
            "extract_parts",
        ):
            if (bmeta or {}).get(key):
                meta[key] = bmeta[key]
        if diag:
            meta.update(diag)
            meta["extract_partial"] = True
            break

    if ocr_skipped:
        meta["ocr_skipped_too_large"] = True
        meta["ocr_skip_reason"] = "ocr_skipped_over_size_ceiling"
        meta["size_mb"] = round(size_mb, 1)
    if ocr_used:
        meta["ocr_pages"] = ocr_used
        meta["ocr_low_quality"] = True
    if ocr_page_numbers:
        meta["ocr_page_numbers"] = ocr_page_numbers
    if ocr_attempts:
        meta["ocr_attempts"] = ocr_attempts
    if empty_text_pages:
        meta["empty_text_pages"] = empty_text_pages
    meta["pages_read"] = pages_read
    meta["pages_in_file"] = n_pages
    meta["pages_ocrd"] = ocr_used
    meta["ocr_unusable_pages"] = ocr_unusable_pages
    if page_starts:
        meta["page_starts"] = page_starts
    if _mostly_without_text(empty_text_pages, pages_read) and ocr_attempts == 0:
        meta["ocr_required"] = True
    meta.update({k: v for k, v in _unread_pages_meta(ocr_failed_pages, ocr_failed_reason, bool(parts)).items()
                 if k not in meta})
    return "\n".join(parts), meta


def _pptx_shape_texts(shape: Any) -> list[str]:
    """Plaintext from one shape, including table cells.

    ``shape.text`` is missing on GraphicFrame tables. Construction decks
    (NOC / register / method-statement tables) used to index as a title
    only and look TEXT_SPARSE / single-chunk while the rows never entered
    the corpus.
    """
    if getattr(shape, "has_table", False):
        parts: list[str] = []
        table = shape.table
        for row in getattr(table, "rows", None) or []:
            cells = [
                (getattr(cell, "text", None) or "").strip()
                for cell in getattr(row, "cells", None) or []
            ]
            cells = [c for c in cells if c]
            if cells:
                parts.append(" | ".join(cells))
        return parts
    text = (getattr(shape, "text", None) or "").strip()
    return [text] if text else []


def _extract_pptx_with_meta(file_path: str) -> tuple[str, dict[str, Any]]:
    """Slide text + tables. Names extractor failures instead of returning ""."""
    try:
        import pptx

        with file_crypto.open_plaintext(file_path) as readable_path:
            prs = pptx.Presentation(readable_path)
        parts: list[str] = []
        for i, slide in enumerate(prs.slides, start=1):
            slide_texts: list[str] = []
            for shape in slide.shapes:
                slide_texts.extend(_pptx_shape_texts(shape))
            if slide_texts:
                parts.append(f"Slide {i}:\n" + "\n".join(slide_texts))
        return "\n\n".join(parts), {}
    except Exception as exc:
        return "", {
            "extract_failed": type(exc).__name__,
            "extract_failed_detail": str(exc)[:300],
        }


def _extract_pptx(file_path: str) -> str:
    """Extract text from a PowerPoint file, slide by slide.

    Collects text from shapes and tables, prefixed with the slide number
    so chunk context stays answerable. Never raises — a bad deck must not
    abort a corpus load. Callers that stamp the ledger must use
    ``_extract_pptx_with_meta`` so a failed open is EXTRACT_FAILED, not
    an empty-but-valid ZERO_CHUNK.
    """
    text, _meta = _extract_pptx_with_meta(file_path)
    return text


def _letter_failed(name: str, detail: str) -> tuple[str, dict[str, Any]]:
    """What the ledger is told of a letter that could not be read."""
    logger.warning("an Outlook message was not read: %s: %s", name, detail)
    return "", {"extract_failed": name, "extract_failed_detail": detail[:300]}


def _extract_msg_with_meta(file_path: str) -> tuple[str, dict[str, Any]]:
    """Extract text from an Outlook .msg file (OLE compound document).

    Reads the subject, sender, and plain-text body streams. This makes
    project correspondence searchable without relying on the full
    extract-msg package (which conflicts with our beautifulsoup4 pin).
    Never raises: a letter that cannot be read is named as failed, never
    given back as an empty letter.
    """
    try:
        import olefile
    except Exception as exc:  # noqa: BLE001
        return _letter_failed(type(exc).__name__, str(exc))

    def _read_stream(ole, stream_name):
        if not ole.exists(stream_name):
            return None
        data = ole.openstream(stream_name).read()
        if stream_name.endswith("001F"):
            return data.decode("utf-16-le", errors="replace")
        return data.decode("cp1252", errors="replace")

    try:
        with file_crypto.open_plaintext(file_path) as readable_path:
            if not olefile.isOleFile(readable_path):
                return _letter_failed("NotAnOutlookMessage", "the file is not an Outlook message, whatever its name says")
            ole = olefile.OleFileIO(readable_path)
            try:
                subject = _read_stream(ole, "__substg1.0_0E04001F") or _read_stream(ole, "__substg1.0_0E04001E") or ""
                sender = _read_stream(ole, "__substg1.0_0C1A001F") or _read_stream(ole, "__substg1.0_0C1A001E") or ""
                body = _read_stream(ole, "__substg1.0_1000001F") or _read_stream(ole, "__substg1.0_1000001E") or ""
            finally:
                ole.close()
    except Exception as exc:  # noqa: BLE001
        return _letter_failed(type(exc).__name__, str(exc))

    parts = []
    if sender:
        parts.append(f"From: {sender}")
    if subject:
        parts.append(f"Subject: {subject}")
    if body:
        parts.append(body)
    return "\n\n".join(parts), {}


def _extract_doc_with_meta(file_path: str) -> tuple[str, dict[str, Any]]:
    """Extract text from a legacy binary Microsoft Word .doc file.

    Tries external converters in order of reliability:
    ``antiword`` (Linux), ``catdoc`` (Linux), ``textract``
    (if installed), then Windows Word COM automation (if Word is installed
    and pywin32 is available). Never raises: a letter no converter could open
    is named as failed; one a converter opened and found empty is empty.
    """
    import shutil
    import subprocess

    converters = []
    antiword = shutil.which("antiword")
    catdoc = shutil.which("catdoc")
    if antiword:
        converters.append([antiword])
    if catdoc:
        converters.append([catdoc, "-d", "utf-8"])

    if not converters:
        # Neither converter on PATH. The remaining fallbacks cannot rescue a
        # Linux container -- textract is not a declared dependency and
        # win32com is Windows-only -- so every .doc silently extracted to ""
        # and indexed as ZERO_CHUNK. That was true in production until
        # antiword/catdoc were added to the image (2026-08-20); the failure
        # was invisible because the empty return looked like an empty file.
        # Say so once per call rather than letting the corpus fill with
        # contentless .doc rows.
        logger.warning(
            "no .doc converter on PATH (antiword/catdoc missing) — %s will "
            "extract to empty text; install antiword or catdoc in the image",
            os.path.basename(file_path),
        )

    opened, tried = False, []
    for cmd in converters:
        name = os.path.basename(cmd[0])
        try:
            with file_crypto.open_plaintext(file_path) as readable_path:
                result = subprocess.run(
                    cmd + [readable_path],
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=60,
                    env=scrubbed_env(),  # audit §6.1
                )
            text = (result.stdout or "").strip()
            if text:
                return text, {}
            if result.returncode == 0:
                opened = True
            else:
                tried.append(f"{name}: {(result.stderr or '').strip() or f'exit {result.returncode}'}")
        except Exception as exc:  # noqa: BLE001
            tried.append(f"{name}: {type(exc).__name__}")

    # Optional textract fallback (not a declared dependency — user-install only).
    try:
        import textract

        with file_crypto.open_plaintext(file_path) as readable_path:
            return textract.process(readable_path).decode("utf-8", errors="replace").strip(), {}
    except Exception:
        logger.warning(
            "swallowed %s in _extract_doc_with_meta() — continuing",
            "Exception", exc_info=True,
        )

    # Optional Windows Word COM fallback (requires Word + pywin32).
    try:
        import win32com.client as win32

        with file_crypto.open_plaintext(file_path) as readable_path:
            word = win32.Dispatch("Word.Application")
            word.Visible = False
            doc = word.Documents.Open(readable_path)
            try:
                return doc.Range().Text, {}
            finally:
                doc.Close(SaveChanges=False)
                word.Quit()
    except Exception as exc:  # noqa: BLE001
        if opened:
            return "", {}
        tried.append(f"Word: {type(exc).__name__}")
    detail = "; ".join(tried)
    logger.warning("a .doc file was not read: %s", detail)
    return "", {"extract_failed": "NoConverterReadTheFile", "extract_failed_detail": detail[:300]}


# ── helpers ───────────────────────────────────────────────────────────────────


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _data_dir() -> str:
    """Resolve DATA_DIR at call time (so tests can relocate it via setenv)."""
    data_dir = os.getenv("DATA_DIR", "./data")
    try:
        os.makedirs(data_dir, exist_ok=True)
    except OSError:
        data_dir = tempfile.gettempdir()
    return data_dir


def _ensure_sqlite_parent_dir() -> None:
    url = get_database_url()
    if url.startswith("sqlite:///"):
        parent = os.path.dirname(url[len("sqlite:///") :])
        if parent:
            os.makedirs(parent, exist_ok=True)


def _legacy_db_path() -> str:
    """Pre-unified layout: dedicated SQLite file under DATA_DIR."""
    return os.path.join(_data_dir(), "doc_index.db")


def _legacy_index_dir() -> str:
    """Pre-SQLite layout: one JSON file per project under data/doc_index/."""
    return os.path.join(_data_dir(), "doc_index")


def legacy_index_file(project_id: str) -> str:
    return os.path.join(_legacy_index_dir(), f"{project_id}.json")


# ── text extraction ───────────────────────────────────────────────────────────

def _strip_nul(text: str, meta: dict[str, Any]) -> str:
    """Remove NUL bytes, moving any recorded page offsets with the text."""
    if "\x00" not in text:
        return text
    starts = (meta or {}).get("page_starts")
    if starts:
        shifted: list[list[int]] = []
        removed = 0
        prev = 0
        for page, offset in sorted(starts, key=lambda s: s[1]):
            removed += text.count("\x00", prev, offset)
            prev = offset
            shifted.append([page, offset - removed])
        meta["page_starts"] = shifted
    return text.replace("\x00", "")


def _extract_with_meta(
    file_path: str, filename: str, force_ocr: bool = False,
    *, whole_document: bool = False, max_size_mb: float | None = None,
    ocr_size_gate: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Extract plaintext from a document, plus a small metadata dict.

    Returns ``(text, meta)`` where ``meta`` carries ``{"ocr_low_quality": True}``
    when the document was OCR'd and the OCR quality verdict flagged it as a poor
    scan (omitted otherwise). Never raises — returns ``("", {})`` on any error.

    Output is guaranteed NUL-free: malformed PDFs (broken font CID maps —
    the same files that spray MuPDF warnings) yield literal ``\\x00`` bytes in
    the text layer, and PostgreSQL rejects any INSERT whose text contains
    NUL, which zero-chunked whole documents during the P1b Drive ingestion.

    Supports:
    * .txt/.md/.csv/.json/.xml — via file_crypto.read_document
    * .pdf — fitz / PyMuPDF text layer; if that text is effectively empty
      (a scanned / image-only PDF) it falls back to OCR on the same file
    * .docx — python-docx; .xlsx — openpyxl
    * image extensions (.jpg/.png/.webp/...) — OCR via OCRBlock
    """
    # Extraction is the OOM path (see app/core/extract_isolated for the
    # measured curve), so it runs in a child process under RLIMIT_AS wherever
    # the platform allows. A runaway document then dies alone instead of
    # taking the single uvicorn worker -- and every request in flight -- down.
    from app.core.extract_isolated import run_isolated, worth_isolating

    _, ext = os.path.splitext((filename or "").lower())
    if whole_document and ext == ".pdf":
        # A whole reference work: always isolated page batches (memory is
        # released between batches), under its own size ceiling rather than
        # the live-upload one, so a long book is read whole, not skipped.
        # ``max_size_mb`` overrides the whole-document default so a caller
        # can batch a large ordinary PDF with NO whole-file skip (0.0).
        ceiling = admin_knowledge_pdf_max_mb() if max_size_mb is None else max_size_mb
        text, meta = _extract_pdf_batched(
            file_path, filename, force_ocr=force_ocr,
            max_size_mb=ceiling, ocr_size_gate=ocr_size_gate,
        )
        return _strip_nul(text, meta), meta

    if not worth_isolating(file_path):
        # Too small to threaten the box. Running in-process also keeps
        # extraction's side effects observable: a forked child returns only
        # (text, meta), so counters, caches and spies mutated during
        # extraction are lost with it.
        text, meta = _extract_with_meta_impl(file_path, filename, force_ocr)
        return _strip_nul(text, meta), meta

    if ext == ".pdf" and _pdf_should_batch(file_path):
        # Large scans (the 20-32 MB priced-BOQ band): isolated page batches
        # so a later-range timeout keeps earlier OCR instead of ZERO_CHUNK.
        text, meta = _extract_pdf_batched(
            file_path, filename, force_ocr=force_ocr
        )
        return _strip_nul(text, meta), meta

    (text, meta), diag = run_isolated(
        _extract_with_meta_impl,
        (file_path, filename, force_ocr),
        fallback=("", {}),
        label=f"extraction of {filename}",
    )
    if diag:
        # Carry the reason, so a 0-chunk document says WHY rather than being
        # indistinguishable from a genuinely empty file.
        meta = {**(meta or {}), **diag}
    return _strip_nul(text, meta), meta


def _oxml_local_name(tag: object) -> str:
    """Local name of an oxml/lxml tag (Clark notation or prefixed)."""
    if not isinstance(tag, str):
        return ""
    if tag.startswith("{") and "}" in tag:
        return tag.split("}", 1)[1]
    if ":" in tag:
        return tag.split(":", 1)[1]
    return tag


def _docx_table_row_parts(table: Any) -> list[str]:
    """Plaintext rows from a table, including nested tables.

    python-docx ``document.tables`` is top-level only, and ``cell.text`` is
    the cell's own paragraphs — it excludes nested ``w:tbl``. Construction
    letter signature blocks often sit in those nested tables.
    """
    parts: list[str] = []
    for row in getattr(table, "rows", None) or []:
        cells: list[str] = []
        nested: list[str] = []
        for cell in getattr(row, "cells", None) or []:
            text = (getattr(cell, "text", None) or "").strip()
            if text:
                cells.append(text)
            for inner in getattr(cell, "tables", None) or []:
                nested.extend(_docx_table_row_parts(inner))
        if cells:
            parts.append(" | ".join(cells))
        parts.extend(nested)
    return parts


# Word text-boxes (VML + DrawingML) and shape text bodies. Local names so
# we do not depend on a prefix map; never walk binary / blip parts.
_DOCX_DRAWING_TEXT_CONTAINERS = frozenset({"txbxContent", "txBody"})


def _docx_drawing_plain_parts(root: Any) -> list[str]:
    """Text from Word text-boxes and drawing shapes, not body paragraphs.

    python-docx ignores ``w:txbxContent`` (VML pict and DrawingML wps) and
    ``a:txBody`` shape text. Letter signature lines live there. Only
    ``w:t`` / ``a:t`` character data is taken — no XML tags, no binary.
    """
    if root is None or not hasattr(root, "iter"):
        return []
    parts: list[str] = []
    for el in root.iter():
        if _oxml_local_name(getattr(el, "tag", "")) not in _DOCX_DRAWING_TEXT_CONTAINERS:
            continue
        paras: list[str] = []
        for child in el.iter():
            if child is el:
                continue
            if _oxml_local_name(getattr(child, "tag", "")) != "p":
                continue
            bits: list[str] = []
            for t_el in child.iter():
                local = _oxml_local_name(getattr(t_el, "tag", ""))
                if local == "t" and t_el.text:
                    bits.append(t_el.text)
                elif local == "tab":
                    bits.append("\t")
            para = "".join(bits).strip()
            if para:
                paras.append(para)
        if paras:
            parts.append("\n".join(paras))
    return parts


#: Structured document tags -- Word "content controls". A ``w:p`` inside one is
#: NOT a direct child of ``w:body``, so python-docx's ``.paragraphs`` cannot see
#: it. Letter templates put the closing and signature block in a content control
#: constantly, which is how a 139 KB letter reached the corpus as 1168
#: characters ending "Yours sincerely, ," with no signatory. See D1.
_DOCX_SDT_CONTENT = "sdtContent"

#: Containers already harvested by other walks. A paragraph inside one of these
#: must not be collected twice.
_DOCX_ALREADY_WALKED = frozenset({"txbxContent", "txBody", "tbl"})


def _docx_sdt_plain_parts(root: Any) -> list[str]:
    """Text from content controls that no other walk reaches.

    python-docx exposes body paragraphs, and this module already adds tables and
    text boxes. A third blind spot remains: ``w:sdt`` content controls sitting
    directly in the body. Their paragraphs are real body text to a reader and
    invisible to ``.paragraphs``.

    Paragraphs whose ancestry includes a table or a text box are skipped -- those
    walks have already taken them, and counting a signature twice is its own kind
    of wrong.
    """
    if root is None or not hasattr(root, "iter"):
        return []

    parts: list[str] = []
    for el in root.iter():
        if _oxml_local_name(getattr(el, "tag", "")) != _DOCX_SDT_CONTENT:
            continue
        paragraphs = [
            child
            for child in el.iter()
            if _oxml_local_name(getattr(child, "tag", "")) == "p"
        ]
        if paragraphs:
            # A block-level content control: it wraps whole paragraphs.
            for child in paragraphs:
                if _docx_ancestor_already_walked(child):
                    continue
                para = _docx_runs_text(child)
                if para:
                    parts.append(para)
            continue

        # An INLINE content control: the runs sit directly under sdtContent with
        # no paragraph of their own. python-docx's ``Paragraph.text`` walks only
        # direct ``w:r`` children, so these runs are missing from the paragraph
        # they visibly belong to -- a letter reference number or a subject line
        # arrives with a hole in the middle of it.
        if _docx_ancestor_already_walked(el):
            continue
        inline = _docx_runs_text(el)
        if inline:
            parts.append(inline)
    return parts


def _docx_runs_text(el: Any) -> str:
    """Concatenated ``w:t`` / ``w:tab`` character data beneath one element."""
    bits: list[str] = []
    for t_el in el.iter():
        local = _oxml_local_name(getattr(t_el, "tag", ""))
        if local == "t" and t_el.text:
            bits.append(t_el.text)
        elif local == "tab":
            bits.append("	")
    return "".join(bits).strip()


def _docx_ancestor_already_walked(el: Any) -> bool:
    """True when a table or text-box walk has already collected this paragraph."""
    parent = getattr(el, "getparent", lambda: None)()
    while parent is not None:
        if _oxml_local_name(getattr(parent, "tag", "")) in _DOCX_ALREADY_WALKED:
            return True
        parent = getattr(parent, "getparent", lambda: None)()
    return False


def _docx_plain_text(document: Any) -> str:
    """Body paragraphs + tables + text boxes + content controls.

    getattr-guarded so a test double without ``.tables`` / ``.element`` still
    yields the paragraph text already collected.
    """
    parts = [
        p.text
        for p in getattr(document, "paragraphs", None) or []
        if getattr(p, "text", "").strip()
    ]
    for table in getattr(document, "tables", None) or []:
        parts.extend(_docx_table_row_parts(table))
    parts.extend(_docx_drawing_plain_parts(getattr(document, "element", None)))
    parts.extend(_docx_sdt_plain_parts(getattr(document, "element", None)))

    # A content control can wrap a paragraph the body walk already returned, so
    # the same line can arrive by two routes. Order is preserved.
    seen: set[str] = set()
    deduped: list[str] = []
    for part in parts:
        key = part.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(part)
    return "\n".join(deduped)


def _extract_with_meta_impl(
    file_path: str, filename: str, force_ocr: bool = False
) -> tuple[str, dict[str, Any]]:
    """Format dispatch for ``_extract_with_meta``. May return NUL bytes."""
    try:
        _, ext = os.path.splitext((filename or "").lower())
        if ext not in _SUPPORTED_EXTS:
            return "", {}

        # One registry decides what is read and how (app/core/text_extractors).
        extractor = _text_extractors.extractor_for(ext)
        if extractor is None:
            return "", {}
        if extractor.office_package:
            blocked = _quarantine_meta(file_path, filename)
            if blocked:
                return "", blocked
        return extractor.read(file_path, filename, force_ocr)

    except MemoryError:
        # See _extract_pdf: a memory failure must never masquerade as an empty
        # document, or the caller indexes ZERO_CHUNK and reports nothing wrong.
        raise
    except Exception as exc:
        # Same rule for extractors that allocate through their own C libraries
        # and raise something other than MemoryError (PyMuPDF's RuntimeError
        # was the one that reached production). Promote it so the isolation
        # layer reports "ran out of memory" instead of "this file is empty".
        if _is_memory_exhaustion(exc):
            raise MemoryError(f"extraction exhausted memory: {exc}") from exc
        return "", {
            "extract_failed": type(exc).__name__,
            "extract_failed_detail": str(exc)[:300],
        }

    return "", {}


def extract_document_text(file_path: str, filename: str) -> str:
    """Extract plaintext from a document.

    Supports .txt/.md/.csv/.json/.xml (via file_crypto.read_document),
    .pdf (via fitz / PyMuPDF + open_plaintext, with OCR fallback for scanned
    image-only PDFs), .doc (antiword/catdoc/textract/Word COM), .docx (via
    python-docx + open_plaintext), .xlsx (via openpyxl + open_plaintext), .pptx
    (python-pptx), .kmz (KML text), .zip/.rar (recursive archive flattening),
    .msg (Outlook email body), and image formats (.jpg/.jpeg/.png/.webp/.gif/
    .bmp/.tif/.tiff) via OCR.

    Returns "" for unsupported extensions and on any extraction error —
    callers treat the empty string as "skipped". Never raises.
    """
    text, _ = _extract_with_meta(file_path, filename)
    return text


# ── chunking ──────────────────────────────────────────────────────────────────

def chunk_text(text: str, words_per_chunk: int = 500) -> list[str]:
    """Split ``text`` into chunks of at most ``words_per_chunk`` words.

    Splits on whitespace; drops empty/whitespace-only chunks. Returns [] for
    empty or whitespace-only input.
    """
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    for i in range(0, len(words), words_per_chunk):
        chunk = " ".join(words[i : i + words_per_chunk])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


# ── BOQ-aware finer chunker (FOLLOW-UP #91) ────────────────────────────────
#
# Used for documents where word-count chunking produces too-coarse chunks
# (the the client BOQ symptom — 8 chunks at 2798 chars per chunk, so finding
# a single rate requires the LLM to scan 700 tokens). Re-chunks at character
# level with overlap and respects BOQ row boundaries (lines that start with
# an item code like ``D 999.14``) so a rate stays adjacent to its item code.

# ``re.M`` so ``^`` matches at every line start: without it
# ``finditer(text, pos)`` only matches at offset 0, which made the row-break
# rule in ``chunk_text_with_overlap`` unreachable. ``[ \t]*`` (not ``\s*``)
# keeps a match on its own line, so ``match.start()`` is the row's line start.
_BOQ_ITEM_PATTERN = re.compile(r"^[ \t]*[A-Z][ \t]*\d+(?:\.\d+)+\b", re.M)

# ``re`` is used here; the module-level ``import re`` was added with the
# noise-filter helper earlier.


def chunk_text_with_overlap(
    text: str,
    target_chars: int = 500,
    overlap: int = 50,
    max_chars: int = 800,
) -> list[str]:
    """Split ``text`` into chunks targeting ``target_chars`` per chunk with
    ``overlap`` characters carried into the next chunk.

    Prefer breakpoints at, in order of preference:
    1. A line that looks like the start of a BOQ row (matches an item-code
       pattern such as ``D 999.14``) — keeps a row contiguous in one chunk.
    2. A paragraph break (``\\n\\n``).
    3. A line break (``\\n``).
    4. A sentence boundary (``. ``).
    5. Hard cut at ``max_chars`` if nothing better was found.

    ``overlap`` chars of trailing context from the previous chunk are
    prepended to the next so a row split mid-sentence still has context.

    Empty / whitespace-only input returns ``[]``.
    """

    if not text or not text.strip():
        return []
    if target_chars <= 0:
        raise ValueError("target_chars must be positive")
    if overlap < 0 or overlap >= target_chars:
        raise ValueError("overlap must be in [0, target_chars)")
    max_chars = max(max_chars, target_chars)

    chunks: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        # Hard window — never go past max_chars from the start of this chunk.
        hard_end = min(i + max_chars, n)
        if hard_end == n:
            tail = text[i:].strip()
            if tail:
                chunks.append(tail)
            break

        # Soft target — prefer a break point near i+target_chars.
        soft_end = min(i + target_chars, n)
        search_start = max(soft_end - 120, i + target_chars // 2)

        # Look for BOQ row start within [soft_end, hard_end] — break ABOVE the
        # next row so the new chunk starts with that row's code.
        next_row = None
        for match in _BOQ_ITEM_PATTERN.finditer(text, soft_end, hard_end):
            # Walk back to the line start.
            line_start = text.rfind("\n", i, match.start()) + 1
            if line_start > i and line_start <= hard_end:
                next_row = line_start
                break
        if next_row is not None:
            end = next_row
        else:
            # Fall back to whitespace boundaries.
            end = -1
            for marker in ("\n\n", "\n", ". "):
                idx = text.rfind(marker, search_start, soft_end)
                if idx > 0:
                    end = idx + len(marker)
                    break
            if end <= i:
                # No boundary found in the soft window — extend to hard_end.
                end = hard_end

        chunk = text[i:end].strip()
        if chunk:
            chunks.append(chunk)
        # Carry overlap from the tail of this chunk.
        next_i = end - overlap if end - overlap > i else end
        if next_i <= i:
            next_i = end
        i = _overlap_start(text, next_i, end, whole_lines=text[end - 1] == "\n")
    return chunks


def _overlap_start(text: str, start: int, end: int, *, whole_lines: bool) -> int:
    """Where the carried overlap ``text[start:end]`` may begin.

    A character offset lands mid-token: the next chunk opened on a word
    fragment, and a fragment of a figure (``C40`` -> ``0``) reads as a
    number the document never wrote. The overlap starts after the first
    whitespace in the window instead, so it carries whole words only.
    When the chunk broke at a line start (a BOQ row, a paragraph, a line),
    it carries whole lines only, so the next chunk starts on a row's own
    code and not on the tail figures of the row before it. A window with
    no such boundary keeps the character offset (text with no whitespace
    has no word to protect).
    """
    if start >= end:
        return end
    if whole_lines:
        nl = text.find("\n", start, end)
        return nl + 1 if nl >= 0 else end
    if start > 0 and not text[start - 1].isspace():
        for k in range(start, end):
            if text[k].isspace():
                return k + 1
    return start


def chunk_markdown(
    text: str,
    target_chars: int = 500,
    overlap: int = 50,
    max_table_chars: int = 2200,
) -> list[str]:
    """Markdown-aware chunking for curated knowledge notes.

    Keeps each markdown TABLE atomic — header row + separator + all data rows,
    prefixed with the nearest preceding heading — as a single chunk, and
    char-chunks the prose between tables. Plain char-chunking split tables so a
    data row (e.g. "Silver | EPC | Contractor | Lump sum") ended up in a
    different chunk from its column header ("Book | Form | Design | Pricing
    basis"); retrieval then matched the headerless fragment poorly and the model
    couldn't map the value to its column. Keeping the table whole (with its
    heading) fixes both retrieval and extraction. A table larger than the cap
    (``max_table_chars``, lowered to the index ceiling ``CHUNK_MAX_CHARS`` when
    that is smaller, so the ceiling never re-cuts it) is cut into row groups,
    each led by the same heading, column-header row and separator
    (``_markdown_table_chunks``); no data row is printed without its header.
    """
    if not text or not text.strip():
        return []
    lines = text.split("\n")
    sep_re = re.compile(r"\s*\|[\s:|\-]+\|")
    segments: list[tuple] = []  # (kind, text)
    prose_buf: list[str] = []
    last_heading = ""
    # The heading in force where the buffered prose begins (set on its first line).
    prose_heading = ""

    def _flush_prose():
        if prose_buf:
            joined = "\n".join(prose_buf).strip()
            if joined:
                segments.append(("prose", joined, prose_heading, []))
            prose_buf.clear()

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        heading_before = last_heading
        if stripped.startswith("#"):
            last_heading = stripped
        # A table = a "|" row immediately followed by a |---|---| separator.
        if (
            stripped.startswith("|")
            and i + 1 < n
            and sep_re.match(lines[i + 1])
        ):
            _flush_prose()
            tbl = [line]
            j = i + 1
            while j < n and lines[j].lstrip().startswith("|"):
                tbl.append(lines[j])
                j += 1
            body = "\n".join(tbl)
            table_text = f"{last_heading}\n{body}" if last_heading else body
            segments.append(("table", table_text, last_heading, tbl))
            i = j
            continue
        if not prose_buf:
            prose_heading = heading_before
        prose_buf.append(line)
        i += 1
    _flush_prose()

    from app.core.chunk_bounds import chunk_max_chars

    cap = max_table_chars
    ceiling = chunk_max_chars()
    if 0 < ceiling < cap:
        cap = ceiling
    chunks: list[str] = []
    for kind, seg, heading, tbl in segments:
        seg = seg.strip()
        if not seg:
            continue
        if kind == "table" and len(seg) <= cap:
            chunks.append(seg)
            continue
        groups = _markdown_table_chunks(heading, tbl, cap) if kind == "table" else []
        if groups:
            chunks.extend(groups)
            continue
        pieces = chunk_text_with_overlap(seg, target_chars=target_chars, overlap=overlap)
        if kind == "prose":
            pieces = _lead_with_heading(seg, heading, pieces)
        chunks.extend(pieces)
    return chunks


_MARKDOWN_HEADING_LINE = re.compile(r"^[ \t]*#.*$", re.M)


def _lead_with_heading(seg: str, start_heading: str, pieces: list[str]) -> list[str]:
    """Prose pieces of one segment, each opening on the heading it sits under.

    ``pieces`` are the char-chunked pieces of ``seg`` in order; each is a
    stripped substring of it. A piece whose first line is not a heading gets
    the heading in force where it starts (the last heading line of ``seg``
    before it, else ``start_heading``, the heading in force where ``seg``
    begins) put in front, so a mid-section piece says which section it is
    from, as a table chunk already does. Text before any heading is left as
    is. The heading test is the one ``chunk_markdown`` uses (a line opening
    on ``#``); no word of the note is read.
    """
    heads = [(m.start(), m.group(0).strip()) for m in _MARKDOWN_HEADING_LINE.finditer(seg)]
    out: list[str] = []
    cursor = 0
    for piece in pieces:
        at = seg.find(piece, cursor)
        if at < 0:
            at = cursor
        else:
            cursor = at + 1
        first = piece.lstrip().split("\n", 1)[0]
        if first.startswith("#"):
            out.append(piece)
            continue
        heading = start_heading.strip()
        for pos, line in heads:
            if pos >= at:
                break
            heading = line
        out.append(f"{heading}\n{piece}" if heading else piece)
    return out


def _markdown_table_chunks(heading: str, table: list[str], cap: int) -> list[str]:
    """An oversize markdown table as row groups that each carry its header.

    ``table`` is the table's own lines: column-header row, separator, data
    rows. Each group is ``heading`` (when the note has one), the header row,
    the separator, then as many whole data rows as fit in ``cap`` chars, so a
    data row is never cut and never reaches the index without the column
    names that say what its cells are. Returns [] when there is no data row,
    or when the lead (heading + header + separator) takes more than half of
    ``cap`` and repeating it would leave room for too few rows; the caller
    then char-chunks the table as before.
    """
    if len(table) < 3:
        return []
    lead = "\n".join(([heading.strip()] if heading.strip() else []) + table[:2])
    if 2 * len(lead) > cap:
        return []
    groups: list[str] = []
    rows: list[str] = []
    size = len(lead)
    for row in table[2:]:
        if rows and size + 1 + len(row) > cap:
            groups.append(lead + "\n" + "\n".join(rows))
            rows = []
            size = len(lead)
        rows.append(row)
        size += 1 + len(row)
    if rows:
        groups.append(lead + "\n" + "\n".join(rows))
    return groups


def _chunker_for_document(filename: str, requested: str = "default") -> str:
    """Pick a chunker. BOQ-named files default to the finer item-code splitter.

    The 500-word window buried a single rate (D599.5) inside a wall of
    unrelated rows. Admin reindex can still pass ``chunker=finer`` explicitly;
    this makes the product path (upload / eager index / index_project) do
    the same for files whose names already say they are a BOQ.
    """
    if requested != "default":
        return requested
    if _BOQ_NAME_RE.search(filename or ""):
        return "finer"
    return "default"


def _chunk_prose_segment(
    text: str, chunker: str, split_parents: list[int | None] | None = None,
) -> list[str]:
    """Prose chunks, bounded by the chunk floor and ceiling (RQ-2).

    ``split_parents`` (optional) gets one entry per chunk returned: the id
    shared by the pieces of one split chunk, or None.

    The row splitter (``finer``) cuts a bill page into row-sized pieces, so
    every piece after the first loses the class / item heading printed above
    its rows. Each of those pieces is a piece of its page, tagged like a
    ceiling piece so it is filed under its page's heading line. Each gets
    its own id: a piece whose page cannot be located borrows no other
    piece's page or heading.
    """
    from app.core.chunk_bounds import bound_chunks, new_split_parent

    if not text or not text.strip():
        return []
    if chunker == "markdown":
        chunks = chunk_markdown(text, target_chars=500, overlap=50)
    elif chunker == "finer":
        chunks = chunk_text_with_overlap(text, target_chars=500, overlap=50)
    else:
        chunks = chunk_text(text)
    first = len(split_parents) if split_parents is not None else 0
    bounded = bound_chunks(chunks, split_parents=split_parents)
    if split_parents is not None and chunker == "finer" and len(chunks) > 1:
        for k in range(first, len(split_parents)):
            if split_parents[k] is None:
                split_parents[k] = new_split_parent()
    return bounded


def _normalize_cesmm_in_chunks(chunks: list[str]) -> list[str]:
    """Collapse OCR-spaced CESMM codes (``D 549.2`` → ``D549.2``) in chunks."""
    if not chunks:
        return chunks
    from app.core.rag.vector_store import normalize_cesmm_item_codes
    return [normalize_cesmm_item_codes(c) for c in chunks]


def chunk_extracted_document(
    text: str,
    chunker: str = "default",
    filename: str = "",
    split_parents: list[int | None] | None = None,
) -> list[str]:
    """Chunk extracted document text, keeping Contract Data rows intact.

    Prose (or the whole document when no Contract Data section is found)
    uses the requested ``chunker``. Contract Data / Appendix-to-Tender /
    Contract Particulars sections are *replaced* by row-preserving
    particulars chunks so the default 500-word splitter cannot cut a
    filled-in amount mid-row. Those particulars chunks are the only copy
    of that section in the index.

    CESMM item codes are space-collapsed before chunking so ``D 549.2``
    and ``D549.2`` share a token and a row stays adjacent to its figures.

    ``split_parents`` (optional) gets one entry per returned chunk: the id
    shared by the pieces of one prose chunk the ceiling split, or None.
    """
    if not text or not text.strip():
        return []
    from app.core.rag.vector_store import normalize_cesmm_item_codes
    text = normalize_cesmm_item_codes(text)
    from app.core.contract_data_chunks import (
        contract_data_particulars_chunks,
        contract_data_spans,
    )

    parents = split_parents
    spans = contract_data_spans(text, filename)
    if not spans:
        return _chunk_prose_segment(text, chunker, parents)
    chunks: list[str] = []
    prev = 0
    for start, end in spans:
        if start > prev:
            chunks.extend(_chunk_prose_segment(text[prev:start], chunker, parents))
        cd_chunks = contract_data_particulars_chunks(text[start:end], filename)
        if cd_chunks:
            chunks.extend(cd_chunks)
            if parents is not None:
                parents.extend([None] * len(cd_chunks))
        else:
            chunks.extend(_chunk_prose_segment(text[start:end], chunker, parents))
        prev = end
    if prev < len(text):
        chunks.extend(_chunk_prose_segment(text[prev:], chunker, parents))
    if not chunks:
        return _chunk_prose_segment(text, chunker, parents)
    return chunks


_PAGE_KEY_DROP = re.compile(r"[\W_]+")


def _page_key(text: str) -> str:
    """Letters and digits only, lower-cased.

    Chunking re-flows whitespace and collapses OCR-spaced item codes, so a
    chunk is not a byte-substring of the extracted text; its letters and
    digits are, in order. Matching on those keeps chunk text untouched.
    """
    return _PAGE_KEY_DROP.sub("", text).lower()


def _later_line_probe(
    chunk: str, key: str, skeleton: str, floor: int, probe_len: int,
) -> int:
    """Where a chunk's first source line after a synthetic lead starts.

    A stage may prepend text the source never held (a label naming the stage,
    a re-serialised ``key: value`` lead). The chunk's leading characters then
    match nothing, while its later lines are verbatim source text. Probes
    those line starts in order and returns a hit only when it is unique at or
    after ``floor`` (the previous chunk's own start): a window that occurs
    again later, or only before the previous chunk, cannot place this chunk
    in reading order and is skipped. -1 when no later line is locatable (the
    caller keeps None).
    """
    windows: list[str] = []
    offset = 0
    for idx, line in enumerate(chunk.splitlines()):
        if idx and offset < len(key):
            windows.append(key[offset:offset + probe_len])
        offset += len(_page_key(line))
    for probe in windows:
        if len(probe) < _MIN_CHUNK_PAGE_PROBE_CHARS:
            continue
        at = skeleton.find(probe, floor)
        if at < 0 or skeleton.find(probe, at + 1) >= 0:
            continue
        return at
    return -1


def chunk_start_pages(
    text: str,
    page_starts: list[list[int]] | list[tuple[int, int]] | None,
    chunks: list[str],
) -> list[int | None]:
    """The 1-based source page each chunk's text begins on (None if unknown).

    ``page_starts`` is ``[[page, offset], ...]``: where each page's text starts
    in ``text`` (recorded by PDF extraction). Each chunk's leading letters and
    digits are located in the same projection of ``text``, searching forward
    from the previous chunk so a repeated running header resolves to the
    occurrence in reading order, and never before the previous chunk's own
    start -- pages only move forward. A chunk whose lead the source does not
    hold (a stage's label or re-serialised lead) is located by its first later
    line that does. A chunk that cannot be located at all (synthesized
    summaries) gets None rather than a guess.
    """
    if not chunks:
        return []
    if not page_starts or not text:
        return [None] * len(chunks)
    import bisect

    starts = sorted(
        ((int(p), int(o)) for p, o in page_starts), key=lambda s: s[1]
    )
    keys: list[str] = []
    key_pos: list[int] = []
    pages: list[int] = []
    pos = 0
    for idx, (page, offset) in enumerate(starts):
        end = starts[idx + 1][1] if idx + 1 < len(starts) else len(text)
        seg = _page_key(text[offset:end])
        key_pos.append(pos)
        pages.append(page)
        keys.append(seg)
        pos += len(seg)
    skeleton = "".join(keys)
    probe_len = chunk_page_probe_chars()
    out: list[int | None] = []
    # ``floor`` is the previous chunk's own start: no chunk may be placed
    # before it. ``cursor`` is where this chunk's text is looked for first --
    # after the previous chunk's first half -- and may sit past a chunk that
    # starts inside that half (overlap), so a miss retries from ``floor``.
    floor = 0
    cursor = 0
    for chunk in chunks:
        raw = chunk or ""
        key = _page_key(raw)
        probe = key[:probe_len]
        if not probe:
            out.append(None)
            continue
        at = skeleton.find(probe, cursor)
        if at < 0:
            at = skeleton.find(probe, floor)
        if at < 0:
            at = _later_line_probe(raw, key, skeleton, floor, probe_len)
            if at < 0:
                out.append(None)
                continue
        out.append(pages[bisect.bisect_right(key_pos, at) - 1])
        floor = at
        cursor = at + len(key) // 2
    return out


# ── index persistence ─────────────────────────────────────────────────────────

# ── storage: one header row per project + one row per entry ──────────────────
#
# ``doc_index.index_json`` used to carry EVERY entry of a project, chunk text
# included, as one blob -- 48 MB for a 3,191-document project -- and every
# single-document update read and rewrote the whole blob. Live 2026-10-03:
# a Drive resume re-touched 673 already-skipped files and produced 4,479 full
# rewrites in 80 minutes (~430 GB over the wire, 1.1 TB of buffer traffic);
# the same mechanism is where the Neon "history" came from. The blob now holds
# only the header (``project_id``, ``built_at``); every document / skipped
# entry is its own ``doc_index_entries`` row, so touching one document moves
# one row and an unchanged entry moves nothing.
#
# ``_load_index`` still returns the historical dict shape
# ``{project_id, built_at, documents: [...], skipped: [...]}``.

_KIND_DOCUMENT = "document"
_KIND_SKIPPED = "skipped"
_ENTRY_LIST_KEYS = ("documents", "skipped")


def _header_from(data: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in data.items() if k not in _ENTRY_LIST_KEYS}


def _slim_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """The stored form of an entry: identity and counts, never chunk text.

    ``chunks_v2`` is the only store of chunk text. An entry that still
    carries a ``chunks`` list (a pre-0018 blob, a legacy on-disk index, a
    caller that built the old shape) is reduced to ``chunk_count`` here, so
    nothing that reaches a row can carry the text whatever the caller did.
    """
    if "chunks" not in entry:
        return entry
    out = {k: v for k, v in entry.items() if k != "chunks"}
    chunks = entry.get("chunks")
    if "chunk_count" not in out:
        out["chunk_count"] = len(chunks) if isinstance(chunks, list) else 0
    return out


def _entries_of(data: dict[str, Any] | None) -> dict[str, tuple[str, dict[str, Any]]]:
    """``document_id -> (kind, entry)`` for both lists of an index dict."""
    out: dict[str, tuple[str, dict[str, Any]]] = {}
    if not data:
        return out
    for kind, key in ((_KIND_DOCUMENT, "documents"), (_KIND_SKIPPED, "skipped")):
        for i, entry in enumerate(data.get(key) or []):
            if not isinstance(entry, dict):
                continue
            doc_id = str(entry.get("document_id") or "") or f"{kind}:{i}"
            out[doc_id] = (kind, _slim_entry(entry))
    return out


def _assemble_index(conn: Connection, project_id: str) -> dict[str, Any] | None:
    header = conn.execute(
        select(DocIndex.index_json).where(DocIndex.project_id == project_id)
    ).scalar_one_or_none()
    if not isinstance(header, dict):
        return None
    data = _header_from(header)
    data.setdefault("project_id", project_id)
    documents: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    rows = conn.execute(
        select(DocIndexEntry.kind, DocIndexEntry.entry_json)
        .where(DocIndexEntry.project_id == project_id)
        .order_by(DocIndexEntry.seq, DocIndexEntry.document_id)
    ).all()
    for kind, entry in rows:
        if isinstance(entry, dict):
            (skipped if kind == _KIND_SKIPPED else documents).append(entry)
    data["documents"] = documents
    data["skipped"] = skipped
    return data


def _next_seq(conn: Connection, project_id: str) -> int:
    cur = conn.execute(
        select(func.max(DocIndexEntry.seq)).where(DocIndexEntry.project_id == project_id)
    ).scalar()
    return int(cur or 0) + 1


def _write_index_diff(
    conn: Connection,
    project_id: str,
    old: dict[str, Any] | None,
    new: dict[str, Any],
) -> bool:
    """Persist ``new`` by writing only what differs from ``old``.

    Returns True when any row was written. ``built_at`` alone never forces a
    write: it is bookkeeping for "the index changed", so it moves only when
    an entry or another header field did.
    """
    now = _now()
    old_entries = _entries_of(old)
    new_entries = _entries_of(new)
    new_header = _header_from(new)
    new_header.setdefault("project_id", project_id)
    written = False
    if old is None:
        _ensure_project_row_on_conn(conn, project_id)
        conn.execute(
            insert(DocIndex).values(
                project_id=project_id, index_json=new_header, updated_at=now
            )
        )
        written = True
    seq = _next_seq(conn, project_id)
    for doc_id, (kind, entry) in new_entries.items():
        prev = old_entries.get(doc_id)
        if prev == (kind, entry):
            continue
        if prev is None:
            conn.execute(
                insert(DocIndexEntry).values(
                    project_id=project_id, document_id=doc_id, kind=kind,
                    seq=seq, entry_json=entry, updated_at=now,
                )
            )
            seq += 1
        else:
            conn.execute(
                update(DocIndexEntry)
                .where(
                    DocIndexEntry.project_id == project_id,
                    DocIndexEntry.document_id == doc_id,
                )
                .values(kind=kind, entry_json=entry, updated_at=now)
            )
        written = True
    for doc_id in old_entries.keys() - new_entries.keys():
        conn.execute(
            delete(DocIndexEntry).where(
                DocIndexEntry.project_id == project_id,
                DocIndexEntry.document_id == doc_id,
            )
        )
        written = True
    if old is not None:
        settled = {k: v for k, v in new_header.items() if k != "built_at"}
        settled_old = {k: v for k, v in _header_from(old).items() if k != "built_at"}
        if written or settled != settled_old:
            conn.execute(
                update(DocIndex)
                .where(DocIndex.project_id == project_id)
                .values(index_json=new_header, updated_at=now)
            )
            written = True
    return written


def migrate_blob_entries(conn: Connection) -> int:
    """Move entries out of pre-0018 ``doc_index`` blobs into rows. Idempotent.

    For every header row that still carries ``documents`` / ``skipped``
    lists: entries not yet present as rows are inserted (slimmed -- chunk
    text never lands in a row), then the lists are removed from the blob.
    Returns the number of project rows converted; a second run returns 0.
    """
    converted = 0
    rows = conn.execute(select(DocIndex.project_id, DocIndex.index_json)).all()
    for project_id, data in rows:
        if not isinstance(data, dict) or not any(k in data for k in _ENTRY_LIST_KEYS):
            continue
        current = _assemble_index(conn, project_id) or {"documents": [], "skipped": []}
        have = _entries_of(current)
        merged = {
            "documents": list(current.get("documents") or []),
            "skipped": list(current.get("skipped") or []),
        }
        for doc_id, (kind, entry) in _entries_of(data).items():
            if doc_id in have:
                continue
            merged["documents" if kind == _KIND_DOCUMENT else "skipped"].append(entry)
        header = _header_from(data)
        merged.update(header)
        _write_index_diff(conn, project_id, current, merged)
        conn.execute(
            update(DocIndex)
            .where(DocIndex.project_id == project_id)
            .values(index_json=header)
        )
        converted += 1
    return converted


@contextlib.contextmanager
def _index_txn(project_id: str):
    """One serialised write transaction per project, safe across processes.

    SQLite: ``BEGIN IMMEDIATE`` takes the write lock up front. PostgreSQL:
    a per-project advisory lock serialises concurrent first-time inserts
    (``FOR UPDATE`` cannot lock a row that does not exist yet).
    """
    with _INDEX_LOCK:
        _ensure_db()
        eng = get_engine()
        if eng.dialect.name == "sqlite":
            with eng.connect() as conn:
                conn = conn.execution_options(isolation_level="AUTOCOMMIT")
                conn.exec_driver_sql("BEGIN IMMEDIATE")
                try:
                    yield conn
                    conn.exec_driver_sql("COMMIT")
                except BaseException:
                    conn.exec_driver_sql("ROLLBACK")
                    raise
            return
        with eng.begin() as conn:
            lock_key = zlib.crc32(project_id.encode("utf-8")) & 0x7FFFFFFF
            conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": lock_key})
            yield conn


def _ensure_project_row(project_id: str, session: Session) -> None:
    """Satisfy doc_index.project_id FK when tests or legacy imports use bare ids."""
    if session.get(Project, project_id) is not None:
        return
    session.add(
        Project(
            id=project_id,
            name=project_id,
            client=None,
            status="active",
            aconex_connected=False,
            user_id="system",
            created_at=_now(),
        )
    )
    session.flush()


def _ensure_project_row_on_conn(conn: Connection, project_id: str) -> None:
    """FK helper for the SQLite BEGIN IMMEDIATE connection path."""
    exists = conn.execute(
        select(Project.id).where(Project.id == project_id)
    ).scalar_one_or_none()
    if exists is not None:
        return
    conn.execute(
        insert(Project).values(
            id=project_id,
            name=project_id,
            client=None,
            status="active",
            aconex_connected=False,
            user_id="system",
            created_at=_now(),
        )
    )


def _import_legacy_json_indexes(session: Session) -> None:
    """Import pre-SQLite data/doc_index/<pid>.json files once."""
    legacy = _legacy_index_dir()
    if not os.path.isdir(legacy):
        return
    for fn in os.listdir(legacy):
        if not fn.endswith(".json"):
            continue
        pid = fn[:-5]
        if _is_master_corpus_alias(pid):
            continue  # virtual alias — never materialise a real row for it
        if session.get(DocIndex, pid) is not None:
            continue
        try:
            with open(os.path.join(legacy, fn), "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        _write_index_diff(session.connection(), pid, None, data)


def _import_legacy_sqlite_db(session: Session) -> None:
    """Import rows from the legacy dedicated doc_index.db file once."""
    path = _legacy_db_path()
    if not os.path.isfile(path):
        return
    with sqlite3.connect(path, timeout=30.0) as leg:
        for pid, index_json, updated_at in leg.execute(
            "SELECT project_id, index_json, updated_at FROM doc_index"
        ):
            if _is_master_corpus_alias(pid):
                continue  # virtual alias — never materialise a real row for it
            if session.get(DocIndex, pid) is not None:
                continue
            try:
                data = json.loads(index_json)
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(data, dict):
                continue
            _write_index_diff(session.connection(), pid, None, data)


def init_db() -> None:
    """Ensure the schema exists and import any legacy on-disk indexes.

    Pre-SQLite deployments stored each index as data/doc_index/<pid>.json.
    Pre-unified deployments used data/doc_index.db. Both are imported once
    per database URL (rows already present are left untouched); source files
    are left in place.
    """
    global _initialized, _initialized_for_url
    url = get_database_url()
    if _initialized and _initialized_for_url == url:
        return
    with _INDEX_LOCK:
        if _initialized and _initialized_for_url == url:
            return
        from app.core.projects import init_db as init_projects_db

        init_projects_db()
        _ensure_sqlite_parent_dir()
        DocIndex.__table__.create(bind=engine, checkfirst=True)
        DocIndexEntry.__table__.create(bind=engine, checkfirst=True)
        if _initialized_for_url != url:
            with SessionLocal() as session:
                _import_legacy_json_indexes(session)
                # Flush pending DocIndex rows so the SQLite-migration's
                # ``session.get(DocIndex, pid)`` dedupe check can see them.
                # Without this, both migrations independently add a row for
                # any project_id present in both legacy sources, and the
                # final commit fails with the UNIQUE constraint.
                session.flush()
                _import_legacy_sqlite_db(session)
                session.commit()
            # Self-heal: drop any real row carrying the virtual master-corpus
            # alias id (a stale _ensure_project_row artifact that duplicates the
            # injected alias in listings).
            try:
                _purge_spurious_master_corpus_row()
            except Exception:
                _logging.getLogger(__name__).warning(
                    "init_db: spurious master-corpus row cleanup failed", exc_info=True
                )
            _initialized_for_url = url
        _initialized = True


def _ensure_db() -> None:
    url = get_database_url()
    if not _initialized or _initialized_for_url != url:
        init_db()


def _load_index(project_id: str) -> dict[str, Any] | None:
    """Read the stored index for ``project_id``. Returns None if absent."""
    _ensure_db()
    with get_engine().connect() as conn:
        return _assemble_index(conn, project_id)


def skipped_count(project_id: str) -> int:
    """Number of skipped (unsupported) entries, without loading any entry."""
    _ensure_db()
    with get_engine().connect() as conn:
        n = conn.execute(
            select(func.count())
            .select_from(DocIndexEntry)
            .where(
                DocIndexEntry.project_id == project_id,
                DocIndexEntry.kind == _KIND_SKIPPED,
            )
        ).scalar()
    return int(n or 0)


def drop_index_entry(project_id: str, document_id: str) -> bool:
    """Remove one document's index entry (one row). True when a row went."""
    with _index_txn(project_id) as conn:
        result = conn.execute(
            delete(DocIndexEntry).where(
                DocIndexEntry.project_id == project_id,
                DocIndexEntry.document_id == document_id,
            )
        )
        return bool(result.rowcount)


def _write_index(project_id: str, data: dict[str, Any]) -> None:
    """Replace the stored index for ``project_id`` (a full-rebuild write).

    Reuses ``_update_index`` so the full-rebuild path gets the same
    cross-process serialization as incremental updates; only entries that
    actually differ are written.
    """
    _update_index(project_id, lambda _current: data)


def _update_index(
    project_id: str,
    mutate: Callable[[dict[str, Any] | None], dict[str, Any]],
) -> dict[str, Any]:
    """Atomic read-modify-write of a project's index.

    Runs ``mutate(current_or_None) -> new_index`` inside one serialised
    write transaction (see ``_index_txn``), then persists only the entries
    that changed. A mutate that changes nothing writes nothing.
    """
    with _index_txn(project_id) as conn:
        current_raw = _assemble_index(conn, project_id)
        current = copy.deepcopy(current_raw) if current_raw is not None else None
        updated = mutate(current)
        _write_index_diff(conn, project_id, current_raw, updated)
        return updated


def _upsert_index_entry(
    project_id: str, document_id: str, kind: str, entry: dict[str, Any],
) -> bool:
    """Replace one document's entry without reading the project's others.

    This is the per-document path ``index_document`` takes: one row read,
    at most one row written, and nothing at all when the entry is identical
    to what is stored (a re-run over an unchanged file is a no-op, not a
    rewrite). Returns True when a row was written.
    """
    entry = _slim_entry(entry)
    with _index_txn(project_id) as conn:
        now = _now()
        header = conn.execute(
            select(DocIndex.index_json).where(DocIndex.project_id == project_id)
        ).scalar_one_or_none()
        existing = conn.execute(
            select(DocIndexEntry.kind, DocIndexEntry.entry_json).where(
                DocIndexEntry.project_id == project_id,
                DocIndexEntry.document_id == document_id,
            )
        ).first()
        if existing is not None and existing[0] == kind and existing[1] == entry:
            return False
        if header is None:
            _ensure_project_row_on_conn(conn, project_id)
            conn.execute(
                insert(DocIndex).values(
                    project_id=project_id,
                    index_json={"project_id": project_id, "built_at": now},
                    updated_at=now,
                )
            )
        else:
            h = dict(header) if isinstance(header, dict) else {"project_id": project_id}
            h["built_at"] = now
            conn.execute(
                update(DocIndex)
                .where(DocIndex.project_id == project_id)
                .values(index_json=h, updated_at=now)
            )
        if existing is None:
            conn.execute(
                insert(DocIndexEntry).values(
                    project_id=project_id, document_id=document_id, kind=kind,
                    seq=_next_seq(conn, project_id), entry_json=entry, updated_at=now,
                )
            )
        else:
            conn.execute(
                update(DocIndexEntry)
                .where(
                    DocIndexEntry.project_id == project_id,
                    DocIndexEntry.document_id == document_id,
                )
                .values(kind=kind, entry_json=entry, updated_at=now)
            )
        return True


def _ext_of(filename: str) -> str:
    _, ext = os.path.splitext((filename or "").lower())
    return ext


def _unsupported_skip_reason(ext: str) -> str:
    """Skip-list reason for an extension the text indexer does not parse.

    ``.dwg`` / ``.dxf`` stay open work (``ingest_status`` recoverable). They
    are not a zero-chunk failure and this path does not parse them.
    """
    from app.core.ingest_status import RECOVERABLE_EXTS

    if ext in RECOVERABLE_EXTS:
        return "skipped_recoverable"
    return "unsupported_type"


def index_project(
    project_id: str, *, profile: str = PROFILE_USER_UPLOAD,
) -> dict[str, Any]:
    """Build (or rebuild) the full text index for ``project_id``.

    ``profile`` picks the extraction gates (see ``PROFILE_CORPUS_BUILD``); a
    document whose text stage fell short is stamped TEXT_SPARSE with the
    reason, so its table chunks alone never read as a fully indexed body.

    For each document:
    - unsupported extension → record under ``skipped`` with reason
      ``"unsupported_type"``
    - supported extension → extract text → chunk → store entry

    A Drive-sourced row (``bytes_state=not_stored``) has no local bytes to
    re-extract, so it is skipped: its existing entry and chunks are preserved
    rather than wiped by the zero-chunk stamp (``EXTRACT_FAILED`` deletes
    chunks), and it is counted ``skipped_not_stored`` in the summary.

    A chat session's file is skipped before extraction: it gets no chunks
    and no entry, and is counted ``skipped_session_only``.

    Persists the result as JSON and returns a summary dict.
    """
    _checked_profile(profile)
    docs = _projects.list_documents(project_id, all_sessions=True)
    # ``_entries_of`` maps document_id -> (kind, entry) in the stored index.
    prior = _entries_of(_load_index(project_id))

    documents: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    # Zero-chunk docs split by WHY nothing indexed, so an operator can tell a
    # terminal byte loss ("File missing, re-upload") from a Drive-sourced row
    # that never had local bytes (needs a Drive re-ingest) from a transient
    # mount/permission failure (retry). ``list_documents`` already computed
    # ``bytes_state``/``bytes_state_reason`` via ``document_byte_inspection``.
    missing_files: list[dict[str, Any]] = []
    not_stored: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []
    # A chat session's file never enters the project's index (the same rule
    # ``_index_document`` keeps): it is listed here because maintenance must
    # see every row, then skipped before any extraction or chunk write, and
    # no prior entry is carried into the rebuilt index.
    session_only: list[dict[str, Any]] = []
    total_chunks = 0
    ocr_chunks = 0
    zero_chunk = 0
    skipped_not_stored = 0

    for doc in docs:
        filename = doc.get("original_name", "")
        if _projects.is_session_document(doc.get("metadata")):
            session_only.append({
                "document_id": doc["id"],
                "filename": filename,
                "reason": "session_only",
            })
            continue
        ext = _ext_of(filename)

        if ext not in _SUPPORTED_EXTS:
            fingerprint = f"{doc['uploaded_at']}:{doc['size']}"
            skipped.append({
                "document_id": doc["id"],
                "filename": filename,
                "reason": _unsupported_skip_reason(ext),
                "fingerprint": fingerprint,
            })
            continue

        state = doc.get("bytes_state")
        if state == byte_store.NOT_STORED:
            # Drive-sourced (or otherwise never-locally-stored) rows have no
            # bytes to re-extract. Never stamp a NO_CHUNK status for them:
            # ZERO_CHUNK / EXTRACT_FAILED delete the doc's chunks. Skip the
            # row, carry the existing entry forward when one exists, and count
            # it ``skipped_not_stored`` so a rebuild on a Drive-sourced
            # project never wipes its retrieval index.
            rec: dict[str, Any] = {
                "document_id": doc["id"],
                "filename": filename,
                "reason": doc.get("bytes_state_reason") or "",
            }
            not_stored.append(rec)
            prior_entry = prior.get(str(doc["id"]))
            if prior_entry is not None and prior_entry[0] == _KIND_DOCUMENT:
                entry = dict(prior_entry[1])
                rec["kept"] = True
                documents.append(entry)
                total_chunks += int(entry.get("chunk_count") or 0)
            skipped_not_stored += 1
            continue

        file_path = doc.get("file_path") or ""
        text, meta = _extract_for_profile(file_path, filename, profile)
        meta = dict(meta or {})
        chunks, pages = _text_chunks_with_pages(
            text, meta, _chunker_for_document(filename), filename,
        )
        text_chunk_count = len(chunks)
        # BOQ → RAG: mirror index_document so the package total + line items
        # are retrievable regardless of which indexing path ran.
        doc_attrs: dict[str, Any] = {}
        boq_chunks = _boq_chunks_for_document(
            file_path, filename, ext, project_id, doc_attrs,
        )
        from app.core.chunk_bounds import bound_chunks, bound_units_with_pages

        if boq_chunks:
            chunks = chunks + bound_chunks(boq_chunks, merge=False)
        # Drawing → RAG: same mirroring rule as the BOQ hook. Both indexing
        # paths must append these or a schedule is retrievable after one kind
        # of ingest and invisible after the other.
        drawing_pages: list[int | None] = []
        drawing_chunks = _drawing_chunks_for_document(
            file_path, filename, ext, project_id, doc_attrs, drawing_pages,
        )
        _record_document_attributes(doc["id"], doc_attrs)
        pages = pages + [None] * (len(chunks) - len(pages))
        if drawing_chunks:
            bounded, bounded_pages = bound_units_with_pages(
                drawing_chunks, drawing_pages,
            )
            chunks = chunks + bounded
            pages = pages + bounded_pages
        meta["chunk_pages"] = pages
        chunks = _normalize_cesmm_in_chunks(chunks)
        _record_stage_split(meta, text_chunk_count, len(chunks) - text_chunk_count)

        if not chunks:
            # A file that yields no text is never recorded as indexed: the
            # ledger gets the ZERO_CHUNK class (or EXTRACT_FAILED), which
            # resume bounds like any open outcome, and it is not an entry.
            zero_chunk += 1
            _stamp_index_ledger(
                doc["id"], filename, 0, extract_failed=bool(meta.get("extract_failed")),
            )
            state = doc.get("bytes_state")
            rec: dict[str, Any] = {
                "document_id": doc["id"],
                "filename": filename,
                "reason": doc.get("bytes_state_reason") or "",
            }
            if state == byte_store.MISSING:
                missing_files.append(rec)
            elif state == byte_store.UNAVAILABLE:
                unavailable.append(rec)
            elif state == byte_store.NOT_STORED:
                not_stored.append(rec)
            continue

        fingerprint = f"{doc['uploaded_at']}:{doc['size']}"
        entry: dict[str, Any] = {
            "document_id": doc["id"],
            "filename": filename,
            "fingerprint": fingerprint,
            "chunk_count": len(chunks),
        }
        if meta.get("ocr_low_quality"):
            entry["ocr_low_quality"] = True
        shortfall = _text_stage_shortfall(meta)
        if shortfall:
            entry["text_stage_shortfall"] = shortfall
            _stamp_index_ledger(
                doc["id"], filename, len(chunks), text_stage_shortfall=shortfall,
            )
        documents.append(entry)
        total_chunks += len(chunks)
        ocr_flags = _ocr_flags_for(chunks, meta)
        if ocr_flags:
            ocr_chunks += sum(ocr_flags)

        # PR #94: mirror the RAG hook from ``index_document`` so the
        # chunks table stays in sync with the JSON index. Without this,
        # ``index_project`` left the chunks table empty and the new
        # hybrid-retriever-backed ``search_project_documents`` returned
        # nothing — even though the JSON index was fresh.
        try:
            from app.core.rag import retriever as _rag
            if _rag.available() and chunks:
                _rag.index_chunks(
                    project_id, doc["id"], chunks,
                    pages=_pages_for(chunks, meta),
                    ocr_flags=ocr_flags,
                )
        except Exception as exc:  # noqa: BLE001 — RAG must never break primary indexing
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "RAG indexing skipped for %s during index_project: %s",
                doc["id"], exc,
            )

    index_data: dict[str, Any] = {
        "project_id": project_id,
        "built_at": _now(),
        "documents": documents,
        "skipped": skipped,
    }
    _write_index(project_id, index_data)

    indexed = len(documents)
    skipped_unsupported = len(skipped)
    if zero_chunk and indexed == 0:
        return {
            "status": "error",
            "error": "ZERO_CHUNK",
            "banner": (
                f"ERROR: re-index produced 0 chunks across {zero_chunk} documents — "
                "check extractor/OCR logs."
            ),
            "project_id": project_id,
            "indexed": 0,
            "zero_chunk": zero_chunk,
            "skipped_unsupported": skipped_unsupported,
            "total_chunks": 0,
            "ocr_chunks": ocr_chunks,
            "missing_files": missing_files,
            "missing_files_count": len(missing_files),
            "not_stored": not_stored,
            "not_stored_count": len(not_stored),
            "skipped_not_stored": skipped_not_stored,
            "unavailable": unavailable,
            "unavailable_count": len(unavailable),
            "session_only": session_only,
            "skipped_session_only": len(session_only),
        }

    return {
        "status": "ok",
        "project_id": project_id,
        "indexed": indexed,
        "zero_chunk": zero_chunk,
        "skipped_unsupported": skipped_unsupported,
        "total_chunks": total_chunks,
        "ocr_chunks": ocr_chunks,
        "missing_files": missing_files,
        "missing_files_count": len(missing_files),
        "not_stored": not_stored,
        "not_stored_count": len(not_stored),
        "skipped_not_stored": skipped_not_stored,
        "unavailable": unavailable,
        "unavailable_count": len(unavailable),
        "session_only": session_only,
        "skipped_session_only": len(session_only),
    }


# ── BOQ → RAG wiring ────────────────────────────────────────────────────────
# A bill-of-quantities document gets its COMPUTED total + line items appended
# as retrievable chunks, so "what is the total package value?" is answerable
# from the corpus. The raw spreadsheet/table text alone never contains the sum;
# boq_processor computes it. Best-effort: a parse failure never blocks the
# primary text indexing.

_BOQ_NAME_RE = re.compile(
    # The ``boq`` token is bounded by lookarounds, not ``\b``: underscore is a
    # word character, so ``\bboq\b`` missed ``Tender_BOQ_rev2.pdf`` and
    # ``BOQ_Section4.pdf``, a separator shape real corpora use. ``_``, ``-``,
    # ``.`` and space count alike, as in ``_DRAWING_NAME_RE``. ``s?`` takes
    # the plural (``BOQs.pdf``).
    r"(?<![A-Za-z0-9])boqs?(?![A-Za-z0-9])"
    r"|bill[\s_-]*of[\s_-]*quantit|schedule[\s_-]*of[\s_-]*quantit|priced",
    re.IGNORECASE,
)

#: Public name for the same test, so retrieval can ask "is this document a
#: bill of quantities?" without a second copy of the pattern drifting from
#: this one. ``app.core.rag.retriever`` consumes it through a deferred import
#: (this module imports the retriever, so the dependency only runs one way at
#: import time).
BOQ_FILENAME_RE = _BOQ_NAME_RE


def _looks_like_boq(filename: str, ext: str) -> bool:
    """Cheap gate before invoking the (heavier) BOQ parser.

    Spreadsheets are usually cost/quantity tables, so always attempt them
    (pandas parse is cheap). PDFs are attempted ONLY when the filename signals
    a BOQ, so we don't run pdfplumber table extraction on every PDF ingest.
    """
    if ext in {".xlsx", ".xls", ".csv"}:
        return True
    if ext == ".pdf" and _BOQ_NAME_RE.search(filename or ""):
        return True
    return False


def _boq_summary_chunks(result: dict[str, Any]) -> list[str]:
    """Stringify a boq_processor result into retrievable chunks.

    ACCURACY GUARD (no-assumptions rule): when ``pages_skipped > 0`` the total
    is reported as PARTIAL / INCOMPLETE — never a confident figure — so chat
    can never state a wrong package value with confidence.
    """
    if not result or result.get("status") != "success":
        return []
    line_items = result.get("line_items") or []
    total = result.get("total_cost")
    if not line_items and total is None:
        return []
    currency = (result.get("currency") or "").strip()
    pages_skipped = result.get("pages_skipped") or 0
    out: list[str] = []
    if total is not None:
        # Phrase the total the way users actually ask ("what is the total
        # package value?"), so this chunk out-matches generic contract
        # templates that merely mention "package value".
        if pages_skipped:
            out.append(
                "BOQ partial total — total package value / total contract value "
                "(some pages could not be parsed, this figure is INCOMPLETE): "
                f"{total} {currency}".strip()
            )
        else:
            out.append(
                "BOQ total — total package value, total contract value, total "
                f"cost of the bill of quantities: {total} {currency} "
                "(sum of all priced line items).".strip()
            )
    cost_breakdown = result.get("cost_breakdown") or {}
    if cost_breakdown:
        parts = [
            f"{section} {v.get('total')} {currency} ({v.get('percentage')}%)"
            for section, v in cost_breakdown.items()
        ]
        out.append("BOQ cost breakdown by section — " + "; ".join(parts))
    source = (result.get("source_name") or "").strip()
    src_prefix = f" [{source}]" if source else ""
    # Terminology alias so a "sewer" query matches "waste water" content and vice
    # versa (they are the SAME network; storm/surface water is a different one).
    _blob = " ".join(str(it.get("description") or "") for it in line_items).lower()
    if any(w in _blob for w in ("sewer", "foul", "waste water", "wastewater", "sanitary")):
        out.append(
            f"TERMINOLOGY{src_prefix}: in this Bill of Quantities the terms "
            "'sewer', 'foul sewer', 'foul drainage', 'sanitary drainage' and "
            "'waste water' all mean the SAME network. 'Storm water' / 'surface "
            "water' is a DIFFERENT, separate network. A question about 'sewer' "
            "quantities is answered by the 'waste water' / 'foul' items, and "
            "vice versa."
        )
    # NOTE: no software "aggregate total" chunk. Blindly summing OCR'd line-item
    # quantities is wrong — units are mixed and often mis-read (excavation /
    # backfill / concrete are m3, pipe-laying is LM, bedding is m3 or LM-by-
    # section), so a summed grand total is meaningless. Per-item chunks below
    # carry each measured quantity as-is; totals come from the operator's
    # verified figures, not from summing scanned line items.
    # Name the source BOQ on every line-item chunk so retrieval can disambiguate
    # WITHIN a project that holds several BOQs (e.g. the client project's three distinct
    # demolition totals must never be conflated). Phrase quantity/rate/total with
    # the synonyms operators actually type ("total quantity", "unit price",
    # "total price") plus the unit (UOM), so "unit price of X" / "total quantity
    # of X" retrieve cleanly.
    for item in line_items:
        desc = (item.get("description") or item.get("item_key") or "item").strip()
        unit = (item.get("unit") or "").strip()
        unit_str = f" {unit}" if unit else ""
        section = (item.get("section") or "").strip()
        bill_prefix = (
            f" [bill {section}]" if section and section.lower() != "general" else ""
        )
        out.append(
            f"BOQ line item{bill_prefix}{src_prefix} — {desc}: total quantity "
            f"{item.get('quantity')}{unit_str}, unit price (rate) "
            f"{item.get('unit_cost')}, total price (amount) "
            f"{item.get('total_cost')} {currency}".strip()
        )
    return out


#: ``documents.metadata`` key holding the BOQ verified-total fact. A
#: document-level attribute, never chunk text: a stored warning sentence is
#: embedded and FTS-indexed like content, ranks for every "total"/"bill" ask,
#: and cannot be told apart from what the document says.
BOQ_TOTAL_META_KEY = "boq_total"


def _boq_total_attribute(result: Any, *, parse_error: str | None = None) -> dict[str, Any]:
    """The verified-total fact for one BOQ parse, as a metadata attribute.

    ``verified`` is True only when the parsed rows were cross-checked against
    the bill's own stated total. boq_processor sums priced line items; it does
    not read a "carried to summary" row, so nothing it returns is verified and
    no total is recorded here. The reason names what the parser observed --
    never a guess at the cause (a typed bill whose table the parser missed is
    not a scanned PDF).
    """
    attr: dict[str, Any] = {"verified": False}
    if parse_error is not None:
        attr["reason"] = "parse_error"
        attr["detail"] = parse_error[:200]
        return attr
    res = result if isinstance(result, dict) else {}
    if res.get("status") != "success":
        attr["reason"] = "parse_failed"
        detail = str(res.get("error") or "").strip()
        if detail:
            attr["detail"] = detail[:200]
        return attr
    priced = len(res.get("line_items") or [])
    attr["priced_rows"] = priced
    if not priced:
        attr["reason"] = "no_priced_rows"
    elif res.get("pages_skipped"):
        attr["reason"] = "pages_skipped"
        attr["pages_skipped"] = int(res.get("pages_skipped") or 0)
    else:
        attr["reason"] = "not_cross_checked"
    return attr


def boq_total_status(document: dict[str, Any] | None) -> dict[str, Any] | None:
    """Read the BOQ verified-total attribute off a document dict, or None.

    The reader the answer path's total guard consumes instead of retrieving a
    stored warning chunk. None means the document was never staged as a BOQ.
    """
    meta = _projects.coerce_document_metadata((document or {}).get("metadata"))
    attr = meta.get(BOQ_TOTAL_META_KEY)
    return dict(attr) if isinstance(attr, dict) else None


def _record_document_attributes(document_id: str, attrs: dict[str, Any] | None) -> None:
    """Merge the structured stages' document attributes onto the row."""
    if not attrs:
        return
    try:
        _projects.update_document_metadata(document_id, dict(attrs))
    except Exception:
        logger.warning(
            "could not record document attributes for %s", document_id, exc_info=True,
        )


def _boq_chunks_for_document(
    file_path: str,
    filename: str,
    ext: str,
    project_id: str,
    attrs: dict[str, Any] | None = None,
) -> list[str]:
    """Return BOQ summary chunks for a BOQ-type document, or [] otherwise.

    When ``attrs`` is given, the verified-total fact is written into it under
    ``BOQ_TOTAL_META_KEY`` for the caller to store on the document row. No
    chunk is ever emitted for "no total": that fact is an attribute.

    Never raises -- a parse failure yields [] and an unverified attribute so
    the primary text indexing is unaffected.
    """
    if not file_path or not _looks_like_boq(filename, ext):
        return []
    try:
        from app.blocks.boq_processor import BOQProcessorBlock

        result = _run_sync(
            BOQProcessorBlock().process(
                {"file_path": file_path, "project_id": project_id}
            )
        )
        # Tag the result with the source BOQ name so per-line-item chunks can
        # name their origin (disambiguates several BOQs in one project).
        if isinstance(result, dict):
            result.setdefault("source_name", os.path.splitext(filename or "")[0])
        if attrs is not None:
            attrs[BOQ_TOTAL_META_KEY] = _boq_total_attribute(result)
        return _boq_summary_chunks(result)
    except Exception as exc:  # noqa: BLE001 — never block indexing on a BOQ parse
        _logging.getLogger(__name__).warning(
            "BOQ wiring skipped for %s: %s", filename, exc
        )
        if attrs is not None:
            attrs[BOQ_TOTAL_META_KEY] = _boq_total_attribute(
                None, parse_error=f"{type(exc).__name__}: {exc}",
            )
        return []


# ── Spreadsheet rows → RAG (inherited headers) ───────────────────────────────
#
# ``_xlsx``/``_xls``/``_csv`` flatten every sheet into pipe-joined rows WITHOUT
# the sheet name and WITHOUT the bill/section heading that sits above the
# items, so the prose chunker splits a bill into fragments where the item
# description, its figures and the bill number that scopes them land in
# different chunks. A lexical match on the item or the bill number then misses
# the row that holds the figure, and billed-quantity / unit-rate questions
# surface unrelated content.
#
# This emits ONE chunk per data row instead: the sheet name, the most recent
# bill/section heading above the row (inherited into every row under it), and
# the row's own cells labelled with their detected column names. A query that
# names the bill or the item therefore hits the row that states the figure.
# Pure and side-effect free; a parse failure yields [] and never blocks
# indexing.

_SPREADSHEET_EXTS = frozenset({".xlsx", ".xls", ".csv"})

# The band field's value when the row chunk's own sheet states no band. This is
# product text derived from the sheet's structure, not document wording. A row
# chunk's locator chain is `Sheet:` (always present) followed by the band, so a
# band that is silently absent makes a band-scoped question unable to reach the
# row and an answer unable to attribute it; the marker keeps the field in the
# same position for every row chunk.
_SPREADSHEET_NO_BAND = "(no band stated on this sheet)"

# A row whose measured columns are all empty becomes inherited "Bill:" context
# rather than a chunk, so a bare description-only row (a bill banner, a
# section title, a subtotal) scopes every measured row that follows it.


# Excel holds a number to 15 significant digits (the precision it displays
# and computes with). A cached formula result is written to the package as the
# nearest binary double, so 0.1 + 0.2 is stored as 0.30000000000000004. Read
# back at full repr, that tail lands in the row chunk as a figure the sheet
# itself never shows, and it never matches the figure as typed or printed.
_XLSX_SIGNIFICANT_DIGITS = 15


def _xlsx_cell_text(value: Any) -> str:
    """One .xlsx cell as the trimmed text the sheet states.

    A float is read at Excel's own precision, and a whole number prints
    without a decimal tail. A datetime with no time of day is the date alone,
    the way the .xls row reader prints a date cell. Every other value prints
    as ``str``, trimmed.
    """
    import datetime as _dt
    import math

    if value is None:
        return ""
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        rounded = float(f"{value:.{_XLSX_SIGNIFICANT_DIGITS}g}")
        if rounded.is_integer() and abs(rounded) < 10 ** _XLSX_SIGNIFICANT_DIGITS:
            return str(int(rounded))
        return str(rounded)
    if isinstance(value, _dt.datetime) and value.time() == _dt.time(0, 0):
        return value.date().isoformat()
    return str(value).strip()


def _spreadsheet_sheets(
    file_path: str, ext: str,
) -> list[tuple[str, list[list[str]]]]:
    """``(sheet_name, rows)`` for every sheet, cells as trimmed strings."""
    if ext == ".csv":
        import csv as _csv

        with file_crypto.open_plaintext(file_path) as plain_path:
            with open(plain_path, "r", newline="", encoding="utf-8", errors="replace") as fh:
                rows = [[c.strip() for c in row] for row in _csv.reader(fh)]
        return [("", rows)]
    if ext == ".xlsx":
        import openpyxl

        with file_crypto.open_plaintext(file_path) as readable:
            wb = openpyxl.load_workbook(readable, data_only=True)
            return [
                (
                    name,
                    [
                        [_xlsx_cell_text(c) for c in row]
                        for row in ws.iter_rows(values_only=True)
                    ],
                )
                for name, ws in ((n, wb[n]) for n in wb.sheetnames)
            ]
    # .xls (legacy BIFF). BIFF stores every number as a float and every date
    # as a day serial, so a raw cell value prints a quantity of 40 as "40.0"
    # and a date as "45678.0". Each cell is read through the same converter
    # the document-text reader uses, so the row chunk states a figure exactly
    # as the flat text of the same sheet does.
    import xlrd

    book = xlrd.open_workbook(file_contents=file_crypto.read_document(file_path))
    out: list[tuple[str, list[list[str]]]] = []
    for sheet in book.sheets():
        rows = []
        for r in range(sheet.nrows):
            row = []
            for cell in sheet.row(r):
                value = _text_extractors._xls_cell(cell, book.datemode)
                row.append("" if value is None else str(value).strip())
            rows.append(row)
        out.append((sheet.name, rows))
    return out


def _spreadsheet_header_row(
    rows: list[list[str]], block,
) -> tuple[int, dict[str, int]] | None:
    """Index of the column-header row and a ``field -> column index`` map.

    Reuses the BOQ processor's column aliasing (the single source of truth for
    what a description/quantity/rate/amount column is named) so this can never
    drift from the parse path. ``None`` when no header is found in the first 60
    rows (matching the parse path's banner-row scan).
    """
    limit = min(60, len(rows))
    for i in range(limit):
        colmap = _spreadsheet_header_map(rows[i], block)
        if colmap is not None:
            return i, colmap
    return None


def _spreadsheet_header_map(cells: list[str], block) -> dict[str, int] | None:
    """``field -> column index`` when ``cells`` is a column-header row, else None.

    The one header test, shared by the first header of a sheet and every later
    header row in it, so both read the same thing as a header.
    """
    resolved = block._resolve_columns(cells)
    if "description" not in resolved or len(resolved) < 2:
        return None
    colmap: dict[str, int] = {}
    for field, col in resolved.items():
        try:
            colmap[field] = cells.index(col)
        except ValueError:
            continue
    if "description" not in colmap:
        return None
    # A header names each column once, in a cell of its own: the fields
    # resolve to distinct column indices. One cell that matches several
    # aliases at once is a sentence that happens to contain the words
    # (a banner row, a note line), never a row of column names, and
    # reading it as the header shifts every field onto that one column.
    if len(set(colmap.values())) < 2:
        return None
    return colmap


def _spreadsheet_heading_above(rows: list[list[str]]) -> str:
    """The last banner-style row above the header (a lone label with letters)."""
    label = ""
    for row in rows:
        cells = [c for c in row if c != ""]
        if len(cells) == 1 and re.search(r"[A-Za-z]", cells[0]):
            label = cells[0]
    return label


def _spreadsheet_band_step(root: str, sub: str, label: str) -> tuple[str, str]:
    """The band path ``(root, sub)`` after a description-only ``label`` row.

    A label that reads as a bill heading by the bills' own heading grammar
    (``bill_sections._HEADING_RE``, the one grammar the bill readers share),
    or the first label on a sheet with no heading yet, opens a new bill: it
    becomes the root and clears the sub-label. Any other label (an item
    preamble, a sub-heading) is filed UNDER the current bill heading and
    replaces only the previous sub-label, so a measured row keeps the bill
    that scopes it and the description its item code continues.
    """
    from app.core.rag.bill_sections import _HEADING_RE

    if not root or _HEADING_RE.match(label):
        return label, ""
    return root, label


def _spreadsheet_band_for(sheet_name: str, band: str, band_sheet: str) -> str:
    """The band a row chunk on ``sheet_name`` may carry.

    A band is a locator: it names the bill/section the figure belongs to. It
    may be inherited only from a heading row in the SAME sheet. A band stated
    on another sheet is refused, never used as a fallback -- attaching it would
    give the row a foreign bill/section. When the row's own sheet states no
    band the chunk carries the explicit absence marker in the same field
    position, so the locator chain is complete for every row chunk.
    """
    if band and band_sheet == sheet_name:
        return band
    return _SPREADSHEET_NO_BAND


def _spreadsheet_row_chunks(
    file_path: str, filename: str, ext: str,
) -> list[str]:
    """One retrievable chunk per measured spreadsheet row, headers inherited."""
    if ext not in _SPREADSHEET_EXTS or not file_path:
        return []
    from app.core import chunk_noise
    # The derived bill workbook writes its heading path with this separator.
    from app.core.bill_table_geometry import _PATH_SEP

    try:
        from app.blocks.boq_processor import BOQProcessorBlock

        block = BOQProcessorBlock()
        sheets = _spreadsheet_sheets(file_path, ext)
    except Exception as exc:  # noqa: BLE001 — never block indexing on a sheet
        _logging.getLogger(__name__).warning(
            "spreadsheet row wiring skipped for %s: %s", filename, exc
        )
        return []
    chunks: list[str] = []
    for sheet_name, rows in sheets:
        found = _spreadsheet_header_row(rows, block)
        if found is None:
            continue
        hdr_idx, colmap = found
        desc_idx = colmap.get("description")
        figure_idxs = [
            colmap[f] for f in ("quantity", "rate", "total", "unit") if f in colmap
        ]
        # The columns that hold a measured figure. A unit is a label, not a
        # figure, so a unit cell alone never makes a row a total line.
        total_line_idxs = [
            colmap[f] for f in ("quantity", "rate", "total") if f in colmap
        ]
        header_cells = list(rows[hdr_idx])
        while header_cells and header_cells[-1] == "":
            header_cells.pop()
        # The band is a path: the bill heading (`root`), then the latest
        # description-only label under it (`sub`, an item preamble or a
        # sub-heading). See `_spreadsheet_band_step`.
        root = _spreadsheet_heading_above(rows[:hdr_idx])
        sub = ""
        # The label of the row just above, while no measured row came between.
        prev_label = ""
        # The sheet that stated `band`. Inheritance is refused across sheets
        # by `_spreadsheet_band_for`, so a later sheet can never pick up this
        # one's band even if this state outlives the loop iteration.
        band_sheet = sheet_name
        for row in rows[hdr_idx + 1:]:
            cells = list(row)
            while cells and cells[-1] == "":
                cells.pop()
            if not any(cells):
                continue
            # A repeated column-header row (each later bill in a sheet re-prints
            # it) is structure, not a measured row. The label printed directly
            # above it is that later bill's heading, whatever its wording.
            if cells == header_cells:
                if prev_label:
                    root, sub = prev_label, ""
                prev_label = ""
                continue
            # A later column-header row that is not a verbatim reprint: the
            # next bill re-heads its columns in other case, with a unit suffix
            # (`Rate (AED)`), or in another column order. It states no figure
            # and the header test reads it as column names, so it is structure,
            # not a measured row, and the rows under it are read through its
            # own columns rather than the first header's.
            if chunk_noise.is_label_row(" | ".join(cells)):
                remap = _spreadsheet_header_map(cells, block)
                if remap is not None:
                    colmap = remap
                    desc_idx = colmap.get("description")
                    figure_idxs = [
                        colmap[f] for f in ("quantity", "rate", "total", "unit")
                        if f in colmap
                    ]
                    header_cells = cells
                    continue
            # A row whose every cell is blank or zero (a template's formula
            # rows) measures nothing (RQ-1).
            if chunk_noise.is_empty_row(" | ".join(cells)):
                continue
            desc = cells[desc_idx].strip() if desc_idx is not None and desc_idx < len(cells) else ""
            has_figure = any(
                i < len(cells) and cells[i] != "" for i in figure_idxs
            )
            if not desc and any(
                i < len(cells) and cells[i] != "" for i in total_line_idxs
            ):
                # A row that carries a quantity, rate or amount but no item
                # description is a total line (carried forward, brought
                # forward, to collection): it sums the rows above and scopes
                # nothing below. Taking it as the band would replace the bill
                # heading with its caption and put a running total into
                # every following row's locator.
                continue
            if not desc or not has_figure:
                # A bill/section/subtotal marker (label with no measured item
                # description, or a description-only row). It becomes inherited
                # context for the measured rows that follow.
                label = " | ".join(c for c in cells if c != "")
                if label:
                    root, sub = _spreadsheet_band_step(root, sub, label)
                    prev_label = label
                    band_sheet = sheet_name
                continue
            prev_label = ""
            band = _PATH_SEP.join(p for p in (root, sub) if p)
            parts: list[str] = []
            if sheet_name:
                parts.append(f"Sheet: {sheet_name}")
            parts.append(
                f"Bill: {_spreadsheet_band_for(sheet_name, band, band_sheet)}"
            )
            parts.append(f"Item: {desc}")
            for field, label in (
                ("quantity", "Quantity"),
                ("unit", "Unit"),
                ("rate", "Rate"),
                ("total", "Amount"),
            ):
                idx = colmap.get(field)
                if idx is not None and idx < len(cells) and cells[idx] != "":
                    parts.append(f"{label}: {cells[idx]}")
            # Every other cell the row states keeps its place, labelled with
            # the sheet's own header text. The resolver only names the
            # description and figure columns; an item reference, a bill
            # column or a remark the sheet prints beside them is still part
            # of the row, and dropping it leaves the row unreachable by the
            # reference the document gives it. Columns already printed under
            # a fixed label (Item and the figure fields) are not repeated.
            emitted_idxs = {
                colmap[f]
                for f in ("description", "quantity", "unit", "rate", "total")
                if f in colmap
            }
            for idx in range(len(cells)):
                if idx in emitted_idxs or cells[idx] == "":
                    continue
                head = header_cells[idx].strip() if idx < len(header_cells) else ""
                if head:
                    parts.append(f"{head}: {cells[idx]}")
            chunks.append("; ".join(parts))
    return chunks


# ── Drawing tables → RAG ─────────────────────────────────────────────────────
#
# Same problem the BOQ hook above solves, one document type over. A drawing
# keeps its numbers in its SCHEDULES — bar/bending, door, window, finishes —
# and `_extract_with_meta` only pulls the PDF's raw text layer. Schedule cells
# come through as a flat run of words with the row/column structure gone, so
# "how many 16mm bars are on sheet QZ-100-DWG-0001" could not be answered even
# though the figure was on the page.
#
# `ConstructionContainer._extract_tables_advanced` already recovers the real
# table structure. This turns each recovered table into retrievable chunks,
# exactly as `_boq_chunks_for_document` does for priced line items.

_DRAWING_NAME_RE = re.compile(
    # `DWG` is the drawing token in hyphenated document-code conventions:
    #   AB-CDE-001-0000-XYZ-DWG-TM-200-0000001-A.pdf   <- drawing
    #   AB-CDE-001-0000-XYZ-BOQ-CA-000001-B_...pdf     <- NOT a drawing
    #   AB-CDE-001-0000-XYZ-SPC-IF-000001-B_Spec.pdf   <- NOT a drawing
    # `\b` is WRONG here: underscore is a word character, so `\bdrawing\b`
    # does not match `drawing_qz_0100.pdf` — an underscore-separated name, a
    # shape real corpora use.
    # These lookarounds treat `_`, `-`, `.` and space alike as separators.
    #
    # Bare "sheet" is deliberately NOT a token. It is the loosest of the
    # candidates ("Data Sheet", "Method Statement Sheet") and the whole reason
    # this gate is filename-based is to keep table detection off PDFs that do
    # not need it. Every drawing-naming convention seen in the corpus carries
    # DWG or "drawing", so "sheet" buys nothing and costs breadth.
    r"(?<![A-Za-z0-9])(?:dwgs?|drawings?)(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _looks_like_drawing(filename: str, ext: str) -> bool:
    """Cheap gate before opening a PDF and running table detection.

    Deliberately filename-only, and PDF-only, for the reason `_looks_like_boq`
    gives for its own gate: running table detection over every page of every
    PDF would add real cost to a bulk re-index, and re-encode runs on this
    corpus already sit close to a capacity wall. A drawing that is not named
    like one is missed; that is the accepted trade, and it is recorded in
    docs/KNOWN_INCOMPLETE.md rather than left implicit.
    """
    return ext == ".pdf" and bool(_DRAWING_NAME_RE.search(filename or ""))


def _drawing_table_chunks(tables: list[dict[str, Any]], source: str) -> list[str]:
    """Serialise recovered drawing tables into retrievable chunks.

    One chunk per table, prefixed with the sheet it came from — a project
    holds many sheets and a bar schedule on one is not the bar schedule on
    another, the same disambiguation `_boq_summary_chunks` does with
    ``source_name``.

    The wording carries the synonyms operators actually type ("bar mark",
    "diameter", "quantity", "schedule"), for the same reason the BOQ line-item
    chunks do: a bare grid of numbers loses to generic boilerplate on cosine
    alone.
    """
    _KIND_WORDS = {
        "rebar_schedule": "reinforcement bar schedule / bar bending schedule (BBS) — "
                          "bar mark, diameter, length, shape code, quantity",
        "door_schedule": "door schedule — door reference, type, size, fire rating, quantity",
        "window_schedule": "window schedule — window reference, type, size, quantity",
        "finishes_schedule": "room finishes schedule — floor, wall and ceiling finishes",
        "revision_history": "drawing revision history — revision, date, description",
        "legend": "drawing legend / key — symbols and their meanings",
        "general_notes": "drawing general notes",
        "quantities": "quantities table — item, unit, quantity",
        "unclassified": "table",
    }
    out: list[str] = []
    src = f" [{source}]" if source else ""
    for table in tables:
        rows = table.get("rows") or []
        header = table.get("header") or []
        if not rows and not header:
            continue
        kind = table.get("kind", "unclassified")
        label = _KIND_WORDS.get(kind, _KIND_WORDS["unclassified"])
        lines = []
        if header:
            lines.append(" | ".join(header))
        for row in rows:
            lines.append(" | ".join(row))
        out.append(
            f"DRAWING TABLE{src} — {label}. "
            f"Sheet page {table.get('page')}, {table.get('row_count')} rows.\n"
            + "\n".join(lines)
        )
    return out


#: ``documents.metadata`` key holding what the drawing schedule stage saw.
#: A document-level attribute, never chunk text -- the same rule as
#: ``BOQ_TOTAL_META_KEY``: a stored warning sentence is embedded and indexed
#: like content and cannot be told apart from what the sheet says.
DRAWING_SCHEDULE_META_KEY = "drawing_schedule"


def _drawing_schedule_attribute(
    pages_read: int, pages_with_text: int, tables_read: int,
) -> dict[str, Any]:
    """What the schedule stage observed on one drawing, as counts.

    ``read`` is True only when at least one schedule table became chunks.
    The reason names the observation (no table grid on the pages read, with
    or without a text layer), never a guess at why.
    """
    if tables_read:
        reason = "tables_read"
    elif pages_with_text:
        reason = "no_table_grid_text_layer_present"
    else:
        reason = "no_table_grid_no_text_layer"
    return {
        "read": bool(tables_read),
        "reason": reason,
        "pages_read": int(pages_read),
        "pages_with_text": int(pages_with_text),
        "tables_read": int(tables_read),
    }


def drawing_schedule_status(document: dict[str, Any] | None) -> dict[str, Any] | None:
    """Read the drawing schedule attribute off a document dict, or None.

    None means the document never went through the drawing schedule stage.
    """
    meta = _projects.coerce_document_metadata((document or {}).get("metadata"))
    attr = meta.get(DRAWING_SCHEDULE_META_KEY)
    return dict(attr) if isinstance(attr, dict) else None


def _drawing_chunks_for_document(
    file_path: str,
    filename: str,
    ext: str,
    project_id: str,
    attrs: dict[str, Any] | None = None,
    pages: list[int | None] | None = None,
) -> list[str]:
    """Return schedule + title-block chunks for a drawing, or [] otherwise.

    When ``pages`` is given, it receives the 1-based page each returned chunk
    was read from, one entry per chunk in the same order: the stage reads the
    sheet page by page, so a table chunk's page is known, not inferred.

    When ``attrs`` is given, what the stage saw (pages read, pages with a
    text layer, schedule tables read) is written into it under
    ``DRAWING_SCHEDULE_META_KEY`` for the caller to store on the document
    row. No chunk is ever emitted for "no schedule": that fact is an
    attribute.

    Never raises — a parse failure yields [] so the primary text indexing is
    unaffected, exactly as `_boq_chunks_for_document` behaves.
    """
    if not file_path or not _looks_like_drawing(filename, ext):
        return []
    log = _logging.getLogger(__name__)
    try:
        import fitz  # PyMuPDF

        from app.containers.construction import ConstructionContainer

        container = ConstructionContainer()
        out: list[str] = []
        out_pages: list[int | None] = []
        source = ""
        pages_read = 0
        pages_with_text = 0
        tables_read = 0
        # The extractor already decrypted this file to a temp and deleted it.
        # The stored path is Fernet ciphertext when DATA_ENCRYPTION_KEY is
        # set, so opening it directly is FileDataError ("no objects found")
        # even though the Drive PDF indexed. Re-open the plaintext bytes.
        with file_crypto.open_plaintext(file_path) as readable_path:
            with fitz.open(readable_path) as doc:
                for page_num, page in enumerate(doc):
                    pages_read += 1
                    raw = page.get_text() or ""
                    if raw.strip():
                        pages_with_text += 1
                    if page_num == 0:
                        # The title block is on sheet 1 and names the drawing, so
                        # every chunk below can be attributed to it.
                        title_block = container._extract_title_block({"raw_text": raw})
                        source = title_block.get("drawing_number") or ""
                        if title_block.get("fields_found"):
                            named = ", ".join(
                                f"{k.replace('_', ' ')}: {v}"
                                for k, v in title_block.items()
                                if k != "fields_found" and v
                            )
                            out.append(
                                f"DRAWING TITLE BLOCK — {filename}. "
                                f"Sheet identity: {named}."
                            )
                            out_pages.append(page_num + 1)
                    table_chunks = _drawing_table_chunks(
                        container._extract_tables_advanced(page),
                        source or os.path.splitext(filename or "")[0],
                    )
                    tables_read += len(table_chunks)
                    out.extend(table_chunks)
                    out_pages.extend([page_num + 1] * len(table_chunks))
        # Named like a drawing and opened: what was seen (pages, text layer,
        # schedule tables) is a document attribute. A sheet with no schedule
        # gets no chunk; the counts say what the stage observed.
        if attrs is not None:
            attrs[DRAWING_SCHEDULE_META_KEY] = _drawing_schedule_attribute(
                pages_read, pages_with_text, tables_read,
            )
        if pages is not None:
            pages.extend(out_pages)
        return out
    except Exception as exc:
        log.warning(
            "drawing table wiring skipped for %s: %s", filename, exc, exc_info=True
        )
        return []


_IFC_STEP_TYPES = (
    b"IFCWALLSTANDARDCASE",
    b"IFCWALL",
    b"IFCSLAB",
    b"IFCBEAM",
    b"IFCCOLUMN",
    b"IFCDOOR",
    b"IFCWINDOW",
    b"IFCSTAIR",
    b"IFCROOF",
    b"IFCSPACE",
    b"IFCBUILDINGSTOREY",
)


def _ifc_step_census_chunk(file_path: str, filename: str) -> list[str]:
    """Count IFC types from STEP bytes when the BIM extractor is unavailable."""
    try:
        raw = file_crypto.read_document(file_path)
    except Exception:
        try:
            with open(file_path, "rb") as fh:
                raw = fh.read(2_000_000)
        except Exception:
            return []
    blob = raw[:2_000_000].upper()
    counts: list[str] = []
    for token in _IFC_STEP_TYPES:
        n = blob.count(token)
        if n:
            counts.append(f"{token.decode('ascii')} {n}")
    if not counts:
        return []
    return [
        f"IFC MODEL — {filename}. STEP census: {', '.join(counts)}."
    ]


def _ifc_census(file_path: str, filename: str) -> list[str]:
    """Return a BIM census chunk for an IFC so it is not left 'Not indexed'.

    Leftover live UI: ``sample_office.ifc`` sat at chunk_count=0 because IFC
    was an unsupported extractor type. Clash stays off — leftover L2.
    Never raises.
    """
    if not file_path:
        return []
    log = _logging.getLogger(__name__)
    try:
        from app.blocks.bim_extractor import BIMExtractorBlock

        result = _run_sync(
            BIMExtractorBlock().process(
                {"file_path": file_path},
                {"run_clash_detection": False},
            )
        )
        if isinstance(result, dict) and result.get("status") != "error":
            inner = (
                result.get("result")
                if isinstance(result.get("result"), dict)
                else result
            )
            schema = inner.get("ifc_schema") or inner.get("schema") or "IFC"
            qty = inner.get("quantities") or {}
            counts = []
            for cat, body in qty.items():
                n = body.get("count") if isinstance(body, dict) else body
                if isinstance(n, (int, float)) and n:
                    counts.append(f"{cat} {int(n)}")
            census = ", ".join(counts) if counts else "no counted categories"
            return [
                f"IFC MODEL — {filename}. Schema: {schema}. "
                f"Element census: {census}."
            ]
    except Exception as exc:  # noqa: BLE001
        log.warning("IFC census wiring skipped for %s: %s", filename, exc, exc_info=True)
    return _ifc_step_census_chunk(file_path, filename)


def _mostly_without_text(empty_text_pages: int, pages_read: int) -> bool:
    """True when the share of pages read with no usable text layer reaches
    ``PDF_SCANNED_EMPTY_PAGE_SHARE`` (default one half).

    A scan is mostly image pages. A text-layer reference book with full-page
    figures or maps has a few empty pages among hundreds of text pages; those
    are missing figures, not a missing body. ``pages_read`` 0 (unknown, e.g. an
    older extractor's metadata) keeps the old any-empty-page rule.
    """
    if empty_text_pages <= 0:
        return False
    if pages_read <= 0:
        return True
    return empty_text_pages >= pdf_scanned_empty_page_share() * pages_read


def _record_stage_split(meta: dict[str, Any], text_chunks: int, table_chunks: int) -> None:
    """Record how many chunks the text stage and the table stages produced."""
    meta["text_chunks"] = int(text_chunks)
    meta["table_chunks"] = int(table_chunks)


#: Reasons the text stage did not read the whole document, keyed by the
#: extraction-meta flag that records it. In order: the first that applies wins.
_TEXT_STAGE_SHORTFALLS = (
    ("skipped_too_large", "text_stage_skipped_over_size_ceiling"),
    ("extract_failed", "text_stage_failed"),
    ("extract_partial", "text_stage_partial"),
)


def _text_stage_shortfall(meta: dict[str, Any]) -> str | None:
    """Why the text stage did not read the whole document, or None.

    The table stages run whether or not the text stage did, so chunk_count > 0
    alone cannot tell a read document from one whose body never entered the
    index. A document with a shortfall is never stamped INDEXED.
    """
    for flag, reason in _TEXT_STAGE_SHORTFALLS:
        if meta.get(flag):
            return reason
    return None


def _scanned_pdf_missing_ocr(ext: str, meta: dict[str, Any]) -> bool:
    """True when a PDF had empty body pages and OCR was never invoked.

    A live reindex of a scanned priced BOQ returned status=ok with 6 cover-page chunks
    because the finer chunker recast the text layer (plus a since-removed
    total-guard chunk) as success. Its item codes were never in the extract.

    OCR that ran and returned empty (a genuinely blank digital page) is
    not this failure — ``ocr_attempts > 0`` means the trigger fired.
    """
    if (ext or "").lower() != ".pdf":
        return False
    pages_read = int(meta.get("pages_read") or 0)
    if pages_read and not _mostly_without_text(int(meta.get("empty_text_pages") or 0), pages_read):
        # Most pages carry a text layer: the body is indexed; any image-only
        # pages are figures, whether or not OCR was skipped for size.
        return False
    if int(meta.get("ocr_pages") or 0) > 0:
        return False
    if int(meta.get("ocr_attempts") or 0) > 0:
        return False
    if meta.get("ocr_required"):
        return True
    if meta.get("ocr_skipped_too_large"):
        return True
    if int(meta.get("empty_text_pages") or 0) > 0:
        return True
    return False


def _stamp_index_ledger(
    document_id: str,
    filename: str,
    chunk_count: int,
    *,
    stamp_as_indexed: bool = False,
    extract_failed: bool = False,
    advance_extractor_version: bool = True,
    rag_indexed: int = 0,
    rag_error: str | None = None,
    ocr_degraded: bool = False,
    reason_override: str | None = None,
    ocr_truncated: bool = False,
    pages_in_file: int | None = None,
    pages_ocrd: int | None = None,
    ocr_skip_reason: str | None = None,
    ocr_unusable_pages: int = 0,
    text_stage_shortfall: str | None = None,
) -> None:
    """Write documents.chunk_count / ingest_status / extractor_version.

    ``stamp_as_indexed`` is the doc-reindex / --reingest path: those must
    land INDEXED when any chunks were produced, even if a single window
    would otherwise classify TEXT_SPARSE. First ingest still uses classify.
    Never deletes a row.

    ``advance_extractor_version`` is a caller veto only. The ledger also
    refuses to stamp EXTRACTOR_VERSION unless embed landed
    (``rag_indexed > 0``, no ``rag_error``) **and** either the classified
    status is INDEXED, or status is TEXT_SPARSE and the prior stamp is
    the reopen sentinel (``…/embed-failed``). Plain TEXT_SPARSE that was
    never embed-failed still leaves the prior stamp so
    ``docx_stale_extractor_open`` cannot false-close that class.
    """
    from app.core import ingest_status as ist
    from app.core import projects as projects_mod

    ext = os.path.splitext(filename or "")[1]
    if extract_failed:
        status, reason = ist.EXTRACT_FAILED, None
    elif ocr_truncated:
        # A scan the OCR page cap cut short is NOT indexed, whatever the
        # reindex flag says: the tail pages are missing and the user must be
        # told "partially read, pages 1-N of M", not shown a complete doc.
        status, reason = ist.PARTIAL_OCR, "ocr_truncated"
    elif text_stage_shortfall and chunk_count > 0:
        # The text stage was skipped, failed or stopped early: whatever the
        # table stages produced, the body is not (wholly) in the index. Its
        # chunks stay retrievable; the row never reads INDEXED.
        status, reason = ist.TEXT_SPARSE, text_stage_shortfall
    elif stamp_as_indexed and chunk_count > 0:
        status, reason = ist.INDEXED, None
    else:
        classified = ist.classify(chunk_count=chunk_count, extension=ext)
        status, reason = classified.status, classified.reason
    if reason_override is not None:
        reason = reason_override
    if ocr_degraded:
        reason = ist.with_ocr_degraded(reason)
    existing = projects_mod.get_document(document_id) or {}
    # Bounded retries: an open-status outcome (UNVERIFIED / ZERO_CHUNK /
    # EXTRACT_FAILED) still open after the configured number of attempts on
    # these bytes with this extractor is closed on the ledger. RECOVERABLE
    # qualifiers keep their reason -- they name work a richer source or a
    # new parser can still do -- and are bounded where retries are decided:
    # resume reads the attempt count for every class alike.
    attempts = projects_mod.ingest_attempts(
        existing,
        ist.attempt_key(existing.get("content_sha256") or existing.get("drive_md5")),
    )
    if (
        attempts >= ist.max_attempts()
        and status in ist.OPEN_STATUSES
        and ist.is_open(
            status, reason,
            extension=ext,
            extractor_version=existing.get("extractor_version"),
        )
        and projects_mod.extractor_family_proven()
    ):
        # E-1 canary: the terminal closure is reserved for a family that has
        # recorded at least one success. A fresh family's failures stay open
        # -- the live 8535199-sdt family closed the whole eligible corpus on
        # its first attempt without ever extracting one document.
        reason = ist.exhausted_reason(reason, attempts)
    advance = bool(advance_extractor_version) and ist.should_advance_extractor_version(
        ingest_status=status,
        rag_indexed=rag_indexed,
        rag_error=rag_error,
        prior_extractor_version=existing.get("extractor_version"),
    )
    try:
        kwargs: dict[str, Any] = {
            "chunk_count": chunk_count,
            "ingest_status": status,
            "ingest_status_reason": reason,
            "stamp_extractor_version": advance,
            "pages_in_file": pages_in_file,
            "pages_ocrd": pages_ocrd,
            "ocr_truncated": bool(ocr_truncated),
            "ocr_skip_reason": ocr_skip_reason,
            "ocr_unusable_pages": int(ocr_unusable_pages or 0),
        }
        if advance:
            kwargs["extractor_version"] = ist.EXTRACTOR_VERSION
        projects_mod.stamp_document_index(document_id, **kwargs)
    except Exception:
        logging.getLogger(__name__).warning(
            "stamp_document_index failed for %s", document_id, exc_info=True,
        )


def _produce_chunks(
    file_path: str,
    filename: str,
    ext: str,
    project_id: str,
    chunker: str,
    force_ocr: bool,
) -> tuple[list[str], dict[str, Any]]:
    """Everything that turns ONE file into chunk texts. Writes nothing.

    Text extraction (with its OCR fallback), chunking, and the structured
    stages -- BOQ totals, drawing tables, IFC census -- are all here, because
    each of them parses the same file with the same libraries and any of them
    can be the one that blows up. Returns ``(chunks, meta)``; ``meta`` is the
    extraction metadata (quarantine and ledger decisions read it).
    """
    text, meta = _extract_with_meta(file_path, filename, force_ocr=force_ocr)
    meta = dict(meta or {})
    chunks, pages = _text_chunks_with_pages(text, meta, chunker, filename)
    structured, attrs, structured_pages = _structured_stage(
        file_path, filename, ext, project_id,
    )
    _record_stage_split(meta, len(chunks), len(structured))
    meta["chunk_pages"] = pages + _aligned_pages(structured_pages, len(structured))
    if attrs:
        meta["document_attributes"] = attrs
    return _normalize_cesmm_in_chunks(chunks + structured), meta


def _text_chunks_with_pages(
    text: str, meta: dict[str, Any], chunker: str, filename: str,
) -> tuple[list[str], list[int | None]]:
    """Chunk extracted text; give each chunk the page its text starts on."""
    from app.core import chunk_noise

    page_starts = meta.pop("page_starts", None)
    refused: dict[str, int] = {}
    if os.path.splitext(filename or "")[1].lower() in _SPREADSHEET_EXTS:
        # Row-wise sheet text: an all-blank/zero row or a re-printed header
        # row is structure, not content (RQ-1). Sheets carry no page starts,
        # so editing the text cannot misplace a page.
        text, refused = chunk_noise.clean_table_text(text)
    split_parents: list[int | None] = []
    chunks = chunk_extracted_document(
        text, chunker=chunker, filename=filename, split_parents=split_parents,
    )
    pages = chunk_start_pages(text, page_starts, chunks)
    if page_starts and any(p is not None for p in split_parents):
        # Each piece of a split page or sheet starts with that page's own
        # heading line (RQ-2). Pages are located first, on the bare pieces.
        from app.core.chunk_bounds import attach_page_headings, page_heading_lines

        headings = page_heading_lines(text, page_starts, _title_block_reader())
        chunks, pages = attach_page_headings(chunks, pages, split_parents, headings)
    chunks, pages, dropped = chunk_noise.refuse_chunks(chunks, pages)
    _record_refused(meta, refused, dropped)
    return chunks, pages


def _title_block_reader() -> Any:
    """The label-anchored title-block reader, or None when it cannot load."""
    try:
        from app.containers.construction import ConstructionContainer

        container = ConstructionContainer()
    except Exception as exc:  # noqa: BLE001 - a heading line is optional
        logger.info("title-block reader unavailable for page headings: %s", exc)
        return None
    return lambda page_text: container._extract_title_block({"raw_text": page_text})


def _record_refused(meta: dict[str, Any], *counts: dict[str, int]) -> None:
    """Add per-reason noise refusals to ``meta["noise_refused"]``."""
    total: dict[str, int] = dict(meta.get("noise_refused") or {})
    for part in counts:
        for reason, n in (part or {}).items():
            if n:
                total[reason] = total.get(reason, 0) + n
    if total:
        meta["noise_refused"] = total


def _structured_chunks(
    file_path: str, filename: str, ext: str, project_id: str,
) -> list[str]:
    """The table stages' chunks: BOQ totals, spreadsheet rows, drawing schedules."""
    return _structured_stage(file_path, filename, ext, project_id)[0]


def _aligned_pages(pages: list[int | None], n: int) -> list[int | None]:
    """``pages`` as exactly one entry per chunk; unknown when they disagree.

    A stage that reports a page list of the wrong length gives no usable
    attribution, so every one of its ``n`` chunks gets None, never a shifted page.
    """
    if len(pages) != n:
        return [None] * n
    return list(pages)


def _structured_stage(
    file_path: str, filename: str, ext: str, project_id: str,
) -> tuple[list[str], dict[str, Any], list[int | None]]:
    """The table stages: ``(chunks, document_attributes, chunk_pages)``.

    The attributes are document-level facts (the BOQ verified-total status)
    that belong on ``documents.metadata``, not in the chunk store.
    ``chunk_pages`` holds one entry per chunk: the 1-based page a stage that
    reads page by page took the chunk from, None for stages with no page
    (BOQ totals and spreadsheet rows are sheets and summaries, not pages).
    """
    attrs: dict[str, Any] = {}
    # BOQ → RAG: append the computed total + line items so the package
    # value is answerable from the corpus (the raw text never holds the sum).
    chunks = _boq_chunks_for_document(file_path, filename, ext, project_id, attrs)
    # Spreadsheet → RAG: one chunk per measured row with the sheet name and
    # the bill/section heading inherited into it, so a billed-quantity or
    # unit-rate ask finds the row that states the figure.
    chunks += _spreadsheet_row_chunks(file_path, filename, ext)
    pages: list[int | None] = [None] * len(chunks)
    # Drawing → RAG: mirrors index_project above. A drawing's schedules
    # live in its tables, and the raw text layer loses their structure.
    drawing_pages: list[int | None] = []
    drawing = _drawing_chunks_for_document(
        file_path, filename, ext, project_id, attrs, drawing_pages,
    )
    chunks = chunks + drawing
    pages = pages + _aligned_pages(drawing_pages, len(drawing))
    from app.core import chunk_noise
    from app.core.chunk_bounds import bound_units_with_pages

    # Bound, then refuse noise, with the pages in step: a split piece keeps
    # its chunk's page, and a dropped chunk takes its own page with it and
    # never shifts the pages of the chunks after it.
    chunks, pages = bound_units_with_pages(chunks, pages)
    chunks, pages, _ = chunk_noise.refuse_chunks(chunks, pages)
    return chunks, attrs, pages


def _produce_whole_document_chunks(
    file_path: str,
    filename: str,
    ext: str,
    project_id: str,
    chunker: str,
    force_ocr: bool,
    *,
    max_size_mb: float | None = None,
    ocr_size_gate: bool = True,
) -> tuple[list[str], dict[str, Any]]:
    """``_produce_chunks`` for a whole reference work.

    Extraction runs from THIS process so each page batch gets its own
    memory-capped child (a child cannot fork again, so batching inside the
    per-file child would share one address space across the whole book).
    Chunking happens here; the table stages keep their own isolated child.
    """
    from app.core.extract_isolated import run_isolated

    text, meta = _extract_with_meta(
        file_path, filename, force_ocr=force_ocr, whole_document=True,
        max_size_mb=max_size_mb, ocr_size_gate=ocr_size_gate,
    )
    meta = dict(meta or {})
    chunks, pages = _text_chunks_with_pages(text, meta, chunker, filename)
    del text
    mem_mb, timeout_s = _file_budget()
    (structured, attrs, structured_pages), diag = run_isolated(
        _structured_stage,
        (file_path, filename, ext, project_id),
        fallback=([], {}, []),
        label=f"table stages of {filename}",
        mem_mb=mem_mb,
        timeout_s=timeout_s,
    )
    if diag:
        logger.warning(
            "table stages failed for %s (%s); text chunks kept",
            filename, diag.get("extract_failed_detail"),
        )
    structured = list(structured or [])
    _record_stage_split(meta, len(chunks), len(structured))
    meta["chunk_pages"] = pages + _aligned_pages(
        list(structured_pages or []), len(structured),
    )
    if attrs:
        meta["document_attributes"] = dict(attrs)
    return _normalize_cesmm_in_chunks(chunks + structured), meta


def _file_budget() -> tuple[int, float]:
    """``(mem_mb, timeout_s)`` for one file's isolated chunk production.

    Read at call time from ``DOC_INDEX_FILE_MEM_MB`` / ``DOC_INDEX_FILE_TIMEOUT_S``.
    The memory default is the extraction child's own ceiling
    (``DOC_EXTRACT_MEM_MB``); the timeout default covers a whole file --
    text, OCR and the table stages -- not one extraction pass.
    """
    from app.core import extract_isolated as _iso

    mem = os.getenv("DOC_INDEX_FILE_MEM_MB", "").strip()
    wait = os.getenv("DOC_INDEX_FILE_TIMEOUT_S", "").strip()
    try:
        mem_mb = int(mem) if mem else _iso._MEM_MB  # noqa: SLF001
    except ValueError:
        mem_mb = _iso._MEM_MB  # noqa: SLF001
    try:
        timeout_s = float(wait) if wait else 1800.0
    except ValueError:
        timeout_s = 1800.0
    return mem_mb, timeout_s


def _produce_chunks_isolated(
    file_path: str,
    filename: str,
    ext: str,
    project_id: str,
    chunker: str,
    force_ocr: bool,
    *,
    whole_document: bool = False,
    profile: str = PROFILE_USER_UPLOAD,
) -> tuple[list[str], dict[str, Any]]:
    """``_produce_chunks`` in its own memory-capped, time-limited child.

    Live 2026-10-03: one drawing PDF OOM-killed the whole ingest container
    on every pass. Text extraction was already isolated; the table stages
    ran in the parent. Now a file that exhausts memory, runs past its time,
    or crashes kills only its child: the parent gets ``([], meta)`` with
    ``extract_failed`` set, the ledger records EXTRACT_FAILED, and the next
    file proceeds. Files below the isolation threshold (and platforms
    without fork) run in-process exactly as before.
    """
    from app.core.extract_isolated import run_isolated, worth_isolating

    corpus_build = _checked_profile(profile) == PROFILE_CORPUS_BUILD
    if corpus_build and ext == ".pdf" and _pdf_hits_size_gate(file_path, filename):
        # Building the corpus: a PDF any size gate would touch is read in
        # isolated page batches with no whole-file ceiling and no size-based
        # OCR skip. Memory is bounded per batch, OCR by the page budget.
        return _produce_whole_document_chunks(
            file_path, filename, ext, project_id, chunker, force_ocr,
            max_size_mb=0.0, ocr_size_gate=False,
        )
    if whole_document or (ext == ".pdf" and _pdf_should_batch(file_path)):
        # Whole reference works AND large ordinary PDFs isolate per page batch,
        # not per file. A child cannot fork again, so batching inside the
        # per-file child would share one address space across the whole book.
        # A large text-layer PDF therefore extracts in bounded page batches and
        # has no whole-file skip: size alone must never produce zero chunks.
        max_size_mb = admin_knowledge_pdf_max_mb() if whole_document else 0.0
        return _produce_whole_document_chunks(
            file_path, filename, ext, project_id, chunker, force_ocr,
            max_size_mb=max_size_mb,
        )
    if not worth_isolating(file_path):
        return _produce_chunks(file_path, filename, ext, project_id, chunker, force_ocr)
    mem_mb, timeout_s = _file_budget()
    (chunks, meta), diag = run_isolated(
        _produce_chunks,
        (file_path, filename, ext, project_id, chunker, force_ocr),
        fallback=([], {}),
        label=f"indexing of {filename}",
        mem_mb=mem_mb,
        timeout_s=timeout_s,
    )
    if diag:
        return [], {**(meta or {}), **diag}
    return chunks, meta


def _pages_for(chunks: list[str], meta: dict[str, Any] | None) -> list[int | None] | None:
    """Per-chunk source pages from ``meta``, or None when they do not line up."""
    pages = (meta or {}).get("chunk_pages")
    if not pages or len(pages) != len(chunks) or not any(p for p in pages):
        return None
    return list(pages)


def _ocr_flags_for(chunks: list[str], meta: dict[str, Any] | None) -> list[bool] | None:
    """Per-chunk OCR provenance from ``meta``, or None when pages do not line up.

    A chunk is OCR-derived when its 1-based start page is among the pages the
    PDF extractor OCR'd (``ocr_page_numbers``).
    """
    ocr_pages = set((meta or {}).get("ocr_page_numbers") or [])
    pages = (meta or {}).get("chunk_pages")
    if not ocr_pages or not pages or len(pages) != len(chunks):
        return None
    return [bool(p and p in ocr_pages) for p in pages]


def indexing_record(result: dict[str, Any]) -> dict[str, Any]:
    """The ``metadata.indexing`` summary written for one ``index_document`` result."""
    indexing: dict[str, Any] = {
        "status": result.get("status") or ("error" if result.get("error") else "ok"),
        "error": result.get("error"),
        "chunks": result.get("total_chunks", 0),
        "detail": result.get("extract_error") or result.get("banner") or result.get("rag_error"),
    }
    if "pages_without_text" in result:
        indexing["pages_without_text"] = int(result.get("pages_without_text") or 0)
    return indexing


def _record_pages_without_text(document_id: str, result: dict[str, Any]) -> None:
    """Put a PDF's count of pages with no text layer on its document row.

    Image-only pages inside a text document (figures, maps) are not indexed
    as text; the count on ``metadata.indexing.pages_without_text`` keeps that
    visible in the listing instead of dropping them silently. Writes only
    when the stored count differs.
    """
    if "pages_without_text" not in result:
        return
    count = int(result.get("pages_without_text") or 0)
    try:
        doc = _projects.get_document(document_id) or {}
        meta = _projects.coerce_document_metadata(doc.get("metadata"))
        indexing = dict(meta.get("indexing") or {})
        if indexing.get("pages_without_text") == count:
            return
        if not count and "pages_without_text" not in indexing:
            return
        indexing["pages_without_text"] = count
        _projects.update_document_metadata(document_id, {"indexing": indexing})
    except Exception:
        logger.warning(
            "could not record pages_without_text for %s", document_id, exc_info=True,
        )


def index_document(
    project_id: str,
    document_id: str,
    chunker: str = "default",
    *,
    force_ocr: bool = False,
    stamp_as_indexed: bool = False,
    profile: str = PROFILE_USER_UPLOAD,
) -> dict[str, Any]:
    """Index one document (see ``_index_document``) and record on its row how
    many PDF pages had no text layer.

    ``profile`` is how the document arrived: ``user_upload`` (default) or
    ``corpus_build`` (no whole-file size ceiling, no size-based OCR skip).
    """
    result = _index_document(
        project_id, document_id, chunker,
        force_ocr=force_ocr, stamp_as_indexed=stamp_as_indexed,
        profile=_checked_profile(profile),
    )
    _record_pages_without_text(document_id, result)
    return result


def _prior_retrievable_chunks(doc: dict[str, Any]) -> int:
    """Chunks this row already serves to retrieval, or 0.

    A row in a retrieval-visible status with a positive ``chunk_count``
    holds a working index. Stamping a no-chunk status deletes those chunks
    in the same transaction (``projects.stamp_document_index``), so a
    re-extraction that produces nothing must not stamp one over them: the
    swap happens only on success (``upsert_chunks`` replaces in one
    transaction), a failed attempt leaves the previous chunks in place.
    """
    from app.core.ingest_status import NO_CHUNK_STATUSES

    if doc.get("ingest_status") in NO_CHUNK_STATUSES:
        return 0
    count = doc.get("chunk_count")
    return count if isinstance(count, int) and count > 0 else 0


def _kept_prior_result(
    result: dict[str, Any], doc: dict[str, Any], prior: int,
) -> dict[str, Any]:
    """``result`` of a failed re-extraction, marked as having kept ``prior``."""
    _logging.getLogger(__name__).error(
        "REINDEX_KEPT_PRIOR doc=%s file=%s error=%s prior_chunks=%d -- "
        "re-extraction produced no usable chunks; previous index kept",
        result.get("document_id"), result.get("filename"),
        result.get("error"), prior,
    )
    kept = dict(result)
    kept["chunks_kept"] = True
    kept["prior_chunk_count"] = prior
    kept["prior_ingest_status"] = doc.get("ingest_status")
    return kept


def _index_document(
    project_id: str,
    document_id: str,
    chunker: str = "default",
    *,
    force_ocr: bool = False,
    stamp_as_indexed: bool = False,
    profile: str = PROFILE_USER_UPLOAD,
) -> dict[str, Any]:
    """Incrementally index a single document into the project's index.

    Loads the existing index (or starts an empty one), extracts + chunks the
    given document, replaces any existing entry for that document_id, and
    writes back.

    Returns a summary dict with ``indexed`` count (always 1 on success).

    ``chunker`` selects the chunking strategy:

    * ``"default"`` — 500-word windows (legacy, what every doc uses today).
    * ``"finer"``   — char-level windows with overlap (FOLLOW-UP #91 fix
      for the the client BOQ symptom: coarse word-windows produced 8 chunks
      averaging 2800 chars each, so single line items were buried inside
      a wall of unrelated text).

    ``force_ocr`` (admin reindex) OCRs empty-text pages even when a leftover
    size gate would skip them, and uses the 400-page force budget so a
    370-page scanned BOQ can land item codes.
    """
    doc = _projects.get_document(document_id)
    if doc is None:
        return {"project_id": project_id, "indexed": 0, "error": "document not found"}

    # An owner-excluded document is never indexed again, whichever entry
    # point (Drive worker, doc-reindex-once, project rebuild) asked.
    from app.core.ingest_status import is_excluded as _is_excluded

    if _is_excluded(doc):
        return {
            "status": "skipped",
            "excluded": True,
            "project_id": project_id,
            "document_id": document_id,
            "filename": doc.get("original_name", ""),
            "indexed": 0,
            "total_chunks": 0,
        }

    # A chat session's file is pinned to that session and never enters the
    # project's search, whichever entry point (upload, replace-bytes, Drive,
    # worker, reindex) asked. Nothing is written: the row keeps the policy
    # status its upload stamped.
    if _projects.is_session_document(doc.get("metadata")):
        return {
            "status": "skipped",
            "session_only": True,
            "project_id": project_id,
            "document_id": document_id,
            "filename": doc.get("original_name", ""),
            "indexed": 0,
            "total_chunks": 0,
        }

    filename = doc.get("original_name", "")
    ext = _ext_of(filename)
    fingerprint = f"{doc.get('uploaded_at', '')}:{doc.get('size', 0)}"
    prior_chunks = _prior_retrievable_chunks(doc)

    # Confirmed-gone bytes are not an extraction failure. Do not stamp
    # EXTRACT_FAILED (that status deletes chunks) and do not burn a retry:
    # the file will not reappear until someone uploads it again.
    from app.core import byte_store as _byte_store

    byte_inspection = _projects.document_byte_inspection(doc)
    if byte_inspection.state == _byte_store.MISSING:
        return {
            "status": "error",
            "error": _byte_store.BYTES_MISSING,
            "terminal": True,
            "banner": _byte_store.MISSING_LABEL,
            "project_id": project_id,
            "document_id": document_id,
            "filename": filename,
            "indexed": 0,
            "skipped_unsupported": 0,
            "total_chunks": int(doc.get("chunk_count") or 0),
            "chunks_kept": True,
        }

    # Bounded retries: count this attempt on the ledger row BEFORE the work,
    # so an attempt that kills the process still counts (see ingest_status).
    from app.core import ingest_status as _ist

    _projects.record_ingest_attempt(
        document_id,
        _ist.attempt_key(doc.get("content_sha256") or doc.get("drive_md5")),
    )

    # Slow work (text extraction, OCR, chunking) runs OUTSIDE the lock so it
    # does not serialise all indexing — only the load-modify-write below does.
    entry: dict[str, Any] | None = None
    skipped_entry: dict[str, Any] | None = None
    chunks: list[str] = []
    if ext not in _SUPPORTED_EXTS:
        skipped_entry = {
            "document_id": document_id,
            "filename": filename,
            "reason": _unsupported_skip_reason(ext),
            "fingerprint": fingerprint,
        }
    else:
        file_path = doc.get("file_path") or ""
        chunks, meta = _produce_chunks_isolated(
            file_path, filename, ext, project_id,
            _chunker_for_document(filename, chunker), force_ocr,
            whole_document=is_whole_document(doc),
            profile=profile,
        )
        quarantined = _quarantine_index_result(
            project_id, document_id, filename, meta,
        )
        if quarantined is not None:
            return quarantined
        _record_document_attributes(document_id, meta.get("document_attributes"))
        if _scanned_pdf_missing_ocr(ext, meta):
            # Cover-page text still produces chunks.
            # That must not look like a successful body index.
            import logging as _logging
            _logging.getLogger(__name__).error(
                "OCR_REQUIRED project=%s doc=%s file=%s empty_text_pages=%s "
                "ocr_pages=%s ocr_skipped=%s — scanned PDF indexed without "
                "body OCR; item codes will not be searchable",
                project_id, document_id, filename,
                meta.get("empty_text_pages", 0),
                meta.get("ocr_pages", 0),
                bool(meta.get("ocr_skipped_too_large")),
            )
            ocr_result = {
                "status": "error",
                "error": "OCR_REQUIRED",
                "banner": (
                    "ERROR: scanned PDF produced cover-page chunks without "
                    "OCR — body item codes are missing. Reindex with "
                    "force_ocr=true (POST /v1/admin/debug/doc-reindex)."
                ),
                "project_id": project_id,
                "document_id": document_id,
                "filename": filename,
                "indexed": 0,
                "skipped_unsupported": 0,
                "total_chunks": len(chunks),
                "ocr_pages": int(meta.get("ocr_pages") or 0),
                "ocr_attempts": int(meta.get("ocr_attempts") or 0),
                "empty_text_pages": int(meta.get("empty_text_pages") or 0),
                "pages_without_text": int(meta.get("empty_text_pages") or 0),
                "ocr_skipped_too_large": bool(meta.get("ocr_skipped_too_large")),
            }
            if prior_chunks:
                return _kept_prior_result(ocr_result, doc, prior_chunks)
            _stamp_index_ledger(
                document_id, filename, 0,
                stamp_as_indexed=False,
                ocr_degraded=True,
                pages_in_file=meta.get("pages_in_file"),
                pages_ocrd=meta.get("pages_ocrd"),
                ocr_truncated=bool(meta.get("ocr_truncated")),
                ocr_skip_reason=meta.get("ocr_skip_reason"),
                ocr_unusable_pages=int(meta.get("ocr_unusable_pages") or 0),
            )
            return ocr_result
        if not chunks:
            # A supported file that produced zero chunks is a SILENT indexing
            # failure: the document "exists" but can never be retrieved. Three
            # whole projects sat in that state for weeks before the 2026-06
            # audit noticed. WARNING (not error) because empty-but-valid files
            # exist; the marker makes the condition grep-able in the platform logs.
            extract_error = None
            if meta.get("extract_failed"):
                detail = meta.get("extract_failed_detail") or ""
                extract_error = f"{meta['extract_failed']}: {detail}".rstrip(": ")
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "ZERO_CHUNK project=%s doc=%s file=%s ext=%s — supported type "
                "extracted no chunks (empty file, failed OCR, or extractor bug)%s",
                project_id, document_id, filename, ext,
                f" extract_error={extract_error}" if extract_error else "",
            )
            result = {
                "status": "error",
                "error": "ZERO_CHUNK",
                "banner": (
                    "ERROR: document produced 0 chunks — check extractor/OCR."
                ),
                "project_id": project_id,
                "document_id": document_id,
                "filename": filename,
                "indexed": 0,
                "skipped_unsupported": 0,
                "total_chunks": 0,
            }
            if extract_error:
                result["extract_error"] = extract_error
            if prior_chunks:
                return _kept_prior_result(result, doc, prior_chunks)
            _stamp_index_ledger(
                document_id, filename, 0,
                stamp_as_indexed=stamp_as_indexed,
                extract_failed=bool(extract_error),
                ocr_degraded=bool(meta.get("ocr_skipped_too_large")),
                pages_in_file=meta.get("pages_in_file"),
                pages_ocrd=meta.get("pages_ocrd"),
                ocr_truncated=bool(meta.get("ocr_truncated")),
                ocr_skip_reason=meta.get("ocr_skip_reason"),
                ocr_unusable_pages=int(meta.get("ocr_unusable_pages") or 0),
            )
            return result
        entry = {
            "document_id": document_id,
            "filename": filename,
            "fingerprint": fingerprint,
            "chunk_count": len(chunks),
        }
        if meta.get("ocr_low_quality"):
            entry["ocr_low_quality"] = True

        # ── RAG hook (PR 2) — best-effort embedding into the vector store.
        # Lazy import + try/except keep doc_index importable even when
        # sentence-transformers isn't installed. Idempotent via
        # upsert_chunks: re-indexing the same doc replaces its chunks.
        rag_indexed = 0
        rag_error: str | None = None
        try:
            from app.core.rag import retriever as _rag
            if not _rag.available():
                rag_error = "embedding stack unavailable"
            elif chunks:
                rag_indexed = _rag.index_chunks(
                    project_id, document_id, chunks,
                    pages=_pages_for(chunks, meta),
                    ocr_flags=_ocr_flags_for(chunks, meta),
                ) or 0
                entry["rag_indexed"] = rag_indexed
                if rag_indexed < len(chunks):
                    # ANY shortfall — zero or partial — leaves the document less
                    # than fully searchable. A partial embed (k of N, no
                    # exception) used to record rag_indexed with no error, so a
                    # rich doc whose vector-store count came back at 1 looked
                    # identical to genuinely-thin text and could false-close.
                    # "no rag_error" must mean "every extracted chunk embedded",
                    # or should_advance_extractor_version cannot trust a thin
                    # classification as settled. Zero stays a subset of this.
                    rag_error = f"embedded {rag_indexed} of {len(chunks)} chunks"
        except Exception as exc:  # noqa: BLE001
            # Never let a RAG failure abort the primary doc-index path
            rag_error = f"{type(exc).__name__}: {exc}"
            import logging as _logging
            import traceback as _traceback
            _logging.getLogger(__name__).warning(
                "RAG indexing traceback for %s:\n%s", document_id, _traceback.format_exc()
            )

        if rag_error:
            # RAG_INDEX_FAILED is the grep-able marker, and this is an ERROR,
            # not a warning. A document that extracts text but never reaches the
            # vector store is stored, registered and listed in the sidebar while
            # being permanently unsearchable — the exact silent state the
            # ZERO_CHUNK marker above exists to prevent, reached by a different
            # route. It was logged as a warning and dropped, so a failed
            # embedder download (e.g. a 403 from the model host) presented to
            # the user as a successful upload that simply never had answers in
            # it. Recorded on the entry as well so the condition is queryable
            # after the fact, not only findable in log scrollback.
            import logging as _logging
            entry["rag_error"] = rag_error
            _logging.getLogger(__name__).error(
                "RAG_INDEX_FAILED project=%s doc=%s file=%s chunks=%d — %s; "
                "document is stored but NOT semantically searchable",
                project_id, document_id, filename, len(chunks), rag_error,
            )

    # One row for this document, under the per-project write lock -- a
    # concurrent index_document call for the same project (another
    # BackgroundTask, or another worker process) cannot interleave and drop
    # this entry, and the project's other entries are never read or rewritten.
    if entry is not None:
        _upsert_index_entry(project_id, document_id, _KIND_DOCUMENT, entry)
    else:
        _upsert_index_entry(project_id, document_id, _KIND_SKIPPED, skipped_entry or {})

    if entry is None:
        _stamp_index_ledger(
            document_id, filename, 0, stamp_as_indexed=stamp_as_indexed,
        )
        skipped = {
            "status": "ok",
            "project_id": project_id,
            "indexed": 0,
            "skipped_unsupported": 1,
            "total_chunks": 0,
        }
        if skipped_entry and skipped_entry.get("reason") == "skipped_recoverable":
            # Visible to the Drive ingest tally so this is not booked as
            # zero_chunk. The ledger row stays UNSUPPORTED_TYPE / recoverable
            # and therefore open for a later retry. No DWG parse happens here.
            skipped["skip_reason"] = "skipped_recoverable"
        return skipped
    # Embed miss never advances. Thin TEXT_SPARSE advances only when the
    # prior stamp is the reopen sentinel (terminal-close). The ledger
    # helper enforces that even if this caller veto is too loose.
    embed_landed = (not rag_error) and rag_indexed > 0
    _stamp_index_ledger(
        document_id, filename, len(chunks),
        stamp_as_indexed=stamp_as_indexed,
        advance_extractor_version=embed_landed,
        rag_indexed=rag_indexed,
        rag_error=rag_error,
        ocr_degraded=bool(meta.get("ocr_skipped_too_large")),
        ocr_truncated=bool(meta.get("ocr_truncated")),
        pages_in_file=meta.get("pages_in_file"),
        pages_ocrd=meta.get("pages_ocrd"),
        ocr_skip_reason=meta.get("ocr_skip_reason"),
        ocr_unusable_pages=int(meta.get("ocr_unusable_pages") or 0),
        text_stage_shortfall=_text_stage_shortfall(meta),
    )
    result = {
        "status": "ok",
        "project_id": project_id,
        "indexed": 1,
        "skipped_unsupported": 0,
        "total_chunks": len(chunks),
        # The chunk texts go to the CALLER (worker tallies, tests, admin
        # tooling); the stored index entry carries only their count.
        "chunks": chunks,
        "rag_indexed": rag_indexed,
        "ocr_pages": int(meta.get("ocr_pages") or 0),
        "ocr_attempts": int(meta.get("ocr_attempts") or 0),
        "empty_text_pages": int(meta.get("empty_text_pages") or 0),
        "pages_in_file": meta.get("pages_in_file"),
        "pages_ocrd": meta.get("pages_ocrd"),
        "ocr_truncated": bool(meta.get("ocr_truncated")),
        "ocr_skip_reason": meta.get("ocr_skip_reason"),
        "ocr_unusable_pages": int(meta.get("ocr_unusable_pages") or 0),
        "pages_read": meta.get("pages_read"),
        "text_chunks": meta.get("text_chunks"),
        "table_chunks": meta.get("table_chunks"),
        "text_stage_shortfall": _text_stage_shortfall(meta),
        "ingest_profile": profile,
    }
    if ext == ".pdf":
        result["pages_without_text"] = int(meta.get("empty_text_pages") or 0)
    if rag_error:
        # Surfaced to the CALLER, not just the log. The upload path reports
        # indexing status back to the user; without this it reported success
        # for a document that cannot be retrieved.
        result["rag_error"] = rag_error
    return result


def invalidate_project(project_id: str) -> None:
    """Delete the stored index for ``project_id`` (next access rebuilds it)."""
    with _INDEX_LOCK:
        _ensure_db()
        with SessionLocal() as session:
            session.execute(
                delete(DocIndex).where(DocIndex.project_id == project_id)
            )
            session.commit()


def _is_master_corpus_alias(project_id: str) -> bool:
    """True when ``project_id`` is the VIRTUAL master-corpus alias (backed by a
    different source project). Such an id must never become a real Project row —
    the alias is injected into listings on the fly."""
    from app.core.projects import (
        MASTER_CORPUS_PROJECT_ID,
        MASTER_CORPUS_SOURCE_PROJECT_ID,
    )
    return (
        project_id == MASTER_CORPUS_PROJECT_ID
        and MASTER_CORPUS_PROJECT_ID != MASTER_CORPUS_SOURCE_PROJECT_ID
    )


def purge_project_index(project_id: str) -> None:
    """Remove ALL index traces of a project so a delete sticks across restarts.

    ``delete_project`` only removes the Project row (+ cascaded docs). The
    DocIndex row and the legacy on-disk sources (``data/doc_index/<pid>.json``
    and the legacy sqlite db) survive — and ``init_db`` re-imports them on the
    next restart, where ``_ensure_project_row`` resurrects the deleted project.
    Purging those sources is what makes a delete permanent.
    """
    log = _logging.getLogger(__name__)
    with _INDEX_LOCK:
        _ensure_db()
        with SessionLocal() as session:
            session.execute(
                delete(DocIndexEntry).where(DocIndexEntry.project_id == project_id)
            )
            session.execute(
                delete(DocIndex).where(DocIndex.project_id == project_id)
            )
            session.commit()
    # Legacy per-project JSON file.
    try:
        path = legacy_index_file(project_id)
        if os.path.isfile(path):
            os.remove(path)
    except OSError as exc:
        log.warning("purge_project_index: legacy json remove failed for %s: %s", project_id, exc)
    # Legacy dedicated sqlite db row.
    try:
        db = _legacy_db_path()
        if os.path.isfile(db):
            with sqlite3.connect(db, timeout=30.0) as leg:
                leg.execute("DELETE FROM doc_index WHERE project_id = ?", (project_id,))
                leg.commit()
    except sqlite3.Error as exc:
        log.warning("purge_project_index: legacy db purge failed for %s: %s", project_id, exc)


def _purge_spurious_master_corpus_row() -> None:
    """Remove a real Project row that carries the virtual master-corpus alias id.

    The master corpus is injected into listings from its backing source project;
    a real row with the alias id is always a stale ``_ensure_project_row``
    artifact that duplicates the alias in the UI. Self-healing: runs on startup.
    """
    from app.core.projects import (
        MASTER_CORPUS_PROJECT_ID,
        MASTER_CORPUS_SOURCE_PROJECT_ID,
    )
    if MASTER_CORPUS_PROJECT_ID == MASTER_CORPUS_SOURCE_PROJECT_ID:
        return  # aliasing disabled — the id IS a real project
    with SessionLocal() as session:
        row = session.get(Project, MASTER_CORPUS_PROJECT_ID)
        if row is not None:
            session.delete(row)
            session.commit()
    # Delete the matching DocIndex row directly; do NOT call purge_project_index
    # because that calls _ensure_db() and can recurse back into init_db while
    # tables are still being created. A spurious alias row never has legacy files.
    with SessionLocal() as session:
        session.execute(
            delete(DocIndexEntry).where(
                DocIndexEntry.project_id == MASTER_CORPUS_PROJECT_ID
            )
        )
        session.execute(
            delete(DocIndex).where(DocIndex.project_id == MASTER_CORPUS_PROJECT_ID)
        )
        session.commit()


# ── search ────────────────────────────────────────────────────────────────────

# How much of a document a single search may show. Both are read at call time
# so they can be tuned without a code change, and both have a kill-switch
# value that restores the earlier behaviour exactly (1 chunk, 50 words).
_SEARCH_CHUNKS_PER_DOC_DEFAULT = 3
_SEARCH_SNIPPET_WORDS_DEFAULT = 120


def _positive_int_env(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.debug("%s is not an integer: %r — using %d", name, raw, default)
        return default
    return value if value > 0 else default


def _search_chunks_per_doc() -> int:
    return _positive_int_env("SEARCH_CHUNKS_PER_DOC", _SEARCH_CHUNKS_PER_DOC_DEFAULT)


def _search_snippet_words() -> int:
    return _positive_int_env("SEARCH_SNIPPET_WORDS", _SEARCH_SNIPPET_WORDS_DEFAULT)


def _term(word: str) -> str:
    """A word reduced to its letters and digits, lower-cased, for matching."""
    return "".join(ch for ch in word.lower() if ch.isalnum())


def _matching_window_start(words: list[str], query: str, width: int) -> int:
    """Start of the ``width``-word window of ``words`` that best matches ``query``.

    A window scores the query terms it contains, each weighted by how rare it
    is in this chunk (1 / its count in the chunk), so a term the chunk repeats
    on every line weighs little and the passage that holds the asked-for words
    together wins. No word list: the weighting comes from the chunk itself.
    Ties go to the earlier window; a chunk with no query term starts at 0, which
    is the head cut this replaces.
    """
    terms = {t for t in (_term(w) for w in (query or "").split()) if t}
    normed = [_term(w) for w in words]
    hits = [t if t in terms else "" for t in normed]
    total: dict[str, int] = {}
    for t in hits:
        if t:
            total[t] = total.get(t, 0) + 1
    if not total:
        return 0
    in_window: dict[str, int] = {}

    def _add(t: str, step: int) -> None:
        if t:
            in_window[t] = in_window.get(t, 0) + step
            if not in_window[t]:
                del in_window[t]

    for t in hits[:width]:
        _add(t, 1)
    best_start = 0
    best = sum(1.0 / total[t] for t in in_window)
    for start in range(1, len(words) - width + 1):
        _add(hits[start - 1], -1)
        _add(hits[start + width - 1], 1)
        score = sum(1.0 / total[t] for t in in_window)
        if score > best + 1e-12:
            best, best_start = score, start
    # Centre the window on the matched words it holds. The earliest window
    # that reaches them ends right after them, and the value a passage is
    # asked for usually FOLLOWS the words that name it.
    matched = [i for i in range(best_start, best_start + width) if hits[i]]
    lo, hi = matched[0], matched[-1]
    start = lo - (width - (hi - lo + 1)) // 2
    return max(0, min(start, len(words) - width))


def _sentence_close(words: list[str], end: int, more: int) -> int:
    """Where a passage cut at ``end`` closes, at most ``more`` words on: the
    end of the text when that is as near, else the end of the sentence it
    stands in, else ``end`` itself. A clause cut before its last words says
    something else: "within 14 days ..." without the "or within 28 days" that
    follows it. A full stop after a short word ("No.") closes nothing."""
    if len(words) - end <= more:
        return len(words)
    for i in range(end, end + more + 1):
        word = words[i - 1].rstrip(")\"'\u201d\u2019")
        if word[-1:] in (".", "?", "!") and len(_term(word)) > 3:
            return i
    return end


class Passage(str):
    """A passage that closes the sentence it ends in. ``cut`` is the same
    passage without the closing words, for a reader short of room."""

    cut: str

    def __new__(cls, whole: str, cut: str) -> "Passage":
        self = super().__new__(cls, whole)
        self.cut = cut
        return self


def _matching_passage(text: str, query: str, width: int) -> Passage:
    """The ``width`` words of ``text`` that best match ``query``, and up to a
    third as many again to close the sentence they end in (``cut``: without
    those).

    A chunk no longer than ``width`` comes back unchanged. A longer one is cut
    around the query's matching terms, never from the start by position: the
    indexer writes chunks of a few hundred words and the asked-for sentence is
    usually past the first ``width`` of them. An ellipsis marks each cut end.
    """
    words = (text or "").split()
    if len(words) <= width:
        return Passage(" ".join(words), " ".join(words))
    start = _matching_window_start(words, query, width)
    whole, cut = (
        ("... " if start else "") + " ".join(words[start:end]) + (" ..." if end < len(words) else "")
        for end in (_sentence_close(words, start + width, width // 3), start + width)
    )
    return Passage(whole, cut)


def _join_chunk_texts(kept: list[Any], query: str = "") -> Passage:
    """The kept chunks as one snippet body, each bounded to its passage that
    matches ``query``, in score order."""
    width = _search_snippet_words()
    parts = []
    for chunk in kept:
        passage = _matching_passage(chunk.text or "", query, width)
        if passage:
            parts.append(passage)
    return Passage(" ... ".join(parts), " ... ".join(p.cut for p in parts))


def _passage_starts(kept: list[Any]) -> list[int]:
    """The character each kept chunk starts at in its document's text, as
    ``fetch_document`` counts it (the chunks in order, two characters between
    them). Empty when the chunks do not say which piece they are, or the
    store cannot be read."""
    from app.core.rag.vector_store import get_store

    out: list[int] = []
    for c in kept:
        project, index = getattr(c, "project_id", None), getattr(c, "chunk_index", None)
        if project is None or index is None:
            return []
        try:
            before = get_store().chars_before_chunk(project, c.doc_id, index)
        except Exception:
            logger.debug("where a passage starts could not be read for %s", c.doc_id, exc_info=True)
            before = None
        if before is None:
            return []
        out.append(before)
    return out


def _row_document_fields(doc_id: str, kept: list[Any]) -> dict[str, Any]:
    """What a result row says about where its passages sit: the pages of the
    kept chunks (in passage order, unknown pages left out), or, for a
    document whose text carries no page numbers, the characters they start at
    (``starts``: ``fetch_document`` reads from there); and the stored
    document type and role. A field the store does not hold is left out."""
    out: dict[str, Any] = {}
    pages: list[int] = []
    for c in kept:
        page = getattr(c, "page", None)
        if page and page not in pages:
            pages.append(page)
    if pages:
        out["pages"] = pages
    elif starts := _passage_starts(kept):
        out["starts"] = starts
    try:
        doc = _projects.get_document(doc_id) or {}
    except Exception:
        logger.debug("document fields lookup failed for %s", doc_id, exc_info=True)
        doc = {}
    for key in ("doc_type", "doc_role"):
        value = (doc.get(key) or "").strip() if isinstance(doc.get(key), str) else ""
        if value:
            out[key] = value
    return out


def _hit_origin(layer: str | None, searched_corpus: str) -> str:
    """The corpus one search hit came from: ``"own"``, ``"general_knowledge"``
    or ``"master_corpus"``.

    A layer the retriever set to something other than ``"own"`` (a merged
    library chunk, a disclosed master-corpus fallback) is kept as it is.
    ``"own"`` (or no layer) means "the project that was searched", which is
    ``searched_corpus``: the user's own documents for a user project, the
    general-knowledge library when the searched project is a library.
    """
    layer = str(layer or "own")
    return searched_corpus if layer == "own" else layer


async def search_project_documents(
    project_id: str,
    query: str,
    top_k: int = 5,
    *,
    trace_path: str | None = None,
    turn: Any = None,
    conversation_id: str | None = None,
    document_id: str | None = None,
    subject_passes: bool = True,
    doc_type: str | None = None,
) -> list[dict[str, Any]]:
    """Search indexed documents for ``query``, returning up to ``top_k`` results.

    ``document_id`` set: the search is kept to that one document's passages;
    ``doc_type`` set: to the documents of that one type
    (see :func:`_search_project_documents_traced`).

    Retrieval is synchronous work -- query embedding, BM25 + vector over
    Postgres, optional cross-encoder rerank. Run inline in this coroutine it
    froze the single worker's event loop for the whole search: live
    21 Sep 2026 a search stalled /livez 4-6 s during chat turns, and one past
    5 s made the platform restart the instance (health check timed out). It runs in
    a thread, like the chat pre-retrieval already does.

    ``trace_path`` set (the agent tool passes ``"tool"``): one
    ``rag_retrieval_trace`` line is written for this call, results or none,
    naming the chunks handed and the rows the per-document collapse dropped.
    Ids, scores and ranks only; never chunk text, a file name or the query.

    ``turn`` (a ``handed_set.SearchTurn``) set: chunks already handed to the
    model this turn are not handed again, and the chunks this call hands are
    added to the turn's handed set.

    ``subject_passes=False`` (the agent tool): the search ranks by the words
    and the meaning of the query alone; nothing recognises its subject
    (``retriever.retrieve_with_filter``).
    """
    from app.core.rag import retrieval_worker

    exclude = frozenset(turn.handed) if turn is not None else frozenset()

    # Without a document_id the inner call is made exactly as before: the
    # argument is appended only when one is given, so the whole-project search
    # (and any stand-in for these functions) is called with its old arguments.
    scope = () if document_id is None else (document_id,)
    if not subject_passes:
        scope = (document_id, False)
    if doc_type:
        scope = (document_id, subject_passes, doc_type)
    if retrieval_worker.enabled():
        # Retrieval's CPU work runs in the worker process (its own GIL).
        from app.core.privileges import caller_role

        results, trace = await retrieval_worker.call(
            retrieval_worker.search_documents_job, project_id, query, top_k, caller_role(),
            exclude, *scope,
        )
    else:
        from app.core.offload import to_thread_in

        results, trace = await to_thread_in(
            "retrieval", _search_project_documents_traced, project_id, query, top_k, exclude,
            *scope,
        )
    if turn is not None:
        turn.record_search(
            [c.get("chunk_id") for c in trace.get("chunks") or []],
            sum(1 for c in trace.get("not_handed") or [] if c.get("dropped") == "already_handed"),
        )
    if trace_path:
        # Emitted here, in the request's own process, so the line carries the
        # request id even when the search itself ran in the retrieval worker.
        from app.core.rag.inject import emit_search_trace

        emit_search_trace(
            path=trace_path, project_id=project_id, requested_top_k=top_k, trace=trace,
            conversation_id=conversation_id,
        )
    return results


def _search_project_documents_sync(
    project_id: str,
    query: str,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Search indexed documents for ``query``, returning up to ``top_k`` results.

    The result rows of ``_search_project_documents_traced``; see there.
    """
    return _search_project_documents_traced(project_id, query, top_k)[0]


def _empty_search_trace() -> dict[str, Any]:
    return {"retrieved_k": 0, "chunks": [], "not_handed": []}


def _search_leg_record(project_id: str) -> dict[str, Any]:
    """This search's own fused-candidate record and lexical-leg states, read
    from the turn memo right after its retrieval (the retriever writes both
    there per retrieval, so the turn's earlier pre-injection record is
    already overwritten). Outside a turn memo nothing is kept: ``fused`` is
    None and ``lexical`` empty. Ids and ranks only; reading changes nothing.

    Read inside a guard: a failure here gives a trace without the two
    fields (the line then states no fusion) and never touches the search's
    results. The trace fails open; the search never does. No database read:
    both come from the in-process turn memo."""
    try:
        from app.core.rag.retriever import retrievable_project_ids
        from app.core.rag.vector_store import _MISS, _memo_get, fused_candidates_record

        lexical: dict[str, str] = {}
        for pid in retrievable_project_ids(project_id):
            state = _memo_get(("lexical_leg", pid))
            if state is not _MISS:
                lexical[pid] = state
        return {"fused": fused_candidates_record(project_id), "lexical": lexical}
    except Exception:  # noqa: BLE001 - instrumentation must not break a search
        logger.debug("search leg record unreadable; trace written without it",
                     exc_info=True)
        return {}


def _search_trace(chunks: list[Any], kept_by_doc: dict[str, list[Any]],
                  ranked_doc_ids: list[str],
                  skipped: list[Any] = ()) -> dict[str, Any]:
    """Which retrieved chunks the result rows carry, and which the collapse
    dropped and why. ``rank`` is the retriever's order; ``result_rank`` is the
    row a handed chunk rides in. ``skipped`` are the retrieved chunks left out
    because the turn had already handed them (``dropped="already_handed"``).
    Identity only (see ``trace_chunk_ids``)."""
    skipped_ids = {id(c) for c in skipped}
    from app.core.rag.inject import trace_chunk_ids

    row_of = {doc_id: i + 1 for i, doc_id in enumerate(ranked_doc_ids)}
    handed_ids = {
        id(c) for doc_id in ranked_doc_ids for c in kept_by_doc.get(doc_id, [])
    }
    handed: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for rank, c in enumerate(chunks, start=1):
        entry = trace_chunk_ids(rank, c)
        if id(c) in skipped_ids:
            entry["dropped"] = "already_handed"
            dropped.append(entry)
            continue
        if id(c) in handed_ids:
            entry["result_rank"] = row_of[c.doc_id]
            handed.append(entry)
        else:
            entry["dropped"] = (
                "beyond_top_k" if c.doc_id not in row_of else "per_doc_cap"
            )
            dropped.append(entry)
    handed.sort(key=lambda e: (e["result_rank"], e["rank"]))
    return {"retrieved_k": len(chunks), "chunks": handed, "not_handed": dropped}


def _passages_of_document(
    project_id: str, document_id: str, query: str, k: int,
) -> list[Any]:
    """The passages of one document that best match ``query``, ranked by the
    store among that document's own passages only (``bm25_search`` with
    ``doc_ids``), whatever the rest of the project holds. The document is
    looked for where a retrieval for this project may read: its own documents
    and its company's Master Corpus (``document_ref.locate``), else the
    general-knowledge libraries. The store applies its own visibility."""
    from app.core import document_ref
    from app.core.rag.retriever import retrievable_project_ids
    from app.core.rag.vector_store import get_store

    doc, owner, layer = document_ref.locate(project_id, document_id)
    places = [(owner, layer)] if doc is not None else [
        (pid, "general_knowledge") for pid in retrievable_project_ids(project_id) if pid != project_id
    ]
    for pid, where in places:
        found = get_store().bm25_search(pid, query, k, doc_ids=[document_id])
        if found:
            for c in found:
                c.layer = where
            return found
    return []


#: Most times one place's documents are ranked for one search by type.
_TYPE_ROUNDS = 5


def _passages_of_type(
    placed: list[tuple[str, str, list[str]]], query: str, k: int, documents: int,
    handed: frozenset[str] | set[str] = frozenset(),
) -> list[Any]:
    """The passages that best match ``query`` among the documents ``placed``
    names (``document_ref.of_type``), ranked by the store among those
    documents only (``bm25_search`` with ``doc_ids``), whatever else the
    project holds: up to ``k`` of each place, each labelled with its layer.

    A long document can fill all ``k``. While a place has given fewer than
    ``documents`` documents with a passage not already ``handed``, and may
    hold more, the others are ranked again without those documents."""
    from app.core.rag.vector_store import get_store

    out: list[Any] = []
    for owner, layer, ids in placed:
        given: set[str] = set()
        fresh: set[str] = set()
        for _round in range(_TYPE_ROUNDS):
            found = get_store().bm25_search(owner, query, k, doc_ids=[i for i in ids if i not in fresh])
            for c in found:
                if str(c.chunk_id) in given:
                    continue
                given.add(str(c.chunk_id))
                c.layer = layer
                out.append(c)
                if str(c.chunk_id) not in handed:
                    fresh.add(str(c.doc_id))
            if len(found) < k or len(fresh) >= min(documents, len(ids)):
                break
    return out


def _with_the_library_placed(ranked: list[str], passages: list[Any]) -> list[str]:
    """The document ids ``ranked``, each of the Master Corpus moved up to
    where its words place it: after as many of the project's own as match at
    least as well, by the best of their ``passages`` in the store's own
    ranking, and among the Master Corpus's by the same measure. The project's
    own keep their order, and the first of all stays first.

    The store scores all projects on one scale (its word weights are the
    whole table's), and a stronger match is further from zero on both
    databases: SQLite's score is negative, PostgreSQL's positive. A document
    the store's ranking did not give cannot be compared, so it counts as
    matching at least as well."""
    strength: dict[str, float] = {}
    library: set[str] = set()
    for c in passages:
        doc_id = str(c.doc_id)
        strength[doc_id] = max(strength.get(doc_id, 0.0), abs(float(c.score or 0.0)))
        if c.layer != "own":
            library.add(doc_id)

    def measure(doc_id: str) -> float:
        return strength.get(doc_id, float("inf"))

    own = [d for d in ranked if d not in library]
    # (how many of the project's own stand before it, a library one first, the stronger first)
    places: dict[str, tuple[int, int, float]] = {}
    for i, doc_id in enumerate(ranked[1:], start=1):
        before = sum(1 for d in ranked[:i] if d not in library)
        if doc_id in library:
            ahead = sum(1 for d in own if measure(d) >= measure(doc_id))
            places[doc_id] = (min(before, max(ahead, int(ranked[0] not in library))), 0, -measure(doc_id))
        else:
            places[doc_id] = (before, 1, 0.0)
    return ranked[:1] + sorted(ranked[1:], key=lambda d: places[d])


def _search_project_documents_traced(
    project_id: str,
    query: str,
    top_k: int = 5,
    exclude_chunk_ids: frozenset[str] | set[str] = frozenset(),
    document_id: str | None = None,
    subject_passes: bool = True,
    doc_type: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Search indexed documents for ``query``: ``(result rows, trace)``.

    ``document_id`` set: the ranking is kept to that one document's passages
    and up to ``top_k`` of them are returned, each its own row with its page —
    the per-document collapse is skipped. Visibility is unchanged: only the
    chunks the retriever already returned for this project and its merged
    corpora are considered, so a document the caller could not reach is not
    reached now. ``None``: unchanged, one row per document.

    ``doc_type`` set (and no ``document_id``): one row per document as usual,
    kept to the documents the register types so, in the project's own
    documents and its company's Master Corpus (``document_ref.of_type``).
    What the project's ranking gave of them comes first, by score; then the
    store's own ranking among those documents, in its order. A document of
    the Master Corpus stands where its words place it among all of them
    (:func:`_with_the_library_placed`).

    ``exclude_chunk_ids``: chunks already handed to the model this turn. They
    are left out of the rows (the trace names them ``already_handed``) and the
    retrieval reaches that many candidates deeper so the rows can still fill.

    Each result is a dict: ``{document_id, filename, snippet, score}``.

    PR #94: routes through the production hybrid retriever
    (``app.core.rag.retriever.retrieve_with_filter`` — BM25 + vector RRF
    over the ``chunks`` Postgres table) so the agent's tool sees the
    SAME chunks the RAG injection layer sees. Pre-PR-94 this used a
    separate TF-IDF-over-JSON-blobs path that did not query the migrated
    master-corpus source, causing tool results to be empty while the
    injected RAG context contained the right answer (PR #93 migration
    surfaced the gap).

    Best chunk per document is kept (so a ``top_k=5`` request returns up
    to 5 distinct files, not 5 chunks from one file). Filenames are
    resolved via ``_doc_name_for_id`` (the same helper the retriever
    itself uses).
    """
    if not query or not query.strip():
        return [], _empty_search_trace()

    # Hybrid retriever lives in app.core.rag.retriever; local import to
    # keep app.core.doc_index importable when the RAG stack isn't fully
    # wired (tests, minimal install).
    from app.core.rag import reranker as _reranker
    from app.core.rag.retriever import (
        _doc_name_for_id,
        _general_knowledge_project_ids,
        retrieve_with_filter,
    )

    # Over-fetch chunks so we can still return ``top_k`` DISTINCT documents
    # after the "best chunk per document" collapse below. 4x is enough
    # for typical corpora where each doc has 2-10 chunks.
    #
    # RERANK_ENABLED (default false): collect the hybrid top-50 and let the
    # retriever's cross-encoder pick the best k. Flag off leaves over_fetch
    # unchanged so this path stays byte-identical to today's search.
    over_fetch = max(top_k * 4, 20)
    if document_id:
        # A document-scoped search ranks one document's passages; over-fetch
        # deeper so that document's own passages fill the pool before it is
        # filtered to that document below, rather than being crowded out by
        # the rest of the project.
        over_fetch = max(over_fetch, top_k * 20, 60)
    if _reranker.enabled():
        over_fetch = max(over_fetch, _reranker.candidate_depth(top_k))
    over_fetch += len(exclude_chunk_ids)

    passes = {} if subject_passes else {"subject_passes": False}

    def _query() -> list[Any]:
        try:
            chunks, _noise = retrieve_with_filter(query, project_id, k=over_fetch, **passes)
            return chunks
        except Exception:
            logger.warning(
                "swallowed %s in search_project_documents() — continuing",
                "Exception", exc_info=True,
            )
            return []

    # A search by type keeps, of the project's ranking, the passages of that
    # type's documents, then adds the store's ranking among those documents:
    # the project's ranking orders every document together, so the many of
    # one type can leave none of another in it.
    typed = bool(doc_type) and not document_id
    held: set[str] = set()
    by_words: list[Any] = []

    def _scoped(pool: list[Any]) -> list[Any]:
        nonlocal held, by_words
        if not typed:
            return pool
        from app.core import document_ref

        placed, _types = document_ref.of_type(project_id, doc_type)
        of_type = {d for _owner, _layer, ids in placed for d in ids}
        held = {str(getattr(c, "chunk_id", "")) for c in pool}
        kept = [c for c in pool if str(getattr(c, "doc_id", "")) in of_type]
        try:
            found = _passages_of_type(placed, query, over_fetch, top_k, exclude_chunk_ids)
            by_words = [c for c in found if str(c.chunk_id) not in exclude_chunk_ids]
            kept += [c for c in found if str(c.chunk_id) not in held]
        except Exception:
            logger.warning("search by document type: the store's own ranking failed",
                           exc_info=True)
        return kept

    def _rank(c: Any) -> tuple[bool, float]:
        # The two rankings score on different scales, so they are never
        # sorted together: the store's own passages tie here, and a stable
        # sort leaves them after the others, in the order the store gave.
        if typed and str(getattr(c, "chunk_id", "")) not in held:
            return False, 0.0
        return True, float(getattr(c, "score", 0.0) or 0.0)

    pool = _query()
    chunks = _scoped(pool)
    if document_id:
        # The project's ranking may hold few or none of this document's
        # passages (it ranks every document together), so an empty reply said
        # "not in this document" of words the document prints. The document's
        # own best passages follow the ones the project's ranking gave.
        held = {str(getattr(c, "chunk_id", "")) for c in chunks}
        try:
            chunks = list(chunks) + [
                c for c in _passages_of_document(
                    project_id, str(document_id), query, top_k + len(exclude_chunk_ids))
                if str(c.chunk_id) not in held
            ]
        except Exception:
            logger.warning("search inside one document: the store's own ranking failed",
                           exc_info=True)

    # Lazy bootstrap: pre-PR-94 callers relied on the legacy code path
    # to build the project index on first search. Preserve that contract
    # for newly-uploaded projects (or anything pre-RAG-migration) by
    # iterating documents through ``index_document`` once. That call (and
    # not ``index_project``) is the one that fires ``_rag.index_chunks``,
    # which populates the ``chunks`` table the hybrid retriever queries.
    # Only the project's OWN rows say it is indexed: the company's Master
    # Corpus layer answers every project, an unindexed one too.
    # Read before the scope of a search by type: own rows of other types say
    # the project is indexed.
    own = [c for c in [*pool, *chunks] if (getattr(c, "layer", None) or "own") == "own"]
    if not own and _load_index(project_id) is None:
        try:
            for doc in _projects.list_documents(project_id, all_sessions=True):
                try:
                    index_document(project_id, doc["id"])
                except Exception:
                    # Best-effort per-doc indexing; one failure shouldn't
                    # abort the bootstrap for the rest of the project.
                    continue
        except Exception:
            logger.warning(
                "swallowed %s in search_project_documents() — continuing",
                "Exception", exc_info=True,
            )
        chunks = _scoped(_query())
    if not chunks:
        return [], _empty_search_trace()
    legs = _search_leg_record(project_id)
    retrieved = chunks
    skipped = [c for c in chunks if str(getattr(c, "chunk_id", "")) in exclude_chunk_ids]
    if skipped:
        chunks = [c for c in chunks if str(getattr(c, "chunk_id", "")) not in exclude_chunk_ids]

    if document_id:
        # Item (b): rank ONE document's passages. The retriever already
        # enforced visibility, so filtering its pool to this document keeps
        # the same tenancy. No per-document collapse: each passage is its own
        # row, best score first, up to top_k, with its page when the store
        # holds one.
        did = str(document_id)
        searched = (
            "general_knowledge" if project_id in set(_general_knowledge_project_ids()) else "own"
        )
        picked = sorted(
            (c for c in chunks if str(getattr(c, "doc_id", "")) == did),
            key=lambda c: str(getattr(c, "chunk_id", "")) in held and float(getattr(c, "score", 0.0) or 0.0),
            reverse=True,
        )[:top_k]
        rows: list[dict[str, Any]] = []
        for c in picked:
            row = {
                "document_id": did,
                "filename": _doc_name_for_id(did),
                "snippet": _join_chunk_texts([c], query),
                "score": round(float(getattr(c, "score", 0.0) or 0.0), 4),
                "origin": _hit_origin(getattr(c, "layer", None), searched),
                "ocr": bool(getattr(c, "ocr", False)),
            }
            page = getattr(c, "page", None)
            if page:
                row["page"] = page
            elif start := _passage_starts([c]):
                row["start"] = start[0]
            rows.append(row)
        trace = _search_trace(retrieved, {did: picked}, [did], skipped)
        trace.update(legs)
        return rows, trace

    # Keep the best FEW chunks per document, not just one. A live foundation
    # backfill compaction ask was 1/6: five runs said "I don't have that" about a clause the sixth quoted
    # in full, because the specification is nine PDFs of hundreds of chunks
    # each and this collapse let each file contribute exactly one. The
    # retriever already fetched ``over_fetch`` candidates and fifteen of the
    # twenty were being discarded here, so keeping more costs no extra
    # retrieval work -- over_fetch is deliberately left alone.
    #
    # Result rows are still one per document, still ranked by that document's
    # best chunk: the diversity this collapse was written for is unchanged.
    per_doc = _search_chunks_per_doc()
    # The retriever names a chunk "own" when it belongs to the project it was
    # asked to search. When that project is itself a configured
    # general-knowledge library (the general-knowledge search tool searches
    # each library as the project), "own" would tell every reader of
    # ``origin`` that a library passage is the user's own document. The
    # corpus a hit came from is decided here, by the searched project's id
    # against the configured library set -- not by which project was active.
    searched_corpus = (
        "general_knowledge" if project_id in set(_general_knowledge_project_ids()) else "own"
    )
    grouped: dict[str, list[Any]] = {}
    for c in chunks:
        grouped.setdefault(c.doc_id, []).append(c)

    best: dict[str, dict[str, Any]] = {}
    kept_by_doc: dict[str, list[Any]] = {}
    for doc_id, doc_chunks in grouped.items():
        doc_chunks.sort(key=_rank, reverse=True)
        kept = doc_chunks[:per_doc]
        kept_by_doc[doc_id] = kept
        best[doc_id] = {
            "document_id": doc_id,
            "filename": _doc_name_for_id(doc_id),
            "chunk": _join_chunk_texts(kept, query),
            "score": float(kept[0].score or 0.0),
            # OCR provenance (item 7): true when any kept chunk was OCR-derived.
            "ocr": any(bool(getattr(c, "ocr", False)) for c in kept),
            # Where this hit actually came from: "own" | "general_knowledge"
            # | "master_corpus". `Chunk.layer` is withheld from the LLM path
            # by design (the chat runtime reads it to phrase its own
            # disclosure). This is a DIRECT API consumer, not model context
            # — and without it a caller cannot tell an own-document hit from
            # a STEP 0b Master-Corpus fallback hit. Verified live
            # 2026-08-02: a project owning ZERO documents returned five
            # Master-Corpus documents here with nothing marking them.
            "origin": _hit_origin(getattr(kept[0], "layer", None), searched_corpus),
        }

    ranked = sorted(
        best.values(), key=lambda x: _rank(kept_by_doc[x["document_id"]][0]), reverse=True,
    )
    if by_words:
        order = _with_the_library_placed([x["document_id"] for x in ranked], by_words)
        ranked = [best[doc_id] for doc_id in order]
    ranked = ranked[:top_k]

    # Pull the OCR-low-quality flag from the JSON index (if present). The
    # hybrid retriever's Chunk doesn't carry it; tests + UI need it for
    # the "low-confidence OCR" badge on citations.
    legacy_index = _load_index(project_id)
    ocr_flag_by_doc: dict[str, bool] = {}
    if legacy_index is not None:
        for entry in legacy_index.get("documents", []):
            if entry.get("ocr_low_quality"):
                ocr_flag_by_doc[entry["document_id"]] = True

    results: list[dict[str, Any]] = []
    for item in ranked:
        # Already bounded per kept chunk by _join_chunk_texts. Re-cutting to
        # 50 words here is what truncated a clause out of the one chunk that
        # did survive the collapse (live foundation backfill ask).
        snippet = item["chunk"]
        result_row = {
            "document_id": item["document_id"],
            "filename": item["filename"],
            "snippet": snippet,
            "score": round(item["score"], 4),
            # Which corpus this hit came from. This row is rebuilt from
            # scratch rather than passed through, so anything added to the
            # `best` dict above must ALSO be copied here or it never reaches
            # the caller — that is exactly how the first attempt at this
            # field shipped as a silent no-op.
            "origin": item.get("origin", "own"),
            "ocr": bool(item.get("ocr", False)),
        }
        if ocr_flag_by_doc.get(item["document_id"]):
            result_row["ocr_low_quality"] = True
        result_row.update(_row_document_fields(
            item["document_id"], kept_by_doc.get(item["document_id"], []),
        ))
        results.append(result_row)
    trace = _search_trace(
        retrieved, kept_by_doc, [item["document_id"] for item in ranked], skipped,
    )
    trace.update(legs)
    return results, trace


# ── eager (background) indexing ───────────────────────────────────────────────

def maybe_eager_index(project_id: str, document_id: str) -> dict[str, Any] | None:
    """Index a single document if eager indexing is enabled (default: on).

    Checks INDEX_ON_UPLOAD env var at call time — "1", "true", or "yes"
    (case-insensitive) enables; anything else disables. Intended to be
    scheduled via FastAPI BackgroundTasks so it runs after the response
    is sent without blocking the upload.

    BackgroundTasks discard the return value, so indexing status is also
    persisted onto the document row (``metadata.indexing``) for listing.
    """
    if os.getenv("INDEX_ON_UPLOAD", "true").strip().lower() not in ("1", "true", "yes"):
        return None
    result = index_document(project_id, document_id)
    try:
        _projects.update_document_metadata(
            document_id, {"indexing": indexing_record(result)},
        )
    except Exception:
        logger.warning(
            "failed to persist indexing status for %s/%s",
            project_id, document_id, exc_info=True,
        )
    return result
