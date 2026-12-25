"""A page picture or a letter that could not be read is named, never taken for an empty one.

A blank page and a page the reader failed on used to be the same empty text, and so
were an empty letter and one that would not open. Every file here is made by the test.
"""
from __future__ import annotations

import subprocess
import sys
import types

import fitz
import pytest

from app.core import doc_index, text_extractors


def _pdf(path, pages):
    """A PDF with one page per item: its words, or None for a page with no text."""
    doc = fitz.open()
    for words in pages:
        page = doc.new_page()
        if words:
            page.insert_text((72, 72), words)
    doc.save(str(path))
    doc.close()
    return str(path)


def _reader_fails(monkeypatch, message):
    def image_to_string(*_a, **_k):
        raise RuntimeError(message)
    monkeypatch.setitem(sys.modules, "pytesseract", types.SimpleNamespace(image_to_string=image_to_string))


WORDS = "The retaining wall is cast in three lifts and each lift is cured for seven days before the next one."


@pytest.mark.parametrize("pages, failed", [([WORDS, None], [2]), ([None, WORDS, None], [1, 3])])
def test_the_pages_that_could_not_be_read_are_numbered(tmp_path, monkeypatch, pages, failed):
    _reader_fails(monkeypatch, "language data missing")
    text, meta = doc_index._extract_pdf(_pdf(tmp_path / "s.pdf", pages), "s.pdf")
    assert "retaining wall" in text
    assert meta["ocr_failed_pages"] == failed and meta["ocr_unusable_pages"] == len(failed)
    assert "language data missing" in meta["ocr_failed_reason"]
    assert "extract_failed" not in meta  # the pages that were read stay


@pytest.mark.parametrize("count", [1, 3])
def test_a_scan_no_page_of_which_could_be_read_has_failed_and_is_not_empty(tmp_path, monkeypatch, count):
    _reader_fails(monkeypatch, "engine stopped")
    text, meta = doc_index._extract_pdf(_pdf(tmp_path / "s.pdf", [None] * count), "s.pdf")
    assert text == "" and meta["extract_failed"] == "PageReadingFailed"
    assert f"{count} page(s)" in meta["extract_failed_detail"] and "engine stopped" in meta["extract_failed_detail"]


@pytest.mark.parametrize("pages", [[None], [WORDS, None]])
def test_a_page_that_was_read_and_is_blank_is_no_failure(tmp_path, monkeypatch, pages):
    monkeypatch.setitem(sys.modules, "pytesseract", types.SimpleNamespace(image_to_string=lambda *a, **k: ""))
    _text, meta = doc_index._extract_pdf(_pdf(tmp_path / "s.pdf", pages), "s.pdf")
    assert not {"extract_failed", "ocr_failed_pages"} & set(meta) and meta["ocr_unusable_pages"] == 0


@pytest.mark.parametrize("batch", [1, 2])
def test_a_scan_read_in_parts_keeps_the_page_numbers_of_the_file(tmp_path, monkeypatch, batch):
    from app.core import extract_isolated

    _reader_fails(monkeypatch, "engine stopped")
    monkeypatch.setattr(doc_index, "pdf_ocr_batch_pages", lambda: batch)
    monkeypatch.setattr(extract_isolated, "run_isolated", lambda fn, args, fallback, label: (fn(*args), None))
    text, meta = doc_index._extract_pdf_batched(
        _pdf(tmp_path / "s.pdf", [None, WORDS, None, None]), "s.pdf", force_ocr=True)
    assert "retaining wall" in text and meta["ocr_failed_pages"] == [1, 3, 4]


@pytest.mark.parametrize("name, content, why", [
    ("a.msg", b"Dear sir, please find attached.", "NotAnOutlookMessage"),
    ("b.msg", bytes.fromhex("d0cf11e0a1b11ae1") + b"\0" * 700, None)])
def test_a_letter_that_will_not_open_has_failed(tmp_path, name, content, why):
    path = tmp_path / name
    path.write_bytes(content)
    text, meta = text_extractors.extractor_for(".msg").read(str(path), name, False)
    assert text == "" and meta["extract_failed"] and meta["extract_failed_detail"]
    assert why is None or meta["extract_failed"] == why


@pytest.mark.parametrize("code, said, failed", [(1, "is not a Word document", True), (0, "", False)])
def test_an_old_word_file_no_converter_read_has_failed_and_an_empty_one_has_not(tmp_path, monkeypatch, code, said, failed):
    import shutil

    path = tmp_path / "old.doc"
    path.write_bytes(b"not much")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name == "antiword" else None)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="", stderr=said, returncode=code))
    for name in ("textract", "win32com", "win32com.client"):
        monkeypatch.setitem(sys.modules, name, None)
    text, meta = text_extractors.extractor_for(".doc").read(str(path), "old.doc", False)
    assert text == "" and bool(meta.get("extract_failed")) is failed
    assert said in meta.get("extract_failed_detail", "")


@pytest.mark.parametrize("message", ["engine stopped", "language data missing"])
def test_the_reason_travels_with_the_empty_page(monkeypatch, message):
    _reader_fails(monkeypatch, message)
    doc = fitz.open()
    page = doc.new_page()
    got = doc_index._ocr_pdf_page(page)
    assert got == "" and isinstance(got, doc_index.UnreadPage) and message in got.reason


@pytest.mark.parametrize("message, pages", [("engine stopped", 1), ("language data missing", 2)])
def test_a_drawing_page_that_could_not_be_read_is_given_to_the_reader_of_the_result(tmp_path, monkeypatch, message, pages):
    import asyncio

    from app.agents.base.project_files import _READING_FACTS
    from app.blocks.drawing_qto import DrawingQTOBlock

    path = _pdf(tmp_path / "d.pdf", [None] * pages)
    monkeypatch.setitem(sys.modules, "pytesseract", types.SimpleNamespace(image_to_string=lambda *a, **k: ""))
    assert "pages_not_read" not in asyncio.run(DrawingQTOBlock().process({"file_path": path}, {}))
    _reader_fails(monkeypatch, message)
    out = asyncio.run(DrawingQTOBlock().process({"file_path": path}, {}))
    assert out["rooms_count"] == 0 and out["pages_not_read"] == list(range(1, pages + 1))
    assert "pages_not_read" in _READING_FACTS


@pytest.mark.parametrize("words, fails", [("BEAM SCHEDULE", False), ("", True)])
def test_the_picture_made_to_read_a_page_is_deleted(tmp_path, monkeypatch, words, fails):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    if fails:
        _reader_fails(monkeypatch, "engine stopped")
    else:
        monkeypatch.setitem(sys.modules, "pytesseract", types.SimpleNamespace(image_to_string=lambda *a, **k: words))
    assert doc_index._ocr_pdf_page(fitz.open().new_page()) == words
    assert list(tmp_path.iterdir()) == []


class _Letter:
    """An Outlook file's streams: the wide ones, or the old narrow ones."""

    def __init__(self, streams):
        self.streams, self.closed = streams, False

    def exists(self, name):
        return name in self.streams

    def openstream(self, name):
        return types.SimpleNamespace(read=lambda: self.streams[name])

    def close(self):
        self.closed = True


@pytest.mark.parametrize("streams, text", [
    ({"__substg1.0_0E04001F": "Pour 12".encode("utf-16-le"), "__substg1.0_0C1A001F": "Site office".encode("utf-16-le"),
      "__substg1.0_1000001F": "Raft poured.".encode("utf-16-le")}, "From: Site office\n\nSubject: Pour 12\n\nRaft poured."),
    ({"__substg1.0_1000001E": b"Cubes tested."}, "Cubes tested."), ({}, "")])
def test_a_letter_that_opens_is_read_and_an_empty_one_is_empty(tmp_path, monkeypatch, streams, text):
    letter = _Letter(streams)
    monkeypatch.setitem(sys.modules, "olefile", types.SimpleNamespace(isOleFile=lambda p: True, OleFileIO=lambda p: letter))
    path = tmp_path / "a.msg"
    path.write_bytes(b"x")
    assert doc_index._extract_msg_with_meta(str(path)) == (text, {}) and letter.closed
    assert text_extractors._outlook_msg(str(path), "a.msg", False) == (text, {})


@pytest.mark.parametrize("name, detail", [("OSError", "locked"), ("NotAnOutlookMessage", "x" * 500)])
def test_a_letter_not_read_is_named_with_its_reason(name, detail):
    assert doc_index._letter_failed(name, detail) == ("", {"extract_failed": name, "extract_failed_detail": detail[:300]})


@pytest.mark.parametrize("content", [b"not a letter", b""])
def test_a_file_that_is_no_letter_is_said_to_be_none(tmp_path, content):
    path = tmp_path / "a.msg"
    path.write_bytes(content)
    text, meta = doc_index._extract_msg_with_meta(str(path))
    assert text == "" and meta["extract_failed"] == "NotAnOutlookMessage"


@pytest.mark.parametrize("read", [("Clause 4", {}), ("", {"extract_failed": "NoConverterReadTheFile"})])
def test_the_old_word_reader_gives_the_text_and_what_failed(monkeypatch, read):
    monkeypatch.setattr(doc_index, "_extract_doc_with_meta", lambda path: read)
    assert text_extractors._word_97("a.doc", "a.doc", False) == read
