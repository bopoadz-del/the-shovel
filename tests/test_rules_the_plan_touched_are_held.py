"""Rules inside functions the 25 Dec plan touched, each held by a test of its
own: a filename lifts a chunk only when it shares the question's words; a
question with too few distinctive words lifts nothing; a question that asks
for a letter or a signatory looks for letters first; a search with no words
reads no index and a search with no project is refused; a sheet that holds
nothing switched on sends nothing; a catalogue file that cannot be read is
never passed over. Two inputs per rule."""
from __future__ import annotations

import copy

import pytest

from app.agents.driver import catalogue_files as cf
from app.agents.driver import kernel_packs as kp
from app.agents.driver import sheets
from app.core.rag import retriever


def _chunk(i, doc):
    return retriever.Chunk(chunk_id=f"c{i}", project_id="p-held", doc_id=doc, chunk_index=0,
                           text=f"text {i}", score=0.5)


# -- filename_match_bonus: no shared word, no lift -------------------------------------

@pytest.mark.parametrize("name, terms, shared", [
    ("Letter to Contractor 12.pdf", ["kestrel", "depot"], ["contractor", "letter"]),
    ("Letter - Site Access.pdf", ["harbour", "northgate"], ["site", "access"])])
def test_a_letter_that_shares_no_word_with_the_question_gets_no_lift(name, terms, shared):
    assert retriever.filename_looks_like_letter(name)
    assert retriever.filename_match_bonus(name, terms, letter_query=True) == 0.0
    assert retriever.filename_match_bonus(name, [], letter_query=True) == 0.0
    assert retriever.filename_match_bonus(name, shared, letter_query=True) > 0.0


# -- _apply_filename_overlap_boost: one distinctive word lifts nothing -----------------

@pytest.mark.parametrize("question, name", [
    ("Who signed?", "Letter - Signed Copy.pdf"),
    ("Who is the signatory?", "Letter - Signatory Page.pdf")])
def test_a_question_with_one_distinctive_word_lifts_no_filename(question, name):
    terms = retriever.distinctive_query_terms(question)
    assert len(terms) < retriever._FILENAME_RESCUE_MIN_TERMS
    # the name alone would be lifted: only the count of words holds it back
    assert retriever.filename_match_bonus(
        name, terms, letter_query=retriever.query_asks_for_letter_or_signatory(question)) > 0.0
    chunk = _chunk(1, "d1")
    scored = [(0.5, chunk)]
    retriever._apply_filename_overlap_boost(question, scored, {"d1": name})
    assert scored == [(0.5, chunk)] and chunk.score == 0.5


@pytest.mark.parametrize("question, name", [
    ("Who signed the letter from Northgate Depot?", "Letter - Northgate Depot.pdf"),
    ("Who signed the Harbour letter?", "Letter - Harbour Works.pdf")])
def test_a_question_with_enough_words_lifts_the_file_it_names(question, name):
    chunk = _chunk(2, "d2")
    scored = [(0.5, chunk)]
    retriever._apply_filename_overlap_boost(question, scored, {"d2": name})
    assert scored[0][0] > 0.5 and chunk.score == round(scored[0][0], 6)


# -- _pool_docs_named_by_query: a letter question looks for letters first --------------

class _Store:
    def __init__(self):
        self.asked = []

    def chunks_for_docs(self, pid, doc_ids):
        self.asked.append((pid, list(doc_ids)))
        return [_chunk(n, d) for n, d in enumerate(doc_ids, start=10)]


@pytest.mark.parametrize("question", ["Who signed the letter?", "Who signed the Harbour letter?"])
def test_a_letter_question_asks_for_letters_by_two_words(monkeypatch, question):
    import app.core.projects as projects

    calls = []

    def matching(pid, terms, *, min_terms=2, require_letter=False, **_kw):
        calls.append((pid, list(terms), min_terms, require_letter))
        return [{"id": "doc-letter", "original_name": "Letter - Harbour Works.pdf"}]

    monkeypatch.setattr(projects, "documents_matching_filename_terms", matching)
    assert retriever.query_asks_for_letter_or_signatory(question)
    store, fused = _Store(), {}
    names = retriever._pool_docs_named_by_query(question, "p-held", fused, store, extra_pids=[])
    terms = retriever.distinctive_query_terms(question)
    assert calls == [("p-held", terms, retriever._FILENAME_RESCUE_MIN_TERMS, True)]
    assert names == {"doc-letter": "Letter - Harbour Works.pdf"}
    assert store.asked == [("p-held", ["doc-letter"])] and list(fused) == ["c10"]


@pytest.mark.parametrize("question", ["Which Kestrel report?", "What is the Northgate drawing?"])
def test_a_short_question_that_asks_for_no_letter_pulls_no_file(monkeypatch, question):
    import app.core.projects as projects

    calls = []
    monkeypatch.setattr(projects, "documents_matching_filename_terms",
                        lambda *a, **k: calls.append((a, k)) or [])
    assert not retriever.query_asks_for_letter_or_signatory(question)
    assert len(retriever.distinctive_query_terms(question)) < retriever._FILENAME_RESCUE_OPEN_MIN_TERMS
    fused = {}
    assert retriever._pool_docs_named_by_query(question, "p-held", fused, _Store(), extra_pids=[]) == {}
    assert calls == [] and fused == {}


# -- _lexical_only_retrieve: no words, no read; no project, refused --------------------

@pytest.mark.parametrize("question", ["", "   \n\t "])
def test_a_search_with_no_words_reads_no_index(monkeypatch, question):
    opened = []
    monkeypatch.setattr(retriever, "get_lexical_store", lambda *a, **k: opened.append(1) or (_ for _ in ()).throw(
        RuntimeError("the index must not be opened for a search with no words")))
    assert retriever._lexical_only_retrieve(question, "p-held", 5) == ([], 0)
    assert opened == []


@pytest.mark.parametrize("project", ["", None])
def test_a_search_with_no_project_is_refused(monkeypatch, project):
    def no_store(*a, **k):
        raise RuntimeError("no index here")

    monkeypatch.setattr(retriever, "get_lexical_store", no_store)
    with pytest.raises(ValueError, match="project_id is required"):
        retriever._lexical_only_retrieve("retention percentage", project, 5)
    # with a project the same failing index degrades to nothing, never raises
    assert retriever._lexical_only_retrieve("retention percentage", "p-held", 5) == ([], 0)


# -- sheet_block: a sheet with nothing switched on sends nothing -----------------------

def _switched(pack, entries, keep):
    out = copy.deepcopy(pack)
    kp.stamp(out, entries)
    for part, line in kp._lines(out):
        line["approved"] = bool(keep(part, line))
    for entry in out.get("craft") or []:
        entry["approved"] = False
    return out


def _sheets_with_a_sheet_skill():
    layout, packs = sheets.load(), kp.load()
    cut = layout["every_turn_up_to_stage"]
    return [s["id"] for s in layout["sheets"]
            if any((line.get("stage") or 0) > cut for k in s["kernels"] for line in packs[k].get("skills") or [])]


@pytest.mark.parametrize("which", [0, -1])
def test_a_sheet_with_nothing_switched_on_sends_nothing(which):
    layout, packs, entries = sheets.load(), kp.load(), kp._entries()
    ids = _sheets_with_a_sheet_skill()
    assert len(ids) >= 2
    sheet = sheets.by_id(ids[which], layout)
    cut = layout["every_turn_up_to_stage"]

    def copies(keep):
        return {k: _switched(packs[k], entries, keep) for k in sheet["kernels"]}

    assert kp.sheet_block(sheet, copies(lambda part, line: False), entries) == ""
    # formula lines open on lookup: switched on, they still send nothing here
    assert kp.sheet_block(sheet, copies(lambda part, line: part == "formulas"), entries) == ""
    block = kp.sheet_block(sheet, copies(lambda part, line: part == "skills" and (line.get("stage") or 0) > cut),
                           entries)
    assert block.startswith(f"Teaching sheet {sheet['id']} ({sheet['title']})")
    assert any(f"\n{k}\n" in block for k in sheet["kernels"])


# -- _kept_every_turn: a file that cannot be read is never passed over -----------------

@pytest.mark.parametrize("broken", ["{not json", ""])
def test_an_unreadable_file_is_not_read_as_no_declaration(tmp_path, broken):
    path = tmp_path / "note.json"
    path.write_text(broken, encoding="utf-8")
    with pytest.raises(cf.CatalogueFileError, match="unreadable"):
        cf._kept_every_turn(str(path))


@pytest.mark.parametrize("doc, kept", [({"every_turn": True}, True), ({"every_turn": False}, False),
                                       ({}, False), ({"every_turn": "yes"}, False)])
def test_the_declaration_is_kept_only_when_the_file_makes_it(tmp_path, doc, kept):
    import json

    path = tmp_path / "note.json"
    assert cf._kept_every_turn(str(path)) is False   # no file yet
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert cf._kept_every_turn(str(path)) is kept
