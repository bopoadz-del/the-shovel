"""``subject_passes=False``: the search the model's own tool runs. No function
that recognises what a question is about may execute; the switch left as it is
changes nothing for the callers that keep it."""
import sys

import pytest

from app.core.rag import retriever

#: A question for each kind of subject the passes recognise, in two wordings.
QUESTIONS = [
    "What is the nominal concrete cover for the raft per the specification?", "How thick is the cover to the pile cap?",
    "What compaction is required for backfill under the foundations?", "Give the relative density for road subgrade.",
    "What illuminance is required in the plant room?", "How many lux in the car park?",
    "What is the commencement date?", "What is the Time for Completion for the whole of the Works?",
    "Calculate the delay damages per calendar day in SAR.", "What is the maximum amount of delay damages?",
    "How long is the defects notification period?", "What is the amount of the parent company guarantee?",
    "What is the accepted contract amount including VAT?", "What is the contract sum?",
    "Who is the Employer?", "Who is the Engineer under the contract?",
    "What is the rate for item D599.5 carriageway?", "Is item E423.1 rate only?",
    "What is the page total of the demolition part summary?", "What is the revision and author of the quality plan?",
]
TEXTS = [
    "The nominal cover to reinforcement cast against soil shall be 75 mm. Compaction shall be 95 % of maximum dry density.",
    "Contract Data. Time for Completion 852 days. Delay damages 0.1% of the Contract Price per calendar day, maximum 10%.",
    "Accepted Contract Amount SAR 1,000,000.00 excluding VAT and SAR 1,150,000.00 including VAT. Commencement Date 1 May 2024.",
    "Employer: Alpha Company. Engineer: Beta Consultants. Defects Notification Period 365 days. Parent Company Guarantee 10%.",
    "D599.5 carriageway m2 340904 rate 12.50 amount 4,261,300. E423.1 excavation Rate Only. Page total 280,320.",
    "Illuminance in the plant room shall be 200 lux. The requirements are as follows:", "a) lighting; b) ventilation; c) access.",
]


@pytest.fixture
def indexed(monkeypatch):
    monkeypatch.setattr(retriever, "_doc_name_for_id", lambda doc_id: f"{doc_id} Volume 2 Contract Data Specification.pdf")
    for doc in ("plain-a", "plain-b"):
        retriever.index_chunks("plain-search", doc, [f"{t} ({doc})" for t in TEXTS])
    return "plain-search"


def _ran(call):
    """The names of the search module's own functions that ran during ``call``."""
    names, here = set(), retriever.__file__

    def watch(frame, event, _arg):
        if event == "call" and frame.f_code.co_filename == here:
            names.add(frame.f_code.co_name)

    sys.setprofile(watch)
    try:
        call()
    finally:
        sys.setprofile(None)
    return names


#: Everything of the search module a plain search may run: the search legs, the
#: reference codes and document names the query writes, spelling, the layers,
#: copies, noise and the order. A new function is a subject recogniser until
#: it is read and named here.
GENERAL = set("""__init__ _allow_contract _apply_filename_overlap_boost _doc_names_prefetched _dual_query_enabled _dual_search
_general_knowledge_project_ids _identifier_context_overlap _identifier_context_terms _is_misspelled_word _is_noise_filename
_is_prose_compound _keep_project_layer_first _knob_flag _knob_float _knob_int _lexical_only_retrieve _looks_like_duration
_looks_like_unit _name _noise_regex _pair_fraction _pool_docs_named_by_query _significant_terms _strip_exponent
_strip_question_wrapper allow asks_about_own_project available candidate_overfetch chunk_copy_key chunk_is_open_list_intro
cooccurrence_pair_phrases distinctive_query_terms extract_contract_doc_ids extract_query_identifiers filename_match_bonus
filename_query_overlap order_by_layer question_framed_in_project recall_list_continuations retrieve_with_filter
spec_boost_guard_enabled stem_query_term strip_attachment_markers wrapper""".split())


@pytest.mark.parametrize("question", QUESTIONS)
def test_no_subject_is_recognised_in_a_plain_search(indexed, question):
    for search in (lambda **k: retriever.retrieve_with_filter(question, indexed, k=5, **k),
                   lambda **k: retriever._lexical_only_retrieve(question, indexed, 5, **k)):
        ran = {n for n in _ran(lambda: search(subject_passes=False)) if not n.startswith("<")}
        assert ran <= GENERAL, sorted(ran - GENERAL)
        # The same watch sees the recognisers when the switch is left as it is.
        assert {"query_asks_for_contract_particulars", "asked_party_role"} <= _ran(search)


@pytest.mark.parametrize("question, first", [("nominal cover cast against soil", "nominal cover"),
                                             ("illuminance plant room lux", "Illuminance in the plant room")])
def test_a_plain_search_still_finds_the_words_it_is_asked_for(indexed, question, first):
    kept, _noise = retriever._lexical_only_retrieve(question, indexed, 5, False)
    assert first in kept[0].text


@pytest.mark.parametrize("name, years", [("AB-2023-118 Contract.pdf", (True, False)), ("CD-2021-044 Contract.pdf", (False, True))])
def test_a_plain_search_keeps_to_one_contract_without_asking_what_it_is_about(name, years):
    docs = [(name, "Delay damages 0.1% of the Contract Price per calendar day.")]
    scope = retriever._ContractScope("What are the delay damages?", docs, subject_passes=False)
    assert scope.winning is None and scope.allow(name, "any text")
    assert (scope.allow("AB-2023-118 Bill.pdf", "x"), scope.allow("CD-2021-044 Bill.pdf", "x")) == years
    assert scope.allow("Drawing.pdf", "x")


@pytest.mark.parametrize("letters, bonus", [(True, retriever._FILENAME_LETTER_BONUS), (False, 0.0)])
def test_a_letter_is_lifted_over_other_names_only_with_the_subject_passes(letters, bonus):
    terms = ["alpha", "bridge", "handover"]
    lift = retriever.filename_match_bonus("alpha bridge handover letter.pdf", terms, letter_query=False, letters=letters)
    assert lift == pytest.approx(retriever._FILENAME_OVERLAP_BONUS_MAX + bonus)


@pytest.mark.parametrize("document_id, says, found", [(None, "every indexed document of this project", 3), ("d-7", "the document d-7", 2)])
async def test_the_models_search_is_plain_and_says_what_it_searched(monkeypatch, document_id, says, found):
    from app.agents.base.tools import handle_search_project_documents
    from app.core import doc_index
    from app.core.rag.handed_set import SearchTurn

    asked = {}

    def traced(project_id, query, top_k, exclude, document, plain):
        asked.update(document=document, subject_passes=plain)
        return [{"document_id": "d-7", "snippet": "one ... two"}], {"chunks": [{"chunk_id": f"c{i}"} for i in range(found)]}

    monkeypatch.setattr(doc_index, "_search_project_documents_traced", traced)
    monkeypatch.setattr("app.core.rag.retrieval_worker.enabled", lambda: False)

    class _Call:
        name, project_id, search_turn = "search_project_documents", "p1", SearchTurn(5)
        args = {"query": "cover", **({"document_id": document_id} if document_id else {})}

    result = (await handle_search_project_documents(_Call()))["result"]
    assert asked == {"document": document_id, "subject_passes": False}
    assert result["searched"].startswith(says) and result["passages_found"] == found


@pytest.mark.parametrize("plain", [True, False])
def test_the_switch_reaches_the_search_from_the_worker(monkeypatch, plain):
    from app.core.rag import retrieval_worker

    seen = {}
    monkeypatch.setattr(retriever, "retrieve_with_filter", lambda q, pid, k, **more: (seen.update(more), ([], 0))[1])
    monkeypatch.setattr("app.core.doc_index._load_index", lambda pid: {"documents": []})
    rows, _trace = retrieval_worker.search_documents_job("p1", "cover", 5, None, frozenset(), None, not plain)
    assert rows == [] and seen == ({"subject_passes": False} if plain else {})
