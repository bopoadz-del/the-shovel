"""P3 (F4.1): the brief the model wrote is the brief the schedule workflow gets,
and the documents attached to the turn bound the bill rows it reads.

Functions under test:
- app.core.predefined_reasoning._model_brief / build_schedule_plan / _export_descriptor
- app.core.plan_executor.PlanExecutor._step_build_wbs (document_ids handed on)
- app.containers.construction.schedule ... _elect_boq_scope_wbs_items (forwarded)
- app.lib.boq_schedule.retrieve_boq_scope_items / _items_from_named_boq_docs (bounded)
"""
from __future__ import annotations

import pytest

from app.core.predefined_reasoning import _export_descriptor, _model_brief, build_schedule_plan


def _wbs_args(plan):
    return next(s for s in plan.steps if s.type == "build_wbs").args


# ── _model_brief / build_schedule_plan: the model's brief ────────────────────

@pytest.mark.parametrize("params,expected", [
    ({"brief": "Four-storey office, two basements"}, "Four-storey office, two basements"),
    ({"brief": "  Warehouse 120 x 60 m  "}, "Warehouse 120 x 60 m"),
    ({}, ""),
    ({"brief": "   "}, ""),
    ({"brief": None}, ""),
    ({"brief": ["not", "text"]}, ""),
])
def test_model_brief_is_the_models_text_or_nothing(params, expected):
    assert _model_brief(params) == expected


@pytest.mark.parametrize("brief", ["Four-storey office, two basements", "Pump station, 3 pumps"])
def test_build_schedule_plan_uses_the_models_brief(brief):
    args = _wbs_args(build_schedule_plan({"message": "build it from this", "params": {"brief": brief}}))
    assert args["brief"] == brief
    # The user's words stay the user's words.
    assert args["user_message"] == "build it from this"


@pytest.mark.parametrize("params", [{}, {"brief": ""}, {"brief": "  "}, {"brief": 7}])
def test_build_schedule_plan_falls_back_to_the_message_without_a_brief(params):
    args = _wbs_args(build_schedule_plan({"message": "schedule for a school", "params": params}))
    assert args["brief"] == "schedule for a school"


# ── build_schedule_plan: the attached documents bound the rows ───────────────

@pytest.mark.parametrize("ids", [["doc-a"], ["doc-a", "doc-b"]])
def test_build_schedule_plan_hands_the_attached_ids_to_build_wbs(ids):
    plan = build_schedule_plan({"message": "m", "params": {}, "document_ids": ids})
    assert _wbs_args(plan)["document_ids"] == ids
    assert plan.steps[0].type == "extract_document"


@pytest.mark.parametrize("ids", [None, []])
def test_build_schedule_plan_without_attachments_bounds_nothing(ids):
    plan = build_schedule_plan({"message": "m", "params": {}, "document_ids": ids})
    assert _wbs_args(plan)["document_ids"] is None
    assert all(s.type != "extract_document" for s in plan.steps)


# ── _export_descriptor: the offer rebuilds from the same brief ───────────────

@pytest.mark.parametrize("brief", ["Clinic, single storey", "Bridge deck, 3 spans"])
def test_export_descriptor_carries_the_models_brief(brief):
    d = _export_descriptor({"project_id": "p1", "message": "the user's words", "params": {"brief": brief}})
    assert d["endpoint"].endswith("/schedule-from-brief")
    assert d["payload"]["brief"] == brief


@pytest.mark.parametrize("params", [{}, {"brief": "  "}])
def test_export_descriptor_without_a_brief_carries_the_message(params):
    d = _export_descriptor({"project_id": "p1", "message": "the user's words", "params": params})
    assert d["payload"]["brief"] == "the user's words"


# ── PlanExecutor._step_build_wbs: document_ids reach generate_wbs ────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("ids", [["doc-a"], None])
async def test_step_build_wbs_hands_document_ids_to_generate_wbs(monkeypatch, ids):
    from app.containers.construction import ConstructionContainer
    from app.core.plan_executor import PlanExecutor
    from app.schemas.project_session import ProjectSession

    seen = {}

    async def _gen(self, _data, params):
        seen.update(params)
        return {"activities": [], "summary": {}}

    monkeypatch.setattr(ConstructionContainer, "generate_wbs", _gen)
    plan = build_schedule_plan({"message": "m", "params": {"brief": "b"}, "document_ids": ids or []})
    step = next(s for s in plan.steps if s.type == "build_wbs")
    await PlanExecutor()._step_build_wbs(step, ProjectSession.new("t", user_id="u"))
    assert seen["document_ids"] == ids
    assert seen["brief"] == "b"


# ── _elect_boq_scope_wbs_items forwards the ids ──────────────────────────────

@pytest.mark.parametrize("ids", [["doc-a"], None])
def test_elect_boq_scope_forwards_document_ids(monkeypatch, ids):
    from app.containers.construction import ConstructionContainer
    from app.lib import boq_schedule as bs

    seen = {}

    def _retrieve(query, project_id, document_ids=None):
        seen["ids"] = document_ids
        return []

    monkeypatch.setattr(bs, "retrieve_boq_scope_items", _retrieve)
    ConstructionContainer()._elect_boq_scope_wbs_items(
        {}, {"project_id": "p1", "document_ids": ids}, "brief", "msg")
    assert seen["ids"] == ids


# ── retrieve_boq_scope_items: the pool is bounded by the ids ─────────────────

_ROWS = {
    "doc-a": ["E10 Concrete to bases 40 m3\nE20 Blinding 12 m3\n"],
    "doc-b": ["D110 Site clearance 3 ha\nD210 Remove fence 80 m\n"],
}


def _pool(monkeypatch, semantic_doc="doc-b"):
    from app.core.rag.vector_store import Chunk
    from app.lib import boq_schedule as bs

    docs = [{"id": k, "original_name": f"{k}.xlsx", "file_path": f"/d/{k}.xlsx"} for k in _ROWS]

    class _Store:
        def doc_chunk_texts(self, _pid, doc_ids):
            return {d: _ROWS.get(d, []) for d in (doc_ids or [])}

    chunk = Chunk(chunk_id="c", project_id="p1", doc_id=semantic_doc, chunk_index=0,
                  text="F10 Formwork to walls 90 m2\n")
    chunk.source_name = f"{semantic_doc}.pdf"
    monkeypatch.setattr("app.core.projects.list_documents", lambda *a, **k: docs)
    monkeypatch.setattr(bs, "_resolve_rag_project_id", lambda pid: pid)
    monkeypatch.setattr("app.core.rag.vector_store.get_store", lambda **_k: _Store())
    monkeypatch.setattr("app.core.rag.retriever.retrieve_with_filter", lambda *a, **k: ([chunk], 0))
    return bs


def _codes(items):
    return {i.get("item_key") for i in items}


def test_retrieve_without_ids_reads_the_whole_project(monkeypatch):
    bs = _pool(monkeypatch)
    codes = _codes(bs.retrieve_boq_scope_items("WBS for the bill", "p1"))
    assert {"E10", "D110", "F10"} <= codes


@pytest.mark.parametrize("ids,kept,dropped", [
    (["doc-a"], {"E10", "E20"}, {"D110", "D210", "F10"}),
    (["doc-b"], {"D110", "D210", "F10"}, {"E10", "E20"}),
])
def test_retrieve_with_ids_reads_only_those_documents(monkeypatch, ids, kept, dropped):
    bs = _pool(monkeypatch)
    codes = _codes(bs.retrieve_boq_scope_items("WBS for the bill", "p1", document_ids=ids))
    assert kept <= codes
    assert not (dropped & codes)


@pytest.mark.parametrize("ids", [[], ["", "  "], None])
def test_retrieve_with_blank_ids_is_the_whole_project(monkeypatch, ids):
    bs = _pool(monkeypatch)
    codes = _codes(bs.retrieve_boq_scope_items("WBS for the bill", "p1", document_ids=ids))
    assert {"E10", "D110", "F10"} <= codes


@pytest.mark.parametrize("ids", [["doc-z"], ["doc-z", "doc-y"]])
def test_retrieve_with_an_id_holding_no_rows_returns_none(monkeypatch, ids):
    bs = _pool(monkeypatch)
    assert bs.retrieve_boq_scope_items("WBS for the bill", "p1", document_ids=ids) == []


@pytest.mark.parametrize("only,expected", [
    ({"doc-a"}, {"E10", "E20"}),
    ({"doc-b"}, {"D110", "D210"}),
    (None, {"E10", "E20", "D110", "D210"}),
])
def test_named_docs_bounded_by_only(monkeypatch, only, expected):
    bs = _pool(monkeypatch)
    assert _codes(bs._items_from_named_boq_docs("p1", only)) == expected



# ── the guards these functions already had, pinned beside the change ────────

@pytest.mark.parametrize("project_id", [None, ""])
def test_export_descriptor_without_a_project_offers_nothing(project_id):
    assert _export_descriptor({"project_id": project_id, "message": "m", "params": {"brief": "b"}}) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("error", ["the scope is missing", "no rows"])
async def test_step_build_wbs_refusal_is_a_failed_step(monkeypatch, error):
    from app.containers.construction import ConstructionContainer
    from app.core.plan_executor import PlanExecutionError, PlanExecutor
    from app.schemas.project_session import ProjectSession

    async def _gen(self, _data, _params):
        return {"status": "error", "error": error}

    monkeypatch.setattr(ConstructionContainer, "generate_wbs", _gen)
    step = next(s for s in build_schedule_plan(
        {"message": "m", "params": {}, "document_ids": ["doc-a"]}).steps if s.type == "build_wbs")
    with pytest.raises(PlanExecutionError, match=error):
        await PlanExecutor()._step_build_wbs(step, ProjectSession.new("t", user_id="u"))
    assert step.args["document_ids"] == ["doc-a"]


@pytest.mark.parametrize("ids", [["doc-a"], None])
def test_elect_boq_scope_handed_rows_win_over_retrieval(monkeypatch, ids):
    from app.containers.construction import ConstructionContainer
    from app.lib import boq_schedule as bs

    called = []
    monkeypatch.setattr(bs, "retrieve_boq_scope_items", lambda *a, **k: called.append(1) or [])
    handed = [{"item_key": "E10", "description": "Concrete to bases", "quantity": 40, "unit": "m3"}]
    rows = ConstructionContainer()._elect_boq_scope_wbs_items(
        {}, {"project_id": "p1", "document_ids": ids, "boq_items": handed}, "b", "m")
    assert [r.get("item_key") for r in rows] == ["E10"]
    assert called == []


@pytest.mark.parametrize("query,project_id", [("", "p1"), ("   ", "p1"), ("WBS for the bill", "")])
def test_retrieve_without_a_query_or_project_reads_nothing(monkeypatch, query, project_id):
    bs = _pool(monkeypatch)
    assert bs.retrieve_boq_scope_items(query, project_id, document_ids=["doc-a"]) == []


@pytest.mark.parametrize("only", [{"doc-z"}, {"doc-y"}])
def test_named_docs_with_no_match_does_not_open_the_store(monkeypatch, only):
    bs = _pool(monkeypatch)

    opened = []
    monkeypatch.setattr("app.core.rag.vector_store.get_store", lambda **_k: opened.append(1))
    assert bs._items_from_named_boq_docs("p1", only) == []
    assert opened == []
