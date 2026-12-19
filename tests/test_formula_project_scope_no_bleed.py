"""Formula-style asks on a fixture project must call the calculator.

Phase 2 live: a formula audit fixture project received asks such as
rebar lap, pe_unit_convert, and formwork striking. The turn often
answered without calling construction_calc.

R19 (owner's order): the company's Master Corpus is a standing labelled
layer for every project and every ask, so a formula ask retrieves the same
layers as a lookup (no branch on the question's wording); the calculator
still runs first and no answer wears a fallback banner.

This file is synthetic only — no client names, no live fixture ids.
"""
from __future__ import annotations

import pytest

from tests._dev_key import DEV_KEY
from app.agents.runtime import (
    _apply_rag_context,
    _build_sources_from_audit,
    _forced_specific_tool,
    _message_wants_named_calculator,
    _postprocess_answer,
    _predispatch_formula_calc,
    _project_has_non_rag_context,
)

#: The words of the retired Master Corpus fallback banner. No answer wears
#: them: the Master Corpus is a labelled layer, not a fallback.
_RETIRED_BANNER = "no documents of its own for this question"


FIXTURE_PID = "proj_formula_fixture_scope"
MASTER_PID = "master_src_formula_scope"
GK_PID = "curated_kb_formula_scope"
# Live UI project id is a hex slug; the name carries FIXTURE-.
# Synthetic id/name only — no live fixture identifiers.
HEX_FIXTURE_PID = "aa11bb22"
HEX_FIXTURE_NAME = "FIXTURE-c-formula-pack"

AVAILABLE = {"construction_calc", "search_project_documents"}

# Formula-shaped asks that do not carry L×W×D. Includes the live
# phone/UI phrasings (synthetic — no client names).
SHORT_UI_ASKS = (
    "rebar lap",
    "pe_unit_convert",
    "slab formwork striking",
)
FORMULA_ASKS = (
    "compute rebar lap for 20 mm bar fy 420",
    "What is the typical rebar lap length for 16mm bars in tension?",
    "pe_unit_convert 10 m to ft",
    "Convert 150 pe using pe_unit_convert",
    "formwork striking time for a slab",
    "What is the formwork striking time for a slab?",
) + SHORT_UI_ASKS

LOOKUP_ASKS = (
    "what is the backfilling specification for soft ground",
    "what is the concrete volume in the BOQ",
    "list the documents in this project",
)

# Agent C Phase-2 re-probe on empty FIXTURE-c (synthetic asks only).
# plumbing_flow_programme is a schedule-builder path — not in this set.
REPROBE_BLEED_ASKS = (
    "What is the rebar lap length for 16mm bars in tension?",
    "Convert 150 pe using pe_unit_convert",
    "What is the modulus of elasticity of concrete for fck 30 MPa?",
    "What is a typical productivity rate for concrete pouring m3 per crew-day?",
    "roi_calculator gain 1200000 cost 1000000",
    "What is the unit weight of reinforced concrete?",
)
PLUMBING_PROGRAMME_ASK = (
    "Build a plumbing flow programme for a 20-storey tower"
)


def _tail(text: str):
    return [{"role": "user", "content": text}]


def _chunk(chunk_id, project_id, score, text="filler content"):
    from app.core.rag.vector_store import Chunk
    return Chunk(
        chunk_id=chunk_id,
        project_id=project_id,
        doc_id=f"doc-{chunk_id}",
        chunk_index=0,
        text=text,
        score=score,
    )


def _install_empty_fixture_with_master(monkeypatch, *, record=None):
    """Empty fixture project + a high-scoring Master Corpus row.

    Same harness as tests/test_step0_retrieval_isolation.py — fake
    VectorStore.search so scores are exact and no live embedder is needed.
    """
    from app.core.rag import retriever as ret

    per_project = {
        FIXTURE_PID: [],
        MASTER_PID: [_chunk("m_bleed", MASTER_PID, 0.95, "generic formula notes")],
        GK_PID: [],
    }

    def fake_search(self, project_id, qvec, k, query_text=None):
        if record is not None:
            record.append(project_id)
        return list(per_project.get(project_id, []))

    monkeypatch.setattr("app.core.rag.vector_store.VectorStore.search", fake_search)
    monkeypatch.setattr(
        "app.core.rag.vector_store.VectorStore._verify_embedding_identity",
        lambda self: None,
    )
    monkeypatch.setattr(ret, "_doc_name_for_id", lambda _id: "real.pdf", raising=False)
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "fake")
    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", GK_PID)
    monkeypatch.setenv("MASTER_CORPUS_SOURCE_PROJECT_ID", MASTER_PID)
    monkeypatch.setenv("RAG_CONFIDENCE_THRESHOLD", "0.4")
    for var in (
        "RAG_GK_SCORE_MARGIN", "RAG_OWN_DOC_BOOST", "RAG_GK_TOPK_CAP",
        "RAG_GK_LEXICAL_FOLD",
    ):
        monkeypatch.delenv(var, raising=False)
    return ret


# ── 1. formula-style ask must route to construction_calc ──────────────────


@pytest.mark.parametrize("q", FORMULA_ASKS)
def test_formula_style_ask_forces_construction_calc(q):
    """A formula ask on any project must force the calculator tool.

    Live miss: project-assistant answered in prose (no-tool) because
    tool_choice stayed auto and the dimension heuristic never fired.
    """
    assert (
        _forced_specific_tool(_tail(q), AVAILABLE) == "construction_calc"
    ), q


@pytest.mark.parametrize("q", LOOKUP_ASKS)
def test_document_lookups_are_not_forced_onto_the_calculator(q):
    """Lookups stay on RAG. Do not steal BOQ / spec questions."""
    assert _forced_specific_tool(_tail(q), AVAILABLE) is None, q


def test_schedule_critical_path_lookup_is_not_named_calculator():
    """CI: 'What is the critical path of this schedule?' must stay a
    schedule lookup (heavy-reasoning / primavera), not construction_calc."""
    q = "What is the critical path of this schedule?"
    assert _message_wants_named_calculator(q) is False
    assert _forced_specific_tool(_tail(q), AVAILABLE) is None


@pytest.mark.parametrize("q", REPROBE_BLEED_ASKS)
def test_reprobe_bleed_asks_force_construction_calc(q):
    """FIXTURE-c re-probe: these six must call the calculator, not RAG."""
    from app.agents.runtime import _message_is_formula_style_ask

    assert _message_is_formula_style_ask(q), q
    assert _message_wants_named_calculator(q), q
    assert _forced_specific_tool(_tail(q), AVAILABLE) == "construction_calc", q


def test_plumbing_flow_programme_is_not_stolen_onto_the_calculator():
    """Schedule-builder path. intent_map 'plumbing flow' must not win."""
    q = PLUMBING_PROGRAMME_ASK
    assert _message_wants_named_calculator(q) is False
    assert _forced_specific_tool(
        _tail(q), AVAILABLE | {"generate_wbs"},
    ) != "construction_calc"


def test_formula_force_requires_the_tool_to_be_available():
    q = FORMULA_ASKS[0]
    assert _forced_specific_tool(_tail(q), {"search_project_documents"}) is None


# ── 2. retrieved / cited sources stay on the fixture project_id ───────────


@pytest.mark.parametrize("q", FORMULA_ASKS)
def test_formula_ask_on_fixture_reads_the_master_corpus_as_its_layer(monkeypatch, q):
    """Same layers for a formula ask as for a lookup: the company corpus is
    read and labelled, never blended in as the project's own."""
    asked: list = []
    ret = _install_empty_fixture_with_master(monkeypatch, record=asked)
    chunks, _ = ret.retrieve_with_filter(q, FIXTURE_PID, k=5)
    assert MASTER_PID in asked
    assert all(
        getattr(c, "layer", "own") == "master_corpus"
        for c in chunks if c.project_id == MASTER_PID
    )


@pytest.mark.parametrize("q", FORMULA_ASKS)
def test_rag_inject_formula_ask_on_fixture_labels_the_master_corpus(monkeypatch, q):
    _install_empty_fixture_with_master(monkeypatch)
    from app.core.rag import inject as inj

    sys_msg, audit = inj.rag_inject(
        user_message=q,
        project_id=FIXTURE_PID,
        conversation_id=None,
        user_id=None,
        agent_name="project-assistant",
    )
    assert audit.get("project_id") == FIXTURE_PID
    chunks = audit.get("chunks") or []
    assert all(
        c.get("layer") == "master_corpus"
        for c in chunks if c.get("project_id") == MASTER_PID
    )
    sources = _build_sources_from_audit(audit, final_text="")
    assert all(
        s.get("layer_label") == "Master Corpus"
        for s in sources if s.get("layer") == "master_corpus"
    )
    if sys_msg and sys_msg.get("content"):
        assert "disclosed fallback" not in (sys_msg.get("content") or "")


@pytest.mark.parametrize("q", LOOKUP_ASKS)
def test_document_lookup_on_empty_project_reads_the_master_corpus_layer(monkeypatch, q):
    """A lookup reads the company corpus as its labelled layer, as a formula ask does."""
    asked: list = []
    ret = _install_empty_fixture_with_master(monkeypatch, record=asked)
    chunks, _ = ret.retrieve_with_filter(q, FIXTURE_PID, k=5)
    assert MASTER_PID in asked
    assert [c.layer for c in chunks] == ["master_corpus"]


# ── 3. RAG fold must not clamp a formula ask to corpus-only / no-tool ─────


@pytest.mark.parametrize("q", FORMULA_ASKS)
def test_formula_ask_is_not_told_to_answer_only_from_corpus(q):
    """The strict lookup clamp is why the model answered no-tool from RAG.

    `_apply_rag_context` used to treat 'rebar lap' as a document lookup
    and append 'using ONLY the reference context' — so when fallback
    excerpts were present the model quoted Master Corpus and never
    called construction_calc.
    """
    context = {
        "content": (
            "[doc_id=abcd chunk=0] master_corpus notes about generic laps"
        ),
    }
    msgs = [{"role": "user", "content": q}]
    assert _apply_rag_context(msgs, context) is True
    folded = msgs[-1]["content"]
    assert "using ONLY the reference context" not in folded
    assert "CALCULATION REQUEST" in folded
    assert q in folded


@pytest.mark.parametrize("q", FORMULA_ASKS)
def test_formula_ask_is_named_calculator_not_below_routing_gate(q):
    """Live: 'typical rebar lap' routed reason=below_routing_gate."""
    assert _message_wants_named_calculator(q), q


@pytest.mark.parametrize("q", FORMULA_ASKS)
def test_empty_fixture_formula_ask_is_not_an_unindexed_refusal(q):
    """Empty FIXTURE-a must reach construction_calc, not the no-docs abort."""
    assert _project_has_non_rag_context(FIXTURE_PID, q) is True


@pytest.mark.parametrize("q", FORMULA_ASKS + LOOKUP_ASKS)
def test_no_ask_wears_a_master_corpus_banner(q):
    """Live pe_unit_convert: tool ran and the answer still opened with MC.
    R19: no ask, formula or lookup, wears a banner."""
    msgs = [{"role": "user", "content": q}]
    out = _postprocess_answer(
        "calculator result line", None, msgs, fallback_used=True,
    )
    assert _RETIRED_BANNER not in out
    assert "Master Corpus" not in out


@pytest.mark.asyncio
@pytest.mark.parametrize("q", (
    "What is the typical rebar lap length for 16mm bars in tension?",
    "What is the formwork striking time for a slab?",
    "Convert 150 pe using pe_unit_convert",
))
async def test_named_calculator_route_actually_invokes_construction_calc(q):
    """Kimi/Groq leave tool_choice=auto; predispatch must still call the tool."""
    from app.agents.runtime import Agent

    agent = Agent(
        name="project-assistant",
        description="t",
        system_prompt="t",
        allowed_blocks=["construction"],
    )
    msgs = [{"role": "user", "content": q}]
    rec = await _predispatch_formula_calc(
        agent, msgs, FIXTURE_PID, operator_text=q,
    )
    assert rec is not None, q
    assert rec["name"] == "construction_calc"
    assert rec.get("predispatched") is True
    assert any(
        "PLATFORM PRE-DISPATCH: construction_calc" in str(m.get("content") or "")
        for m in msgs
    )


# Exact live gate-tester strings (empty FIXTURE-a). Synthetic project_id.
LIVE_REBAR_LAP = (
    "What is the typical rebar lap length for 16mm bars in tension?"
)
LIVE_PE_CONVERT = "Convert 150 pe using pe_unit_convert"
LIVE_FORMWORK_SLAB = "What is the formwork striking time for a slab?"
LIVE_GATE = (LIVE_REBAR_LAP, LIVE_PE_CONVERT, LIVE_FORMWORK_SLAB)


@pytest.mark.parametrize("q", LIVE_GATE)
def test_live_gate_strings_are_named_calculator_not_below_routing_gate(q):
    """Live #1 was reason=below_routing_gate; #3 was named_calculator."""
    from app.agents.runtime import _message_is_formula_style_ask

    assert _message_is_formula_style_ask(q), q
    assert _message_wants_named_calculator(q), q
    assert _forced_specific_tool(_tail(q), AVAILABLE) == "construction_calc", q


@pytest.mark.asyncio
@pytest.mark.parametrize("q", LIVE_GATE)
async def test_live_empty_fixture_chat_calls_calc_without_mc_bleed(
    q, tmp_path, monkeypatch,
):
    """Full chat path: LLM answers no-tool prose; predispatch must still
    put construction_calc on the turn and must not emit the MC banner.
    """
    from app.agents.runtime import Agent

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ENV", "development")
    monkeypatch.setattr(
        "app.agents.runtime.project_is_rag_ready", lambda _pid: False,
    )
    _install_empty_fixture_with_master(monkeypatch)

    async def _llm_no_tool(self, messages, api_key, project_id=None, **kwargs):
        return {
            "status": "success",
            "choice": {
                "message": {
                    "content": "Typical value from reference notes.",
                },
            },
            "raw": {},
        }

    monkeypatch.setattr(Agent, "_call_llm", _llm_no_tool)
    agent = Agent(
        name="project-assistant",
        description="t",
        system_prompt="t",
        allowed_blocks=["construction"],
    )
    out = await agent.chat(q, api_key=DEV_KEY, project_id=FIXTURE_PID)
    assert out["status"] == "success", out
    names = [t.get("name") for t in (out.get("tool_calls") or [])]
    assert "construction_calc" in names, names
    answer = out.get("answer") or ""
    assert _RETIRED_BANNER not in answer


def _install_hex_fixture_name(monkeypatch):
    monkeypatch.setattr(
        "app.core.projects.get_project",
        lambda pid, user_id=None, **kw: (
            {"id": pid, "name": HEX_FIXTURE_NAME}
            if pid == HEX_FIXTURE_PID
            else None
        ),
    )


@pytest.mark.parametrize("q", SHORT_UI_ASKS)
def test_banner_recovers_short_ask_from_audit_when_messages_lose_it(q):
    """Live pe_unit_convert: tool ran; postprocess still wore the MC banner
    because the last user bubble was predispatch / folded and the ask
    was only in the RAG audit preview."""
    out = _postprocess_answer(
        "calculator result line",
        None,
        [{"role": "user", "content": "PLATFORM PRE-DISPATCH: construction_calc"}],
        fallback_used=True,
        project_id=HEX_FIXTURE_PID,
        audit_rec={
            "project_id": HEX_FIXTURE_PID,
            "user_message_preview": q,
        },
    )
    assert _RETIRED_BANNER not in out
    assert "Master Corpus" not in out


@pytest.mark.parametrize("q", SHORT_UI_ASKS)
def test_inject_keeps_the_master_corpus_layer_on_a_calculator_ask(monkeypatch, q):
    """R19: a calculator ask hands the Master Corpus excerpt on, labelled as
    that layer, exactly as a lookup does (no branch on the wording)."""
    from app.core.rag import inject as inj

    leaked = [_chunk("m_bleed", MASTER_PID, 0.95, "generic formula notes")]
    leaked[0].layer = "master_corpus"

    def fake_retrieve(query, project_id, k=5, **kwargs):
        return leaked, 0

    monkeypatch.setattr(inj, "retrieve_with_filter", fake_retrieve)
    _install_hex_fixture_name(monkeypatch)
    monkeypatch.setenv("MASTER_CORPUS_SOURCE_PROJECT_ID", MASTER_PID)
    monkeypatch.setenv("RAG_CONFIDENCE_THRESHOLD", "0.4")

    sys_msg, audit = inj.rag_inject(
        user_message=q,
        project_id=HEX_FIXTURE_PID,
        conversation_id=None,
        user_id=None,
        agent_name="project-assistant",
    )
    assert audit.get("fallback_used") is True
    chunks = audit.get("chunks") or []
    assert [c.get("layer") for c in chunks] == ["master_corpus"]
    assert "class=master_corpus" in (sys_msg or {}).get("content", "")


@pytest.mark.asyncio
@pytest.mark.parametrize("q", SHORT_UI_ASKS)
async def test_short_ui_named_calculator_invokes_construction_calc(q):
    from app.agents.runtime import Agent

    agent = Agent(
        name="project-assistant",
        description="t",
        system_prompt="t",
        allowed_blocks=["construction"],
    )
    msgs = [{"role": "user", "content": q}]
    rec = await _predispatch_formula_calc(
        agent, msgs, HEX_FIXTURE_PID, operator_text=q,
    )
    assert rec is not None, q
    assert rec["name"] == "construction_calc"
    assert rec.get("predispatched") is True


@pytest.mark.asyncio
@pytest.mark.parametrize("q", SHORT_UI_ASKS)
async def test_hex_fixture_chat_calls_calc_without_mc_bleed(
    q, tmp_path, monkeypatch,
):
    from app.agents.runtime import Agent

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ENV", "development")
    monkeypatch.setattr(
        "app.agents.runtime.project_is_rag_ready", lambda _pid: False,
    )
    _install_empty_fixture_with_master(monkeypatch)
    _install_hex_fixture_name(monkeypatch)

    async def _llm_no_tool(self, messages, api_key, project_id=None, **kwargs):
        return {
            "status": "success",
            "choice": {
                "message": {
                    "content": "Typical value from reference notes.",
                },
            },
            "raw": {},
        }

    monkeypatch.setattr(Agent, "_call_llm", _llm_no_tool)
    agent = Agent(
        name="project-assistant",
        description="t",
        system_prompt="t",
        allowed_blocks=["construction"],
    )
    out = await agent.chat(q, api_key=DEV_KEY, project_id=HEX_FIXTURE_PID)
    assert out["status"] == "success", out
    names = [t.get("name") for t in (out.get("tool_calls") or [])]
    assert "construction_calc" in names, names
    answer = out.get("answer") or ""
    assert _RETIRED_BANNER not in answer
    assert "answering from the Master Corpus" not in answer


@pytest.mark.asyncio
@pytest.mark.parametrize("q", REPROBE_BLEED_ASKS)
async def test_reprobe_empty_fixture_chat_calls_calc_without_mc_bleed(
    q, tmp_path, monkeypatch,
):
    """Re-probe six: construction_calc must appear; MC banner must not."""
    from app.agents.runtime import Agent

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ENV", "development")
    monkeypatch.setattr(
        "app.agents.runtime.project_is_rag_ready", lambda _pid: False,
    )
    _install_empty_fixture_with_master(monkeypatch)

    async def _llm_no_tool(self, messages, api_key, project_id=None, **kwargs):
        return {
            "status": "success",
            "choice": {
                "message": {
                    "content": "I have to stop here and report the failure plainly.",
                },
            },
            "raw": {},
        }

    monkeypatch.setattr(Agent, "_call_llm", _llm_no_tool)
    agent = Agent(
        name="project-assistant",
        description="t",
        system_prompt="t",
        allowed_blocks=["construction"],
    )
    out = await agent.chat(q, api_key=DEV_KEY, project_id=FIXTURE_PID)
    assert out["status"] == "success", out
    names = [t.get("name") for t in (out.get("tool_calls") or [])]
    assert "construction_calc" in names, names
    assert names != ["search_project_documents"], names
    answer = out.get("answer") or ""
    assert _RETIRED_BANNER not in answer
    assert "answering from the Master Corpus" not in answer


def test_calc_already_fired_adds_no_mc_banner_even_without_ask():
    """Live pe_unit_convert: tool ran; postprocess lost the ask and
    still prepended the Master Corpus banner. No banner is added now."""
    out = _postprocess_answer(
        "The pe_unit_convert calculator failed.",
        None,
        [{
            "role": "user",
            "content": "PLATFORM PRE-DISPATCH: construction_calc has ALREADY been run",
        }],
        fallback_used=True,
        project_id=FIXTURE_PID,
        audit_rec={"project_id": FIXTURE_PID, "user_message_preview": ""},
    )
    assert "Master Corpus" not in out
    # The failure sentence stays; the registry id is the display name.
    from app.lib.source_labels import formula_display_name
    shown = formula_display_name("pe_unit_convert")
    assert shown and shown in out
    assert "calculator failed" in out
    assert "pe_unit_convert" not in out
