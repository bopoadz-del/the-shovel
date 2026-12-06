"""
The Fork — Discipline Agent Manifest Models

Typed Pydantic models for loading/validating agent manifests.
Mirrors RetailOps pattern, adapted for construction disciplines.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field, field_validator


class Discipline(str, Enum):
    BASE = "base"
    PLANNING = "planning"
    COMMERCIAL = "commercial"
    CONTRACTS = "contracts"
    QAQC = "qaqc"
    PROCUREMENT = "procurement"
    QUANTITIES = "quantities"
    SAFETY = "safety"
    DESIGN = "design"


class ManifestKind(str, Enum):
    BASE = "base"
    HAT = "hat"


class ActivationMode(str, Enum):
    MANUAL = "manual"
    AUTO = "auto"
    HYBRID = "hybrid"


class GroundingPolicy(str, Enum):
    DOCUMENTS_OR_LEARNING_ONLY = "documents_or_learning_only"
    FORMULAS_ONLY = "formulas_only"
    DOCUMENTS_OR_FORMULAS = "documents_or_formulas"
    NONE = "none"


class MissingContextPolicy(str, Enum):
    DEPENDENCY_REQUIRED = "dependency_required"
    ASK_CLARIFYING = "ask_clarifying"
    USE_BEST_EFFORT = "use_best_effort"
    REFUSE = "refuse"


class TriggerType(str, Enum):
    KEYWORD = "keyword"
    INTENT = "intent"
    ACTION_ID = "action_id"
    FORMULA_ID = "formula_id"
    #: ``value`` names a lexicon category (see app.agents.signal_lexicons), not a
    #: single phrase: the trigger fires when ANY term of that class appears, so a
    #: discipline's vocabulary is recognised as a CLASS instead of a hand-kept
    #: list of per-phrase keyword triggers (S-10e).
    LEXICON = "lexicon"


class ContextSourceKind(str, Enum):
    PROJECT_DOCUMENTS = "project_documents"
    OFFICIAL_GUIDANCE = "official_guidance"
    LEARNING_PROFILES = "learning_profiles"
    INDUSTRY_BENCHMARKS = "industry_benchmarks"
    ACTION_METADATA = "action_metadata"


class FormulaTier(str, Enum):
    FOUNDATIONAL = "foundational"
    OPERATIONAL = "operational"
    STRATEGIC = "strategic"


# -- Sub-models -----------------------------------------------------------

class ActivationTrigger(BaseModel):
    type: TriggerType
    value: str = ""
    score: float = 0.5
    case_sensitive: bool = False


class ActivationConfig(BaseModel):
    triggers: List[ActivationTrigger]
    mode: ActivationMode = ActivationMode.HYBRID
    default_enabled: bool = True
    put_off_by: Optional[str] = None


class ContextSource(BaseModel):
    kind: ContextSourceKind
    weight: float = 1.0
    filters: Optional[Dict[str, Any]] = None
    max_items: Optional[int] = None


class HandoffRule(BaseModel):
    to: str
    when: str
    carry: Optional[List[str]] = None


class MemoryConfig(BaseModel):
    save_on_turn_end: Optional[List[str]] = None
    never_persist: Optional[List[str]] = None


class Verification(BaseModel):
    grounding: GroundingPolicy = GroundingPolicy.DOCUMENTS_OR_FORMULAS
    cite_required: bool = True
    refuse_unaided_figures: bool = True
    standards_advisory: bool = True


class FailurePolicy(BaseModel):
    on_missing_context: MissingContextPolicy = MissingContextPolicy.ASK_CLARIFYING
    on_formula_error: MissingContextPolicy = MissingContextPolicy.ASK_CLARIFYING
    on_unverified_claim: str = "flag_and_continue"


class PlaybookFormula(BaseModel):
    id: str
    description: str
    implemented_by: Optional[str] = None
    domain: Optional[str] = None
    tier: FormulaTier = FormulaTier.OPERATIONAL


class PlaybookFlow(BaseModel):
    id: str
    description: str
    steps: List[str] = Field(default_factory=list)


class PlaybookAttribution(BaseModel):
    """Licence credit a procedure must carry when its method is derived from
    a licensed source. Absent for lineage-only (MIT / common-practice) text."""
    licence: str
    credit: str
    link: Optional[str] = None
    notice: Optional[str] = None


class PlaybookProcedure(BaseModel):
    """One skill playbook imported verbatim into a hat manifest (S-K1).

    A procedure is guidance, never a formula binding or a number source; it
    rides the prompt as text. The ``refusals`` field is the hard part of the
    contract: every imported procedure states what it must NOT do."""
    id: str
    title: str
    purpose: str
    inputs: str
    refusals: str
    steps: List[str]
    output: str
    done_when: str
    lineage: str
    attribution: Optional[PlaybookAttribution] = None
    #: The catalogue entries the procedure runs on, by id: the formulas it
    #: computes with, the knowledge it reads, the document kinds its figures
    #: come from. Data; the catalogue shows them as the skill's ``fed_by``.
    runs_on: List[str] = Field(default_factory=list)
    #: One worked example in words with invented figures: the chain the
    #: procedure runs, from a figure in a kind of project document through the
    #: knowledge and formulas it names. Shown on the skill entry marked
    #: invented and not run: a hint, never a number source or a check.
    example: str = ""


class Playbook(BaseModel):
    formulas: List[PlaybookFormula]
    flows: Optional[List[PlaybookFlow]] = None
    #: Binding rules that govern every imported procedure of this hat
    #: (the playbook file's preamble, carried verbatim).
    rules: Optional[str] = None
    #: Imported skill playbooks (S-K1). A procedure belongs to exactly one
    #: hat; the base manifest carries none.
    procedures: Optional[List[PlaybookProcedure]] = None


# -- Main Manifest Model --------------------------------------------------

class AgentManifest(BaseModel):
    manifest_version: str = "1.0"
    id: str
    name: str
    description: str
    kind: ManifestKind
    extends: Optional[str] = None
    discipline: Discipline
    system_prompt_guidance: str
    #: What an answer given under this hat is about (a hat is the focus of
    #: the result, never a limit on what the model uses). Every shipped hat
    #: states it; the catalogue refuses a hat file without one.
    result_focus: Optional[str] = None
    activation: ActivationConfig
    context_sources: List[ContextSource]
    allowed_actions: List[str] = Field(default_factory=list)
    #: The tools this hat's package registers (app.agents.base / hats.<hat>);
    #: tests/test_manifest_tools_match_packages.py keeps the two equal.
    available_tools: List[str] = Field(default_factory=list)
    handoffs: Optional[List[HandoffRule]] = None
    memory: Optional[MemoryConfig] = None
    verification: Verification
    failure_policy: FailurePolicy
    playbook: Playbook

    @field_validator("extends")
    @classmethod
    def validate_extends(cls, v: Optional[str], info) -> Optional[str]:
        values = info.data
        if values.get("kind") == ManifestKind.HAT and not v:
            raise ValueError("Hats must declare 'extends' pointing to base manifest")
        return v

    @property
    def is_base(self) -> bool:
        return self.kind == ManifestKind.BASE

    @property
    def is_hat(self) -> bool:
        return self.kind == ManifestKind.HAT

    @property
    def formula_ids(self) -> List[str]:
        return [f.id for f in self.playbook.formulas]

    @property
    def formula_bindings(self) -> Dict[str, Optional[str]]:
        return {f.id: f.implemented_by for f in self.playbook.formulas if f.implemented_by}

    @property
    def trigger_keywords(self) -> List[str]:
        return [t.value for t in self.activation.triggers if t.type == TriggerType.KEYWORD and t.value]

    @property
    def trigger_intents(self) -> List[str]:
        return [t.value for t in self.activation.triggers if t.type == TriggerType.INTENT and t.value]

    def score_message(self, message: str) -> float:
        """Score a user message against this manifest's triggers."""
        message_lower = message.lower()
        total_score = 0.0
        for trigger in self.activation.triggers:
            if trigger.type == TriggerType.KEYWORD and trigger.value:
                check = message if trigger.case_sensitive else message_lower
                val = trigger.value if trigger.case_sensitive else trigger.value.lower()
                if val in check:
                    total_score += trigger.score
            elif trigger.type == TriggerType.LEXICON and trigger.value:
                # The whole class counts once: the vocabulary is a category, not
                # a per-phrase literal. Any term of the named lexicon routes.
                from app.agents.signal_lexicons import lexicon_matches
                if lexicon_matches(trigger.value, message_lower):
                    total_score += trigger.score
        return total_score

    def get_binding(self, formula_id: str) -> Optional[str]:
        """Get the implemented_by path for a formula id."""
        for f in self.playbook.formulas:
            if f.id == formula_id:
                return f.implemented_by
        return None
