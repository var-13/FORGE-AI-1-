"""Pydantic schemas defining every ForgeAI pipeline contract and artifact."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class IntakeMode(str, Enum):
    INTERACTIVE = "interactive"
    UNATTENDED = "unattended"


class ClarifyingQA(BaseModel):
    """Single clarifying question and answer/assumption."""

    question: str
    answer: str
    inferred: bool = False
    assumption_note: str | None = None


class RequirementsDocument(BaseModel):
    """Structured output of the Intake Interviewer."""

    brief: str
    agent_purpose: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    requested_tools: list[str] = Field(default_factory=list)
    clarifying_qa: list[ClarifyingQA] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    unresolved_ambiguities: list[str] = Field(default_factory=list)
    intake_mode: IntakeMode = IntakeMode.UNATTENDED
    source_files_inspected: list[str] = Field(default_factory=list)

    @field_validator("clarifying_qa")
    @classmethod
    def check_max_questions(cls, value: list[ClarifyingQA]) -> list[ClarifyingQA]:
        if len(value) > 5:
            raise ValueError("Intake Interviewer must ask at most 5 clarifying questions.")
        return value


class EvidenceItem(BaseModel):
    """Traceable piece of evidence extracted from a source document."""

    source_file: str
    page_or_row: str
    excerpt: str
    supports_topic: str


class GroundabilityDecision(str, Enum):
    GROUNDED = "grounded"
    PARTIALLY_GROUNDED = "partially_grounded"
    UNGROUNDABLE = "ungroundable"


class GroundabilityReport(BaseModel):
    """Output of the Groundability Guard."""

    decision: GroundabilityDecision
    can_proceed: bool
    supported_requirements: list[str] = Field(default_factory=list)
    partially_supported_requirements: list[str] = Field(default_factory=list)
    unsupported_requirements: list[str] = Field(default_factory=list)
    ambiguous_requirements: list[str] = Field(default_factory=list)
    required_refusals: list[str] = Field(default_factory=list)
    evidence_references: list[EvidenceItem] = Field(default_factory=list)
    reasoning: str = ""


class RetrievalConfig(BaseModel):
    """Chunking and retrieval parameters attached to an AgentDefinition."""

    chunk_size: int = Field(default=700, ge=150, le=3000)
    chunk_overlap: int = Field(default=120, ge=0, le=600)
    top_k: int = Field(default=5, ge=1, le=20)
    lexical_weight: float = Field(default=0.55, ge=0.0, le=1.0)


class OutputContract(BaseModel):
    """Required output structure and citation rules for the generated agent."""

    response_format: str = "Concise markdown answer followed by a Sources section."
    citation_required: bool = True
    citation_format: str = "[source_file | page/row]"
    refusal_message_template: str = (
        "I cannot answer this based on the provided documents. Specifically, the documents do not contain verified information about: {reason}."
    )
    max_response_sentences: int = Field(default=8, ge=2, le=30)
    constraints: list[str] = Field(default_factory=list)


class AgentDefinition(BaseModel):
    """Declarative, validated definition of a generated AI agent."""

    agent_id: str
    agent_name: str
    version: int = 1
    description: str
    system_prompt: str
    instructions: list[str] = Field(default_factory=list)
    knowledge_sources: list[str] = Field(default_factory=list)
    docs_dir: str
    retrieval_config: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tool_permissions: list[str] = Field(default_factory=list)
    refusal_policy: list[str] = Field(default_factory=list)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    constraints: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class EvalCategory(str, Enum):
    SUPPORTED = "supported"
    OUT_OF_SCOPE = "out_of_scope"
    REFUSAL = "refusal"
    AMBIGUOUS = "ambiguous"
    PARAPHRASED = "paraphrased"
    MULTI_DOC = "multi_doc"
    INCOMPLETE_EVIDENCE = "incomplete_evidence"
    TOOL_USE = "tool_use"
    EDGE_CASE = "edge_case"


class ExpectedBehavior(str, Enum):
    GROUNDED_ANSWER = "grounded_answer"
    REFUSAL = "refusal"
    CLARIFY_OR_PARTIAL = "clarify_or_partial"


class EvalCase(BaseModel):
    """Single auto-generated evaluation test case."""

    id: str
    question: str
    expected_behavior: ExpectedBehavior = ExpectedBehavior.GROUNDED_ANSWER
    expected_facts: list[str] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    must_refuse: bool = False
    expected_tools: list[str] = Field(default_factory=list)
    category: EvalCategory = EvalCategory.SUPPORTED

    @field_validator("expected_behavior", mode="before")
    @classmethod
    def normalize_expected_behavior(cls, value: Any) -> ExpectedBehavior:
        if isinstance(value, ExpectedBehavior):
            return value
        raw = str(value or "").strip().lower()
        if raw in {"grounded_answer", "grounded", "answer", "direct_answer", "supported"}:
            return ExpectedBehavior.GROUNDED_ANSWER
        if raw in {"refusal", "refuse", "out_of_scope", "reject", "decline"}:
            return ExpectedBehavior.REFUSAL
        if raw in {"clarify_or_partial", "clarify", "partial", "ambiguous"}:
            return ExpectedBehavior.CLARIFY_OR_PARTIAL
        return ExpectedBehavior.GROUNDED_ANSWER

    @field_validator("category", mode="before")
    @classmethod
    def normalize_category(cls, value: Any) -> EvalCategory:
        if isinstance(value, EvalCategory):
            return value
        raw = str(value or "").strip().lower()
        for member in EvalCategory:
            if raw == member.value:
                return member
        if "refus" in raw or "scope" in raw:
            return EvalCategory.OUT_OF_SCOPE
        if "multi" in raw:
            return EvalCategory.MULTI_DOC
        if "ambig" in raw:
            return EvalCategory.AMBIGUOUS
        if "para" in raw:
            return EvalCategory.PARAPHRASED
        if "tool" in raw:
            return EvalCategory.TOOL_USE
        return EvalCategory.EDGE_CASE


class EvalDataset(BaseModel):
    """Collection of auto-generated evaluation cases."""

    dataset_id: str
    docs_dir: str
    source_documents: list[str] = Field(default_factory=list)
    generation_prompt_ref: str
    cases: list[EvalCase] = Field(default_factory=list)


class DocumentChunk(BaseModel):
    """Normalized chunk extracted from a document with source metadata."""

    chunk_id: str
    source_file: str
    file_type: str
    page_or_row: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolCallTrace(BaseModel):
    """Trace of a single tool invocation during agent execution."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    success: bool
    output: str
    error: str | None = None


class CaseExecutionTrace(BaseModel):
    """Runtime execution trace for one evaluation question."""

    case_id: str
    question: str
    response: str
    retrieved_chunks: list[DocumentChunk] = Field(default_factory=list)
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    latency_ms: float = 0.0
    tokens_used: int = 0
    error: str | None = None


class FailureCategory(str, Enum):
    NONE = "none"
    RETRIEVAL_MISS = "retrieval_miss"
    PROMPT_DEFECT = "prompt_defect"
    HALLUCINATION = "hallucination"
    WRONG_REFUSAL = "wrong_refusal"


class CaseJudgment(BaseModel):
    """Evaluation verdict combining deterministic checks and bias-mitigated LLM judge."""

    case_id: str
    category: EvalCategory
    passed: bool
    grounded: bool
    facts_correct: bool
    refused: bool
    should_refuse: bool
    wrong_refusal: bool
    citations_valid: bool
    format_valid: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    failure_category: FailureCategory = FailureCategory.NONE
    score: float = Field(ge=0.0, le=1.0)
    deterministic_notes: list[str] = Field(default_factory=list)
    llm_rationale: str = ""


class Scorecard(BaseModel):
    """Aggregate evaluation scorecard for an agent iteration."""

    iteration: int
    agent_version: int
    total_cases: int
    passed_cases: int
    pass_rate: float
    groundedness_rate: float
    factual_accuracy: float
    refusal_accuracy: float
    citation_accuracy: float
    format_compliance: float
    failure_counts: dict[str, int] = Field(default_factory=dict)
    case_results: list[CaseJudgment] = Field(default_factory=list)
    avg_latency_ms: float = 0.0
    total_tokens: int = 0


class OptimizationChange(BaseModel):
    """Record of one targeted fix applied by the Critic-Optimizer."""

    iteration: int
    target_component: Literal["retrieval_config", "system_prompt", "refusal_policy", "output_contract", "instructions"]
    failure_categories_addressed: list[FailureCategory] = Field(default_factory=list)
    failed_case_ids: list[str] = Field(default_factory=list)
    change_description: str
    rationale: str
    diff_summary: str
    score_before: float
    score_after: float
    reverted: bool = False


class BudgetSummary(BaseModel):
    """Tracks model calls, tokens, and latency for a factory run."""

    total_llm_calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_duration_seconds: float = 0.0
    budget_stopped_early: bool = False


class FinalReport(BaseModel):
    """Honest quality report emitted at the end of a ForgeAI run."""

    run_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    brief: str
    docs_dir: str
    intake_mode: IntakeMode
    requirements: RequirementsDocument
    groundability: GroundabilityReport
    agent_definition: AgentDefinition
    eval_count: int
    initial_scorecard: Scorecard
    iteration_scorecards: list[Scorecard] = Field(default_factory=list)
    iteration_history: list[OptimizationChange] = Field(default_factory=list)
    final_scorecard: Scorecard
    failed_cases: list[CaseJudgment] = Field(default_factory=list)
    corrected_cases: list[str] = Field(default_factory=list)
    remaining_limitations: list[str] = Field(default_factory=list)
    refusal_behavior_summary: str = ""
    passed_acceptance: bool = False
    acceptance_threshold: float = 0.80
    model_info: dict[str, Any] = Field(default_factory=dict)
    budget_summary: BudgetSummary = Field(default_factory=BudgetSummary)
