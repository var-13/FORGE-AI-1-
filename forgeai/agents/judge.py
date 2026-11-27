"""Bias-defended Hybrid Judge combining deterministic verification and local LLM-as-Judge."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from forgeai.core.prompt_loader import load_prompt
from forgeai.core.schemas import (
    AgentDefinition,
    CaseExecutionTrace,
    CaseJudgment,
    EvalCase,
    EvalDataset,
    FailureCategory,
    Scorecard,
)
from forgeai.evaluation.metrics import (
    check_format_compliance,
    detect_refusal,
    evidence_in_retrieved_chunks,
    key_fact_coverage,
    verify_citations,
)
from forgeai.evaluation.scorecard import compute_scorecard
from forgeai.providers.base import LLMProvider


class _LLMJudgePayload(BaseModel):
    grounded: bool
    facts_correct: bool
    refused: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    rationale: str = ""


class JudgeAgent:
    """Scores each eval case with deterministic guards against LLM-as-Judge biases."""

    def __init__(self, provider: LLMProvider, prompts_dir: Path = Path("prompts")) -> None:
        self.provider = provider
        self.prompts_dir = prompts_dir

    def evaluate_case(
        self,
        case: EvalCase,
        trace: CaseExecutionTrace,
        agent: AgentDefinition,
    ) -> CaseJudgment:
        det_notes: list[str] = []

        det_refused = detect_refusal(trace.response)
        det_fact_cov = key_fact_coverage(trace.response, case.expected_facts)
        det_citations_ok, citation_issues = verify_citations(
            trace.response,
            trace.retrieved_chunks,
            agent.knowledge_sources,
            citation_required=(agent.output_contract.citation_required and not case.must_refuse and not det_refused),
        )
        det_notes.extend(citation_issues)
        format_valid = check_format_compliance(
            trace.response, agent.output_contract, is_refusal=(case.must_refuse or det_refused)
        )
        if not format_valid:
            det_notes.append("Response violated output_contract formatting/length constraints.")

        retrieved_text = "\n".join(
            f"[{c.source_file} | {c.page_or_row}] {c.text[:400]}" for c in trace.retrieved_chunks
        )
        tool_text = "\n".join(
            f"Tool {t.tool_name} -> {t.output[:400]}" for t in trace.tool_calls
        )

        judge_prompt = load_prompt("judge/evaluate_case.txt", self.prompts_dir)
        user_msg = (
            f"Question: {case.question}\n"
            f"Category: {case.category.value}\n"
            f"must_refuse: {case.must_refuse}\n"
            f"expected_facts: {case.expected_facts}\n"
            f"expected_sources: {case.expected_sources}\n\n"
            f"Retrieved Chunks:\n{retrieved_text or 'None'}\n\n"
            f"Tool Outputs:\n{tool_text or 'None'}\n\n"
            f"Agent Response:\n{trace.response}"
        )

        llm_verdict = self.provider.generate_json(
            [
                {"role": "system", "content": judge_prompt},
                {"role": "user", "content": user_msg},
            ],
            schema=_LLMJudgePayload,
        )

        # Combine LLM verdict with deterministic checks (prevents self-preference/verbosity leniency)
        refused = det_refused or llm_verdict.refused
        wrong_refusal = refused and not case.must_refuse
        unsupported_claims = list(llm_verdict.unsupported_claims)
        if any("Cited nonexistent" in issue or "Cited unretrieved" in issue for issue in citation_issues):
            unsupported_claims.extend(citation_issues)

        if case.must_refuse:
            facts_correct = refused and not unsupported_claims
            grounded = refused and not unsupported_claims
            citations_valid = not any("Cited nonexistent" in i or "Cited unretrieved" in i for i in citation_issues)
        else:
            # Deterministic guard: if key facts are completely absent (<0.35), don't accept optimistic LLM pass
            facts_correct = llm_verdict.facts_correct and (
                det_fact_cov >= 0.35 if case.expected_facts else not refused
            )
            if case.expected_facts and det_fact_cov < 0.35:
                det_notes.append(f"Low deterministic key-fact overlap ({det_fact_cov:.2f}).")

            grounded = llm_verdict.grounded and not unsupported_claims and not refused
            citations_valid = det_citations_ok

        # Classify failure deterministically
        passed = grounded and facts_correct and (refused == case.must_refuse) and citations_valid and format_valid
        if passed:
            failure_category = FailureCategory.NONE
        elif wrong_refusal:
            failure_category = FailureCategory.WRONG_REFUSAL
        elif (case.must_refuse and not refused) or bool(unsupported_claims) or not grounded:
            failure_category = FailureCategory.HALLUCINATION
        elif not evidence_in_retrieved_chunks(case.expected_facts, case.expected_sources, trace.retrieved_chunks) and not trace.tool_calls:
            failure_category = FailureCategory.RETRIEVAL_MISS
        else:
            failure_category = FailureCategory.PROMPT_DEFECT

        # Granular score for progress tracking
        checks = [grounded, facts_correct, (refused == case.must_refuse), citations_valid, format_valid]
        score = round(sum(1 for c in checks if c) / len(checks), 4)

        return CaseJudgment(
            case_id=case.id,
            category=case.category,
            passed=passed,
            grounded=grounded,
            facts_correct=facts_correct,
            refused=refused,
            should_refuse=case.must_refuse,
            wrong_refusal=wrong_refusal,
            citations_valid=citations_valid,
            format_valid=format_valid,
            unsupported_claims=unsupported_claims,
            failure_category=failure_category,
            score=score,
            deterministic_notes=det_notes,
            llm_rationale=llm_verdict.rationale,
        )

    def evaluate_dataset(
        self,
        dataset: EvalDataset,
        traces: list[CaseExecutionTrace],
        agent: AgentDefinition,
        iteration: int = 0,
    ) -> Scorecard:
        from forgeai.core.logging_utils import get_logger

        logger = get_logger("forgeai.judge")
        trace_map = {t.case_id: t for t in traces}
        judgments: list[CaseJudgment] = []
        total = len(dataset.cases)
        for idx, case in enumerate(dataset.cases, start=1):
            trace = trace_map[case.id]
            judgments.append(self.evaluate_case(case, trace, agent))
            if idx % 5 == 0 or idx == total:
                logger.info("Judged eval case %d/%d (%s)", idx, total, case.id)
        return compute_scorecard(
            iteration=iteration,
            agent_version=agent.version,
            judgments=judgments,
            traces=traces,
        )
