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


class _LLMBatchItemPayload(_LLMJudgePayload):
    case_id: str


class _LLMBatchJudgePayload(BaseModel):
    results: list[_LLMBatchItemPayload] = Field(default_factory=list)


class JudgeAgent:
    """Scores each eval case with deterministic guards against LLM-as-Judge biases."""

    def __init__(self, provider: LLMProvider, prompts_dir: Path = Path("prompts")) -> None:
        self.provider = provider
        self.prompts_dir = prompts_dir

    def _score_with_deterministic_guards(
        self,
        case: EvalCase,
        trace: CaseExecutionTrace,
        agent: AgentDefinition,
        llm_verdict: _LLMJudgePayload,
        det_refused: bool,
        det_fact_cov: float,
        det_citations_ok: bool,
        citation_issues: list[str],
        format_valid: bool,
        det_notes: list[str],
    ) -> CaseJudgment:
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
            facts_correct = llm_verdict.facts_correct and (
                det_fact_cov >= 0.35 if case.expected_facts else not refused
            )
            if case.expected_facts and det_fact_cov < 0.35:
                det_notes.append(f"Low deterministic key-fact overlap ({det_fact_cov:.2f}).")

            grounded = llm_verdict.grounded and not unsupported_claims and not refused
            citations_valid = det_citations_ok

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

    def _run_deterministic_prechecks(
        self,
        case: EvalCase,
        trace: CaseExecutionTrace,
        agent: AgentDefinition,
    ) -> tuple[bool, float, bool, list[str], bool, list[str]]:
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
        return det_refused, det_fact_cov, det_citations_ok, citation_issues, format_valid, det_notes

    def evaluate_case(
        self,
        case: EvalCase,
        trace: CaseExecutionTrace,
        agent: AgentDefinition,
    ) -> CaseJudgment:
        det_refused, det_fact_cov, det_citations_ok, citation_issues, format_valid, det_notes = (
            self._run_deterministic_prechecks(case, trace, agent)
        )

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

        return self._score_with_deterministic_guards(
            case, trace, agent, llm_verdict, det_refused, det_fact_cov, det_citations_ok, citation_issues, format_valid, det_notes
        )

    def evaluate_cases_batched(
        self,
        cases: list[EvalCase],
        trace_map: dict[str, CaseExecutionTrace],
        agent: AgentDefinition,
        batch_size: int = 4,
    ) -> list[CaseJudgment]:
        """Evaluate cases in batches of 3-4 with strict case_id validation and single-case fallback."""
        from forgeai.core.logging_utils import get_logger

        logger = get_logger("forgeai.judge")
        batch_size = max(1, min(4, batch_size))
        judgments_by_id: dict[str, CaseJudgment] = {}

        batch_prompt_path = self.prompts_dir / "judge/evaluate_batch.txt"
        use_batch = batch_size > 1 and batch_prompt_path.exists()

        total = len(cases)
        for start in range(0, total, batch_size):
            chunk_cases = cases[start : start + batch_size]
            prechecks = {
                c.id: self._run_deterministic_prechecks(c, trace_map[c.id], agent)
                for c in chunk_cases
            }

            verdict_map: dict[str, _LLMJudgePayload] = {}
            if use_batch and len(chunk_cases) > 1:
                batch_blocks: list[str] = []
                for c in chunk_cases:
                    tr = trace_map[c.id]
                    ret_txt = "\n".join(
                        f"  [{ch.source_file} | {ch.page_or_row}] {ch.text[:260]}"
                        for ch in tr.retrieved_chunks[:4]
                    )
                    tool_txt = "; ".join(f"{t.tool_name}: {t.output[:200]}" for t in tr.tool_calls)
                    batch_blocks.append(
                        f"=== CASE {c.id} ===\n"
                        f"Question: {c.question}\n"
                        f"must_refuse: {c.must_refuse} | expected_facts: {c.expected_facts} | expected_sources: {c.expected_sources}\n"
                        f"Retrieved:\n{ret_txt or '  None'}\n"
                        f"Tools: {tool_txt or 'None'}\n"
                        f"Agent Response: {tr.response[:600]}"
                    )
                try:
                    batch_sys = load_prompt("judge/evaluate_batch.txt", self.prompts_dir)
                    batch_out = self.provider.generate_json(
                        [
                            {"role": "system", "content": batch_sys},
                            {"role": "user", "content": "\n\n".join(batch_blocks)},
                        ],
                        schema=_LLMBatchJudgePayload,
                    )
                    expected_ids = {c.id for c in chunk_cases}
                    for item in batch_out.results:
                        if item.case_id in expected_ids and item.case_id not in verdict_map:
                            verdict_map[item.case_id] = item
                except Exception:
                    verdict_map = {}

            for c in chunk_cases:
                if c.id in verdict_map:
                    det_refused, det_fact_cov, det_citations_ok, citation_issues, format_valid, det_notes = prechecks[c.id]
                    judgments_by_id[c.id] = self._score_with_deterministic_guards(
                        c,
                        trace_map[c.id],
                        agent,
                        verdict_map[c.id],
                        det_refused,
                        det_fact_cov,
                        det_citations_ok,
                        citation_issues,
                        format_valid,
                        det_notes,
                    )
                else:
                    # Fallback to single-case Judge if batch omitted or failed for this case_id
                    judgments_by_id[c.id] = self.evaluate_case(c, trace_map[c.id], agent)

            done = min(total, start + len(chunk_cases))
            logger.info("Judged eval cases %d/%d", done, total)

        return [judgments_by_id[c.id] for c in cases]

    def evaluate_dataset(
        self,
        dataset: EvalDataset,
        traces: list[CaseExecutionTrace],
        agent: AgentDefinition,
        iteration: int = 0,
        batch_size: int = 4,
    ) -> Scorecard:
        trace_map = {t.case_id: t for t in traces}
        judgments = self.evaluate_cases_batched(
            cases=dataset.cases,
            trace_map=trace_map,
            agent=agent,
            batch_size=batch_size,
        )
        return compute_scorecard(
            iteration=iteration,
            agent_version=agent.version,
            judgments=judgments,
            traces=traces,
        )
