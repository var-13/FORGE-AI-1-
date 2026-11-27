"""Aggregates CaseJudgments and execution traces into an iteration Scorecard."""

from __future__ import annotations

from forgeai.core.schemas import (
    CaseExecutionTrace,
    CaseJudgment,
    FailureCategory,
    Scorecard,
)


def compute_scorecard(
    iteration: int,
    agent_version: int,
    judgments: list[CaseJudgment],
    traces: list[CaseExecutionTrace],
) -> Scorecard:
    total = len(judgments)
    if total == 0:
        return Scorecard(
            iteration=iteration,
            agent_version=agent_version,
            total_cases=0,
            passed_cases=0,
            pass_rate=0.0,
            groundedness_rate=0.0,
            factual_accuracy=0.0,
            refusal_accuracy=0.0,
            citation_accuracy=0.0,
            format_compliance=0.0,
            failure_counts={},
            case_results=[],
        )

    passed_cases = sum(1 for j in judgments if j.passed)
    grounded_count = sum(1 for j in judgments if j.grounded)
    facts_count = sum(1 for j in judgments if j.facts_correct)
    refusal_correct_count = sum(1 for j in judgments if j.refused == j.should_refuse)
    citation_count = sum(1 for j in judgments if j.citations_valid)
    format_count = sum(1 for j in judgments if j.format_valid)

    failure_counts: dict[str, int] = {cat.value: 0 for cat in FailureCategory if cat != FailureCategory.NONE}
    for j in judgments:
        if j.failure_category != FailureCategory.NONE:
            failure_counts[j.failure_category.value] = failure_counts.get(j.failure_category.value, 0) + 1

    avg_latency = sum(t.latency_ms for t in traces) / len(traces) if traces else 0.0
    total_tokens = sum(t.tokens_used for t in traces)

    return Scorecard(
        iteration=iteration,
        agent_version=agent_version,
        total_cases=total,
        passed_cases=passed_cases,
        pass_rate=round(passed_cases / total, 4),
        groundedness_rate=round(grounded_count / total, 4),
        factual_accuracy=round(facts_count / total, 4),
        refusal_accuracy=round(refusal_correct_count / total, 4),
        citation_accuracy=round(citation_count / total, 4),
        format_compliance=round(format_count / total, 4),
        failure_counts=failure_counts,
        case_results=judgments,
        avg_latency_ms=round(avg_latency, 2),
        total_tokens=total_tokens,
    )
