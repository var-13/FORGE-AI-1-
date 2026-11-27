"""Executes an AgentRuntime across an EvalDataset and returns execution traces."""

from __future__ import annotations

from forgeai.core.runner import AgentRuntime
from forgeai.core.schemas import CaseExecutionTrace, EvalDataset


def run_evaluation_traces(runtime: AgentRuntime, dataset: EvalDataset) -> list[CaseExecutionTrace]:
    """Run every test case through AgentRuntime and record full trace."""
    traces: list[CaseExecutionTrace] = []
    for case in dataset.cases:
        trace = runtime.answer(case.question, case_id=case.id)
        traces.append(trace)
    return traces
