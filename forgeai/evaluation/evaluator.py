"""Executes an AgentRuntime across an EvalDataset and returns execution traces."""

from __future__ import annotations

from forgeai.core.logging_utils import get_logger
from forgeai.core.runner import AgentRuntime
from forgeai.core.schemas import CaseExecutionTrace, EvalDataset

_logger = get_logger("forgeai.evaluator")


def run_evaluation_traces(runtime: AgentRuntime, dataset: EvalDataset) -> list[CaseExecutionTrace]:
    """Run every test case through AgentRuntime and record full trace."""
    traces: list[CaseExecutionTrace] = []
    total = len(dataset.cases)
    for idx, case in enumerate(dataset.cases, start=1):
        trace = runtime.answer(case.question, case_id=case.id)
        traces.append(trace)
        if idx % 5 == 0 or idx == total:
            _logger.info("Executed eval case %d/%d (%s)", idx, total, case.id)
    return traces
