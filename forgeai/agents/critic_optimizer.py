"""Targeted Critic-Optimizer loop (maximum 3 iterations, no full regeneration)."""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from forgeai.agents.judge import JudgeAgent
from forgeai.core.exceptions import BudgetExceededError
from forgeai.core.prompt_loader import load_prompt
from forgeai.core.registry import ToolRegistry
from forgeai.core.runner import AgentRuntime
from forgeai.core.schemas import (
    AgentDefinition,
    CaseExecutionTrace,
    EvalDataset,
    FailureCategory,
    OptimizationChange,
    OutputContract,
    RetrievalConfig,
    Scorecard,
)
from forgeai.evaluation.evaluator import run_evaluation_traces
from forgeai.providers.base import LLMProvider


class _CriticPatchPayload(BaseModel):
    target_component: Literal[
        "retrieval_config", "system_prompt", "refusal_policy", "output_contract", "instructions"
    ]
    failure_categories_addressed: list[FailureCategory] = Field(default_factory=list)
    change_description: str
    rationale: str
    patched_retrieval_config: RetrievalConfig | None = None
    patched_system_prompt: str | None = None
    patched_refusal_policy: list[str] | None = None
    patched_instructions: list[str] | None = None
    patched_output_contract: OutputContract | None = None


def _compute_diff_summary(before_text: str, after_text: str) -> str:
    diff_lines = list(
        difflib.unified_diff(
            before_text.splitlines(),
            after_text.splitlines(),
            fromfile="before",
            tofile="after",
            lineterm="",
        )
    )
    if not diff_lines:
        return "No textual change."
    return "\n".join(diff_lines[:24])


def _apply_targeted_patch(
    agent: AgentDefinition,
    patch: _CriticPatchPayload,
) -> tuple[AgentDefinition, str]:
    """Apply a surgical patch to a single component of AgentDefinition."""
    target = patch.target_component
    updated = agent.model_copy(deep=True)
    updated.version = agent.version + 1

    if target == "retrieval_config" and patch.patched_retrieval_config is not None:
        before = agent.retrieval_config.model_dump_json(indent=2)
        updated.retrieval_config = patch.patched_retrieval_config
        after = updated.retrieval_config.model_dump_json(indent=2)
        return updated, _compute_diff_summary(before, after)

    if target == "system_prompt" and patch.patched_system_prompt:
        before = agent.system_prompt
        updated.system_prompt = patch.patched_system_prompt.strip()
        return updated, _compute_diff_summary(before, updated.system_prompt)

    if target == "refusal_policy" and patch.patched_refusal_policy is not None:
        before = "\n".join(agent.refusal_policy)
        updated.refusal_policy = [r.strip() for r in patch.patched_refusal_policy if r.strip()]
        after = "\n".join(updated.refusal_policy)
        return updated, _compute_diff_summary(before, after)

    if target == "instructions" and patch.patched_instructions is not None:
        before = "\n".join(agent.instructions)
        updated.instructions = [i.strip() for i in patch.patched_instructions if i.strip()]
        after = "\n".join(updated.instructions)
        return updated, _compute_diff_summary(before, after)

    if target == "output_contract" and patch.patched_output_contract is not None:
        before = agent.output_contract.model_dump_json(indent=2)
        updated.output_contract = patch.patched_output_contract
        after = updated.output_contract.model_dump_json(indent=2)
        return updated, _compute_diff_summary(before, after)

    # Fallback targeted adjustment when small model omits patched field
    dominant = (
        patch.failure_categories_addressed[0]
        if patch.failure_categories_addressed
        else FailureCategory.PROMPT_DEFECT
    )
    if dominant == FailureCategory.RETRIEVAL_MISS:
        before = agent.retrieval_config.model_dump_json(indent=2)
        updated.retrieval_config = RetrievalConfig(
            chunk_size=agent.retrieval_config.chunk_size,
            chunk_overlap=min(300, agent.retrieval_config.chunk_overlap + 40),
            top_k=min(12, agent.retrieval_config.top_k + 2),
            lexical_weight=agent.retrieval_config.lexical_weight,
        )
        return updated, _compute_diff_summary(before, updated.retrieval_config.model_dump_json(indent=2))

    before = agent.system_prompt
    updated.system_prompt = (
        agent.system_prompt.rstrip()
        + f"\n\n[Targeted Improvement v{updated.version}]: {patch.change_description}"
    )
    return updated, _compute_diff_summary(before, updated.system_prompt)


class CriticOptimizer:
    """Runs up to 3 targeted optimization iterations without full agent regeneration."""

    def __init__(
        self,
        critic_provider: LLMProvider,
        runtime_provider: LLMProvider,
        judge: JudgeAgent,
        tool_registry: ToolRegistry | None = None,
        prompts_dir: Path = Path("prompts"),
        max_iterations: int = 3,
        acceptance_threshold: float = 0.80,
    ) -> None:
        self.critic_provider = critic_provider
        self.runtime_provider = runtime_provider
        self.judge = judge
        self.tool_registry = tool_registry or ToolRegistry()
        self.prompts_dir = prompts_dir
        self.max_iterations = min(3, max(1, max_iterations))
        self.acceptance_threshold = acceptance_threshold

    def optimize(
        self,
        initial_agent: AgentDefinition,
        dataset: EvalDataset,
        initial_scorecard: Scorecard,
        initial_traces: list[CaseExecutionTrace],
        versions_dir: Path | None = None,
    ) -> tuple[AgentDefinition, list[Scorecard], list[OptimizationChange], bool]:
        """Iteratively apply targeted fixes up to 3 iterations."""
        current_agent = initial_agent
        current_scorecard = initial_scorecard
        current_traces = initial_traces

        scorecards: list[Scorecard] = [initial_scorecard]
        history: list[OptimizationChange] = []
        budget_stopped = False

        if versions_dir is not None:
            versions_dir.mkdir(parents=True, exist_ok=True)
            (versions_dir / f"{initial_agent.agent_id}_v{initial_agent.version}.json").write_text(
                initial_agent.model_dump_json(indent=2), encoding="utf-8"
            )
            import json as _json
            (versions_dir / "traces_iter_0.json").write_text(
                _json.dumps([t.model_dump() for t in initial_traces], indent=2), encoding="utf-8"
            )

        for iteration in range(1, self.max_iterations + 1):
            failed = [c for c in current_scorecard.case_results if not c.passed]
            if not failed or current_scorecard.pass_rate >= self.acceptance_threshold:
                break

            failed_ids = {f.case_id for f in failed}
            targeted_cases = [c for c in dataset.cases if c.id in failed_ids]

            try:
                patch = self._propose_patch(current_agent, current_scorecard, current_traces, dataset)
                candidate_agent, diff_summary = _apply_targeted_patch(current_agent, patch)

                runtime = AgentRuntime(
                    definition=candidate_agent,
                    provider=self.runtime_provider,
                    tool_registry=self.tool_registry,
                )
                targeted_traces = [runtime.answer(c.question, case_id=c.id) for c in targeted_cases]
                targeted_trace_map = {t.case_id: t for t in targeted_traces}
                targeted_judgments = self.judge.evaluate_cases_batched(
                    cases=targeted_cases,
                    trace_map=targeted_trace_map,
                    agent=candidate_agent,
                    batch_size=4,
                )
                targeted_judgment_map = {j.case_id: j for j in targeted_judgments}

                # Merge targeted re-evaluation with cached passing results from current_scorecard
                prev_trace_map = {t.case_id: t for t in current_traces}
                prev_judgment_map = {j.case_id: j for j in current_scorecard.case_results}
                merged_traces = [targeted_trace_map.get(c.id, prev_trace_map[c.id]) for c in dataset.cases]
                merged_judgments = [targeted_judgment_map.get(c.id, prev_judgment_map[c.id]) for c in dataset.cases]

                from forgeai.evaluation.scorecard import compute_scorecard

                new_scorecard = compute_scorecard(
                    iteration=iteration,
                    agent_version=candidate_agent.version,
                    judgments=merged_judgments,
                    traces=merged_traces,
                )
            except BudgetExceededError:
                budget_stopped = True
                break

            score_before = current_scorecard.pass_rate
            score_after = new_scorecard.pass_rate
            reverted = score_after < score_before

            change = OptimizationChange(
                iteration=iteration,
                target_component=patch.target_component,
                failure_categories_addressed=patch.failure_categories_addressed,
                failed_case_ids=[f.case_id for f in failed],
                change_description=patch.change_description,
                rationale=patch.rationale,
                diff_summary=diff_summary,
                score_before=score_before,
                score_after=score_after,
                reverted=reverted,
            )
            history.append(change)
            scorecards.append(new_scorecard)

            if versions_dir is not None:
                (versions_dir / f"{candidate_agent.agent_id}_v{candidate_agent.version}.json").write_text(
                    candidate_agent.model_dump_json(indent=2), encoding="utf-8"
                )
                import json as _json

                (versions_dir / f"traces_iter_{iteration}.json").write_text(
                    _json.dumps([t.model_dump() for t in merged_traces], indent=2), encoding="utf-8"
                )

            if not reverted:
                current_agent = candidate_agent
                current_scorecard = new_scorecard
                current_traces = merged_traces

        # Complete final regression evaluation across ALL cases if optimization modified the agent
        if current_agent.version != initial_agent.version and not budget_stopped:
            try:
                final_runtime = AgentRuntime(
                    definition=current_agent,
                    provider=self.runtime_provider,
                    tool_registry=self.tool_registry,
                )
                full_traces = run_evaluation_traces(final_runtime, dataset)
                full_scorecard = self.judge.evaluate_dataset(
                    dataset=dataset,
                    traces=full_traces,
                    agent=current_agent,
                    iteration=len(history),
                    batch_size=4,
                )
                if full_scorecard.pass_rate < initial_scorecard.pass_rate:
                    current_agent = initial_agent
                    scorecards.append(initial_scorecard)
                else:
                    scorecards[-1] = full_scorecard
                    if versions_dir is not None:
                        import json as _json

                        (versions_dir / f"traces_iter_{len(history)}.json").write_text(
                            _json.dumps([t.model_dump() for t in full_traces], indent=2), encoding="utf-8"
                        )
            except BudgetExceededError:
                budget_stopped = True

        return current_agent, scorecards, history, budget_stopped

    def _propose_patch(
        self,
        agent: AgentDefinition,
        scorecard: Scorecard,
        traces: list[CaseExecutionTrace],
        dataset: EvalDataset,
    ) -> _CriticPatchPayload:
        case_map = {c.id: c for c in dataset.cases}
        trace_map = {t.case_id: t for t in traces}
        failed = [j for j in scorecard.case_results if not j.passed]

        failure_blocks: list[str] = []
        for j in failed[:6]:
            case = case_map.get(j.case_id)
            trace = trace_map.get(j.case_id)
            chunks_meta = (
                ", ".join(f"{c.source_file}|{c.page_or_row}" for c in trace.retrieved_chunks)
                if trace
                else "none"
            )
            failure_blocks.append(
                f"- Case {j.case_id} ({j.category.value}) | Failure: {j.failure_category.value}\n"
                f"  Question: {case.question if case else ''}\n"
                f"  must_refuse={j.should_refuse}, refused={j.refused}, grounded={j.grounded}, "
                f"facts_correct={j.facts_correct}, citations_valid={j.citations_valid}\n"
                f"  Expected sources: {case.expected_sources if case else []} | Retrieved: [{chunks_meta}]\n"
                f"  Response snippet: {(trace.response[:180] if trace else '')}\n"
                f"  Judge rationale: {j.llm_rationale} | Notes: {j.deterministic_notes}"
            )

        system_prompt = load_prompt("critic/diagnose_and_patch.txt", self.prompts_dir)
        user_msg = (
            f"Current AgentDefinition (v{agent.version}):\n{agent.model_dump_json(indent=2)}\n\n"
            f"Scorecard Summary: pass_rate={scorecard.pass_rate}, "
            f"failure_counts={scorecard.failure_counts}\n\n"
            f"Failed Cases ({len(failed)} total):\n" + "\n".join(failure_blocks)
        )

        return self.critic_provider.generate_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
            schema=_CriticPatchPayload,
        )
