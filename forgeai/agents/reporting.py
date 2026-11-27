"""Honest Reporting agent compiling scorecards, diffs, remaining failures, and Markdown reports."""

from __future__ import annotations

from pathlib import Path

from forgeai.core.schemas import (
    AgentDefinition,
    BudgetSummary,
    FinalReport,
    GroundabilityReport,
    IntakeMode,
    OptimizationChange,
    RequirementsDocument,
    Scorecard,
)


class HonestReporter:
    """Produces transparent, evidence-backed quality reports without inflating scores."""

    def build_report(
        self,
        run_id: str,
        brief: str,
        docs_dir: Path,
        intake_mode: IntakeMode,
        requirements: RequirementsDocument,
        groundability: GroundabilityReport,
        final_agent: AgentDefinition,
        eval_count: int,
        scorecards: list[Scorecard],
        iteration_history: list[OptimizationChange],
        acceptance_threshold: float,
        model_info: dict[str, str],
        budget_summary: BudgetSummary,
    ) -> FinalReport:
        initial_sc = scorecards[0]
        # Select best non-reverted scorecard matching final_agent version
        final_sc = next(
            (sc for sc in reversed(scorecards) if sc.agent_version == final_agent.version),
            scorecards[-1],
        )

        initial_failed_ids = {c.case_id for c in initial_sc.case_results if not c.passed}
        final_failed = [c for c in final_sc.case_results if not c.passed]
        final_failed_ids = {c.case_id for c in final_failed}
        corrected_cases = sorted(initial_failed_ids - final_failed_ids)

        remaining_limitations: list[str] = []
        if groundability.unsupported_requirements:
            remaining_limitations.append(
                f"Unsupported brief topics moved to refusals: {', '.join(groundability.unsupported_requirements)}"
            )
        if groundability.ambiguous_requirements:
            remaining_limitations.append(
                f"Ambiguous requirements noted: {', '.join(groundability.ambiguous_requirements)}"
            )
        for cat, count in final_sc.failure_counts.items():
            if count > 0:
                remaining_limitations.append(f"{count} test case(s) still failed due to '{cat}'.")
        if not remaining_limitations and final_failed:
            remaining_limitations.append(f"{len(final_failed)} evaluation case(s) failed final checks.")

        refusal_cases = [c for c in final_sc.case_results if c.should_refuse]
        refused_correctly = sum(1 for c in refusal_cases if c.refused)
        wrong_refusals = sum(1 for c in final_sc.case_results if c.wrong_refusal)
        refusal_summary = (
            f"Correctly refused {refused_correctly}/{len(refusal_cases)} out-of-scope/unsupported cases; "
            f"false refusals on answerable cases: {wrong_refusals}."
        )

        passed_acceptance = final_sc.pass_rate >= acceptance_threshold and final_sc.total_cases >= 1

        return FinalReport(
            run_id=run_id,
            brief=brief,
            docs_dir=docs_dir.as_posix(),
            intake_mode=intake_mode,
            requirements=requirements,
            groundability=groundability,
            agent_definition=final_agent,
            eval_count=eval_count,
            initial_scorecard=initial_sc,
            iteration_scorecards=scorecards,
            iteration_history=iteration_history,
            final_scorecard=final_sc,
            failed_cases=final_failed,
            corrected_cases=corrected_cases,
            remaining_limitations=remaining_limitations,
            refusal_behavior_summary=refusal_summary,
            passed_acceptance=passed_acceptance,
            acceptance_threshold=acceptance_threshold,
            model_info=model_info,
            budget_summary=budget_summary,
        )

    def render_markdown(self, report: FinalReport) -> str:
        status_label = "PASS" if report.passed_acceptance else "FAIL"
        lines: list[str] = [
            f"# ForgeAI Quality Report: `{report.agent_definition.agent_name}` ({report.run_id})",
            "",
            f"- **Final Decision:** **{status_label}** (Pass Rate: `{report.final_scorecard.pass_rate * 100:.1f}%` vs Threshold `{report.acceptance_threshold * 100:.1f}%`)",
            f"- **Intake Mode:** `{report.intake_mode.value}`",
            f"- **Documents Directory:** `{report.docs_dir}`",
            f"- **Generated Eval Cases:** `{report.eval_count}`",
            f"- **Model Configuration:** `{report.model_info}`",
            "",
            "## 1. Brief & Requirements Summary",
            f"> {report.brief}",
            "",
            f"- **Purpose:** {report.requirements.agent_purpose}",
            f"- **Scope:** {report.requirements.scope}",
            f"- **Audience:** {report.requirements.audience} | **Tone:** {report.requirements.tone}",
            f"- **Must-Answer Topics:** {report.requirements.must_answer_topics}",
            f"- **Must-Refuse Topics:** {report.requirements.must_refuse_topics}",
            f"- **Assumptions Recorded:** {report.requirements.assumptions}",
            "",
            "## 2. Groundability Guard Results",
            f"- **Decision:** `{report.groundability.decision.value}` (Can Proceed: `{report.groundability.can_proceed}`)",
            f"- **Supported:** {report.groundability.supported_requirements}",
            f"- **Partially Supported:** {report.groundability.partially_supported_requirements}",
            f"- **Unsupported (Forced Refusal):** {report.groundability.unsupported_requirements}",
            f"- **Reasoning:** {report.groundability.reasoning}",
            "",
            "## 3. Generated Agent Definition Summary",
            f"- **Agent ID:** `{report.agent_definition.agent_id}` (Final Version: `v{report.agent_definition.version}`)",
            f"- **Authorized Tools:** `{report.agent_definition.tool_permissions}`",
            f"- **Knowledge Sources:** `{report.agent_definition.knowledge_sources}`",
            f"- **Retrieval Config:** `{report.agent_definition.retrieval_config.model_dump()}`",
            "",
            "## 4. Per-Iteration Scorecard",
            "",
            "| Iteration | Agent Ver | Pass Rate | Groundedness | Factual Acc | Refusal Acc | Citation Acc | Format |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        for sc in report.iteration_scorecards:
            lines.append(
                f"| {sc.iteration} | v{sc.agent_version} | {sc.pass_rate * 100:.1f}% ({sc.passed_cases}/{sc.total_cases}) | "
                f"{sc.groundedness_rate * 100:.1f}% | {sc.factual_accuracy * 100:.1f}% | "
                f"{sc.refusal_accuracy * 100:.1f}% | {sc.citation_accuracy * 100:.1f}% | {sc.format_compliance * 100:.1f}% |"
            )

        lines.extend(["", "## 5. Critic–Optimizer Iteration History"])
        if not report.iteration_history:
            lines.append("- No optimization iterations were needed or executed.")
        else:
            for ch in report.iteration_history:
                rev = " **(REVERTED due to score drop)**" if ch.reverted else ""
                lines.extend(
                    [
                        f"### Iteration {ch.iteration}: `{ch.target_component}`{rev}",
                        f"- **Score:** `{ch.score_before * 100:.1f}%` -> `{ch.score_after * 100:.1f}%`",
                        f"- **Failures Addressed:** {[f.value for f in ch.failure_categories_addressed]} on cases `{ch.failed_case_ids}`",
                        f"- **Change:** {ch.change_description}",
                        f"- **Rationale:** {ch.rationale}",
                        "",
                    ]
                )

        lines.extend(
            [
                "## 6. Refusal Behavior & Corrected Cases",
                f"- **Refusal Summary:** {report.refusal_behavior_summary}",
                f"- **Cases Fixed During Optimization:** `{report.corrected_cases}`",
                "",
                "## 7. What Still Fails & Remaining Limitations",
            ]
        )
        if not report.failed_cases:
            lines.append("- All evaluated cases passed on the final iteration.")
        else:
            for fc in report.failed_cases:
                lines.append(
                    f"- **{fc.case_id}** (`{fc.category.value}` | `{fc.failure_category.value}` | score `{fc.score}`): "
                    f"{fc.llm_rationale or '; '.join(fc.deterministic_notes)}"
                )

        if report.remaining_limitations:
            lines.append("")
            lines.append("### Explicit Limitations")
            for lim in report.remaining_limitations:
                lines.append(f"- {lim}")

        lines.extend(
            [
                "",
                "## 8. Budget & Resource Usage",
                f"- LLM Calls: `{report.budget_summary.total_llm_calls}` | "
                f"Total Tokens: `{report.budget_summary.total_tokens}` | "
                f"Duration: `{report.budget_summary.total_duration_seconds:.2f}s` | "
                f"Stopped Early: `{report.budget_summary.budget_stopped_early}`",
            ]
        )
        return "\n".join(lines) + "\n"
