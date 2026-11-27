"""End-to-end ForgeAI pipeline orchestrator."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from forgeai.agents.critic_optimizer import CriticOptimizer
from forgeai.agents.eval_generator import EvalGenerator
from forgeai.agents.generator import AgentGenerator
from forgeai.agents.groundability import GroundabilityGuard
from forgeai.agents.intake import IntakeInterviewer
from forgeai.agents.judge import JudgeAgent
from forgeai.agents.reporting import HonestReporter
from forgeai.config import ForgeAIConfig
from forgeai.core.exceptions import UngroundableBriefError
from forgeai.core.logging_utils import EventLogger, get_logger
from forgeai.core.registry import AgentRegistry, ToolRegistry
from forgeai.core.runner import AgentRuntime
from forgeai.core.schemas import (
    BudgetSummary,
    FinalReport,
    GroundabilityReport,
    IntakeMode,
)
from forgeai.evaluation.evaluator import run_evaluation_traces
from forgeai.providers.base import LLMProvider, UsageTracker
from forgeai.providers.factory import create_provider, ensure_provider_ready


class PipelineOrchestrator:
    """Coordinates all ForgeAI stages from brief + docs to tested, reported runnable agent."""

    def __init__(
        self,
        cfg: ForgeAIConfig,
        gen_provider: LLMProvider | None = None,
        judge_provider: LLMProvider | None = None,
        tool_registry: ToolRegistry | None = None,
    ) -> None:
        self.cfg = cfg
        self.tracker = UsageTracker(
            max_calls=cfg.pipeline.max_llm_calls_budget,
            max_tokens=cfg.pipeline.max_tokens_budget,
        )
        self.gen_provider = gen_provider or create_provider(cfg, role="generator", tracker=self.tracker)
        self.judge_provider = judge_provider or create_provider(cfg, role="judge", tracker=self.tracker)
        self.tool_registry = tool_registry or ToolRegistry()
        self.agent_registry = AgentRegistry(self.tool_registry, cfg.paths.generated_dir)

    def run(
        self,
        brief_path: Path,
        docs_dir: Path,
        mode: IntakeMode = IntakeMode.UNATTENDED,
        run_id: str | None = None,
        ask_fn: Callable[[str], str] | None = None,
        verify_health: bool = True,
        precomputed_requirements: Any | None = None,
        precomputed_groundability: GroundabilityReport | None = None,
        progress_callback: Callable[[str, str, str], None] | None = None,
    ) -> tuple[FinalReport, dict[str, Path]]:
        t_start = time.perf_counter()
        resolved_run_id = run_id or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")

        def _emit(stage: str, status: str, message: str) -> None:
            if progress_callback is not None:
                progress_callback(stage, status, message)

        if verify_health:
            ensure_provider_ready(self.gen_provider)
            if self.judge_provider is not self.gen_provider:
                ensure_provider_ready(self.judge_provider)

        brief = brief_path.read_text(encoding="utf-8").strip()

        paths = self.cfg.paths
        for d in (paths.generated_dir, paths.evaluations_dir, paths.reports_dir, paths.logs_dir):
            d.mkdir(parents=True, exist_ok=True)

        log_file = paths.logs_dir / f"{resolved_run_id}.log"
        logger = get_logger("forgeai.orchestrator", log_file=log_file)
        events = EventLogger(paths.logs_dir / f"{resolved_run_id}_events.jsonl")

        logger.info("Starting ForgeAI run %s (mode=%s, docs=%s)", resolved_run_id, mode.value, docs_dir)
        events.log("run_started", {"run_id": resolved_run_id, "mode": mode.value, "docs_dir": str(docs_dir)})
        _emit("ingestion", "completed", "Documents discovered and ready.")

        req_path = paths.generated_dir / f"{resolved_run_id}_requirements.json"
        if precomputed_requirements is not None:
            requirements = precomputed_requirements
            req_path.write_text(requirements.model_dump_json(indent=2), encoding="utf-8")
            _emit("requirements", "completed", "Using human-approved requirements specification.")
        else:
            # Stage 1: Intake Interviewer
            logger.info("Stage 1/7: Intake Interviewer...")
            _emit("requirements", "running", "Extracting structured requirements...")
            intake = IntakeInterviewer(
                provider=self.gen_provider,
                tool_registry=self.tool_registry,
                prompts_dir=paths.prompts_dir,
                max_questions=self.cfg.pipeline.max_intake_questions,
            )
            requirements = intake.run(brief=brief, docs_dir=docs_dir, mode=mode, ask_fn=ask_fn)
            req_path.write_text(requirements.model_dump_json(indent=2), encoding="utf-8")
            events.log("intake_completed", {"requirements_path": str(req_path)})
            _emit("requirements", "completed", "Requirements extracted.")

        guard_path = paths.generated_dir / f"{resolved_run_id}_groundability.json"
        if precomputed_groundability is not None:
            groundability = precomputed_groundability
            guard_path.write_text(groundability.model_dump_json(indent=2), encoding="utf-8")
            _emit("groundability", "completed", f"Groundability verified ({groundability.decision.value}).")
        else:
            # Stage 2: Groundability Guard
            logger.info("Stage 2/7: Groundability Guard...")
            _emit("groundability", "running", "Verifying requirements against document evidence...")
            guard = GroundabilityGuard(provider=self.gen_provider, prompts_dir=paths.prompts_dir)
            groundability, requirements = guard.evaluate(requirements=requirements, docs_dir=docs_dir)
            guard_path.write_text(groundability.model_dump_json(indent=2), encoding="utf-8")
            req_path.write_text(requirements.model_dump_json(indent=2), encoding="utf-8")
            events.log(
                "groundability_completed",
                {"decision": groundability.decision.value, "can_proceed": groundability.can_proceed},
            )
            _emit("groundability", "completed", f"Groundability: {groundability.decision.value}.")

        if not groundability.can_proceed:
            _emit("groundability", "failed", groundability.reasoning)
            raise UngroundableBriefError(
                f"Groundability Guard halted run '{resolved_run_id}': {groundability.reasoning} "
                f"(Report saved to {guard_path})"
            )

        # Stage 3: Agent Generator
        logger.info("Stage 3/7: Agent Generator...")
        _emit("agent_gen", "running", "Synthesizing declarative agent definition...")
        generator = AgentGenerator(
            provider=self.gen_provider,
            tool_registry=self.tool_registry,
            agent_registry=self.agent_registry,
            prompts_dir=paths.prompts_dir,
        )
        agent_v1 = generator.generate(
            requirements=requirements,
            groundability=groundability,
            docs_dir=docs_dir,
            agent_id=f"{resolved_run_id}_agent",
        )
        events.log("agent_generated", {"agent_id": agent_v1.agent_id, "tools": agent_v1.tool_permissions})
        _emit("agent_gen", "completed", f"Generated {agent_v1.agent_name} (tools: {agent_v1.tool_permissions or ['none']}).")

        # Stage 4: Eval Generator
        logger.info("Stage 4/7: Eval Generator (>=%d cases)...", self.cfg.pipeline.min_eval_cases)
        _emit("eval_gen", "running", f"Generating >={self.cfg.pipeline.min_eval_cases} document-backed test cases...")
        eval_gen = EvalGenerator(
            provider=self.gen_provider,
            prompts_dir=paths.prompts_dir,
            min_cases=self.cfg.pipeline.min_eval_cases,
        )
        dataset = eval_gen.generate(
            docs_dir=docs_dir,
            requirements=requirements,
            agent=agent_v1,
            dataset_id=f"{resolved_run_id}_evals",
        )
        eval_path = paths.evaluations_dir / f"{resolved_run_id}_eval_dataset.json"
        eval_path.write_text(dataset.model_dump_json(indent=2), encoding="utf-8")
        events.log("evals_generated", {"count": len(dataset.cases), "path": str(eval_path)})
        _emit("eval_gen", "completed", f"Generated {len(dataset.cases)} evaluation test cases.")

        # Stage 5: Initial Evaluation + Judge
        logger.info("Stage 5/7: Initial Evaluation & Judge (%d cases)...", len(dataset.cases))
        _emit("initial_judge", "running", f"Running initial evaluation and Judge on {len(dataset.cases)} cases...")
        judge = JudgeAgent(provider=self.judge_provider, prompts_dir=paths.prompts_dir)
        runtime_v1 = AgentRuntime(
            definition=agent_v1,
            provider=self.gen_provider,
            tool_registry=self.tool_registry,
        )
        traces_v1 = run_evaluation_traces(runtime_v1, dataset)
        scorecard_v1 = judge.evaluate_dataset(dataset=dataset, traces=traces_v1, agent=agent_v1, iteration=0)
        events.log("initial_eval_completed", {"pass_rate": scorecard_v1.pass_rate})
        _emit("initial_judge", "completed", f"Initial pass rate: {scorecard_v1.pass_rate * 100:.1f}%.")

        # Stage 6: Critic-Optimizer Loop (max 3 iterations)
        logger.info("Stage 6/7: Critic-Optimizer Loop (initial pass_rate=%.1f%%)...", scorecard_v1.pass_rate * 100)
        _emit("critic_opt", "running", "Diagnosing failures and applying targeted fixes (max 3 iterations)...")
        versions_dir = paths.generated_dir / f"{resolved_run_id}_versions"
        optimizer = CriticOptimizer(
            critic_provider=self.gen_provider,
            runtime_provider=self.gen_provider,
            judge=judge,
            tool_registry=self.tool_registry,
            prompts_dir=paths.prompts_dir,
            max_iterations=self.cfg.pipeline.max_optimization_iterations,
            acceptance_threshold=self.cfg.pipeline.acceptance_threshold,
        )
        final_agent, scorecards, iteration_history, budget_stopped = optimizer.optimize(
            initial_agent=agent_v1,
            dataset=dataset,
            initial_scorecard=scorecard_v1,
            initial_traces=traces_v1,
            versions_dir=versions_dir,
        )
        _emit("critic_opt", "completed", f"Completed {len(iteration_history)} optimization iteration(s).")
        final_sc = scorecards[-1]
        _emit("final_eval", "completed", f"Final pass rate: {final_sc.pass_rate * 100:.1f}%.")

        final_agent_path = self.agent_registry.register(
            final_agent, save_path=paths.generated_dir / f"{resolved_run_id}_agent.json"
        )
        scorecards_path = paths.evaluations_dir / f"{resolved_run_id}_scorecards.json"
        scorecards_path.write_text(
            json.dumps([sc.model_dump() for sc in scorecards], indent=2), encoding="utf-8"
        )
        history_path = paths.evaluations_dir / f"{resolved_run_id}_iteration_history.json"
        history_path.write_text(
            json.dumps([h.model_dump() for h in iteration_history], indent=2), encoding="utf-8"
        )
        traces_path = paths.evaluations_dir / f"{resolved_run_id}_traces.json"
        best_iter = max(
            (sc.iteration for sc in scorecards if sc.agent_version == final_agent.version),
            default=0,
        )
        iter_trace_file = versions_dir / f"traces_iter_{best_iter}.json"
        if iter_trace_file.exists():
            traces_path.write_text(iter_trace_file.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            traces_path.write_text(
                json.dumps([t.model_dump() for t in traces_v1], indent=2), encoding="utf-8"
            )

        # Stage 7: Honest Reporting
        _emit("reporting", "running", "Compiling honest quality report...")
        duration_sec = time.perf_counter() - t_start
        trackers = (
            [self.gen_provider.tracker]
            if self.gen_provider.tracker is self.judge_provider.tracker
            else [self.gen_provider.tracker, self.judge_provider.tracker]
        )
        budget_summary = BudgetSummary(
            total_llm_calls=sum(t.total_calls for t in trackers),
            total_prompt_tokens=sum(t.prompt_tokens for t in trackers),
            total_completion_tokens=sum(t.completion_tokens for t in trackers),
            total_tokens=sum(t.total_tokens for t in trackers),
            total_duration_seconds=round(duration_sec, 2),
            budget_stopped_early=budget_stopped,
        )

        reporter = HonestReporter()
        report = reporter.build_report(
            run_id=resolved_run_id,
            brief=brief,
            docs_dir=docs_dir,
            intake_mode=mode,
            requirements=requirements,
            groundability=groundability,
            final_agent=final_agent,
            eval_count=len(dataset.cases),
            scorecards=scorecards,
            iteration_history=iteration_history,
            acceptance_threshold=self.cfg.pipeline.acceptance_threshold,
            model_info={
                "provider": self.gen_provider.provider_name,
                "generator_model": self.gen_provider.model,
                "judge_model": self.judge_provider.model,
            },
            budget_summary=budget_summary,
        )

        report_json_path = paths.reports_dir / f"{resolved_run_id}_report.json"
        report_md_path = paths.reports_dir / f"{resolved_run_id}_report.md"
        report_json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        report_md_path.write_text(reporter.render_markdown(report), encoding="utf-8")
        events.log("run_completed", {"passed_acceptance": report.passed_acceptance, "report": str(report_md_path)})
        _emit("reporting", "completed", f"Honest report ready ({report.final_scorecard.pass_rate * 100:.1f}%).")

        artifact_paths = {
            "requirements": req_path,
            "groundability": guard_path,
            "agent": final_agent_path,
            "eval_dataset": eval_path,
            "scorecards": scorecards_path,
            "iteration_history": history_path,
            "report_json": report_json_path,
            "report_md": report_md_path,
            "log": log_file,
        }
        return report, artifact_paths
