"""Service layer integrating ForgeAI's real backend pipeline with the FastAPI web server."""

from __future__ import annotations

import json
import os
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Any

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from forgeai.agents.groundability import GroundabilityGuard
from forgeai.agents.intake import IntakeInterviewer
from forgeai.config import ForgeAIConfig, load_config
from forgeai.core.exceptions import ForgeAIError, ModelUnavailableError, UngroundableBriefError
from forgeai.core.orchestrator import PipelineOrchestrator
from forgeai.core.registry import AgentRegistry, ToolRegistry
from forgeai.core.runner import AgentRuntime
from forgeai.core.schemas import (
    ClarifyingQA,
    GroundabilityReport,
    IntakeMode,
    RequirementsDocument,
)
from forgeai.evaluation.metrics import detect_refusal
from forgeai.providers.factory import create_provider, ensure_provider_ready
from forgeai.web.db import WebDatabase
from forgeai.web.security import (
    MAX_PROJECT_UPLOAD_BYTES,
    MAX_UPLOAD_FILE_BYTES,
    UploadValidationError,
    mask_secret,
    resolve_safe_path,
    sanitize_filename,
    sanitize_log_text,
)

_CITATION_RE = re.compile(r"\[([^\[\]]+\.(?:pdf|csv|txt|md|docx)\s*\|[^\[\]]+)\]", re.IGNORECASE)

DEMO_CATALOG: dict[str, dict[str, Any]] = {
    "hr_policy": {
        "key": "hr_policy",
        "title": "HR Policy Assistant",
        "run_id": "demo_hr_policy",
        "brief_path": Path("demos/hr_policy/brief.txt"),
        "docs_dir": Path("demos/hr_policy/documents"),
        "description": (
            "Answers shore-staff leave, working hours, hybrid work, and attendance policy questions "
            "from two synthetic HR PDFs with exact page citations and refusal enforcement."
        ),
    },
    "ship_spares": {
        "key": "ship_spares",
        "title": "Ship-Spares Procurement Assistant",
        "run_id": "demo_ship_spares",
        "brief_path": Path("demos/ship_spares/brief.txt"),
        "docs_dir": Path("demos/ship_spares/documents"),
        "description": (
            "Combines spares_catalogue.csv lookups, supplier payment/warranty/discount PDFs, and "
            "calculator totals while refusing customs brokerage and installation labor."
        ),
    },
}


class ForgeWebService:
    """Thread-safe coordinator connecting Web UI routes to ForgeAI backend modules."""

    def __init__(
        self,
        db: WebDatabase | None = None,
        uploads_root: Path = Path("uploads"),
        config_path: Path | None = None,
    ) -> None:
        self.db = db or WebDatabase()
        self.uploads_root = uploads_root
        self.uploads_root.mkdir(parents=True, exist_ok=True)
        self.config_path = config_path
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="forgeai-web")
        self.tool_registry = ToolRegistry()
        self._runtime_cache: dict[str, tuple[int, AgentRuntime]] = {}
        self.sync_cli_artifacts()

    # --- Configuration & Provider Health ---
    def get_effective_config(self) -> ForgeAIConfig:
        cfg = load_config(self.config_path)
        saved = self.db.get_settings()
        if saved.get("provider"):
            cfg.provider.name = saved["provider"]
        if saved.get("ollama_base_url"):
            cfg.provider.ollama_base_url = saved["ollama_base_url"].rstrip("/")
        if saved.get("openai_base_url"):
            cfg.provider.openai_base_url = saved["openai_base_url"].rstrip("/")
        if saved.get("openai_api_key"):
            cfg.provider.openai_api_key = saved["openai_api_key"]
        if saved.get("model"):
            cfg.provider.model = saved["model"]
        if saved.get("judge_model"):
            cfg.provider.judge_model = saved["judge_model"]
        if saved.get("temperature"):
            cfg.provider.temperature = float(saved["temperature"])
        if saved.get("judge_temperature"):
            cfg.provider.judge_temperature = float(saved["judge_temperature"])
        if saved.get("timeout_seconds"):
            cfg.provider.timeout_seconds = int(saved["timeout_seconds"])
        if saved.get("acceptance_threshold"):
            cfg.pipeline.acceptance_threshold = float(saved["acceptance_threshold"])
        if saved.get("max_optimization_iterations"):
            cfg.pipeline.max_optimization_iterations = min(
                3, max(1, int(saved["max_optimization_iterations"]))
            )
        return cfg

    def get_public_settings(self) -> dict[str, Any]:
        cfg = self.get_effective_config()
        saved = self.db.get_settings()
        return {
            "provider": cfg.provider.name,
            "ollama_base_url": cfg.provider.ollama_base_url,
            "openai_base_url": cfg.provider.openai_base_url,
            "has_api_key": bool(cfg.provider.openai_api_key),
            "api_key_masked": mask_secret(cfg.provider.openai_api_key),
            "model": cfg.provider.model,
            "judge_model": cfg.provider.judge_model,
            "temperature": cfg.provider.temperature,
            "judge_temperature": cfg.provider.judge_temperature,
            "timeout_seconds": cfg.provider.timeout_seconds,
            "acceptance_threshold": cfg.pipeline.acceptance_threshold,
            "max_optimization_iterations": cfg.pipeline.max_optimization_iterations,
            "theme": saved.get("theme", "dark"),
        }

    def update_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        allowed_keys = {
            "provider",
            "ollama_base_url",
            "openai_base_url",
            "model",
            "judge_model",
            "temperature",
            "judge_temperature",
            "timeout_seconds",
            "acceptance_threshold",
            "max_optimization_iterations",
            "theme",
        }
        updates: dict[str, str] = {}
        for k in allowed_keys:
            if k in payload and payload[k] is not None and str(payload[k]).strip() != "":
                val = str(payload[k]).strip()
                if k == "max_optimization_iterations":
                    val = str(min(3, max(1, int(val))))
                updates[k] = val

        # Only update API key if user explicitly submits a new non-empty value
        new_key = str(payload.get("openai_api_key") or "").strip()
        if new_key and "••••" not in new_key:
            updates["openai_api_key"] = new_key

        self.db.save_settings(updates)
        self._runtime_cache.clear()
        return self.get_public_settings()

    def get_system_status(self) -> dict[str, Any]:
        cfg = self.get_effective_config()
        gen = create_provider(cfg, role="generator")
        judge = create_provider(cfg, role="judge")
        gen_h = gen.check_health()
        judge_h = judge.check_health()
        return {
            "generator": gen_h.model_dump(),
            "judge": judge_h.model_dump(),
            "ready": bool(gen_h.available and gen_h.model_found and judge_h.available and judge_h.model_found),
            "tools": [s.name for s in self.tool_registry.list_specs()],
        }

    # --- Artifact Discovery (CLI <-> Web Sync) ---
    def sync_cli_artifacts(self) -> None:
        cfg = self.get_effective_config()
        gen_dir = cfg.paths.generated_dir
        eval_dir = cfg.paths.evaluations_dir
        rep_dir = cfg.paths.reports_dir
        if not gen_dir.exists():
            return

        registry = AgentRegistry(self.tool_registry, gen_dir)
        for agent_file in sorted(gen_dir.glob("*_agent.json")):
            try:
                definition = registry.load_from_file(agent_file)
            except Exception:
                continue

            run_id = agent_file.stem.removesuffix("_agent")
            eval_path = eval_dir / f"{run_id}_eval_dataset.json"
            sc_path = eval_dir / f"{run_id}_scorecards.json"
            tr_path = eval_dir / f"{run_id}_traces.json"
            hist_path = eval_dir / f"{run_id}_iteration_history.json"
            rep_json = rep_dir / f"{run_id}_report.json"
            rep_md = rep_dir / f"{run_id}_report.md"

            latest_score: float | None = None
            eval_count = 0
            if sc_path.exists():
                try:
                    scs = json.loads(sc_path.read_text(encoding="utf-8"))
                    if scs:
                        latest_score = float(scs[-1]["pass_rate"])
                        eval_count = int(scs[-1]["total_cases"])
                except Exception:
                    pass
            elif eval_path.exists():
                try:
                    ds = json.loads(eval_path.read_text(encoding="utf-8"))
                    eval_count = len(ds.get("cases", []))
                except Exception:
                    pass

            existing = self.db.get_agent(definition.agent_id)
            self.db.upsert_agent(
                {
                    "agent_id": definition.agent_id,
                    "project_id": existing.get("project_id") if existing else None,
                    "run_id": run_id,
                    "agent_name": definition.agent_name,
                    "description": definition.description,
                    "version": definition.version,
                    "knowledge_sources": definition.knowledge_sources,
                    "tool_permissions": definition.tool_permissions,
                    "definition_path": agent_file.as_posix(),
                    "eval_dataset_path": eval_path.as_posix() if eval_path.exists() else "",
                    "scorecards_path": sc_path.as_posix() if sc_path.exists() else "",
                    "traces_path": tr_path.as_posix() if tr_path.exists() else "",
                    "history_path": hist_path.as_posix() if hist_path.exists() else "",
                    "report_json_path": rep_json.as_posix() if rep_json.exists() else "",
                    "report_md_path": rep_md.as_posix() if rep_md.exists() else "",
                    "latest_score": latest_score,
                    "eval_count": eval_count,
                    "status": "ready",
                    "created_at": definition.created_at,
                }
            )

    def get_dashboard_summary(self) -> dict[str, Any]:
        self.sync_cli_artifacts()
        agents = self.db.list_agents()
        projects = self.db.list_projects(limit=8)
        scored = [a["latest_score"] for a in agents if a["latest_score"] is not None]
        avg_score = round(sum(scored) / len(scored), 4) if scored else None
        total_evals = sum(int(a.get("eval_count") or 0) for a in agents)
        return {
            "total_agents": len(agents),
            "total_evaluations": total_evals,
            "avg_score": avg_score,
            "recent_projects": projects[:5],
            "recent_agents": agents[:5],
            "recent_reports": [a for a in agents if a.get("report_md_path")][:5],
        }

    # --- Projects & Document Uploads ---
    def create_project(self, name: str, brief: str = "", mode: str = "interactive") -> dict[str, Any]:
        pid = f"proj_{uuid.uuid4().hex[:10]}"
        docs_dir = self.uploads_root / pid / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)
        clean_name = name.strip() or f"Project {pid[-6:]}"
        return self.db.create_project(
            project_id=pid,
            name=clean_name,
            docs_dir=docs_dir.as_posix(),
            brief=brief.strip(),
            mode=mode if mode in {"interactive", "unattended"} else "interactive",
        )

    def list_project_files(self, project_id: str) -> list[dict[str, Any]]:
        proj = self.db.get_project(project_id)
        if not proj:
            raise ForgeAIError(f"Project '{project_id}' not found.")
        docs_dir = Path(proj["docs_dir"])
        if not docs_dir.exists():
            return []
        files = []
        for p in sorted(docs_dir.iterdir()):
            if p.is_file():
                files.append({"name": p.name, "size_bytes": p.stat().st_size, "ext": p.suffix.lower()})
        return files

    def save_uploaded_file(self, project_id: str, filename: str, content: bytes) -> dict[str, Any]:
        proj = self.db.get_project(project_id)
        if not proj:
            raise ForgeAIError(f"Project '{project_id}' not found.")
        safe_name = sanitize_filename(filename)
        if len(content) == 0:
            raise UploadValidationError(f"File '{safe_name}' is empty.")
        if len(content) > MAX_UPLOAD_FILE_BYTES:
            raise UploadValidationError(f"File '{safe_name}' exceeds 15 MB limit.")

        docs_dir = Path(proj["docs_dir"])
        docs_dir.mkdir(parents=True, exist_ok=True)
        existing_size = sum(p.stat().st_size for p in docs_dir.iterdir() if p.is_file())
        if existing_size + len(content) > MAX_PROJECT_UPLOAD_BYTES:
            raise UploadValidationError("Total uploaded documents for project exceed 50 MB limit.")

        target = resolve_safe_path(docs_dir, safe_name)
        target.write_bytes(content)
        return {"name": safe_name, "size_bytes": len(content), "ext": target.suffix.lower()}

    def remove_uploaded_file(self, project_id: str, filename: str) -> list[dict[str, Any]]:
        proj = self.db.get_project(project_id)
        if not proj:
            raise ForgeAIError(f"Project '{project_id}' not found.")
        safe_name = sanitize_filename(filename)
        docs_dir = Path(proj["docs_dir"])
        target = resolve_safe_path(docs_dir, safe_name)
        if target.exists() and target.is_file():
            target.unlink()
        return self.list_project_files(project_id)

    # --- Interactive Intake, Groundability & Approval ---
    def generate_intake_questions(
        self,
        project_id: str,
        brief: str,
        config_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        proj = self.db.get_project(project_id)
        if not proj:
            raise ForgeAIError(f"Project '{project_id}' not found.")
        files = self.list_project_files(project_id)
        if not files:
            raise UploadValidationError("Please upload at least one document before starting intake.")

        cfg = self.get_effective_config()
        provider = create_provider(cfg, role="generator")
        ensure_provider_ready(provider)

        intake = IntakeInterviewer(
            provider=provider,
            tool_registry=self.tool_registry,
            prompts_dir=cfg.paths.prompts_dir,
            max_questions=cfg.pipeline.max_intake_questions,
        )
        questions, source_names, _ = intake.prepare_questions(brief=brief, docs_dir=Path(proj["docs_dir"]))
        updated = self.db.update_project(
            project_id,
            brief=brief.strip(),
            config_overrides=config_overrides or proj.get("config_overrides", {}),
            intake_questions=questions,
            status="intake_in_progress",
        )
        return {"project": updated, "questions": questions, "source_files": source_names}

    def run_groundability_from_intake(
        self,
        project_id: str,
        answers: list[dict[str, Any]],
    ) -> dict[str, Any]:
        proj = self.db.get_project(project_id)
        if not proj:
            raise ForgeAIError(f"Project '{project_id}' not found.")

        cfg = self.get_effective_config()
        provider = create_provider(cfg, role="generator")
        ensure_provider_ready(provider)

        qa_items: list[ClarifyingQA] = []
        for item in answers[: cfg.pipeline.max_intake_questions]:
            q = str(item.get("question", "")).strip()
            a = str(item.get("answer", "")).strip()
            skipped = bool(item.get("skipped", False)) or not a
            if q:
                qa_items.append(
                    ClarifyingQA(
                        question=q,
                        answer="No preference provided (use safe conservative default)." if skipped else a,
                        inferred=skipped,
                        assumption_note="Skipped by user in browser intake." if skipped else None,
                    )
                )

        # Incorporate optional step-2 preferences into brief context if provided
        overrides = proj.get("config_overrides") or {}
        enriched_brief = proj["brief"]
        pref_notes = []
        if overrides.get("target_audience"):
            pref_notes.append(f"Target audience: {overrides['target_audience']}")
        if overrides.get("response_style"):
            pref_notes.append(f"Response style: {overrides['response_style']}")
        if overrides.get("required_capabilities"):
            pref_notes.append(f"Required capabilities: {overrides['required_capabilities']}")
        if pref_notes:
            enriched_brief = enriched_brief + "\n\nUser preferences: " + "; ".join(pref_notes)

        intake = IntakeInterviewer(
            provider=provider,
            tool_registry=self.tool_registry,
            prompts_dir=cfg.paths.prompts_dir,
            max_questions=cfg.pipeline.max_intake_questions,
        )
        docs_dir = Path(proj["docs_dir"])
        requirements = intake.compile_requirements(
            brief=enriched_brief,
            docs_dir=docs_dir,
            clarifying_qa=qa_items,
            mode=IntakeMode.INTERACTIVE,
        )

        guard = GroundabilityGuard(provider=provider, prompts_dir=cfg.paths.prompts_dir)
        groundability, updated_requirements = guard.evaluate(requirements=requirements, docs_dir=docs_dir)

        updated = self.db.update_project(
            project_id,
            intake_answers=answers,
            requirements=updated_requirements.model_dump(),
            groundability=groundability.model_dump(),
            approved=False,
            status="groundability_reviewed" if groundability.can_proceed else "halted_ungroundable",
        )
        return {
            "project": updated,
            "requirements": updated_requirements.model_dump(),
            "groundability": groundability.model_dump(),
        }

    def approve_project_requirements(
        self,
        project_id: str,
        edited_requirements: dict[str, Any],
    ) -> dict[str, Any]:
        proj = self.db.get_project(project_id)
        if not proj:
            raise ForgeAIError(f"Project '{project_id}' not found.")
        groundability = proj.get("groundability")
        if groundability and not groundability.get("can_proceed", True):
            raise UngroundableBriefError(
                "Cannot approve generation: Groundability Guard determined essential brief requirements are unsupported."
            )

        validated = RequirementsDocument.model_validate(edited_requirements)
        updated = self.db.update_project(
            project_id,
            requirements=validated.model_dump(),
            approved=True,
            status="approved",
        )
        return {"project": updated, "requirements": validated.model_dump()}

    # --- Asynchronous Agent Generation Jobs ---
    def start_generation_job(
        self,
        project_id: str,
        mode: str = "interactive",
        run_id_override: str | None = None,
    ) -> dict[str, Any]:
        proj = self.db.get_project(project_id)
        if not proj:
            raise ForgeAIError(f"Project '{project_id}' not found.")

        if mode == "interactive":
            if not proj.get("approved") or not proj.get("requirements"):
                raise ForgeAIError("Human approval of requirements is required before generation in interactive mode.")
            ground_raw = proj.get("groundability")
            if ground_raw and not ground_raw.get("can_proceed", True):
                raise UngroundableBriefError("Groundability Guard halted generation.")

        cfg = self.get_effective_config()
        # Check model readiness fast before queuing background job
        ensure_provider_ready(create_provider(cfg, role="generator"))

        job_id = f"job_{uuid.uuid4().hex[:10]}"
        run_id = run_id_override or f"{project_id}_{job_id[-6:]}"
        job = self.db.create_job(job_id=job_id, project_id=project_id, job_type="build")
        self.db.update_project(project_id, latest_job_id=job_id, status="generating", error_message="")

        self.executor.submit(self._execute_build_job, job_id, project_id, run_id, mode)
        return job

    def start_demo_job(self, demo_key: str) -> dict[str, Any]:
        if demo_key not in DEMO_CATALOG:
            raise ForgeAIError(f"Unknown demo '{demo_key}'.")
        demo = DEMO_CATALOG[demo_key]
        cfg = self.get_effective_config()
        ensure_provider_ready(create_provider(cfg, role="generator"))

        brief_text = demo["brief_path"].read_text(encoding="utf-8").strip()
        pid = f"demo_{demo_key}_{uuid.uuid4().hex[:6]}"
        proj = self.db.create_project(
            project_id=pid,
            name=demo["title"],
            docs_dir=demo["docs_dir"].as_posix(),
            brief=brief_text,
            mode="unattended",
        )
        return self.start_generation_job(
            project_id=proj["id"],
            mode="unattended",
            run_id_override=demo["run_id"],
        )

    def _execute_build_job(self, job_id: str, project_id: str, run_id: str, mode: str) -> None:
        cfg = self.get_effective_config()
        secret_list = [cfg.provider.openai_api_key or "", os.environ.get("OPENAI_API_KEY", "")]
        proj = self.db.get_project(project_id)
        if not proj:
            return

        def on_progress(stage_key: str, stage_status: str, message: str) -> None:
            safe_msg = sanitize_log_text(message, secret_list)
            self.db.update_job_stage(
                job_id=job_id,
                stage_key=stage_key,
                stage_status=stage_status,
                message=safe_msg,
                job_status="running",
            )

        self.db.update_job_stage(job_id, "ingestion", "running", "Inspecting uploaded documents...", job_status="running")
        try:
            brief_file = self.uploads_root / project_id / "brief.txt"
            brief_file.parent.mkdir(parents=True, exist_ok=True)
            brief_file.write_text(proj["brief"], encoding="utf-8")

            pre_req = (
                RequirementsDocument.model_validate(proj["requirements"])
                if mode == "interactive" and proj.get("requirements")
                else None
            )
            pre_guard = (
                GroundabilityReport.model_validate(proj["groundability"])
                if mode == "interactive" and proj.get("groundability")
                else None
            )

            orchestrator = PipelineOrchestrator(cfg)
            report, artifacts = orchestrator.run(
                brief_path=brief_file,
                docs_dir=Path(proj["docs_dir"]),
                mode=IntakeMode.INTERACTIVE if mode == "interactive" else IntakeMode.UNATTENDED,
                run_id=run_id,
                verify_health=True,
                precomputed_requirements=pre_req,
                precomputed_groundability=pre_guard,
                progress_callback=on_progress,
            )

            self.db.upsert_agent(
                {
                    "agent_id": report.agent_definition.agent_id,
                    "project_id": project_id,
                    "run_id": run_id,
                    "agent_name": report.agent_definition.agent_name,
                    "description": report.agent_definition.description,
                    "version": report.agent_definition.version,
                    "knowledge_sources": report.agent_definition.knowledge_sources,
                    "tool_permissions": report.agent_definition.tool_permissions,
                    "definition_path": artifacts["agent"].as_posix(),
                    "eval_dataset_path": artifacts["eval_dataset"].as_posix(),
                    "scorecards_path": artifacts["scorecards"].as_posix(),
                    "traces_path": (cfg.paths.evaluations_dir / f"{run_id}_traces.json").as_posix(),
                    "history_path": artifacts["iteration_history"].as_posix(),
                    "report_json_path": artifacts["report_json"].as_posix(),
                    "report_md_path": artifacts["report_md"].as_posix(),
                    "latest_score": report.final_scorecard.pass_rate,
                    "eval_count": report.eval_count,
                    "status": "ready" if report.passed_acceptance else "needs_review",
                    "created_at": report.agent_definition.created_at,
                }
            )
            self.db.update_project(
                project_id,
                agent_id=report.agent_definition.agent_id,
                requirements=report.requirements.model_dump(),
                groundability=report.groundability.model_dump(),
                status="completed",
            )
            self.db.update_job_stage(
                job_id,
                "reporting",
                "completed",
                f"Agent '{report.agent_definition.agent_name}' ready ({report.final_scorecard.pass_rate * 100:.1f}%).",
                job_status="completed",
            )
        except Exception as exc:
            safe_err = sanitize_log_text(str(exc), secret_list)
            cur = self.db.get_job(job_id)
            cur_stage = cur["current_stage"] if cur else "reporting"
            self.db.update_job_stage(
                job_id,
                cur_stage,
                "failed",
                safe_err,
                job_status="failed",
                error=safe_err,
            )
            self.db.update_project(project_id, status="failed", error_message=safe_err)

    # --- Agents, Evaluations & Reports ---
    def list_agents(self) -> list[dict[str, Any]]:
        self.sync_cli_artifacts()
        return self.db.list_agents()

    def get_agent_details(self, agent_id: str) -> dict[str, Any]:
        self.sync_cli_artifacts()
        rec = self.db.get_agent(agent_id)
        if not rec:
            raise ForgeAIError(f"Agent '{agent_id}' not found.")
        def_path = Path(rec["definition_path"])
        definition = json.loads(def_path.read_text(encoding="utf-8")) if def_path.exists() else {}
        return {"agent": rec, "definition": definition}

    def delete_agent(self, agent_id: str) -> bool:
        rec = self.db.get_agent(agent_id)
        if not rec:
            return False
        def_path = Path(rec["definition_path"])
        cfg = self.get_effective_config()
        gen_root = cfg.paths.generated_dir.resolve()
        if def_path.exists() and gen_root in def_path.resolve().parents:
            def_path.unlink()
        self._runtime_cache.pop(agent_id, None)
        return self.db.delete_agent(agent_id)

    def get_evaluation_bundle(self, agent_id: str) -> dict[str, Any]:
        self.sync_cli_artifacts()
        rec = self.db.get_agent(agent_id)
        if not rec:
            raise ForgeAIError(f"Agent '{agent_id}' not found.")

        dataset = self._read_json_if_exists(rec.get("eval_dataset_path")) or {"cases": []}
        scorecards = self._read_json_if_exists(rec.get("scorecards_path")) or []
        history = self._read_json_if_exists(rec.get("history_path")) or []
        traces = self._read_json_if_exists(rec.get("traces_path")) or []
        report_json = self._read_json_if_exists(rec.get("report_json_path"))

        trace_map = {t["case_id"]: t for t in traces if isinstance(t, dict) and "case_id" in t}
        latest_sc = scorecards[-1] if scorecards else None
        judgment_map = (
            {j["case_id"]: j for j in latest_sc.get("case_results", [])} if latest_sc else {}
        )

        # Map each case to optimization actions that touched it
        case_actions: dict[str, list[str]] = {}
        for ch in history:
            desc = f"Iter {ch['iteration']} ({ch['target_component']}): {ch['change_description']}"
            for cid in ch.get("failed_case_ids", []):
                case_actions.setdefault(cid, []).append(desc)

        detailed_cases: list[dict[str, Any]] = []
        for case in dataset.get("cases", []):
            cid = case["id"]
            tr = trace_map.get(cid)
            jd = judgment_map.get(cid)
            detailed_cases.append(
                {
                    "id": cid,
                    "question": case.get("question", ""),
                    "category": case.get("category", ""),
                    "expected_behavior": case.get("expected_behavior", ""),
                    "must_refuse": case.get("must_refuse", False),
                    "expected_facts": case.get("expected_facts", []),
                    "expected_sources": case.get("expected_sources", []),
                    "actual_answer": tr.get("response", "") if tr else "",
                    "actual_evidence": [
                        {
                            "source_file": ch.get("source_file"),
                            "page_or_row": ch.get("page_or_row"),
                            "excerpt": ch.get("text", "")[:260],
                        }
                        for ch in (tr.get("retrieved_chunks", []) if tr else [])
                    ],
                    "tool_calls": tr.get("tool_calls", []) if tr else [],
                    "judgment": jd,
                    "optimization_actions": case_actions.get(cid, []),
                }
            )

        return {
            "agent": rec,
            "scorecards": scorecards,
            "latest_scorecard": latest_sc,
            "iteration_history": history,
            "detailed_cases": detailed_cases,
            "report": report_json,
        }

    def get_report_artifact_content(
        self, agent_id: str, artifact_kind: str
    ) -> tuple[str, str, bytes]:
        """Return (filename, media_type, content_bytes) for downloadable reports."""
        rec = self.db.get_agent(agent_id)
        if not rec:
            raise ForgeAIError(f"Agent '{agent_id}' not found.")

        run_id = rec["run_id"]
        cfg = self.get_effective_config()
        gen_dir = cfg.paths.generated_dir

        kind_map = {
            "requirements": (gen_dir / f"{run_id}_requirements.json", "application/json", f"{run_id}_requirements.json"),
            "groundability": (gen_dir / f"{run_id}_groundability.json", "application/json", f"{run_id}_groundability.json"),
            "agent_definition": (Path(rec["definition_path"]), "application/json", f"{run_id}_agent.json"),
            "eval_dataset": (Path(rec["eval_dataset_path"]), "application/json", f"{run_id}_eval_dataset.json"),
            "scorecards": (Path(rec["scorecards_path"]), "application/json", f"{run_id}_scorecards.json"),
            "optimization_history": (Path(rec["history_path"]), "application/json", f"{run_id}_iteration_history.json"),
            "final_report_json": (Path(rec["report_json_path"]), "application/json", f"{run_id}_report.json"),
            "final_report_md": (Path(rec["report_md_path"]), "text/markdown", f"{run_id}_report.md"),
        }

        if artifact_kind == "final_report_pdf":
            md_path = Path(rec["report_md_path"])
            if not md_path.exists():
                raise ForgeAIError("Markdown report not available to export as PDF.")
            pdf_bytes = self._markdown_to_pdf_bytes(
                title=f"ForgeAI Quality Report - {rec['agent_name']}",
                md_text=md_path.read_text(encoding="utf-8"),
            )
            return f"{run_id}_report.pdf", "application/pdf", pdf_bytes

        if artifact_kind not in kind_map:
            raise ForgeAIError(f"Unknown report artifact '{artifact_kind}'.")
        path, media_type, out_name = kind_map[artifact_kind]
        if not str(path) or not path.exists():
            raise ForgeAIError(f"Artifact '{artifact_kind}' has not been generated for '{agent_id}'.")
        return out_name, media_type, path.read_bytes()

    # --- Chat Execution ---
    def get_or_create_runtime(self, agent_id: str) -> AgentRuntime:
        rec = self.db.get_agent(agent_id)
        if not rec:
            raise ForgeAIError(f"Agent '{agent_id}' not found.")
        cfg = self.get_effective_config()
        provider = create_provider(cfg, role="generator")
        ensure_provider_ready(provider)

        def_path = Path(rec["definition_path"])
        definition = AgentRegistry(self.tool_registry).load_from_file(def_path)
        cached = self._runtime_cache.get(agent_id)
        if cached and cached[0] == definition.version and cached[1].provider.model == provider.model:
            return cached[1]
        runtime = AgentRuntime(
            definition=definition,
            provider=provider,
            tool_registry=self.tool_registry,
        )
        self._runtime_cache[agent_id] = (definition.version, runtime)
        return runtime

    def send_chat_message(
        self,
        agent_id: str,
        message: str,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        question = message.strip()
        if not question:
            raise ForgeAIError("Message cannot be empty.")

        conv_id = conversation_id
        if not conv_id or not self.db.get_conversation(conv_id):
            conv_id = f"conv_{uuid.uuid4().hex[:10]}"
            title = question[:48] + ("..." if len(question) > 48 else "")
            self.db.create_conversation(conv_id=conv_id, agent_id=agent_id, title=title)

        user_msg = self.db.add_message(
            msg_id=f"msg_{uuid.uuid4().hex[:10]}",
            conversation_id=conv_id,
            role="user",
            content=question,
        )

        runtime = self.get_or_create_runtime(agent_id)
        trace = runtime.answer(question, case_id=conv_id)

        citations = list(dict.fromkeys(_CITATION_RE.findall(trace.response)))
        evidence = [
            {
                "chunk_id": ch.chunk_id,
                "source_file": ch.source_file,
                "page_or_row": ch.page_or_row,
                "excerpt": ch.text[:400],
            }
            for ch in trace.retrieved_chunks
        ]
        tool_calls = [t.model_dump() for t in trace.tool_calls]
        refused = detect_refusal(trace.response)

        assistant_msg = self.db.add_message(
            msg_id=f"msg_{uuid.uuid4().hex[:10]}",
            conversation_id=conv_id,
            role="assistant",
            content=trace.response,
            citations=citations,
            evidence=evidence,
            tool_calls=tool_calls,
            refused=refused,
            latency_ms=round(trace.latency_ms, 1),
        )
        return {
            "conversation_id": conv_id,
            "user_message": user_msg,
            "assistant_message": assistant_msg,
        }

    def get_demos_overview(self) -> list[dict[str, Any]]:
        self.sync_cli_artifacts()
        agents = {a["run_id"]: a for a in self.db.list_agents()}
        items = []
        for key, demo in DEMO_CATALOG.items():
            docs = (
                sorted(p.name for p in demo["docs_dir"].iterdir() if p.is_file())
                if demo["docs_dir"].exists()
                else []
            )
            agent_rec = agents.get(demo["run_id"])
            items.append(
                {
                    "key": key,
                    "title": demo["title"],
                    "run_id": demo["run_id"],
                    "description": demo["description"],
                    "brief": demo["brief_path"].read_text(encoding="utf-8").strip()
                    if demo["brief_path"].exists()
                    else "",
                    "documents": docs,
                    "agent": agent_rec,
                }
            )
        return items

    @staticmethod
    def _read_json_if_exists(path_str: str | None) -> Any:
        if not path_str:
            return None
        p = Path(path_str)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    @staticmethod
    def _markdown_to_pdf_bytes(title: str, md_text: str) -> bytes:
        buf = BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4, title=title)
        styles = getSampleStyleSheet()
        body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.5, leading=13, spaceAfter=4)
        h_style = ParagraphStyle("H", parent=styles["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4)
        story: list[Any] = [Paragraph(title, styles["Title"]), Spacer(1, 8)]

        for raw_line in md_text.splitlines():
            line = raw_line.strip().replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            if not line:
                story.append(Spacer(1, 4))
            elif line.startswith("#"):
                clean_h = line.lstrip("#").strip()
                story.append(Paragraph(clean_h, h_style))
            else:
                story.append(Paragraph(line, body_style))

        doc.build(story)
        return buf.getvalue()
