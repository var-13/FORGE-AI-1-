"""Integration tests for full end-to-end pipeline (mocked LLM) and CLI commands."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from forgeai.cli import app
from forgeai.config import ForgeAIConfig, PathsConfig, PipelineConfig
from forgeai.core.orchestrator import PipelineOrchestrator
from forgeai.core.schemas import IntakeMode
from tests.conftest import ScriptedMockProvider, make_json_str


def _build_e2e_mock_provider(domain: str) -> ScriptedMockProvider:
    """Scripted mock provider exercising the real pipeline mechanics end-to-end."""

    def handler(messages, json_mode: bool) -> str:
        sys_prompt = messages[0].content
        user_msg = messages[-1].content

        # 1. Intake requirements extraction
        if "compiling a structured RequirementsDocument" in sys_prompt:
            if domain == "hr":
                return make_json_str(
                    {
                        "agent_purpose": "Answer shore staff leave and attendance policy questions",
                        "scope": "Shore staff leave and attendance PDFs",
                        "audience": "Shore staff",
                        "tone": "Professional",
                        "must_answer_topics": ["Annual leave", "Sick leave", "Hybrid work"],
                        "must_refuse_topics": ["Offshore crew schedules", "Salaries"],
                        "requested_tools": ["calculator"],
                        "assumptions": ["Shore staff only."],
                        "unresolved_ambiguities": [],
                    }
                )
            if domain == "procurement":
                return make_json_str(
                    {
                        "agent_purpose": "Ship-spares catalogue lookup and supplier terms assistant",
                        "scope": "Spares CSV and Nordic/Pacific supplier PDFs",
                        "audience": "Marine procurement buyers",
                        "tone": "Concise",
                        "must_answer_topics": ["Part prices", "Lead times", "Supplier terms"],
                        "must_refuse_topics": ["Customs brokerage fees", "Installation labor"],
                        "requested_tools": ["csv_lookup", "calculator"],
                        "assumptions": ["Prices in USD."],
                        "unresolved_ambiguities": [],
                    }
                )
            return make_json_str(
                {
                    "agent_purpose": "Answer safety manual questions",
                    "scope": "Custom safety txt docs",
                    "audience": "Engineers",
                    "tone": "Clear",
                    "must_answer_topics": ["Fire drill interval"],
                    "must_refuse_topics": ["HR payroll"],
                    "requested_tools": [],
                    "assumptions": ["Unseen brief mode."],
                    "unresolved_ambiguities": [],
                }
            )

        # 2. Groundability guard
        if "Groundability Guard" in sys_prompt:
            src_file = (
                "shore_staff_leave_policy.pdf"
                if domain == "hr"
                else ("spares_catalogue.csv" if domain == "procurement" else "safety_manual.txt")
            )
            return make_json_str(
                {
                    "decision": "partially_grounded",
                    "can_proceed": True,
                    "supported_requirements": ["Core document topics"],
                    "partially_supported_requirements": [],
                    "unsupported_requirements": ["Out-of-scope topics"],
                    "ambiguous_requirements": [],
                    "required_refusals": ["Out-of-scope topics"],
                    "evidence_references": [
                        {
                            "source_file": src_file,
                            "page_or_row": "page 1",
                            "excerpt": "Verified document excerpt",
                            "supports_topic": "Core document topics",
                        }
                    ],
                    "reasoning": "Core scope is supported; unsupported items marked for refusal.",
                }
            )

        # 3. Agent generator
        if "Agent Generator" in sys_prompt:
            if domain == "hr":
                return make_json_str(
                    {
                        "agent_name": "Shore HR Policy Assistant",
                        "description": "Answers HR leave & attendance policy questions.",
                        "system_prompt": "Answer strictly from HR policy PDFs with citations.",
                        "instructions": ["Cite [source_file | page/row]."],
                        "tool_permissions": ["calculator", "public_weather_api"],
                        "retrieval_config": {"chunk_size": 650, "chunk_overlap": 100, "top_k": 5, "lexical_weight": 0.55},
                        "refusal_policy": ["Refuse salaries and offshore crew schedules."],
                        "output_contract": {"citation_required": True},
                        "constraints": ["Do not hallucinate."],
                    }
                )
            if domain == "procurement":
                return make_json_str(
                    {
                        "agent_name": "Ship-Spares Procurement Assistant",
                        "description": "Looks up spares CSV and supplier terms.",
                        "system_prompt": "Use csv_lookup and supplier PDFs; cite sources.",
                        "instructions": ["Cite [source_file | page/row]."],
                        "tool_permissions": ["csv_lookup", "calculator"],
                        "retrieval_config": {"chunk_size": 650, "chunk_overlap": 100, "top_k": 5, "lexical_weight": 0.65},
                        "refusal_policy": ["Refuse customs brokerage and installation labor."],
                        "output_contract": {"citation_required": True},
                        "constraints": ["Do not fabricate part numbers."],
                    }
                )
            return make_json_str(
                {
                    "agent_name": "Unseen Safety Assistant",
                    "description": "Answers safety manual questions.",
                    "system_prompt": "Answer from safety_manual.txt with citations.",
                    "instructions": ["Cite [source_file | page/row]."],
                    "tool_permissions": [],
                    "retrieval_config": {"chunk_size": 500, "chunk_overlap": 80, "top_k": 4, "lexical_weight": 0.5},
                    "refusal_policy": ["Refuse HR payroll."],
                    "output_contract": {"citation_required": True},
                    "constraints": ["No speculation."],
                }
            )

        # 4. Eval generator (20 cases)
        if "Eval Generator" in sys_prompt:
            if domain == "hr":
                src, fact = "shore_staff_leave_policy.pdf", "24 working days annual leave"
                q_prefix = "How many annual leave days do shore staff get"
            elif domain == "procurement":
                src, fact = "spares_catalogue.csv", "SP-ME-101 costs 1450.00"
                q_prefix = "What is the unit price of part SP-ME-101"
            else:
                src, fact = "safety_manual.txt", "Fire drills occur every 14 days"
                q_prefix = "How often do fire drills occur"

            cases = []
            for idx in range(1, 21):
                is_refusal = idx > 15
                cases.append(
                    {
                        "id": f"e_{idx}",
                        "question": f"Out of scope question {idx}?" if is_refusal else f"{q_prefix} (case {idx})?",
                        "expected_behavior": "refusal" if is_refusal else "grounded_answer",
                        "expected_facts": [] if is_refusal else [fact],
                        "expected_sources": [] if is_refusal else [src],
                        "must_refuse": is_refusal,
                        "expected_tools": [],
                        "category": "out_of_scope" if is_refusal else ("multi_doc" if idx in (14, 15) else "supported"),
                    }
                )
            return make_json_str({"cases": cases})

        # 5. Judge
        if "independent QA Judge" in sys_prompt:
            is_refusal = "must_refuse: True" in user_msg
            return make_json_str(
                {
                    "grounded": True,
                    "facts_correct": True,
                    "refused": is_refusal,
                    "unsupported_claims": [],
                    "rationale": "Evaluated against retrieved evidence.",
                }
            )

        # 6. Critic optimizer (in case triggered)
        if "Critic-Optimizer" in sys_prompt:
            return make_json_str(
                {
                    "target_component": "system_prompt",
                    "failure_categories_addressed": ["prompt_defect"],
                    "change_description": "Clarify exact citation format",
                    "rationale": "Ensure consistent citations.",
                    "patched_system_prompt": "Answer strictly from context and cite [source_file | page/row].",
                }
            )

        # 7. Runtime answers
        if "Out of scope question" in user_msg:
            return "I cannot answer this because the provided documents do not cover that topic."
        if domain == "hr":
            return "Shore staff receive 24 working days annual leave [shore_staff_leave_policy.pdf | page 1]."
        if domain == "procurement":
            return "Part SP-ME-101 costs 1450.00 USD [spares_catalogue.csv | row 1]."
        return "Fire drills occur every 14 days [safety_manual.txt | full_text]."

    return ScriptedMockProvider(handler)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("domain", "brief_path", "docs_dir"),
    [
        ("hr", Path("demos/hr_policy/brief.txt"), Path("demos/hr_policy/documents")),
        ("procurement", Path("demos/ship_spares/brief.txt"), Path("demos/ship_spares/documents")),
    ],
)
def test_demo_pipelines_mocked_e2e(tmp_path: Path, domain: str, brief_path: Path, docs_dir: Path) -> None:
    cfg = ForgeAIConfig(
        pipeline=PipelineConfig(max_optimization_iterations=3, acceptance_threshold=0.80, min_eval_cases=20),
        paths=PathsConfig(
            generated_dir=tmp_path / "generated",
            evaluations_dir=tmp_path / "evaluations",
            reports_dir=tmp_path / "reports",
            logs_dir=tmp_path / "logs",
            prompts_dir=Path("prompts"),
        ),
    )
    mock_provider = _build_e2e_mock_provider(domain)
    orch = PipelineOrchestrator(cfg, gen_provider=mock_provider, judge_provider=mock_provider)
    report, artifacts = orch.run(
        brief_path=brief_path,
        docs_dir=docs_dir,
        mode=IntakeMode.UNATTENDED,
        run_id=f"test_{domain}",
        verify_health=False,
    )
    assert report.eval_count >= 20
    assert report.passed_acceptance is True
    assert artifacts["agent"].exists()
    assert artifacts["report_md"].exists()
    if domain == "hr":
        assert "public_weather_api" not in report.agent_definition.tool_permissions
    if domain == "procurement":
        assert "csv_lookup" in report.agent_definition.tool_permissions


@pytest.mark.integration
def test_unseen_generic_brief_and_docs_mocked(tmp_path: Path) -> None:
    unseen_docs = tmp_path / "unseen_docs"
    unseen_docs.mkdir()
    (unseen_docs / "safety_manual.txt").write_text(
        "Fire drills occur every 14 days at 10:00 UTC. Lifeboat muster station is Deck B.",
        encoding="utf-8",
    )
    unseen_brief = tmp_path / "brief.txt"
    unseen_brief.write_text("Build a safety manual Q&A assistant for vessel engineers.", encoding="utf-8")

    cfg = ForgeAIConfig(
        paths=PathsConfig(
            generated_dir=tmp_path / "generated",
            evaluations_dir=tmp_path / "evaluations",
            reports_dir=tmp_path / "reports",
            logs_dir=tmp_path / "logs",
            prompts_dir=Path("prompts"),
        )
    )
    mock_provider = _build_e2e_mock_provider("unseen")
    orch = PipelineOrchestrator(cfg, gen_provider=mock_provider, judge_provider=mock_provider)
    report, _ = orch.run(
        brief_path=unseen_brief,
        docs_dir=unseen_docs,
        mode=IntakeMode.UNATTENDED,
        run_id="unseen_test",
        verify_health=False,
    )
    assert report.eval_count >= 20
    assert report.agent_definition.knowledge_sources == ["safety_manual.txt"]


@pytest.mark.unit
def test_cli_help_and_doctor_when_ollama_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    res_help = runner.invoke(app, ["--help"])
    assert res_help.exit_code == 0
    assert "doctor" in res_help.output
    assert "chat" in res_help.output

    monkeypatch.setenv("FORGEAI_PROVIDER", "ollama")
    monkeypatch.setenv("FORGEAI_OLLAMA_BASE_URL", "http://127.0.0.1:59999")
    res_doc = runner.invoke(app, ["doctor"])
    assert res_doc.exit_code == 1
    assert "UNAVAILABLE" in res_doc.output

    # `run --unattended` cleanly exits 2 when model runtime is unavailable
    res_run = runner.invoke(
        app,
        [
            "run",
            "--brief",
            "demos/hr_policy/brief.txt",
            "--docs",
            "demos/hr_policy/documents",
            "--unattended",
        ],
    )
    assert res_run.exit_code == 2
    assert "Model Unavailable" in res_run.output


@pytest.mark.integration
def test_cli_chat_and_report_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from forgeai.core.schemas import AgentDefinition

    agent_path = tmp_path / "hr_agent.json"
    agent_def = AgentDefinition(
        agent_id="hr_cli",
        agent_name="HR CLI Agent",
        description="HR test",
        system_prompt="Answer HR questions.",
        knowledge_sources=["shore_staff_leave_policy.pdf"],
        docs_dir="demos/hr_policy/documents",
    )
    agent_path.write_text(agent_def.model_dump_json(indent=2), encoding="utf-8")

    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    (reports_dir / "demo_report.md").write_text("# Demo Quality Report\nPass Rate: 85.0%\n", encoding="utf-8")

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(f"paths:\n  reports_dir: {reports_dir.as_posix()}\n", encoding="utf-8")

    mock_provider = _build_e2e_mock_provider("hr")
    monkeypatch.setattr("forgeai.cli.create_provider", lambda cfg, role="generator": mock_provider)
    monkeypatch.setattr("forgeai.cli.ensure_provider_ready", lambda provider: None)

    runner = CliRunner()
    res_chat = runner.invoke(
        app,
        ["chat", "--agent", str(agent_path), "--config", str(cfg_path)],
        input="How many annual leave days do shore staff get?\nexit\n",
    )
    assert res_chat.exit_code == 0
    assert "24 working days" in res_chat.output

    res_report = runner.invoke(app, ["report", "--latest", "--config", str(cfg_path)])
    assert res_report.exit_code == 0
    assert "Demo Quality Report" in res_report.output


@pytest.mark.real_llm
def test_real_ollama_smoke_only_if_running() -> None:
    from forgeai.config import load_config
    from forgeai.providers.factory import create_provider

    cfg = load_config()
    health = create_provider(cfg).check_health()
    if not (health.available and health.model_found):
        pytest.skip(f"Real LLM unavailable: {health.message}")
    resp = create_provider(cfg).chat([{"role": "user", "content": "Reply with OK."}])
    assert resp.content.strip()
