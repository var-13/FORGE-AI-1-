"""Unit tests for IntakeInterviewer (interactive & unattended) and GroundabilityGuard."""

from __future__ import annotations

from pathlib import Path

import pytest

from forgeai.agents.groundability import GroundabilityGuard
from forgeai.agents.intake import IntakeInterviewer
from forgeai.core.schemas import GroundabilityDecision, IntakeMode, RequirementsDocument
from tests.conftest import ScriptedMockProvider, make_json_str


@pytest.mark.unit
def test_intake_interactive_asks_max_5_questions() -> None:
    def handler(messages, json_mode: bool) -> str:
        sys_msg = messages[0].content
        if "AT MOST 5 clarifying questions" in sys_msg:
            return make_json_str(
                {
                    "questions": [
                        "Should responses be tailored for shore staff only?",
                        "What tone should the assistant use?",
                        "Should it refuse salary questions?",
                        "Q4?",
                        "Q5?",
                        "Q6 should be truncated!",
                    ]
                }
            )
        return make_json_str(
            {
                "agent_purpose": "Answer shore staff HR policy questions",
                "scope": "Leave and attendance policies only",
                "audience": "Shore staff",
                "tone": "Professional and concise",
                "must_answer_topics": ["Annual leave", "Sick leave"],
                "must_refuse_topics": ["Salary bands"],
                "requested_tools": ["calculator"],
                "assumptions": [],
                "unresolved_ambiguities": [],
            }
        )

    answers = iter(["Yes, shore staff only", "Professional", "Yes, refuse salary", "Yes", "No"])
    intake = IntakeInterviewer(ScriptedMockProvider(handler))
    req = intake.run(
        brief="I need an HR policy assistant for shore staff.",
        docs_dir=Path("demos/hr_policy/documents"),
        mode=IntakeMode.INTERACTIVE,
        ask_fn=lambda _: next(answers),
    )
    assert req.intake_mode == IntakeMode.INTERACTIVE
    assert len(req.clarifying_qa) == 5
    assert req.clarifying_qa[0].answer == "Yes, shore staff only"
    assert "shore_staff_leave_policy.pdf" in req.source_files_inspected


@pytest.mark.unit
def test_intake_unattended_records_assumptions() -> None:
    def handler(messages, json_mode: bool) -> str:
        return make_json_str(
            {
                "agent_purpose": "Procurement lookup assistant",
                "scope": "Spares catalogue and supplier terms",
                "audience": "Marine buyers",
                "tone": "Concise",
                "must_answer_topics": ["Part prices", "Lead times"],
                "must_refuse_topics": ["Customs brokerage"],
                "requested_tools": ["csv_lookup", "calculator", "nonexistent_tool"],
                "assumptions": ["Assumed USD currency by default."],
                "unresolved_ambiguities": ["Emergency air freight priority threshold unspecified."],
            }
        )

    intake = IntakeInterviewer(ScriptedMockProvider(handler))
    req = intake.run(
        brief="Need a ship-spares procurement assistant.",
        docs_dir=Path("demos/ship_spares/documents"),
        mode=IntakeMode.UNATTENDED,
    )
    assert req.intake_mode == IntakeMode.UNATTENDED
    assert len(req.clarifying_qa) == 0
    assert req.requested_tools == ["csv_lookup", "calculator"]
    assert req.assumptions == ["Assumed USD currency by default."]


@pytest.mark.unit
def test_groundability_guard_detects_partial_and_ungroundable_and_strips_fake_files() -> None:
    req = RequirementsDocument(
        brief="Answer shore leave policy and offshore seafarer payroll taxes.",
        agent_purpose="HR assistant",
        scope="Leave & payroll",
        audience="Staff",
        tone="Neutral",
        must_answer_topics=["Annual leave entitlement", "Offshore seafarer payroll taxes"],
    )

    def partial_handler(messages, json_mode: bool) -> str:
        return make_json_str(
            {
                "decision": "partially_grounded",
                "can_proceed": True,
                "supported_requirements": ["Annual leave entitlement"],
                "partially_supported_requirements": [],
                "unsupported_requirements": ["Offshore seafarer payroll taxes"],
                "ambiguous_requirements": [],
                "required_refusals": ["Offshore seafarer payroll taxes"],
                "evidence_references": [
                    {
                        "source_file": "shore_staff_leave_policy.pdf",
                        "page_or_row": "page 1",
                        "excerpt": "24 working days of paid annual leave",
                        "supports_topic": "Annual leave entitlement",
                    },
                    {
                        "source_file": "hallucinated_payroll.pdf",
                        "page_or_row": "page 99",
                        "excerpt": "Fake quote",
                        "supports_topic": "Payroll",
                    },
                ],
                "reasoning": "Payroll taxes are not in HR PDFs.",
            }
        )

    guard = GroundabilityGuard(ScriptedMockProvider(partial_handler))
    report, updated_req = guard.evaluate(req, Path("demos/hr_policy/documents"))
    assert report.decision == GroundabilityDecision.PARTIALLY_GROUNDED
    assert report.can_proceed is True
    assert len(report.evidence_references) == 1
    assert report.evidence_references[0].source_file == "shore_staff_leave_policy.pdf"
    assert "Offshore seafarer payroll taxes" in updated_req.must_refuse_topics

    def ungroundable_handler(messages, json_mode: bool) -> str:
        return make_json_str(
            {
                "decision": "ungroundable",
                "can_proceed": False,
                "supported_requirements": [],
                "partially_supported_requirements": [],
                "unsupported_requirements": ["Live stock market trading predictions"],
                "ambiguous_requirements": [],
                "required_refusals": ["Live stock market trading predictions"],
                "evidence_references": [],
                "reasoning": "Documents only cover HR leave/attendance.",
            }
        )

    guard_fail = GroundabilityGuard(ScriptedMockProvider(ungroundable_handler))
    bad_report, _ = guard_fail.evaluate(req, Path("demos/hr_policy/documents"))
    assert bad_report.decision == GroundabilityDecision.UNGROUNDABLE
    assert bad_report.can_proceed is False
