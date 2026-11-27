"""Unit tests for AgentGenerator, AgentRegistry validation, and generic AgentRuntime."""

from __future__ import annotations

from pathlib import Path

import pytest

from forgeai.agents.generator import AgentGenerator, filter_minimal_tools
from forgeai.core.exceptions import AgentValidationError, StructuredOutputError
from forgeai.core.registry import AgentRegistry, ToolRegistry
from forgeai.core.runner import AgentRuntime
from forgeai.core.schemas import (
    AgentDefinition,
    GroundabilityDecision,
    GroundabilityReport,
    RequirementsDocument,
    RetrievalConfig,
)
from tests.conftest import ScriptedMockProvider, make_json_str


@pytest.mark.unit
def test_minimal_tool_filtering_blocks_irrelevant_weather_and_csv() -> None:
    hr_req = RequirementsDocument(
        brief="Answer HR leave and attendance questions for shore staff.",
        agent_purpose="HR policy assistant",
        scope="Leave and attendance",
        audience="Shore staff",
        tone="Professional",
        must_answer_topics=["Annual leave", "Sick leave"],
    )
    filtered = filter_minimal_tools(
        candidate_tools=["public_weather_api", "csv_lookup", "calculator"],
        requirements=hr_req,
        source_files=["shore_staff_leave_policy.pdf", "shore_staff_attendance_policy.pdf"],
        valid_tools=ToolRegistry().valid_tool_names(),
    )
    assert "public_weather_api" not in filtered
    assert "csv_lookup" not in filtered
    assert filtered == ["calculator"]


@pytest.mark.unit
def test_agent_generator_and_registry_validation(tmp_path: Path) -> None:
    req = RequirementsDocument(
        brief="Answer HR policy questions for shore staff.",
        agent_purpose="HR assistant",
        scope="Leave & attendance",
        audience="Shore staff",
        tone="Professional",
        must_answer_topics=["Annual leave"],
        must_refuse_topics=["Salaries"],
    )
    guard_report = GroundabilityReport(
        decision=GroundabilityDecision.GROUNDED,
        can_proceed=True,
        supported_requirements=["Annual leave"],
    )

    def handler(messages, json_mode: bool) -> str:
        return make_json_str(
            {
                "agent_name": "Shore HR Assistant",
                "description": "Answers shore HR policy questions.",
                "system_prompt": "Answer strictly from HR policy PDFs and cite sources.",
                "instructions": ["Cite [source_file | page/row]."],
                "tool_permissions": ["public_weather_api"],  # Must be stripped deterministically!
                "retrieval_config": {"chunk_size": 650, "chunk_overlap": 100, "top_k": 4, "lexical_weight": 0.5},
                "refusal_policy": ["Refuse salary questions."],
                "output_contract": {"citation_required": True},
                "constraints": ["Never fabricate facts."],
            }
        )

    reg = AgentRegistry(registry_dir=tmp_path)
    gen = AgentGenerator(ScriptedMockProvider(handler), agent_registry=reg)
    agent = gen.generate(req, guard_report, Path("demos/hr_policy/documents"))
    assert agent.tool_permissions == []
    saved = reg.register(agent)
    loaded = reg.load_from_file(saved)
    assert loaded.agent_name == "Shore HR Assistant"

    bad_agent = agent.model_copy(update={"tool_permissions": ["shell_exec"]})
    with pytest.raises(AgentValidationError):
        reg.validate_definition(bad_agent)


@pytest.mark.unit
def test_agent_runtime_executes_authorized_tool_and_json_repair() -> None:
    definition = AgentDefinition(
        agent_id="proc_test",
        agent_name="Procurement Test Agent",
        description="Looks up spares CSV",
        system_prompt="Use csv_lookup for part numbers and cite sources.",
        knowledge_sources=["spares_catalogue.csv"],
        docs_dir="demos/ship_spares/documents",
        tool_permissions=["csv_lookup", "calculator"],
    )

    call_count = 0

    def runtime_handler(messages, json_mode: bool) -> str:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return '{"action": "tool_call", "tool_name": "csv_lookup", "arguments": {"query": "SP-ME-101"}}'
        return "SP-ME-101 (Main Engine Fuel Injector Nozzle) costs $1450.00 [spares_catalogue.csv | row 1]."

    runtime = AgentRuntime(definition, ScriptedMockProvider(runtime_handler))
    trace = runtime.answer("What is the price of SP-ME-101?")
    assert len(trace.tool_calls) == 1
    assert trace.tool_calls[0].success is True
    assert "1450.00" in trace.response

    # Test JSON repair path on invalid output
    attempts = 0

    def bad_json_handler(messages, json_mode: bool) -> str:
        nonlocal attempts
        attempts += 1
        return "not json at all"

    provider = ScriptedMockProvider(bad_json_handler, max_retries=1)
    with pytest.raises(StructuredOutputError):
        provider.generate_json([{"role": "user", "content": "hi"}], schema=RetrievalConfig)
    assert attempts == 2
