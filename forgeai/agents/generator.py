"""Agent Generator producing validated declarative AgentDefinitions with minimal tool attachment."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field

from forgeai.core.prompt_loader import load_prompt
from forgeai.core.registry import AgentRegistry, ToolRegistry
from forgeai.core.schemas import (
    AgentDefinition,
    GroundabilityReport,
    OutputContract,
    RequirementsDocument,
    RetrievalConfig,
)
from forgeai.ingestion.cache import get_cached_documents
from forgeai.providers.base import LLMProvider


class _GeneratedAgentPayload(BaseModel):
    agent_name: str
    description: str
    system_prompt: str
    instructions: list[str] = Field(default_factory=list)
    tool_permissions: list[str] = Field(default_factory=list)
    retrieval_config: RetrievalConfig = Field(default_factory=RetrievalConfig)
    refusal_policy: list[str] = Field(default_factory=list)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    constraints: list[str] = Field(default_factory=list)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "forgeai_agent"


def filter_minimal_tools(
    candidate_tools: list[str],
    requirements: RequirementsDocument,
    source_files: list[str],
    valid_tools: set[str],
) -> list[str]:
    """Deterministically enforce minimal tool attachment appropriate to brief and files."""
    combined_text = " ".join(
        [
            requirements.brief,
            requirements.agent_purpose,
            requirements.scope,
            *requirements.must_answer_topics,
        ]
    ).lower()
    has_csv = any(f.lower().endswith(".csv") for f in source_files)

    selected: list[str] = []
    for tool in candidate_tools:
        if tool not in valid_tools:
            continue
        if tool == "csv_lookup" and not has_csv:
            continue
        if tool == "public_weather_api" and not any(
            kw in combined_text for kw in ("weather", "forecast", "temperature", "wind", "meteorolog", "climate")
        ):
            continue
        if tool not in selected:
            selected.append(tool)
    return selected


class AgentGenerator:
    """Synthesizes a declarative AgentDefinition from requirements, groundability, and documents."""

    def __init__(
        self,
        provider: LLMProvider,
        tool_registry: ToolRegistry | None = None,
        agent_registry: AgentRegistry | None = None,
        prompts_dir: Path = Path("prompts"),
    ) -> None:
        self.provider = provider
        self.tool_registry = tool_registry or ToolRegistry()
        self.agent_registry = agent_registry or AgentRegistry(self.tool_registry)
        self.prompts_dir = prompts_dir

    def generate(
        self,
        requirements: RequirementsDocument,
        groundability: GroundabilityReport,
        docs_dir: Path,
        agent_id: str | None = None,
    ) -> AgentDefinition:
        source_names, segments = get_cached_documents(docs_dir)
        tools_text = "\n".join(
            f"- {s.name}: {s.description} | Attach rule: {s.when_to_use}"
            for s in self.tool_registry.list_specs()
        )
        file_types = sorted({seg.file_type for seg in segments})

        system_prompt = load_prompt("generator/generate_agent.txt", self.prompts_dir)
        compact_req = (
            f"Purpose: {requirements.agent_purpose}\n"
            f"Scope: {requirements.scope}\n"
            f"Audience: {requirements.audience} | Tone: {requirements.tone}\n"
            f"Must Answer: {requirements.must_answer_topics}\n"
            f"Must Refuse: {requirements.must_refuse_topics}\n"
            f"Requested Tools: {requirements.requested_tools}"
        )
        compact_guard = (
            f"Decision: {groundability.decision.value}\n"
            f"Supported: {groundability.supported_requirements}\n"
            f"Required Refusals: {groundability.required_refusals}"
        )
        user_msg = (
            f"Requirements Summary:\n{compact_req}\n\n"
            f"Groundability Summary:\n{compact_guard}\n\n"
            f"Document Inventory:\nFiles: {source_names}\nFile types: {file_types}\n\n"
            f"Tool Registry:\n{tools_text}"
        )

        payload = self.provider.generate_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
            schema=_GeneratedAgentPayload,
        )

        minimal_tools = filter_minimal_tools(
            candidate_tools=payload.tool_permissions,
            requirements=requirements,
            source_files=source_names,
            valid_tools=self.tool_registry.valid_tool_names(),
        )

        merged_refusal_policy = list(
            dict.fromkeys(
                [
                    *payload.refusal_policy,
                    *(f"Refuse requests about: {topic}" for topic in requirements.must_refuse_topics),
                ]
            )
        )

        resolved_id = agent_id or _slugify(payload.agent_name)
        definition = AgentDefinition(
            agent_id=resolved_id,
            agent_name=payload.agent_name,
            version=1,
            description=payload.description,
            system_prompt=payload.system_prompt,
            instructions=payload.instructions,
            knowledge_sources=source_names,
            docs_dir=docs_dir.as_posix(),
            retrieval_config=payload.retrieval_config,
            tool_permissions=minimal_tools,
            refusal_policy=merged_refusal_policy,
            output_contract=payload.output_contract,
            constraints=payload.constraints,
        )
        return self.agent_registry.validate_definition(definition)
