"""Controlled ToolRegistry and AgentRegistry with permission enforcement."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from forgeai.core.exceptions import AgentValidationError, ToolExecutionError
from forgeai.core.schemas import AgentDefinition
from forgeai.tools.base import BaseTool, ToolContext, ToolSpec
from forgeai.tools.calculator import CalculatorTool
from forgeai.tools.csv_lookup import CsvLookupTool
from forgeai.tools.current_time import CurrentTimeTool
from forgeai.tools.public_api import PublicApiTool


class ToolRegistry:
    """Maintains approved tools and enforces explicit per-agent tool permissions."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}
        self.register(CsvLookupTool())
        self.register(CalculatorTool())
        self.register(PublicApiTool())
        self.register(CurrentTimeTool())

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.spec.name] = tool

    def list_specs(self) -> list[ToolSpec]:
        return [tool.spec for tool in self._tools.values()]

    def valid_tool_names(self) -> set[str]:
        return set(self._tools.keys())

    def get(self, name: str) -> BaseTool:
        if name not in self._tools:
            raise ToolExecutionError(f"Unknown tool '{name}'. Available: {sorted(self._tools.keys())}")
        return self._tools[name]

    def execute_for_agent(
        self,
        agent: AgentDefinition,
        tool_name: str,
        arguments: dict[str, Any],
        context: ToolContext,
    ) -> str:
        if tool_name not in agent.tool_permissions:
            raise ToolExecutionError(
                f"Permission denied: tool '{tool_name}' is not authorized for agent '{agent.agent_name}'. "
                f"Allowed tools: {agent.tool_permissions}"
            )
        tool = self.get(tool_name)
        return tool.execute(arguments, context)


class AgentRegistry:
    """Validates and registers generated declarative AgentDefinitions."""

    def __init__(self, tool_registry: ToolRegistry | None = None, registry_dir: Path | None = None) -> None:
        self.tool_registry = tool_registry or ToolRegistry()
        self.registry_dir = registry_dir or Path("generated")
        self._agents: dict[str, AgentDefinition] = {}

    def validate_definition(self, definition: AgentDefinition) -> AgentDefinition:
        if not definition.system_prompt.strip():
            raise AgentValidationError("AgentDefinition requires a non-empty system_prompt.")
        if not definition.agent_name.strip():
            raise AgentValidationError("AgentDefinition requires a non-empty agent_name.")
        if not definition.knowledge_sources:
            raise AgentValidationError("AgentDefinition must declare at least one knowledge source.")

        valid_tools = self.tool_registry.valid_tool_names()
        unknown_tools = [t for t in definition.tool_permissions if t not in valid_tools]
        if unknown_tools:
            raise AgentValidationError(
                f"AgentDefinition declares unregistered tools {unknown_tools}. Valid tools: {sorted(valid_tools)}"
            )
        return definition

    def register(self, definition: AgentDefinition, save_path: Path | None = None) -> Path:
        validated = self.validate_definition(definition)
        self._agents[validated.agent_id] = validated

        out_path = save_path or (self.registry_dir / f"{validated.agent_id}.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(validated.model_dump_json(indent=2), encoding="utf-8")
        return out_path

    def load_from_file(self, path: Path) -> AgentDefinition:
        if not path.exists():
            raise AgentValidationError(f"Agent definition file not found: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            definition = AgentDefinition.model_validate(data)
        except Exception as exc:
            raise AgentValidationError(f"Invalid agent definition in '{path}': {exc}") from exc
        return self.validate_definition(definition)
