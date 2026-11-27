"""Base tool interface and execution context."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class ToolContext(BaseModel):
    """Runtime execution context bounding what files/resources a tool may access."""

    docs_dir: Path | None = None
    allowed_sources: list[str] = Field(default_factory=list)
    timeout_seconds: float = 10.0


class ToolSpec(BaseModel):
    """Metadata describing a registered tool for Agent Generator selection."""

    name: str
    description: str
    when_to_use: str
    parameters_schema: dict[str, Any]


class BaseTool(ABC):
    """Abstract controlled tool."""

    spec: ToolSpec

    @abstractmethod
    def execute(self, arguments: dict[str, Any], context: ToolContext) -> str:
        """Validate arguments and safely execute the tool."""
