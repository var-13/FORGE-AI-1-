"""Loads committed prompt templates from the prompts/ directory."""

from __future__ import annotations

from pathlib import Path

from forgeai.core.exceptions import ConfigurationError


def load_prompt(relative_path: str, prompts_dir: Path = Path("prompts")) -> str:
    """Read a prompt template relative to prompts_dir."""
    target = prompts_dir / relative_path
    if not target.exists():
        raise ConfigurationError(f"Committed prompt template missing: {target}")
    return target.read_text(encoding="utf-8")
