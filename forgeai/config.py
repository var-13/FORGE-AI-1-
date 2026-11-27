"""Configuration management for ForgeAI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class ProviderConfig(BaseModel):
    """LLM provider configuration."""

    name: str = Field(default="ollama", description="ollama | openai_compatible")
    ollama_base_url: str = "http://localhost:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str | None = None
    model: str = "qwen2.5:7b"
    judge_model: str = "qwen2.5:7b"
    temperature: float = 0.2
    judge_temperature: float = 0.0
    timeout_seconds: int = 420
    max_retries: int = 2


class PipelineConfig(BaseModel):
    """Pipeline execution thresholds and limits."""

    max_intake_questions: int = 5
    min_eval_cases: int = 20
    max_optimization_iterations: int = 3
    acceptance_threshold: float = 0.80
    default_chunk_size: int = 700
    default_chunk_overlap: int = 120
    default_top_k: int = 5
    default_lexical_weight: float = 0.55
    max_llm_calls_budget: int = 250
    max_tokens_budget: int = 500_000


class PathsConfig(BaseModel):
    """Filesystem paths for artifacts, prompts, and logs."""

    generated_dir: Path = Path("generated")
    evaluations_dir: Path = Path("evaluations")
    reports_dir: Path = Path("reports")
    logs_dir: Path = Path("logs")
    prompts_dir: Path = Path("prompts")


class ForgeAIConfig(BaseModel):
    """Top-level ForgeAI configuration."""

    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data if isinstance(data, dict) else {}


def load_config(config_path: Path | None = None) -> ForgeAIConfig:
    """Load configuration from .env, YAML file, and environment overrides."""
    load_dotenv(override=False)

    resolved_path = config_path or Path("config/default.yaml")
    raw = _read_yaml(resolved_path)

    cfg = ForgeAIConfig.model_validate(raw)

    # Apply environment variable overrides cleanly
    env = os.environ
    if env.get("FORGEAI_PROVIDER"):
        cfg.provider.name = env["FORGEAI_PROVIDER"].strip()
    if env.get("FORGEAI_OLLAMA_BASE_URL"):
        cfg.provider.ollama_base_url = env["FORGEAI_OLLAMA_BASE_URL"].strip().rstrip("/")
    if env.get("FORGEAI_OPENAI_BASE_URL"):
        cfg.provider.openai_base_url = env["FORGEAI_OPENAI_BASE_URL"].strip().rstrip("/")
    if env.get("FORGEAI_OPENAI_API_KEY") or env.get("OPENAI_API_KEY"):
        cfg.provider.openai_api_key = (
            env.get("FORGEAI_OPENAI_API_KEY") or env.get("OPENAI_API_KEY") or ""
        ).strip() or None
    if env.get("FORGEAI_MODEL"):
        cfg.provider.model = env["FORGEAI_MODEL"].strip()
    if env.get("FORGEAI_JUDGE_MODEL"):
        cfg.provider.judge_model = env["FORGEAI_JUDGE_MODEL"].strip()
    elif env.get("FORGEAI_MODEL"):
        cfg.provider.judge_model = cfg.provider.model
    if env.get("FORGEAI_TEMPERATURE"):
        cfg.provider.temperature = float(env["FORGEAI_TEMPERATURE"])
    if env.get("FORGEAI_JUDGE_TEMPERATURE"):
        cfg.provider.judge_temperature = float(env["FORGEAI_JUDGE_TEMPERATURE"])
    if env.get("FORGEAI_TIMEOUT_SECONDS"):
        cfg.provider.timeout_seconds = int(env["FORGEAI_TIMEOUT_SECONDS"])
    if env.get("FORGEAI_MAX_ITERATIONS"):
        cfg.pipeline.max_optimization_iterations = min(3, int(env["FORGEAI_MAX_ITERATIONS"]))
    if env.get("FORGEAI_PASS_THRESHOLD"):
        cfg.pipeline.acceptance_threshold = float(env["FORGEAI_PASS_THRESHOLD"])
    if env.get("FORGEAI_MIN_EVAL_CASES"):
        cfg.pipeline.min_eval_cases = int(env["FORGEAI_MIN_EVAL_CASES"])

    return cfg
