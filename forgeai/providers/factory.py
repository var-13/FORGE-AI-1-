"""Provider factory resolving generation and judge providers from configuration."""

from __future__ import annotations

from forgeai.config import ForgeAIConfig
from forgeai.core.exceptions import ConfigurationError, ModelUnavailableError
from forgeai.providers.base import LLMProvider, UsageTracker
from forgeai.providers.ollama import OllamaProvider
from forgeai.providers.openai_compatible import OpenAICompatibleProvider


def create_provider(
    cfg: ForgeAIConfig,
    role: str = "generator",
    tracker: UsageTracker | None = None,
) -> LLMProvider:
    """Instantiate configured LLM provider for 'generator' or 'judge' role."""
    p = cfg.provider
    model = p.judge_model if role == "judge" else p.model
    temperature = p.judge_temperature if role == "judge" else p.temperature

    name = p.name.lower().strip()
    if name == "ollama":
        return OllamaProvider(
            base_url=p.ollama_base_url,
            model=model,
            temperature=temperature,
            timeout_seconds=p.timeout_seconds,
            max_retries=p.max_retries,
            tracker=tracker,
        )
    if name in {"openai_compatible", "openai"}:
        return OpenAICompatibleProvider(
            base_url=p.openai_base_url,
            api_key=p.openai_api_key,
            model=model,
            temperature=temperature,
            timeout_seconds=p.timeout_seconds,
            max_retries=p.max_retries,
            tracker=tracker,
        )
    raise ConfigurationError(f"Unsupported provider '{p.name}'. Use 'ollama' or 'openai_compatible'.")


def ensure_provider_ready(provider: LLMProvider) -> None:
    """Raise ModelUnavailableError with actionable setup instructions if provider/model is missing."""
    health = provider.check_health()
    if not health.available or not health.model_found:
        hint = f"\nSetup hint: {health.setup_hint}" if health.setup_hint else ""
        raise ModelUnavailableError(f"{health.message}{hint}")
