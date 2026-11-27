"""Shared test fixtures and scripted mock LLM provider for ForgeAI tests."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from forgeai.providers.base import LLMMessage, LLMProvider, LLMResponse, ProviderHealth, UsageTracker


class ScriptedMockProvider(LLMProvider):
    """Deterministic mock LLMProvider driven by a handler function."""

    def __init__(
        self,
        handler: Callable[[list[LLMMessage], bool], str],
        model: str = "mock-qwen2.5:7b",
        max_retries: int = 2,
        tracker: UsageTracker | None = None,
    ) -> None:
        super().__init__(model=model, max_retries=max_retries, tracker=tracker)
        self._handler = handler
        self.calls: list[list[LLMMessage]] = []

    @property
    def provider_name(self) -> str:
        return "mock"

    def check_health(self) -> ProviderHealth:
        return ProviderHealth(
            provider="mock",
            endpoint="mock://local",
            model=self.model,
            available=True,
            model_found=True,
            available_models=[self.model],
            message="Mock provider ready.",
        )

    def _complete(
        self,
        messages: list[LLMMessage],
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.calls.append(messages)
        content = self._handler(messages, json_mode)
        return LLMResponse(
            content=content,
            model=self.model,
            prompt_tokens=50,
            completion_tokens=40,
            total_tokens=90,
            latency_ms=5.0,
        )


def make_json_str(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)
