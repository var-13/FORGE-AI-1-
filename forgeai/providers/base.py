"""Base LLM provider contract, health check model, and structured JSON repair."""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from forgeai.core.exceptions import BudgetExceededError, StructuredOutputError

T = TypeVar("T", bound=BaseModel)


class ProviderHealth(BaseModel):
    """Availability status of an LLM runtime and target model."""

    provider: str
    endpoint: str
    model: str
    available: bool
    model_found: bool = False
    available_models: list[str] = []
    message: str
    setup_hint: str = ""


class LLMMessage(BaseModel):
    role: str
    content: str


class LLMResponse(BaseModel):
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0


class UsageTracker(BaseModel):
    """Tracks aggregate LLM calls and token counts across a run."""

    total_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    max_calls: int = 250
    max_tokens: int = 500_000

    def record(self, response: LLMResponse) -> None:
        self.total_calls += 1
        self.prompt_tokens += response.prompt_tokens
        self.completion_tokens += response.completion_tokens
        self.total_tokens += response.total_tokens
        self.total_latency_ms += response.latency_ms

    def check_budget(self) -> None:
        if self.total_calls >= self.max_calls:
            raise BudgetExceededError(f"LLM call budget exceeded ({self.total_calls}/{self.max_calls}).")
        if self.total_tokens >= self.max_tokens:
            raise BudgetExceededError(f"Token budget exceeded ({self.total_tokens}/{self.max_tokens}).")


def extract_json_payload(raw_text: str) -> Any:
    """Extract JSON object or array from raw LLM text output."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Empty LLM response; expected JSON.")

    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fallback: locate first '{' or '[' and matching closing delimiter
    start_positions = [pos for pos in (text.find("{"), text.find("[")) if pos != -1]
    if not start_positions:
        raise ValueError(f"No JSON delimiter found in response: {text[:200]}")

    start = min(start_positions)
    opener = text[start]
    closer = "}" if opener == "{" else "]"
    end = text.rfind(closer)
    if end == -1 or end <= start:
        raise ValueError(f"Unclosed JSON block in response: {text[:200]}")

    candidate = text[start : end + 1]
    return json.loads(candidate)


class LLMProvider(ABC):
    """Abstract base class for local and remote LLM providers."""

    def __init__(
        self,
        model: str,
        temperature: float = 0.2,
        timeout_seconds: int = 120,
        max_retries: int = 2,
        tracker: UsageTracker | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.tracker = tracker or UsageTracker()

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return short provider identifier."""

    @abstractmethod
    def check_health(self) -> ProviderHealth:
        """Verify runtime connectivity and model availability."""

    @abstractmethod
    def _complete(
        self,
        messages: list[LLMMessage],
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Execute raw chat completion against provider."""

    def chat(
        self,
        messages: list[LLMMessage] | list[dict[str, str]],
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Run chat completion with budget enforcement and usage tracking."""
        self.tracker.check_budget()
        normalized = [
            m if isinstance(m, LLMMessage) else LLMMessage(role=m["role"], content=m["content"])
            for m in messages
        ]
        t0 = time.perf_counter()
        response = self._complete(normalized, temperature=temperature, json_mode=json_mode)
        if response.latency_ms <= 0:
            response.latency_ms = (time.perf_counter() - t0) * 1000.0
        if response.total_tokens == 0:
            response.total_tokens = response.prompt_tokens + response.completion_tokens
        self.tracker.record(response)
        return response

    def generate_json(
        self,
        messages: list[LLMMessage] | list[dict[str, str]],
        schema: type[T],
        temperature: float | None = None,
    ) -> T:
        """Generate and validate structured JSON output against a Pydantic schema."""
        normalized = [
            m if isinstance(m, LLMMessage) else LLMMessage(role=m["role"], content=m["content"])
            for m in messages
        ]
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            resp = self.chat(normalized, temperature=temperature, json_mode=True)
            try:
                parsed = extract_json_payload(resp.content)
                return schema.model_validate(parsed)
            except (ValueError, json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    repair_prompt = (
                        "Your previous output could not be validated against the required JSON schema.\n"
                        f"Error: {exc}\n"
                        "Return ONLY valid JSON matching the requested schema, with no extra markdown or commentary."
                    )
                    normalized = [
                        *normalized,
                        LLMMessage(role="assistant", content=resp.content),
                        LLMMessage(role="user", content=repair_prompt),
                    ]

        raise StructuredOutputError(
            f"Failed to obtain valid {schema.__name__} JSON after {self.max_retries + 1} attempts: {last_error}"
        )
