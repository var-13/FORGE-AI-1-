"""OpenAI-compatible API provider implementation."""

from __future__ import annotations

import time
from typing import Any

import httpx

from forgeai.core.exceptions import ModelUnavailableError
from forgeai.providers.base import LLMMessage, LLMProvider, LLMResponse, ProviderHealth, UsageTracker


class OpenAICompatibleProvider(LLMProvider):
    """Calls any OpenAI-compatible /chat/completions endpoint using env credentials."""

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        temperature: float = 0.2,
        timeout_seconds: int = 120,
        max_retries: int = 2,
        tracker: UsageTracker | None = None,
    ) -> None:
        super().__init__(
            model=model,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            tracker=tracker,
        )
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    @property
    def provider_name(self) -> str:
        return "openai_compatible"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def check_health(self) -> ProviderHealth:
        if not self.api_key and "localhost" not in self.base_url and "127.0.0.1" not in self.base_url:
            return ProviderHealth(
                provider=self.provider_name,
                endpoint=self.base_url,
                model=self.model,
                available=False,
                model_found=False,
                message="API key missing for OpenAI-compatible remote endpoint.",
                setup_hint="Set FORGEAI_OPENAI_API_KEY (or OPENAI_API_KEY) in your environment or .env file.",
            )

        url = f"{self.base_url}/models"
        try:
            with httpx.Client(timeout=8.0) as client:
                resp = client.get(url, headers=self._headers())
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            return ProviderHealth(
                provider=self.provider_name,
                endpoint=self.base_url,
                model=self.model,
                available=False,
                model_found=False,
                message=f"OpenAI-compatible endpoint unreachable at {self.base_url}: {exc}",
                setup_hint="Check FORGEAI_OPENAI_BASE_URL and FORGEAI_OPENAI_API_KEY.",
            )

        models = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)]
        model_found = (self.model in models) if models else True
        return ProviderHealth(
            provider=self.provider_name,
            endpoint=self.base_url,
            model=self.model,
            available=True,
            model_found=model_found,
            available_models=models[:25],
            message=(
                f"Endpoint ready; model '{self.model}' available."
                if model_found
                else f"Endpoint reachable, but model '{self.model}' was not listed in /models."
            ),
            setup_hint="" if model_found else "Verify FORGEAI_MODEL matches a valid model ID on the endpoint.",
        )

    def _complete(
        self,
        messages: list[LLMMessage],
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        if not self.api_key and "localhost" not in self.base_url and "127.0.0.1" not in self.base_url:
            raise ModelUnavailableError(
                "Missing API key for OpenAI-compatible provider. Set FORGEAI_OPENAI_API_KEY in .env."
            )

        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self.temperature if temperature is None else temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=float(self.timeout_seconds)) as client:
                resp = client.post(url, headers=self._headers(), json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise ModelUnavailableError(f"OpenAI-compatible request failed: {exc}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        choices = data.get("choices", [])
        content = choices[0].get("message", {}).get("content", "") if choices else ""
        usage = data.get("usage", {})
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        return LLMResponse(
            content=content,
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
        )
