"""Ollama local model provider implementation."""

from __future__ import annotations

import time
from typing import Any

import httpx

from forgeai.core.exceptions import ModelUnavailableError
from forgeai.providers.base import LLMMessage, LLMProvider, LLMResponse, ProviderHealth, UsageTracker


class OllamaProvider(LLMProvider):
    """Calls a local or networked Ollama server over its REST API."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:7b",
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

    @property
    def provider_name(self) -> str:
        return "ollama"

    def check_health(self) -> ProviderHealth:
        url = f"{self.base_url}/api/tags"
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(url)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            return ProviderHealth(
                provider=self.provider_name,
                endpoint=self.base_url,
                model=self.model,
                available=False,
                model_found=False,
                message=f"Ollama runtime unreachable at {self.base_url}: {exc}",
                setup_hint=(
                    "Install and start Ollama: curl -fsSL https://ollama.com/install.sh | sh && "
                    f"ollama serve & ollama pull {self.model}"
                ),
            )

        models = [m.get("name", "") for m in data.get("models", []) if isinstance(m, dict)]
        # Match exact name or tagless prefix (e.g. qwen2.5:7b)
        model_found = any(m == self.model or m.split(":")[0] == self.model for m in models)
        if not model_found:
            return ProviderHealth(
                provider=self.provider_name,
                endpoint=self.base_url,
                model=self.model,
                available=True,
                model_found=False,
                available_models=models,
                message=f"Ollama is running, but configured model '{self.model}' is not pulled.",
                setup_hint=f"Run: ollama pull {self.model}",
            )

        return ProviderHealth(
            provider=self.provider_name,
            endpoint=self.base_url,
            model=self.model,
            available=True,
            model_found=True,
            available_models=models,
            message=f"Ollama ready with model '{self.model}'.",
        )

    def _complete(
        self,
        messages: list[LLMMessage],
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        url = f"{self.base_url}/api/chat"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {
                "temperature": self.temperature if temperature is None else temperature,
                "num_ctx": 4096,
                "num_predict": 1400,
            },
        }
        if json_mode:
            payload["format"] = "json"

        t0 = time.perf_counter()
        timeout_cfg = httpx.Timeout(timeout=float(self.timeout_seconds), connect=10.0)
        data: dict[str, Any] = {}
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=timeout_cfg) as client:
                    resp = client.post(url, json=payload)
                    if resp.status_code == 404:
                        raise ModelUnavailableError(
                            f"Ollama model '{self.model}' not found at {self.base_url}. Run: ollama pull {self.model}"
                        )
                    if resp.status_code >= 500 and attempt < self.max_retries:
                        last_exc = httpx.HTTPStatusError(
                            f"Server error {resp.status_code}", request=resp.request, response=resp
                        )
                        time.sleep(3.0 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    last_exc = None
                    break
            except httpx.TimeoutException as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(3.0 * (attempt + 1))
                    continue
                raise ModelUnavailableError(
                    f"Ollama request timed out after {self.timeout_seconds}s. "
                    "Increase FORGEAI_TIMEOUT_SECONDS in .env or config/default.yaml if running on CPU."
                ) from exc
            except httpx.ConnectError as exc:
                raise ModelUnavailableError(
                    f"Cannot connect to Ollama at {self.base_url}. Ensure Ollama is installed and running (`ollama serve`)."
                ) from exc
            except httpx.HTTPError as exc:
                raise ModelUnavailableError(f"Ollama HTTP error: {exc}") from exc

        if last_exc is not None:
            raise ModelUnavailableError(f"Ollama HTTP error after retries: {last_exc}") from last_exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        content = data.get("message", {}).get("content", "")
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        return LLMResponse(
            content=content,
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
        )
