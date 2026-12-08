"""Anthropic Messages API provider."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from ..models import ProviderResponse
from .base import Provider, read_json_capped


class AnthropicProvider(Provider):
    name = "anthropic"
    key_env = "ANTHROPIC_API_KEY"
    category = "api"
    approx_cost_per_request = 0.005  # claude-3-5-haiku, short answer

    def default_model(self) -> str:
        return "claude-3-5-haiku-latest"

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 key_env: str | None = None, **kwargs):
        super().__init__(model=model, base_url=base_url, key_env=key_env, **kwargs)
        self.base_url = (self.base_url or "https://api.anthropic.com").rstrip("/")

    def query(self, prompt: str, *, system: str | None = None,
              temperature: float = 0.2, timeout: int = 60) -> ProviderResponse:
        started = time.time()
        if not self.available():
            return ProviderResponse("", [], self.model, self.name,
                                    error=f"missing env {self.key_env}")
        payload = {
            "model": self.model,
            "max_tokens": 1024,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            payload["system"] = system
        req = urllib.request.Request(
            f"{self.base_url}/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "x-api-key": self.api_key() or "",
                     "anthropic-version": "2023-06-01"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(read_json_capped(resp).decode("utf-8"))
        except urllib.error.HTTPError as e:
            return ProviderResponse("", [], self.model, self.name,
                                    error=f"HTTP {e.code}: {e.read()[:200]!r}",
                                    latency_ms=int((time.time() - started) * 1000))
        except Exception as e:
            return ProviderResponse("", [], self.model, self.name,
                                    error=f"{type(e).__name__}: {e}",
                                    latency_ms=int((time.time() - started) * 1000))

        blocks = data.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict))
        return ProviderResponse(
            text=text,
            citations=[],
            model=data.get("model", self.model),
            provider=self.name,
            raw={"usage": data.get("usage", {})},
            latency_ms=int((time.time() - started) * 1000),
        )
