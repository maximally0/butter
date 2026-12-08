"""Perplexity provider (OpenAI-compatible API with native citations).

Perplexity returns a top-level `citations` array of URLs, which we pass straight
through to the analyzer.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from ..models import ProviderResponse
from .base import Provider, read_json_capped


class PerplexityProvider(Provider):
    name = "perplexity"
    key_env = "PERPLEXITY_API_KEY"
    category = "api"
    approx_cost_per_request = 0.002

    def default_model(self) -> str:
        return "sonar"

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 key_env: str | None = None, **kwargs):
        super().__init__(model=model, base_url=base_url, key_env=key_env, **kwargs)
        self.base_url = (self.base_url or "https://api.perplexity.ai").rstrip("/")

    def query(self, prompt: str, *, system: str | None = None,
              temperature: float = 0.2, timeout: int = 90) -> ProviderResponse:
        started = time.time()
        if not self.available():
            return ProviderResponse("", [], self.model, self.name,
                                    error=f"missing env {self.key_env}")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps({"model": self.model, "messages": messages,
                             "temperature": temperature}).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key()}"},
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

        text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
        citations = [c for c in (data.get("citations") or []) if isinstance(c, str)]
        return ProviderResponse(
            text=text or "",
            citations=citations,
            model=data.get("model", self.model),
            provider=self.name,
            raw={"usage": data.get("usage", {})},
            latency_ms=int((time.time() - started) * 1000),
        )
