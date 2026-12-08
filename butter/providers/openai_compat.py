"""OpenAI-compatible chat provider.

Works with OpenAI, DeepSeek, Groq, Together, OpenRouter, LM Studio, Ollama and any
other endpoint that speaks POST {base_url}/chat/completions. Buyer's choice: this
one adapter covers the most engines for the least code.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from ..models import ProviderResponse
from .base import Provider, read_json_capped


class OpenAICompatProvider(Provider):
    name = "openai_compat"
    key_env = "OPENAI_API_KEY"
    category = "api"
    approx_cost_per_request = 0.001

    def default_model(self) -> str:
        return "gpt-4o-mini"

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 key_env: str | None = None, **kwargs):
        super().__init__(model=model, base_url=base_url, key_env=key_env, **kwargs)
        self.base_url = (self.base_url or "https://api.openai.com/v1").rstrip("/")

    def query(self, prompt: str, *, system: str | None = None,
              temperature: float = 0.2, timeout: int = 60) -> ProviderResponse:
        started = time.time()
        key = self.api_key()
        if not self.available():
            return ProviderResponse("", [], self.model, self.name,
                                    error=f"missing env {self.key_env}")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(read_json_capped(resp).decode("utf-8"))
        except urllib.error.HTTPError as e:
            return ProviderResponse("", [], self.model, self.name,
                                    error=f"HTTP {e.code}: {e.read()[:200]!r}",
                                    latency_ms=int((time.time() - started) * 1000))
        except Exception as e:  # network/timeout
            return ProviderResponse("", [], self.model, self.name,
                                    error=f"{type(e).__name__}: {e}",
                                    latency_ms=int((time.time() - started) * 1000))

        text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
        citations: list[str] = []
        # Some compatible endpoints return citations/search_results.
        for sr in data.get("search_results", []) or []:
            if isinstance(sr, dict) and sr.get("url"):
                citations.append(sr["url"])
        return ProviderResponse(
            text=text or "",
            citations=citations,
            model=data.get("model", self.model),
            provider=self.name,
            raw={"usage": data.get("usage", {})},
            latency_ms=int((time.time() - started) * 1000),
        )
