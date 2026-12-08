"""Google Gemini provider (generateContent REST API).

POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key=...
Text comes from candidates[].content.parts[].text; citations come from
candidates[].groundingMetadata.citationSources[].uri and groundingChunks[].web.uri.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request

from ..models import ProviderResponse
from .base import Provider, read_json_capped


class GeminiProvider(Provider):
    name = "gemini"
    key_env = "GEMINI_API_KEY"
    category = "api"
    approx_cost_per_request = 0.0001  # flash-lite class, short grounded answer

    def default_model(self) -> str:
        return "gemini-2.5-flash-lite"

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 key_env: str | None = None, **kwargs):
        super().__init__(model=model, base_url=base_url, key_env=key_env, **kwargs)
        self.base_url = (self.base_url or
                         "https://generativelanguage.googleapis.com/v1beta").rstrip("/")

    def query(self, prompt: str, *, system: str | None = None,
              temperature: float = 0.2, timeout: int = 60) -> ProviderResponse:
        started = time.time()
        if not self.available():
            return ProviderResponse("", [], self.model, self.name,
                                    error=f"missing env {self.key_env}")
        url = (f"{self.base_url}/models/{urllib.parse.quote(self.model, safe='')}"
               f":generateContent?key={self.api_key()}")
        payload: dict = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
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

        text = ""
        citations: list[str] = []
        for cand in data.get("candidates") or []:
            content = cand.get("content") or {}
            for part in content.get("parts") or []:
                if isinstance(part, dict) and part.get("text"):
                    text += part["text"]
            gm = cand.get("groundingMetadata") or {}
            for src in gm.get("citationSources") or []:
                if isinstance(src, dict) and src.get("uri"):
                    citations.append(src["uri"])
            for chunk in gm.get("groundingChunks") or []:
                web = chunk.get("web") if isinstance(chunk, dict) else None
                if isinstance(web, dict) and web.get("uri"):
                    citations.append(web["uri"])

        # de-dupe while preserving order
        seen: set[str] = set()
        unique = [u for u in citations if not (u in seen or seen.add(u))]

        return ProviderResponse(
            text=text,
            citations=unique,
            model=self.model,
            provider=self.name,
            raw={"usage": data.get("usageMetadata", {}),
                 "candidates": len(data.get("candidates") or [])},
            latency_ms=int((time.time() - started) * 1000),
        )
