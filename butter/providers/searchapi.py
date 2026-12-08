"""SearchApi.io provider (scraped Google SERP + AI Overview).

GET https://www.searchapi.io/api/v1/search?engine=google&q=...&api_key=...
Text comes from the ai_overview block (when present) with organic snippets as
fallback; citations come from organic_results[].link and ai_overview references.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request

from ..models import ProviderResponse
from .base import Provider, read_json_capped


class SearchApiProvider(Provider):
    name = "searchapi"
    key_env = "SEARCHAPI_API_KEY"
    category = "scraped"
    approx_cost_per_request = 0.001  # depends on plan tier

    def default_model(self) -> str:
        return "google"

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 key_env: str | None = None, engine: str = "google", **kwargs):
        super().__init__(model=model, base_url=base_url, key_env=key_env, **kwargs)
        self.base_url = (self.base_url or "https://www.searchapi.io/api/v1").rstrip("/")
        self.engine = engine

    def query(self, prompt: str, *, system: str | None = None,
              temperature: float = 0.2, timeout: int = 60) -> ProviderResponse:
        started = time.time()
        if not self.available():
            return ProviderResponse("", [], self.model, self.name,
                                    error=f"missing env {self.key_env}")
        params = urllib.parse.urlencode(
            {"engine": self.engine, "q": prompt, "api_key": self.api_key()})
        req = urllib.request.Request(
            f"{self.base_url}/search?{params}",
            headers={"Accept": "application/json"},
            method="GET",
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

        ai_overview = data.get("ai_overview") or {}
        if not isinstance(ai_overview, dict):
            ai_overview = {}
        overview_text = ai_overview.get("text") or ""

        citations: list[str] = []
        snippets: list[str] = []
        for r in data.get("organic_results") or []:
            if not isinstance(r, dict):
                continue
            link = r.get("link")
            if link:
                citations.append(link)
            parts = [p for p in (r.get("title"), r.get("snippet") or r.get("description")) if p]
            if parts:
                snippets.append(": ".join(parts))
        for ref in ai_overview.get("references") or []:
            if isinstance(ref, dict) and ref.get("link"):
                citations.append(ref["link"])

        return ProviderResponse(
            text=overview_text or "\n\n".join(snippets),
            citations=citations,
            model=self.model,
            provider=self.name,
            raw={"ai_overview": bool(overview_text), "organic_results": len(citations)},
            latency_ms=int((time.time() - started) * 1000),
        )
