"""Bright Data SERP provider (scraped Google).

Authenticates with a Bearer token (BRIGHTDATA_API_KEY) and POSTs a request body
to https://api.brightdata.com/request. Requires explicit configuration — either
a zone name or a dataset_id — before it will run. The response is a Google SERP
JSON (SerpApi-like shape when brd_json=1); we parse organic_results + ai_overview.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request

from ..models import ProviderResponse
from .base import Provider, read_json_capped


class BrightDataProvider(Provider):
    name = "brightdata"
    key_env = "BRIGHTDATA_API_KEY"
    category = "scraped"
    requires_key = True
    approx_cost_per_request = 0.004  # per SERP request, depends on plan

    def default_model(self) -> str:
        return "google"

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 key_env: str | None = None, dataset_id: str | None = None,
                 zone: str | None = None, **kwargs):
        super().__init__(model=model, base_url=base_url, key_env=key_env, **kwargs)
        self.base_url = (self.base_url or "https://api.brightdata.com").rstrip("/")
        self.dataset_id = dataset_id
        self.zone = zone

    def available(self) -> bool:
        if not self.api_key():
            return False
        return bool(self.dataset_id or self.zone)

    def query(self, prompt: str, *, system: str | None = None,
              temperature: float = 0.2, timeout: int = 90) -> ProviderResponse:
        started = time.time()
        if not self.api_key():
            return ProviderResponse("", [], self.model, self.name,
                                    error=f"missing env {self.key_env}")
        if not (self.dataset_id or self.zone):
            return ProviderResponse("", [], self.model, self.name,
                                    error="missing dataset_id (or zone) configuration")
        payload = {
            "url": f"https://www.google.com/search?q={urllib.parse.quote(prompt)}&brd_json=1",
            "format": "raw",
        }
        if self.zone:
            payload["zone"] = self.zone
        if self.dataset_id:
            payload["dataset_id"] = self.dataset_id
        req = urllib.request.Request(
            f"{self.base_url}/request",
            data=json.dumps(payload).encode("utf-8"),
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

        ai_overview = data.get("ai_overview") or {}
        if not isinstance(ai_overview, dict):
            ai_overview = {}
        overview_text = ai_overview.get("text") or ""

        citations: list[str] = []
        snippets: list[str] = []
        for r in data.get("organic_results") or data.get("organic") or []:
            if not isinstance(r, dict):
                continue
            link = r.get("link") or r.get("url")
            if link:
                citations.append(link)
            parts = [p for p in (r.get("title"), r.get("snippet") or r.get("description")) if p]
            if parts:
                snippets.append(": ".join(parts))
        for ref in ai_overview.get("references") or []:
            if isinstance(ref, dict) and (ref.get("link") or ref.get("url")):
                citations.append(ref.get("link") or ref.get("url"))

        return ProviderResponse(
            text=overview_text or "\n\n".join(snippets),
            citations=citations,
            model=self.model,
            provider=self.name,
            raw={"ai_overview": bool(overview_text), "organic_results": len(citations)},
            latency_ms=int((time.time() - started) * 1000),
        )
