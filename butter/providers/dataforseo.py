"""DataForSEO SERP provider (scraped Google organic + AI Overview).

Uses Basic auth from two env vars (DATAFORSEO_LOGIN + DATAFORSEO_PASSWORD).
POSTs a single-task array to /v3/serp/google/organic/live/advanced for the
citation URLs + snippets, then /v3/ai_overview/live for the AI Overview text
(best effort). Normalizes both into one ProviderResponse.
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request

from ..models import ProviderResponse
from .base import Provider, read_json_capped


class DataForSEOProvider(Provider):
    name = "dataforseo"
    key_env = "DATAFORSEO_LOGIN"
    password_env = "DATAFORSEO_PASSWORD"
    category = "scraped"
    requires_key = True
    approx_cost_per_request = 0.003  # per SERP task, depends on plan

    def default_model(self) -> str:
        return "google"

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 key_env: str | None = None, password_env: str | None = None,
                 location_code: int = 2840, language_code: str = "en",
                 device: str = "desktop", os_name: str = "windows",
                 depth: int = 10, **kwargs):
        super().__init__(model=model, base_url=base_url, key_env=key_env, **kwargs)
        self.base_url = (self.base_url or "https://api.dataforseo.com/v3").rstrip("/")
        self.password_env = password_env or self.password_env
        self.location_code = location_code
        self.language_code = language_code
        self.device = device
        self.os_name = os_name
        self.depth = depth

    def _credentials(self):
        return os.environ.get(self.key_env), os.environ.get(self.password_env)

    def available(self) -> bool:
        login, password = self._credentials()
        return bool(login and password)

    def _headers(self) -> dict:
        login, password = self._credentials()
        token = base64.b64encode(f"{login}:{password}".encode("utf-8")).decode("ascii")
        return {"Content-Type": "application/json",
                "Authorization": f"Basic {token}"}

    def _task(self, keyword: str) -> list[dict]:
        return [{
            "keyword": keyword,
            "location_code": self.location_code,
            "language_code": self.language_code,
            "device": self.device,
            "os": self.os_name,
            "depth": self.depth,
        }]

    def _post(self, path: str, payload, headers: dict, timeout: int) -> dict:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(read_json_capped(resp).decode("utf-8"))

    @staticmethod
    def _parse_organic(data: dict) -> tuple[str, list[str]]:
        snippets: list[str] = []
        citations: list[str] = []
        for task in data.get("tasks") or []:
            for result in task.get("result") or []:
                for item in result.get("items") or []:
                    if not isinstance(item, dict):
                        continue
                    url = item.get("url")
                    if url:
                        citations.append(url)
                    title = item.get("title") or ""
                    desc = item.get("description") or ""
                    if title or desc:
                        snippets.append(f"{title}: {desc}".strip(" :"))
        return "\n\n".join(snippets), citations

    @staticmethod
    def _parse_ai_overview(data: dict) -> str:
        for task in data.get("tasks") or []:
            for result in task.get("result") or []:
                for item in result.get("items") or []:
                    if isinstance(item, dict) and item.get("text"):
                        return item["text"]
        return ""

    def query(self, prompt: str, *, system: str | None = None,
              temperature: float = 0.2, timeout: int = 90) -> ProviderResponse:
        started = time.time()
        if not self.available():
            return ProviderResponse("", [], self.model, self.name,
                                    error=f"missing env {self.key_env} and {self.password_env}")
        headers = self._headers()

        try:
            organic = self._post("/serp/google/organic/live/advanced",
                                 self._task(prompt), headers, timeout)
        except urllib.error.HTTPError as e:
            return ProviderResponse("", [], self.model, self.name,
                                    error=f"HTTP {e.code}: {e.read()[:200]!r}",
                                    latency_ms=int((time.time() - started) * 1000))
        except Exception as e:
            return ProviderResponse("", [], self.model, self.name,
                                    error=f"{type(e).__name__}: {e}",
                                    latency_ms=int((time.time() - started) * 1000))

        snippets, citations = self._parse_organic(organic)

        overview = ""
        try:
            ai = self._post("/ai_overview/live", self._task(prompt), headers, timeout)
            overview = self._parse_ai_overview(ai)
        except Exception:
            pass  # AI Overview is optional; organic results are enough

        return ProviderResponse(
            text=overview or snippets,
            citations=citations,
            model=self.model,
            provider=self.name,
            raw={"organic_items": len(citations), "ai_overview": bool(overview)},
            latency_ms=int((time.time() - started) * 1000),
        )
