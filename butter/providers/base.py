"""Provider abstraction. Every engine implements the same tiny interface.

A provider is only ever used if it is explicitly configured in the project file
AND its API key env var is present. Nothing is called implicitly.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any
from ..crawl import read_capped
from ..models import ProviderResponse


# Largest JSON body we will buffer from a provider API (10 MiB). Provider
# responses are small JSON payloads; anything bigger is truncated rather
# than buffered, and the resulting parse error surfaces as a normal error.
MAX_JSON_BODY_BYTES = 10 * 1024 * 1024


def read_json_capped(resp, limit: int = MAX_JSON_BODY_BYTES) -> bytes:
    """Read at most `limit` bytes from a provider API response."""
    return read_capped(resp, limit)


class Provider(ABC):
    name: str = "base"
    requires_key: bool = True
    key_env: str | None = None
    category: str = "api"          # api | scraped | local
    approx_cost_per_request: float = 0.0

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 key_env: str | None = None, **kwargs: Any) -> None:
        self.model = model or self.default_model()
        self.base_url = base_url
        self.key_env = key_env or self.key_env
        self.extra = kwargs

    @abstractmethod
    def default_model(self) -> str:  # pragma: no cover - trivial
        ...

    def api_key(self) -> str | None:
        return os.environ.get(self.key_env) if self.key_env else None

    def available(self) -> bool:
        if not self.requires_key:
            return True
        return bool(self.api_key())

    @abstractmethod
    def query(self, prompt: str, *, system: str | None = None,
              temperature: float = 0.2) -> ProviderResponse:  # pragma: no cover
        ...

    def config_summary(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "model": self.model,
            "available": self.available(),
            "key_env": self.key_env,
            "paid": self.requires_key,
        }
