"""Provider abstraction. Every engine implements the same tiny interface.

A provider is only ever used if it is explicitly configured in the project file
AND its API key env var is present. Nothing is called implicitly.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any

from ..models import ProviderResponse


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

    def for_draw(self, draw: int) -> "Provider":
        """The provider instance to use for draw number ``draw`` (0-based).

        A sampling run asks the same prompt several times. Providers whose answer
        is derived from a seed override this so each draw is an independent
        sample; stateless providers return themselves.
        """
        return self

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
