"""Provider registry. Resolves a project's provider config into instances."""
from __future__ import annotations

from ..models import BrandProject
from .anthropic import AnthropicProvider
from .base import Provider
from .brightdata import BrightDataProvider
from .dataforseo import DataForSEOProvider
from .gemini import GeminiProvider
from .groq import GroqProvider
from .mock import MockProvider
from .ollama import OllamaProvider
from .openai_compat import OpenAICompatProvider
from .openrouter import OpenRouterProvider
from .perplexity import PerplexityProvider
from .searchapi import SearchApiProvider

PROVIDER_TYPES: dict[str, type[Provider]] = {
    "mock": MockProvider,
    "openai_compat": OpenAICompatProvider,
    "openai": OpenAICompatProvider,
    "anthropic": AnthropicProvider,
    "perplexity": PerplexityProvider,
    "gemini": GeminiProvider,
    "openrouter": OpenRouterProvider,
    "groq": GroqProvider,
    "ollama": OllamaProvider,
    "dataforseo": DataForSEOProvider,
    "searchapi": SearchApiProvider,
    "brightdata": BrightDataProvider,
}


def build_providers(project: BrandProject, only: list[str] | None = None) -> dict[str, Provider]:
    """Instantiate every provider the project explicitly configures.

    `only` optionally restricts to the named subset (used by the CLI --provider).
    Falls back to a single mock provider when nothing is configured.
    """
    configured = project.providers or {}
    if not configured:
        configured = {"mock": {"type": "mock"}}

    if only:
        unknown = [n for n in only if n not in configured]
        if unknown:
            raise ValueError(
                f"unknown provider(s) {unknown}; "
                f"configured: {sorted(configured)}")

    out: dict[str, Provider] = {}
    for name, cfg in configured.items():
        if only and name not in only:
            continue
        cfg = dict(cfg or {})
        ptype = cfg.pop("type", name)
        cls = PROVIDER_TYPES.get(ptype)
        if cls is None:
            raise ValueError(f"unknown provider type '{ptype}' for '{name}'")
        if ptype == "mock" or cls is MockProvider:
            out[name] = MockProvider(project=project, **cfg)
        else:
            out[name] = cls(**cfg)
    if not out:
        out["mock"] = MockProvider(project=project)
    return out


def provider_matrix(project: BrandProject) -> list[dict]:
    """Describe configured providers without making network calls."""
    return [p.config_summary() for p in build_providers(project).values()]


def provider_registry() -> list[dict]:
    """Describe every known provider type without instantiating anything.

    One entry per type key in PROVIDER_TYPES, with the metadata needed to
    validate config and print what engines are wired up: name, key env var,
    category, whether a key is required, and an approximate per-request cost.
    """
    out: list[dict] = []
    for ptype, cls in PROVIDER_TYPES.items():
        out.append({
            "type": ptype,
            "name": cls.name,
            "key_env": cls.key_env,
            "category": getattr(cls, "category", "api"),
            "requires_key": cls.requires_key,
            "approx_cost_per_request": getattr(cls, "approx_cost_per_request", 0.0),
        })
    return out
