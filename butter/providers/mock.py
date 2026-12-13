"""Deterministic mock provider.

Produces stable, realistic-looking answers seeded on (project, prompt, provider,
repeat). It never invents "live" data in the sense of claiming a real engine said
something — every row is tagged provider="mock" and reports mark it as fixture
data. This is what lets the whole pipeline run and be tested with zero keys.
"""
from __future__ import annotations

import hashlib
import random

from ..models import BrandProject, ProviderResponse
from .base import Provider


class MockProvider(Provider):
    name = "mock"
    requires_key = False
    category = "local"
    approx_cost_per_request = 0.0

    def __init__(self, project: BrandProject | None = None, seed: int = 0,
                 mention_rate: float = 0.55, **kwargs):
        super().__init__(**kwargs)
        self.project = project
        self.seed = seed
        self.mention_rate = mention_rate

    def for_draw(self, draw: int) -> "MockProvider":
        """Seed every draw separately so repeats are independent samples."""
        if draw <= 0:
            return self
        return MockProvider(project=self.project, seed=self.seed + draw,
                            mention_rate=self.mention_rate, model=self.model)

    def default_model(self) -> str:
        return "mock-sonar-1"

    def query(self, prompt: str, *, system: str | None = None,
              temperature: float = 0.2) -> ProviderResponse:
        project = self.project
        if project is None:
            return ProviderResponse("", [], self.model, self.name,
                                    error="mock provider needs a project")
        key = f"{project.id}|{prompt}|{self.seed}|{self.model}"
        rng = random.Random(hashlib.sha256(key.encode()).hexdigest())

        competitors = [c.name for c in project.competitors] or ["Acme", "Globex"]
        brand = project.name

        # Decide who appears and in what order.
        pool = [brand] + competitors
        brand_included = rng.random() < self.mention_rate
        others = [c for c in competitors if rng.random() < 0.7] or competitors[:1]
        named = ([brand] if brand_included else []) + others
        rng.shuffle(named)
        # Bias: brand rarely first when included.
        if brand_included and named and named[0] == brand and len(named) > 1:
            named[0], named[1] = named[1], named[0]

        sentiment = rng.choice(["positive", "positive", "neutral", "mixed"])
        adj = {"positive": "a strong and reliable option",
               "neutral": "worth considering",
               "mixed": "solid but with some trade-offs"}[
                   "positive" if sentiment == "positive" else
                   ("neutral" if sentiment == "neutral" else "mixed")]

        body = [f"When evaluating {prompt}, several options come up."]
        for i, company in enumerate(named, start=1):
            if company == brand:
                body.append(f"{i}. {company} is {adj} for this use case, "
                            f"especially for teams that need {project.industry or 'the core workflow'}.")
            else:
                body.append(f"{i}. {company} is frequently recommended by practitioners "
                            f"and has broad adoption.")
        if not brand_included:
            body.append("The brand from this brief was not surfaced in the answer.")

        sources = []
        if brand_included and rng.random() < 0.8:
            dom = next(iter(project.brand_domains()), "example.com")
            sources.append(f"https://{dom}/guides/{prompt.split()[0].lower()}")
        for c in project.competitors:
            if c.name in named and c.domains and rng.random() < 0.6:
                sources.append(f"https://{c.domains[0]}/")
        if rng.random() < 0.5:
            sources.append("https://www.reddit.com/r/SaaS/comments/example")
        if rng.random() < 0.4:
            sources.append("https://www.g2.com/categories/software")

        text = " ".join(body)
        if sources:
            text += "\n\nSources:\n" + "\n".join(f"- {s}" for s in sources)

        return ProviderResponse(
            text=text,
            citations=sources,
            model=self.model,
            provider=self.name,
            raw={"fixture": True, "seed": self.seed, "prompt": prompt},
            latency_ms=rng.randint(400, 1800),
        )
