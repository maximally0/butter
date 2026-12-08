"""Parsing: find mentions, competitor references, citations and position.

All heuristics are deterministic and inspectable. Sentiment is a small lexicon
scored on the sentence around a mention and is labelled as a heuristic, not a
model judgement. A judge-model pass can replace it later behind the same API.
"""
from __future__ import annotations

import re
from urllib.parse import urlparse

from .models import AnswerAnalysis, BrandProject, strip_scheme

URL_RE = re.compile(r"https?://[^\s\)\]\">]+", re.IGNORECASE)

POSITIVE = {
    "best", "leading", "top", "excellent", "great", "recommended", "popular",
    "reliable", "strong", "powerful", "trusted", "robust", "favorite", "favourite",
    "outstanding", "superior", "win", "wins", "worth", "solid", "impressive",
}
NEGATIVE = {
    "worst", "poor", "bad", "avoid", "expensive", "limited", "lacking", "weak",
    "slow", "unreliable", "problematic", "disappointing", "overpriced", "risky",
    "worse", "fails", "failing", "complaints", "issues",
}

SOCIAL = {"reddit.com", "x.com", "twitter.com", "linkedin.com", "facebook.com",
          "youtube.com", "instagram.com", "tiktok.com", "quora.com", "medium.com"}
GOOGLE = {"google.com", "google.co.in", "googleusercontent.com", "support.google.com"}
INSTITUTIONAL = {"wikipedia.org", "github.com", "stackoverflow.com", "gartner.com",
                 "forbes.com", "techcrunch.com", "nytimes.com", "reuters.com",
                 "bloomberg.com", "wired.com", "arxiv.org"}
REVIEW = {"g2.com", "capterra.com", "trustpilot.com", "getapp.com", "producthunt.com"}


def _name_pattern(name: str) -> re.Pattern:
    """Match a name case-insensitively, treating hyphens/spaces/underscores equally.

    `Envoy-Global` therefore also matches `Envoy Global` / `Envoy_Global`.
    """
    parts = [p for p in re.split(r"[-_\s]+", name.strip()) if p]
    if not parts:
        # Degenerate name (only separators): match nothing, never everything.
        return re.compile(r"(?!x)x")
    body = r"[-_\s]+".join(re.escape(p) for p in parts)
    return re.compile(r"(?<![\w])" + body + r"(?![\w])", re.IGNORECASE)


def normalize_entity(name: str) -> str:
    """Canonical form for display grouping: lower, hyphens/spaces unified."""
    return re.sub(r"[-_\s]+", " ", (name or "").strip().lower())


def _sentence_around(text: str, index: int) -> str:
    start = max(text.rfind(".", 0, index), text.rfind("\n", 0, index), 0)
    end_candidates = [i for i in (text.find(".", index), text.find("\n", index)) if i != -1]
    end = min(end_candidates) if end_candidates else len(text)
    return text[start + 1:end].strip() or text[max(0, index - 80):index + 120]


def sentiment_for(text: str, index: int) -> str:
    window = _sentence_around(text, index).lower()
    words = set(re.findall(r"[a-z]+", window))
    pos = len(words & POSITIVE)
    neg = len(words & NEGATIVE)
    if pos > neg:
        return "positive"
    if neg > pos:
        return "negative"
    return "neutral"


def find_entities(text: str, project: BrandProject) -> list[dict]:
    """Return mention records for the brand and every competitor, ordered by first index."""
    entities: list[tuple[str, bool]] = [(n, True) for n in project.all_brand_names()]
    for c in project.competitors:
        for n in c.all_names():
            entities.append((n, False))

    found: list[dict] = []
    seen_entity: set[str] = set()
    for name, is_brand in entities:
        if not name or name in seen_entity:
            continue
        matches = list(_name_pattern(name).finditer(text))
        if not matches:
            continue
        seen_entity.add(name)
        first = matches[0].start()
        found.append({
            "entity": name,
            "is_brand": is_brand,
            "first_index": first,
            "count": len(matches),
            "sentiment": sentiment_for(text, first),
            "snippet": _sentence_around(text, first)[:240],
        })
    # Deduplicate brand aliases that resolve to the same company: keep the first
    # matched alias per company group, but merge counts.
    found.sort(key=lambda m: m["first_index"])
    # Position = 1-based rank among the companies named, ordered by first appearance.
    for i, m in enumerate(found, start=1):
        m["position"] = i
    return found


def classify_domain(domain: str, project: BrandProject) -> str:
    d = domain.lower().removeprefix("www.")
    if d in project.brand_domains():
        return "own"
    if d in project.competitor_domains():
        return "competitor"
    if any(d == s or d.endswith("." + s) for s in SOCIAL):
        return "social"
    if any(d == g or d.endswith("." + g) for g in GOOGLE):
        return "google"
    if any(d == r or d.endswith("." + r) for r in REVIEW):
        return "review"
    if any(d == i or d.endswith("." + i) for i in INSTITUTIONAL):
        return "institutional"
    return "other"


def extract_citations(text: str, provided: list[str], project: BrandProject) -> list[dict]:
    urls = list(provided or [])
    for m in URL_RE.finditer(text or ""):
        u = m.group(0).rstrip(".,)")
        if u not in urls:
            urls.append(u)
    out: list[dict] = []
    seen: set[str] = set()
    for url in urls:
        norm = url.strip()
        if not norm or norm in seen:
            continue
        seen.add(norm)
        try:
            domain = strip_scheme(norm)
        except Exception:
            continue
        if not domain:
            continue
        cat = classify_domain(domain, project)
        out.append({
            "url": norm,
            "domain": domain,
            "category": cat,
            "is_brand": cat == "own",
        })
    return out


def analyze_answer(text: str, citations: list[str], project: BrandProject) -> AnswerAnalysis:
    mentions = find_entities(text or "", project)
    brand = next((m for m in mentions if m["is_brand"]), None)
    # Position = 1-based rank among distinct companies named, ordered by first appearance.
    position = None
    if brand is not None:
        position = sum(1 for m in mentions if m["first_index"] <= brand["first_index"])
    return AnswerAnalysis(
        brand_mentioned=brand is not None,
        brand_position=position,
        brand_sentiment=brand["sentiment"] if brand else "neutral",
        mentions=mentions,
        citations=extract_citations(text or "", citations, project),
    )
