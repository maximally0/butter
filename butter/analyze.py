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


def _company_pattern(names: list[str]) -> re.Pattern | None:
    """One pattern matching any of a company's names.

    Alternatives are ordered longest first, so "Acme CRM" wins over "Acme" at the
    same offset and one mention is never counted twice.
    """
    usable = sorted({n.strip() for n in names if n and n.strip()},
                    key=len, reverse=True)
    if not usable:
        return None
    return re.compile(
        r"(?<![\w])(?:" + "|".join(re.escape(n) for n in usable) + r")(?![\w])",
        re.IGNORECASE,
    )


def find_entities(text: str, project: BrandProject) -> list[dict]:
    """Return one mention record per company, ordered by first appearance.

    Every alias of a company is merged into that company, so a company is counted
    and ranked once however many of its names the answer uses.
    """
    companies: list[tuple[str, bool, list[str]]] = [
        (project.name, True, project.all_brand_names()),
    ]
    for c in project.competitors:
        companies.append((c.name, False, c.all_names()))

    found: list[dict] = []
    seen_company: set[str] = set()
    for name, is_brand, names in companies:
        key = (name or "").strip().lower()
        if not key or key in seen_company:
            continue
        pattern = _company_pattern(names)
        if pattern is None:
            continue
        matches = list(pattern.finditer(text))
        if not matches:
            continue
        seen_company.add(key)
        first = matches[0]
        found.append({
            "entity": name,
            "is_brand": is_brand,
            "first_index": first.start(),
            "matched": first.group(0),
            "count": len(matches),
            "sentiment": sentiment_for(text, first.start()),
            "snippet": _sentence_around(text, first.start())[:240],
        })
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
    # Position = 1-based rank among the companies named (one record per company).
    position = brand["position"] if brand is not None else None
    return AnswerAnalysis(
        brand_mentioned=brand is not None,
        brand_position=position,
        brand_sentiment=brand["sentiment"] if brand else "neutral",
        mentions=mentions,
        citations=extract_citations(text or "", citations, project),
    )
