"""Engine 02 — Research & discovery intelligence.

Deterministic, stdlib-only discovery of intent, prompts, competitors, topics
and content opportunities. No external calls — every output is derived from the
project config and (optionally) already-fetched source citations.

Reuse (method, not code): PersonaGen-1M intent taxonomy (informational /
commercial / transactional / navigational), AutoGEO preference-rule extraction.

CLI (register under `sub`):
    butter research discover|industry|competitors|prompts|sources|topics|opportunities|report
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path

from .config import slugify
from .models import BrandProject, strip_scheme


# --------------------------------------------------------------------------- #
# intent classification
# --------------------------------------------------------------------------- #

_COMPARATIVE = {
    " vs ", " versus ", " vs.", "compare", "comparison", "comparisons",
    "alternative", "alternatives", "better than", "difference between",
    "differences between", "head to head", "head-to-head", "or which",
}
_INFORMATIONAL = {
    "how to", "how do", "what is", "what are", "what's", "why ", "when ",
    "where ", "which ", "guide", "tutorial", "learn", "explain", "explained",
    "steps", "tips", "ways to", "meaning", "definition", "example", "examples",
    "best practices", "best practice", "checklist", "template", "ideas",
}
_NAVIGATIONAL = {
    "login", "log in", "sign in", "signin", "sign up", "signup", "pricing",
    "prices", "contact", "careers", "jobs", "download", "downloads", "docs",
    "documentation", "support", "help center", "homepage", "official site",
    "official website", "website", "app store", "customer service",
    "status", "dashboard", "api docs",
}
_COMMERCIAL = {
    "best", "top", "review", "reviews", "rated", "rating", "cheap",
    "affordable", "price", "buy", "purchase", "deal", "deals", "discount",
    "features", "demo", "trial", "free trial", "software", "tool", "tools",
    "platform", "solution", "solutions", "for startups", "for small business",
    "for enterprise", "for teams", "worth it", "pros and cons", "recommend",
    "recommendation",
}

def classify_intent(text: str) -> str:
    """Classify a query as informational | commercial | comparative | navigational."""
    t = " " + (text or "").lower().strip() + " "
    if any(k in t for k in _COMPARATIVE):
        return "comparative"
    if any(k in t for k in _INFORMATIONAL):
        return "informational"
    if any(k in t for k in _NAVIGATIONAL):
        return "navigational"
    if any(k in t for k in _COMMERCIAL):
        return "commercial"
    return "informational"


# --------------------------------------------------------------------------- #
# prompt generation
# --------------------------------------------------------------------------- #

_VERBS = ["choose", "use", "implement", "automate", "manage", "scale",
          "optimize", "evaluate", "select", "adopt"]

_INDUSTRY_TEMPLATES = [
    "best {industry} for startups",
    "best {industry} software",
    "best {industry} tools",
    "top {industry} platforms",
    "{brand} review",
    "{brand} pricing",
    "how to {verb} {industry}",
    "what is {industry}",
    "{industry} best practices",
    "{brand} for {industry}",
    "{industry} guide",
]

_COMPETITOR_TEMPLATES = [
    "{brand} vs {competitor}",
    "{competitor} vs {brand}",
    "{brand} alternative",
    "{competitor} alternative",
    "{competitor} review",
    "is {brand} better than {competitor}",
]


def prompt_candidates(project: BrandProject) -> list[dict]:
    """Generate a deterministic set of candidate prompts from brand/industry/competitors.

    Each result is {"text": str, "intent": one of the four intent labels}.
    """
    brand = project.name
    industry = (project.industry or "").strip() or brand
    comps = [c.name for c in project.competitors if c.name]
    out: dict[str, dict] = {}

    def add(text: str) -> None:
        text = text.strip()
        if not text:
            return
        key = text.lower()
        if key not in out:
            out[key] = {"text": text, "intent": classify_intent(text)}

    for template in _INDUSTRY_TEMPLATES:
        if "{verb}" in template:
            for verb in _VERBS[:6]:
                add(template.format(brand=brand, industry=industry, verb=verb))
        else:
            add(template.format(brand=brand, industry=industry))
    for cname in comps:
        for template in _COMPETITOR_TEMPLATES:
            add(template.format(brand=brand, competitor=cname))
    return list(out.values())


# --------------------------------------------------------------------------- #
# topic clustering
# --------------------------------------------------------------------------- #

_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "for", "of", "in", "on", "at", "to",
    "with", "without", "by", "from", "as", "is", "are", "was", "were", "be",
    "been", "do", "does", "did", "have", "has", "had", "it", "its", "this",
    "that", "these", "those", "i", "you", "we", "they", "he", "she", "my",
    "your", "our", "their", "his", "her", "vs", "versus", "v", "how", "what",
    "why", "when", "where", "which", "who", "whom", "can", "could", "should",
    "would", "will", "shall", "may", "might", "must", "not", "no", "yes",
    "best", "top", "leading", "great", "good", "better", "new", "using", "use",
    "get", "make", "made", "choose", "find", "buy", "need", "want", "like",
    "software", "tool", "tools", "platform", "platforms", "solution",
    "solutions", "startups", "startup", "business", "businesses", "company",
    "companies", "service", "services", "product", "products", "app", "apps",
    "free", "online", "compare", "comparison", "alternative", "alternatives",
    "review", "reviews", "guide", "guides", "price", "pricing",
}


def _significant_terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - _STOPWORDS


def topic_clusters(texts: list[str]) -> list[list[str]]:
    """Group texts by shared significant terms (term-frequency + overlap)."""
    texts = list(texts)
    if not texts:
        return []
    parent = list(range(len(texts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    term_docs: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(texts):
        for term in _significant_terms(t):
            term_docs[term].append(i)

    for term, docs in term_docs.items():
        if len(docs) >= 2:
            first = docs[0]
            for d in docs[1:]:
                ra, rb = find(first), find(d)
                if ra != rb:
                    parent[rb] = ra

    groups: dict[int, list[str]] = {}
    for i, t in enumerate(texts):
        groups.setdefault(find(i), []).append(t)
    return list(groups.values())


def cluster_label(cluster: list[str]) -> str:
    """A human label for a cluster: its most common significant term."""
    counts: dict[str, int] = defaultdict(int)
    for t in cluster:
        for term in _significant_terms(t):
            counts[term] += 1
    if not counts:
        return "misc"
    return max(counts, key=lambda k: (counts[k], -len(k)))


# --------------------------------------------------------------------------- #
# competitors & opportunities
# --------------------------------------------------------------------------- #

def _domain_of(source) -> str:
    if isinstance(source, dict):
        raw = source.get("domain") or source.get("url") or ""
    else:
        raw = getattr(source, "domain", "") or getattr(source, "url", "")
    return strip_scheme(raw) if raw else ""


def _url_of(source) -> str:
    if isinstance(source, dict):
        return source.get("url") or ""
    return getattr(source, "url", "") or ""


def _name_from_domain(domain: str) -> str:
    label = domain.split(".")[0]
    return label.replace("-", " ").replace("_", " ").title()


def _mentions(name: str, text: str) -> bool:
    return re.search(r"(?<![\w])" + re.escape(name) + r"(?![\w])", text,
                     re.IGNORECASE) is not None


def _mentions_any(names: list[str], text: str) -> bool:
    return any(_mentions(n, text) for n in names if n)


def discover_competitors(project: BrandProject, sources: list) -> list[dict]:
    """Pull candidate competitors from cited domains not owned by the brand.

    Skips brand domains, already-known competitors, and social / google / review
    / institutional domains (via analyze.classify_domain).
    """
    from .analyze import classify_domain
    brand_doms = project.brand_domains()
    known = project.competitor_domains()
    found: dict[str, dict] = {}
    for s in sources or []:
        d = _domain_of(s)
        if not d or d in brand_doms or d in known:
            continue
        if classify_domain(d, project) in ("own", "social", "google", "review",
                                           "institutional"):
            continue
        found.setdefault(d, {"domain": d, "name": _name_from_domain(d), "urls": []})
        u = _url_of(s)
        if u and u not in found[d]["urls"]:
            found[d]["urls"].append(u)
    return sorted(found.values(), key=lambda x: (-len(x["urls"]), x["domain"]))


def opportunities(project: BrandProject, sources: list | None = None) -> list[dict]:
    """Scored content opportunities. A gap = competitor mentioned, brand absent."""
    sources = list(sources or [])
    brand_names = [n for n in project.all_brand_names() if n]
    brand_doms = project.brand_domains()
    out: list[dict] = []
    for c in project.competitors:
        cnames = [n for n in c.all_names() if n]
        cdomains = {d.lower().removeprefix("www.") for d in c.domains if d}
        comp_prompts = [p.text for p in project.prompts if _mentions_any(cnames, p.text)]
        comp_only = [t for t in comp_prompts if not _mentions_any(brand_names, t)]
        comp_cited = sum(1 for s in sources if _domain_of(s) in cdomains)
        own_cited = sum(1 for s in sources if _domain_of(s) in brand_doms)

        competitor_mentions = len(comp_prompts) + comp_cited
        brand_absent = len(comp_only) + (comp_cited if not own_cited else 0)

        if competitor_mentions:
            score = brand_absent / competitor_mentions
        else:
            score = 0.0
        if comp_cited and not own_cited and not comp_prompts:
            score = 0.8

        out.append({
            "id": "opp-" + slugify(c.name),
            "competitor": c.name,
            "kind": "content",
            "title": f"Close the gap against {c.name}",
            "problem": f"{c.name} is mentioned but {project.name} is absent",
            "gap": {
                "competitor_mentions": competitor_mentions,
                "brand_absent": brand_absent,
                "competitor_prompts": len(comp_prompts),
                "competitor_citations": comp_cited,
                "own_citations": own_cited,
            },
            "score": round(score, 3),
        })
    out.sort(key=lambda o: (-o["score"], o["competitor"].lower()))
    return out


# --------------------------------------------------------------------------- #
# industry inference
# --------------------------------------------------------------------------- #

_INDUSTRY_KEYWORDS = [
    ("artificial intelligence", "AI"), ("ai", "AI"), ("saas", "SaaS"),
    ("crm", "CRM"), ("email", "Email Marketing"), ("marketing", "Marketing"),
    ("fintech", "FinTech"), ("finance", "Finance"), ("banking", "FinTech"),
    ("healthcare", "HealthTech"), ("health", "HealthTech"),
    ("e-commerce", "E-commerce"), ("ecommerce", "E-commerce"),
    ("commerce", "E-commerce"), ("analytics", "Analytics"),
    ("hiring", "HR Tech"), ("recruiting", "HR Tech"), ("hr", "HR Tech"),
    ("visa", "Immigration"), ("immigration", "Immigration"),
    ("travel", "Travel"), ("education", "EdTech"), ("edtech", "EdTech"),
    ("security", "Cybersecurity"), ("devops", "DevOps"), ("cloud", "Cloud"),
    ("payments", "Payments"), ("logistics", "Logistics"),
    ("real estate", "Real Estate"),
]


def infer_industry(project: BrandProject) -> str:
    """Return the configured industry, or a keyword-based guess from the project."""
    if project.industry:
        return project.industry
    hay = " ".join([
        project.description,
        project.name,
        " ".join(c.name for c in project.competitors),
    ]).lower()
    for key, label in _INDUSTRY_KEYWORDS:
        if key in hay:
            return label
    return "software"


# --------------------------------------------------------------------------- #
# CLI helpers
# --------------------------------------------------------------------------- #

def _load_project():
    return __import__("butter.config", fromlist=["load_project"]).load_project(
        Path(os.environ.get("BUTTER_CONFIG", "butter.json")))


def _load_sources(store, project_id: str) -> list[dict]:
    try:
        rows = store.query(
            "SELECT url, domain, category, authority_score FROM sources "
            "WHERE project_id=?", (project_id,))
        return [dict(r) for r in rows]
    except Exception:
        return []


def _emit(args, obj, human_lines: list[str]) -> int:
    if getattr(args, "json", False):
        print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    else:
        for line in human_lines:
            print(line)
    return 0


# --------------------------------------------------------------------------- #
# CLI commands
# --------------------------------------------------------------------------- #

def cmd_discover(args) -> int:
    project = _load_project()
    with _open_store() as store:
        sources = _load_sources(store, project.id)
    found = discover_competitors(project, sources)
    lines = [f"{f['name']:<24} {f['domain']:<24} {len(f['urls'])} citations"
             for f in found]
    if not lines:
        lines = ["no undiscovered competitor domains found in cited sources"]
    return _emit(args, found, lines)


def cmd_industry(args) -> int:
    project = _load_project()
    obj = {"industry": project.industry or "", "inferred": infer_industry(project)}
    lines = [f"industry: {obj['inferred']}"
             + (f" (configured: {obj['industry']})" if project.industry else "")]
    return _emit(args, obj, lines)


def cmd_competitors(args) -> int:
    project = _load_project()
    obj = [{"name": c.name, "aliases": c.aliases, "domains": c.domains}
           for c in project.competitors]
    lines = [f"{c.name:<24} {', '.join(c.domains)}" for c in project.competitors]
    if not lines:
        lines = ["no competitors configured"]
    return _emit(args, obj, lines)


def cmd_prompts(args) -> int:
    project = _load_project()
    cands = prompt_candidates(project)
    lines = [f"{c['intent']:<13} {c['text']}" for c in cands]
    return _emit(args, cands, lines)


def cmd_sources(args) -> int:
    project = _load_project()
    with _open_store() as store:
        sources = _load_sources(store, project.id)
    lines = [f"{s.get('domain', ''):<28} {s.get('category', ''):<12} {s.get('url', '')}"
             for s in sources]
    if not lines:
        lines = ["no cited sources recorded yet (run a measurement or crawl first)"]
    return _emit(args, sources, lines)


def cmd_topics(args) -> int:
    project = _load_project()
    texts = [p.text for p in project.prompts]
    clusters = topic_clusters(texts)
    obj = [{"label": cluster_label(c), "texts": c} for c in clusters]
    lines = [f"[{cluster_label(c)}] {len(c)} prompt(s)" + "".join(
        f"\n    - {t}" for t in c) for c in clusters]
    return _emit(args, obj, lines)


def cmd_opportunities(args) -> int:
    project = _load_project()
    with _open_store() as store:
        sources = _load_sources(store, project.id)
    opps = opportunities(project, sources)
    lines = [f"{o['score']:<5} {o['title']}  ({o['problem']})" for o in opps]
    if not lines:
        lines = ["no competitors configured"]
    return _emit(args, opps, lines)


def cmd_report(args) -> int:
    project = _load_project()
    with _open_store() as store:
        sources = _load_sources(store, project.id)
    cands = prompt_candidates(project)
    clusters = topic_clusters([c["text"] for c in cands])
    opps = opportunities(project, sources)
    found = discover_competitors(project, sources)
    obj = {
        "project": project.id,
        "industry": infer_industry(project),
        "prompt_candidates": len(cands),
        "prompt_intents": {
            k: sum(1 for c in cands if c["intent"] == k)
            for k in ("informational", "commercial", "comparative", "navigational")
        },
        "topic_clusters": [{"label": cluster_label(c), "texts": c} for c in clusters],
        "competitors": [c.name for c in project.competitors],
        "discovered_domains": [f["domain"] for f in found],
        "opportunities": opps,
    }
    lines = [
        f"project:        {project.id}",
        f"industry:       {obj['industry']}",
        f"prompt cands:   {obj['prompt_candidates']}",
        f"intents:        {obj['prompt_intents']}",
        f"topic clusters: {len(clusters)}",
        f"competitors:    {len(project.competitors)}",
        f"discovered:     {len(found)}",
        f"opportunities:  {len(opps)}",
    ]
    return _emit(args, obj, lines)


def _open_store():
    from .db import Store
    return Store(Path(os.environ.get("BUTTER_DB", "butter.db")))


def register(sub) -> None:
    p = sub.add_parser("research", help="research & discovery (Engine 02)")
    rsub = p.add_subparsers(dest="research_cmd", metavar="COMMAND")

    d = rsub.add_parser("discover", help="discover competitor domains from cited sources")
    d.add_argument("--json", action="store_true")
    d.set_defaults(func=cmd_discover)

    i = rsub.add_parser("industry", help="show configured / inferred industry")
    i.add_argument("--json", action="store_true")
    i.set_defaults(func=cmd_industry)

    c = rsub.add_parser("competitors", help="list configured competitors")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_competitors)

    pr = rsub.add_parser("prompts", help="generate candidate prompts")
    pr.add_argument("--json", action="store_true")
    pr.set_defaults(func=cmd_prompts)

    s = rsub.add_parser("sources", help="list cited sources")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_sources)

    t = rsub.add_parser("topics", help="cluster prompts into topics")
    t.add_argument("--json", action="store_true")
    t.set_defaults(func=cmd_topics)

    o = rsub.add_parser("opportunities", help="scored content gaps")
    o.add_argument("--json", action="store_true")
    o.set_defaults(func=cmd_opportunities)

    rp = rsub.add_parser("report", help="aggregate research summary")
    rp.add_argument("--json", action="store_true")
    rp.set_defaults(func=cmd_report)
