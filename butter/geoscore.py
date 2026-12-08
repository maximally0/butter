"""Decomposable GEO score. Owner: agent A.

A reference-likelihood score over explicit components (crawl access, authority,
query fit, indexability, link value), mirroring the awesome-geo scoring model.
NEVER emit a single opaque 0-100: always print the component scores so the number
is auditable. Reuse `butter.data.load_crawlers`, `butter.data.load_platforms`,
`butter.crawl` and `butter.ax` signals.

Components (each 0-1):
- crawl_access: fraction of the 25 vendored AI crawlers allowed by robots.txt.
- authority:     Open-PageRank-style score mapped from a known platform's DR, else
                 estimated from page count + title/meta presence.
- query_fit:     title + meta description quality across crawled pages.
- indexability:  canonical presence (or a platform's indexable flag).
- link_value:    internal-link density across crawled pages.

CLI: `butter score --domain d [--json]` -> components + total.
"""
from __future__ import annotations

import importlib.util
import json
import math
import re
import time
import urllib.request
from urllib.parse import urlparse

from . import crawl
from .data import load_crawlers, load_platforms

N_COMPONENTS = 5

# Internal links per page that count as a fully linked page (nav + footer +
# related content). Density is normalised against this before capping at 1.
LINK_DENSITY_TARGET = 80.0

# Title / meta description bands a search or answer engine can use as-is.
TITLE_MIN, TITLE_MAX = 20, 65
META_MIN, META_MAX = 80, 160


def normalize_domain(domain: str) -> str:
    d = (domain or "").strip().lower()
    d = re.sub(r"^https?://", "", d)
    d = d.split("/")[0].split(":")[0].strip()
    return d.removeprefix("www.")


# --------------------------------------------------------------------------- #
# fetching
# --------------------------------------------------------------------------- #

def _fetch_robots(domain: str, timeout: int = 5) -> tuple[int, str]:
    url = f"https://{normalize_domain(domain)}/robots.txt"
    req = urllib.request.Request(url, headers={"User-Agent": crawl.USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", getattr(resp, "code", 200)) or 200)
            text = crawl.read_capped(resp).decode("utf-8", errors="replace")
        return status, text
    except Exception:
        return 0, ""


def _match_platform(domain: str, platforms: list[dict]) -> dict | None:
    dom = normalize_domain(domain)
    for p in platforms:
        host = (urlparse(p.get("url", "")).hostname or "").lower().removeprefix("www.")
        if host == dom:
            return p
    return None


# --------------------------------------------------------------------------- #
# components
# --------------------------------------------------------------------------- #

def _crawler_allowed(ua: str, rules: list[dict]) -> bool:
    """Whether a crawler token is allowed at the root path, given robots rules."""
    token = (ua or "").strip().lower()
    own = [r for r in rules if r.get("agent") == token]
    if own:
        return crawl.path_allowed("/", own)
    wild = [r for r in rules if r.get("agent") == "*"]
    if wild:
        return crawl.path_allowed("/", wild)
    return True


def _crawl_access(domain: str, timeout: int = 5) -> float:
    status, text = _fetch_robots(domain, timeout)
    rules = crawl.parse_robots(text)["rules"] if status == 200 else []
    crawlers = load_crawlers()
    if not crawlers:
        return 0.0
    allowed = sum(1 for c in crawlers if _crawler_allowed(c.get("ua", ""), rules))
    return allowed / len(crawlers)


def _authority(platform: dict | None, pages: list[dict]) -> float:
    """Domain-strength estimate.

    A known platform contributes its real DR. Otherwise we have no backlink
    data, so authority is estimated from the site's visible breadth (distinct
    internal targets seen in the sample, a stand-in for site size) multiplied by
    on-page presence. It is capped below 1: without off-site link data the score
    never claims certain authority.
    """
    if platform is not None:
        dr = platform.get("authority")
        if isinstance(dr, (int, float)):
            return min(1.0, max(0.0, float(dr) / 100.0))
    ok = [p for p in pages if p.get("status") == 200]
    if not ok:
        return 0.0
    title_cov = sum(1 for p in ok if (p.get("title") or "").strip()) / len(ok)
    meta_cov = sum(1 for p in ok if (p.get("meta_description") or "").strip()) / len(ok)
    targets = {link for p in ok for link in (p.get("internal_links") or [])}
    breadth = min(1.0, math.log10(max(len(targets), len(ok)) + 1) / 3.0)
    on_page = 0.6 + 0.4 * (0.5 * title_cov + 0.5 * meta_cov)
    return min(0.9, breadth * on_page)


def _query_fit(pages: list[dict]) -> float:
    """How well titles and meta descriptions can answer a query, per page.

    Presence alone is not enough: a 5-character title or a 300-character meta is
    present but unusable. Each page is graded on presence and on length inside
    the band an answer engine will show, then discounted for duplicate titles.
    """
    ok = [p for p in pages if p.get("status") == 200]
    if not ok:
        return 0.0
    n = len(ok)
    titles = [(p.get("title") or "").strip() for p in ok]
    metas = [(p.get("meta_description") or "").strip() for p in ok]

    title_present = sum(1 for t in titles if t) / n
    title_band = sum(1 for t in titles if TITLE_MIN <= len(t) <= TITLE_MAX) / n
    meta_present = sum(1 for m in metas if m) / n
    meta_band = sum(1 for m in metas if META_MIN <= len(m) <= META_MAX) / n

    score = 0.30 * title_present + 0.35 * title_band + 0.20 * meta_present + 0.15 * meta_band
    non_empty = [t for t in titles if t]
    unique = len(set(non_empty)) / len(non_empty) if non_empty else 0.0
    return min(1.0, score * (0.85 + 0.15 * unique))


def _indexability(platform: dict | None, pages: list[dict]) -> float:
    if platform is not None and "indexable" in platform:
        return 1.0 if platform.get("indexable") else 0.0
    ok = [p for p in pages if p.get("status") == 200]
    if not ok:
        return 0.0
    return sum(1 for p in ok if p.get("canonical")) / len(ok)


def _link_value(pages: list[dict]) -> float:
    """Internal-link density and diversity across the sampled pages.

    Density is links per page against a full-nav benchmark, capped at 1.
    Diversity is the share of a page's links that point somewhere distinct, so a
    page repeating the same nav target ten times adds no crawl value. Both are
    needed: dense but repetitive linking is not good linking.
    """
    ok = [p for p in pages if p.get("status") == 200]
    if not ok:
        return 0.0
    total = sum(len(p.get("internal_links") or []) for p in ok)
    if total == 0:
        return 0.0
    density = min(1.0, (total / len(ok)) / LINK_DENSITY_TARGET)
    ratios = []
    for p in ok:
        links = p.get("internal_links") or []
        if links:
            ratios.append(len(set(links)) / len(links))
    diversity = sum(ratios) / len(ratios) if ratios else 0.0
    return min(1.0, 0.7 * density + 0.3 * diversity)


# --------------------------------------------------------------------------- #
# score
# --------------------------------------------------------------------------- #

def _geo_optimizer_score(domain: str) -> dict | None:
    """Optional adapter for the geo-optimizer-skill package, if it is installed.

    Butter never depends on it. If the package is absent or its API does not
    match, this returns None and the caller keeps the built-in components.
    """
    try:
        spec = importlib.util.find_spec("geo_optimizer")
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        return None
    try:
        from geo_optimizer import score as external_score  # type: ignore
        result = external_score(domain)
    except Exception:
        return None
    return result if isinstance(result, dict) else None


def geo_score(
    domain: str,
    max_pages: int = 10,
    timeout: int = 5,
    engine: str = "default",
) -> dict:
    """Compute the decomposable GEO score for a domain.

    Returns {domain, components: {crawl_access, authority, query_fit,
    indexability, link_value}, total: 0-100, n_components, note}. Each
    component is a real 0-1 measure of the live site; total is their mean x 100.
    """
    dom = normalize_domain(domain)
    start_url = f"https://{dom}"
    pages = crawl.crawl(dom, start_url, max_pages=max_pages, delay=0.0,
                        respect_robots=False, timeout=timeout)
    if not any(p.get("status") == 200 for p in pages):
        # One retry: transient TLS / rate-limit failures are common and a
        # zero-page score would read as "unreachable" when the site is fine.
        time.sleep(1.0)
        pages = crawl.crawl(dom, start_url, max_pages=max_pages, delay=0.0,
                            respect_robots=False, timeout=timeout)

    platforms = load_platforms()
    platform = _match_platform(dom, platforms)

    components = {
        "crawl_access": _crawl_access(dom, timeout),
        "authority": _authority(platform, pages),
        "query_fit": _query_fit(pages),
        "indexability": _indexability(platform, pages),
        "link_value": _link_value(pages),
    }
    note = ""

    if engine == "geo-optimizer":
        external = _geo_optimizer_score(dom)
        if external is None:
            note = "geo-optimizer not available; used built-in components"
        else:
            ext = external.get("components")
            ext = ext if isinstance(ext, dict) else {}
            merged = {
                str(k): min(1.0, max(0.0, float(v)))
                for k, v in ext.items()
                if isinstance(v, (int, float))
            }
            if merged:
                components = merged
                note = "components from geo-optimizer package"
            else:
                note = "geo-optimizer returned no numeric components; used built-in"

    components = {k: round(v, 4) for k, v in components.items()}
    total = round(100.0 * sum(components.values()) / len(components), 1)

    if not any(p.get("status") == 200 for p in pages):
        note = (note + "; " if note else "") + \
            "site unreachable or blocked to our script; on-page components not measured"

    return {
        "domain": dom,
        "components": components,
        "total": total,
        "n_components": len(components),
        "note": note,
    }


def score(domain: str, **kwargs) -> dict:
    """Alias kept for callers that expect ``score(domain)``."""
    return geo_score(domain, **kwargs)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def cmd_geo_score(args) -> int:
    try:
        result = geo_score(args.domain, engine=getattr(args, "engine", "default"))
    except Exception as e:  # noqa: BLE001 - surface any failure to the user
        print(f"error: score failed: {e}")
        return 1

    if getattr(args, "json", False):
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    c = result["components"]
    print(f"GEO score for {result['domain']}")
    for key, value in c.items():
        print(f"  {key:<14} {value:.3f}")
    print(f"  {'total':<14} {result['total']}/100  ({result['n_components']} components)")
    if result.get("note"):
        print(f"  note: {result['note']}")
    return 0


def register(sub) -> None:
    p = sub.add_parser("score", help="decomposable GEO score for a domain")
    p.add_argument("--domain", required=True, help="domain to score, e.g. example.com")
    p.add_argument("--json", action="store_true", help="emit JSON")
    p.add_argument(
        "--engine",
        default="default",
        choices=["default", "geo-optimizer"],
        help="default uses built-in components; geo-optimizer is used only if installed",
    )
    p.set_defaults(func=cmd_geo_score)
