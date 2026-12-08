"""Engine 04 — AX / technical discoverability.

Website crawl, robots.txt / sitemap / canonical analysis, structured-data audit,
agent-readability (llms.txt, agent metadata), AI crawler identification, and
first-party crawler-log analytics. stdlib only.

Reuse: GEOInflow's AI-crawler identification approach (MIT) — vendor a small
table of public crawler user-agents (GPTBot, OAI-SearchBot, ClaudeBot,
PerplexityBot, Google-Extended, GoogleOther, Applebot, ...). Never claim identity
from User-Agent alone; never assume every AI-associated UA is a training crawl.

CLI (register under `sub`):
    butter ax crawl|audit|agents|robots|sitemap|structured-data|crawler-logs|coverage|report
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.parse import urlparse

from .crawl import crawl, fetch_page, parse_robots, path_allowed  # noqa: F401

# --------------------------------------------------------------------------- #
# AI crawler identification
# --------------------------------------------------------------------------- #

# Public crawler user-agent substrings -> purpose. Identity is NEVER claimed from
# a User-Agent alone: a UA can be spoofed, so every match is labelled "inferred".
AI_CRAWLERS = {
    "GPTBot": "search/training",
    "OAI-SearchBot": "search",
    "ChatGPT-User": "user",
    "ClaudeBot": "search/training",
    "Claude-SearchBot": "search",
    "Claude-Web": "search",
    "anthropic-ai": "search/training",
    "PerplexityBot": "search",
    "Perplexity-User": "user",
    "Google-Extended": "training opt-out",
    "GoogleOther": "crawl",
    "Googlebot": "search",
    "Applebot": "search",
    "Applebot-Extended": "training opt-out",
    "meta-externalagent": "search/training",
    "Meta-ExternalFetcher": "training",
    "Amazonbot": "search/training",
    "Bytespider": "search/training",
    "CCBot": "training",
    "cohere-ai": "search/training",
    "Diffbot": "crawl",
    "Bingbot": "search",
    "MistralBot": "search/training",
    "YouBot": "search",
    "DuckAssistBot": "search",
    "PetalBot": "search",
    "AhrefsBot": "seo",
    "SemrushBot": "seo",
}


def identify_crawler(user_agent: str | None) -> dict | None:
    """Match a User-Agent against the vendored crawler table.

    Returns {"name", "purpose", "identity"} with identity always "inferred",
    or None. Never treat a match as authoritative identity.
    """
    if not user_agent:
        return None
    ua = user_agent.lower()
    for key, purpose in AI_CRAWLERS.items():
        if key.lower() in ua:
            return {"name": key, "purpose": purpose, "identity": "inferred"}
    return None


# --------------------------------------------------------------------------- #
# llms.txt
# --------------------------------------------------------------------------- #

def _parse_sections(text: str) -> list[dict]:
    sections: list[dict] = []
    current: dict | None = None
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("## ") or stripped.startswith("# "):
            current = {"title": stripped.lstrip("#").strip(), "lines": []}
            sections.append(current)
        elif current is not None:
            current["lines"].append(line)
        elif stripped:
            current = {"title": "(preamble)", "lines": [line]}
            sections.append(current)
    return [{"title": s["title"], "content": "\n".join(s["lines"])}
            for s in sections]


def fetch_llms_txt(domain: str) -> dict:
    """Fetch llms.txt and return presence + parsed sections (no exception)."""
    d = (domain or "").strip().lower().removeprefix("www.")
    d = re.sub(r"^https?://", "", d).split("/")[0]
    url = f"https://{d}/llms.txt"
    try:
        status, data, _ = fetch_page(url)
    except Exception as e:
        return {"url": url, "present": False, "sections": [], "error": str(e)}
    if status != 200:
        return {"url": url, "present": False, "sections": [], "status": status}
    return {"url": url, "present": True,
            "sections": _parse_sections(data.decode("utf-8", errors="replace"))}


# --------------------------------------------------------------------------- #
# crawler logs
# --------------------------------------------------------------------------- #

_LOG_LINE_RE = re.compile(
    r'^(\S+)\s+\S+\s+\S+\s+\[[^\]]+\]\s+"[A-Z]+\s+(\S+)[^"]*"\s+(\d{3})'
)


def parse_crawler_log(lines: list[str]) -> list[dict]:
    """Parse server-log lines into {ua, ip, url, purpose, name, status} records."""
    out: list[dict] = []
    for line in lines or []:
        if not line or not line.strip():
            continue
        stripped = line.strip()
        m = _LOG_LINE_RE.match(stripped)
        ua = ""
        uam = re.search(r'"([^"]*)"\s*$', stripped)
        if uam:
            ua = uam.group(1)
        ip = url = ""
        status = 0
        if m:
            ip, url, status = m.group(1), m.group(2), int(m.group(3))
        else:
            parts = stripped.split()
            if parts:
                ip = parts[0]
            sm = re.search(r"\b(\d{3})\b", stripped)
            if sm:
                status = int(sm.group(1))
        crawler = identify_crawler(ua)
        out.append({
            "ua": ua, "ip": ip, "url": url, "status": status,
            "purpose": crawler["purpose"] if crawler else None,
            "name": crawler["name"] if crawler else None,
        })
    return out


# --------------------------------------------------------------------------- #
# sitemap coverage
# --------------------------------------------------------------------------- #

def coverage(sitemap_urls: list[str], crawled_urls: list[str]) -> dict:
    """Compute {covered, missing} between a sitemap and what was actually crawled."""
    crawled = set(crawled_urls)
    covered = [u for u in sitemap_urls if u in crawled]
    missing = [u for u in sitemap_urls if u not in crawled]
    total = len(sitemap_urls)
    return {
        "covered": covered,
        "missing": missing,
        "total": total,
        "coverage_rate": round(len(covered) / total, 4) if total else 0.0,
    }


def fetch_sitemap_urls(sitemap_url: str) -> list[str]:
    """Fetch a sitemap and return its <loc> URLs (empty on any failure)."""
    try:
        status, data, _ = fetch_page(sitemap_url)
    except Exception:
        return []
    if status != 200:
        return []
    html = data.decode("utf-8", errors="replace")
    return re.findall(r"<loc>\s*(.*?)\s*</loc>", html, re.IGNORECASE)


# --------------------------------------------------------------------------- #
# structured data
# --------------------------------------------------------------------------- #

_JSONLD_RE = re.compile(
    r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
    re.DOTALL | re.IGNORECASE,
)


def extract_jsonld(html: str) -> list[dict]:
    """Extract JSON-LD <script> blocks from a page, parsed or with an error."""
    blocks: list[dict] = []
    for m in _JSONLD_RE.finditer(html or ""):
        raw = m.group(1).strip()
        try:
            parsed = json.loads(raw)
            error = None
        except Exception as e:  # pragma: no cover - depends on input
            parsed = None
            error = str(e)
        blocks.append({"raw": raw, "json": parsed, "error": error})
    return blocks


# --------------------------------------------------------------------------- #
# CLI helpers
# --------------------------------------------------------------------------- #

def _load_project():
    from .config import load_project
    return load_project(Path(os.environ.get("BUTTER_CONFIG", "butter.json")))


def _open_store():
    from .db import Store
    return Store(Path(os.environ.get("BUTTER_DB", "butter.db")))


def _project_domain(project) -> str:
    d = ""
    if project.website:
        d = urlparse(project.website).hostname or ""
    if not d and project.domains:
        d = project.domains[0]
    return (d or "").lower().removeprefix("www.")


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

def cmd_crawl(args) -> int:
    domain = urlparse(args.url).hostname or ""
    if not domain:
        print(f"error: could not derive a domain from {args.url}")
        return 1
    project = None
    try:
        project = _load_project()
    except Exception:
        project = None
    store = None
    if project is not None:
        store = _open_store()
    try:
        pages = crawl(domain, args.url, max_pages=args.max_pages, delay=args.delay,
                      store=store, project_id=project.id if project else None)
    finally:
        if store is not None:
            store.close()
    return _emit(args, pages,
                 [f"{p['status']:<4} {p['url']}" for p in pages])


def cmd_audit(args) -> int:
    domain = args.domain.lower().removeprefix("www.")
    base = f"https://{domain}"

    robots_url = f"{base}/robots.txt"
    try:
        status, rdata, _ = fetch_page(robots_url)
        robots = parse_robots(rdata.decode("utf-8", errors="replace")) if status == 200 else {"rules": [], "sitemaps": []}
    except Exception:
        robots = {"rules": [], "sitemaps": []}

    sitemaps = list(robots.get("sitemaps", []))
    sitemap_urls: list[str] = []
    if not sitemaps:
        sitemaps = [f"{base}/sitemap.xml"]
    for sm in sitemaps[:3]:
        sitemap_urls.extend(fetch_sitemap_urls(sm))

    html = ""
    try:
        status, pdata, _ = fetch_page(base)
        html = pdata.decode("utf-8", errors="replace") if status == 200 else ""
        canonical = re.search(r'<link[^>]+rel=["\']canonical["\'][^>]+href=["\']([^"\']+)', html, re.IGNORECASE)
        canonical = canonical.group(1) if canonical else ""
    except Exception:
        canonical = ""

    llms = fetch_llms_txt(domain)

    obj = {
        "domain": domain,
        "robots": {"rules": len(robots.get("rules", [])), "sitemaps": robots.get("sitemaps", [])},
        "sitemap_urls": len(sitemap_urls),
        "canonical": canonical,
        "llms_txt": llms,
        "structured_data_types": sorted({
            (b["json"].get("@type") or "unknown")
            for b in extract_jsonld(html) if b["json"]
        }) if html else [],
    }
    lines = [
        f"domain:      {domain}",
        f"robots rules: {obj['robots']['rules']}",
        f"sitemaps:    {', '.join(obj['robots']['sitemaps']) or '-'}",
        f"sitemap urls: {obj['sitemap_urls']}",
        f"canonical:   {canonical or '-'}",
        f"llms.txt:    {'present' if llms.get('present') else 'absent'}",
        f"JSON-LD:     {', '.join(obj['structured_data_types']) or '-'}",
    ]
    return _emit(args, obj, lines)


def cmd_agents(args) -> int:
    obj = [{"name": k, "purpose": v} for k, v in AI_CRAWLERS.items()]
    lines = [f"{k:<24} {v}" for k, v in AI_CRAWLERS.items()]
    return _emit(args, obj, lines)


def cmd_robots(args) -> int:
    domain = args.domain.lower().removeprefix("www.")
    try:
        status, data, _ = fetch_page(f"https://{domain}/robots.txt")
    except Exception as e:
        return _emit(args, {"error": str(e)}, [f"error fetching robots.txt: {e}"])
    parsed = parse_robots(data.decode("utf-8", errors="replace") if status == 200 else "")
    lines = [f"{r['type']:<8} {r['path']}" for r in parsed["rules"]]
    lines += [f"sitemap:  {s}" for s in parsed["sitemaps"]]
    if not lines:
        lines = ["(no rules)"]
    return _emit(args, parsed, lines)


def cmd_sitemap(args) -> int:
    urls = fetch_sitemap_urls(args.url)
    lines = urls or [f"(no <loc> urls found at {args.url})"]
    return _emit(args, urls, lines)


def cmd_structured_data(args) -> int:
    try:
        status, data, _ = fetch_page(args.url)
    except Exception as e:
        return _emit(args, {"error": str(e)}, [f"error: {e}"])
    html = data.decode("utf-8", errors="replace") if status == 200 else ""
    blocks = extract_jsonld(html)
    lines = [f"{len(blocks)} JSON-LD block(s)"]
    for b in blocks:
        t = (b["json"].get("@type") if isinstance(b["json"], dict) and b["json"] else "?")
        lines.append(f"  @type={t}" + (f"  ERROR: {b['error']}" if b["error"] else ""))
    return _emit(args, blocks, lines)


def cmd_crawler_logs(args) -> int:
    lines = Path(args.file).read_text(encoding="utf-8", errors="replace").splitlines()
    records = parse_crawler_log(lines)
    human = [f"{r['ip']:<16} {r.get('name') or '-':<18} {r.get('purpose') or '-':<16} {r['status']} {r['url']}"
             for r in records]
    return _emit(args, records, human)


def cmd_coverage(args) -> int:
    obj = coverage(args.sitemap, args.crawled)
    lines = [f"total:   {obj['total']}",
             f"covered: {len(obj['covered'])}",
             f"missing: {len(obj['missing'])}",
             f"rate:    {obj['coverage_rate']}"]
    lines += [f"  MISSING {u}" for u in obj["missing"]]
    return _emit(args, obj, lines)


def cmd_report(args) -> int:
    project = _load_project()
    domain = _project_domain(project)
    if not domain:
        print("error: project has no website/domain")
        return 1
    obj = {"project": project.id, "domain": domain,
           "llms_txt": fetch_llms_txt(domain)}
    lines = [f"project:  {project.id}", f"domain:   {domain}",
             f"llms.txt: {'present' if obj['llms_txt'].get('present') else 'absent'}"]
    return _emit(args, obj, lines)


def register(sub) -> None:
    p = sub.add_parser("ax", help="technical discoverability (Engine 04)")
    axsub = p.add_subparsers(dest="ax_cmd", metavar="COMMAND")

    c = axsub.add_parser("crawl", help="crawl a domain (wraps crawl.crawl)")
    c.add_argument("url")
    c.add_argument("--max-pages", type=int, default=25)
    c.add_argument("--delay", type=float, default=0.3)
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_crawl)

    a = axsub.add_parser("audit", help="robots+sitemap+canonical+llms.txt summary")
    a.add_argument("domain")
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_audit)

    ag = axsub.add_parser("agents", help="show the AI crawler table")
    ag.add_argument("--json", action="store_true")
    ag.set_defaults(func=cmd_agents)

    r = axsub.add_parser("robots", help="fetch and parse robots.txt")
    r.add_argument("domain")
    r.add_argument("--json", action="store_true")
    r.set_defaults(func=cmd_robots)

    s = axsub.add_parser("sitemap", help="list <loc> urls from a sitemap")
    s.add_argument("url")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_sitemap)

    sd = axsub.add_parser("structured-data", help="detect JSON-LD in a page")
    sd.add_argument("url")
    sd.add_argument("--json", action="store_true")
    sd.set_defaults(func=cmd_structured_data)

    cl = axsub.add_parser("crawler-logs", help="parse a server log file")
    cl.add_argument("--file", required=True)
    cl.add_argument("--json", action="store_true")
    cl.set_defaults(func=cmd_crawler_logs)

    cov = axsub.add_parser("coverage", help="sitemap vs crawled coverage")
    cov.add_argument("--sitemap", action="append", default=[])
    cov.add_argument("--crawled", action="append", default=[])
    cov.add_argument("--json", action="store_true")
    cov.set_defaults(func=cmd_coverage)

    rp = axsub.add_parser("report", help="aggregate AX summary")
    rp.add_argument("--json", action="store_true")
    rp.set_defaults(func=cmd_report)
