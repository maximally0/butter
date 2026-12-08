"""Crawler access report — 25 AI crawlers across 12 operators. Owner: agent B.

Data: `butter.data.load_crawlers()` (ua, company, group, purpose, docsUrl, robotsOnly).
For a domain, fetch `/robots.txt`, resolve allow/block per crawler token (longest-match
wins), group by purpose (search/training/user/other), and print a matrix of what each
crawler can and cannot read. Never claim identity from UA alone — label every result
as "from robots.txt". This is the "which AI can read your site" first question.

CLI: `butter crawlers report --domain d [--json]`
"""
from __future__ import annotations

import json
import urllib.request
from urllib.parse import urlparse

from .crawl import path_allowed, read_capped
from .data import load_crawlers

USER_AGENT = "ButterAEO/0.1 (+https://butter.local/bot)"
DEFAULT_TIMEOUT = 10

STATUSES = ("allowed", "blocked", "unspecified")


def parse_groups(content: str) -> list[tuple[list[str], list[dict]]]:
    """Parse robots.txt into ordered groups: [(agents, rules), ...].

    Consecutive `User-agent:` lines share one group (standard robots.txt). Each
    rule is ``{"type": "allow"|"disallow", "path": ...}``, compatible with
    `butter.crawl.path_allowed`.
    """
    groups: list[tuple[list[str], list[dict]]] = []
    agents: list[str] = []
    rules: list[dict] = []
    for raw in (content or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "#" in line:
            line = line.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        key, _, val = line.partition(":")
        key = key.strip().lower()
        val = val.strip()
        if key == "user-agent":
            if rules:
                groups.append((agents, rules))
                agents, rules = [], []
            agents.append(val.lower())
        elif key in ("allow", "disallow") and val:
            if not agents:
                agents = ["*"]  # directives before any User-agent apply to all
            rules.append({"type": key, "path": val})
    if agents or rules:
        groups.append((agents, rules))
    return groups


def _agent_matches(token: str, agent: str) -> bool:
    """Whether a robots.txt agent matches a crawler token (case-insensitive).

    '*' matches everything. Otherwise the robots.txt agent value must be a
    substring of the crawler token (RFC 9309: the group's UA is a substring of
    the crawler's UA product token). This direction keeps distinct tokens like
    `Applebot` and `Applebot-Extended` from cross-matching.
    """
    a = agent.lower()
    if a == "*":
        return True
    return a in token.lower()


def resolve_status(token: str, groups: list[tuple[list[str], list[dict]]]) -> str:
    """Resolve one crawler token to ``allowed | blocked | unspecified``.

    Longest-matching agent wins, so a specific group beats '*'. If a matching
    group disallows '/', the token is blocked; otherwise allowed. No matching
    group -> unspecified.
    """
    tok = token.lower()
    best_agent: str | None = None
    for agents, _rules in groups:
        for agent in agents:
            if _agent_matches(tok, agent):
                if best_agent is None or len(agent) > len(best_agent):
                    best_agent = agent
    if best_agent is None:
        return "unspecified"
    merged: list[dict] = []
    for agents, rules in groups:
        if best_agent in agents:
            merged.extend(rules)
    return "blocked" if not path_allowed("/", merged) else "allowed"


def token_statuses(content: str) -> dict[str, str]:
    """Map every known crawler token to its status for a robots.txt body."""
    groups = parse_groups(content)
    return {c["ua"]: resolve_status(c["ua"], groups) for c in load_crawlers()}


def _normalize_domain(domain: str) -> str:
    d = (domain or "").strip().lower()
    if "://" in d:
        d = urlparse(d).hostname or ""
    d = d.split("/")[0].removeprefix("www.")
    return d


def _fetch_robots(domain: str, timeout: int = DEFAULT_TIMEOUT) -> str | None:
    """Fetch robots.txt; return its text, or None on any error / non-200."""
    domain = _normalize_domain(domain)
    if not domain:
        return None
    url = f"https://{domain}/robots.txt"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", getattr(resp, "code", 200)) or 200)
            if status != 200:
                return None
            return read_capped(resp).decode("utf-8", errors="replace")
    except Exception:
        return None


def crawler_access(domain: str, timeout: int = DEFAULT_TIMEOUT) -> list[dict]:
    """Access status for all 25 crawlers against a domain's robots.txt.

    Status is derived solely from robots.txt: allowed | blocked | unspecified.
    A missing / unfetchable robots.txt yields 'unspecified' for every crawler.
    """
    content = _fetch_robots(domain, timeout=timeout)
    groups = parse_groups(content or "")
    rows = []
    for c in load_crawlers():
        rows.append({
            "ua": c["ua"],
            "company": c["company"],
            "group": c["group"],
            "purpose": c["purpose"],
            "status": resolve_status(c["ua"], groups),
            "robotsOnly": c["robotsOnly"],
        })
    return rows


def summarize(rows: list[dict]) -> dict[str, dict[str, int]]:
    """Count crawler statuses per purpose group (search/training/user/other)."""
    order = ["search", "training", "user", "other"]
    summary: dict[str, dict[str, int]] = {}
    for r in rows:
        g = r.get("group", "other")
        s = summary.setdefault(g, {"allowed": 0, "blocked": 0, "unspecified": 0})
        s[r["status"]] += 1
    ordered: dict[str, dict[str, int]] = {}
    for g in order:
        if g in summary:
            ordered[g] = summary[g]
    for g in summary:
        if g not in ordered:
            ordered[g] = summary[g]
    return ordered


def cmd_report(args) -> int:
    domain = _normalize_domain(args.domain)
    if not domain:
        print("error: could not derive a domain from --domain")
        return 1
    rows = crawler_access(domain)
    summary = summarize(rows)
    if getattr(args, "json", False):
        print(json.dumps({
            "domain": domain,
            "source": "robots.txt",
            "crawlers": rows,
            "summary": summary,
        }, indent=2, ensure_ascii=False))
        return 0

    print(f"AI crawler access for {domain}")
    print("source: robots.txt — statuses are derived from robots.txt only;")
    print("        live HTTP reachability per crawler is not checked.")
    print()
    print(f"{'status':<12} {'group':<10} {'crawler':<20} company")
    print("-" * 68)
    for r in rows:
        print(f"{r['status']:<12} {r['group']:<10} {r['ua']:<20} {r['company']}")
    print()
    print("by purpose:")
    for g, counts in summary.items():
        print(f"  {g:<10} allowed={counts['allowed']:<2} blocked={counts['blocked']:<2} "
              f"unspecified={counts['unspecified']}")
    return 0


def register(sub) -> None:
    p = sub.add_parser("crawlers", help="AI crawler access report for a domain")
    r = p.add_subparsers(dest="sub", metavar="SUB")
    rep = r.add_parser("report", help="report which AI crawlers can read a domain")
    rep.add_argument("--domain", required=True, help="domain to check, e.g. example.com")
    rep.add_argument("--json", action="store_true")
    rep.set_defaults(func=cmd_report)
