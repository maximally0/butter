"""Engine 04 helper — same-origin site crawler (stdlib).

A lightweight, polite crawler used by `butter ax crawl`: discover pages from
internal links, extract title / meta description / canonical / structured data
markers, record HTTP status. stdlib urllib + html.parser; no third-party deps.

Kept separate from ax.py so the crawl machinery is independently testable.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from collections import deque
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

USER_AGENT = "ButterAEO/0.1 (+https://butter.local/bot)"
# The token robots.txt groups are matched against: "ButterAEO" from the UA above.
CRAWLER_TOKEN = USER_AGENT.split("/", 1)[0].lower()

DEFAULT_TIMEOUT = 10


# --------------------------------------------------------------------------- #
# HTML extraction
# --------------------------------------------------------------------------- #

class _PageParser(HTMLParser):
    """Extract <title>, <meta name=description>, <link rel=canonical>, <a href>."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.meta_description = ""
        self.canonical = ""
        self.links: list[str] = []
        self._in_title = False

    def handle_starttag(self, tag: str, attrs) -> None:
        attrs = dict(attrs)
        if tag == "title":
            self._in_title = True
        elif tag == "meta":
            name = (attrs.get("name") or attrs.get("property") or "").lower()
            if name == "description" and not self.meta_description:
                self.meta_description = attrs.get("content", "")
        elif tag == "link":
            rel = (attrs.get("rel") or "").lower()
            if rel == "canonical" and not self.canonical:
                self.canonical = attrs.get("href", "")
        elif tag == "a":
            href = attrs.get("href")
            if href:
                self.links.append(href)

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)


def parse_html(html: str, base_url: str = "") -> dict:
    """Parse a page's HTML into {title, meta_description, canonical, internal_links}."""
    parser = _PageParser()
    try:
        parser.feed(html)
    except Exception:
        pass
    title = " ".join("".join(parser.title_parts).split())
    canonical = urljoin(base_url, parser.canonical) if parser.canonical else ""
    links = [urljoin(base_url, l) for l in parser.links
             if l and not l.startswith(("#", "javascript:", "mailto:", "tel:"))]
    return {
        "title": title,
        "meta_description": parser.meta_description.strip(),
        "canonical": canonical,
        "internal_links": links,
    }


# --------------------------------------------------------------------------- #
# robots.txt
# --------------------------------------------------------------------------- #

def parse_robots(content: str) -> dict:
    """Parse robots.txt into allow/disallow rules and sitemap references.

    Returns {"rules": [{"agent", "type", "path"}, ...], "sitemaps": [...]}.
    """
    rules: list[dict] = []
    sitemaps: list[str] = []
    agent = "*"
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
            agent = val.lower()
        elif key in ("allow", "disallow") and val:
            rules.append({"agent": agent, "type": key, "path": val})
        elif key == "sitemap" and val:
            sitemaps.append(val)
    return {"rules": rules, "sitemaps": sitemaps}


def path_allowed(path: str, rules: list[dict]) -> bool:
    """Whether a URL path is allowed given parsed robots rules (longest match wins)."""
    best: dict | None = None
    for r in rules:
        p = r["path"]
        if not p:
            continue
        if "*" in p:
            pat = "^" + re.escape(p).replace(r"\*", ".*") + "$"
            if not re.match(pat, path):
                continue
        elif not path.startswith(p):
            continue
        if best is None or len(p) > len(best["path"]):
            best = r
    if best is None:
        return True
    return best["type"] == "allow"


def rules_for_agent(rules: list[dict], agent: str) -> list[dict]:
    """The parsed rules that apply to one crawler.

    A crawler's own group wins; otherwise the ``*`` group applies; with neither,
    robots.txt says nothing about it. Other agents' groups never apply to it.
    """
    token = (agent or "").strip().lower()
    own = [r for r in rules if r.get("agent") == token]
    if own:
        return own
    return [r for r in rules if r.get("agent") == "*"]


# --------------------------------------------------------------------------- #
# fetching
# --------------------------------------------------------------------------- #

def fetch_page(url: str, timeout: int = DEFAULT_TIMEOUT) -> tuple[int, bytes, str]:
    """Fetch a URL, returning (status, body_bytes, content_type). Raises on error."""
    req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,*/*"})
    with urlopen(req, timeout=timeout) as resp:
        status = int(getattr(resp, "status", getattr(resp, "code", 200)) or 200)
        content_type = ""
        if hasattr(resp, "headers"):
            content_type = resp.headers.get("Content-Type", "")
        data = resp.read()
    return status, data, content_type


def _same_domain(url: str, domain: str) -> bool:
    host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    dom = (domain or "").lower().removeprefix("www.")
    if not host or not dom:
        return False
    return host == dom or host.endswith("." + dom)


def _robots_rules_for(domain: str, start_url: str, timeout: int) -> list[dict]:
    scheme = urlparse(start_url).scheme or "https"
    robots_url = f"{scheme}://{domain}/robots.txt"
    try:
        status, data, _ = fetch_page(robots_url, timeout=timeout)
        if status == 200:
            return parse_robots(data.decode("utf-8", errors="replace"))["rules"]
    except Exception:
        pass
    return []


def crawl(domain: str, start_url: str, max_pages: int = 25, delay: float = 0.3,
          respect_robots: bool = True, store=None, project_id: str | None = None,
          timeout: int = DEFAULT_TIMEOUT) -> list[dict]:
    """Same-origin BFS crawl returning [{url, status, title, meta_description,
    canonical, internal_links}, ...]. Optionally persists to the pages table."""
    domain = (domain or "").lower().removeprefix("www.")
    queue: deque[str] = deque([start_url])
    visited: set[str] = set()
    results: list[dict] = []
    crawl_id = "crawl_" + uuid.uuid4().hex[:12]

    rules = _robots_rules_for(domain, start_url, timeout) if respect_robots else []
    # Only our own group (or the wildcard) governs our crawl; a site that
    # disallows some other agent has not disallowed us.
    rules = rules_for_agent(rules, CRAWLER_TOKEN)

    while queue and len(results) < max_pages:
        url = queue.popleft()
        if url in visited:
            continue
        if respect_robots and not path_allowed(urlparse(url).path or "/", rules):
            visited.add(url)
            continue
        visited.add(url)

        try:
            status, data, _ctype = fetch_page(url, timeout=timeout)
        except Exception:
            results.append({"url": url, "status": 0, "title": "",
                            "meta_description": "", "canonical": "", "internal_links": []})
            continue

        if status != 200:
            results.append({"url": url, "status": status, "title": "",
                            "meta_description": "", "canonical": "", "internal_links": []})
            continue

        try:
            html = data.decode("utf-8", errors="replace")
        except Exception:
            html = str(data)
        parsed = parse_html(html, url)
        page = {
            "url": url,
            "status": status,
            "title": parsed["title"],
            "meta_description": parsed["meta_description"],
            "canonical": parsed["canonical"],
            "internal_links": parsed["internal_links"],
        }
        results.append(page)

        for link in parsed["internal_links"]:
            if _same_domain(link, domain) and link not in visited and link not in queue:
                queue.append(link)
        if delay:
            time.sleep(delay)

    if store is not None:
        persist_crawl(store, project_id or "", crawl_id, domain, results)
    return results


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #

def persist_crawl(store, project_id: str, crawl_id: str, domain: str, pages: list[dict]) -> None:
    """Persist crawl metadata and pages to the crawls / pages tables."""
    from .db import now_iso
    now = now_iso()
    store.execute(
        "INSERT INTO crawls(id, project_id, domain, started_at, finished_at, page_count) "
        "VALUES(?,?,?,?,?,?)",
        (crawl_id, project_id, domain, now, now, len(pages)),
    )
    for p in pages:
        store.execute(
            "INSERT INTO pages(project_id, url, status, title, canonical, crawl_id) "
            "VALUES(?,?,?,?,?,?)",
            (project_id, p["url"], p["status"], p["title"], p["canonical"], crawl_id),
        )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _load_project():
    from pathlib import Path
    import os
    from .config import load_project
    return load_project(Path(os.environ.get("BUTTER_CONFIG", "butter.json")))


def _open_store():
    from pathlib import Path
    import os
    from .db import Store
    return Store(Path(os.environ.get("BUTTER_DB", "butter.db")))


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
    if getattr(args, "json", False):
        print(json.dumps(pages, indent=2, ensure_ascii=False))
    else:
        for p in pages:
            ok = "200" if p["status"] == 200 else str(p["status"])
            print(f"{ok:<4} {p['url']}")
            if p["title"]:
                print(f"      {p['title'][:80]}")
    print(f"\ncrawled {len(pages)} page(s) from {domain}")
    return 0


def register(sub) -> None:
    p = sub.add_parser("crawl", help="same-origin BFS crawl of a domain")
    p.add_argument("url", help="start URL")
    p.add_argument("--max-pages", type=int, default=25)
    p.add_argument("--delay", type=float, default=0.3)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_crawl)
