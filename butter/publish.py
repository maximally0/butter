"""Publishing checklist — pre-publish / technical / post-publish. Owner: agent B.

A distinct GEO checklist (from luka2chat/awesome-geo) separate from SEEN's four
layers: run pre-publish checks before shipping content and post-publish monitoring
after. Deterministic 0/1 scoring; report what fails.

CLI: butter publish check --domain d [--json]
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from html.parser import HTMLParser
from urllib.parse import urljoin

from . import crawl
from .entities import validate_jsonld
from .seen import normalize_domain

USER_AGENT = crawl.USER_AGENT
PHASES = ("pre", "technical", "post")


# --------------------------------------------------------------------------- #
# HTML feature extraction
# --------------------------------------------------------------------------- #

class _PublishParser(HTMLParser):
    """Extract title / meta / canonical / robots / headings / og / twitter / JSON-LD."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.meta_description = ""
        self.canonical = ""
        self.robots_meta = ""
        self.og: dict[str, str] = {}
        self.twitter: dict[str, str] = {}
        self.headings: list[int] = []
        self.ld_raw: list[str] = []
        self._in_title = False
        self._in_ld = False
        self._ld_parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        attrs = dict(attrs)
        if tag in ("script", "style"):
            self._skip += 1
            if tag == "script" and (attrs.get("type") or "").lower() == "application/ld+json":
                self._in_ld = True
                self._ld_parts = []
            return
        if tag == "title":
            self._in_title = True
        elif tag == "meta":
            name = (attrs.get("name") or "").lower()
            prop = (attrs.get("property") or "").lower()
            content = attrs.get("content", "")
            if name == "description" and not self.meta_description:
                self.meta_description = content
            elif name == "robots":
                self.robots_meta = content
            elif prop.startswith("og:") and content:
                self.og[prop] = content
            elif name.startswith("twitter:") and content:
                self.twitter[name] = content
        elif tag == "link":
            rel = (attrs.get("rel") or "").lower()
            if rel == "canonical" and not self.canonical:
                self.canonical = attrs.get("href", "")
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.headings.append(int(tag[1]))

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
            if tag == "script" and self._in_ld:
                self._in_ld = False
                self.ld_raw.append("".join(self._ld_parts))
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_ld:
            self._ld_parts.append(data)
            return
        if self._skip:
            return
        if self._in_title:
            self.title_parts.append(data)
        else:
            self.text_parts.append(data)


def analyze_publish(html: str, base_url: str = "") -> dict:
    """Parse a page into the feature dict used by the publish checklist."""
    p = _PublishParser()
    try:
        p.feed(html or "")
    except Exception:
        pass

    jsonld_blocks: list[dict] = []
    for raw in p.ld_raw:
        try:
            parsed = json.loads(raw)
            error = None
        except Exception as e:  # pragma: no cover - depends on input
            parsed = None
            error = str(e)
        jsonld_blocks.append({"raw": raw, "json": parsed, "error": error})

    types: set[str] = set()
    for b in jsonld_blocks:
        j = b["json"]
        if not isinstance(j, dict):
            continue
        t = j.get("@type")
        if isinstance(t, str):
            types.add(t)
        elif isinstance(t, list):
            types.update(x for x in t if isinstance(x, str))
        if isinstance(j.get("@graph"), list):
            for n in j["@graph"]:
                if isinstance(n, dict):
                    nt = n.get("@type")
                    if isinstance(nt, str):
                        types.add(nt)

    return {
        "title": " ".join("".join(p.title_parts).split()),
        "meta_description": p.meta_description.strip(),
        "canonical": urljoin(base_url, p.canonical) if p.canonical else "",
        "noindex": "noindex" in p.robots_meta.lower(),
        "headings": p.headings,
        "og": p.og,
        "twitter": p.twitter,
        "text": " ".join("".join(p.text_parts).split()),
        "jsonld": jsonld_blocks,
        "types": types,
    }


# --------------------------------------------------------------------------- #
# deterministic 0/1 rules
# --------------------------------------------------------------------------- #

def _keywords(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z]{4,}", text or "")]


def _answer_first(text: str, title: str) -> bool:
    """Heuristic: the intro paragraph is substantive and states a direct answer."""
    intro = (text or "")[:400].lower()
    if len(intro.strip()) < 40:
        return False
    for kw in _keywords(title):
        if kw in intro:
            return True
    if re.match(r"\s*(?:the|this|yes|no|it|our|a|an)\b", intro):
        return True
    return bool(re.search(r"\d", intro))


def _heading_order_ok(levels: list[int]) -> bool:
    """Valid heading hierarchy: starts at h1 and never skips a level going down."""
    if not levels or levels[0] != 1:
        return False
    prev = levels[0]
    for lvl in levels[1:]:
        if lvl > prev + 1:
            return False
        prev = lvl
    return True


def _jsonld_valid(node) -> bool:
    if not isinstance(node, dict):
        return False
    if isinstance(node.get("@graph"), list):
        return validate_jsonld(node) == []
    return validate_jsonld({
        "@context": node.get("@context") or "https://schema.org",
        "@graph": [node],
    }) == []


# --------------------------------------------------------------------------- #
# fetching (urllib, monkeypatch-friendly)
# --------------------------------------------------------------------------- #

def _fetch(url: str, timeout: int = 5) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", getattr(resp, "code", 200)) or 200)
            text = crawl.read_capped(resp).decode("utf-8", errors="replace")
        return status, text
    except Exception:
        return 0, ""


def _indexnow_ping(domain: str, url: str, key: str, timeout: int = 5) -> dict:
    """Attempt an IndexNow submission; returns {submitted, status, note}."""
    if not key:
        return {"submitted": False, "status": 0, "note": "no IndexNow key configured"}
    payload = json.dumps({
        "host": domain,
        "key": key,
        "urlList": [url],
        "keyLocation": f"https://{domain}/{key}.txt",
    }).encode()
    req = urllib.request.Request(
        "https://api.indexnow.org/indexnow", data=payload,
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", getattr(resp, "code", 200)) or 200)
        return {"submitted": True, "status": status}
    except Exception as e:  # noqa: BLE001
        return {"submitted": False, "status": 0, "note": str(e)}


# --------------------------------------------------------------------------- #
# checklist
# --------------------------------------------------------------------------- #

def publish_check(domain: str, pages: list[dict], indexnow_key: str = "",
                  timeout: int = 5) -> dict:
    """Run the 18-item pre/technical/post publishing checklist.

    Returns {domain, items: [{id, phase, label, pass}], phases: {phase: {score,
    total}}, total: {score, total}}. Pages may carry an optional `html` key;
    otherwise HTML is fetched per page.
    """
    dom = normalize_domain(domain)
    base = f"https://{dom}"
    key = indexnow_key or os.environ.get("INDEXNOW_KEY", "")

    docs: list[dict] = []
    for page in pages or []:
        html = page.get("html")
        status = page.get("status", 200)
        url = page.get("url") or base
        if html is None:
            s, html = _fetch(url, timeout)
            if s:
                status = s
        doc = analyze_publish(html or "", url)
        doc["status"] = status
        docs.append(doc)

    robots_status, robots_text = _fetch(f"{base}/robots.txt", timeout)
    llms_status, _ = _fetch(f"{base}/llms.txt", timeout)
    sitemap_ref = bool(crawl.parse_robots(robots_text).get("sitemaps")) if robots_status == 200 else False

    primary = docs[0] if docs else {}
    canonical = primary.get("canonical") or (pages[0].get("canonical") if pages else "")
    canonical_resolves = False
    if canonical:
        cstatus, _ = _fetch(canonical, timeout)
        canonical_resolves = cstatus == 200

    indexnow = _indexnow_ping(dom, canonical or base, key, timeout)

    schema_valid = False
    for d in docs:
        for b in d.get("jsonld", []):
            if _jsonld_valid(b["json"]):
                schema_valid = True
                break

    items: list[dict] = []

    def add(phase, iid, label, ok):
        items.append({"id": iid, "phase": phase, "label": label, "pass": bool(ok)})

    has_schema = any(b["json"] is not None for d in docs for b in d.get("jsonld", []))

    # ---- pre-publish (6) ----
    add("pre", "pre.title", "Title present", bool(primary.get("title")))
    add("pre", "pre.h1", "H1 present", 1 in (primary.get("headings") or []))
    add("pre", "pre.meta_description", "Meta description present", bool(primary.get("meta_description")))
    add("pre", "pre.canonical", "Canonical URL present", bool(primary.get("canonical")))
    add("pre", "pre.schema", "Schema.org markup present", has_schema)
    add("pre", "pre.answer_first", "Answer-first intro",
        any(_answer_first(d["text"], d["title"]) for d in docs))

    # ---- technical (7) ----
    add("technical", "tech.indexable", "Not noindexed", all(not d.get("noindex") for d in docs))
    add("technical", "tech.robots", "robots.txt present", robots_status == 200)
    add("technical", "tech.sitemap", "Sitemap referenced", sitemap_ref)
    add("technical", "tech.load_200", "Page loads (no 404)", all(d.get("status") == 200 for d in docs))
    add("technical", "tech.llms_txt", "llms.txt present", llms_status == 200)
    add("technical", "tech.headings_order", "Heading hierarchy valid",
        any(_heading_order_ok(d.get("headings") or []) for d in docs))
    add("technical", "tech.structured_data", "Structured data detectable", has_schema)

    # ---- post-publish (5) ----
    add("post", "post.indexnow", "IndexNow ping acked",
        bool(indexnow.get("submitted") and indexnow.get("status") in (200, 202)))
    add("post", "post.schema_valid", "Schema validates", schema_valid)
    add("post", "post.canonical_resolves", "Canonical resolves", canonical_resolves)
    add("post", "post.og_meta", "Open Graph metadata present", any(d.get("og") for d in docs))
    add("post", "post.twitter_meta", "Twitter card metadata present", any(d.get("twitter") for d in docs))

    phases = {ph: {"score": 0, "total": 0} for ph in PHASES}
    for item in items:
        phases[item["phase"]]["total"] += 1
        if item["pass"]:
            phases[item["phase"]]["score"] += 1

    total_score = sum(phases[ph]["score"] for ph in PHASES)
    total_items = sum(phases[ph]["total"] for ph in PHASES)

    return {
        "domain": dom,
        "items": items,
        "phases": phases,
        "total": {"score": total_score, "total": total_items},
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def cmd_check(args) -> int:
    dom = normalize_domain(args.domain)
    try:
        pages = crawl.crawl(dom, f"https://{dom}",
                            max_pages=getattr(args, "max_pages", 10),
                            delay=0.0, respect_robots=False)
    except Exception as e:  # noqa: BLE001
        print(f"error: crawl failed: {e}")
        return 1
    result = publish_check(dom, pages)
    if getattr(args, "json", False):
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
        return 0

    print(f"publish checklist — {result['domain']}")
    for phase in PHASES:
        s = result["phases"][phase]
        print(f"  {phase:<10} {s['score']}/{s['total']}")
    t = result["total"]
    print(f"  {'total':<10} {t['score']}/{t['total']}")
    fails = [i for i in result["items"] if not i["pass"]]
    if fails:
        print("failing:")
        for i in fails:
            print(f"  - [{i['phase']}] {i['label']}")
    return 0


def register(sub) -> None:
    p = sub.add_parser("publish", help="pre/technical/post publishing checklist (GEO)")
    psub = p.add_subparsers(dest="publish_cmd", metavar="COMMAND")

    c = psub.add_parser("check", help="score a domain against the 18-item checklist")
    c.add_argument("--domain", required=True)
    c.add_argument("--max-pages", type=int, default=10)
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_check)
