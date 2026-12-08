"""SEEN audit — 41-item GEO checklist across Structure, Evidence, Entity, Notability.

The SEEN framework (Dmitry Kargaev, SSRN 2026) scores a site on four layers:
- Structure — semantic structure (title, headings, tables, lists, hierarchy, canonical).
- Evidence — statistics, citations, primary sources, verifiable claims, dates.
- Entity — Schema.org Organization/WebSite/Product, sameAs, disambiguation, completeness.
- Notability — third-party coverage, authority signals, directory presence.

Author 41 checklist items across the four layers (each scored 0 or 1 by a
deterministic rule), crawl a domain (reuse `butter.crawl.crawl` for page metadata
and `butter.ax.extract_jsonld` for structured data, plus `butter.data.load_platforms`
for notability), score each layer, and report the weakest layer first.

CLI: `butter seen audit --domain d [--json]` -> per-item + per-layer score, weakest first.
"""
from __future__ import annotations

import json
import re
import urllib.request
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

from . import ax, crawl
from .data import load_platforms

LAYERS = ("structure", "evidence", "entity", "notability")

USER_AGENT = crawl.USER_AGENT

_SOCIAL_DOMAINS = {
    "twitter.com", "x.com", "linkedin.com", "instagram.com", "facebook.com",
    "youtube.com", "github.com", "tiktok.com", "pinterest.com", "medium.com",
    "reddit.com", "youtu.be", "crunchbase.com", "g2.com", "trustpilot.com",
}

_DOC_EXT = (
    ".pdf", ".csv", ".xls", ".xlsx", ".doc", ".docx", ".ppt", ".pptx",
    ".odt", ".ods", ".zip",
)


def normalize_domain(domain: str) -> str:
    d = (domain or "").strip().lower()
    d = re.sub(r"^https?://", "", d)
    d = d.split("/")[0].split(":")[0].strip()
    return d.removeprefix("www.")


# --------------------------------------------------------------------------- #
# HTML feature extraction
# --------------------------------------------------------------------------- #

class _FeatureParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.meta_description = ""
        self.canonical = ""
        self.author = ""
        self.meta_dates: list[str] = []
        self.author_rel = False
        self.sameas_link_rel = False
        self.headings = {f"h{i}": 0 for i in range(1, 7)}
        self.tables = 0
        self.lists = 0
        self.semantic: set[str] = set()
        self.blockquotes = 0
        self.raw_hrefs: list[str] = []
        self._title_parts: list[str] = []
        self._text_parts: list[str] = []
        self._in_title = False
        self._skip = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        attrs = dict(attrs)
        if tag in ("script", "style"):
            self._skip += 1
            return
        if tag == "title":
            self._in_title = True
        elif tag == "meta":
            name = (attrs.get("name") or attrs.get("property") or "").lower()
            content = attrs.get("content", "")
            if name == "description" and not self.meta_description:
                self.meta_description = content
            elif name == "author":
                self.author = content
            elif name in ("article:published_time", "article:modified_time",
                          "date", "dcterms.modified", "last-modified"):
                self.meta_dates.append(content)
        elif tag == "link":
            rel = (attrs.get("rel") or "").lower()
            href = attrs.get("href", "")
            if rel == "canonical" and not self.canonical:
                self.canonical = href
            elif rel == "author":
                self.author_rel = True
            elif "sameas" in rel:
                self.sameas_link_rel = True
        elif tag in self.headings:
            self.headings[tag] += 1
        elif tag == "table":
            self.tables += 1
        elif tag in ("ul", "ol"):
            self.lists += 1
        elif tag in ("main", "article", "section", "nav", "header", "footer", "aside"):
            self.semantic.add(tag)
        elif tag in ("blockquote", "q"):
            self.blockquotes += 1
        elif tag == "a":
            href = attrs.get("href", "")
            if href:
                self.raw_hrefs.append(href)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if self._in_title:
            self._title_parts.append(data)
        else:
            self._text_parts.append(data)


def analyze_html(html: str, base_url: str = "", domain: str = "") -> dict:
    """Parse a page into a feature dict used by the SEEN checklist."""
    parser = _FeatureParser()
    try:
        parser.feed(html or "")
    except Exception:
        pass
    dom = normalize_domain(domain)

    external: list[str] = []
    wikipedia: list[str] = []
    wikidata: list[str] = []
    social: list[str] = []
    documents: list[str] = []

    for href in parser.raw_hrefs:
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        abs_url = urljoin(base_url, href)
        host = (urlparse(abs_url).hostname or "").lower().removeprefix("www.")
        if not host:
            continue
        if dom and (host == dom or host.endswith("." + dom)):
            continue  # internal link
        external.append(abs_url)
        if host == "wikipedia.org" or host.endswith(".wikipedia.org"):
            wikipedia.append(abs_url)
        if host == "wikidata.org" or host.endswith(".wikidata.org"):
            wikidata.append(abs_url)
        if host in _SOCIAL_DOMAINS:
            social.append(abs_url)
        if abs_url.lower().split("?")[0].endswith(_DOC_EXT):
            documents.append(abs_url)

    entities: list[dict] = []
    types: set[str] = set()
    for block in ax.extract_jsonld(html or ""):
        j = block.get("json")
        if isinstance(j, dict):
            entities.append(j)
            t = j.get("@type")
            if isinstance(t, str):
                types.add(t)
            elif isinstance(t, list):
                types.update(x for x in t if isinstance(x, str))

    return {
        "title": " ".join("".join(parser._title_parts).split()),
        "meta_description": parser.meta_description.strip(),
        "canonical": parser.canonical,
        "author": parser.author,
        "author_rel": parser.author_rel,
        "sameas_link_rel": parser.sameas_link_rel,
        "meta_dates": parser.meta_dates,
        "headings": parser.headings,
        "tables": parser.tables,
        "lists": parser.lists,
        "semantic": parser.semantic,
        "blockquotes": parser.blockquotes,
        "text": " ".join("".join(parser._text_parts).split()),
        "external_links": external,
        "wikipedia_links": wikipedia,
        "wikidata_links": wikidata,
        "social_links": social,
        "document_links": documents,
        "jsonld": entities,
        "types": types,
    }


def _doc_from_page(page: dict, domain: str) -> dict:
    """Minimal feature dict from crawl metadata when HTML is unavailable."""
    return {
        "title": page.get("title") or "",
        "meta_description": page.get("meta_description") or "",
        "canonical": page.get("canonical") or "",
        "author": "", "author_rel": False, "sameas_link_rel": False,
        "meta_dates": [], "headings": {}, "tables": 0, "lists": 0,
        "semantic": set(), "blockquotes": 0, "text": "",
        "external_links": [], "wikipedia_links": [], "wikidata_links": [],
        "social_links": [], "document_links": [], "jsonld": [], "types": set(),
    }


# --------------------------------------------------------------------------- #
# fetching (urllib, short timeout, monkeypatch-friendly)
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


def _match_platform(domain: str, platforms: list[dict]) -> dict | None:
    dom = normalize_domain(domain)
    for p in platforms:
        host = (urlparse(p.get("url", "")).hostname or "").lower().removeprefix("www.")
        if host == dom:
            return p
    return None


# --------------------------------------------------------------------------- #
# evidence signal helpers
# --------------------------------------------------------------------------- #

def _has_statistics(text: str) -> bool:
    if re.search(r"\d[\d,.]*\s*%", text):
        return True
    if re.search(r"[%$€£]\s?\d", text):
        return True
    if re.search(r"\b(million|billion|trillion)\b", text, re.IGNORECASE):
        return True
    if re.search(r"\d+\s*(?:out of|of every)\s*\d+", text, re.IGNORECASE):
        return True
    return False


def _numeric_claims(text: str) -> int:
    return len(set(re.findall(r"\b\d[\d,.]*\b", text)))


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #

def _score_items(ctx: dict) -> list[dict]:
    pages: list[dict] = ctx["pages"]
    docs: list[dict] = ctx["docs"]
    platform = ctx["platform"]

    titles = [d["title"] for d in docs if d["title"]] + \
             [p.get("title") or "" for p in pages if p.get("title")]
    all_text = " ".join(d["text"] for d in docs)
    jsonld_types: set[str] = set()
    jsonld_entities: list[dict] = []
    for d in docs:
        jsonld_types |= d["types"]
        jsonld_entities.extend(d["jsonld"])

    ext_links = [u for d in docs for u in d["external_links"]]

    items: list[dict] = []

    def add(iid, layer, label, ok):
        items.append({"id": iid, "layer": layer, "label": label, "pass": bool(ok)})

    # ---- Structure (10) ----------------------------------------------------
    add("structure.title_present", "structure", "Title present", bool(titles))
    add("structure.title_length", "structure", "Title length 10-70 chars",
        any(10 <= len(t) <= 70 for t in titles))
    add("structure.h1_present", "structure", "H1 present",
        any(d["headings"].get("h1", 0) >= 1 for d in docs))
    add("structure.h1_single", "structure", "Exactly one H1",
        any(d["headings"].get("h1", 0) == 1 for d in docs))
    add("structure.heading_hierarchy", "structure", "H1 followed by subheadings",
        any(d["headings"].get("h1", 0) >= 1 and
            (d["headings"].get("h2", 0) >= 1 or d["headings"].get("h3", 0) >= 1)
            for d in docs))
    add("structure.semantic_tags", "structure", "Semantic landmark tags",
        any(len(d["semantic"]) >= 1 for d in docs))
    add("structure.tables", "structure", "Tables present",
        any(d["tables"] >= 1 for d in docs))
    add("structure.lists", "structure", "Lists present",
        any(d["lists"] >= 1 for d in docs))
    add("structure.canonical", "structure", "Canonical URL present",
        any(d["canonical"] for d in docs) or any(p.get("canonical") for p in pages))
    add("structure.meta_description", "structure", "Meta description present",
        any(d["meta_description"] for d in docs) or
        any(p.get("meta_description") for p in pages))

    # ---- Evidence (10) -----------------------------------------------------
    add("evidence.statistics_present", "evidence", "Statistics present",
        _has_statistics(all_text))
    add("evidence.numeric_claims", "evidence", ">=3 distinct numeric claims",
        _numeric_claims(all_text) >= 3)
    add("evidence.citation_links", "evidence", "Links to external sources",
        len(ext_links) >= 1)
    add("evidence.sources_section", "evidence", "Sources/references section",
        bool(re.search(r"\b(sources|references|bibliography|works cited|citations|further reading)\b",
                       all_text, re.IGNORECASE)))
    add("evidence.primary_source_links", "evidence", "Links to primary sources",
        any((urlparse(u).hostname or "").lower().endswith((".gov", ".edu", ".org"))
            for u in ext_links))
    add("evidence.dates_present", "evidence", "Dates present",
        bool(re.search(r"\b(?:19|20)\d{2}\b", all_text)))
    add("evidence.last_updated", "evidence", "Last-updated signal",
        bool(re.search(r"\b(?:last\s+updated|updated|last\s+modified|published|modified)\b",
                       all_text, re.IGNORECASE))
        or any(d["meta_dates"] for d in docs)
        or any(j.get("dateModified") or j.get("datePublished") for j in jsonld_entities))
    add("evidence.quotes", "evidence", "Quotes/attributed statements",
        any(d["blockquotes"] >= 1 for d in docs))
    add("evidence.attribution", "evidence", "Author attribution",
        any(d["author"] or d["author_rel"] for d in docs)
        or any(j.get("author") for j in jsonld_entities)
        or "Person" in jsonld_types)
    add("evidence.data_links", "evidence", "Document/data links",
        any(d["document_links"] for d in docs))

    # ---- Entity (11) -------------------------------------------------------
    add("entity.organization", "entity", "Organization JSON-LD",
        "Organization" in jsonld_types)
    add("entity.website", "entity", "WebSite JSON-LD", "WebSite" in jsonld_types)
    add("entity.product", "entity", "Product JSON-LD", "Product" in jsonld_types)
    add("entity.name", "entity", "Entity name defined",
        any(j.get("name") for j in jsonld_entities))
    add("entity.url", "entity", "Entity URL defined",
        any(j.get("url") or j.get("@id") for j in jsonld_entities))
    add("entity.logo", "entity", "Entity logo defined",
        any(j.get("logo") for j in jsonld_entities))
    add("entity.description", "entity", "Entity description defined",
        any(j.get("description") for j in jsonld_entities))
    add("entity.sameas", "entity", "sameAs links present",
        any(isinstance(j.get("sameAs"), list) and j["sameAs"] for j in jsonld_entities))
    add("entity.contact", "entity", "Contact info defined",
        any(j.get("contactPoint") or j.get("email") or j.get("telephone")
            for j in jsonld_entities))
    add("entity.search_action", "entity", "WebSite SearchAction (disambiguation)",
        any(j.get("potentialAction") for j in jsonld_entities))
    add("entity.sameas_wikidata", "entity", "sameAs references Wikipedia/Wikidata",
        any(isinstance(s, str) and ("wikidata.org" in s or "wikipedia.org" in s)
            for j in jsonld_entities for s in (j.get("sameAs") or [])))

    # ---- Notability (10) ---------------------------------------------------
    add("notability.platform_match", "notability", "Domain is a known platform",
        platform is not None)
    add("notability.high_authority", "notability", "High-authority platform (DR>=70)",
        platform is not None and (platform.get("authority") or 0) >= 70)
    add("notability.wikipedia_coverage", "notability", "Wikipedia coverage",
        any(d["wikipedia_links"] for d in docs))
    add("notability.wikidata_coverage", "notability", "Wikidata coverage",
        any(d["wikidata_links"] for d in docs))
    add("notability.social_profiles", "notability", "Social profile links",
        any(d["social_links"] for d in docs))
    add("notability.llms_txt", "notability", "llms.txt present", ctx["llms_present"])
    add("notability.robots_txt", "notability", "robots.txt present", ctx["robots_present"])
    add("notability.crawl_depth", "notability", ">=3 crawlable pages", len(pages) >= 3)
    add("notability.external_citations", "notability", ">=2 external citations",
        len(ext_links) >= 2)
    add("notability.sameas_breadth", "notability", ">=2 sameAs profiles",
        any(isinstance(j.get("sameAs"), list) and len(j["sameAs"]) >= 2
            for j in jsonld_entities))

    return items


def seen_audit(domain: str, max_pages: int = 10, delay: float = 0.0,
               timeout: int = 5) -> dict:
    """Run the 41-item SEEN audit against a domain.

    Returns {domain, items: [{id, layer, label, pass}], layers: {layer:
    {score, total}}, weakest: [layer], total: {score, total}}.
    """
    dom = normalize_domain(domain)
    start_url = f"https://{dom}"
    pages = crawl.crawl(dom, start_url, max_pages=max_pages, delay=delay,
                        respect_robots=False, timeout=timeout)

    docs: list[dict] = []
    for page in pages:
        status, html = _fetch(page["url"], timeout)
        if status == 200 and html:
            docs.append(analyze_html(html, page["url"], dom))
        else:
            docs.append(_doc_from_page(page, dom))

    robots_status, _ = _fetch(f"https://{dom}/robots.txt", timeout)
    llms_status, _ = _fetch(f"https://{dom}/llms.txt", timeout)

    ctx = {
        "pages": pages,
        "docs": docs,
        "platform": _match_platform(dom, load_platforms()),
        "robots_present": robots_status == 200,
        "llms_present": llms_status == 200,
    }
    items = _score_items(ctx)

    layers: dict[str, dict] = {L: {"score": 0, "total": 0} for L in LAYERS}
    for item in items:
        layers[item["layer"]]["total"] += 1
        if item["pass"]:
            layers[item["layer"]]["score"] += 1

    ratios = {L: layers[L]["score"] / layers[L]["total"]
              if layers[L]["total"] else 0.0 for L in LAYERS}
    min_ratio = min(ratios.values())
    weakest = [L for L in LAYERS if ratios[L] == min_ratio]

    total_score = sum(layers[L]["score"] for L in LAYERS)
    total_items = sum(layers[L]["total"] for L in LAYERS)

    return {
        "domain": dom,
        "items": items,
        "layers": layers,
        "weakest": weakest,
        "total": {"score": total_score, "total": total_items},
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def cmd_seen_audit(args) -> int:
    try:
        result = seen_audit(args.domain, max_pages=getattr(args, "max_pages", 10))
    except Exception as e:  # noqa: BLE001 - surface any failure to the user
        print(f"error: audit failed: {e}")
        return 1

    if getattr(args, "json", False):
        print(json.dumps(result, indent=2, ensure_ascii=False, default=list))
        return 0

    print(f"SEEN audit — {result['domain']}")
    order = sorted(LAYERS, key=lambda L: result["layers"][L]["score"] / result["layers"][L]["total"])
    for layer in order:
        s = result["layers"][layer]
        mark = "   <-- weakest" if layer in result["weakest"] else ""
        print(f"  {layer.capitalize():<12} {s['score']}/{s['total']}{mark}")
    t = result["total"]
    print(f"  {'total':<12} {t['score']}/{t['total']}")
    return 0


def register(sub) -> None:
    p = sub.add_parser("seen", help="41-item SEEN GEO audit (Engine 04)")
    sp = p.add_subparsers(dest="sub", metavar="COMMAND")

    a = sp.add_parser("audit", help="audit a domain against the SEEN checklist")
    a.add_argument("--domain", required=True, help="domain to audit, e.g. example.com")
    a.add_argument("--max-pages", type=int, default=10, help="pages to crawl (default 10)")
    a.add_argument("--json", action="store_true", help="emit JSON")
    a.set_defaults(func=cmd_seen_audit)
