"""FeatGEO structural features — optimize citable structure. Owner: agent C.

Score a page's document-level structural features that drive citation (tables,
lists, answer-first framing, quote-worthy stat blocks, heading hierarchy, FAQ,
schema) per FeatGEO (ACL 2026) and the structural-features paper (+17.3%
citation).

Structure signals are extracted with a dedicated `html.parser` (butter.crawl's
`parse_html` only returns title/meta/canonical/links, not document structure),
and Schema.org detection reuses `butter.ax.extract_jsonld`. Page fetching
reuses `butter.crawl.crawl` + a short-timeout urllib fetch.

CLI: butter featurize audit --domain d [--json]
"""
from __future__ import annotations

import json
import re
import urllib.request
from html.parser import HTMLParser

from .ax import extract_jsonld
from .crawl import USER_AGENT, crawl, read_capped

_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_SKIP_TAGS = {"script", "style"}

_DEFINITION_RE = re.compile(
    r"\b(is|are|was|were|means|refers to|defined as|stands for|denotes)\b",
    re.IGNORECASE,
)
_COLON_DEF_RE = re.compile(r"[A-Za-z]\s*:\s*[A-Za-z]")

# A stat block is a number attached to a % / $ / unit, or a scale word.
_STAT_PERCENT_RE = re.compile(r"\d[\d,.]*\s*%")
_STAT_CURRENCY_RE = re.compile(r"[%$€£]\s?\d")
_STAT_MULT_RE = re.compile(r"\d[\d,.]*\s*[xX]\b")
_STAT_SCALE_RE = re.compile(r"\d[\d,.]*\s*(million|billion|trillion)", re.IGNORECASE)
_STAT_UNIT_RE = re.compile(
    r"\d[\d,.]*\s*(users|customers|years|hours|days|weeks|months|times|gb|tb|mb|kb|kg|km|cm)\b",
    re.IGNORECASE,
)


def normalize_domain(domain: str) -> str:
    d = (domain or "").strip().lower()
    d = re.sub(r"^https?://", "", d)
    d = d.split("/")[0].split(":")[0].strip()
    return d.removeprefix("www.")


# --------------------------------------------------------------------------- #
# structural HTML parsing
# --------------------------------------------------------------------------- #

class _StructureParser(HTMLParser):
    """Extract document-order headings/paragraphs/strong + structure counts."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables = 0
        self.lists = 0
        self.headings: list[tuple[int, str]] = []
        self.paragraphs: list[str] = []
        self.strong_texts: list[str] = []
        self.text_parts: list[str] = []
        self._skip = 0
        self._open: list[tuple[str, int, list]] = []  # (kind, level, buffer)

    def handle_starttag(self, tag, attrs) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            self._skip += 1
            return
        if tag == "table":
            self.tables += 1
        elif tag in ("ul", "ol"):
            self.lists += 1
        elif tag in _HEADING_TAGS:
            self._open.append(("h", int(tag[1]), []))
        elif tag == "p":
            self._open.append(("p", 0, []))
        elif tag == "strong":
            self._open.append(("strong", 0, []))

    def handle_endtag(self, tag) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
            return
        if tag in _HEADING_TAGS:
            self._close("h")
        elif tag == "p":
            self._close("p")
        elif tag == "strong":
            self._close("strong")

    def _close(self, kind: str) -> None:
        idx = None
        for i in range(len(self._open) - 1, -1, -1):
            if self._open[i][0] == kind:
                idx = i
                break
        if idx is None:
            return
        to_finalize = self._open[idx:]
        del self._open[idx:]
        for k, level, buf in to_finalize:
            text = " ".join("".join(buf).split())
            if k == "h":
                self.headings.append((level, text))
            elif k == "p":
                self.paragraphs.append(text)
            elif k == "strong":
                self.strong_texts.append(text)

    def handle_data(self, data) -> None:
        if self._skip:
            return
        self.text_parts.append(data)
        for _, _, buf in self._open:
            buf.append(data)


# --------------------------------------------------------------------------- #
# feature detection
# --------------------------------------------------------------------------- #

def _has_definition(text: str) -> bool:
    return bool(_DEFINITION_RE.search(text) or _COLON_DEF_RE.search(text))


def _has_stat(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    return bool(
        _STAT_PERCENT_RE.search(t)
        or _STAT_CURRENCY_RE.search(t)
        or _STAT_MULT_RE.search(t)
        or _STAT_SCALE_RE.search(t)
        or _STAT_UNIT_RE.search(t)
    )


def _jsonld_has_faq(blocks: list[dict]) -> bool:
    for block in blocks:
        j = block.get("json")
        if not isinstance(j, (dict, list)):
            continue
        if isinstance(j, list):
            return any(_jsonld_has_faq([{"json": x}]) for x in j)
        types = j.get("@type")
        type_strs = types if isinstance(types, list) else [types]
        if any(isinstance(t, str) and "faqpage" in t.lower() for t in type_strs):
            return True
        main = j.get("mainEntity")
        entities = main if isinstance(main, list) else [main]
        if any(isinstance(e, dict) and str(e.get("@type")).lower() == "question"
               for e in entities):
            return True
    return False


def _heading_hierarchy_ok(headings: list[tuple[int, str]]) -> bool:
    levels = sorted({lvl for lvl, _ in headings})
    if not levels:
        return True
    # No skips: h1 present and levels form a contiguous 1..max sequence.
    return 1 in levels and levels == list(range(1, max(levels) + 1))


def _faq_from_headings(headings: list[tuple[int, str]]) -> bool:
    h2 = sum(1 for lvl, _ in headings if lvl == 2)
    h3 = sum(1 for lvl, _ in headings if lvl == 3)
    pairs = sum(
        1 for i in range(len(headings) - 1)
        if headings[i][0] == 2 and headings[i + 1][0] == 3
    )
    return (pairs >= 2) or (h2 >= 1 and h3 >= 2)


def analyze_features(html: str, base_url: str = "", domain: str = "") -> dict:
    """Parse one page into its structural-feature dict."""
    parser = _StructureParser()
    try:
        parser.feed(html or "")
    except Exception:
        pass

    first_heading = parser.headings[0][1] if parser.headings else ""
    first_para = parser.paragraphs[0] if parser.paragraphs else ""
    intro = " ".join(x for x in (first_heading, first_para) if x).strip()
    answer_first = bool(intro) and len(intro) < 280 and _has_definition(intro)

    blocks = extract_jsonld(html or "")
    faq = _jsonld_has_faq(blocks) or _faq_from_headings(parser.headings)

    return {
        "tables": parser.tables,
        "lists": parser.lists,
        "answer_first": answer_first,
        "stat_blocks": sum(1 for t in parser.strong_texts if _has_stat(t)),
        "heading_hierarchy": _heading_hierarchy_ok(parser.headings),
        "faq": faq,
        "schema": any(block.get("json") for block in blocks),
        "headings": [lvl for lvl, _ in parser.headings],
    }


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #

_FEATURE_KEYS = (
    "tables", "lists", "answer_first", "stat_blocks",
    "heading_hierarchy", "faq", "schema",
)


def _score(features: dict) -> float:
    s = 0.0
    s += min(15.0, features["tables"] * 5.0)
    s += min(15.0, features["lists"] * 3.0)
    s += 20.0 if features["answer_first"] else 0.0
    s += min(20.0, features["stat_blocks"] * 10.0)
    s += 10.0 if features["heading_hierarchy"] else 0.0
    s += 10.0 if features["faq"] else 0.0
    s += 10.0 if features["schema"] else 0.0
    return round(min(100.0, max(0.0, s)), 1)


def _empty_features() -> dict:
    bools = {"answer_first", "heading_hierarchy", "faq", "schema"}
    return {k: (k not in bools) and 0 or False for k in _FEATURE_KEYS}


# --------------------------------------------------------------------------- #
# fetching (urllib, short timeout, monkeypatch-friendly)
# --------------------------------------------------------------------------- #

def _fetch(url: str, timeout: int = 5) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", getattr(resp, "code", 200)) or 200)
            text = read_capped(resp).decode("utf-8", errors="replace")
        return status, text
    except Exception:
        return 0, ""


def structural_score(domain: str, pages: list[dict]) -> dict:
    """Score a site's structural features across pages.

    ``pages`` is a crawl result (list of dicts with at least ``url``). Pages may
    carry an ``html`` key (used directly, no network); otherwise the HTML is
    fetched. Returns {domain, features, score (0-100), pages_analyzed}.
    """
    dom = normalize_domain(domain)
    docs: list[dict] = []
    for page in (pages or []):
        if not isinstance(page, dict):
            continue
        html = page.get("html") or ""
        url = page.get("url") or ""
        if not html and url:
            status, text = _fetch(url)
            if status == 200 and text:
                html = text
        if html:
            docs.append(analyze_features(html, url, dom))

    if not docs:
        return {"domain": dom, "features": _empty_features(),
                "score": 0.0, "pages_analyzed": 0}

    features = {
        "tables": sum(d["tables"] for d in docs),
        "lists": sum(d["lists"] for d in docs),
        "answer_first": any(d["answer_first"] for d in docs),
        "stat_blocks": sum(d["stat_blocks"] for d in docs),
        "heading_hierarchy": all(d["heading_hierarchy"] for d in docs),
        "faq": any(d["faq"] for d in docs),
        "schema": any(d["schema"] for d in docs),
    }
    return {
        "domain": dom,
        "features": features,
        "score": _score(features),
        "pages_analyzed": len(docs),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def cmd_featurize_audit(args) -> int:
    dom = normalize_domain(args.domain)
    start_url = f"https://{dom}"
    try:
        pages = crawl(dom, start_url, max_pages=getattr(args, "max_pages", 10),
                      delay=0.0, respect_robots=False, timeout=5)
        result = structural_score(dom, pages)
    except Exception as e:  # noqa: BLE001 - surface any failure to the user
        print(f"error: featurize audit failed: {e}")
        return 1

    if getattr(args, "json", False):
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    print(f"FeatGEO structural audit — {result['domain']} "
          f"({result['pages_analyzed']} page(s))")
    f = result["features"]
    labels = (
        ("tables", f["tables"]),
        ("lists", f["lists"]),
        ("answer_first", "yes" if f["answer_first"] else "no"),
        ("stat_blocks", f["stat_blocks"]),
        ("heading_hierarchy", "ok" if f["heading_hierarchy"] else "skip"),
        ("faq", "yes" if f["faq"] else "no"),
        ("schema", "yes" if f["schema"] else "no"),
    )
    for label, value in labels:
        print(f"  {label:<18} {value}")
    print(f"  {'score':<18} {result['score']}/100")
    return 0


def register(sub) -> None:
    p = sub.add_parser("featurize", help="FeatGEO structural-feature audit")
    sp = p.add_subparsers(dest="sub", metavar="SUB")

    a = sp.add_parser("audit", help="score a domain's structural features")
    a.add_argument("--domain", required=True, help="domain to audit, e.g. example.com")
    a.add_argument("--max-pages", type=int, default=10, help="pages to crawl (default 10)")
    a.add_argument("--json", action="store_true", help="emit JSON")
    a.set_defaults(func=cmd_featurize_audit)
