"""Agentic commerce / product layer. Owner: agent B.

Product entity resolution (SKU/GTIN), Product/Offer/Review/AggregateRating schema
generation, product-feed diagnostics, and Universal Commerce Protocol (UCP)
readiness. Grounded in Google's UCP and OpenAI's Agentic Commerce Protocol (2026).
Reuse butter.entities.schema_graph patterns and butter.data. stdlib-only.

CLI: butter product audit|schema|feed|ucp --domain d [--json]
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from . import crawl
from .seen import analyze_html, normalize_domain

USER_AGENT = crawl.USER_AGENT

# --------------------------------------------------------------------------- #
# identifier detection (SKU / GTIN / ISBN)
# --------------------------------------------------------------------------- #

# GTIN-8 / GTIN-12 / GTIN-13 / GTIN-14: digit runs (dash/space separated allowed),
# checksum-validated so phone numbers / random digits don't pass.
_GTIN_RE = re.compile(r"\b(?:\d[-\s]?){7,13}\d\b")

# ISBN-10: requires an explicit "ISBN" label (a bare 10-digit number is ambiguous).
_ISBN10_RE = re.compile(
    r"\bISBN(?:-10)?\s*:?\s*((?:[0-9][\s\-]?){9}[0-9Xx])\b", re.IGNORECASE
)

# Labeled SKU-like tokens: SKU / MPN / model / part / item number.
_SKU_LABELED_RE = re.compile(
    r"\b(?:SKU|MPN|MFR(?:\.?\s*PART)?|MODEL(?:\.?\s*NO\.?| NUMBER)?|"
    r"PART(?:\.?\s*NO\.?| NUMBER)?|ITEM(?:\.?\s*NO\.?| NUMBER)?|REF)\s*[:#]?\s*"
    r"([A-Za-z0-9][A-Za-z0-9\-_\.]{2,})",
    re.IGNORECASE,
)

# Generic SKU shape: 2-5 uppercase letters, separator, 3+ alphanumerics that
# contain at least one digit (e.g. ABC-12345, XK-9988).
_SKU_GENERIC_RE = re.compile(r"\b[A-Z]{2,5}[-_](?=[A-Z0-9]*\d)[A-Z0-9]{3,}\b")


def _dedupe(seq) -> list:
    seen: set = set()
    out: list = []
    for x in seq:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _gtin_checksum_ok(digits: str) -> bool:
    """Validate a GTIN-8/12/13/14 check digit (mod-10, weighted from the right)."""
    n = len(digits)
    if n not in (8, 12, 13, 14) or not digits.isdigit():
        return False
    total = 0
    for i, ch in enumerate(digits[:-1]):
        pos_from_right = n - 1 - i
        weight = 3 if pos_from_right % 2 == 1 else 1
        total += int(ch) * weight
    check = (10 - total % 10) % 10
    return check == int(digits[-1])


def _isbn10_checksum_ok(raw: str) -> bool:
    if len(raw) != 10 or not raw[:9].isdigit():
        return False
    if not (raw[-1].isdigit() or raw[-1] in "Xx"):
        return False
    total = 0
    for i, ch in enumerate(raw, start=1):
        v = 10 if ch in "Xx" else int(ch)
        total += i * v
    return total % 11 == 0


def find_gtins(text: str) -> list[str]:
    """Detect GTIN-8/12/13/14 and ISBN-10 codes in text (checksum-validated)."""
    out: list[str] = []
    for m in _GTIN_RE.finditer(text or ""):
        raw = re.sub(r"[-\s]", "", m.group(0))
        if len(raw) in (8, 12, 13, 14) and _gtin_checksum_ok(raw):
            out.append(raw)
    for m in _ISBN10_RE.finditer(text or ""):
        raw = re.sub(r"[-\s]", "", m.group(1)).upper()
        if _isbn10_checksum_ok(raw):
            out.append(raw)
    return _dedupe(out)


def find_skus(text: str) -> list[str]:
    """Detect SKU-like tokens (labeled SKU/MPN/part/model or generic ABC-12345)."""
    out: list[str] = []
    for m in _SKU_LABELED_RE.finditer(text or ""):
        out.append(m.group(1).strip())
    for m in _SKU_GENERIC_RE.finditer(text or ""):
        out.append(m.group(0))
    return _dedupe(out)


# --------------------------------------------------------------------------- #
# JSON-LD helpers
# --------------------------------------------------------------------------- #

def _node_types(node) -> list[str]:
    if not isinstance(node, dict):
        return []
    t = node.get("@type")
    if isinstance(t, list):
        return [str(x) for x in t]
    if t:
        return [str(t)]
    return []


def _iter_nodes(block):
    """Yield individual schema nodes from a JSON-LD object (@graph aware)."""
    if not isinstance(block, dict):
        return
    graph = block.get("@graph")
    if isinstance(graph, list):
        for n in graph:
            if isinstance(n, dict):
                yield n
    else:
        yield block


def _norm_availability(a) -> str:
    if not a:
        return ""
    a = str(a)
    if a.startswith("http"):
        return a
    if "/" in a:
        tail = a.rstrip("/").rsplit("/", 1)[-1]
        return f"https://schema.org/{tail}"
    return f"https://schema.org/{a}"


def _coerce_offer(j: dict) -> dict:
    avail = j.get("availability")
    if isinstance(avail, dict):
        avail = avail.get("@id") or avail.get("name")
    price = j.get("price")
    return {
        "price": str(price) if price is not None else "",
        "priceCurrency": j.get("priceCurrency") or "",
        "availability": _norm_availability(avail),
        "url": j.get("url") or "",
    }


def _coerce_rating(j: dict) -> dict:
    return {
        "ratingValue": j.get("ratingValue"),
        "reviewCount": j.get("reviewCount"),
        "bestRating": j.get("bestRating"),
    }


def _coerce_review(j: dict) -> dict:
    author = j.get("author")
    if isinstance(author, dict):
        author = author.get("name")
    rr = j.get("reviewRating")
    if isinstance(rr, dict):
        rr = rr.get("ratingValue")
    return {
        "author": str(author) if author else "",
        "reviewBody": j.get("reviewBody") or "",
        "reviewRating": rr,
    }


_META_TAG_RE = re.compile(r"<meta\b[^>]*>", re.IGNORECASE)


def _meta_map(html: str) -> dict:
    """Map meta name/property -> content (attribute-order independent)."""
    out: dict = {}
    for m in _META_TAG_RE.finditer(html or ""):
        tag = m.group(0)
        key = re.search(r'(?:name|property)=["\']([^"\']+)["\']', tag, re.IGNORECASE)
        content = re.search(r'content=["\']([^"\']*)["\']', tag, re.IGNORECASE)
        if key and content:
            out[key.group(1).lower()] = content.group(1)
    return out


# --------------------------------------------------------------------------- #
# product entity
# --------------------------------------------------------------------------- #

def product_entity(domain: str, pages: list[dict]) -> dict:
    """Resolve a product entity from crawled pages.

    Returns {product_name, skus, gtins, offers, detected_from, reviews, rating,
    canonical, merchant, has_product_schema, url}. Pages may carry an optional
    `html` key with raw HTML; otherwise signals come from crawl metadata only.
    """
    dom = normalize_domain(domain)
    base = f"https://{dom}"

    skus: list[str] = []
    gtins: list[str] = []
    offers: list[dict] = []
    reviews: list[dict] = []
    rating: dict | None = None
    product_name = ""
    canonical = ""
    merchant = ""
    detected_from: list[str] = []
    has_product_schema = False

    for page in pages or []:
        html = page.get("html") or ""
        url = page.get("url") or ""
        doc = analyze_html(html, url, dom) if html else None

        text = " ".join(filter(None, [
            page.get("title") or "",
            page.get("meta_description") or "",
            doc["text"] if doc else "",
        ]))

        found_skus = find_skus(text)
        found_gtins = find_gtins(text)
        if found_skus:
            skus += found_skus
            detected_from.append("text:sku")
        if found_gtins:
            gtins += found_gtins
            detected_from.append("text:gtin")

        if page.get("canonical") and not canonical:
            canonical = page["canonical"]

        if not doc:
            continue

        meta = _meta_map(html)
        if meta.get("og:site_name") and not merchant:
            merchant = meta["og:site_name"]
        if meta.get("og:title") and not product_name:
            product_name = meta["og:title"]

        for node in doc["jsonld"]:
            for inner in _iter_nodes(node):
                for t in _node_types(inner):
                    if t == "Product":
                        has_product_schema = True
                        detected_from.append("jsonld:Product")
                        if inner.get("name") and not product_name:
                            product_name = str(inner["name"])
                        if inner.get("sku"):
                            skus.append(str(inner["sku"]))
                        for g in ("gtin13", "gtin12", "gtin8", "gtin14", "gtin", "isbn"):
                            v = inner.get(g)
                            if v:
                                gtins.append(str(v))
                        off = inner.get("offers")
                        if isinstance(off, dict):
                            offers.append(_coerce_offer(off))
                        elif isinstance(off, list):
                            for o in off:
                                if isinstance(o, dict):
                                    offers.append(_coerce_offer(o))
                        ar = inner.get("aggregateRating")
                        if isinstance(ar, dict) and rating is None:
                            rating = _coerce_rating(ar)
                        rv = inner.get("review")
                        rvs = rv if isinstance(rv, list) else ([rv] if isinstance(rv, dict) else [])
                        for r in rvs:
                            if isinstance(r, dict):
                                reviews.append(_coerce_review(r))
                    elif t == "Offer":
                        offers.append(_coerce_offer(inner))
                        detected_from.append("jsonld:Offer")
                    elif t == "AggregateRating":
                        if rating is None:
                            rating = _coerce_rating(inner)
                            detected_from.append("jsonld:AggregateRating")
                    elif t == "Review":
                        reviews.append(_coerce_review(inner))
                        detected_from.append("jsonld:Review")
                    elif t in ("Organization", "Brand") and inner.get("name") and not merchant:
                        merchant = str(inner["name"])

    if not product_name:
        for page in pages or []:
            if page.get("title"):
                product_name = page["title"]
                detected_from.append("title")
                break

    return {
        "domain": dom,
        "product_name": product_name,
        "skus": _dedupe(skus),
        "gtins": _dedupe(gtins),
        "offers": offers,
        "reviews": reviews,
        "rating": rating,
        "detected_from": _dedupe(detected_from),
        "canonical": canonical,
        "merchant": merchant,
        "has_product_schema": has_product_schema,
        "url": canonical or base,
    }


def _fetch(url: str, timeout: int = 5) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", getattr(resp, "code", 200)) or 200)
            text = crawl.read_capped(resp).decode("utf-8", errors="replace")
        return status, text
    except Exception:
        return 0, ""


def product_audit(domain: str, max_pages: int = 10, delay: float = 0.0,
                  timeout: int = 5) -> dict:
    """Crawl a domain, fetch HTML per page, and resolve a product entity."""
    dom = normalize_domain(domain)
    start = f"https://{dom}"
    pages = crawl.crawl(dom, start, max_pages=max_pages, delay=delay,
                        respect_robots=False, timeout=timeout)
    for p in pages:
        status, html = _fetch(p["url"], timeout)
        if status == 200:
            p["html"] = html
    return product_entity(dom, pages)


# --------------------------------------------------------------------------- #
# schema generation
# --------------------------------------------------------------------------- #

def _num(v):
    if v is None:
        return None
    try:
        f = float(v)
        return int(f) if f.is_integer() else f
    except (TypeError, ValueError):
        return None


def product_schema(product: dict) -> dict:
    """Build a connected Schema.org @graph (Product + Offer + AggregateRating + Review)."""
    base = (product.get("url") or product.get("canonical") or "#product").rstrip("/")
    pid = f"{base}#product"
    name = product.get("product_name") or ""
    skus = product.get("skus") or []
    gtins = product.get("gtins") or []
    offers = product.get("offers") or []
    merchant = product.get("merchant") or ""

    product_node: dict = {"@type": "Product", "@id": pid}
    if name:
        product_node["name"] = name
    if skus:
        product_node["sku"] = skus[0]
    if gtins:
        g = str(gtins[0])
        key = {8: "gtin8", 12: "gtin12", 13: "gtin13", 14: "gtin14"}.get(len(g), "gtin")
        product_node[key] = g
    if product.get("canonical"):
        product_node["url"] = product["canonical"]
    if merchant:
        product_node["brand"] = {"@type": "Brand", "name": merchant}

    graph: list[dict] = [product_node]

    for i, off in enumerate(offers):
        oid = f"{base}#offer-{i}"
        node: dict = {"@type": "Offer", "@id": oid, "itemOffered": {"@id": pid}}
        price = off.get("price")
        if price not in (None, ""):
            node["price"] = price
        node["priceCurrency"] = off.get("priceCurrency") or "USD"
        node["availability"] = _norm_availability(off.get("availability")) or "https://schema.org/InStock"
        if off.get("url"):
            node["url"] = off["url"]
        graph.append(node)

    rating = product.get("rating")
    if isinstance(rating, dict):
        rid = f"{base}#aggregate-rating"
        rnode: dict = {"@type": "AggregateRating", "@id": rid, "itemReviewed": {"@id": pid}}
        rv = _num(rating.get("ratingValue"))
        rc = _num(rating.get("reviewCount"))
        if rv is not None:
            rnode["ratingValue"] = rv
        if rc is not None:
            rnode["reviewCount"] = rc
        if len(rnode) > 2:
            graph.append(rnode)

    for i, rev in enumerate(product.get("reviews") or []):
        rvid = f"{base}#review-{i}"
        rnode: dict = {"@type": "Review", "@id": rvid, "itemReviewed": {"@id": pid}}
        if rev.get("author"):
            rnode["author"] = {"@type": "Person", "name": rev["author"]}
        if rev.get("reviewBody"):
            rnode["reviewBody"] = rev["reviewBody"]
        if rev.get("reviewRating") is not None:
            rnode["reviewRating"] = {"@type": "Rating", "ratingValue": _num(rev["reviewRating"])}
        graph.append(rnode)

    return {"@context": "https://schema.org", "@graph": graph}


# --------------------------------------------------------------------------- #
# feed diagnostics
# --------------------------------------------------------------------------- #

REQUIRED_FIELDS = ("price", "availability", "gtin")
URL_FIELDS = ("link", "image_link")


def _is_valid_url(v: str) -> bool:
    try:
        p = urlparse(v)
    except Exception:
        return False
    return p.scheme in ("http", "https") and bool(p.netloc)


def feed_diagnostics(feed_lines: list[str]) -> list[dict]:
    """Inspect a product feed (header + TSV/CSV rows) and return a list of issues.

    Flags missing required columns/values (price, availability, gtin) and
    malformed URLs in link/image_link fields.
    """
    issues: list[dict] = []
    if not feed_lines or not any(l.strip() for l in feed_lines):
        return [{"line": 0, "field": "feed", "message": "empty feed"}]

    header_line = feed_lines[0]
    delim = "\t" if "\t" in header_line else ","
    header = [h.strip().lower() for h in header_line.split(delim)]
    if not header or not header[0]:
        return [{"line": 1, "field": "header", "message": "missing header row"}]

    for f in REQUIRED_FIELDS:
        if f not in header:
            issues.append({"line": 1, "field": f, "message": f"missing required column '{f}'"})

    for idx, line in enumerate(feed_lines[1:], start=2):
        if not line.strip():
            continue
        cols = line.split(delim)
        row = dict(zip(header, cols))
        for h in header:
            row.setdefault(h, "")
        for f in REQUIRED_FIELDS:
            if f in header and not (row.get(f) or "").strip():
                issues.append({"line": idx, "field": f,
                               "message": f"missing required field '{f}'"})
        for f in URL_FIELDS:
            v = (row.get(f) or "").strip()
            if f in header and v and not _is_valid_url(v):
                issues.append({"line": idx, "field": f, "message": f"invalid URL '{v}'"})
    return issues


# --------------------------------------------------------------------------- #
# UCP readiness
# --------------------------------------------------------------------------- #

def ucp_readiness(product: dict) -> dict:
    """Score UCP/ACP readiness. Returns {score, total, checklist}."""
    checklist: list[dict] = []

    def add(iid, label, ok):
        checklist.append({"id": iid, "label": label, "pass": bool(ok)})

    offers = product.get("offers") or []
    add("ucp.schema", "Product schema present", bool(product.get("has_product_schema")))
    add("ucp.price_availability", "Price + availability machine-readable",
        any(o.get("price") and o.get("availability") for o in offers))
    add("ucp.gtin", "GTIN present", bool(product.get("gtins")))
    add("ucp.canonical", "Canonical URL present", bool(product.get("canonical")))
    add("ucp.merchant", "Merchant metadata present",
        bool(product.get("merchant") or product.get("product_name")))

    score = sum(1 for c in checklist if c["pass"])
    return {"score": score, "total": len(checklist), "checklist": checklist}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _emit(args, obj, human_lines: list[str]) -> int:
    if getattr(args, "json", False):
        print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    else:
        for line in human_lines:
            print(line)
    return 0


def cmd_audit(args) -> int:
    try:
        entity = product_audit(args.domain, max_pages=getattr(args, "max_pages", 10))
    except Exception as e:  # noqa: BLE001
        print(f"error: audit failed: {e}")
        return 1
    lines = [
        f"product: {entity['product_name'] or '-'}",
        f"skus:    {', '.join(entity['skus']) or '-'}",
        f"gtins:   {', '.join(entity['gtins']) or '-'}",
        f"offers:  {len(entity['offers'])}",
        f"schema:  {'present' if entity['has_product_schema'] else 'absent'}",
        f"from:    {', '.join(entity['detected_from']) or '-'}",
    ]
    return _emit(args, entity, lines)


def cmd_schema(args) -> int:
    try:
        entity = product_audit(args.domain, max_pages=getattr(args, "max_pages", 10))
    except Exception as e:  # noqa: BLE001
        print(f"error: audit failed: {e}")
        return 1
    graph = product_schema(entity)
    print(json.dumps(graph, indent=2, ensure_ascii=False))
    return 0


def _read_feed_lines(source: str, domain: str, timeout: int = 5) -> list[str]:
    if not source:
        url = f"https://{normalize_domain(domain)}/products/feed"
        status, text = _fetch(url, timeout)
        return text.splitlines() if status == 200 else []
    if source == "-":
        return sys.stdin.read().splitlines()
    if source.startswith(("http://", "https://")):
        status, text = _fetch(source, timeout)
        return text.splitlines() if status == 200 else []
    return Path(source).read_text(encoding="utf-8", errors="replace").splitlines()


def cmd_feed(args) -> int:
    lines = _read_feed_lines(getattr(args, "feed", "") or "", args.domain)
    if not lines:
        print("error: no feed lines (use --feed <path|url|-> or a feed at /products/feed)")
        return 1
    issues = feed_diagnostics(lines)
    human = [f"- line {i['line']} [{i['field']}]: {i['message']}" for i in issues] or ["ok: no issues"]
    return _emit(args, issues, human)


def cmd_ucp(args) -> int:
    try:
        entity = product_audit(args.domain, max_pages=getattr(args, "max_pages", 10))
    except Exception as e:  # noqa: BLE001
        print(f"error: audit failed: {e}")
        return 1
    result = ucp_readiness(entity)
    result["domain"] = entity["domain"]
    lines = [f"ucp readiness: {result['score']}/{result['total']}"]
    for c in result["checklist"]:
        mark = "ok " if c["pass"] else "fail"
        lines.append(f"  [{mark}] {c['label']}")
    return _emit(args, result, lines)


def register(sub) -> None:
    p = sub.add_parser("product", help="agentic commerce / product layer (UCP/ACP)")
    psub = p.add_subparsers(dest="product_cmd", metavar="COMMAND")

    a = psub.add_parser("audit", help="resolve a product entity from a domain")
    a.add_argument("--domain", required=True)
    a.add_argument("--max-pages", type=int, default=10)
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_audit)

    s = psub.add_parser("schema", help="emit the Product/Offer schema @graph")
    s.add_argument("--domain", required=True)
    s.add_argument("--max-pages", type=int, default=10)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_schema)

    f = psub.add_parser("feed", help="diagnose a product feed (TSV/CSV)")
    f.add_argument("--domain")
    f.add_argument("--feed", help="path/URL to the feed, or '-' for stdin")
    f.add_argument("--json", action="store_true")
    f.set_defaults(func=cmd_feed)

    u = psub.add_parser("ucp", help="score UCP readiness")
    u.add_argument("--domain", required=True)
    u.add_argument("--max-pages", type=int, default=10)
    u.add_argument("--json", action="store_true")
    u.set_defaults(func=cmd_ucp)
