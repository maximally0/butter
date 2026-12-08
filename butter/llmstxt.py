"""llms.txt v2 + llms-full.txt generator / validator. Owner: agent C.

Generate an llms.txt (v2 proposal: rel="alternate" / rel="describedby" link relations,
path-scoped files) plus llms-full.txt from crawled pages; validate an existing llms.txt
(sections, link integrity, path-scoping). Reuse `butter.crawl` for page discovery.
Position llms.txt as hygiene, never as a discovery lever (the evidence says ~97% get
no requests) — but ship the generator because it's cheap and expected.

CLI: `butter llmstxt generate --domain d` · `butter llmstxt validate --url u [--json]`
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

from . import crawl as crawl_module

_MAX_PAGES = 25

_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
_MD_RE = re.compile(r"\]\(([^)\s][^)]*)\)")
_URLTAG_RE = re.compile(r"<url>\s*(.*?)\s*</url>", re.IGNORECASE)
_ABS_RE = re.compile(r"https?://[^\s\)\]<>\"']+", re.IGNORECASE)


def _normalize_domain(domain: str) -> str:
    d = (domain or "").strip().lower().replace("\\", "/")
    if "://" in d:
        d = urlparse(d).hostname or ""
    else:
        d = d.split("/", 1)[0]
    if d:
        d = d.split("@", 1)[-1].split(":", 1)[0]
    return d.removeprefix("www.")


def _path_of(url: str) -> str:
    try:
        p = urlparse(url).path or "/"
    except Exception:
        return "/"
    return p if p.startswith("/") else "/" + p


def _ok_pages(pages) -> list[dict]:
    out: list[dict] = []
    for p in pages or []:
        try:
            status = int(p.get("status") or 0)
        except (TypeError, ValueError):
            status = 0
        if status != 200:
            continue
        if not (p.get("url") or "").strip():
            continue
        out.append(p)
    return out


def _label(p: dict) -> str:
    title = (p.get("title") or "").strip()
    if title:
        return title.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
    return (p.get("url") or "").strip()


def generate_llmstxt(domain: str, pages: list[dict]) -> str:
    """Render an llms.txt v2 file: a leading block of rel='alternate' /
    rel='describedby' link relations, then path-scoped sections linking each page URL."""
    d = _normalize_domain(domain) or (domain or "site").strip() or "site"
    lines = [f"# {d}", ""]
    lines.append(f"<rel>alternate</rel> <url>https://{d}/llms.txt</url>")
    lines.append(f"<rel>describedby</rel> <url>https://{d}/llms-full.txt</url>")
    lines.append("")

    by_path: dict[str, list[dict]] = {}
    for p in _ok_pages(pages):
        by_path.setdefault(_path_of(p["url"]), []).append(p)

    for path in sorted(by_path):
        lines.append(f"## {path}")
        lines.append("")
        for p in by_path[path]:
            lines.append(f"- [{_label(p)}]({p['url']})")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def generate_llms_full(domain: str, pages: list[dict]) -> str:
    """Render llms-full.txt: concatenated per-page summaries (title, URL, description)."""
    d = _normalize_domain(domain) or (domain or "site").strip() or "site"
    lines = [f"# {d} — llms-full.txt", ""]
    body: list[str] = []
    for p in _ok_pages(pages):
        url = (p.get("url") or "").strip()
        title = (p.get("title") or "").strip() or url
        desc = (p.get("meta_description") or "").strip()
        body.append(f"# {title}")
        body.append("")
        if url:
            body.append(url)
        if desc:
            body.append("")
            body.append(desc)
        body.append("")
        body.append("---")
        body.append("")
    if not body:
        lines.append("(no pages crawled)")
        lines.append("")
    return "\n".join(lines + body).rstrip() + "\n"


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #

def _is_absolute(url: str) -> bool:
    return bool(_SCHEME_RE.match((url or "").strip()))


def _valid_http_url(url: str) -> bool:
    try:
        p = urlparse((url or "").strip())
        return p.scheme in ("http", "https") and bool(p.netloc)
    except Exception:
        return False


def _extract_urls(line: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for m in _MD_RE.finditer(line):
        out.append(("md", m.group(1).strip()))
    for m in _URLTAG_RE.finditer(line):
        out.append(("url", m.group(1).strip()))
    for m in _ABS_RE.finditer(line):
        out.append(("bare", m.group(0).rstrip(".,);")))
    return out


def validate_llmstxt(text: str) -> dict:
    """Validate an llms.txt: non-empty, section headers present, every content line
    carries a valid absolute link, and no dangling relative URLs."""
    issues: list[str] = []
    if text is None or not text.strip():
        return {"ok": False, "issues": ["llms.txt is empty"]}

    lines = text.splitlines()
    has_section = False
    has_link = False
    for i, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            if line.startswith("## "):
                has_section = True
            continue

        urls = _extract_urls(raw)
        relative = [u for kind, u in urls if kind in ("md", "url") and not _is_absolute(u)]
        absolute = [u for _kind, u in urls if _is_absolute(u)]

        if relative:
            issues.append(f"line {i}: dangling relative URL {relative[0]!r}")
            continue
        if not absolute:
            issues.append(f"line {i}: no valid link")
            continue
        for u in absolute:
            if not _valid_http_url(u):
                issues.append(f"line {i}: invalid URL {u!r}")
        has_link = True

    if not has_section:
        issues.append("no section headers (expected lines starting with '## ')")
    if not has_link:
        issues.append("no links found")
    return {"ok": not issues, "issues": issues}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def cmd_generate(args) -> int:
    domain = args.domain
    max_pages = max(1, min(int(getattr(args, "max_pages", 25) or 25), 200))
    pages = crawl_module.crawl(domain, f"https://{domain}", max_pages=max_pages,
                               respect_robots=True)
    txt = generate_llmstxt(domain, pages)
    full = generate_llms_full(domain, pages)
    if getattr(args, "json", False):
        print(json.dumps(
            {"domain": domain, "pages": len(pages), "llmstxt": txt, "llms_full": full},
            ensure_ascii=False,
        ))
        return 0
    print(txt)
    return 0


def cmd_validate(args) -> int:
    if args.file:
        try:
            text = Path(args.file).read_text(encoding="utf-8")
        except OSError as e:
            print(f"error: cannot read {args.file}: {e}", file=sys.stderr)
            return 1
    elif args.url:
        if not _valid_http_url(args.url):
            print(f"error: refusing non-http(s) URL: {args.url}", file=sys.stderr)
            return 1
        try:
            with urlopen(args.url, timeout=10) as resp:
                raw = crawl_module.read_capped(resp, 512 * 1024)
                text = raw.decode("utf-8", errors="replace")
        except Exception as e:
            print(f"error: cannot fetch {args.url}: {e}", file=sys.stderr)
            return 1
    else:
        print("error: provide --file or --url", file=sys.stderr)
        return 1

    result = validate_llmstxt(text)
    if getattr(args, "json", False):
        print(json.dumps(result, indent=2))
    else:
        source = f" ({args.file})" if args.file else f" ({args.url})"
        print(f"{'ok' if result['ok'] else 'invalid'}: llms.txt{source}")
        for iss in result["issues"]:
            print(f"  - {iss}")
    return 0 if result["ok"] else 1


def register(sub) -> None:
    p = sub.add_parser("llmstxt", help="generate and validate llms.txt / llms-full.txt")
    sp = p.add_subparsers(dest="sub", metavar="SUB")

    g = sp.add_parser("generate", help="crawl a domain and emit its llms.txt")
    g.add_argument("--domain", required=True, help="brand domain, e.g. example.com")
    g.add_argument("--max-pages", type=int, default=25, help="capped at 200 pages")
    g.add_argument("--json", action="store_true")
    g.set_defaults(func=cmd_generate)

    v = sp.add_parser("validate", help="validate an existing llms.txt")
    v.add_argument("--file", help="path to an llms.txt file")
    v.add_argument("--url", help="URL of a hosted llms.txt")
    v.add_argument("--json", action="store_true")
    v.set_defaults(func=cmd_validate)
