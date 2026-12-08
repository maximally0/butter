"""Community query mining — real buyer questions.

Pull real buyer questions from Reddit / Quora / forums to build the query corpus
from actual demand (not templates). Reuse butter.research.classify_intent for intent
tagging. Best-effort fetches (public JSON endpoints where available); label results
with provenance. stdlib-only.

Reddit: GET https://www.reddit.com/search.json?q=<topic>&limit=... with a browser
User-Agent. Titles are treated as candidate queries, filtered to question-like
titles (end with '?' or start with how/what/why/best), deduplicated, and tagged
with intent and provenance='reddit-search-json'.

Quora / forums have no stable public JSON endpoint, so those sources return a
labelled provenance='not-implemented' entry rather than fabricated queries.

CLI: butter community mine --topic x [--source reddit] [--limit n] [--json]
"""
from __future__ import annotations

import json
import re
import urllib.request
from urllib.parse import quote

from .crawl import read_capped
from .research import classify_intent

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
REDDIT_SEARCH_URL = "https://www.reddit.com/search.json"

_QUESTION_PREFIX_RE = re.compile(r"^(?:how|what|why|best)\b")


def _is_question_like(title: str) -> bool:
    t = (title or "").strip()
    if not t:
        return False
    if t.endswith("?"):
        return True
    return _QUESTION_PREFIX_RE.match(t.lower()) is not None


def _fetch_json(url: str, timeout: int = 10) -> dict:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": BROWSER_UA, "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(read_capped(resp).decode("utf-8", "replace"))


def _mine_reddit(topic: str, limit: int) -> list[dict]:
    url = f"{REDDIT_SEARCH_URL}?q={quote(topic)}&limit={max(1, int(limit))}&sort=relevance"
    try:
        payload = _fetch_json(url)
    except Exception:
        return []  # honest: a failed fetch yields no queries

    children = (payload.get("data") or {}).get("children") or []
    seen: set[str] = set()
    out: list[dict] = []
    for child in children:
        data = child.get("data") or {}
        title = (data.get("title") or "").strip()
        if not title or not _is_question_like(title):
            continue
        key = title.lower()
        if key in seen:
            continue
        seen.add(key)
        permalink = data.get("permalink") or ""
        out.append({
            "text": title,
            "intent": classify_intent(title),
            "source": "reddit",
            "url": ("https://www.reddit.com" + permalink) if permalink else "",
            "provenance": "reddit-search-json",
        })
        if len(out) >= int(limit):
            break
    return out


def mine_queries(topic: str, source: str = "reddit", limit: int = 25) -> list[dict]:
    """Mine question-like queries for a topic from a community source.

    Returns a list of ``{text, intent, source, url, provenance}`` dicts. Reddit is
    mined live from its public search JSON; any other source is honestly labelled
    provenance='not-implemented' (no fabricated queries).
    """
    if source == "reddit":
        return _mine_reddit(topic, limit)
    return [{
        "text": "",
        "intent": "",
        "source": source,
        "url": "",
        "provenance": "not-implemented",
    }]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def cmd_mine(args) -> int:
    topic = getattr(args, "topic", "")
    source = getattr(args, "source", "reddit")
    limit = getattr(args, "limit", 25)
    rows = mine_queries(topic, source=source, limit=limit)

    if getattr(args, "json", False):
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return 0

    if not rows:
        print(f"no question-like titles found for '{topic}' on {source}")
        return 0
    for r in rows:
        if r.get("provenance") == "not-implemented":
            print(f"source '{source}' not implemented")
            continue
        print(f"[{r['intent']}] {r['text']}  ({r['provenance']})")
    return 0


def register(sub) -> None:
    p = sub.add_parser("community", help="mine buyer questions from communities")
    sp = p.add_subparsers(dest="community_cmd", metavar="COMMAND")

    m = sp.add_parser("mine", help="mine question-like queries for a topic")
    m.add_argument("--topic", required=True, help="topic to search, e.g. 'crm for startups'")
    m.add_argument("--source", default="reddit", choices=["reddit", "quora", "forums"],
                   help="community source (default reddit)")
    m.add_argument("--limit", type=int, default=25, help="max queries (default 25)")
    m.add_argument("--json", action="store_true", help="emit JSON")
    m.set_defaults(func=cmd_mine)
