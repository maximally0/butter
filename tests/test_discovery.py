"""Tests for butter.discovery — mine + dedupe + cluster + intent + value."""
import json

from butter import discovery


class _FakeResp:
    def __init__(self, data):
        self._data = data

    def read(self, n: int = -1):
        return self._data if n is None or n < 0 else self._data[:n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _reddit_payload(titles):
    return {
        "data": {"children": [
            {"data": {"title": t, "permalink": f"/r/x/comments/{i}/",
                      "subreddit": "x", "id": str(i)}}
            for i, t in enumerate(titles)
        ]}
    }


def _patch_reddit(monkeypatch, payload):
    def fake_urlopen(req, timeout=None):
        return _FakeResp(json.dumps(payload).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)


def test_discover_dedupes_and_tags_intent(monkeypatch):
    _patch_reddit(monkeypatch, _reddit_payload([
        "best CRM for startups",
        "best CRM for startups??",   # near-duplicate (punctuation only)
        "How do I choose a CRM for a startup?",
    ]))

    result = discovery.discover("crm", sources="reddit", limit=25)
    assert result["n"] == 2
    texts = [q["text"].lower() for q in result["queries"]]
    assert len(texts) == len(set(texts))  # deduped
    intents = {q["intent"] for q in result["queries"]}
    assert "informational" in intents


def test_discover_queries_carry_provenance_and_value(monkeypatch):
    _patch_reddit(monkeypatch, _reddit_payload([
        "How do I choose a CRM for a startup?",
    ]))

    result = discovery.discover("crm", sources="reddit", limit=25)
    q = result["queries"][0]
    assert q["provenance"] == "reddit-search-json"
    assert q["source"] == "reddit"
    assert 0.0 <= q["value"] <= 1.0
    assert q["cluster"]  # non-empty cluster label


def test_discover_gsc_blocked_without_credentials():
    result = discovery.discover("crm", sources="gsc", limit=25)
    assert result["n"] == 0
    assert "gsc" in result["blocked_sources"]
