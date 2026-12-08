"""Tests for butter.community — Reddit query mining (fixture-tested, no live calls)."""
import json
from argparse import Namespace

from butter import community
from butter.community import mine_queries


class _FakeResp:
    def __init__(self, data, status=200):
        self._data = data
        self.status = status

    def read(self, n: int = -1):
        # Mirror http.client.HTTPResponse.read: optional byte cap.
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


def _fake_urlopen_for(payload, captured=None):
    def fake_urlopen(req, timeout=None):
        if captured is not None:
            captured["url"] = req.full_url
            captured["headers"] = {k.lower(): v for k, v in req.headers.items()}
        return _FakeResp(json.dumps(payload).encode())

    return fake_urlopen


def test_mine_queries_extracts_question_titles_and_tags_intent(monkeypatch):
    captured = {}
    payload = _reddit_payload([
        "How do I choose a CRM for a startup?",
        "Best project management tool in 2024",
        "Just launched our SaaS",
        "What is the best CRM?",
    ])
    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen_for(payload, captured))

    rows = mine_queries("crm", source="reddit", limit=25)

    texts = [r["text"] for r in rows]
    assert "How do I choose a CRM for a startup?" in texts
    assert "Best project management tool in 2024" in texts
    assert "What is the best CRM?" in texts
    assert "Just launched our SaaS" not in texts

    by_text = {r["text"]: r for r in rows}
    assert by_text["How do I choose a CRM for a startup?"]["intent"] == "informational"
    assert by_text["Best project management tool in 2024"]["intent"] == "commercial"
    assert by_text["What is the best CRM?"]["intent"] == "informational"

    # browser UA sent, reddit search JSON endpoint hit
    assert "search.json" in captured["url"]
    assert "Mozilla" in captured["headers"]["user-agent"]


def test_non_question_titles_filtered(monkeypatch):
    payload = _reddit_payload(["Just launched our SaaS", "My take on the industry"])
    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen_for(payload))
    assert mine_queries("topic", source="reddit") == []


def test_provenance_set(monkeypatch):
    payload = _reddit_payload(["Why is retention dropping?"])
    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen_for(payload))

    rows = mine_queries("retention", source="reddit")
    assert len(rows) == 1
    assert rows[0]["provenance"] == "reddit-search-json"
    assert rows[0]["source"] == "reddit"
    assert rows[0]["url"].startswith("https://www.reddit.com")
    assert rows[0]["intent"] == "informational"


def test_duplicates_deduplicated(monkeypatch):
    payload = _reddit_payload(["What is the best CRM?", "What is the best CRM?"])
    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen_for(payload))
    assert len(mine_queries("crm", source="reddit")) == 1


def test_limit_caps_results(monkeypatch):
    payload = _reddit_payload([
        "How to grow a newsletter?", "What is cold email?", "Why churn happens?",
        "Best CRM for startups", "How to price a SaaS?",
    ])
    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen_for(payload))
    assert len(mine_queries("x", source="reddit", limit=2)) == 2


def test_quora_labelled_not_implemented():
    rows = mine_queries("topic", source="quora")
    assert len(rows) == 1
    assert rows[0]["provenance"] == "not-implemented"
    assert rows[0]["text"] == ""


def test_network_failure_returns_empty(monkeypatch):
    def boom(req, timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    assert mine_queries("topic", source="reddit") == []


def test_cli_mine_json(monkeypatch, capsys):
    payload = _reddit_payload(["How to reduce churn?"])
    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen_for(payload))

    args = Namespace(topic="churn", source="reddit", limit=25, json=True)
    assert community.cmd_mine(args) == 0
    data = json.loads(capsys.readouterr().out)
    assert data[0]["text"] == "How to reduce churn?"
    assert data[0]["provenance"] == "reddit-search-json"
