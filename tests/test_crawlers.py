import argparse
import json
import urllib.request
from urllib.error import HTTPError

from butter.crawlers import (
    crawler_access,
    parse_groups,
    resolve_status,
    summarize,
    token_statuses,
)


class _FakeResp:
    def __init__(self, data: bytes, status: int = 200):
        self._data = data
        self.status = status
        self.code = status

    def read(self, n: int = -1) -> bytes:
        # Mirror http.client.HTTPResponse.read: optional byte cap.
        return self._data if n is None or n < 0 else self._data[:n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _set_robots(monkeypatch, text: str):
    monkeypatch.setattr(
        urllib.request, "urlopen",
        lambda req, timeout=10: _FakeResp(text.encode("utf-8")),
    )


def test_parse_groups_handles_multi_user_agent():
    groups = parse_groups(
        "User-agent: GPTBot\n"
        "User-agent: ChatGPT-User\n"
        "Disallow: /private\n"
        "\n"
        "User-agent: *\n"
        "Allow: /\n"
    )
    assert len(groups) == 2
    assert groups[0][0] == ["gptbot", "chatgpt-user"]
    assert groups[0][1] == [{"type": "disallow", "path": "/private"}]


def test_gptbot_blocked_oaisearchbot_allowed(monkeypatch):
    _set_robots(
        monkeypatch,
        "User-agent: GPTBot\n"
        "Disallow: /\n"
        "\n"
        "User-agent: OAI-SearchBot\n"
        "Allow: /\n",
    )
    rows = crawler_access("example.com")
    assert len(rows) == 25
    by_ua = {r["ua"]: r for r in rows}
    assert by_ua["GPTBot"]["status"] == "blocked"
    assert by_ua["OAI-SearchBot"]["status"] == "allowed"
    assert by_ua["Bingbot"]["status"] == "unspecified"


def test_disallow_all_blocks_every_crawler(monkeypatch):
    _set_robots(monkeypatch, "User-agent: *\nDisallow: /\n")
    rows = crawler_access("example.com")
    assert len(rows) == 25
    assert all(r["status"] == "blocked" for r in rows)


def test_specific_group_overrides_wildcard(monkeypatch):
    _set_robots(
        monkeypatch,
        "User-agent: *\n"
        "Disallow: /\n"
        "\n"
        "User-agent: GPTBot\n"
        "Allow: /\n",
    )
    by_ua = {r["ua"]: r for r in crawler_access("example.com")}
    assert by_ua["GPTBot"]["status"] == "allowed"
    assert by_ua["ClaudeBot"]["status"] == "blocked"


def test_http_404_marks_everything_unspecified(monkeypatch):
    def fake(req, timeout=10):
        raise HTTPError("https://example.com/robots.txt", 404, "Not Found", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    rows = crawler_access("example.com")
    assert all(r["status"] == "unspecified" for r in rows)


def test_summarize_groups_by_purpose():
    rows = [
        {"group": "search", "status": "allowed"},
        {"group": "search", "status": "blocked"},
        {"group": "training", "status": "unspecified"},
    ]
    s = summarize(rows)
    assert s["search"] == {"allowed": 1, "blocked": 1, "unspecified": 0}
    assert s["training"] == {"allowed": 0, "blocked": 0, "unspecified": 1}


def test_token_statuses_maps_every_crawler():
    statuses = token_statuses("User-agent: *\nDisallow: /\n")
    assert len(statuses) == 25
    assert statuses["GPTBot"] == "blocked"


def test_cli_report_json(monkeypatch, capsys):
    _set_robots(monkeypatch, "User-agent: *\nDisallow: /\n")
    from butter.crawlers import register

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    register(sub)
    args = parser.parse_args(["crawlers", "report", "--domain", "example.com", "--json"])
    assert args.func(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["domain"] == "example.com"
    assert out["source"] == "robots.txt"
    assert len(out["crawlers"]) == 25
