from butter import crawl as crawl_module
from butter.crawl import (crawl, parse_html, parse_robots, path_allowed,
                          rules_for_agent)


class _FakeResp:
    def __init__(self, data, status=200, headers=None):
        self._data = data
        self.status = status
        self.headers = headers or {"Content-Type": "text/html"}

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_parse_html_extracts_title_canonical_links():
    html = (
        "<html><head><title>My Page</title>"
        "<meta name='description' content='A page'>"
        "<link rel='canonical' href='https://example.com/real'>"
        "</head><body><a href='/a'>A</a><a href='#top'>Top</a></body></html>"
    )
    p = parse_html(html, "https://example.com/base")
    assert p["title"] == "My Page"
    assert p["meta_description"] == "A page"
    assert p["canonical"] == "https://example.com/real"
    assert "https://example.com/a" in p["internal_links"]
    assert not any(l.startswith("#") for l in p["internal_links"])


def test_parse_robots():
    p = parse_robots(
        "User-agent: *\n"
        "Disallow: /admin\n"
        "Allow: /admin/public\n"
        "Sitemap: https://example.com/sitemap.xml\n"
    )
    assert any(r["path"] == "/admin" and r["type"] == "disallow"
               for r in p["rules"])
    assert p["sitemaps"] == ["https://example.com/sitemap.xml"]


def test_path_allowed_longest_match_wins():
    rules = parse_robots(
        "User-agent: *\nDisallow: /admin\nAllow: /admin/public\n")["rules"]
    assert path_allowed("/", rules) is True
    assert path_allowed("/admin", rules) is False
    assert path_allowed("/admin/public", rules) is True


def test_crawl_extracts_and_follows_same_domain(monkeypatch):
    home = (
        b"<html><head><title>Home</title>"
        b"<meta name='description' content='home desc'>"
        b"<link rel='canonical' href='https://example.com/'>"
        b"</head><body><a href='/about'>About</a>"
        b"<a href='https://other.com/x'>Ext</a></body></html>"
    )
    about = b"<html><head><title>About</title></head><body></body></html>"

    def fake_urlopen(req, timeout=10):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url == "https://example.com/":
            return _FakeResp(home)
        if url == "https://example.com/about":
            return _FakeResp(about)
        raise RuntimeError("unexpected url " + url)

    monkeypatch.setattr("butter.crawl.urlopen", fake_urlopen)
    pages = crawl("example.com", "https://example.com/", max_pages=10,
                  delay=0, respect_robots=False)
    by_url = {p["url"]: p for p in pages}
    assert by_url["https://example.com/"]["title"] == "Home"
    assert by_url["https://example.com/"]["meta_description"] == "home desc"
    assert by_url["https://example.com/"]["canonical"] == "https://example.com/"
    assert "https://example.com/about" in by_url  # internal link followed
    assert not any("other.com" in p["url"] for p in pages)  # external ignored


def test_crawl_handles_non_200(monkeypatch):
    monkeypatch.setattr(
        "butter.crawl.urlopen",
        lambda req, timeout=10: _FakeResp(b"not found", status=404),
    )
    pages = crawl("example.com", "https://example.com/missing", max_pages=5,
                  delay=0, respect_robots=False)
    assert pages[0]["status"] == 404
    assert pages[0]["title"] == ""


def test_crawl_file_url(tmp_path):
    f = tmp_path / "page.html"
    f.write_text(
        "<html><head><title>Local</title>"
        "<link rel='canonical' href='https://example.com/x'>"
        "</head><body></body></html>"
    )
    pages = crawl("example.com", f.as_uri(), max_pages=1, delay=0,
                  respect_robots=False)
    assert pages and pages[0]["title"] == "Local"
    assert pages[0]["canonical"] == "https://example.com/x"


def _stub_crawl(monkeypatch, robots: str):
    """Run crawl() with only the network stubbed; its own decision logic is real."""
    monkeypatch.setattr(
        crawl_module, "_robots_rules_for",
        lambda domain, start_url, timeout: parse_robots(robots)["rules"],
    )
    fetched = []

    def fake_fetch(url, timeout=5):
        fetched.append(url)
        return 200, b"<html><title>t</title></html>", "text/html"

    monkeypatch.setattr(crawl_module, "fetch_page", fake_fetch)
    return fetched


def test_rules_for_agent_uses_own_group_then_wildcard():
    rules = parse_robots(
        "User-agent: GPTBot\n"
        "Disallow: /private\n"
        "\n"
        "User-agent: *\n"
        "Disallow: /admin\n"
    )["rules"]
    assert rules_for_agent(rules, "butteraeo") == [{"agent": "*", "type": "disallow", "path": "/admin"}]
    assert rules_for_agent(rules, "GPTBot") == [{"agent": "gptbot", "type": "disallow", "path": "/private"}]
    assert rules_for_agent([], "butteraeo") == []


def test_crawl_ignores_other_agents_robots_rules(monkeypatch):
    """A robots.txt that disallows ChatGPT-User must not stop Butter's own crawl."""
    robots = (
        "User-agent: ChatGPT-User\n"
        "Disallow: /\n"
        "\n"
        "User-agent: *\n"
        "Allow: /\n"
    )
    fetched = _stub_crawl(monkeypatch, robots)
    pages = crawl("example.com", "https://example.com/", max_pages=1)
    assert [p["url"] for p in pages] == ["https://example.com/"]
    assert fetched == ["https://example.com/"]


def test_crawl_still_respects_its_own_robots_group(monkeypatch):
    robots = (
        "User-agent: ChatGPT-User\n"
        "Allow: /\n"
        "\n"
        "User-agent: ButterAEO\n"
        "Disallow: /\n"
    )
    fetched = _stub_crawl(monkeypatch, robots)
    assert crawl("example.com", "https://example.com/", max_pages=1) == []
    assert fetched == []
