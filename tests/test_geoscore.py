import pytest

from butter.geoscore import geo_score


class _FakeResp:
    def __init__(self, data, status=200, headers=None):
        self._data = data
        self.status = status
        self.headers = headers or {"Content-Type": "text/plain"}

    def read(self, n: int = -1):
        # Mirror http.client.HTTPResponse.read: optional byte cap.
        return self._data if n is None or n < 0 else self._data[:n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


PAGES = [
    {
        "url": "https://example.com/",
        "status": 200,
        "title": "Example Home",
        "meta_description": "Example site description",
        "canonical": "https://example.com/",
        "internal_links": ["https://example.com/a", "https://example.com/b"],
    },
    {
        "url": "https://example.com/a",
        "status": 200,
        "title": "Example A",
        "meta_description": "About A",
        "canonical": "https://example.com/a",
        "internal_links": ["https://example.com/"],
    },
]


def test_geoscore_crawl_access_blocks_gptbot(monkeypatch):
    monkeypatch.setattr("butter.crawl.crawl", lambda *a, **k: PAGES)
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=5: _FakeResp(b"User-agent: GPTBot\nDisallow: /\n"),
    )

    result = geo_score("example.com")
    # 24 of 25 crawlers allowed -> 0.96
    assert result["components"]["crawl_access"] == pytest.approx(24 / 25)


def test_geoscore_crawl_access_block_all(monkeypatch):
    monkeypatch.setattr("butter.crawl.crawl", lambda *a, **k: PAGES)
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=5: _FakeResp(b"User-agent: *\nDisallow: /\n"),
    )

    result = geo_score("example.com")
    assert result["components"]["crawl_access"] == pytest.approx(0.0)


def test_geoscore_crawl_access_open_robots(monkeypatch):
    monkeypatch.setattr("butter.crawl.crawl", lambda *a, **k: PAGES)
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=5: _FakeResp(b"User-agent: *\nDisallow: /admin\n"),
    )

    result = geo_score("example.com")
    assert result["components"]["crawl_access"] == pytest.approx(1.0)


def test_geoscore_components_and_total(monkeypatch):
    monkeypatch.setattr("butter.crawl.crawl", lambda *a, **k: PAGES)
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=5: _FakeResp(b"User-agent: *\nDisallow: /admin\n"),
    )

    result = geo_score("example.com")
    c = result["components"]
    assert set(c) == {"crawl_access", "authority", "query_fit", "indexability", "link_value"}
    for value in c.values():
        assert 0.0 <= value <= 1.0
    assert 0.0 <= result["total"] <= 100.0
    assert result["n_components"] == 5
    # components are printed (present in the returned object), never only the total
    assert all(k in result["components"] for k in ("authority", "query_fit", "link_value"))
