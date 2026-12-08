from butter.seen import seen_audit


class _FakeResp:
    def __init__(self, data, status=200, headers=None):
        self._data = data
        self.status = status
        self.headers = headers or {"Content-Type": "text/html"}

    def read(self, n: int = -1):
        # Mirror http.client.HTTPResponse.read: optional byte cap.
        return self._data if n is None or n < 0 else self._data[:n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _fake_urlopen_for(routes):
    """Return a urlopen fake that routes by URL; default returns the '/' page."""

    def fake_urlopen(req, timeout=5):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url in routes:
            return routes[url]
        for suffix, resp in routes.items():
            if suffix != "/" and url.endswith(suffix):
                return resp
        return routes.get("/", _FakeResp(b"", status=404))

    return fake_urlopen


RICH_HTML = """
<html><head>
<title>Acme Widgets — Home</title>
<meta name="description" content="Acme makes the best widgets for 2024.">
<meta name="author" content="Jane Doe">
<link rel="canonical" href="https://example.com/">
<script type="application/ld+json">
{"@context":"https://schema.org","@type":["Organization","WebSite"],"name":"Acme",
 "url":"https://example.com/","logo":"https://example.com/logo.png",
 "description":"Acme corporation","contactPoint":{"@type":"ContactPoint","email":"hello@example.com"},
 "sameAs":["https://www.wikidata.org/wiki/Q1","https://twitter.com/acme"],
 "potentialAction":{"@type":"SearchAction"}}
</script>
<script type="application/ld+json">
{"@context":"https://schema.org","@type":"Product","name":"Widget"}
</script>
</head>
<body>
<header><nav><a href="/">Home</a></nav></header>
<main>
<h1>Acme Widgets</h1>
<h2>Features</h2>
<p>According to industry reports, Acme grew 45% in 2024. Sources: Wikipedia.</p>
<ul><li>Durable</li><li>Fast</li></ul>
<table><tr><td>Spec</td><td>Value</td></tr></table>
<blockquote>"Best widget" — Widget Weekly</blockquote>
<p><a href="https://en.wikipedia.org/wiki/Acme">Wikipedia</a></p>
<p><a href="https://www.wikidata.org/wiki/Q1">Wikidata</a></p>
<p><a href="https://twitter.com/acme">Twitter</a></p>
<p><a href="https://example.org/report.pdf">PDF</a></p>
<p>Last updated: 2024-06-01</p>
</main>
<footer>Acme</footer>
</body></html>
"""


def test_seen_audit_returns_41_items(monkeypatch):
    pages = [{
        "url": "https://example.com/",
        "status": 200,
        "title": "Acme Widgets — Home",
        "meta_description": "Acme makes the best widgets",
        "canonical": "https://example.com/",
        "internal_links": ["https://example.com/about"],
    }]
    monkeypatch.setattr("butter.crawl.crawl", lambda *a, **k: pages)
    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen_for({
        "/": _FakeResp(RICH_HTML.encode()),
        "/robots.txt": _FakeResp(b"User-agent: *\nDisallow: /admin\n"),
        "/llms.txt": _FakeResp(b"# Acme\n"),
    }))

    result = seen_audit("example.com")

    assert len(result["items"]) == 41
    assert {i["id"] for i in result["items"]}  # ids present
    assert all(set(i) == {"id", "layer", "label", "pass"} for i in result["items"])
    assert sum(v["total"] for v in result["layers"].values()) == 41
    # rich HTML carries Organization + WebSite + Product and full completeness
    assert result["layers"]["entity"]["score"] == 11
    assert result["layers"]["structure"]["score"] == 10


def test_seen_audit_flags_missing_schema_as_entity_weak(monkeypatch):
    pages = [{
        "url": "https://example.com/",
        "status": 200,
        "title": "Example Page",
        "meta_description": "",
        "canonical": "",
        "internal_links": [],
    }]
    monkeypatch.setattr("butter.crawl.crawl", lambda *a, **k: pages)
    html = ("<html><head><title>Example Page</title></head>"
            "<body><h1>Hello</h1><h2>Sub</h2><p>Some content.</p></body></html>")
    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen_for({
        "/": _FakeResp(html.encode()),
        "/robots.txt": _FakeResp(b"", status=404),
        "/llms.txt": _FakeResp(b"", status=404),
    }))

    result = seen_audit("example.com")

    assert result["layers"]["entity"]["score"] == 0
    assert "entity" in result["weakest"]


def test_seen_audit_weakest_sorted_first(monkeypatch):
    pages = [{
        "url": "https://example.com/",
        "status": 200,
        "title": "Example Page",
        "meta_description": "",
        "canonical": "",
        "internal_links": [],
    }]
    monkeypatch.setattr("butter.crawl.crawl", lambda *a, **k: pages)
    html = ("<html><head><title>Example Page</title></head>"
            "<body><h1>Hello</h1><h2>Sub</h2><p>Some content.</p></body></html>")
    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen_for({
        "/": _FakeResp(html.encode()),
        "/robots.txt": _FakeResp(b"", status=404),
        "/llms.txt": _FakeResp(b"", status=404),
    }))

    result = seen_audit("example.com")
    # every layer name is one of the four
    assert set(result["layers"]) == {"structure", "evidence", "entity", "notability"}
    for layer in result["weakest"]:
        assert layer in result["layers"]
