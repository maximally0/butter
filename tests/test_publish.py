from butter.publish import publish_check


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


def _fake_urlopen(routes):
    def fake(req, timeout=5):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url in routes:
            return routes[url]
        return _FakeResp(b"", status=404)

    return fake


WELL_FORMED_HTML = """<html><head>
<title>Acme Widget Review — The Best Widget for Pros</title>
<meta name="description" content="Acme Widget is a durable, fast widget for professionals.">
<meta name="robots" content="index, follow">
<meta property="og:title" content="Acme Widget Review">
<meta property="og:description" content="Acme Widget reviewed.">
<meta name="twitter:card" content="summary">
<link rel="canonical" href="https://example.com/widget">
<script type="application/ld+json">
{"@context":"https://schema.org","@graph":[{"@type":"Product",
 "@id":"https://example.com/widget#product","name":"Acme Widget"}]}
</script>
</head>
<body>
<h1>Acme Widget Review</h1>
<h2>Verdict</h2>
<p>Acme Widget is a durable, fast widget for professionals. It ships in 2 days.</p>
</body></html>
"""

SCHEMA_LESS_HTML = WELL_FORMED_HTML.replace(
    '<script type="application/ld+json">\n'
    '{"@context":"https://schema.org","@graph":[{"@type":"Product",\n'
    ' "@id":"https://example.com/widget#product","name":"Acme Widget"}]}\n'
    "</script>\n", ""
)


def _page(html):
    return [{"url": "https://example.com/", "status": 200,
             "title": "Acme Widget Review", "meta_description": "",
             "canonical": "https://example.com/widget", "internal_links": [],
             "html": html}]


def _routes():
    return _fake_urlopen({
        "https://example.com/robots.txt":
            _FakeResp(b"User-agent: *\nSitemap: https://example.com/sitemap.xml\n"),
        "https://example.com/llms.txt": _FakeResp(b"# Acme\n"),
        "https://example.com/widget":
            _FakeResp(b"<html><head><title>x</title></head><body>ok</body></html>"),
        "https://api.indexnow.org/indexnow": _FakeResp(b"", status=200),
    })


def test_publish_check_returns_18_items(monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", _routes())
    result = publish_check("example.com", _page(WELL_FORMED_HTML),
                           indexnow_key="abc123")

    assert len(result["items"]) == 18
    assert set(result["phases"]) == {"pre", "technical", "post"}
    assert sum(v["total"] for v in result["phases"].values()) == 18
    assert all(set(i) == {"id", "phase", "label", "pass"} for i in result["items"])


def test_publish_check_scores_well_formed_page_high(monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", _routes())
    result = publish_check("example.com", _page(WELL_FORMED_HTML),
                           indexnow_key="abc123")

    assert result["phases"]["technical"]["score"] == result["phases"]["technical"]["total"]
    assert result["phases"]["pre"]["score"] == result["phases"]["pre"]["total"]
    assert result["total"]["score"] == 18


def test_publish_check_schema_less_page_scores_lower(monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", _routes())
    well = publish_check("example.com", _page(WELL_FORMED_HTML), indexnow_key="abc123")
    bare = publish_check("example.com", _page(SCHEMA_LESS_HTML), indexnow_key="abc123")

    assert bare["phases"]["technical"]["score"] < well["phases"]["technical"]["score"]
    assert bare["total"]["score"] < well["total"]["score"]
