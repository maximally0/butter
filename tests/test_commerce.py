from butter.commerce import (
    feed_diagnostics,
    find_gtins,
    find_skus,
    product_audit,
    product_schema,
    ucp_readiness,
)
from butter.entities import validate_jsonld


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


# --------------------------------------------------------------------------- #
# identifier detection
# --------------------------------------------------------------------------- #

def test_find_gtins_detects_gtin13_and_isbn():
    text = "GTIN 4006381333931 and ISBN 0-306-40615-2 and ISBN-13 9780306406157"
    gtins = find_gtins(text)
    assert "4006381333931" in gtins   # GTIN-13
    assert "0306406152" in gtins      # ISBN-10
    assert "9780306406157" in gtins   # ISBN-13 == GTIN-13


def test_find_gtins_rejects_invalid_checksum():
    # 13 digits but a wrong check digit (correct would be 8)
    assert find_gtins("1234567890123") == []


def test_find_skus_detects_labeled_and_generic():
    text = "SKU: ABC-12345 and MPN XK-9988 and PART NO. 42-ABC"
    skus = find_skus(text)
    assert "ABC-12345" in skus
    assert "XK-9988" in skus
    assert "42-ABC" in skus


def test_find_skus_ignores_plain_words():
    assert find_skus("Buy the US-CA edition today") == []


# --------------------------------------------------------------------------- #
# schema generation
# --------------------------------------------------------------------------- #

def test_product_schema_emits_valid_connected_jsonld():
    product = {
        "product_name": "Acme Widget",
        "skus": ["ABC-12345"],
        "gtins": ["4006381333931"],
        "canonical": "https://example.com/widget",
        "url": "https://example.com/widget",
        "merchant": "Acme",
        "offers": [{"price": "19.99", "priceCurrency": "USD",
                    "availability": "InStock"}],
        "rating": {"ratingValue": 4.5, "reviewCount": 10},
        "reviews": [{"author": "Jane", "reviewBody": "Great.", "reviewRating": 5}],
    }
    g = product_schema(product)
    assert g["@context"] == "https://schema.org"
    types = {n["@type"] for n in g["@graph"]}
    assert "Product" in types
    assert "Offer" in types
    assert "AggregateRating" in types
    assert "Review" in types
    assert validate_jsonld(g) == []


def test_product_schema_minimal_product():
    g = product_schema({"product_name": "Widget"})
    assert g["@context"] == "https://schema.org"
    assert any(n["@type"] == "Product" for n in g["@graph"])


# --------------------------------------------------------------------------- #
# feed diagnostics
# --------------------------------------------------------------------------- #

def test_feed_diagnostics_flags_missing_price():
    feed = [
        "id\tavailability\tgtin\tlink",
        "p1\tInStock\t4006381333931\thttps://example.com/p1",
    ]
    issues = feed_diagnostics(feed)
    assert any(i["field"] == "price" for i in issues)


def test_feed_diagnostics_flags_bad_url():
    feed = [
        "id\tprice\tavailability\tgtin\tlink",
        "p1\t19.99\tInStock\t4006381333931\tnot-a-url",
    ]
    issues = feed_diagnostics(feed)
    assert any(i["field"] == "link" for i in issues)


def test_feed_diagnostics_clean_feed():
    feed = [
        "id\tprice\tavailability\tgtin\tlink",
        "p1\t19.99\tInStock\t4006381333931\thttps://example.com/p1",
    ]
    assert feed_diagnostics(feed) == []


# --------------------------------------------------------------------------- #
# UCP readiness
# --------------------------------------------------------------------------- #

def test_ucp_readiness_lower_when_schema_absent():
    full = {
        "has_product_schema": True,
        "gtins": ["4006381333931"],
        "canonical": "https://example.com/p1",
        "merchant": "Acme",
        "product_name": "Widget",
        "offers": [{"price": "19.99", "availability": "InStock"}],
    }
    bare = {"has_product_schema": False, "gtins": [], "canonical": "",
            "merchant": "", "product_name": "", "offers": []}
    assert ucp_readiness(full)["score"] == 5
    assert ucp_readiness(bare)["score"] < ucp_readiness(full)["score"]


# --------------------------------------------------------------------------- #
# entity resolution via crawl + fetch (monkeypatched)
# --------------------------------------------------------------------------- #

PRODUCT_HTML = """<html><head>
<title>Acme Widget</title>
<meta property="og:site_name" content="Acme">
<link rel="canonical" href="https://example.com/p/1">
<script type="application/ld+json">
{"@context":"https://schema.org","@graph":[{"@type":"Product",
 "@id":"https://example.com/p/1#product","name":"Acme Widget",
 "sku":"ABC-12345","gtin13":"4006381333931",
 "offers":{"@type":"Offer","price":"19.99","priceCurrency":"USD",
 "availability":"https://schema.org/InStock"}}]}
</script>
</head><body><h1>Acme Widget</h1><p>Acme Widget is durable.</p></body></html>
"""


def test_product_audit_extracts_product_signals(monkeypatch):
    pages = [{"url": "https://example.com/p/1", "status": 200,
              "title": "Acme Widget", "meta_description": "",
              "canonical": "https://example.com/p/1", "internal_links": []}]
    monkeypatch.setattr("butter.crawl.crawl", lambda *a, **k: pages)
    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen({
        "https://example.com/p/1": _FakeResp(PRODUCT_HTML.encode()),
    }))

    entity = product_audit("example.com")

    assert entity["has_product_schema"] is True
    assert entity["product_name"] == "Acme Widget"
    assert "ABC-12345" in entity["skus"]
    assert "4006381333931" in entity["gtins"]
    assert len(entity["offers"]) == 1
    assert entity["offers"][0]["price"] == "19.99"
    assert "jsonld:Product" in entity["detected_from"]
