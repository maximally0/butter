"""Tests for butter.llmstxt — llms.txt v2 generator + validator."""
from argparse import Namespace

from butter import llmstxt as llmstxt_mod
from butter.llmstxt import generate_llms_full, generate_llmstxt, validate_llmstxt


def _page(url, title="", desc=""):
    return {
        "url": url,
        "status": 200,
        "title": title,
        "meta_description": desc,
        "canonical": "",
        "internal_links": [],
    }


class _FakeResp:
    def __init__(self, data):
        self._data = data

    def read(self, n: int = -1):
        data = self._data.encode() if isinstance(self._data, str) else self._data
        return data if n is None or n < 0 else data[:n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_generate_contains_rel_links_and_page_urls():
    pages = [
        _page("https://acme.com/", "Acme Home"),
        _page("https://acme.com/about", "About Acme"),
        _page("https://acme.com/pricing", "Pricing"),
    ]
    txt = generate_llmstxt("acme.com", pages)
    assert "<rel>alternate</rel>" in txt
    assert "<rel>describedby</rel>" in txt
    assert "https://acme.com/llms.txt" in txt
    assert "https://acme.com/llms-full.txt" in txt
    for p in pages:
        assert p["url"] in txt
    assert "## /about" in txt


def test_validate_flags_dangling_relative_url():
    bad = "# acme\n\n## /\n- [About](/about)\n"
    result = validate_llmstxt(bad)
    assert result["ok"] is False
    assert any("relative" in i.lower() for i in result["issues"])


def test_validate_passes_well_formed():
    good = (
        "# acme.com\n\n"
        "<rel>alternate</rel> <url>https://acme.com/llms.txt</url>\n"
        "<rel>describedby</rel> <url>https://acme.com/llms-full.txt</url>\n\n"
        "## /\n\n"
        "- [Home](https://acme.com/)\n\n"
        "## /about\n\n"
        "- [About](https://acme.com/about)\n"
    )
    result = validate_llmstxt(good)
    assert result["ok"] is True, result["issues"]


def test_generated_llmstxt_validates():
    pages = [_page("https://acme.com/", "Acme"), _page("https://acme.com/a", "A")]
    assert validate_llmstxt(generate_llmstxt("acme.com", pages))["ok"] is True


def test_validate_rejects_empty():
    assert validate_llmstxt("")["ok"] is False
    assert validate_llmstxt("   \n")["ok"] is False


def test_generate_llms_full_concatenates_summaries():
    pages = [_page("https://acme.com/", "Acme", "the acme site")]
    full = generate_llms_full("acme.com", pages)
    assert "Acme" in full
    assert "the acme site" in full
    assert "https://acme.com/" in full


def test_generate_skips_non_200_pages():
    pages = [
        _page("https://acme.com/", "Acme"),
        {"url": "https://acme.com/404", "status": 404, "title": "nope",
         "meta_description": "", "canonical": "", "internal_links": []},
    ]
    txt = generate_llmstxt("acme.com", pages)
    assert "https://acme.com/404" not in txt


def test_cmd_generate_crawls_and_prints(monkeypatch, capsys):
    pages = [_page("https://acme.com/", "Acme")]
    monkeypatch.setattr("butter.crawl.crawl",
                        lambda domain, start_url, **kw: pages)
    args = Namespace(domain="acme.com", max_pages=25, json=False)
    assert llmstxt_mod.cmd_generate(args) == 0
    out = capsys.readouterr().out
    assert "<rel>alternate</rel>" in out
    assert "https://acme.com/" in out


def test_cmd_validate_url(monkeypatch, capsys):
    def fake_urlopen(url, timeout=10):
        return _FakeResp("# acme\n\n## /\n- [Home](https://acme.com/)\n")

    monkeypatch.setattr("butter.llmstxt.urlopen", fake_urlopen)
    args = Namespace(file=None, url="https://acme.com/llms.txt", json=False)
    assert llmstxt_mod.cmd_validate(args) == 0
    assert "ok" in capsys.readouterr().out


def test_cmd_validate_file_invalid(tmp_path, capsys):
    f = tmp_path / "llms.txt"
    f.write_text("# acme\n\n## /\n- [Home](/relative)\n", encoding="utf-8")
    args = Namespace(file=str(f), url=None, json=False)
    assert llmstxt_mod.cmd_validate(args) == 1
    assert "relative" in capsys.readouterr().out
