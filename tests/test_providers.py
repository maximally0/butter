"""Provider adapter tests: request construction + fixture parsing, no live calls."""
import base64
import io
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from butter.models import BrandProject
from butter.providers import build_providers, provider_registry
from butter.providers.brightdata import BrightDataProvider
from butter.providers.dataforseo import DataForSEOProvider
from butter.providers.gemini import GeminiProvider
from butter.providers.groq import GroqProvider
from butter.providers.ollama import OllamaProvider
from butter.providers.openrouter import OpenRouterProvider
from butter.providers.searchapi import SearchApiProvider


class _FakeResponse:
    def __init__(self, data: bytes):
        self._data = data

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _install(monkeypatch, handler):
    """Monkeypatch urlopen. `handler(req, timeout)` returns a response or raises."""
    captured = []

    def fake(req, timeout=None):
        captured.append(req)
        result = handler(req, timeout)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return captured


def _header(req, name):
    for k, v in req.headers.items():
        if k.lower() == name.lower():
            return v
    return None


def _http_error(req, code=500, body=b'{"error": "boom"}'):
    return urllib.error.HTTPError(req.full_url, code, "error", {}, io.BytesIO(body))


# --- registry ---------------------------------------------------------------

def test_provider_registry_returns_all_types():
    reg = provider_registry()
    by_type = {r["type"]: r for r in reg}
    expected = {"mock", "openai_compat", "openai", "anthropic", "perplexity",
                "gemini", "openrouter", "groq", "ollama",
                "dataforseo", "searchapi", "brightdata"}
    assert expected <= set(by_type)
    for r in reg:
        assert set(r) >= {"type", "name", "key_env", "category", "requires_key",
                          "approx_cost_per_request"}
    assert by_type["gemini"]["key_env"] == "GEMINI_API_KEY"
    assert by_type["gemini"]["category"] == "api"
    assert by_type["ollama"]["requires_key"] is False
    assert by_type["ollama"]["category"] == "local"
    for scraped in ("dataforseo", "searchapi", "brightdata"):
        assert by_type[scraped]["category"] == "scraped"


def test_build_providers_instantiates_new_types(monkeypatch):
    for var in ("GEMINI_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY",
                "SEARCHAPI_API_KEY", "BRIGHTDATA_API_KEY"):
        monkeypatch.setenv(var, "x")
    monkeypatch.setenv("DATAFORSEO_LOGIN", "u")
    monkeypatch.setenv("DATAFORSEO_PASSWORD", "p")
    project = BrandProject(id="acme", name="Acme", providers={
        "g": {"type": "gemini"},
        "or": {"type": "openrouter"},
        "gr": {"type": "groq"},
        "ol": {"type": "ollama"},
        "dfs": {"type": "dataforseo"},
        "sapi": {"type": "searchapi"},
        "bd": {"type": "brightdata", "dataset_id": "ds_1"},
    })
    built = build_providers(project)
    assert set(built) == {"g", "or", "gr", "ol", "dfs", "sapi", "bd"}
    assert isinstance(built["g"], GeminiProvider)
    assert isinstance(built["or"], OpenRouterProvider)
    assert isinstance(built["gr"], GroqProvider)
    assert isinstance(built["ol"], OllamaProvider)
    assert isinstance(built["dfs"], DataForSEOProvider)
    assert isinstance(built["sapi"], SearchApiProvider)
    assert isinstance(built["bd"], BrightDataProvider)


# --- availability -----------------------------------------------------------

def test_available_when_keys_missing(monkeypatch):
    for var in ("GEMINI_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY",
                "SEARCHAPI_API_KEY", "BRIGHTDATA_API_KEY",
                "DATAFORSEO_LOGIN", "DATAFORSEO_PASSWORD"):
        monkeypatch.delenv(var, raising=False)

    assert GeminiProvider().available() is False
    assert OpenRouterProvider().available() is False
    assert GroqProvider().available() is False
    assert OllamaProvider().available() is True   # keyless local
    assert DataForSEOProvider().available() is False
    assert SearchApiProvider().available() is False

    # brightdata also needs a dataset_id/zone
    assert BrightDataProvider().available() is False
    monkeypatch.setenv("BRIGHTDATA_API_KEY", "x")
    assert BrightDataProvider().available() is False
    assert BrightDataProvider(dataset_id="ds_1").available() is True


def test_query_without_key_returns_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    resp = GeminiProvider().query("q")
    assert resp.error == "missing env GEMINI_API_KEY"
    assert resp.text == ""
    assert resp.citations == []


# --- gemini -----------------------------------------------------------------

def test_gemini_query_builds_request_and_parses(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k123")
    body = json.dumps({
        "candidates": [{
            "content": {"parts": [{"text": "Hello "}, {"text": "world"}]},
            "groundingMetadata": {"citationSources": [
                {"uri": "https://a.com"}, {"uri": "https://a.com"}, {"uri": "https://b.com"}]},
        }],
    }).encode()
    captured = _install(monkeypatch, lambda req, t: _FakeResponse(body))

    resp = GeminiProvider().query("test prompt", system="be brief")
    assert resp.error is None
    assert resp.text == "Hello world"
    assert resp.citations == ["https://a.com", "https://b.com"]

    req = captured[0]
    assert req.full_url.startswith(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key=")
    assert req.full_url.endswith("key=k123")
    payload = json.loads(req.data.decode())
    assert payload["contents"][0]["parts"][0]["text"] == "test prompt"
    assert payload["systemInstruction"]["parts"][0]["text"] == "be brief"


def test_gemini_query_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    _install(monkeypatch, lambda req, t: _http_error(req, 429, b"rate limited"))
    resp = GeminiProvider().query("q")
    assert resp.error and "429" in resp.error
    assert resp.text == ""


# --- openrouter -------------------------------------------------------------

def test_openrouter_query_builds_request_and_parses(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "ork")
    body = json.dumps({"choices": [{"message": {"content": "answer"}}]}).encode()
    captured = _install(monkeypatch, lambda req, t: _FakeResponse(body))

    resp = OpenRouterProvider().query("q", system="sys")
    assert resp.text == "answer"
    req = captured[0]
    assert req.full_url == "https://openrouter.ai/api/v1/chat/completions"
    assert _header(req, "Authorization") == "Bearer ork"
    payload = json.loads(req.data.decode())
    assert payload["model"] == "openai/gpt-4o-mini"
    assert payload["messages"][0] == {"role": "system", "content": "sys"}


# --- groq -------------------------------------------------------------------

def test_groq_query_builds_request_and_parses(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gk")
    captured = _install(monkeypatch, lambda req, t: _FakeResponse(
        json.dumps({"choices": [{"message": {"content": "g"}}]}).encode()))

    resp = GroqProvider().query("q")
    assert resp.text == "g"
    req = captured[0]
    assert req.full_url == "https://api.groq.com/openai/v1/chat/completions"
    assert json.loads(req.data.decode())["model"] == "llama-3.3-70b-versatile"


# --- ollama -----------------------------------------------------------------

def test_ollama_query_no_key_no_auth(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    captured = _install(monkeypatch, lambda req, t: _FakeResponse(
        json.dumps({"choices": [{"message": {"content": "local"}}]}).encode()))

    resp = OllamaProvider().query("q")
    assert resp.text == "local"
    req = captured[0]
    assert req.full_url == "http://localhost:11434/v1/chat/completions"
    assert _header(req, "Authorization") is None
    assert json.loads(req.data.decode())["model"] == "llama3"


# --- dataforseo -------------------------------------------------------------

def test_dataforseo_query_builds_request_and_parses(monkeypatch):
    monkeypatch.setenv("DATAFORSEO_LOGIN", "u")
    monkeypatch.setenv("DATAFORSEO_PASSWORD", "p")
    organic = json.dumps({"tasks": [{"result": [{"items": [
        {"type": "organic", "url": "https://x.com", "title": "X", "description": "desc"},
        {"type": "organic", "url": "https://y.com", "title": "Y"},
    ]}]}]}).encode()
    ai = json.dumps({"tasks": [{"result": [{"items": [
        {"type": "ai_overview", "text": "The overview"}]}]}]}).encode()

    def handler(req, timeout):
        if req.full_url.endswith("/ai_overview/live"):
            return _FakeResponse(ai)
        return _FakeResponse(organic)

    captured = _install(monkeypatch, handler)
    resp = DataForSEOProvider().query("best crm")
    assert resp.error is None
    assert resp.text == "The overview"
    assert resp.citations == ["https://x.com", "https://y.com"]

    assert len(captured) == 2
    organic_req = next(r for r in captured
                       if r.full_url.endswith("/serp/google/organic/live/advanced"))
    ai_req = next(r for r in captured if r.full_url.endswith("/ai_overview/live"))
    expected_auth = "Basic " + base64.b64encode(b"u:p").decode()
    assert _header(organic_req, "Authorization") == expected_auth
    assert _header(ai_req, "Authorization") == expected_auth
    assert json.loads(organic_req.data.decode())[0]["keyword"] == "best crm"


def test_dataforseo_query_error(monkeypatch):
    monkeypatch.setenv("DATAFORSEO_LOGIN", "u")
    monkeypatch.setenv("DATAFORSEO_PASSWORD", "p")
    _install(monkeypatch, lambda req, t: _http_error(req, 400, b"nope"))
    resp = DataForSEOProvider().query("q")
    assert resp.error and "400" in resp.error


# --- searchapi --------------------------------------------------------------

def test_searchapi_query_builds_request_and_parses(monkeypatch):
    monkeypatch.setenv("SEARCHAPI_API_KEY", "sak")
    body = json.dumps({
        "ai_overview": {"text": "AI summary", "references": [{"link": "https://ref.com"}]},
        "organic_results": [
            {"title": "T1", "link": "https://r1.com", "snippet": "s1"},
            {"title": "T2", "link": "https://r2.com"},
        ],
    }).encode()
    captured = _install(monkeypatch, lambda req, t: _FakeResponse(body))

    resp = SearchApiProvider().query("hello world")
    assert resp.text == "AI summary"
    assert resp.citations == ["https://r1.com", "https://r2.com", "https://ref.com"]

    req = captured[0]
    assert req.full_url.startswith("https://www.searchapi.io/api/v1/search?")
    assert "engine=google" in req.full_url
    assert "q=hello+world" in req.full_url
    assert "api_key=sak" in req.full_url
    assert req.data is None


def test_searchapi_query_error(monkeypatch):
    monkeypatch.setenv("SEARCHAPI_API_KEY", "sak")
    _install(monkeypatch, lambda req, t: _http_error(req, 403))
    resp = SearchApiProvider().query("q")
    assert resp.error and "403" in resp.error


# --- brightdata -------------------------------------------------------------

def test_brightdata_query_builds_request_and_parses(monkeypatch):
    monkeypatch.setenv("BRIGHTDATA_API_KEY", "bdk")
    body = json.dumps({
        "ai_overview": {"text": "bd overview"},
        "organic_results": [{"title": "B", "link": "https://bd.com"}],
    }).encode()
    captured = _install(monkeypatch, lambda req, t: _FakeResponse(body))

    resp = BrightDataProvider(dataset_id="ds_123").query("search me")
    assert resp.text == "bd overview"
    assert resp.citations == ["https://bd.com"]

    req = captured[0]
    assert req.full_url == "https://api.brightdata.com/request"
    assert _header(req, "Authorization") == "Bearer bdk"
    payload = json.loads(req.data.decode())
    assert payload["dataset_id"] == "ds_123"
    assert "search%20me" in payload["url"]


def test_brightdata_requires_config(monkeypatch):
    monkeypatch.setenv("BRIGHTDATA_API_KEY", "bdk")
    resp = BrightDataProvider().query("q")
    assert resp.error and "dataset_id" in resp.error


_MOCK_CITATION_SCRIPT = """
from butter.models import BrandProject, Competitor, Prompt
from butter.providers.mock import MockProvider

p = BrandProject(id="acme", name="Acme", domains=["acme.com", "acme.io", "acme.dev"],
                 website="https://acme.com",
                 competitors=[Competitor(name="Globex", domains=["globex.com"])],
                 prompts=[Prompt(id="p1", text="best crm", intent="commercial")])
m = MockProvider(project=p, seed=0, mention_rate=1.0)
for _ in range(20):
    own = [c for c in m.query("best crm").citations if "acme." in c]
    if own:
        print(own[0])
        break
"""


def test_mock_own_site_citation_is_stable_across_hash_seeds():
    """The mock is seeded, so its own-site citation must not depend on PYTHONHASHSEED.

    A set iterates in hash order, which is randomised per process: before the
    fix the same seed cited acme.com, acme.io or acme.dev depending on the run.
    """
    root = Path(__file__).resolve().parents[1]
    cited = set()
    for seed in ("0", "1", "2", "3"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=str(root))
        proc = subprocess.run([sys.executable, "-c", _MOCK_CITATION_SCRIPT],
                              capture_output=True, text=True, env=env, cwd=root)
        assert proc.returncode == 0, proc.stderr
        cited.add(proc.stdout.strip())

    assert len(cited) == 1, cited
    assert cited.pop().startswith("https://acme.")
