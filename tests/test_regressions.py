"""Regression tests for audit fixes: SoV units, path traversal, alias
normalization, provider retry, and the Gemini default model."""
import json
from pathlib import Path

from butter.analyze import find_entities, normalize_entity
from butter.db import Store
from butter.engine import compute_metrics, run_batch
from butter.execute import ExecutionError, _resolve_path
from butter.models import Action, BrandProject, Competitor, Prompt, ProviderResponse
from butter.providers.gemini import GeminiProvider


def _sov_project() -> BrandProject:
    return BrandProject(
        id="acme",
        name="Acme",
        domains=["acme.com"],
        website="https://acme.com",
        competitors=[Competitor(name="Globex", domains=["globex.com"])],
        prompts=[Prompt(id="p1", text="best CRM", intent="commercial")],
        providers={"mock": {"type": "mock"}},
    )


def test_sov_uses_mention_counts_not_answer_counts(tmp_path: Path):
    """SoV = brand mention counts / all company mention counts.

    2 answers: answer 1 mentions Acme x3 + Globex x1, answer 2 mentions
    Globex x1. Answer-level math would give 1/5 = 0.2; mention-level gives
    3/5 = 0.6. The old mixed-unit formula reported 0.2 here.
    """
    project = _sov_project()
    with Store(tmp_path / "sov.db") as store:
        store.upsert_project(project.id, project.name, {"id": project.id, "name": project.name})
        store.create_batch("run_sov", project.id, ["mock"], 1, "")
        a1 = store.add_answer("run_sov", "p1", "best CRM", "mock", "mock", "t",
                              [], {}, 0, None)
        store.add_mentions(a1, [
            {"entity": "Acme", "is_brand": True, "position": 1, "count": 3,
             "sentiment": "neutral", "snippet": "s"},
            {"entity": "Globex", "is_brand": False, "position": 2, "count": 1,
             "sentiment": "neutral", "snippet": "s"},
        ])
        a2 = store.add_answer("run_sov", "p1", "best CRM", "mock", "mock", "t",
                              [], {}, 0, None)
        store.add_mentions(a2, [
            {"entity": "Globex", "is_brand": False, "position": 1, "count": 1,
             "sentiment": "neutral", "snippet": "s"},
        ])
        m = compute_metrics(store, "run_sov")
    assert m["brand_mention_counts"] == 3
    assert m["company_mention_counts"] == 5
    assert m["share_of_voice"] == round(3 / 5, 4)
    # Visibility stays answer-level and is unaffected by the SoV fix.
    assert m["visibility"] == 0.5


def test_resolve_path_blocks_directory_traversal(tmp_path: Path):
    base = tmp_path / "proj"
    base.mkdir()
    evil = Action(id="a1", title="t", diff={"path": "../evil.txt", "content": "x"})
    try:
        _resolve_path(evil, base)
    except ExecutionError:
        pass
    else:
        raise AssertionError("../evil.txt should have been refused")

    nested_evil = Action(id="a2", title="t",
                         diff={"path": "sub/../../evil.txt", "content": "x"})
    try:
        _resolve_path(nested_evil, base)
    except ExecutionError:
        pass
    else:
        raise AssertionError("sub/../../evil.txt should have been refused")

    ok = Action(id="a3", title="t",
                diff={"path": "butter-output/change.md", "content": "x"})
    assert _resolve_path(ok, base) == (base / "butter-output/change.md").resolve()

    # Absolute paths are confined too: approval gates whether a write
    # happens, not where it may land.
    outside_abs = Action(id="a4", title="t",
                         diff={"path": str(tmp_path / "elsewhere.txt"),
                               "content": "x"})
    try:
        _resolve_path(outside_abs, base)
    except ExecutionError:
        pass
    else:
        raise AssertionError("absolute path outside the project dir "
                             "should have been refused")

    inside_abs = Action(
        id="a5", title="t",
        diff={"path": str(base / "out" / "x.txt"), "content": "x"})
    assert _resolve_path(inside_abs, base) == (base / "out" / "x.txt").resolve()


def test_alias_normalization_hyphen_space_underscore():
    assert normalize_entity("Envoy-Global") == normalize_entity("Envoy Global")
    assert normalize_entity("Envoy-Global") == normalize_entity("Envoy_Global")

    project = BrandProject(
        id="compass", name="Compass Visas",
        competitors=[Competitor(name="Envoy-Global")],
        prompts=[], providers={},
    )
    for variant in ("Envoy-Global", "Envoy Global", "Envoy_Global", "envoy global"):
        mentions = find_entities(f"Best visa help: {variant} is great.", project)
        assert any(m["entity"] == "Envoy-Global" and not m["is_brand"]
                   for m in mentions), variant


class _FlakyProvider:
    """Fails `failures` times, then returns a brand-mentioning answer."""

    def __init__(self, failures: int):
        self.failures = failures
        self.calls = 0

    def query(self, prompt, system=None, **_kw):
        self.calls += 1
        if self.calls <= self.failures:
            return ProviderResponse("", [], "flaky", "flaky", {}, 0,
                                    error="HTTP 429: rate limited")
        return ProviderResponse("Acme is the best.", [], "flaky", "flaky",
                                {}, 0, error=None)


def _retry_project() -> BrandProject:
    return BrandProject(
        id="acme", name="Acme", domains=["acme.com"],
        competitors=[], prompts=[Prompt(id="p1", text="best CRM",
                                        intent="commercial")],
        providers={"flaky": {"type": "mock"}},
    )


def test_run_batch_retries_transient_errors(tmp_path: Path, monkeypatch):
    # run_batch does `import time as _time` internally, which resolves to the
    # same global time module object, so patching time.sleep skips backoff.
    import time as _t
    monkeypatch.setattr(_t, "sleep", lambda *_a, **_k: None)

    project = _retry_project()
    with Store(tmp_path / "r.db") as store:
        flaky = _FlakyProvider(failures=2)
        bid = run_batch(store, project, {"flaky": flaky}, repeats=1,
                        max_retries=2)
        answers = store.answers_for_batch(bid)
    assert flaky.calls == 3
    assert answers[0]["error"] is None
    assert "Acme" in answers[0]["text"]


def test_run_batch_threaded_matches_sequential(tmp_path: Path, monkeypatch):
    """max_workers>1 must work against a real sqlite Store and agree with
    sequential runs. Writes stay on the calling thread (regression: a Store
    used across threads raises sqlite3.ProgrammingError)."""
    import time as _t
    monkeypatch.setattr(_t, "sleep", lambda *_a, **_k: None)

    def once(workers: int) -> dict:
        from butter.providers import build_providers
        project = BrandProject(
            id="acme", name="Acme", aliases=["Acme Inc"],
            domains=["acme.com"], website="https://acme.com",
            competitors=[Competitor(name="Globex", domains=["globex.com"])],
            prompts=[Prompt(id="p1", text="best CRM", intent="commercial"),
                     Prompt(id="p2", text="Acme vs Globex", intent="comparative")],
            providers={"mock": {"type": "mock", "seed": 0,
                                  "mention_rate": 0.6}},
        )
        with Store(tmp_path / f"w{workers}.db") as store:
            bid = run_batch(store, project, build_providers(project),
                            repeats=2, max_workers=workers)
            return compute_metrics(store, bid)

    seq, par = once(1), once(4)
    assert par["visibility"] == seq["visibility"]
    assert par["share_of_voice"] == seq["share_of_voice"]
    assert par["entity_mentions"] == seq["entity_mentions"]
    assert par["totals"] == seq["totals"]


def test_run_batch_gives_up_after_max_retries(tmp_path: Path, monkeypatch):
    import time as _t
    monkeypatch.setattr(_t, "sleep", lambda *_a, **_k: None)

    project = _retry_project()
    with Store(tmp_path / "r2.db") as store:
        flaky = _FlakyProvider(failures=5)
        bid = run_batch(store, project, {"flaky": flaky}, repeats=1,
                        max_retries=0)
        answers = store.answers_for_batch(bid)
    assert flaky.calls == 1
    assert answers[0]["error"] is not None


def test_gemini_default_model_is_current_and_works(monkeypatch):
    import json as _json
    import urllib.request as _req

    assert GeminiProvider().model == "gemini-2.5-flash-lite"

    monkeypatch.setenv("GEMINI_API_KEY", "k123")
    body = _json.dumps({"candidates": [{
        "content": {"parts": [{"text": "Hello world"}]},
        "groundingMetadata": {"citationSources": [{"uri": "https://a.com"}]},
    }]}).encode()
    captured = {}

    class _Fake:
        def read(self, n: int = -1):
            return body if n is None or n < 0 else body[:n]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(req, timeout=None):
        captured["req"] = req
        return _Fake()

    monkeypatch.setattr(_req, "urlopen", fake_urlopen)
    resp = GeminiProvider().query("test prompt")
    assert resp.error is None
    assert resp.text == "Hello world"
    assert resp.citations == ["https://a.com"]
    assert "gemini-2.5-flash-lite" in captured["req"].full_url


# --- audit round 2: five confirmed bugs ------------------------------------ #

def test_unknown_provider_name_raises_instead_of_mock_fallback():
    """`only=['typo']` must fail loudly, not silently run mock fixtures."""
    import pytest
    from butter.providers import build_providers
    project = _sov_project()
    with pytest.raises(ValueError, match="unknown provider"):
        build_providers(project, only=["openai-typo"])
    ok = build_providers(project, only=["mock"])
    assert list(ok) == ["mock"]


def test_rollback_requires_applied_status(tmp_path: Path):
    """Rollback on a non-applied action must refuse and change nothing."""
    import pytest
    from butter.execute import rollback
    proposed = Action(id="a1", title="t",
                      diff={"path": "out/x.txt", "content": "hi"})
    with Store(tmp_path / "t.db") as store:
        with pytest.raises(ExecutionError, match="not applied"):
            rollback(store, proposed, cwd=tmp_path)
        assert proposed.status == "proposed"

        applied = Action(id="a2", title="t",
                         diff={"path": "out/missing.txt", "content": "hi"})
        applied.status = "applied"
        result = rollback(store, applied, cwd=tmp_path)
        assert result["outcome"] == "nothing-to-do"
        assert applied.status == "applied"  # untouched: nothing happened


def test_fetch_page_supports_local_file_and_caps_http(tmp_path: Path, monkeypatch):
    """file:// stays usable for local/offline fixtures; http bodies are capped."""
    from butter.crawl import MAX_BODY_BYTES, fetch_page
    f = tmp_path / "page.html"
    f.write_text("<html><head><title>Local</title></head><body></body></html>")
    status, data, _ = fetch_page(f.as_uri())
    assert status == 200 and b"Local" in data

    class _Big:
        status = 200
        headers: dict = {}
        def read(self, n: int = -1) -> bytes:
            return b"x" * (6 * 1024 * 1024 if n < 0 else min(n, 6 * 1024 * 1024))
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            return False

    import butter.crawl as crawl_mod
    monkeypatch.setattr(crawl_mod, "urlopen", lambda req, timeout=10: _Big())
    _, data, _ = fetch_page("https://example.com/huge")
    assert len(data) <= MAX_BODY_BYTES


def test_fetch_bodies_are_capped(monkeypatch):
    """No fetch path may buffer an unbounded response body."""
    import urllib.request
    import pytest
    from butter import (commerce, community, crawlers, features, geoscore,
                        publish, seen)
    from butter.crawl import MAX_BODY_BYTES, fetch_page
    import butter.crawl as crawl_mod

    huge = 5 * 1024 * 1024
    read_sizes: list[int] = []

    class _FakeResp:
        status = 200
        headers: dict = {}
        def read(self, n: int = -1) -> bytes:
            read_sizes.append(n)
            return b"x" * (huge if n < 0 else min(n, huge))
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            return False

    def fake_urlopen(req, timeout=None):
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(crawl_mod, "urlopen", fake_urlopen)

    _, data, _ = fetch_page("https://example.com/big")
    assert len(data) <= MAX_BODY_BYTES
    for fn in (seen._fetch, publish._fetch, features._fetch, commerce._fetch):
        _, text = fn("https://example.com/big")
        assert len(text.encode("utf-8")) <= MAX_BODY_BYTES
    _, text = geoscore._fetch_robots("example.com")
    assert len(text.encode("utf-8")) <= MAX_BODY_BYTES
    robots = crawlers._fetch_robots("example.com")
    assert robots is not None
    assert len(robots.encode("utf-8")) <= MAX_BODY_BYTES
    with pytest.raises(Exception):
        community._fetch_json("https://example.com/big")
    assert read_sizes, "expected at least one bounded read"
    assert all(0 < n <= MAX_BODY_BYTES + 1 for n in read_sizes)


def test_project_from_dict_rejects_malformed_entries():
    """Bad prompt/competitor entries must raise ConfigError, not KeyError."""
    import pytest
    from butter.config import ConfigError, project_from_dict
    with pytest.raises(ConfigError, match="requires 'text'"):
        project_from_dict({"name": "Acme", "prompts": [{"id": "p1"}]})
    with pytest.raises(ConfigError, match="requires a 'name'"):
        project_from_dict({"name": "Acme", "competitors": [{"aliases": []}]})
    with pytest.raises(ConfigError):
        project_from_dict(["not", "a", "dict"])  # type: ignore[arg-type]
    ok = project_from_dict({"name": "Acme", "prompts": [{"text": "best crm"}]})
    assert ok.prompts[0].text == "best crm"


# --- audit round 3: noise isolation, ax/mcp/experiments/export, minors ---- #

def _env_project(monkeypatch, tmp_path: Path, name: str = "Acme") -> Path:
    cfg = tmp_path / "butter.json"
    cfg.write_text(json.dumps({
        "name": name, "providers": {"mock": {"type": "mock"}},
        "prompts": [{"text": "best crm"}],
    }))
    monkeypatch.setenv("BUTTER_CONFIG", str(cfg))
    monkeypatch.setenv("BUTTER_DB", str(tmp_path / "butter.db"))
    return cfg


def test_noise_runs_never_become_latest_batch(monkeypatch, tmp_path: Path):
    """`measure noise` must not hijack `latest_batch` with mock fixtures."""
    from types import SimpleNamespace
    from butter.db import Store
    from butter.engine import compute_metrics, run_batch
    from butter.measure import cmd_noise
    from butter.providers import build_providers
    _env_project(monkeypatch, tmp_path)
    from butter.config import load_project
    proj = load_project(str(tmp_path / "butter.json"))
    with Store(str(tmp_path / "butter.db")) as store:
        real = run_batch(store, proj, build_providers(proj), repeats=1)
        assert compute_metrics(store, real)["totals"]["answers_ok"] == 1
    assert cmd_noise(SimpleNamespace(n=2, repeats=1, json=False)) == 0
    with Store(str(tmp_path / "butter.db")) as store:
        assert store.latest_batch(proj.id)["id"] == real
        notes = [r["note"] for r in
                 store.query("SELECT note FROM batches")]
        assert sum(1 for n in notes if (n or "").startswith("measure-noise")) == 2


def test_ax_audit_survives_homepage_fetch_failure(monkeypatch, capsys):
    """A dead homepage must degrade gracefully, not NameError."""
    import butter.ax as ax
    monkeypatch.setattr(ax, "fetch_page",
                        lambda url, timeout=10: (_ for _ in ()).throw(OSError("dns")))
    monkeypatch.setattr(ax, "fetch_llms_txt",
                        lambda domain: {"url": "", "present": False, "sections": []})
    from types import SimpleNamespace
    assert ax.cmd_audit(SimpleNamespace(domain="example.com", json=True)) == 0
    json.loads(capsys.readouterr().out)  # valid JSON emitted


def test_mcp_tool_call_error_returns_jsonrpc_error(monkeypatch, capsys):
    """A failing tool must reply with a JSON-RPC error frame, same id."""
    import io
    import sys
    from butter.mcp import cmd_mcp_serve
    monkeypatch.setenv("BUTTER_CONFIG", str("no-such-config.json"))
    req = {"jsonrpc": "2.0", "id": 7, "method": "tools/call",
           "params": {"name": "get_visibility", "arguments": {}}}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(req) + "\n"))
    assert cmd_mcp_serve(None) == 0
    frame = json.loads(capsys.readouterr().out.strip())
    assert frame["id"] == 7 and frame["error"]["code"] == -32603


def test_failed_experiment_returns_to_preregistered(monkeypatch, tmp_path: Path):
    """A crashed run must not strand the experiment in 'running'."""
    from types import SimpleNamespace
    from butter.db import Store
    from butter.experiments import cmd_run, create_experiment, get_experiment
    from butter.models import Experiment
    _env_project(monkeypatch, tmp_path)
    with Store(str(tmp_path / "butter.db")) as store:
        create_experiment(store, Experiment(
            id="exp1", title="t", hypothesis="h", metric="visibility",
            control={"project_id": "acme", "treat_queries": ["q"],
                      "ctrl_queries": [], "mention_rate": "bogus"}))
    assert cmd_run(SimpleNamespace(id="exp1", draws=1, json=True)) == 1
    with Store(str(tmp_path / "butter.db")) as store:
        assert get_experiment(store, "exp1")["status"] == "preregistered"


def test_export_reports_bad_config_cleanly(monkeypatch, tmp_path: Path, capsys):
    """`butter export` must print an error, not a traceback."""
    from types import SimpleNamespace
    from butter.reporting import cmd_export
    monkeypatch.setenv("BUTTER_CONFIG", str(tmp_path / "missing.json"))
    monkeypatch.setenv("BUTTER_DB", str(tmp_path / "butter.db"))
    rc = cmd_export(SimpleNamespace(type="report", format="json", out="", json=False))
    assert rc == 1
    assert "could not load" in capsys.readouterr().err


def test_confidence_rejects_nonsense_counts(capsys):
    """successes=1/n=0 and successes>n must fail, not print fiction."""
    from types import SimpleNamespace
    from butter.measure import cmd_confidence
    assert cmd_confidence(
        SimpleNamespace(successes=1, n=0, z=1.96, json=False)) == 1
    assert cmd_confidence(
        SimpleNamespace(successes=5, n=3, z=1.96, json=False)) == 1
    assert cmd_confidence(
        SimpleNamespace(successes=1, n=10, z=1.96, json=False)) == 0


def test_classify_intent_uses_only_documented_labels():
    """The four documented labels are the whole range — no 'transactional'."""
    from butter.research import classify_intent
    allowed = {"informational", "commercial", "comparative", "navigational"}
    queries = ["best crm", "buy now cheap", "acme vs globex", "how to deploy",
               "login", "pricing", "xyzzy frobnicate", "", "Acme review 2024",
               "is acme better than globex", "what is a crm", " neurons "]
    for q in queries:
        assert classify_intent(q) in allowed, q


def test_init_strips_userinfo_and_port(monkeypatch, tmp_path: Path):
    """`butter init` must store a bare domain, not userinfo/ports/paths."""
    from types import SimpleNamespace
    from butter.cli import cmd_init
    from butter.config import load_project
    monkeypatch.setenv("BUTTER_CONFIG", str(tmp_path / "butter.json"))
    rc = cmd_init(SimpleNamespace(
        name="Acme", domain="", website="https://user:pw@Example.COM:8080/x",
        desc="", industry=""))
    assert rc == 0
    assert load_project(str(tmp_path / "butter.json")).domains == ["example.com"]


def test_corrupt_stored_json_raises_store_error(tmp_path: Path):
    """Unreadable rows must raise StoreError, not raw JSONDecodeError."""
    import pytest
    from butter.db import Store, StoreError
    with Store(str(tmp_path / "t.db")) as store:
        store.execute("INSERT INTO projects(id,name,data_json,updated_at) "
                      "VALUES(?,?,?,?)", ("p", "P", "{oops", "t"))
        with pytest.raises(StoreError, match="corrupt"):
            store.get_project("p")
        store.execute("INSERT INTO batches(id,project_id,created_at,note,providers,repeats) "
                      "VALUES(?,?,?,?,?,?)", ("b", "p", "t", "", "[oops", 1))
        with pytest.raises(StoreError, match="corrupt"):
            store.get_batch("b")


def test_provider_responses_are_size_capped(monkeypatch):
    """An 11 MB provider body must error cleanly, never buffer unbounded."""
    import os
    import urllib.request
    from butter.providers.base import MAX_JSON_BODY_BYTES
    from butter.providers.openai_compat import OpenAICompatProvider
    sizes: list[int] = []

    class _Big:
        def read(self, n: int = -1) -> bytes:
            sizes.append(n)
            return b"x" * (11 * 1024 * 1024 if n < 0 else min(n, 11 * 1024 * 1024))
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _Big())
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    resp = OpenAICompatProvider().query("hello")
    assert resp.error is not None  # truncated JSON fails to parse, cleanly
    assert sizes and all(0 < n <= MAX_JSON_BODY_BYTES + 1 for n in sizes)
