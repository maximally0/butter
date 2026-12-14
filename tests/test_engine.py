from pathlib import Path

from butter.analyze import analyze_answer
from butter.db import Store
from butter.engine import compute_metrics, ensure_project, run_batch
from butter.models import BrandProject, Competitor, Prompt
from butter.providers import build_providers


def _project() -> BrandProject:
    return BrandProject(
        id="acme", name="Acme", aliases=["Acme Inc"], domains=["acme.com"],
        website="https://acme.com", industry="B2B SaaS",
        competitors=[Competitor(name="Globex", domains=["globex.com"]),
                     Competitor(name="Initech", domains=["initech.com"])],
        prompts=[
            Prompt(id="p1", text="best CRM for startups", intent="commercial"),
            Prompt(id="p2", text="Acme vs Globex", intent="comparative"),
            Prompt(id="p3", text="how to reduce churn", intent="informational"),
        ],
        providers={"mock": {"type": "mock", "seed": 0, "mention_rate": 0.6}},
    )


def test_run_and_metrics(tmp_path: Path):
    db = tmp_path / "test.db"
    project = _project()
    providers = build_providers(project)

    with Store(db) as store:
        batch_id = run_batch(store, project, providers, repeats=2, note="test")
        metrics = compute_metrics(store, batch_id)

    t = metrics["totals"]
    # 3 prompts x 1 provider x 2 repeats
    assert t["answers"] == 6
    assert t["answers_ok"] == 6
    assert t["errors"] == 0
    assert metrics["batch"]["id"] == batch_id

    # visibility is a proportion in [0,1]
    assert 0.0 <= metrics["visibility"] <= 1.0
    assert 0.0 <= metrics["share_of_voice"] <= 1.0
    # every answer got analyzed -> per_provider totals match
    assert sum(p["runs"] for p in metrics["per_provider"]) == 6


def test_run_is_deterministic_for_fixed_seed(tmp_path: Path):
    """Same seed -> same answers -> same metrics (the mock is a fixture, not noise)."""
    project = _project()
    providers = build_providers(project)

    def once() -> dict:
        db = tmp_path / "d.db"
        with Store(db) as store:
            bid = run_batch(store, project, providers, repeats=1)
            return compute_metrics(store, bid)

    a, b = once(), once()
    assert a["visibility"] == b["visibility"]
    assert a["share_of_voice"] == b["share_of_voice"]
    assert a["sentiment"] == b["sentiment"]


def test_metrics_on_empty_project(tmp_path: Path):
    project = _project()
    project.prompts = []
    providers = build_providers(project)
    with Store(tmp_path / "e.db") as store:
        batch_id = run_batch(store, project, providers, repeats=1)
        metrics = compute_metrics(store, batch_id)
    assert metrics["totals"]["answers"] == 0
    assert metrics["visibility"] == 0.0


def test_share_of_voice_uses_mention_counts(tmp_path: Path):
    """Share of voice is brand mention occurrences over all company occurrences.

    Two answers each name the brand twice and the competitor once: the brand
    holds 4 of the 6 company mentions, so 66.7%. Counting answers (2) against
    mentions (6) reported 33.3% instead.
    """
    project = BrandProject(
        id="acme", name="Acme", domains=["acme.com"], website="https://acme.com",
        competitors=[Competitor(name="Globex", domains=["globex.com"])],
        prompts=[Prompt(id="p1", text="best crm", intent="commercial")],
        providers={"mock": {"type": "mock", "seed": 0}},
    )
    texts = [
        "Acme is good. Acme again. Globex is fine.",
        "Acme wins. Acme really. Globex loses.",
    ]
    with Store(tmp_path / "sov.db") as store:
        ensure_project(store, project)
        store.create_batch("b1", project.id, ["mock"], 1, "")
        for text in texts:
            result = analyze_answer(text, [], project)
            answer_id = store.add_answer("b1", "p1", "best crm", "mock", "m",
                                         text, [], {}, 100, None)
            store.add_mentions(answer_id, result.mentions)
        metrics = compute_metrics(store, "b1")

    assert metrics["brand_mentions"] == 2          # answers that name the brand
    assert metrics["entity_mentions"] == {"Acme": 4, "Globex": 2}
    assert metrics["share_of_voice"] == 0.6667     # 4 / 6, not 2 / 6
