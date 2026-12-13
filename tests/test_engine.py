from pathlib import Path

from butter.db import Store
from butter.engine import compute_metrics, run_batch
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


def test_repeats_are_independent_draws(tmp_path: Path):
    """--repeats N must give N draws, not one answer copied N times."""
    project = _project()
    providers = build_providers(project)

    # each draw gets its own seed
    mock = providers["mock"]
    assert [mock.for_draw(i).seed for i in range(3)] == [0, 1, 2]

    with Store(tmp_path / "rep.db") as store:
        batch_id = run_batch(store, project, providers, repeats=3)
        rows = store.answers_for_batch(batch_id)
    assert len(rows) == 9
    by_prompt: dict[str, set] = {}
    for r in rows:
        by_prompt.setdefault(r["prompt_id"], set()).add(r["text"])
    # the mock's state space is small, so two draws can collide by chance; what
    # must not happen is every draw of a prompt being the same sample
    assert all(len(texts) > 1 for texts in by_prompt.values())


def test_metrics_on_empty_project(tmp_path: Path):
    project = _project()
    project.prompts = []
    providers = build_providers(project)
    with Store(tmp_path / "e.db") as store:
        batch_id = run_batch(store, project, providers, repeats=1)
        metrics = compute_metrics(store, batch_id)
    assert metrics["totals"]["answers"] == 0
    assert metrics["visibility"] == 0.0
