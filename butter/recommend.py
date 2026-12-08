"""Engine 06 — Optimization intelligence. Owner: agent D.

Evidence-backed recommendations, never generic filler. Each recommendation
carries problem + evidence + proposed change + expected outcome + confidence +
difficulty + validation method. Gap analysis across content, technical, entity,
schema, citation and AX dimensions, with prioritization.

Reuse: GetCito's "growth task with evidence + outcome" concept (MIT).

CLI (register under `sub`):
    butter optimize audit|content|technical|entity|schema|citations|opportunities|recommendations|plan
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from .config import load_project, slugify
from .db import Store, _decode_json
from .engine import compute_metrics
from .models import Recommendation

KIND_ALIASES = {
    "content": "content",
    "technical": "technical",
    "entity": "entity",
    "schema": "schema",
    "citations": "citation",
    "citation": "citation",
}

_DIFFICULTY_WEIGHT = {"low": 1.0, "medium": 2.0, "high": 3.0}
_DEFAULT_IMPACT = {
    "schema": 0.6, "content": 0.7, "entity": 0.8, "citation": 0.7,
    "technical": 0.5, "ax": 0.5,
}


def _paths() -> tuple[Path, Path]:
    return (Path(os.environ.get("BUTTER_CONFIG", "butter.json")),
            Path(os.environ.get("BUTTER_DB", "butter.db")))


# --------------------------------------------------------------------------- #
# gap detection
# --------------------------------------------------------------------------- #

def _impact(rec: Recommendation) -> float:
    for ev in rec.evidence:
        v = ev.get("impact")
        if isinstance(v, (int, float)):
            return max(0.0, min(1.0, float(v)))
    return _DEFAULT_IMPACT.get(rec.kind, 0.5)


def _difficulty_weight(rec: Recommendation) -> float:
    return _DIFFICULTY_WEIGHT.get(rec.difficulty, 2.0)


def prioritize(recommendations: list[Recommendation]) -> list[Recommendation]:
    """Sort by (confidence * impact) / difficulty, highest first."""
    return sorted(
        recommendations,
        key=lambda r: (_impact(r) * (r.confidence or 0.5)) / _difficulty_weight(r),
        reverse=True,
    )


def gap_detection(project, metrics: dict) -> list[Recommendation]:
    """Derive evidence-backed recommendations from a metrics dict.

    Signals (each cites a concrete competitor + number):
      * a competitor with higher share-of-voice than the brand  -> entity gap
      * a competitor domain dominating citations.by_domain      -> content gap
      * brand absent (visibility 0)                             -> content gap
      * missing schema (no entities)                            -> schema gap
    """
    recs: list[Recommendation] = []
    entity_mentions = dict(metrics.get("entity_mentions") or {})
    visibility = float(metrics.get("visibility") or 0.0)
    citations = metrics.get("citations") or {}
    by_domain = list(citations.get("by_domain") or [])
    totals = metrics.get("totals") or {}

    brand_names = [n for n in project.all_brand_names() if n]
    brand_mentions = sum(entity_mentions.get(n, 0) for n in brand_names)

    # 1. competitor out-voices the brand -> entity gap.
    for comp in project.competitors:
        comp_mentions = sum(entity_mentions.get(n, 0) for n in comp.all_names())
        if comp_mentions > brand_mentions:
            denom = max(comp_mentions + brand_mentions, 1)
            recs.append(Recommendation(
                id=f"rec_entity_{slugify(comp.name)}",
                kind="entity",
                title=f"{comp.name} out-voices {project.name} in AI answers",
                problem=(f"{comp.name} is named {comp_mentions} time(s) against "
                         f"{brand_mentions} for {project.name} across the latest batch."),
                evidence=[{
                    "competitor": comp.name,
                    "competitor_mentions": comp_mentions,
                    "brand_mentions": brand_mentions,
                    "ratio": round(comp_mentions / max(brand_mentions, 1), 2),
                    "impact": round(min(1.0, comp_mentions / denom), 3),
                }],
                proposed_change=(f"Build entity-aligned pages and profiles for {project.name} "
                                 f"so models name it alongside {comp.name}."),
                expected_outcome=(f"Narrow the {comp_mentions - brand_mentions}-mention gap "
                                  f"and lift {project.name}'s share of voice."),
                confidence=round(min(0.95, 0.5 + 0.1 * (comp_mentions / max(brand_mentions, 1))), 2),
                difficulty="medium",
            ))

    # 2. competitor domain dominates citations -> content gap.
    brand_domains = project.brand_domains()
    comp_domains = project.competitor_domains()
    total_citations = int(citations.get("total") or 0)
    if by_domain:
        top = by_domain[0]
        domain = (top.get("domain") or "").lower()
        if domain in comp_domains:
            brand_count = sum(
                d.get("count", 0) for d in by_domain
                if (d.get("domain") or "").lower() in brand_domains
            )
            recs.append(Recommendation(
                id=f"rec_content_domain_{slugify(domain)}",
                kind="content",
                title=f"{domain} dominates citations",
                problem=(f"{domain} (a competitor) leads citations with {top.get('count', 0)} "
                         f"citation(s) versus {brand_count} for your own domains."),
                evidence=[{
                    "competitor_domain": domain,
                    "count": top.get("count", 0),
                    "brand_citations": brand_count,
                    "impact": round(min(1.0, top.get("count", 0) / max(total_citations, 1)), 3),
                }],
                proposed_change=("Publish original, citable content — data, definitions and "
                                 "comparisons — that AI systems prefer to cite."),
                expected_outcome="Shift citation share away from competitors and toward your domains.",
                confidence=round(min(0.9, 0.5 + top.get("count", 0) / max(total_citations, 1)), 2),
                difficulty="medium",
            ))

    # 3. brand absent -> content gap.
    if visibility == 0.0:
        recs.append(Recommendation(
            id="rec_content_visibility",
            kind="content",
            title=f"{project.name} is absent from AI answers",
            problem=(f"Visibility is {visibility} — {project.name} is not named in any answer "
                     f"in the latest batch."),
            evidence=[{
                "visibility": visibility,
                "answers": int(totals.get("answers_ok") or 0),
                "impact": 1.0,
            }],
            proposed_change=("Create entity-aligned content and a strong Schema.org presence so "
                             "models can surface the brand."),
            expected_outcome="Move from zero visibility to being named in a share of AI answers.",
            confidence=0.9,
            difficulty="medium",
        ))

    # 4. no entities detected -> schema gap.
    if not entity_mentions:
        recs.append(Recommendation(
            id="rec_schema_entities",
            kind="schema",
            title="No entities detected — add structured data",
            problem="No entities were recognised across the batch; the brand has no "
                    "machine-readable identity.",
            evidence=[{
                "entity_mentions": 0,
                "brand": project.name,
                "website": project.website or "",
                "impact": 0.6,
            }],
            proposed_change="Add Organization/Product JSON-LD with sameAs links on every page.",
            expected_outcome="Entities become machine-readable and mentionable by AI systems.",
            confidence=0.8,
            difficulty="low",
        ))

    return recs


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #

def persist_recommendations(store: Store, project_id: str,
                            recommendations: list[Recommendation]) -> None:
    for r in recommendations:
        store.execute(
            "INSERT INTO recommendations(id,project_id,kind,title,problem,evidence_json,"
            "proposed_change,expected_outcome,confidence,difficulty,status) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET kind=excluded.kind, title=excluded.title, "
            "problem=excluded.problem, evidence_json=excluded.evidence_json, "
            "proposed_change=excluded.proposed_change, "
            "expected_outcome=excluded.expected_outcome, confidence=excluded.confidence, "
            "difficulty=excluded.difficulty, status=excluded.status",
            (r.id, project_id, r.kind, r.title, r.problem, json.dumps(r.evidence),
             r.proposed_change, r.expected_outcome, r.confidence, r.difficulty, r.status),
        )


def load_recommendations(store: Store, project_id: str | None = None) -> list[dict]:
    sql = "SELECT * FROM recommendations"
    params: tuple = ()
    if project_id:
        sql += " WHERE project_id=?"
        params = (project_id,)
    sql += " ORDER BY confidence DESC"
    rows = store.query(sql, params)
    out: list[dict] = []
    for r in rows:
        d = dict(r)
        d["evidence"] = _decode_json(
            d.get("evidence_json") or "[]", f"recommendation {d.get('id')!r} evidence")
        out.append(d)
    return out


def to_recommendation(d: dict) -> Recommendation:
    return Recommendation(
        id=d["id"], kind=d["kind"], title=d["title"], problem=d["problem"],
        evidence=list(d.get("evidence") or []),
        proposed_change=d.get("proposed_change") or "",
        expected_outcome=d.get("expected_outcome") or "",
        confidence=float(d.get("confidence") or 0.5),
        difficulty=d.get("difficulty") or "medium",
        status=d.get("status") or "proposed",
    )


def rec_to_dict(rec) -> dict:
    if isinstance(rec, Recommendation):
        return {
            "id": rec.id, "kind": rec.kind, "title": rec.title, "problem": rec.problem,
            "evidence": rec.evidence, "proposed_change": rec.proposed_change,
            "expected_outcome": rec.expected_outcome, "confidence": rec.confidence,
            "difficulty": rec.difficulty, "status": rec.status,
        }
    return {k: v for k, v in rec.items() if k not in ("project_id", "evidence_json")}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _latest_metrics(project, store: Store):
    batch = store.latest_batch(project.id)
    if not batch:
        return None
    return compute_metrics(store, batch["id"])


def _run_audit(project, store: Store):
    metrics = _latest_metrics(project, store)
    if metrics is None:
        return None
    recs = gap_detection(project, metrics)
    persist_recommendations(store, project.id, recs)
    return recs


def _print_recs(recs, ranked: bool = False) -> None:
    rows = [rec_to_dict(r) for r in recs]
    if not rows:
        print("no recommendations.")
        return
    for i, r in enumerate(rows, start=1):
        prefix = f"{i}. " if ranked else ""
        print(f"{prefix}[{r['kind']}] {r['title']}")
        print(f"    confidence={r['confidence']}  difficulty={r['difficulty']}  "
              f"status={r['status']}")
        for ev in r.get("evidence") or []:
            for k, v in ev.items():
                print(f"      {k}={v}")
        print()


def _die(msg: str, code: int = 1) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return code


def cmd_audit(args) -> int:
    cfg, db = _paths()
    project = load_project(cfg)
    with Store(db) as store:
        recs = _run_audit(project, store)
    if recs is None:
        return _die("no batches yet — run `butter run` first.")
    if getattr(args, "json", False):
        print(json.dumps([rec_to_dict(r) for r in recs], indent=2))
        return 0
    print(f"audit: {len(recs)} recommendation(s) from latest batch")
    _print_recs(recs)
    return 0


def cmd_filter(args) -> int:
    cfg, db = _paths()
    project = load_project(cfg)
    is_opportunities = args.sub == "opportunities"
    with Store(db) as store:
        recs = _run_audit(project, store)
    if recs is None:
        return _die("no batches yet — run `butter run` first.")
    if is_opportunities:
        recs = prioritize(recs)
    else:
        kind = KIND_ALIASES.get(args.sub, args.sub)
        recs = [r for r in recs if r.kind == kind]
    if args.json:
        print(json.dumps([rec_to_dict(r) for r in recs], indent=2))
        return 0
    label = "opportunities" if is_opportunities else KIND_ALIASES.get(args.sub, args.sub)
    print(f"{label}: {len(recs)} recommendation(s)")
    _print_recs(recs, ranked=is_opportunities)
    return 0


def cmd_recommendations(args) -> int:
    cfg, db = _paths()
    project = load_project(cfg)
    with Store(db) as store:
        recs = load_recommendations(store, project.id)
    if args.json:
        print(json.dumps([rec_to_dict(r) for r in recs], indent=2))
        return 0
    if not recs:
        print("no recommendations yet — run `butter optimize audit`.")
        return 0
    print(f"{len(recs)} recommendation(s)")
    _print_recs(recs)
    return 0


def cmd_plan(args) -> int:
    cfg, db = _paths()
    project = load_project(cfg)
    with Store(db) as store:
        recs = _run_audit(project, store)
    if recs is None:
        return _die("no batches yet — run `butter run` first.")
    recs = prioritize(recs)
    if args.json:
        print(json.dumps([rec_to_dict(r) for r in recs], indent=2))
        return 0
    print(f"plan: {len(recs)} prioritized recommendation(s)")
    _print_recs(recs, ranked=True)
    return 0


def register(sub) -> None:
    p = sub.add_parser("optimize", help="evidence-backed optimization recommendations")
    sp = p.add_subparsers(dest="sub", metavar="SUB")

    a = sp.add_parser("audit", help="detect gaps from the latest batch")
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_audit)

    for name in ("content", "technical", "entity", "schema", "citations", "opportunities"):
        k = sp.add_parser(name, help=f"filter {name} recommendations")
        k.add_argument("--json", action="store_true")
        k.set_defaults(func=cmd_filter)

    r = sp.add_parser("recommendations", help="list persisted recommendations")
    r.add_argument("--json", action="store_true")
    r.set_defaults(func=cmd_recommendations)

    pl = sp.add_parser("plan", help="prioritized plan")
    pl.add_argument("--json", action="store_true")
    pl.set_defaults(func=cmd_plan)
