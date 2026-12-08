"""Engine 05 — Experiments. Owner: agent A.

Pre-registered controlled experiments. Verdicts are one of:
supported | inconclusive | no_effect | harmful — never "caused" without a
baseline + control. Implements DiD / ITS and a placebo test on an unaffected
metric.

Data contract: an experiment's ``control`` JSON carries

    {"project_id": ..., "treat_queries": [query_id...],
     "ctrl_queries": [query_id...], "mention_rate": ..., "treat_mention_rate": ...,
     "draws": ...}

Observations live in ``runs`` + ``observations``: a run is tagged with
``occasion`` in {"baseline", "treatment"} and its ``raw_json`` carries the
``experiment_id``. An observation's metric value is ``rendered`` (visibility),
``recommended`` (recommendation) or ``sentiment == 'positive'`` (sentiment).

CLI (register under ``sub``):
    butter experiment create|list|inspect|run|evaluate|report
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .analyze import analyze_answer
from .config import slugify
from .db import Store, StoreError, _decode_json
from .models import Experiment
from .providers.mock import MockProvider

MINIMUM_N = 20


# --------------------------------------------------------------------------- #
# statistical primitives (DiD / ITS / placebo)
# --------------------------------------------------------------------------- #

def _pct(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = q / 100.0 * (len(sorted_values) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_values[lo]
    frac = rank - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _mean(vals) -> float:
    return statistics.mean(vals) if vals else 0.0


def difference_in_differences(pre_treat, pre_ctrl, post_treat, post_ctrl,
                              n_resamples: int = 2000, seed: int = 0) -> dict:
    """Difference-in-differences estimate with a bootstrap CI.

    effect = (post_treat - pre_treat) - (post_ctrl - pre_ctrl). Each argument is
    a list of per-draw metric values. The CI is a percentile bootstrap that
    resamples within each of the four groups independently.
    """
    pt = [float(v) for v in pre_treat]
    pc = [float(v) for v in pre_ctrl]
    qt = [float(v) for v in post_treat]
    qc = [float(v) for v in post_ctrl]

    def did(pt, pc, qt, qc):
        return (_mean(qt) - _mean(pt)) - (_mean(qc) - _mean(pc))

    effect = did(pt, pc, qt, qc)

    rng = random.Random(seed)

    def _rs(vals):
        n = len(vals)
        return [vals[rng.randrange(n)] for _ in range(n)] if n else []

    boot = [did(_rs(pt), _rs(pc), _rs(qt), _rs(qc)) for _ in range(n_resamples)]
    boot.sort()
    return {
        "effect": effect,
        "ci": (_pct(boot, 2.5), _pct(boot, 97.5)),
        "pre_treat": _mean(pt), "pre_ctrl": _mean(pc),
        "post_treat": _mean(qt), "post_ctrl": _mean(qc),
        "n": len(pt) + len(pc) + len(qt) + len(qc),
    }


def verdict_from_effect(effect, ci, n=None, min_n: int = MINIMUM_N) -> str:
    """Map an effect + CI to a defensible verdict.

    - CI entirely above 0  -> supported
    - CI entirely below 0  -> harmful
    - CI spans 0           -> no_effect
    - insufficient n       -> inconclusive
    """
    if n is not None and n < min_n:
        return "inconclusive"
    lo, hi = ci
    if lo > 0:
        return "supported"
    if hi < 0:
        return "harmful"
    return "no_effect"


def placebo_test(pre_treat, pre_ctrl, post_treat, post_ctrl,
                 n_resamples: int = 2000, seed: int = 0) -> dict:
    """DiD applied to an unaffected metric; a valid placebo has effect ~0 and a
    CI that covers 0 (``passes`` is True)."""
    d = difference_in_differences(pre_treat, pre_ctrl, post_treat, post_ctrl,
                                  n_resamples, seed)
    lo, hi = d["ci"]
    d["passes"] = lo <= 0.0 <= hi
    return d


def _trend_slope(vals: list[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mx = statistics.mean(xs)
    my = statistics.mean(vals)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, vals))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def interrupted_time_series(values, breakpoint=None) -> dict:
    """Level + trend change detection across an intervention point.

    ``values`` is an ordered series (e.g. per-period visibility). Splits at
    ``breakpoint`` (default: midpoint), fits a linear trend to each side, and
    reports the level jump and the trend change.
    """
    vals = [float(v) for v in values]
    n = len(vals)
    if breakpoint is None:
        breakpoint = n // 2
    if n < 2:
        return {"n": n, "breakpoint": breakpoint, "pre_slope": 0.0,
                "post_slope": 0.0, "level_change": 0.0, "trend_change": 0.0}
    breakpoint = max(1, min(int(breakpoint), n - 1))
    pre = vals[:breakpoint]
    post = vals[breakpoint:]
    pre_slope = _trend_slope(pre)
    post_slope = _trend_slope(post)
    level_change = (post[0] if post else 0.0) - (pre[-1] if pre else 0.0)
    return {
        "n": n, "breakpoint": breakpoint,
        "pre_slope": pre_slope, "post_slope": post_slope,
        "level_change": level_change,
        "trend_change": post_slope - pre_slope,
    }


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #

def create_experiment(store: Store, exp: Experiment) -> None:
    """Insert (or replace) a pre-registered experiment row."""
    control = dict(exp.control or {})
    project_id = control.get("project_id")
    store.execute(
        "INSERT OR REPLACE INTO experiments(id, project_id, title, hypothesis, metric, "
        "baseline_start, baseline_end, run_start, run_end, control_json, status, "
        "preregistered_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (exp.id, project_id, exp.title, exp.hypothesis, exp.metric,
         exp.baseline_start, exp.baseline_end, exp.run_start, exp.run_end,
         json.dumps(control), exp.status, exp.preregistered_at),
    )


def _row_to_dict(row) -> dict:
    d = dict(row)
    d["control"] = _decode_json(
        d.get("control_json") or "{}", f"experiment {d.get('id')!r} control")
    return d


def get_experiment(store: Store, experiment_id: str) -> dict | None:
    row = store.query("SELECT * FROM experiments WHERE id = ?", (experiment_id,))
    return _row_to_dict(row[0]) if row else None


def list_experiments(store: Store, project_id: str | None = None) -> list[dict]:
    if project_id:
        rows = store.query(
            "SELECT * FROM experiments WHERE project_id = ? ORDER BY preregistered_at DESC",
            (project_id,))
    else:
        rows = store.query("SELECT * FROM experiments ORDER BY preregistered_at DESC")
    return [_row_to_dict(r) for r in rows]


def update_experiment(store: Store, experiment_id: str, **fields) -> None:
    allowed = {"title", "hypothesis", "metric", "baseline_start", "baseline_end",
               "run_start", "run_end", "control_json", "status", "preregistered_at"}
    sets, params = [], []
    for k, v in fields.items():
        if k not in allowed:
            continue
        sets.append(f"{k} = ?")
        params.append(v)
    if not sets:
        return
    params.append(experiment_id)
    store.execute(f"UPDATE experiments SET {', '.join(sets)} WHERE id = ?", tuple(params))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------- #
# observation loading / running
# --------------------------------------------------------------------------- #

def _metric_value(row, metric: str) -> float:
    if metric in ("recommendation", "recommended"):
        return 1.0 if row["recommended"] else 0.0
    if metric in ("sentiment", "sentiment_positive"):
        return 1.0 if row["sentiment"] == "positive" else 0.0
    # default: visibility == brand rendered in the answer
    return 1.0 if row["rendered"] else 0.0


def _load_observations(store: Store, experiment_id: str, metric: str) -> list[dict]:
    rows = store.query(
        "SELECT o.rendered, o.recommended, o.sentiment, r.query_id, r.occasion "
        "FROM observations o JOIN runs r ON r.id = o.run_id "
        "WHERE json_extract(r.raw_json, '$.experiment_id') = ?",
        (experiment_id,))
    return [{"query_id": r["query_id"], "occasion": r["occasion"],
             "value": _metric_value(r, metric)} for r in rows]


def run_experiment(store: Store, project, experiment_id: str,
                   draws: int | None = None, base_seed: int = 0) -> dict:
    """Collect baseline + treatment observations through the mock provider.

    The treatment group's mention rate flips from ``mention_rate`` (baseline) to
    ``treat_mention_rate`` (treatment); the control group is left untouched, so
    any effect is the treatment's and not drift. The mock is a fixture — the
    simulated effect size is set via the control JSON, not observed.
    """
    exp = get_experiment(store, experiment_id)
    if not exp:
        raise ValueError(f"no experiment: {experiment_id}")
    control = dict(exp.get("control") or {})
    treat = list(control.get("treat_queries") or control.get("queries") or [])
    ctrl = list(control.get("ctrl_queries") or [])
    mention_rate = float(control.get("mention_rate", 0.5))
    treat_mention_rate = float(control.get("treat_mention_rate", mention_rate))
    draws = int(draws or control.get("draws") or 1)

    prompt_ids = {p.id for p in project.prompts}
    by_text = {p.text.strip(): p.id for p in project.prompts}

    def qid(text: str) -> str:
        t = text.strip()
        if t in prompt_ids:
            return t
        return by_text.get(t) or slugify(t)

    treat_ids = [qid(t) for t in treat]
    ctrl_ids = [qid(t) for t in ctrl]

    now = _now()
    total = 0
    for occasion in ("baseline", "treatment"):
        for query in treat + ctrl:
            is_treat = query in treat
            rate = (treat_mention_rate if (occasion == "treatment" and is_treat)
                    else mention_rate)
            q = qid(query)
            for d in range(draws):
                provider = MockProvider(project=project, seed=base_seed + d,
                                        mention_rate=rate)
                resp = provider.query(query)
                analysis = analyze_answer(resp.text, resp.citations, project)
                rendered = bool(analysis.brand_mentioned)
                sentiment = analysis.brand_sentiment if rendered else "neutral"
                recommended = 1 if (rendered and sentiment == "positive") else 0
                run_id = uuid.uuid4().hex
                store.execute(
                    "INSERT INTO runs(id, project_id, query_id, target_id, occasion, "
                    "draw, status, raw_json, created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                    (run_id, project.id, q, None, occasion, d, "ok",
                     json.dumps({"experiment_id": experiment_id, "query": query,
                                 "rate": rate}), now))
                store.execute(
                    "INSERT INTO observations(run_id, rendered, answer_text, sentiment, "
                    "recommended) VALUES(?,?,?,?,?)",
                    (run_id, int(rendered), resp.text, sentiment, recommended))
                total += 1

    # normalize the stored control to canonical query ids so evaluate matches.
    control["treat_queries"] = treat_ids
    control["ctrl_queries"] = ctrl_ids
    update_experiment(store, experiment_id, control_json=json.dumps(control),
                      status="completed", run_end=_now())
    return {"experiment_id": experiment_id, "observations": total,
            "treat_queries": treat_ids, "ctrl_queries": ctrl_ids}


def evaluate(store: Store, experiment_id: str, n_resamples: int = 2000,
             seed: int = 0, min_n: int = MINIMUM_N) -> dict:
    """Compute a DiD verdict from the experiment's stored observations."""
    exp = get_experiment(store, experiment_id)
    if not exp:
        raise ValueError(f"no experiment: {experiment_id}")
    control = dict(exp.get("control") or {})
    treat = set(control.get("treat_queries") or control.get("queries") or [])
    ctrl = set(control.get("ctrl_queries") or [])
    metric = exp.get("metric") or "visibility"

    obs = _load_observations(store, experiment_id, metric)
    pre_treat = [o["value"] for o in obs if o["query_id"] in treat and o["occasion"] == "baseline"]
    pre_ctrl = [o["value"] for o in obs if o["query_id"] in ctrl and o["occasion"] == "baseline"]
    post_treat = [o["value"] for o in obs if o["query_id"] in treat and o["occasion"] == "treatment"]
    post_ctrl = [o["value"] for o in obs if o["query_id"] in ctrl and o["occasion"] == "treatment"]

    n = len(obs)
    if not (pre_treat or post_treat):
        return {"experiment_id": experiment_id, "metric": metric, "effect": 0.0,
                "ci": (0.0, 0.0), "n": n, "verdict": "inconclusive"}

    did = difference_in_differences(pre_treat, pre_ctrl, post_treat, post_ctrl,
                                    n_resamples, seed)
    verdict = verdict_from_effect(did["effect"], did["ci"], n=n, min_n=min_n)
    return {
        "experiment_id": experiment_id, "metric": metric,
        "effect": did["effect"], "ci": did["ci"], "n": n,
        "verdict": verdict,
        "pre_treat": did["pre_treat"], "pre_ctrl": did["pre_ctrl"],
        "post_treat": did["post_treat"], "post_ctrl": did["post_ctrl"],
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _config_path() -> Path:
    return Path(os.environ.get("BUTTER_CONFIG", "butter.json"))


def _db_path() -> Path:
    return Path(os.environ.get("BUTTER_DB", "butter.db"))


def _emit(payload: dict, args) -> None:
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2))
    else:
        for line in payload.get("_lines", []):
            print(line)


def _resolve_queries(project, entries: list[str]) -> list[str]:
    prompt_ids = {p.id for p in project.prompts}
    by_text = {p.text.strip(): p.id for p in project.prompts}
    out = []
    for e in entries:
        t = e.strip()
        if t in prompt_ids:
            out.append(t)
        else:
            out.append(by_text.get(t) or slugify(t))
    return out


def cmd_create(args) -> int:
    from .config import load_project
    try:
        project = load_project(_config_path())
        exp_id = uuid.uuid4().hex[:12]
        control = {
            "project_id": project.id,
            "treat_queries": _resolve_queries(project, args.treat),
            "ctrl_queries": _resolve_queries(project, args.ctrl),
            "mention_rate": args.mention_rate,
            "treat_mention_rate": args.treat_mention_rate,
            "draws": args.draws,
        }
        exp = Experiment(
            id=exp_id, title=args.title, hypothesis=args.hypothesis,
            metric=args.metric, control=control,
            status="preregistered", preregistered_at=_now(),
        )
        with Store(_db_path()) as store:
            create_experiment(store, exp)
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}")
        return 1
    _emit({
        "id": exp_id, "title": exp.title, "metric": exp.metric, "status": "preregistered",
        "control": control,
        "_lines": [
            f"pre-registered experiment {exp_id}",
            f"title:      {exp.title}",
            f"hypothesis: {exp.hypothesis}",
            f"metric:     {exp.metric}",
            f"treatment:  {', '.join(control['treat_queries']) or '-'}",
            f"control:    {', '.join(control['ctrl_queries']) or '-'}",
        ],
    }, args)
    return 0


def cmd_list(args) -> int:
    from .config import load_project
    try:
        project = load_project(_config_path())
        with Store(_db_path()) as store:
            exps = list_experiments(store, project.id)
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}")
        return 1
    lines = [f"{e['id']:<14} {e['status']:<14} {e['metric']:<12} {e['title']}" for e in exps] or ["no experiments yet."]
    _emit({"experiments": [{k: e[k] for k in ("id", "title", "metric", "status")} for e in exps],
           "_lines": lines}, args)
    return 0


def cmd_inspect(args) -> int:
    try:
        with Store(_db_path()) as store:
            exp = get_experiment(store, args.id)
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}")
        return 1
    if not exp:
        print(f"error: no experiment {args.id}")
        return 1
    _emit({k: exp.get(k) for k in ("id", "title", "hypothesis", "metric", "status",
                                   "baseline_start", "baseline_end", "run_start",
                                   "run_end", "preregistered_at", "control")},
          {"json": args.json,
           "_lines": [
               f"id:        {exp['id']}",
               f"title:     {exp['title']}",
               f"hypothesis: {exp['hypothesis']}",
               f"metric:    {exp['metric']}",
               f"status:    {exp['status']}",
               f"control:   {json.dumps(exp['control'])}",
           ]})
    return 0


def cmd_run(args) -> int:
    from .config import load_project
    try:
        project = load_project(_config_path())
        with Store(_db_path()) as store:
            if not get_experiment(store, args.id):
                print(f"error: no experiment {args.id}")
                return 1
            update_experiment(store, args.id, status="running", run_start=_now())
            try:
                result = run_experiment(store, project, args.id, draws=args.draws)
            except Exception:
                update_experiment(store, args.id, status="preregistered",
                                  run_start=None)
                raise
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}")
        return 1
    _emit({**result,
           "_lines": [f"experiment {args.id} complete: {result['observations']} observations "
                      f"({result['treat_queries']} vs {result['ctrl_queries']})"]}, args)
    return 0


def cmd_evaluate(args) -> int:
    try:
        with Store(_db_path()) as store:
            r = evaluate(store, args.id)
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}")
        return 1
    eff = r["effect"]
    lo, hi = r["ci"]
    _emit({
        "experiment_id": r["experiment_id"], "metric": r["metric"],
        "effect": round(eff, 4), "ci": [round(lo, 4), round(hi, 4)],
        "n": r["n"], "verdict": r["verdict"],
        "_lines": [
            f"experiment {r['experiment_id']}  metric={r['metric']}  n={r['n']}",
            f"effect: {eff * 100:+.1f}pp  CI [{lo * 100:+.1f}pp, {hi * 100:+.1f}pp]",
            f"verdict: {r['verdict']}",
        ],
    }, args)
    return 0


def cmd_report(args) -> int:
    try:
        with Store(_db_path()) as store:
            exp = get_experiment(store, args.id)
            r = evaluate(store, args.id)
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}")
        return 1
    if not exp:
        print(f"error: no experiment {args.id}")
        return 1
    lo, hi = r["ci"]
    _emit({
        "experiment": {k: exp.get(k) for k in ("id", "title", "hypothesis", "metric",
                                               "status", "control")},
        "result": r,
        "_lines": [
            "EXPERIMENT REPORT", "=" * 40,
            f"id:         {exp['id']}",
            f"title:      {exp['title']}",
            f"hypothesis: {exp['hypothesis']}",
            f"metric:     {exp['metric']}  status={exp['status']}",
            "-" * 40,
            f"effect:     {r['effect'] * 100:+.1f}pp  CI [{lo * 100:+.1f}pp, {hi * 100:+.1f}pp]  n={r['n']}",
            f"verdict:    {r['verdict']}",
        ],
    }, args)
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("experiment", help="pre-registered controlled experiments")
    msub = p.add_subparsers(dest="sub", metavar="SUB")

    c = msub.add_parser("create", help="pre-register an experiment")
    c.add_argument("--title", required=True)
    c.add_argument("--hypothesis", required=True)
    c.add_argument("--metric", default="visibility",
                   choices=["visibility", "recommendation", "sentiment"])
    c.add_argument("--treat", action="append", default=[], dest="treat",
                   help="treatment query (repeatable)")
    c.add_argument("--ctrl", action="append", default=[], dest="ctrl",
                   help="control query (repeatable)")
    c.add_argument("--draws", type=int, default=30)
    c.add_argument("--mention-rate", type=float, default=0.5)
    c.add_argument("--treat-mention-rate", type=float, default=0.7)
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_create)

    l = msub.add_parser("list", help="list experiments")
    l.add_argument("--json", action="store_true")
    l.set_defaults(func=cmd_list)

    i = msub.add_parser("inspect", help="show one experiment")
    i.add_argument("--id", required=True)
    i.add_argument("--json", action="store_true")
    i.set_defaults(func=cmd_inspect)

    r = msub.add_parser("run", help="mark running and collect observations")
    r.add_argument("--id", required=True)
    r.add_argument("--draws", type=int)
    r.add_argument("--json", action="store_true")
    r.set_defaults(func=cmd_run)

    e = msub.add_parser("evaluate", help="compute the DiD verdict")
    e.add_argument("--id", required=True)
    e.add_argument("--json", action="store_true")
    e.set_defaults(func=cmd_evaluate)

    rep = msub.add_parser("report", help="full experiment report")
    rep.add_argument("--id", required=True)
    rep.add_argument("--json", action="store_true")
    rep.set_defaults(func=cmd_report)
