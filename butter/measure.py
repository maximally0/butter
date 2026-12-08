"""Engine 05 — Measurement science (statistics). Owner: agent A.

Port the measurement methodology (Elementera paper + Limelit), stdlib-only:

- Wilson interval for proportions (visibility, recommendation share).
- Cluster bootstrap (resample queries, not draws) for SoV / position. The
  Elementera finding: resampling individual draws under-covers because draws of
  the same query are correlated; the query is the independent unit, so we
  resample whole query clusters.
- Noise floor: variance across repeated baseline draws; grey out inside the band.
- Minimum-n gating ("insufficient data" below a threshold).
- Difference-in-differences and interrupted time-series for experiments.

Every metric carries its sample size ``n`` and a confidence interval. Never
report a bare point estimate; never present a single positive draw as an effect.

CLI (register under ``sub``, an argparse subparsers action):

    butter measure baseline|noise|compare|confidence|report
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
from pathlib import Path

from .db import Store
from .engine import compute_metrics, run_batch

# A metric built on fewer than this many draws is not a measurement yet.
MINIMUM_N = 20

# Sentinel for a missing/undefined statistic on empty data.
MISSING = 0.0


# --------------------------------------------------------------------------- #
# statistical primitives
# --------------------------------------------------------------------------- #

def wilson_interval(successes, n, z: float = 1.96) -> tuple[float, float]:
    """Closed-form Wilson score interval for a proportion.

    Returns ``(low, high)``. For ``n == 0`` there is no information, so the
    interval is the full ``(0, 1)`` range. ``successes`` is clamped to ``[0, n]``.
    """
    n = int(n)
    successes = int(successes)
    if n <= 0:
        return (0.0, 1.0)
    successes = max(0, min(successes, n))
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated percentile of an already-sorted list (0..100)."""
    if not sorted_values:
        return MISSING
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = q / 100.0 * (len(sorted_values) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_values[lo]
    frac = rank - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _cluster_stats(values: list[float], cluster_ids: list) -> list[float]:
    """Collapse per-draw values to one statistic per query (cluster)."""
    clusters: dict = {}
    for v, cid in zip(values, cluster_ids):
        clusters.setdefault(cid, []).append(v)
    return [statistics.mean(vs) for vs in clusters.values() if vs]


def bootstrap_ci(values, statistic=statistics.mean, n_resamples: int = 2000,
                 seed: int = 0, cluster_ids=None) -> tuple[float, float]:
    """Percentile bootstrap confidence interval (2.5% .. 97.5%).

    If ``cluster_ids`` is given it is the query id for each draw; whole queries
    are resampled (the within-query mean is the unit), NOT individual draws.
    This is the Elementera finding: draw-level resampling under-covers when
    draws of a query are correlated.
    """
    values = [float(v) for v in values]
    if not values:
        return (MISSING, MISSING)

    rng = random.Random(seed)
    if cluster_ids is not None:
        cluster_ids = list(cluster_ids)
        units = _cluster_stats(values, cluster_ids)
    else:
        units = values

    if not units:
        return (MISSING, MISSING)

    k = len(units)
    boot: list[float] = []
    for _ in range(n_resamples):
        sample = [units[rng.randrange(k)] for _ in range(k)]
        boot.append(statistic(sample))

    boot.sort()
    return (_percentile(boot, 2.5), _percentile(boot, 97.5))


def noise_floor(values) -> dict:
    """The +/- 2sd band around the mean of repeated baseline draws.

    Identical draws yield a zero-width band (sd == 0). One or zero draws have no
    measurable variance.
    """
    values = [float(v) for v in values]
    n = len(values)
    if n == 0:
        return {"mean": MISSING, "sd": 0.0, "low": MISSING, "high": MISSING, "n": 0}
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if n >= 2 else 0.0
    return {"mean": mean, "sd": sd, "low": mean - 2.0 * sd,
            "high": mean + 2.0 * sd, "n": n}


def is_significant(observed, baseline, noise_band) -> bool:
    """True when ``observed`` falls outside the noise band.

    ``noise_band`` is the dict from :func:`noise_floor` or a ``(low, high)``
    tuple. ``baseline`` is accepted for API symmetry; the comparison is against
    the band, not the baseline point estimate.
    """
    if isinstance(noise_band, dict):
        lo, hi = noise_band.get("low", 0.0), noise_band.get("high", 0.0)
    else:
        lo, hi = noise_band
    return observed < lo or observed > hi


def is_sufficient(n) -> bool:
    """Minimum-n gate: a metric with n < MINIMUM_N renders 'insufficient data'."""
    return int(n) >= MINIMUM_N


# --------------------------------------------------------------------------- #
# metric helpers (proportion / mean over draws)
# --------------------------------------------------------------------------- #

def visibility(mention_flags) -> float:
    """Share of draws where the brand is mentioned."""
    flags = list(mention_flags)
    return (sum(1 for f in flags if f) / len(flags)) if flags else MISSING


def share_of_voice(brand_mentions, total_mentions) -> float:
    """Brand mentions as a fraction of all company mentions."""
    return (brand_mentions / total_mentions) if total_mentions else MISSING


def mean_position(positions):
    """Mean brand position across the draws where it appeared (None if absent)."""
    positions = [p for p in positions if p is not None]
    return statistics.mean(positions) if positions else None


def recommendation_share(recommended_flags) -> float:
    """Share of draws where the brand is recommended (a boolean per draw)."""
    return visibility(recommended_flags)


def citation_cover(citation_counts) -> float:
    """Share of draws carrying at least one brand citation."""
    counts = list(citation_counts)
    return (sum(1 for c in counts if c and c > 0) / len(counts)) if counts else MISSING


# --------------------------------------------------------------------------- #
# batch observation extraction (answer-level, from stored rows)
# --------------------------------------------------------------------------- #

def _batch_observations(store: Store, batch_id: str) -> list[dict]:
    """One record per non-error answer: mention flags, position, citations."""
    rows = store.query(
        "SELECT a.id, a.prompt_id, a.provider, m.entity, m.is_brand, m.position, m.sentiment, m.count "
        "FROM answers a LEFT JOIN mentions m ON m.answer_id = a.id "
        "WHERE a.batch_id = ? AND a.error IS NULL",
        (batch_id,),
    )
    by_answer: dict = {}
    for r in rows:
        rec = by_answer.setdefault(r["id"], {
            "prompt_id": r["prompt_id"], "provider": r["provider"],
            "mentioned": False, "position": None, "sentiment": None,
            "brand_count": 0, "total_count": 0,
        })
        if r["entity"] is None:
            continue
        rec["total_count"] += r["count"] or 0
        if r["is_brand"]:
            rec["mentioned"] = True
            rec["brand_count"] += r["count"] or 0
            if rec["position"] is None or (r["position"] is not None
                                           and r["position"] < rec["position"]):
                rec["position"] = r["position"]
            if rec["sentiment"] is None:
                rec["sentiment"] = r["sentiment"]

    cit_rows = store.query(
        "SELECT c.answer_id FROM citations c JOIN answers a ON a.id = c.answer_id "
        "WHERE a.batch_id = ? AND c.is_brand = 1",
        (batch_id,),
    )
    brand_cit: dict = {}
    for r in cit_rows:
        brand_cit[r["answer_id"]] = brand_cit.get(r["answer_id"], 0) + 1

    obs = []
    for aid, rec in by_answer.items():
        rec["brand_citations"] = brand_cit.get(aid, 0)
        obs.append(rec)
    return obs


def baseline_metrics(store: Store, batch_id: str) -> dict:
    """Visibility + SoV + position for a batch, each with n and a CI.

    - visibility: Wilson interval (closed-form proportion CI).
    - share_of_voice: cluster bootstrap, resampling queries not draws.
    - mean_position: cluster bootstrap over per-query mean position.
    """
    batch = store.get_batch(batch_id)
    if not batch:
        raise ValueError(f"no such batch: {batch_id}")

    metrics = compute_metrics(store, batch_id)
    obs = _batch_observations(store, batch_id)
    n = len(obs)
    hits = sum(1 for o in obs if o["mentioned"])

    # per-query share of voice (brand mentions / all company mentions).
    per_query_sov: dict = {}
    per_query_pos: dict = {}
    for o in obs:
        q = o["prompt_id"]
        s = per_query_sov.setdefault(q, {"brand": 0, "total": 0})
        s["brand"] += o["brand_count"]
        s["total"] += o["total_count"]
        if o["mentioned"]:
            per_query_pos.setdefault(q, []).append(o["position"])

    sov_values = [s["brand"] / s["total"] if s["total"] else 0.0
                  for s in per_query_sov.values()]
    pos_values = [statistics.mean(v) for v in per_query_pos.values() if v]

    vis = visibility([o["mentioned"] for o in obs])
    vis_ci = wilson_interval(hits, n)
    sov_ci = bootstrap_ci(sov_values, n_resamples=2000, seed=0)
    pos_ci = bootstrap_ci(pos_values, n_resamples=2000, seed=0) if pos_values else (None, None)

    return {
        "batch_id": batch_id,
        "n": n,
        "insufficient": not is_sufficient(n),
        "visibility": round(vis, 4),
        "visibility_ci": [round(vis_ci[0], 4), round(vis_ci[1], 4)],
        "share_of_voice": round(metrics.get("share_of_voice", 0.0), 4),
        "share_of_voice_ci": [round(sov_ci[0], 4), round(sov_ci[1], 4)],
        "mean_position": (round(pos, 2) if (pos := metrics.get("avg_position")) is not None else None),
        "mean_position_ci": ([round(pos_ci[0], 2), round(pos_ci[1], 2)]
                             if pos_values else None),
    }


def bootstrap_difference_ci(values_a, values_b, cluster_a=None, cluster_b=None,
                            n_resamples: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Percentile CI for mean(B) - mean(A), resampling each sample independently.

    With ``cluster_*`` given, queries (not draws) are the resampled unit.
    """
    a = [float(v) for v in values_a]
    b = [float(v) for v in values_b]
    if not a or not b:
        return (MISSING, MISSING)
    rng = random.Random(seed)
    units_a = _cluster_stats(a, list(cluster_a)) if cluster_a is not None else a
    units_b = _cluster_stats(b, list(cluster_b)) if cluster_b is not None else b

    def _sample(units):
        return [units[rng.randrange(len(units))] for _ in units]

    diffs = []
    for _ in range(n_resamples):
        diffs.append(statistics.mean(_sample(units_b)) - statistics.mean(_sample(units_a)))
    diffs.sort()
    return (_percentile(diffs, 2.5), _percentile(diffs, 97.5))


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


def _resolve_batch(store: Store, project_id: str, batch_id, latest: bool) -> dict:
    if batch_id:
        batch = store.get_batch(batch_id)
    else:
        batch = store.latest_batch(project_id)
    if not batch:
        raise ValueError("no batch found — run `butter run` first")
    return batch


def cmd_baseline(args) -> int:
    from .config import load_project
    try:
        project = load_project(_config_path())
        with Store(_db_path()) as store:
            batch = _resolve_batch(store, project.id, args.batch, args.latest)
            m = baseline_metrics(store, batch["id"])
    except Exception as e:  # noqa: BLE001 - CLI boundary
        print(f"error: {e}")
        return 1
    _emit({
        "batch_id": m["batch_id"], "n": m["n"],
        "insufficient_data": m["insufficient"],
        "visibility": m["visibility"], "visibility_ci": m["visibility_ci"],
        "share_of_voice": m["share_of_voice"], "share_of_voice_ci": m["share_of_voice_ci"],
        "mean_position": m["mean_position"], "mean_position_ci": m["mean_position_ci"],
        "_lines": [
            f"batch:       {m['batch_id']}",
            f"n (answers): {m['n']}{'  [insufficient data]' if m['insufficient'] else ''}",
            f"visibility:  {m['visibility'] * 100:.1f}%  CI [{m['visibility_ci'][0] * 100:.1f}%, {m['visibility_ci'][1] * 100:.1f}%]",
            f"share voice: {m['share_of_voice'] * 100:.1f}%  CI [{m['share_of_voice_ci'][0] * 100:.1f}%, {m['share_of_voice_ci'][1] * 100:.1f}%]",
            f"avg position: {m['mean_position'] if m['mean_position'] is not None else '-'}",
        ],
    }, args)
    return 0


def cmd_noise(args) -> int:
    from .config import load_project
    from .providers import build_providers
    try:
        project = load_project(_config_path())
        n = int(args.n)
        visibilities = []
        with Store(_db_path()) as store:
            for i in range(n):
                project.providers = {"mock": {"type": "mock", "seed": i,
                                              "mention_rate": 0.55}}
                providers = build_providers(project)
                if not project.prompts:
                    print("error: no prompts — add one first: butter prompt add \"...\"")
                    return 1
                batch_id = run_batch(store, project, providers, repeats=args.repeats,
                                     note="measure-noise: mock baseline, not a measurement")
                m = compute_metrics(store, batch_id)
                visibilities.append(m["visibility"])
        band = noise_floor(visibilities)
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}")
        return 1
    _emit({
        "n_baselines": n,
        "band": {"mean": round(band["mean"], 4), "sd": round(band["sd"], 4),
                 "low": round(band["low"], 4), "high": round(band["high"], 4)},
        "draws": visibilities,
        "_lines": [
            f"{n} mock baselines -> visibility band: "
            f"{band['mean'] * 100:.1f}% ± {2 * band['sd'] * 100:.1f}% "
            f"[{band['low'] * 100:.1f}%, {band['high'] * 100:.1f}%]",
            "a later observation outside this band is significant (>=2sd).",
        ],
    }, args)
    return 0


def cmd_compare(args) -> int:
    from .config import load_project
    try:
        with Store(_db_path()) as store:
            ma = baseline_metrics(store, args.a)
            mb = baseline_metrics(store, args.b)
            obs_a = _batch_observations(store, args.a)
            obs_b = _batch_observations(store, args.b)
            diff_ci = bootstrap_difference_ci(
                [1.0 if o["mentioned"] else 0.0 for o in obs_a],
                [1.0 if o["mentioned"] else 0.0 for o in obs_b],
                cluster_a=[o["prompt_id"] for o in obs_a],
                cluster_b=[o["prompt_id"] for o in obs_b],
            )
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}")
        return 1

    delta = round(mb["visibility"] - ma["visibility"], 4)
    verdict = ("increase" if diff_ci[0] > 0 else "decrease" if diff_ci[1] < 0
               else "no_change")
    _emit({
        "a": {"batch_id": ma["batch_id"], "n": ma["n"], "visibility": ma["visibility"],
              "visibility_ci": ma["visibility_ci"]},
        "b": {"batch_id": mb["batch_id"], "n": mb["n"], "visibility": mb["visibility"],
              "visibility_ci": mb["visibility_ci"]},
        "delta": delta,
        "delta_ci": [round(diff_ci[0], 4), round(diff_ci[1], 4)],
        "verdict": verdict,
        "_lines": [
            f"A ({ma['batch_id']}): {ma['visibility'] * 100:.1f}%  CI [{ma['visibility_ci'][0] * 100:.1f}%, {ma['visibility_ci'][1] * 100:.1f}%]  n={ma['n']}",
            f"B ({mb['batch_id']}): {mb['visibility'] * 100:.1f}%  CI [{mb['visibility_ci'][0] * 100:.1f}%, {mb['visibility_ci'][1] * 100:.1f}%]  n={mb['n']}",
            f"delta: {delta * 100:+.1f}pp  CI [{diff_ci[0] * 100:+.1f}pp, {diff_ci[1] * 100:+.1f}pp] -> {verdict}",
        ],
    }, args)
    return 0


def cmd_confidence(args) -> int:
    if args.n <= 0 or args.successes < 0 or args.successes > args.n:
        print(f"error: need 0 <= successes <= n with n > 0 "
              f"(got successes={args.successes}, n={args.n})")
        return 1
    if args.z <= 0:
        print(f"error: z must be positive (got z={args.z})")
        return 1
    lo, hi = wilson_interval(args.successes, args.n, args.z)
    p = args.successes / args.n
    _emit({
        "successes": args.successes, "n": args.n, "z": args.z,
        "proportion": round(p, 4),
        "ci": [round(lo, 4), round(hi, 4)],
        "_lines": [
            f"{args.successes}/{args.n} = {p * 100:.1f}%  "
            f"Wilson 95% CI [{lo * 100:.1f}%, {hi * 100:.1f}%]  (z={args.z})",
        ],
    }, args)
    return 0


def cmd_report(args) -> int:
    from .config import load_project
    try:
        project = load_project(_config_path())
        with Store(_db_path()) as store:
            batch = _resolve_batch(store, project.id, args.batch, False)
            m = baseline_metrics(store, batch["id"])
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}")
        return 1
    _emit({
        "measurement": m,
        "_lines": [
            "MEASUREMENT REPORT",
            "=" * 40,
            f"batch:       {m['batch_id']}",
            f"n (answers): {m['n']}" + ("  [INSUFFICIENT DATA]" if m["insufficient"] else ""),
            "",
            f"visibility:  {m['visibility'] * 100:.1f}%  "
            f"Wilson CI [{m['visibility_ci'][0] * 100:.1f}%, {m['visibility_ci'][1] * 100:.1f}%]",
            f"share voice: {m['share_of_voice'] * 100:.1f}%  "
            f"cluster-bootstrap CI [{m['share_of_voice_ci'][0] * 100:.1f}%, {m['share_of_voice_ci'][1] * 100:.1f}%]",
            f"avg position: {m['mean_position'] if m['mean_position'] is not None else '-'}",
            "",
            "interpretation: CIs are the honest uncertainty around each point estimate.",
            "Treat values within the noise band as indistinguishable from baseline.",
        ],
    }, args)
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("measure", help="measurement science: CIs, noise floor, n-gating")
    msub = p.add_subparsers(dest="sub", metavar="SUB")

    b = msub.add_parser("baseline", help="baseline visibility + CI from a batch")
    b.add_argument("--batch", help="batch id (default: latest)")
    b.add_argument("--latest", action="store_true", help="use the latest batch")
    b.add_argument("--json", action="store_true")
    b.set_defaults(func=cmd_baseline)

    n = msub.add_parser("noise", help="run N mock baselines and compute the noise band")
    n.add_argument("--n", type=int, default=20, help="number of mock baselines")
    n.add_argument("--repeats", type=int, default=1)
    n.add_argument("--json", action="store_true")
    n.set_defaults(func=cmd_noise)

    c = msub.add_parser("compare", help="compare two batches with CIs")
    c.add_argument("--a", required=True, help="baseline batch id")
    c.add_argument("--b", required=True, help="comparison batch id")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_compare)

    cf = msub.add_parser("confidence", help="Wilson CI for a visibility at a given n")
    cf.add_argument("--successes", type=int, required=True)
    cf.add_argument("--n", type=int, required=True)
    cf.add_argument("--z", type=float, default=1.96)
    cf.add_argument("--json", action="store_true")
    cf.set_defaults(func=cmd_confidence)

    r = msub.add_parser("report", help="full measurement report for a batch")
    r.add_argument("--batch", help="batch id (default: latest)")
    r.add_argument("--json", action="store_true")
    r.set_defaults(func=cmd_report)