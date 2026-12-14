"""Butter CLI — the primary interface to the engine.

Commands follow the "measure first, then explain, then improve" pipeline:

    butter init <name>            scaffold a brand project (butter.json)
    butter prompt add "<text>"    add a tracked query
    butter competitor add <name>  add a competitor to benchmark against
    butter run                    collect answers (mock by default, live if keys set)
    butter report                 metrics for the latest batch
    butter doctor                 environment + config health check

The CLI is stdlib-only (argparse). Provider keys come from environment variables
(PERPLEXITY_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY, ...) and a provider is only
ever called if it is configured in butter.json AND its key is present.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .analyze import classify_domain
from .config import ConfigError, load_project, project_from_dict, project_to_dict, slugify
from .db import Store
from .engine import compute_metrics, run_batch
from .models import BrandProject, Competitor, Prompt
from .providers import build_providers, provider_matrix
from . import measure, experiments, research, entities, ax, crawl, recommend, execute, reporting, plugins, sched, api, mcp
from . import seen, geoscore, crawlers, aipolicy, presence, llmstxt, indexnow, referral
from . import plan, calibrate, commerce, publish, bandit, features, gsc, community
from . import genome, cluster, mutate, sampling, value, discovery, evaluate, judge, reliability, drift, forensics, entail, citgraph, facts, contradiction, freshness, gap, passage, narrative, intervene, validate, attribution
from . import pipeline

CONFIG_FILE = "butter.json"
DB_FILE = "butter.db"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _config_path() -> Path:
    return Path(os.environ.get("BUTTER_CONFIG", CONFIG_FILE))


def _db_path() -> Path:
    return Path(os.environ.get("BUTTER_DB", DB_FILE))


def _count_at_least_one(value: str) -> int:
    """argparse type for counts that must be at least 1 (repeats, draws, ...)."""
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer: {value!r}")
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {n}")
    return n


def _die(msg: str, code: int = 1) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return code


def _load() -> BrandProject:
    """Load the project config, or exit with a helpful message."""
    path = _config_path()
    if not path.exists():
        _die(f"no config at {path}. run `butter init <name>` first.")
        sys.exit(1)
    try:
        return load_project(path)
    except (ConfigError, json.JSONDecodeError) as e:
        _die(f"could not load {path}: {e}")
        sys.exit(1)


def _save(project: BrandProject) -> None:
    _config_path().write_text(
        json.dumps(project_to_dict(project), indent=2) + "\n", encoding="utf-8"
    )


def _open_store() -> Store:
    return Store(_db_path())


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #

def cmd_version(_args) -> int:
    print(f"butter {__version__}")
    return 0


def cmd_init(args) -> int:
    path = _config_path()
    if path.exists():
        return _die(f"{path} already exists — not overwriting. edit it or `butter config` to view.")

    domain = (args.domain or "").strip()
    if args.website:
        domain = domain or args.website.removeprefix("https://").removeprefix("http://").split("/")[0]
    domain = domain.lower().removeprefix("www.")

    project = BrandProject(
        id=slugify(args.name),
        name=args.name.strip(),
        website=(args.website or (f"https://{domain}" if domain else "")),
        description=(args.desc or ""),
        industry=(args.industry or ""),
        aliases=[],
        domains=[domain] if domain else [],
        competitors=[],
        prompts=[],
        providers={"mock": {"type": "mock"}},
    )
    _save(project)
    print(f"created {path} for '{project.name}' (id={project.id})")
    print("\nnext steps:")
    print("  butter prompt add \"best {category} for {use case}\"")
    print("  butter competitor add <name> --domain <their-domain>")
    print("  butter run && butter report")
    return 0


def cmd_doctor(_args) -> int:
    problems = 0
    def ok(label: str) -> None:
        print(f"  [ok]   {label}")
    def bad(label: str) -> None:
        nonlocal problems
        problems += 1
        print(f"  [fail] {label}")

    print("butter doctor")
    ver = sys.version_info
    if ver >= (3, 11):
        ok(f"python {ver.major}.{ver.minor}.{ver.micro} (>=3.11 required)")
    else:
        bad(f"python {ver.major}.{ver.minor}.{ver.micro} (need >=3.11)")

    path = _config_path()
    if path.exists():
        try:
            load_project(path)
            ok(f"config {path} valid")
        except Exception as e:
            bad(f"config {path} invalid: {e}")
    else:
        bad(f"no config {path} — run `butter init <name>`")

    db = _db_path()
    try:
        with Store(db) as store:
            n = store.conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
        ok(f"database {db} ({n} project(s))")
    except Exception as e:
        bad(f"database {db}: {e}")

    if path.exists():
        try:
            project = load_project(path)
            for p in provider_matrix(project):
                state = "available" if p["available"] else f"missing {p['key_env']}"
                if p["available"]:
                    ok(f"provider '{p['provider']}' ({p['model']}) {state}")
                else:
                    print(f"  [skip] provider '{p['provider']}' {state}")
        except Exception as e:
            bad(f"providers: {e}")

    print()
    if problems:
        print(f"doctor: {problems} problem(s) found.")
        return 1
    print("doctor: all checks passed.")
    return 0


def cmd_config(_args) -> int:
    project = _load()
    print(json.dumps(project_to_dict(project), indent=2))
    return 0


def cmd_status(_args) -> int:
    project = _load()
    print(f"project: {project.name}  ({project.id})")
    print(f"website: {project.website or '-'}")
    print(f"industry: {project.industry or '-'}")
    print(f"aliases: {', '.join(project.aliases) or '-'}")
    print(f"domains: {', '.join(project.domains) or '-'}")
    print(f"prompts: {len(project.prompts)}")
    print(f"competitors: {', '.join(c.name for c in project.competitors) or '-'}")
    try:
        with _open_store() as store:
            batch = store.latest_batch(project.id)
        if batch:
            print(f"last batch: {batch['id']}  ({batch['created_at']})  note={batch.get('note') or '-'}")
        else:
            print("last batch: none — run `butter run`")
    except Exception as e:
        print(f"last batch: (db unavailable: {e})")
    return 0


def cmd_providers(_args) -> int:
    project = _load()
    rows = provider_matrix(project)
    if not rows:
        print("no providers configured — the mock provider is used by default.")
        return 0
    print(f"{'provider':<16} {'model':<24} {'available':<12} key")
    for p in rows:
        mark = "yes" if p["available"] else "no"
        print(f"{p['provider']:<16} {p['model']:<24} {mark:<12} {p['key_env'] or '-'}")
    return 0


# ---- prompt ---- #

def cmd_prompt_add(args) -> int:
    project = _load()
    pid = slugify(args.text)[:40]
    if any(p.id == pid for p in project.prompts):
        return _die(f"prompt already exists with id '{pid}'")
    project.prompts.append(Prompt(id=pid, text=args.text, intent=args.intent, tags=list(args.tag or [])))
    _save(project)
    print(f"added prompt [{pid}] intent={args.intent}: {args.text}")
    return 0


def cmd_prompt_list(_args) -> int:
    project = _load()
    if not project.prompts:
        print("no prompts yet. add one: butter prompt add \"...\"")
        return 0
    for p in project.prompts:
        tags = f" tags={','.join(p.tags)}" if p.tags else ""
        print(f"[{p.id}] ({p.intent}){tags} {p.text}")
    return 0


def cmd_prompt_rm(args) -> int:
    project = _load()
    before = len(project.prompts)
    project.prompts = [p for p in project.prompts if p.id != args.id]
    if len(project.prompts) == before:
        return _die(f"no prompt with id '{args.id}'")
    _save(project)
    print(f"removed prompt '{args.id}'")
    return 0


# ---- competitor ---- #

def cmd_competitor_add(args) -> int:
    project = _load()
    if any(c.name.lower() == args.name.lower() for c in project.competitors):
        return _die(f"competitor '{args.name}' already exists")
    project.competitors.append(Competitor(
        name=args.name, aliases=list(args.alias or []), domains=list(args.domain or []),
    ))
    _save(project)
    print(f"added competitor '{args.name}'")
    return 0


def cmd_competitor_list(_args) -> int:
    project = _load()
    if not project.competitors:
        print("no competitors yet. add one: butter competitor add <name> --domain <domain>")
        return 0
    for c in project.competitors:
        print(f"{c.name}  domains={','.join(c.domains) or '-'}  aliases={','.join(c.aliases) or '-'}")
    return 0


def cmd_competitor_rm(args) -> int:
    project = _load()
    before = len(project.competitors)
    project.competitors = [c for c in project.competitors if c.name.lower() != args.name.lower()]
    if len(project.competitors) == before:
        return _die(f"no competitor named '{args.name}'")
    _save(project)
    print(f"removed competitor '{args.name}'")
    return 0


# ---- brand (aliases/domains on the project itself) ---- #

def cmd_brand(_args) -> int:
    project = _load()
    print(f"brand: {project.name}")
    print(f"  website: {project.website or '-'}")
    print(f"  aliases: {', '.join(project.aliases) or '-'}")
    print(f"  domains: {', '.join(project.domains) or '-'}")
    return 0


def cmd_brand_alias_add(args) -> int:
    project = _load()
    if args.alias.lower() in (a.lower() for a in project.aliases):
        return _die(f"alias '{args.alias}' already present")
    project.aliases.append(args.alias)
    _save(project)
    print(f"added alias '{args.alias}'")
    return 0


def cmd_brand_domain_add(args) -> int:
    project = _load()
    dom = args.domain.lower().removeprefix("www.")
    if dom in project.domains:
        return _die(f"domain '{dom}' already present")
    project.domains.append(dom)
    _save(project)
    print(f"added domain '{dom}'")
    return 0


# ---- run / report / batch ---- #

def cmd_run(args) -> int:
    project = _load()
    only = list(args.provider or [])
    try:
        providers = build_providers(project, only=only or None)
    except ValueError as e:
        return _die(str(e))

    n_runs = len(project.prompts) * len(providers) * args.repeats
    if n_runs == 0:
        return _die("no prompts to run — add one first: butter prompt add \"...\"")

    print(f"running {n_runs} answer(s) across "
          f"{', '.join(providers)} x {args.repeats} repeat(s) ...")

    def progress(done, total, provider, prompt_id, errored):
        if done == 1 or done % 10 == 0 or done == total:
            mark = "!" if errored else "."
            print(f"  {done}/{total} {provider} {prompt_id}{mark}")

    with _open_store() as store:
        batch_id = run_batch(
            store, project, providers, repeats=args.repeats, note=args.note,
            system=args.system, progress=progress,
        )
        metrics = compute_metrics(store, batch_id)

    print()
    print(f"batch {batch_id} complete")
    _print_report(metrics)
    return 0


def cmd_report(args) -> int:
    project = _load()
    with _open_store() as store:
        batch = store.latest_batch(project.id) if (args.latest or not args.batch) else store.get_batch(args.batch)
        if not batch:
            return _die("no batch found — run `butter run` first")
        metrics = compute_metrics(store, batch["id"])
    _print_report(metrics)
    return 0


def cmd_batch_list(_args) -> int:
    project = _load()
    with _open_store() as store:
        rows = store.conn.execute(
            "SELECT id, created_at, note, providers, repeats FROM batches WHERE project_id=? ORDER BY created_at DESC",
            (project.id,),
        ).fetchall()
    if not rows:
        print("no batches yet.")
        return 0
    for r in rows:
        note = f"  note={r['note']}" if r["note"] else ""
        print(f"{r['id']}  {r['created_at']}  providers={r['providers']} repeats={r['repeats']}{note}")
    return 0


# --------------------------------------------------------------------------- #
# report rendering
# --------------------------------------------------------------------------- #

def _pct(n: float) -> str:
    return f"{n * 100:.1f}%"


def _print_report(m: dict) -> None:
    t = m["totals"]
    print("=" * 60)
    print("REPORT")
    print("=" * 60)
    print(f"batch:      {m['batch']['id']}")
    print(f"answers:    {t['answers']} total / {t['answers_ok']} ok / {t['errors']} errors")
    print(f"providers:  {', '.join(t['providers'])}")
    print(f"prompts:    {t['prompts']}")
    print("-" * 60)
    print(f"visibility:      {_pct(m['visibility'])}  ({m['brand_mentions']}/{t['answers_ok']} answers mention the brand)")
    print(f"share of voice:  {_pct(m['share_of_voice'])}")
    print(f"avg position:    {m['avg_position'] if m['avg_position'] is not None else '-'}")
    print(f"sentiment:       {m['sentiment']}")
    print("-" * 60)

    if m["entity_mentions"]:
        print("top entities:")
        for ent, cnt in list(m["entity_mentions"].items())[:10]:
            print(f"  {ent:<24} {cnt}")
        print("-" * 60)

    print("by provider:")
    for p in m["per_provider"]:
        vis = (p["brand_mentions"] / p["runs"]) * 100 if p["runs"] else 0.0
        print(f"  {p['provider']:<16} runs={p['runs']:<3} mentions={p['brand_mentions']:<3} visibility={vis:.0f}%")

    if m["citations"]["total"]:
        print("-" * 60)
        print("citations:")
        cats = m["citations"]["by_category"]
        print(f"  total={m['citations']['total']}  by category={cats}")
        for d in m["citations"]["by_domain"][:8]:
            print(f"  {d['domain']:<28} {d['count']}  ({d['category']})")
    print("=" * 60)


# --------------------------------------------------------------------------- #
# parser wiring
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="butter",
        description="Butter — measure, explain and improve brand visibility in AI answers.",
    )
    p.add_argument("--version", action="version", version=f"butter {__version__}")
    sub = p.add_subparsers(dest="command", metavar="COMMAND")

    # version
    sub.add_parser("version", help="print version").set_defaults(func=cmd_version)

    # init
    sp = sub.add_parser("init", help="scaffold a brand project")
    sp.add_argument("name")
    sp.add_argument("--domain", help="primary domain, e.g. example.com")
    sp.add_argument("--website", help="full site URL")
    sp.add_argument("--industry", help="e.g. 'B2B SaaS'")
    sp.add_argument("--desc", help="one-line description")
    sp.set_defaults(func=cmd_init)

    # doctor / status / config / providers
    sub.add_parser("doctor", help="environment + config health check").set_defaults(func=cmd_doctor)
    sub.add_parser("status", help="project summary").set_defaults(func=cmd_status)
    sub.add_parser("config", help="print the project config").set_defaults(func=cmd_config)
    sub.add_parser("providers", help="list providers and key availability").set_defaults(func=cmd_providers)

    # prompt
    pp = sub.add_parser("prompt", help="manage tracked queries").add_subparsers(dest="sub", metavar="SUB")
    a = pp.add_parser("add", help="add a tracked query"); a.add_argument("text")
    a.add_argument("--intent", default="commercial", choices=["commercial", "informational", "comparative", "navigational"])
    a.add_argument("--tag", action="append", default=[]); a.set_defaults(func=cmd_prompt_add)
    pp.add_parser("list", help="list tracked queries").set_defaults(func=cmd_prompt_list)
    r = pp.add_parser("rm", help="remove a query by id"); r.add_argument("id"); r.set_defaults(func=cmd_prompt_rm)

    # competitor
    cp = sub.add_parser("competitor", help="manage competitors").add_subparsers(dest="sub", metavar="SUB")
    a = cp.add_parser("add", help="add a competitor"); a.add_argument("name")
    a.add_argument("--domain", action="append", default=[]); a.add_argument("--alias", action="append", default=[])
    a.set_defaults(func=cmd_competitor_add)
    cp.add_parser("list", help="list competitors").set_defaults(func=cmd_competitor_list)
    r = cp.add_parser("rm", help="remove a competitor"); r.add_argument("name"); r.set_defaults(func=cmd_competitor_rm)

    # brand
    bp = sub.add_parser("brand", help="view or edit the brand")
    bp.set_defaults(func=cmd_brand)
    bsub = bp.add_subparsers(dest="sub", metavar="SUB")
    a = bsub.add_parser("alias", help="manage aliases").add_subparsers(dest="sub2", metavar="SUB")
    aa = a.add_parser("add", help="add an alias"); aa.add_argument("alias"); aa.set_defaults(func=cmd_brand_alias_add)
    a.add_parser("list", help="list aliases").set_defaults(func=cmd_brand)
    d = bsub.add_parser("domain", help="manage domains").add_subparsers(dest="sub2", metavar="SUB")
    da = d.add_parser("add", help="add a domain"); da.add_argument("domain"); da.set_defaults(func=cmd_brand_domain_add)

    # run / report / batch
    rp = sub.add_parser("run", help="collect answers and compute metrics")
    rp.add_argument("--provider", action="append", default=[], help="restrict to a provider name")
    rp.add_argument("--repeats", type=_count_at_least_one, default=1)
    rp.add_argument("--note", default="")
    rp.add_argument("--system", help="system prompt override")
    rp.set_defaults(func=cmd_run)

    rep = sub.add_parser("report", help="print metrics for a batch")
    rep.add_argument("--latest", action="store_true", help="latest batch (default)")
    rep.add_argument("--batch", help="specific batch id")
    rep.set_defaults(func=cmd_report)

    bp = sub.add_parser("batch", help="list batches")
    bp.set_defaults(func=cmd_batch_list)
    bp.add_subparsers(dest="sub", metavar="SUB").add_parser("list", help="list batches").set_defaults(func=cmd_batch_list)

    # Engine commands — each engine module registers its own subcommands.
    for mod in (measure, experiments, research, entities, ax, crawl, recommend, execute, reporting, plugins, sched, api, mcp):
        mod.register(sub)
    for mod in (seen, geoscore, crawlers, aipolicy, presence, llmstxt, indexnow, referral):
        mod.register(sub)
    for mod in (plan, calibrate, commerce, publish, bandit, features, gsc, community):
        mod.register(sub)
    for mod in (genome, cluster, mutate, sampling, value, discovery, evaluate, judge, reliability, drift, forensics, entail, citgraph, facts, contradiction, freshness, gap, passage, narrative, intervene, validate, attribution):
        mod.register(sub)

    pipeline.register(sub)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 1
    return func(args)


if __name__ == "__main__":
    sys.exit(main())
