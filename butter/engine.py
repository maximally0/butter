"""Orchestration: collect answers, analyze them, persist, and aggregate metrics."""
from __future__ import annotations

import uuid
from collections import defaultdict

from .analyze import analyze_answer
from .config import project_to_dict
from .db import Store
from .models import BrandProject
from .providers.base import Provider


def new_batch_id() -> str:
    return "run_" + uuid.uuid4().hex[:12]


def ensure_project(store: Store, project: BrandProject) -> None:
    store.upsert_project(project.id, project.name, project_to_dict(project))


def run_batch(store: Store, project: BrandProject, providers: dict[str, Provider],
              repeats: int = 1, note: str = "", system: str | None = None,
              progress=None, max_retries: int = 2, max_workers: int = 1) -> str:
    """Execute every prompt on every provider `repeats` times. Returns batch id.

    Transient provider errors are retried with exponential backoff
    (`max_retries`, 0.5s * 2**attempt). Use `max_workers > 1` for concurrent
    live runs; the default of 1 preserves the historical sequential order
    (and deterministic mock results). Mock-only smoke tests stay offline.

    Threading model: worker threads run `provider.query` only. All SQLite
    writes (`store.add_*`) happen on the calling thread after the pool
    joins, because a sqlite3 connection must not cross threads.
    """
    import time as _time
    from concurrent.futures import ThreadPoolExecutor as _Pool
    max_retries = max(0, int(max_retries))
    max_workers = max(1, min(int(max_workers), 16))
    ensure_project(store, project)
    batch_id = new_batch_id()
    store.create_batch(batch_id, project.id, list(providers.keys()), repeats, note)

    jobs = [(prompt, pname, provider)
            for prompt in project.prompts
            for pname, provider in providers.items()
            for _ in range(repeats)]
    total = len(jobs)
    done = 0

    def _query_once(prompt, provider):
        last = None
        for attempt in range(max_retries + 1):
            resp = provider.query(prompt.text, system=system)
            if not resp.error:
                return resp
            last = resp
            if attempt < max_retries:
                _time.sleep(0.5 * (2 ** attempt))
        return last

    def _run_one(job):
        prompt, pname, provider = job
        resp = _query_once(prompt, provider)
        return (prompt, pname, provider, resp)

    if max_workers <= 1:
        results = [_run_one(j) for j in jobs]
    else:
        # ThreadPool.map preserves input order, so batch order stays deterministic.
        with _Pool(max_workers=max_workers) as pool:
            results = list(pool.map(_run_one, jobs))

    for prompt, pname, provider, resp in results:
        answer_id = store.add_answer(
            batch_id=batch_id,
            prompt_id=prompt.id,
            prompt_text=prompt.text,
            provider=pname,
            model=resp.model,
            text=resp.text or "",
            citations=resp.citations,
            raw=resp.raw,
            latency_ms=resp.latency_ms,
            error=resp.error,
        )
        if not resp.error:
            result = analyze_answer(resp.text or "", resp.citations, project)
            store.add_mentions(answer_id, result.mentions)
            store.add_citations(answer_id, result.citations)
        done += 1
        if progress:
            progress(done, total, pname, prompt.id, bool(resp.error))
    return batch_id


def compute_metrics(store: Store, batch_id: str) -> dict:
    """Derive the dashboard metrics for a batch, entirely from stored rows."""
    batch = store.get_batch(batch_id)
    if not batch:
        raise ValueError(f"no such batch: {batch_id}")
    answers = store.answers_for_batch(batch_id)
    ok = [a for a in answers if not a.get("error")]
    total = len(ok)

    rows = store.conn.execute(
        "SELECT a.id, a.provider, a.prompt_id, a.prompt_text, a.text, "
        "m.entity, m.is_brand, m.position, m.sentiment, m.count "
        "FROM answers a LEFT JOIN mentions m ON m.answer_id=a.id "
        "WHERE a.batch_id=? AND a.error IS NULL",
        (batch_id,),
    ).fetchall()

    by_answer: dict[int, dict] = {}
    for r in rows:
        a = by_answer.setdefault(r["id"], {
            "id": r["id"], "provider": r["provider"],
            "prompt_id": r["prompt_id"], "prompt_text": r["prompt_text"],
            "mentions": [],
        })
        if r["entity"]:
            a["mentions"].append({
                "entity": r["entity"], "is_brand": bool(r["is_brand"]),
                "position": r["position"], "sentiment": r["sentiment"],
                "count": r["count"],
            })

    brand_hits = 0
    sentiment_counts = defaultdict(int)
    positions: list[int] = []
    entity_mentions: dict[str, int] = defaultdict(int)
    per_prompt: dict[str, dict] = {}
    per_provider: dict[str, dict] = {}

    for a in by_answer.values():
        pp = per_prompt.setdefault(a["prompt_id"], {
            "prompt_id": a["prompt_id"], "prompt_text": a["prompt_text"],
            "runs": 0, "brand_mentions": 0, "positions": [],
        })
        pv = per_provider.setdefault(a["provider"], {
            "provider": a["provider"], "runs": 0, "brand_mentions": 0,
        })
        pp["runs"] += 1
        pv["runs"] += 1
        brand = next((m for m in a["mentions"] if m["is_brand"]), None)
        for m in a["mentions"]:
            entity_mentions[m["entity"]] += m["count"]
        if brand:
            brand_hits += 1
            pp["brand_mentions"] += 1
            pv["brand_mentions"] += 1
            sentiment_counts[brand["sentiment"]] += 1
            if brand["position"]:
                positions.append(brand["position"])
                pp["positions"].append(brand["position"])

    # Citations rolled up by domain + category.
    cit_rows = store.conn.execute(
        "SELECT c.domain, c.category, c.url, c.answer_id FROM citations c "
        "JOIN answers a ON a.id=c.answer_id WHERE a.batch_id=?", (batch_id,)
    ).fetchall()
    domain_counts: dict[str, dict] = {}
    category_counts: dict[str, int] = defaultdict(int)
    for r in cit_rows:
        d = domain_counts.setdefault(r["domain"], {
            "domain": r["domain"], "category": r["category"], "count": 0,
        })
        d["count"] += 1
        category_counts[r["category"] or "other"] += 1

    # Share of voice (mention-level, consistent units): brand mention counts /
    # all company (brand + competitor) mention counts in this batch.
    brand_mention_counts = 0
    for a in by_answer.values():
        for m in a["mentions"]:
            if m["is_brand"]:
                brand_mention_counts += m.get("count", 1) or 1
    sov_total = sum(entity_mentions.values()) or 0

    return {
        "batch": batch,
        "totals": {
            "answers": len(answers),
            "answers_ok": total,
            "errors": len(answers) - total,
            "prompts": len(per_prompt),
            "providers": sorted(per_provider.keys()),
        },
        "visibility": round(brand_hits / total, 4) if total else 0.0,
        "brand_mentions": brand_hits,
        "avg_position": round(sum(positions) / len(positions), 2) if positions else None,
        "sentiment": dict(sentiment_counts),
        "share_of_voice": round(
            (brand_mention_counts / sov_total) if sov_total else 0.0, 4),
        "brand_mention_counts": brand_mention_counts,
        "company_mention_counts": sov_total,
        "entity_mentions": dict(sorted(entity_mentions.items(), key=lambda x: -x[1])),
        "per_prompt": sorted(per_prompt.values(), key=lambda x: x["prompt_id"]),
        "per_provider": sorted(per_provider.values(), key=lambda x: x["provider"]),
        "citations": {
            "by_domain": sorted(domain_counts.values(), key=lambda x: -x["count"]),
            "by_category": dict(category_counts),
            "total": len(cit_rows),
        },
    }


def project_competitors(store: Store, batch_id: str) -> list:
    from .config import project_from_dict
    batch = store.get_batch(batch_id)
    data = store.get_project(batch["project_id"]) if batch else None
    if not data:
        return []
    return project_from_dict(data).competitors
