"""Engine 08 — Reporting & export. Owner: agent D.

Render metrics, entities, citations and recommendations to human-readable
formats. HTML for the reading room, Markdown, JSON and CSV for pipelines.

CLI (register under `sub`):
    butter export --type <report|entities|citations|recommendations> --format <html|markdown|json|csv>
"""
from __future__ import annotations

import csv
import html
import io
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from .config import ConfigError, load_project
from .db import Store, StoreError, _decode_json
from .engine import compute_metrics
from .models import Entity, Recommendation
from .recommend import load_recommendations

_EXT = {"html": "html", "markdown": "md", "json": "json", "csv": "csv"}


def _paths() -> tuple[Path, Path]:
    return (Path(os.environ.get("BUTTER_CONFIG", "butter.json")),
            Path(os.environ.get("BUTTER_DB", "butter.db")))


# --------------------------------------------------------------------------- #
# normalization
# --------------------------------------------------------------------------- #

def _is_metrics(obj) -> bool:
    return isinstance(obj, dict) and ("visibility" in obj or "totals" in obj)


def _to_row(x) -> dict:
    if isinstance(x, dict):
        return dict(x)
    if isinstance(x, Recommendation):
        return asdict(x)
    if isinstance(x, Entity):
        return {"id": x.id, "name": x.name, "kind": x.kind, "same_as": x.same_as}
    if hasattr(x, "__dataclass_fields__"):
        return asdict(x)
    return {"value": x}


def _as_rows(obj) -> list[dict]:
    if _is_metrics(obj):
        return [_flatten_metrics(obj)]
    if isinstance(obj, dict):
        return [dict(obj)]
    if isinstance(obj, (list, tuple)):
        return [_to_row(x) for x in obj]
    return [_to_row(obj)]


def _flatten_metrics(m: dict) -> dict:
    out: dict = {}
    for k, v in m.items():
        if k == "batch":
            out["batch_id"] = v.get("id", "") if isinstance(v, dict) else v
        elif k == "totals":
            for tk, tv in (v or {}).items():
                out[f"totals_{tk}"] = tv
        elif k == "citations":
            c = v or {}
            out["citations_total"] = c.get("total")
            out["citations_by_category"] = json.dumps(c.get("by_category") or {})
        elif isinstance(v, (dict, list)):
            out[k] = json.dumps(v)
        else:
            out[k] = v
    return out


def _fields(rows: list[dict]) -> list[str]:
    seen: list[str] = []
    for r in rows:
        for k in r:
            if k not in seen:
                seen.append(k)
    return seen


def _pct(n) -> str:
    try:
        return f"{float(n) * 100:.1f}%"
    except (TypeError, ValueError):
        return "-"


# --------------------------------------------------------------------------- #
# render entrypoint
# --------------------------------------------------------------------------- #

def render(obj, format: str = "markdown") -> str:
    fmt = (format or "markdown").lower()
    if fmt == "json":
        return render_json(obj)
    if fmt == "csv":
        return render_csv(obj)
    if fmt == "html":
        return render_html(obj)
    return render_markdown(obj)


def render_json(obj) -> str:
    if _is_metrics(obj):
        return json.dumps(obj, indent=2)
    if isinstance(obj, dict):
        return json.dumps(obj, indent=2)
    if isinstance(obj, (list, tuple)):
        return json.dumps([_to_row(x) for x in obj], indent=2)
    return json.dumps(_to_row(obj), indent=2)


def render_csv(obj) -> str:
    rows = _as_rows(obj)
    if not rows:
        return ""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=_fields(rows))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def render_markdown(obj) -> str:
    if _is_metrics(obj):
        return _metrics_markdown(obj)
    rows = _as_rows(obj)
    if not rows:
        return "_no data_\n"
    return _table_markdown(rows)


def render_html(obj) -> str:
    title = "Butter Report"
    if _is_metrics(obj):
        body = _metrics_html(obj)
    else:
        rows = _as_rows(obj)
        body = _table_html(rows) if rows else "<p>no data</p>"
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n</head>\n"
        '<body style="margin:0;padding:32px;background:#f6f7f9;color:#1a1d23;'
        'font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;line-height:1.5;">\n'
        '<div style="max-width:960px;margin:0 auto;">\n'
        f'<h1 style="font-size:24px;margin:0 0 24px;">{html.escape(title)}</h1>\n'
        f"{body}\n</div>\n</body>\n</html>\n"
    )


# --------------------------------------------------------------------------- #
# markdown + html fragments
# --------------------------------------------------------------------------- #

def _metrics_markdown(m: dict) -> str:
    t = m.get("totals") or {}
    batch = m.get("batch")
    batch_id = batch.get("id", "-") if isinstance(batch, dict) else (batch or "-")
    lines = ["# Report", ""]
    lines.append(f"- batch: {batch_id}")
    lines.append(f"- answers: {t.get('answers')} total / {t.get('answers_ok')} ok / "
                 f"{t.get('errors')} errors")
    lines.append(f"- visibility: {_pct(m.get('visibility', 0))}")
    lines.append(f"- share of voice: {_pct(m.get('share_of_voice', 0))}")
    pos = m.get("avg_position")
    lines.append(f"- avg position: {pos if pos is not None else '-'}")
    lines.append("")
    if m.get("entity_mentions"):
        lines.append("## entities")
        lines.append("")
        for ent, cnt in list(m["entity_mentions"].items())[:20]:
            lines.append(f"- {ent}: {cnt}")
        lines.append("")
    by_domain = (m.get("citations") or {}).get("by_domain") or []
    if by_domain:
        lines.append("## citations by domain")
        lines.append("")
        for d in by_domain[:20]:
            lines.append(f"- {d.get('domain')}: {d.get('count')} ({d.get('category')})")
        lines.append("")
    return "\n".join(lines) + "\n"


def _table_markdown(rows: list[dict]) -> str:
    fields = _fields(rows)
    header = "| " + " | ".join(fields) + " |"
    sep = "|" + "|".join(["---"] * len(fields)) + "|"
    lines = [header, sep]
    for r in rows:
        cells = []
        for f in fields:
            v = r.get(f, "")
            if isinstance(v, (dict, list)):
                v = json.dumps(v)
            cells.append(str(v).replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _metrics_html(m: dict) -> str:
    t = m.get("totals") or {}
    cards = [
        ("visibility", _pct(m.get("visibility", 0))),
        ("share of voice", _pct(m.get("share_of_voice", 0))),
        ("avg position", str(m.get("avg_position")) if m.get("avg_position") is not None else "-"),
        ("answers", f"{t.get('answers_ok', 0)}/{t.get('answers', 0)}"),
    ]
    cards_html = "".join(
        '<div style="flex:1;min-width:140px;background:#fff;border:1px solid #e3e6ea;'
        'border-radius:8px;padding:16px;margin:8px;">'
        '<div style="font-size:12px;color:#6b7280;text-transform:uppercase;letter-spacing:.5px;">'
        f"{html.escape(label)}</div>"
        f'<div style="font-size:28px;font-weight:600;color:#111827;">{html.escape(val)}</div></div>'
        for label, val in cards
    )
    parts = [f'<div style="display:flex;flex-wrap:wrap;margin:-8px;">{cards_html}</div>']
    if m.get("entity_mentions"):
        rows = [{"entity": e, "mentions": c} for e, c in m["entity_mentions"].items()]
        parts.append("<h2>Entities</h2>")
        parts.append(_table_html(rows))
    by_domain = (m.get("citations") or {}).get("by_domain") or []
    if by_domain:
        parts.append("<h2>Citations by domain</h2>")
        parts.append(_table_html(by_domain))
    return "".join(parts)


def _table_html(rows: list[dict]) -> str:
    fields = _fields(rows)
    head = "".join(
        f"<th style='text-align:left;padding:8px 10px;border-bottom:2px solid #e3e6ea;'>"
        f"{html.escape(str(f))}</th>" for f in fields
    )
    body = ""
    for r in rows:
        tds = ""
        for f in fields:
            v = r.get(f, "")
            if isinstance(v, (dict, list)):
                v = json.dumps(v)
            tds += (f"<td style='padding:8px 10px;border-bottom:1px solid #eef0f3;'>"
                    f"{html.escape(str(v))}</td>")
        body += f"<tr>{tds}</tr>"
    return ('<table style="width:100%;border-collapse:collapse;background:#fff;'
            'border:1px solid #e3e6ea;border-radius:8px;overflow:hidden;">'
            f'<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>')


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _load_entities(store: Store, project_id: str) -> list[dict]:
    rows = store.query("SELECT * FROM entities WHERE project_id=?", (project_id,))
    out: list[dict] = []
    for r in rows:
        d = dict(r)
        try:
            d["same_as"] = _decode_json(
                d.get("same_as_json") or "[]", f"entity {d.get('id')!r} same_as")
        except StoreError as e:
            print(f"warning: {e} — skipping", file=sys.stderr)
            continue
        out.append(d)
    return out


def _load_citations(store: Store, project_id: str, metrics: dict | None) -> list[dict]:
    by_domain = (metrics or {}).get("citations", {}).get("by_domain") or []
    if by_domain:
        return by_domain
    rows = store.query(
        "SELECT c.url, c.domain, c.category FROM citations c "
        "JOIN answers a ON a.id=c.answer_id JOIN batches b ON b.id=a.batch_id "
        "WHERE b.project_id=? ORDER BY c.id", (project_id,),
    )
    return [dict(r) for r in rows]


def cmd_export(args) -> int:
    cfg, db = _paths()
    try:
        project = load_project(cfg)
    except (ConfigError, json.JSONDecodeError, OSError) as e:
        print(f"error: could not load {cfg}: {e}", file=sys.stderr)
        return 1
    fmt = args.format
    ext = _EXT.get(fmt, fmt)
    out_path = args.out or f"butter-export.{ext}"

    with Store(db) as store:
        if args.type == "report":
            batch = store.latest_batch(project.id)
            if not batch:
                print("error: no batch found — run `butter run` first.", file=sys.stderr)
                return 1
            obj = compute_metrics(store, batch["id"])
        elif args.type == "entities":
            obj = _load_entities(store, project.id)
            if not obj:
                batch = store.latest_batch(project.id)
                m = compute_metrics(store, batch["id"]) if batch else {}
                obj = [{"entity": e, "mentions": c}
                       for e, c in (m.get("entity_mentions") or {}).items()]
        elif args.type == "citations":
            batch = store.latest_batch(project.id)
            m = compute_metrics(store, batch["id"]) if batch else {}
            obj = _load_citations(store, project.id, m)
        elif args.type == "recommendations":
            obj = load_recommendations(store, project.id)
        else:
            print(f"error: unknown --type '{args.type}'", file=sys.stderr)
            return 1

    text = render(obj, fmt)
    Path(out_path).write_text(text, encoding="utf-8")
    print(out_path)
    return 0


def register(sub) -> None:
    p = sub.add_parser("export", help="render metrics/entities/citations/recommendations")
    p.add_argument("--type", default="report",
                   choices=["report", "entities", "citations", "recommendations"])
    p.add_argument("--format", default="html",
                   choices=["html", "markdown", "json", "csv"])
    p.add_argument("--out", default="", help="output path (default butter-export.<ext>)")
    p.set_defaults(func=cmd_export)
