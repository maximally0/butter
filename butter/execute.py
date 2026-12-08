"""Engine 07 — Agentic execution. Owner: agent D.

Approval-gated changes: task decomposition, diff generation, GitHub integration,
execution tracking, rollback, post-execution validation. No agent modifies a
production site without explicit authorization. Every execution has a task id,
evidence, a proposed diff, an approval state, logs, a result and a rollback.

CLI (register under `sub`):
    butter execute plan|inspect|approve|run|status|rollback
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from .config import load_project
from .db import Store, now_iso
from .models import Action, Recommendation
from .recommend import load_recommendations, to_recommendation


class ExecutionError(RuntimeError):
    """Raised when an action cannot be applied (e.g. not approved)."""


def _paths() -> tuple[Path, Path]:
    return (Path(os.environ.get("BUTTER_CONFIG", "butter.json")),
            Path(os.environ.get("BUTTER_DB", "butter.db")))


# --------------------------------------------------------------------------- #
# diff generation
# --------------------------------------------------------------------------- #

def _evidence_value(rec: Recommendation, key: str, default: str = "") -> str:
    for ev in getattr(rec, "evidence", None) or []:
        if key in ev:
            return ev[key]
    return default


def _diff_for(rec: Recommendation) -> dict:
    brand = _evidence_value(rec, "brand") or "Example Brand"
    slug = rec.id.removeprefix("rec_") if rec.id.startswith("rec_") else rec.id
    if rec.kind in ("schema", "entity"):
        jsonld = {
            "@context": "https://schema.org",
            "@type": "Organization",
            "name": brand,
            "url": _evidence_value(rec, "website") or "",
        }
        return {
            "operation": "write",
            "path": f"butter-output/schema-{slug}.json",
            "content": json.dumps(jsonld, indent=2) + "\n",
            "description": f"Add Organization JSON-LD for {brand}",
        }
    return {
        "operation": "write",
        "path": f"butter-output/{rec.kind}-{slug}.md",
        "content": f"# {rec.title}\n\n{rec.proposed_change}\n",
        "description": rec.proposed_change,
    }


def action_from_recommendation(rec: Recommendation) -> Action:
    slug = rec.id.removeprefix("rec_") if rec.id.startswith("rec_") else rec.id
    return Action(
        id=f"act_{slug}",
        title=rec.title,
        recommendation_id=rec.id,
        diff=_diff_for(rec),
        status="proposed",
        approved_by=None,
    )


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #

def save_action(store: Store, project_id: str, action: Action) -> None:
    store.execute(
        "INSERT INTO actions(id,project_id,recommendation_id,title,diff_json,status,approved_by) "
        "VALUES(?,?,?,?,?,?,?) "
        "ON CONFLICT(id) DO UPDATE SET project_id=excluded.project_id, "
        "recommendation_id=excluded.recommendation_id, title=excluded.title, "
        "diff_json=excluded.diff_json, status=excluded.status, approved_by=excluded.approved_by",
        (action.id, project_id, action.recommendation_id, action.title,
         json.dumps(action.diff), action.status, action.approved_by),
    )


def load_action(store: Store, action_id: str) -> dict | None:
    rows = store.query("SELECT * FROM actions WHERE id=?", (action_id,))
    if not rows:
        return None
    d = dict(rows[0])
    d["diff"] = json.loads(d.get("diff_json") or "{}")
    return d


def list_actions(store: Store, project_id: str | None = None) -> list[dict]:
    sql = "SELECT * FROM actions"
    params: tuple = ()
    if project_id:
        sql += " WHERE project_id=?"
        params = (project_id,)
    sql += " ORDER BY id"
    rows = store.query(sql, params)
    out: list[dict] = []
    for r in rows:
        d = dict(r)
        d["diff"] = json.loads(d.get("diff_json") or "{}")
        out.append(d)
    return out


def _audit(store: Store, project_id: str, actor: str | None, action_name: str,
           object_type: str, object_id: str, before=None, after=None) -> None:
    store.execute(
        "INSERT INTO audit_logs(project_id,actor,action,object_type,object_id,"
        "before_json,after_json,at) VALUES(?,?,?,?,?,?,?,?)",
        (project_id, actor or "", action_name, object_type, object_id,
         json.dumps(before) if before is not None else None,
         json.dumps(after) if after is not None else None, now_iso()),
    )


def _latest_execution(store: Store, action_id: str) -> str:
    rows = store.query(
        "SELECT id FROM executions WHERE action_id=? ORDER BY started_at DESC LIMIT 1",
        (action_id,),
    )
    return rows[0]["id"] if rows else ""


# --------------------------------------------------------------------------- #
# approval
# --------------------------------------------------------------------------- #

def approve(store: Store, action: Action, approved_by: str, project_id: str = "") -> Action:
    action.status = "approved"
    action.approved_by = approved_by
    save_action(store, project_id, action)
    _audit(store, project_id, approved_by, "approve", "action", action.id,
           before={"status": "proposed"}, after={"status": "approved"})
    return action


# --------------------------------------------------------------------------- #
# file + git helpers
# --------------------------------------------------------------------------- #

def _resolve_path(action: Action, cwd) -> Path:
    """Resolve a diff path, always confined to the project dir `cwd`.

    Both relative and absolute paths must resolve inside `base`; approval
    gates *whether* a write happens, not *where* it may land.
    """
    path = action.diff.get("path") or action.diff.get("file") or "butter-output/change.txt"
    base = (Path(cwd) if cwd else Path(os.getcwd())).resolve()
    p = Path(path)
    resolved = p.resolve() if p.is_absolute() else (base / p).resolve()
    try:
        resolved.relative_to(base)
    except ValueError:
        raise ExecutionError(
            f"refusing path outside project dir: {path!r} (resolved to {resolved})")
    return resolved


def _backup_path(path: Path) -> Path:
    return path.with_name(path.name + ".butter.bak")


def _has_remote(cwd) -> tuple[bool, str]:
    base = Path(cwd) if cwd else Path(os.getcwd())
    r = subprocess.run(["git", "remote"], cwd=str(base), capture_output=True, text=True)
    if r.returncode != 0:
        return False, (r.stderr or "not a git repository").strip()
    return bool(r.stdout.strip()), r.stdout.strip()


def _git_commit_push(cwd, message: str) -> tuple[bool, str]:
    base = Path(cwd) if cwd else Path(os.getcwd())
    steps = [["git", "add", "-A"], ["git", "commit", "-m", message], ["git", "push"]]
    outputs: list[str] = []
    for cmd in steps:
        r = subprocess.run(cmd, cwd=str(base), capture_output=True, text=True)
        outputs.append((cmd[1] if len(cmd) > 1 else cmd[0]) + ": " + (r.stdout + r.stderr).strip())
        if r.returncode != 0:
            return False, "\n".join(outputs)
    return True, "\n".join(outputs)


# --------------------------------------------------------------------------- #
# apply / rollback
# --------------------------------------------------------------------------- #

def execute_run(store: Store, action: Action, dry_run: bool = True,
                cwd=None, actor: str | None = None, project_id: str = "") -> dict:
    """Apply an approved action's diff. Refuses unless status == 'approved'."""
    if action.status != "approved":
        raise ExecutionError(f"action {action.id} is not approved (status={action.status})")

    path = _resolve_path(action, cwd)
    backup = _backup_path(path)
    content = action.diff.get("content", "")

    if dry_run:
        return {
            "action_id": action.id, "status": "dry_run", "dry_run": True,
            "path": str(path), "backup": None, "execution_id": None,
            "verified": False, "git": {"attempted": False, "ok": False, "output": ""},
        }

    execution_id = f"exec_{uuid.uuid4().hex[:12]}"
    started = now_iso()

    path.parent.mkdir(parents=True, exist_ok=True)
    before = path.read_text(encoding="utf-8") if path.exists() else None
    if path.exists():
        shutil.copy2(path, backup)
    path.write_text(content, encoding="utf-8")

    try:
        verified = path.read_text(encoding="utf-8") == content
    except Exception:
        verified = False

    action.status = "applied"
    save_action(store, project_id, action)
    store.execute("UPDATE actions SET applied_at=? WHERE id=?", (started, action.id))

    git = {"attempted": False, "ok": False, "output": ""}
    try:
        has_remote, remote_out = _has_remote(cwd)
        git["attempted"] = has_remote
        if has_remote:
            ok, out = _git_commit_push(cwd, f"butter: apply {action.id} — {action.title}")
            git["ok"] = ok
            git["output"] = out
        else:
            git["output"] = remote_out
    except Exception as e:  # git may be absent or misconfigured — never fatal
        git["output"] = f"git error: {e}"

    logs = {"steps": ["approval-checked", "backup", "write", "verify"],
            "verified": verified, "git": git}
    store.execute(
        "INSERT INTO executions(id,action_id,status,logs_json,started_at,finished_at) "
        "VALUES(?,?,?,?,?,?)",
        (execution_id, action.id, "applied", json.dumps(logs), started, now_iso()),
    )
    _audit(store, project_id, actor, "apply", "action", action.id,
           before={"content": before}, after={"content": content})

    return {
        "action_id": action.id, "status": "applied", "dry_run": False,
        "path": str(path), "backup": str(backup) if backup.exists() else None,
        "execution_id": execution_id, "verified": verified, "git": git,
    }


def rollback(store: Store, action: Action, cwd=None,
             actor: str | None = None, project_id: str = "") -> dict:
    if action.status != "applied":
        raise ExecutionError(
            f"action {action.id} is not applied (status={action.status}); "
            "nothing to roll back")
    path = _resolve_path(action, cwd)
    backup = _backup_path(path)
    if backup.exists():
        shutil.copy2(backup, path)
        outcome = "restored"
    elif path.exists():
        path.unlink()
        outcome = "removed"
    else:
        # No backup and no file: report honestly, leave the action untouched.
        return {"action_id": action.id, "status": action.status,
                "outcome": "nothing-to-do", "path": str(path)}

    exec_id = _latest_execution(store, action.id)
    store.execute(
        "INSERT INTO rollbacks(id,execution_id,status,at) VALUES(?,?,?,?)",
        (f"rb_{uuid.uuid4().hex[:12]}", exec_id, outcome, now_iso()),
    )
    action.status = "rolled_back"
    save_action(store, project_id, action)
    _audit(store, project_id, actor, "rollback", "action", action.id,
           before={"status": "applied"}, after={"status": "rolled_back"})
    return {"action_id": action.id, "status": "rolled_back",
            "outcome": outcome, "path": str(path)}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _action_from_row(row: dict) -> Action:
    return Action(id=row["id"], title=row["title"],
                  recommendation_id=row.get("recommendation_id"),
                  diff=row.get("diff") or {}, status=row.get("status") or "proposed",
                  approved_by=row.get("approved_by"))


def _die(msg: str, code: int = 1) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return code


def cmd_plan(args) -> int:
    cfg, db = _paths()
    project = load_project(cfg)
    with Store(db) as store:
        recs = load_recommendations(store, project.id)
        existing = {a["recommendation_id"] for a in list_actions(store, project.id)}
        created: list[Action] = []
        for rec in recs:
            if rec["id"] in existing:
                continue
            action = action_from_recommendation(to_recommendation(rec))
            save_action(store, project.id, action)
            created.append(action)
    if not created:
        print("no new actions — all recommendations already planned.")
        return 0
    print(f"planned {len(created)} action(s):")
    for a in created:
        print(f"  {a.id}  [{a.status}]  {a.title}")
    return 0


def cmd_inspect(args) -> int:
    cfg, db = _paths()
    with Store(db) as store:
        row = load_action(store, args.id)
    if not row:
        return _die(f"no action '{args.id}'")
    if getattr(args, "json", False):
        print(json.dumps(row, indent=2))
        return 0
    print(f"action: {row['id']}")
    print(f"  title:    {row['title']}")
    print(f"  status:   {row['status']}")
    print(f"  approved: {row['approved_by'] or '-'}")
    print(f"  rec:      {row['recommendation_id'] or '-'}")
    print("  diff:")
    print(json.dumps(row['diff'], indent=2))
    return 0


def cmd_approve(args) -> int:
    cfg, db = _paths()
    project = load_project(cfg)
    actor = args.by or os.environ.get("BUTTER_ACTOR") or "cli"
    with Store(db) as store:
        row = load_action(store, args.id)
        if not row:
            return _die(f"no action '{args.id}'")
        action = approve(store, _action_from_row(row), actor, project.id)
    print(f"approved {action.id} by {actor}")
    return 0


def cmd_run(args) -> int:
    cfg, db = _paths()
    project = load_project(cfg)
    with Store(db) as store:
        row = load_action(store, args.id)
        if not row:
            return _die(f"no action '{args.id}'")
        action = _action_from_row(row)
        try:
            result = execute_run(store, action, dry_run=args.dry_run, cwd=Path.cwd(),
                                 actor=os.environ.get("BUTTER_ACTOR"), project_id=project.id)
        except ExecutionError as e:
            return _die(str(e))
    if args.dry_run:
        print(f"dry-run: {result['path']} would be written (status={action.status})")
    else:
        print(f"applied {result['action_id']} -> {result['path']} "
              f"(verified={result['verified']})")
        if result["git"]["attempted"]:
            state = "ok" if result["git"]["ok"] else "failed"
            print(f"git: {state}")
            print(result["git"]["output"])
    return 0


def cmd_status(args) -> int:
    cfg, db = _paths()
    project = load_project(cfg)
    with Store(db) as store:
        actions = list_actions(store, project.id)
    if args.json:
        print(json.dumps(actions, indent=2))
        return 0
    if not actions:
        print("no actions yet — run `butter execute plan`.")
        return 0
    for a in actions:
        print(f"{a['id']:<24} {a['status']:<12} "
              f"approved_by={a['approved_by'] or '-'}  {a['title']}")
    return 0


def cmd_rollback(args) -> int:
    cfg, db = _paths()
    project = load_project(cfg)
    with Store(db) as store:
        row = load_action(store, args.id)
        if not row:
            return _die(f"no action '{args.id}'")
        try:
            result = rollback(store, _action_from_row(row), cwd=Path.cwd(),
                              actor=os.environ.get("BUTTER_ACTOR"), project_id=project.id)
        except ExecutionError as e:
            return _die(str(e))
    print(f"rolled back {result['action_id']} ({result['outcome']}) -> {result['path']}")
    return 0


def register(sub) -> None:
    p = sub.add_parser("execute", help="approval-gated execution")
    sp = p.add_subparsers(dest="sub", metavar="SUB")

    sp.add_parser("plan", help="create actions from recommendations").set_defaults(func=cmd_plan)

    i = sp.add_parser("inspect", help="inspect an action")
    i.add_argument("id")
    i.add_argument("--json", action="store_true")
    i.set_defaults(func=cmd_inspect)

    a = sp.add_parser("approve", help="approve an action")
    a.add_argument("id")
    a.add_argument("--by", default="")
    a.set_defaults(func=cmd_approve)

    r = sp.add_parser("run", help="apply an approved action")
    r.add_argument("id")
    r.add_argument("--dry-run", action="store_true")
    r.set_defaults(func=cmd_run)

    s = sp.add_parser("status", help="list actions")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_status)

    rb = sp.add_parser("rollback", help="roll an action back")
    rb.add_argument("id")
    rb.set_defaults(func=cmd_rollback)
