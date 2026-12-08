"""Engine 08 — MCP server (stdio JSON-RPC). Owner: orchestrator.

Exposes the engine to MCP clients (Claude Desktop, ChatGPT, Hermes) over
newline-delimited JSON-RPC on stdio. Serve with `butter mcp serve`.

Tools: list_brands, get_visibility, get_status. New tools are cheap to add —
extend `_tools` and `_call`.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from .config import load_project
from .db import Store
from .engine import compute_metrics


def _paths():
    return Path(os.environ.get("BUTTER_CONFIG", "butter.json")), Path(os.environ.get("BUTTER_DB", "butter.db"))


def _visibility() -> dict:
    cfg, db = _paths()
    project = load_project(cfg)
    with Store(db) as store:
        batch = store.latest_batch(project.id)
        if not batch:
            return {"visibility": None, "n": 0, "note": "no batches yet — run `butter run`"}
        m = compute_metrics(store, batch["id"])
        return {
            "visibility": m["visibility"],
            "share_of_voice": m["share_of_voice"],
            "avg_position": m["avg_position"],
            "sentiment": m["sentiment"],
            "n": m["totals"]["answers_ok"],
        }


def _tools() -> list:
    empty = {"type": "object", "properties": {}}
    return [
        {"name": "list_brands", "description": "List the configured brand(s)", "inputSchema": empty},
        {"name": "get_visibility", "description": "Latest visibility metrics", "inputSchema": empty},
        {"name": "get_status", "description": "Engine status", "inputSchema": empty},
    ]


def _call(name: str, _args: dict) -> dict:
    cfg, _db = _paths()
    project = load_project(cfg)
    if name == "list_brands":
        return {"brands": [{"id": project.id, "name": project.name, "domain": project.website}]}
    if name == "get_visibility":
        return _visibility()
    if name == "get_status":
        return {"project": project.name, "providers": list(project.providers.keys())}
    return {"error": f"unknown tool {name}"}


def _respond(msg: dict) -> None:
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def cmd_mcp_serve(_args) -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        mid = req.get("id")
        method = req.get("method")
        if method == "initialize":
            _respond({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "butter", "version": "0.1.0"},
            }})
        elif method == "notifications/initialized":
            pass
        elif method == "tools/list":
            _respond({"jsonrpc": "2.0", "id": mid, "result": {"tools": _tools()}})
        elif method == "tools/call":
            params = req.get("params") or {}
            try:
                result = _call(params.get("name"), params.get("arguments") or {})
            except Exception as e:
                _respond({"jsonrpc": "2.0", "id": mid,
                          "error": {"code": -32603, "message": f"internal error: {e}"}})
                continue
            _respond({"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": json.dumps(result)}],
            }})
        else:
            _respond({"jsonrpc": "2.0", "id": mid,
                      "error": {"code": -32601, "message": f"method not found: {method}"}})
    return 0


def register(sub) -> None:
    p = sub.add_parser("mcp", help="developer platform")
    sp = p.add_subparsers(dest="sub", metavar="SUB")
    sp.add_parser("serve", help="run the MCP server over stdio").set_defaults(func=cmd_mcp_serve)
