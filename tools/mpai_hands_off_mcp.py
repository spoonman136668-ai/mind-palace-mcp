#!/usr/bin/env python3
"""Hands-Off MCP stdio Server for Mind-Palace (Read-Only Default + Opt-In Auto-Admit).

Provides a token-efficient, cross-platform MCP stdio server over any `--vault-dir`:
  - Default (read-only):
      * `mindpalace_brief`       : One-shot token-budgeted BM25 extractive brief (~200-300 tok).
      * `mindpalace_search`      : Stage-1 compact BM25 stubs (80-char, dense wire text).
      * `mindpalace_get_records` : Stage-2 field-projected expansion (`include_refs=False` default,
                                   optional `query` extractive sentence windowing).
      * `mindpalace_status`      : Vault counts and dedupe index summary.
  - With `--enable-hands-off-write` (and optional `--profile strict|personal`):
      * `mindpalace_propose_memory` : 3-tier autonomous admission + snapshot rebuild.
      * `mindpalace_undo_memory`    : 1-command revert of any `auto_admitted` record.
      * `mindpalace_quarantine`     : List, approve, or dismiss quarantined proposals.

Zero paid model calls, zero external dependencies, pure Python stdlib.
"""
from __future__ import annotations

import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mpai_hands_off_intake import (
    HandsOffIntakeError,
    VALID_PROFILES,
    _load_records_container,
    approve_quarantine_entry,
    dismiss_quarantine_entry,
    init_clean_vault,
    list_quarantine,
    load_dedupe_index,
    process_hands_off_proposal,
    undo_auto_admitted_record,
)
from mpai_retrieval_engine import (
    bm25_search_vault,
    build_query_brief,
    format_records_wire_text,
    format_search_wire_text,
    get_records_by_ids,
)
from mpai_snapshot_builder import rebuild_vault_snapshots

PROTOCOL = "2025-06-18"
SUPPORTED_PROTOCOLS = {PROTOCOL, "2025-03-26"}

READONLY_TOOLS = [
    {
        "name": "mindpalace_status",
        "description": "Return read-only status of the Mind-Palace vault (record counts, projects, dedupe index).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "mindpalace_brief",
        "description": (
            "Preferred 1-shot lookup: returns a deduplicated, BM25-ranked extractive brief packed "
            "under a hard token budget (default 300 tokens) with superseded records excluded."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "project": {"type": "string"},
                "max_tokens": {"type": "integer", "minimum": 64, "maximum": 4000},
                "include_refs": {"type": "boolean"},
                "include_superseded": {"type": "boolean"},
                "since_unix": {"type": "integer", "minimum": 0},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "mindpalace_search",
        "description": (
            "Stage-1 BM25 search returning ultra-compact 80-char stubs (excludes superseded records). "
            "Follow up with mindpalace_get_records only for the 1-2 IDs you need expanded."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "project": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                "detail": {"type": "string", "enum": ["compact", "full"]},
                "max_tokens": {"type": "integer", "minimum": 32, "maximum": 8000},
                "include_superseded": {"type": "boolean"},
                "since_unix": {"type": "integer", "minimum": 0},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "mindpalace_get_records",
        "description": (
            "Stage-2 expansion: fetch statements for specific record IDs. Omits bulky source_refs "
            "and tags by default (pass include_refs=true when citations are needed) and supports "
            "optional query-focused sentence extraction."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "record_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 20,
                },
                "include_refs": {"type": "boolean"},
                "include_tags": {"type": "boolean"},
                "query": {"type": "string"},
                "max_tokens": {"type": "integer", "minimum": 32, "maximum": 8000},
            },
            "required": ["record_ids"],
            "additionalProperties": False,
        },
    },
]

WRITE_TOOLS = [
    {
        "name": "mindpalace_propose_memory",
        "description": (
            "Submit a memory proposal through Mind-Palace's 3-tier hands-off engine: "
            "low-risk facts auto-admit cleanly (reversible); governance, conflicts, "
            "secrets, or prompt injections quarantine automatically."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "event_key": {"type": "string"},
                "project": {"type": "string"},
                "summary": {"type": "string"},
                "source_refs": {"type": "array", "items": {"type": "string"}},
                "tags": {"type": "array", "items": {"type": "string"}},
                "supersedes": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["project", "summary"],
            "additionalProperties": False,
        },
    },
    {
        "name": "mindpalace_undo_memory",
        "description": "Revert a previously auto-admitted Mind-Palace record by ID.",
        "inputSchema": {
            "type": "object",
            "properties": {"record_id": {"type": "string"}},
            "required": ["record_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "mindpalace_quarantine",
        "description": "List, approve, or dismiss pending quarantined memory proposals.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "approve", "dismiss"]},
                "target": {"type": "string", "description": "quarantine_id or event_key (required for approve/dismiss)"},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
]


def _rpc_error(rid, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def search_vault(
    vault_dir: Path,
    query: str,
    *,
    project: str | None = None,
    limit: int = 5,
    detail: str = "compact",
    max_tokens: int | None = None,
    include_superseded: bool = False,
    since_unix: int | None = None,
    record_telemetry: bool = False,
) -> dict:
    return bm25_search_vault(
        vault_dir,
        query,
        project=project,
        limit=limit,
        detail=detail,
        max_tokens=max_tokens,
        include_superseded=include_superseded,
        since_unix=since_unix,
        record_telemetry=record_telemetry,
    )


def handle_mcp_request(
    request: object,
    *,
    vault_dir: Path,
    enable_hands_off_write: bool = False,
    profile: str = "strict",
) -> dict | None:
    """Handle one JSON-RPC 2.0 MCP request over `vault_dir`."""
    if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
        return _rpc_error(None, -32600, "invalid JSON-RPC envelope")
    if "id" not in request:
        return None
    rid = request["id"]
    method = request.get("method")
    params = request.get("params") or {}
    if not isinstance(method, str) or not isinstance(params, dict):
        return _rpc_error(rid, -32600, "invalid method or params")

    try:
        if method == "initialize":
            version = params.get("protocolVersion", PROTOCOL)
            if version not in SUPPORTED_PROTOCOLS:
                return _rpc_error(rid, -32602, "unsupported MCP protocol version")
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "mindpalace-hands-off" if enable_hands_off_write else "mindpalace-readonly",
                        "version": "0.4.0",
                    },
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": rid, "result": {}}
        if method == "tools/list":
            tools = list(READONLY_TOOLS) + (list(WRITE_TOOLS) if enable_hands_off_write else [])
            return {"jsonrpc": "2.0", "id": rid, "result": {"tools": tools}}
        if method != "tools/call":
            return _rpc_error(rid, -32601, "method unavailable")

        name = params.get("name")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            return _rpc_error(rid, -32602, "arguments must be an object")

        wire_text: str | None = None
        if name == "mindpalace_status":
            _, recs = _load_records_container(vault_dir)
            dedupe = load_dedupe_index(vault_dir)
            q_info = list_quarantine(vault_dir)
            data = {
                "vault_dir": str(Path(vault_dir).resolve()),
                "total_records": len(recs),
                "processed_event_keys": len(dedupe.get("processed_keys", [])),
                "quarantined_event_keys": len(dedupe.get("quarantined_keys", [])),
                "pending_quarantine": q_info["pending_count"],
                "hands_off_write_enabled": enable_hands_off_write,
                "profile": profile,
            }
        elif name == "mindpalace_brief":
            query = args.get("query")
            if not isinstance(query, str) or not query.strip():
                return _rpc_error(rid, -32602, "query is required")
            data = build_query_brief(
                vault_dir,
                query,
                project=args.get("project"),
                max_tokens=args.get("max_tokens", 300),
                include_refs=bool(args.get("include_refs", False)),
                include_superseded=bool(args.get("include_superseded", False)),
                since_unix=args.get("since_unix"),
                record_telemetry=enable_hands_off_write,
            )
            wire_text = data["brief_text"] or "no matching records"
        elif name == "mindpalace_search":
            query = args.get("query")
            if not isinstance(query, str) or not query.strip():
                return _rpc_error(rid, -32602, "query is required")
            detail = args.get("detail", "compact")
            if detail not in ("compact", "full"):
                return _rpc_error(rid, -32602, "detail must be 'compact' or 'full'")
            data = search_vault(
                vault_dir,
                query,
                project=args.get("project"),
                limit=args.get("limit", 5),
                detail=detail,
                max_tokens=args.get("max_tokens"),
                include_superseded=bool(args.get("include_superseded", False)),
                since_unix=args.get("since_unix"),
                record_telemetry=enable_hands_off_write,
            )
            wire_text = format_search_wire_text(data)
        elif name == "mindpalace_get_records":
            rids = args.get("record_ids")
            if not isinstance(rids, list) or not rids:
                return _rpc_error(rid, -32602, "record_ids must be a non-empty list")
            data = get_records_by_ids(
                vault_dir,
                rids,
                include_refs=bool(args.get("include_refs", False)),
                include_tags=bool(args.get("include_tags", False)),
                query=args.get("query"),
                max_tokens=args.get("max_tokens"),
                record_telemetry=enable_hands_off_write,
            )
            wire_text = format_records_wire_text(data)
        elif name == "mindpalace_propose_memory":
            if not enable_hands_off_write:
                return _rpc_error(rid, -32601, "hands-off write mode is disabled")
            data = process_hands_off_proposal(args, vault_dir=vault_dir, profile=profile)
            if data.get("decision") == "AUTO_ADMIT":
                snap = rebuild_vault_snapshots(vault_dir)
                data["snapshot_records_sha256"] = snap["records_sha256"]
        elif name == "mindpalace_undo_memory":
            if not enable_hands_off_write:
                return _rpc_error(rid, -32601, "hands-off write mode is disabled")
            rec_id = args.get("record_id")
            if not isinstance(rec_id, str) or not rec_id.strip():
                return _rpc_error(rid, -32602, "record_id is required")
            data = undo_auto_admitted_record(vault_dir, rec_id)
            snap = rebuild_vault_snapshots(vault_dir)
            data["snapshot_records_sha256"] = snap["records_sha256"]
        elif name == "mindpalace_quarantine":
            if not enable_hands_off_write:
                return _rpc_error(rid, -32601, "hands-off write mode is disabled")
            action = args.get("action")
            if action == "list":
                data = list_quarantine(vault_dir)
            elif action == "approve":
                target = args.get("target")
                if not isinstance(target, str) or not target.strip():
                    return _rpc_error(rid, -32602, "target is required for approve")
                data = approve_quarantine_entry(vault_dir, target)
                snap = rebuild_vault_snapshots(vault_dir)
                data["snapshot_records_sha256"] = snap["records_sha256"]
            elif action == "dismiss":
                target = args.get("target")
                if not isinstance(target, str) or not target.strip():
                    return _rpc_error(rid, -32602, "target is required for dismiss")
                data = dismiss_quarantine_entry(vault_dir, target)
            else:
                return _rpc_error(rid, -32602, "action must be list, approve, or dismiss")
        else:
            return _rpc_error(rid, -32601, f"unknown tool: {name}")

        text_out = wire_text if wire_text is not None else json.dumps(data, sort_keys=True, separators=(",", ":"))
        return {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "content": [{"type": "text", "text": text_out}],
                "structuredContent": data,
            },
        }
    except (HandsOffIntakeError, ValueError) as exc:
        return _rpc_error(rid, -32000, str(exc))


def run_stdio_server(vault_dir: Path, *, enable_hands_off_write: bool = False, profile: str = "strict") -> None:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError:
            resp = _rpc_error(None, -32700, "invalid JSON")
        else:
            resp = handle_mcp_request(
                req,
                vault_dir=vault_dir,
                enable_hands_off_write=enable_hands_off_write,
                profile=profile,
            )
        if resp is not None:
            sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
            sys.stdout.flush()


MAX_HTTP_BODY_BYTES = 262_144  # 256 KB fail-closed cap


def create_http_mcp_server(
    vault_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    auth_token: str,
    enable_hands_off_write: bool = False,
    profile: str = "strict",
) -> ThreadingHTTPServer:
    """Create a bearer-authenticated Streamable HTTP JSON-RPC 2.0 MCP server (stdlib only)."""
    token = (auth_token or "").strip()
    if len(token) < 16:
        raise ValueError("HTTP transport requires --auth-token or MIND_PALACE_AUTH_TOKEN (>= 16 chars)")

    vdir = Path(vault_dir).resolve()

    class MCPHTTPHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return  # Keep stdout/stderr clean and never log auth headers

        def _send_json(self, status: int, payload: dict | None) -> None:
            body = b"" if payload is None else json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._send_json(204, None)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "transport": "http",
                    "hands_off_write_enabled": enable_hands_off_write,
                    "profile": profile,
                })
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            route = self.path.split("?", 1)[0]
            if route not in ("/", "/mcp"):
                self._send_json(404, {"error": "not_found"})
                return
            auth = self.headers.get("Authorization") or ""
            expected = f"Bearer {token}"
            if not hmac.compare_digest(auth, expected):
                self._send_json(401, {"error": "unauthorized"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, _rpc_error(None, -32700, "invalid Content-Length"))
                return
            if length <= 0 or length > MAX_HTTP_BODY_BYTES:
                self._send_json(413, _rpc_error(None, -32600, "payload empty or exceeds 256KB limit"))
                return
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, _rpc_error(None, -32700, "invalid JSON"))
                return
            resp = handle_mcp_request(
                req,
                vault_dir=vdir,
                enable_hands_off_write=enable_hands_off_write,
                profile=profile,
            )
            if resp is None:
                self._send_json(202, None)
            else:
                self._send_json(200, resp)

    return ThreadingHTTPServer((host, int(port)), MCPHTTPHandler)


def run_http_server(
    vault_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    auth_token: str,
    enable_hands_off_write: bool = False,
    profile: str = "strict",
) -> None:
    srv = create_http_mcp_server(
        vault_dir,
        host=host,
        port=port,
        auth_token=auth_token,
        enable_hands_off_write=enable_hands_off_write,
        profile=profile,
    )
    try:
        srv.serve_forever()
    finally:
        srv.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mind-Palace Hands-Off MCP server (stdio or bearer-protected HTTP)")
    parser.add_argument("--vault-dir", type=Path, default=Path(".ice"))
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--auth-token", default=None, help="Bearer token for HTTP mode (or set MIND_PALACE_AUTH_TOKEN)")
    parser.add_argument("--enable-hands-off-write", action="store_true")
    parser.add_argument("--profile", choices=VALID_PROFILES, default="strict")
    parser.add_argument("--auto-init", action="store_true", help="Initialize empty vault if missing")
    ns = parser.parse_args(argv)
    if ns.auto_init and not (ns.vault_dir / "records.json").exists():
        init_clean_vault(ns.vault_dir)
    if ns.transport == "http":
        tok = ns.auth_token or os.environ.get("MIND_PALACE_AUTH_TOKEN", "")
        run_http_server(
            ns.vault_dir,
            host=ns.host,
            port=ns.port,
            auth_token=tok,
            enable_hands_off_write=ns.enable_hands_off_write,
            profile=ns.profile,
        )
    else:
        run_stdio_server(ns.vault_dir, enable_hands_off_write=ns.enable_hands_off_write, profile=ns.profile)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
