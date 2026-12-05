#!/usr/bin/env python3
"""Cross-Platform Hands-Off CLI for Mind-Palace (Windows / macOS / Linux).

Provides a clean, zero-hardcoded-path interface over any Mind-Palace vault
(`--vault-dir`, defaulting to `.ice/`):
  - `init`          : Create a fresh empty vault (for personal or public use).
  - `status`        : Read-only summary of record counts, projects, dedupe index,
                      and quarantine queue size.
  - `brief`         : One-shot token-budgeted BM25 extractive brief (default 300 tok).
  - `search`        : BM25 keyword & project search (compact 80-char stubs by default).
  - `get`           : Stage-2 field-projected expansion of records by ID.
  - `propose`       : Run the 3-tier autonomous classifier/admitter on a JSON proposal.
  - `import`        : Idempotently import notes from a `.md` or `.txt` file.
  - `quarantine`    : List, approve, or dismiss pending quarantined proposals.
  - `dedupe`        : O(1) check whether an `event_key` was already processed.
  - `undo`          : Safely revert an `auto_admitted` record by ID.
  - `rebuild-index` : Pure-Python rebuild of remote-index.ndjson, remote-catalog.json,
                      and remote-bootstrap.json (zero PowerShell dependency).
  - `mcp`           : Run the hands-off MCP stdio server (read-only by default;
                      opt-in `--enable-hands-off-write` and `--profile strict|personal`).
  - `mcp-config`    : Print the drop-in MCP stdio config for AI desktop apps.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mpai_hands_off_intake import (
    VALID_PROFILES,
    _extract_project,
    _load_records_container,
    approve_quarantine_entry,
    dismiss_quarantine_entry,
    import_markdown_notes,
    init_clean_vault,
    list_quarantine,
    load_dedupe_index,
    process_hands_off_proposal,
    undo_auto_admitted_record,
)
import os
from mpai_hands_off_mcp import run_http_server, run_stdio_server, search_vault
from mpai_retrieval_engine import build_query_brief, get_records_by_ids
from mpai_snapshot_builder import rebuild_vault_snapshots


def cmd_status(vault_dir: Path) -> dict:
    vdir = Path(vault_dir).resolve()
    _, records = _load_records_container(vdir)
    dedupe = load_dedupe_index(vdir)
    q_info = list_quarantine(vdir)
    by_project: dict[str, int] = {}
    auto_count = 0
    for rec in records:
        p = _extract_project(rec)
        by_project[p] = by_project.get(p, 0) + 1
        if rec.get("origin") == "auto_admitted":
            auto_count += 1
    return {
        "vault_dir": str(vdir),
        "total_records": len(records),
        "auto_admitted_records": auto_count,
        "projects": dict(sorted(by_project.items())),
        "processed_event_keys": len(dedupe.get("processed_keys", [])),
        "quarantined_event_keys": len(dedupe.get("quarantined_keys", [])),
        "quarantine_queue_entries": q_info["pending_count"],
        "readonly": True,
    }


def cmd_mcp_config(
    vault_dir: Path,
    *,
    enable_hands_off_write: bool = False,
    profile: str = "strict",
    auto_init: bool = False,
) -> dict:
    resolved_vault = str(Path(vault_dir).resolve())
    mcp_script = Path(__file__).resolve().parent / "mpai_hands_off_mcp.py"
    args = ["-B", str(mcp_script), "--vault-dir", resolved_vault]
    if enable_hands_off_write:
        args.append("--enable-hands-off-write")
    if profile != "strict":
        args.extend(["--profile", profile])
    if auto_init:
        args.append("--auto-init")
    return {
        "mcpServers": {
            "mind-palace": {
                "command": sys.executable,
                "args": args,
                "env": {
                    "MIND_PALACE_VAULT_DIR": resolved_vault,
                },
            }
        }
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mind-Palace cross-platform hands-off CLI")
    parser.add_argument("--vault-dir", type=Path, default=Path(".ice"), help="Path to Mind-Palace .ice vault directory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize a clean empty vault")
    p_init.add_argument("--owner", default="local-user")

    sub.add_parser("status", help="Show read-only vault status")

    p_brief = sub.add_parser("brief", help="One-shot token-budgeted extractive BM25 brief")
    p_brief.add_argument("--query", required=True)
    p_brief.add_argument("--project", default=None)
    p_brief.add_argument("--max-tokens", type=int, default=300)
    p_brief.add_argument("--include-refs", action="store_true")
    p_brief.add_argument("--include-superseded", action="store_true")

    p_search = sub.add_parser("search", help="BM25 search vault records (compact by default)")
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--project", default=None)
    p_search.add_argument("--limit", type=int, default=5)
    p_search.add_argument("--detail", choices=["compact", "full"], default="compact")
    p_search.add_argument("--max-tokens", type=int, default=None)
    p_search.add_argument("--include-superseded", action="store_true")

    p_get = sub.add_parser("get", help="Stage-2 field-projected expansion: fetch records by ID")
    p_get.add_argument("--ids", nargs="+", required=True)
    p_get.add_argument("--include-refs", action="store_true")
    p_get.add_argument("--include-tags", action="store_true")
    p_get.add_argument("--query", default=None)
    p_get.add_argument("--max-tokens", type=int, default=None)

    p_prop = sub.add_parser("propose", help="Run 3-tier hands-off intake on a JSON proposal file")
    p_prop.add_argument("--file", type=Path, required=True)
    p_prop.add_argument("--profile", choices=VALID_PROFILES, default="strict")
    p_prop.add_argument("--rebuild-index", action="store_true", help="Always rebuild remote snapshots on AUTO_ADMIT")

    p_imp = sub.add_parser("import", help="Idempotently import notes from a .md or .txt file")
    p_imp.add_argument("--file", type=Path, required=True)
    p_imp.add_argument("--project", default="General")
    p_imp.add_argument("--profile", choices=VALID_PROFILES, default="personal")
    p_imp.add_argument("--rebuild-index", action="store_true")

    p_quar = sub.add_parser("quarantine", help="List, approve, or dismiss quarantined proposals")
    p_quar.add_argument("action", choices=["list", "approve", "dismiss"])
    p_quar.add_argument("--target", default=None, help="quarantine_id or event_key (required for approve/dismiss)")
    p_quar.add_argument("--rebuild-index", action="store_true")

    p_dedupe = sub.add_parser("dedupe", help="O(1) check if an event_key was already processed")
    p_dedupe.add_argument("--event-key", required=True)

    p_undo = sub.add_parser("undo", help="Revert an auto-admitted record by ID")
    p_undo.add_argument("--record-id", required=True)
    p_undo.add_argument("--rebuild-index", action="store_true", help="Always rebuild remote snapshots after undo")

    sub.add_parser("rebuild-index", help="Pure-Python rebuild of remote-index, remote-catalog, and remote-bootstrap")

    p_mcp = sub.add_parser("mcp", help="Run the hands-off MCP server (stdio or bearer-protected HTTP)")
    p_mcp.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    p_mcp.add_argument("--host", default="127.0.0.1")
    p_mcp.add_argument("--port", type=int, default=8765)
    p_mcp.add_argument("--auth-token", default=None)
    p_mcp.add_argument("--enable-hands-off-write", action="store_true")
    p_mcp.add_argument("--profile", choices=VALID_PROFILES, default="strict")
    p_mcp.add_argument("--auto-init", action="store_true")

    p_cfg = sub.add_parser("mcp-config", help="Print drop-in MCP stdio JSON config")
    p_cfg.add_argument("--enable-hands-off-write", action="store_true")
    p_cfg.add_argument("--profile", choices=VALID_PROFILES, default="strict")
    p_cfg.add_argument("--auto-init", action="store_true")

    ns = parser.parse_args(argv)
    if ns.cmd == "init":
        out = init_clean_vault(ns.vault_dir, owner_label=ns.owner)
    elif ns.cmd == "status":
        out = cmd_status(ns.vault_dir)
    elif ns.cmd == "brief":
        out = build_query_brief(
            ns.vault_dir,
            ns.query,
            project=ns.project,
            max_tokens=ns.max_tokens,
            include_refs=ns.include_refs,
            include_superseded=ns.include_superseded,
        )
    elif ns.cmd == "search":
        out = search_vault(
            ns.vault_dir,
            ns.query,
            project=ns.project,
            limit=ns.limit,
            detail=ns.detail,
            max_tokens=ns.max_tokens,
            include_superseded=ns.include_superseded,
        )
    elif ns.cmd == "get":
        out = get_records_by_ids(
            ns.vault_dir,
            ns.ids,
            include_refs=ns.include_refs,
            include_tags=ns.include_tags,
            query=ns.query,
            max_tokens=ns.max_tokens,
        )
    elif ns.cmd == "propose":
        proposal = json.loads(ns.file.read_text(encoding="utf-8"))
        out = process_hands_off_proposal(proposal, vault_dir=ns.vault_dir, profile=ns.profile)
        if out.get("decision") == "AUTO_ADMIT" and (
            ns.rebuild_index or (Path(ns.vault_dir) / "remote-catalog.json").is_file()
        ):
            snap = rebuild_vault_snapshots(ns.vault_dir)
            out["snapshot_records_sha256"] = snap["records_sha256"]
    elif ns.cmd == "import":
        out = import_markdown_notes(ns.vault_dir, ns.file, project=ns.project, profile=ns.profile)
        if out["admitted"] > 0 and (
            ns.rebuild_index or (Path(ns.vault_dir) / "remote-catalog.json").is_file()
        ):
            snap = rebuild_vault_snapshots(ns.vault_dir)
            out["snapshot_records_sha256"] = snap["records_sha256"]
    elif ns.cmd == "quarantine":
        if ns.action == "list":
            out = list_quarantine(ns.vault_dir)
        elif ns.action == "approve":
            if not ns.target:
                raise SystemExit("--target is required for quarantine approve")
            out = approve_quarantine_entry(ns.vault_dir, ns.target)
            if ns.rebuild_index or (Path(ns.vault_dir) / "remote-catalog.json").is_file():
                snap = rebuild_vault_snapshots(ns.vault_dir)
                out["snapshot_records_sha256"] = snap["records_sha256"]
        else:
            if not ns.target:
                raise SystemExit("--target is required for quarantine dismiss")
            out = dismiss_quarantine_entry(ns.vault_dir, ns.target)
    elif ns.cmd == "dedupe":
        idx = load_dedupe_index(ns.vault_dir)
        seen = (
            ns.event_key in idx.get("processed_keys", [])
            or ns.event_key in idx.get("quarantined_keys", [])
        )
        out = {"event_key": ns.event_key, "already_seen": seen}
    elif ns.cmd == "undo":
        out = undo_auto_admitted_record(ns.vault_dir, ns.record_id)
        if ns.rebuild_index or (Path(ns.vault_dir) / "remote-catalog.json").is_file():
            snap = rebuild_vault_snapshots(ns.vault_dir)
            out["snapshot_records_sha256"] = snap["records_sha256"]
    elif ns.cmd == "rebuild-index":
        out = rebuild_vault_snapshots(ns.vault_dir)
    elif ns.cmd == "mcp":
        if ns.auto_init and not (Path(ns.vault_dir) / "records.json").exists():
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
    elif ns.cmd == "mcp-config":
        out = cmd_mcp_config(
            ns.vault_dir,
            enable_hands_off_write=ns.enable_hands_off_write,
            profile=ns.profile,
            auto_init=ns.auto_init,
        )
    else:
        raise SystemExit(2)

    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
