"""Pure-Python Cross-Platform Snapshot & Index Rebuilder for Mind-Palace.

Rebuilds `.ice/remote-index.ndjson`, `.ice/remote-catalog.json`, and
`.ice/remote-bootstrap.json` from `records.json` using pure Python stdlib
(Windows / macOS / Linux — zero PowerShell dependency).

Strictly scoped to the target `--vault-dir` so it works identically on local
hands-off vaults, future public releases, and CI runners without touching any
unrelated files.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

CATALOG_SCHEMA = "mind-palace.remote-catalog.v1"
BOOTSTRAP_SCHEMA = "mind-palace.remote-bootstrap.v1"


def _canonical_bytes(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _extract_project(rec: dict) -> str:
    val = rec.get("project")
    return str(val).strip() if isinstance(val, str) and val.strip() else "General"


def _extract_statement(rec: dict) -> str:
    for key in ("statement", "summary", "text", "title"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _collect_superseded_ids(records: list[dict]) -> list[str]:
    superseded: set[str] = set()
    for rec in records:
        rid = rec.get("id")
        if str(rec.get("status") or "").strip().lower() == "superseded" and rid:
            superseded.add(str(rid))
        if rec.get("superseded_by") and rid:
            superseded.add(str(rid))
        for old_id in rec.get("supersedes") or []:
            if isinstance(old_id, str) and old_id.strip():
                superseded.add(old_id.strip())
    return sorted(superseded)


def rebuild_vault_snapshots(vault_dir: Path) -> dict:
    """Deterministically rebuild remote-index.ndjson, remote-catalog.json, and remote-bootstrap.json."""
    vdir = Path(vault_dir).resolve()
    records_path = vdir / "records.json"
    if not records_path.is_file():
        raise FileNotFoundError(f"records.json not found in {vdir}")

    raw_records = records_path.read_bytes()
    records_sha = _sha256(raw_records)
    parsed = json.loads(raw_records.decode("utf-8"))
    rec_list = parsed if isinstance(parsed, list) else parsed.get("records", [])
    if not isinstance(rec_list, list):
        raise ValueError("records.json does not contain a valid records list")

    superseded_ids = _collect_superseded_ids(rec_list)
    superseded_set = set(superseded_ids)

    # Group & sort deterministically by project (with __global__ first) then id
    def sort_key(r: dict) -> tuple[int, str, str]:
        p = _extract_project(r)
        return (0 if p == "__global__" else 1, p.lower(), str(r.get("id") or ""))

    ordered = sorted(rec_list, key=sort_key)

    index_lines: list[str] = []
    project_ranges: dict[str, dict[str, int]] = {}
    for line_no, rec in enumerate(ordered, start=1):
        proj = _extract_project(rec)
        if proj not in project_ranges:
            project_ranges[proj] = {"start_line": line_no, "end_line": line_no, "count": 1}
        else:
            project_ranges[proj]["end_line"] = line_no
            project_ranges[proj]["count"] += 1

        rid = rec.get("id")
        compact = {
            "id": rid,
            "project": proj,
            "statement": _extract_statement(rec),
            "tags": rec.get("tags", []),
            "source_refs": rec.get("source_refs", []),
            "origin": rec.get("origin", "reviewed"),
            "is_superseded": str(rid) in superseded_set,
        }
        index_lines.append(_canonical_bytes(compact).decode("utf-8"))

    index_bytes = ("\n".join(index_lines) + ("\n" if index_lines else "")).encode("utf-8")
    index_path = vdir / "remote-index.ndjson"
    index_path.write_bytes(index_bytes)

    non_superseded_count = sum(1 for r in ordered if str(r.get("id")) not in superseded_set)

    catalog = {
        "schema": CATALOG_SCHEMA,
        "source": {
            "records": "records.json",
            "records_sha256": records_sha,
        },
        "index": "remote-index.ndjson",
        "index_sha256": _sha256(index_bytes),
        "active_record_count": len(ordered),
        "active_non_superseded_count": non_superseded_count,
        "superseded_record_ids": superseded_ids,
        "projects": project_ranges,
        "built_at_unix": int(time.time()),
    }
    catalog_path = vdir / "remote-catalog.json"
    catalog_path.write_bytes(_canonical_bytes(catalog) + b"\n")

    bootstrap = {
        "schema": BOOTSTRAP_SCHEMA,
        "source": {
            "records": "records.json",
            "records_sha256": records_sha,
        },
        "remote_catalog": "remote-catalog.json",
        "remote_index": "remote-index.ndjson",
        "active_record_count": len(ordered),
        "active_non_superseded_count": non_superseded_count,
        "project_count": len(project_ranges),
        "built_at_unix": catalog["built_at_unix"],
    }
    bootstrap_path = vdir / "remote-bootstrap.json"
    bootstrap_path.write_bytes(_canonical_bytes(bootstrap) + b"\n")

    return {
        "vault_dir": str(vdir),
        "records_sha256": records_sha,
        "index_sha256": catalog["index_sha256"],
        "active_record_count": len(ordered),
        "active_non_superseded_count": non_superseded_count,
        "superseded_count": len(superseded_ids),
        "project_count": len(project_ranges),
        "written_files": [
            str(index_path),
            str(catalog_path),
            str(bootstrap_path),
        ],
    }
