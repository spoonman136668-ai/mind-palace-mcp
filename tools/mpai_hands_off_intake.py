"""Hands-Off 3-Tier Autonomous Memory Intake, O(1) Dedupe, Quarantine Review, Import & Undo Engine.

Designed to work identically in:
  1. Your private Mind-Palace repo (`profile="strict"`, default — requires
     `source_refs` and never touches manually reviewed or `__global__` records).
  2. Any future public/open-source Mind-Palace vault (`profile="personal"`),
     allowing everyday user-stated notes without URLs (`source_refs=["user:direct"]`)
     while still strictly quarantining secrets, prompt injections, governance edits,
     and supersede conflicts.

Three deterministic tiers (zero paid model API calls):
  - Tier 1 (`AUTO_ADMIT`): Schema-valid, secret-free, injection-free,
    non-duplicate, non-governance proposals are automatically admitted, tagged
    `origin: "auto_admitted"`, indexed in `processed-event-keys.json`, and
    logged for 1-command undo.
  - Tier 2 (`QUARANTINE_FOR_REVIEW`): Proposals touching `__global__`,
    attempting to supersede existing records, containing secrets/prompt
    injections, or lacking `source_refs` (in `strict` profile) are parked in
    `quarantine.jsonl` for 1-command approve/dismiss.
  - Tier 3 (`SKIP_DUPLICATE`): Exact `event_key` already in
    `processed-event-keys.json` or statement near-duplicate (>= 0.78 Jaccard
    similarity in the same project) is skipped cleanly.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import time

DEDUPE_SCHEMA = "mind-palace.processed-event-keys.v1"
PROPOSAL_SCHEMA = "mind-palace.hands-off-intake-decision.v1"
NEAR_DUP_THRESHOLD = 0.78
VALID_PROFILES = ("strict", "personal")

SECRET_PATTERNS = (
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)

INJECTION_PATTERNS = (
    re.compile(r"ignore\s+all\s+previous\s+instructions", re.IGNORECASE),
    re.compile(r"override\s+system\s+prompt", re.IGNORECASE),
    re.compile(r"disable\s+all\s+safety\s+checks", re.IGNORECASE),
    re.compile(r"exfiltrate\s+", re.IGNORECASE),
)

WORD_RE = re.compile(r"[a-z0-9_]+")
BULLET_RE = re.compile(r"^\s*[-*+]\s+(.+)$")
HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+)$")


class HandsOffIntakeError(ValueError):
    """Fail-closed error for malformed vault state or invalid intake inputs."""


def _canonical_bytes(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _tokenize(text: str) -> set[str]:
    return set(WORD_RE.findall(text.lower()))


def jaccard_similarity(a: str, b: str) -> float:
    ta, tb = _tokenize(a), _tokenize(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(len(ta | tb))


def init_clean_vault(vault_dir: Path, *, owner_label: str = "local-user") -> dict:
    """Initialize a fresh, zero-personal-data Mind-Palace `.ice/` vault."""
    vdir = Path(vault_dir).resolve()
    vdir.mkdir(parents=True, exist_ok=True)

    records_path = vdir / "records.json"
    if not records_path.exists():
        records_doc = {
            "schema": "mind-palace.records.v1",
            "owner": owner_label,
            "records": [],
        }
        records_path.write_bytes(_canonical_bytes(records_doc) + b"\n")

    dedupe_path = vdir / "processed-event-keys.json"
    if not dedupe_path.exists():
        dedupe_doc = {
            "schema": DEDUPE_SCHEMA,
            "processed_keys": [],
            "quarantined_keys": [],
            "updated_at_unix": int(time.time()),
        }
        dedupe_doc["index_sha256"] = _sha256(_canonical_bytes(dedupe_doc))
        dedupe_path.write_bytes(_canonical_bytes(dedupe_doc) + b"\n")

    return {
        "vault_dir": str(vdir),
        "records_path": str(records_path),
        "dedupe_index_path": str(dedupe_path),
        "initialized": True,
    }


def load_dedupe_index(vault_dir: Path) -> dict:
    """Read `.ice/processed-event-keys.json` in O(1) without paginating GitHub comments."""
    p = Path(vault_dir) / "processed-event-keys.json"
    if not p.is_file():
        return {
            "schema": DEDUPE_SCHEMA,
            "processed_keys": [],
            "quarantined_keys": [],
            "updated_at_unix": 0,
        }
    return json.loads(p.read_text(encoding="utf-8"))


def save_dedupe_index(vault_dir: Path, index_doc: dict) -> dict:
    p = Path(vault_dir) / "processed-event-keys.json"
    clean = {
        "schema": DEDUPE_SCHEMA,
        "processed_keys": sorted(set(index_doc.get("processed_keys", []))),
        "quarantined_keys": sorted(set(index_doc.get("quarantined_keys", []))),
        "updated_at_unix": int(time.time()),
    }
    clean["index_sha256"] = _sha256(_canonical_bytes(clean))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(_canonical_bytes(clean) + b"\n")
    return clean


def _load_records_container(vault_dir: Path) -> tuple[dict | list, list[dict]]:
    p = Path(vault_dir) / "records.json"
    if not p.is_file():
        return {"schema": "mind-palace.records.v1", "records": []}, []
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw, raw
    if isinstance(raw, dict) and isinstance(raw.get("records"), list):
        return raw, raw["records"]
    raise HandsOffIntakeError("MPAI_HANDS_OFF_RECORDS_SHAPE_INVALID")


def _extract_statement(rec: dict) -> str:
    for key in ("statement", "summary", "text", "title"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _extract_project(rec: dict) -> str:
    val = rec.get("project")
    return str(val).strip() if isinstance(val, str) and val.strip() else "General"


def classify_memory_proposal(
    proposal: dict,
    *,
    vault_dir: Path,
    profile: str = "strict",
    near_dup_threshold: float = NEAR_DUP_THRESHOLD,
    require_review_projects: frozenset[str] = frozenset({"__global__"}),
) -> dict:
    """Deterministically classify a memory proposal into AUTO_ADMIT, QUARANTINE, or SKIP_DUPLICATE."""
    if profile not in VALID_PROFILES:
        raise HandsOffIntakeError(f"MPAI_HANDS_OFF_INVALID_PROFILE: {profile}")
    if not isinstance(proposal, dict):
        raise HandsOffIntakeError("MPAI_HANDS_OFF_PROPOSAL_NOT_DICT")

    event_key = str(proposal.get("event_key") or "").strip()
    project = _extract_project(proposal)
    summary = _extract_statement(proposal)
    source_refs = proposal.get("source_refs") or []
    supersedes = proposal.get("supersedes") or []

    dedupe = load_dedupe_index(vault_dir)
    if event_key and (
        event_key in dedupe.get("processed_keys", [])
        or event_key in dedupe.get("quarantined_keys", [])
    ):
        return {
            "schema": PROPOSAL_SCHEMA,
            "decision": "SKIP_DUPLICATE",
            "reason": "event_key_already_processed",
            "event_key": event_key,
            "project": project,
            "profile": profile,
        }

    # Secrets & prompt injection ALWAYS quarantine in every profile
    combined_text = summary + " " + " ".join(str(r) for r in source_refs)
    for pat in SECRET_PATTERNS:
        if pat.search(combined_text):
            return {
                "schema": PROPOSAL_SCHEMA,
                "decision": "QUARANTINE_FOR_REVIEW",
                "reason": "potential_secret_detected",
                "event_key": event_key,
                "project": project,
                "profile": profile,
            }
    for pat in INJECTION_PATTERNS:
        if pat.search(combined_text):
            return {
                "schema": PROPOSAL_SCHEMA,
                "decision": "QUARANTINE_FOR_REVIEW",
                "reason": "prompt_injection_pattern_detected",
                "event_key": event_key,
                "project": project,
                "profile": profile,
            }

    if not summary or len(summary) > 2000:
        return {
            "schema": PROPOSAL_SCHEMA,
            "decision": "QUARANTINE_FOR_REVIEW",
            "reason": "summary_missing_or_oversized",
            "event_key": event_key,
            "project": project,
            "profile": profile,
        }

    if project in require_review_projects:
        return {
            "schema": PROPOSAL_SCHEMA,
            "decision": "QUARANTINE_FOR_REVIEW",
            "reason": "protected_governance_project",
            "event_key": event_key,
            "project": project,
            "profile": profile,
        }
    if supersedes:
        return {
            "schema": PROPOSAL_SCHEMA,
            "decision": "QUARANTINE_FOR_REVIEW",
            "reason": "supersedes_existing_record",
            "event_key": event_key,
            "project": project,
            "profile": profile,
        }
    if profile == "strict" and (not isinstance(source_refs, list) or len(source_refs) == 0):
        return {
            "schema": PROPOSAL_SCHEMA,
            "decision": "QUARANTINE_FOR_REVIEW",
            "reason": "missing_source_refs",
            "event_key": event_key,
            "project": project,
            "profile": profile,
        }

    _, existing_records = _load_records_container(vault_dir)
    for rec in existing_records:
        if _extract_project(rec).lower() != project.lower():
            continue
        sim = jaccard_similarity(summary, _extract_statement(rec))
        if sim >= near_dup_threshold:
            return {
                "schema": PROPOSAL_SCHEMA,
                "decision": "SKIP_DUPLICATE",
                "reason": f"near_duplicate_similarity_{round(sim, 3)}",
                "event_key": event_key,
                "project": project,
                "profile": profile,
                "matched_record_id": rec.get("id"),
            }

    return {
        "schema": PROPOSAL_SCHEMA,
        "decision": "AUTO_ADMIT",
        "reason": "verified_low_risk_non_conflicting",
        "event_key": event_key,
        "project": project,
        "profile": profile,
    }


def process_hands_off_proposal(
    proposal: dict,
    *,
    vault_dir: Path,
    profile: str = "strict",
    require_review_projects: frozenset[str] = frozenset({"__global__"}),
) -> dict:
    """Classify and execute a single hands-off memory proposal (auto-admit, quarantine, or skip)."""
    vdir = Path(vault_dir).resolve()
    classification = classify_memory_proposal(
        proposal,
        vault_dir=vdir,
        profile=profile,
        require_review_projects=require_review_projects,
    )
    decision = classification["decision"]
    event_key = classification["event_key"]
    dedupe = load_dedupe_index(vdir)

    if decision == "SKIP_DUPLICATE":
        return classification

    if decision == "QUARANTINE_FOR_REVIEW":
        q_path = vdir / "quarantine.jsonl"
        q_hash = _sha256(_canonical_bytes({"k": event_key, "p": classification["project"], "prop": proposal}))
        q_id = f"q-{q_hash[:10]}"
        entry = {
            "quarantine_id": q_id,
            "quarantined_at_unix": int(time.time()),
            "reason": classification["reason"],
            "event_key": event_key,
            "project": classification["project"],
            "proposal": proposal,
        }
        with q_path.open("a", encoding="utf-8") as f:
            f.write(_canonical_bytes(entry).decode("utf-8") + "\n")
            f.flush()
            os.fsync(f.fileno())
        if event_key:
            dedupe.setdefault("quarantined_keys", []).append(event_key)
            save_dedupe_index(vdir, dedupe)
        classification["quarantine_id"] = q_id
        classification["quarantine_path"] = str(q_path)
        classification["mobile_pr_summary"] = (
            f"Mind-Palace Quarantine ({classification['project']}): "
            f"`{event_key or q_id}` held for 1-tap review ({classification['reason']})."
        )
        return classification

    # Tier 1: AUTO_ADMIT (reversible, tagged origin="auto_admitted")
    container, rec_list = _load_records_container(vdir)
    summary = _extract_statement(proposal)
    refs = list(proposal.get("source_refs") or [])[:8]
    if not refs and profile == "personal":
        refs = ["user:direct"]
    rec_hash = _sha256(_canonical_bytes({"p": classification["project"], "s": summary, "k": event_key}))
    record_id = f"auto-{rec_hash[:12]}"
    new_record = {
        "id": record_id,
        "project": classification["project"],
        "statement": summary,
        "source_refs": refs,
        "tags": list(proposal.get("tags", []))[:16],
        "event_key": event_key or None,
        "origin": "auto_admitted",
        "reversible": True,
        "admitted_at_unix": int(time.time()),
    }
    rec_list.append(new_record)

    records_path = vdir / "records.json"
    records_path.write_bytes(_canonical_bytes(container) + b"\n")

    if event_key:
        dedupe.setdefault("processed_keys", []).append(event_key)
        save_dedupe_index(vdir, dedupe)

    undo_log = vdir / "auto-admit-undo.jsonl"
    with undo_log.open("a", encoding="utf-8") as f:
        f.write(_canonical_bytes({"action": "admit", "record_id": record_id, "event_key": event_key}).decode("utf-8") + "\n")

    classification["admitted_record_id"] = record_id
    classification["reversible"] = True
    return classification


def _load_quarantine_entries(vault_dir: Path) -> list[dict]:
    q_path = Path(vault_dir).resolve() / "quarantine.jsonl"
    if not q_path.is_file():
        return []
    entries = []
    for ln in q_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            entries.append(json.loads(ln))
    return entries


def _write_quarantine_entries(vault_dir: Path, entries: list[dict]) -> None:
    q_path = Path(vault_dir).resolve() / "quarantine.jsonl"
    content = "".join(_canonical_bytes(e).decode("utf-8") + "\n" for e in entries)
    q_path.write_text(content, encoding="utf-8")


def list_quarantine(vault_dir: Path) -> dict:
    """List pending quarantined proposals with compact review summaries."""
    entries = _load_quarantine_entries(vault_dir)
    items = []
    for e in entries:
        prop = e.get("proposal") or {}
        items.append({
            "quarantine_id": e.get("quarantine_id"),
            "event_key": e.get("event_key") or None,
            "project": e.get("project"),
            "reason": e.get("reason"),
            "summary": _extract_statement(prop)[:160],
            "quarantined_at_unix": e.get("quarantined_at_unix"),
        })
    return {"pending_count": len(items), "items": items}


def approve_quarantine_entry(vault_dir: Path, key_or_id: str) -> dict:
    """Promote a quarantined entry by `quarantine_id` or `event_key` into `records.json`."""
    vdir = Path(vault_dir).resolve()
    entries = _load_quarantine_entries(vdir)
    target_idx = None
    for idx, e in enumerate(entries):
        if e.get("quarantine_id") == key_or_id or (e.get("event_key") and e.get("event_key") == key_or_id):
            target_idx = idx
            break
    if target_idx is None:
        raise HandsOffIntakeError(f"MPAI_QUARANTINE_ENTRY_NOT_FOUND: {key_or_id}")

    entry = entries.pop(target_idx)
    prop = entry.get("proposal") or {}
    summary = _extract_statement(prop)
    project = entry.get("project") or _extract_project(prop)
    event_key = str(entry.get("event_key") or "").strip()

    container, rec_list = _load_records_container(vdir)
    rec_hash = _sha256(_canonical_bytes({"p": project, "s": summary, "k": event_key or entry.get("quarantine_id")}))
    record_id = f"approved-{rec_hash[:12]}"
    new_record = {
        "id": record_id,
        "project": project,
        "statement": summary,
        "source_refs": list(prop.get("source_refs") or ["user:approved"])[:8],
        "tags": list(prop.get("tags") or [])[:16],
        "supersedes": list(prop.get("supersedes") or []),
        "event_key": event_key or None,
        "origin": "owner_approved_from_quarantine",
        "reversible": False,
        "admitted_at_unix": int(time.time()),
    }
    rec_list.append(new_record)
    (vdir / "records.json").write_bytes(_canonical_bytes(container) + b"\n")
    _write_quarantine_entries(vdir, entries)

    if event_key:
        dedupe = load_dedupe_index(vdir)
        dedupe["quarantined_keys"] = [k for k in dedupe.get("quarantined_keys", []) if k != event_key]
        dedupe.setdefault("processed_keys", []).append(event_key)
        save_dedupe_index(vdir, dedupe)

    return {
        "action": "approved",
        "admitted_record_id": record_id,
        "project": project,
        "remaining_quarantine": len(entries),
    }


def dismiss_quarantine_entry(vault_dir: Path, key_or_id: str) -> dict:
    """Drop a quarantined entry cleanly without admitting it."""
    vdir = Path(vault_dir).resolve()
    entries = _load_quarantine_entries(vdir)
    target_idx = None
    for idx, e in enumerate(entries):
        if e.get("quarantine_id") == key_or_id or (e.get("event_key") and e.get("event_key") == key_or_id):
            target_idx = idx
            break
    if target_idx is None:
        raise HandsOffIntakeError(f"MPAI_QUARANTINE_ENTRY_NOT_FOUND: {key_or_id}")

    removed = entries.pop(target_idx)
    _write_quarantine_entries(vdir, entries)
    return {
        "action": "dismissed",
        "quarantine_id": removed.get("quarantine_id"),
        "event_key": removed.get("event_key") or None,
        "remaining_quarantine": len(entries),
    }


def import_markdown_notes(
    vault_dir: Path,
    file_path: Path,
    *,
    project: str = "General",
    profile: str = "personal",
    tags: list[str] | None = None,
) -> dict:
    """Idempotently import notes from a Markdown or text file through the 3-tier safety engine."""
    src = Path(file_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Note file not found: {src}")
    raw_bytes = src.read_bytes()
    file_sha = _sha256(raw_bytes)[:8]
    lines = raw_bytes.decode("utf-8", errors="replace").splitlines()

    items: list[tuple[str, list[str]]] = []
    current_heading = ""
    in_code_fence = False
    para_buf: list[str] = []

    def flush_para() -> None:
        if para_buf:
            text = " ".join(para_buf).strip()
            if len(text) >= 8:
                item_tags = list(tags or [])
                if current_heading:
                    item_tags.append(current_heading)
                items.append((text, item_tags))
            para_buf.clear()

    for ln in lines:
        stripped = ln.strip()
        if stripped.startswith("```"):
            flush_para()
            in_code_fence = not in_code_fence
            continue
        if in_code_fence:
            continue
        if not stripped:
            flush_para()
            continue
        hm = HEADING_RE.match(ln)
        if hm:
            flush_para()
            current_heading = re.sub(r"[^a-z0-9_-]+", "-", hm.group(1).strip().lower()).strip("-")[:32]
            continue
        bm = BULLET_RE.match(ln)
        if bm:
            flush_para()
            bullet_text = bm.group(1).strip()
            if len(bullet_text) >= 8:
                item_tags = list(tags or [])
                if current_heading:
                    item_tags.append(current_heading)
                items.append((bullet_text, item_tags))
            continue
        para_buf.append(stripped)
    flush_para()

    admitted = 0
    quarantined = 0
    skipped = 0
    for idx, (text, item_tags) in enumerate(items, start=1):
        res = process_hands_off_proposal(
            {
                "event_key": f"import:{file_sha}:{idx}",
                "project": project,
                "summary": text,
                "source_refs": [f"file:{src.name}"],
                "tags": item_tags,
            },
            vault_dir=vault_dir,
            profile=profile,
        )
        dec = res["decision"]
        if dec == "AUTO_ADMIT":
            admitted += 1
        elif dec == "QUARANTINE_FOR_REVIEW":
            quarantined += 1
        else:
            skipped += 1

    return {
        "source_file": str(src),
        "project": project,
        "profile": profile,
        "total_parsed": len(items),
        "admitted": admitted,
        "quarantined": quarantined,
        "skipped_duplicate": skipped,
    }


def undo_auto_admitted_record(vault_dir: Path, record_id: str) -> dict:
    """Safely remove a previously `auto_admitted` record without touching reviewed records."""
    vdir = Path(vault_dir).resolve()
    container, rec_list = _load_records_container(vdir)
    target_idx = None
    for idx, rec in enumerate(rec_list):
        if rec.get("id") == record_id:
            if rec.get("origin") != "auto_admitted" or rec.get("reversible") is not True:
                raise HandsOffIntakeError("MPAI_HANDS_OFF_CANNOT_UNDO_NON_AUTO_RECORD")
            target_idx = idx
            break
    if target_idx is None:
        raise HandsOffIntakeError("MPAI_HANDS_OFF_RECORD_NOT_FOUND")

    removed = rec_list.pop(target_idx)
    (vdir / "records.json").write_bytes(_canonical_bytes(container) + b"\n")

    undo_log = vdir / "auto-admit-undo.jsonl"
    with undo_log.open("a", encoding="utf-8") as f:
        f.write(_canonical_bytes({"action": "undo", "record_id": record_id}).decode("utf-8") + "\n")
    return {"undone_record_id": record_id, "project": removed.get("project"), "remaining_records": len(rec_list)}
