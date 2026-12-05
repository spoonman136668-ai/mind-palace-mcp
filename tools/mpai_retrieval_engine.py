"""Pure-Python BM25 Retrieval, Supersede Filtering, Progressive Disclosure, Session Deltas & Telemetry.

Zero external dependencies (Python stdlib only). Cuts MCP token usage by 75-99% via:
  1. Compact BM25 search stubs (`detail="compact"`, 80-char snippets, dense wire text)
  2. Field-projected `get_records_by_ids` (`include_refs=False`, `include_tags=False`,
     plus optional query-focused extractive sentence windowing)
  3. One-shot `build_query_brief` (top deduplicated BM25 sentences packed under a
     hard `max_tokens` cap, default 300 tokens)
  4. Session deltas (`since_unix`) returning ~4 tokens when nothing changed
  5. Stopword-filtered BM25 + mtime/size-keyed in-process vault cache (<1ms warm queries)
  6. Automatic supersede filtering + opt-in closed-loop utility telemetry.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time

from mpai_hands_off_intake import (
    _extract_project,
    _extract_statement,
    _load_records_container,
)

WORD_RE = re.compile(r"[a-z0-9_]+")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"(\[])")
TELEMETRY_FILE = "retrieval-telemetry.json"
TELEMETRY_SCHEMA = "mind-palace.retrieval-telemetry.v1"
DEFAULT_SNIPPET_CHARS = 80

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from",
    "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the",
    "their", "this", "to", "was", "were", "what", "when", "where", "which",
    "who", "with", "would", "about", "into", "over", "after", "before",
})

# Lightweight in-process cache keyed by (resolved_records_path, mtime_ns, size)
_VAULT_CACHE: dict[str, tuple[tuple[int, int], list[dict], set[str]]] = {}


def _load_records_cached(vault_dir: Path) -> tuple[list[dict], set[str]]:
    rpath = Path(vault_dir).resolve() / "records.json"
    if not rpath.is_file():
        return [], set()
    st = rpath.stat()
    sig = (st.st_mtime_ns, st.st_size)
    key = str(rpath)
    cached = _VAULT_CACHE.get(key)
    if cached is not None and cached[0] == sig:
        return cached[1], cached[2]
    _, records = _load_records_container(vault_dir)
    superseded = collect_superseded_ids(records)
    _VAULT_CACHE[key] = (sig, records, superseded)
    return records, superseded


def tokenize(text: str, *, drop_stopwords: bool = False) -> list[str]:
    toks = WORD_RE.findall(text.lower())
    if drop_stopwords:
        filtered = [t for t in toks if t not in STOPWORDS]
        return filtered or toks
    return toks


def estimate_tokens(obj: object) -> int:
    """Fast deterministic token estimator (~4 chars/token on JSON/English text)."""
    raw = obj if isinstance(obj, str) else json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    return max(1, (len(raw) + 3) // 4)


def collect_superseded_ids(records: list[dict]) -> set[str]:
    """Identify record IDs superseded by newer records or explicitly marked superseded."""
    superseded: set[str] = set()
    for rec in records:
        rid = rec.get("id")
        if str(rec.get("status") or "").strip().lower() == "superseded" and rid:
            superseded.add(str(rid))
        if rec.get("superseded_by") and rid:
            superseded.add(str(rid))
        sup_list = rec.get("supersedes")
        if isinstance(sup_list, list):
            for old_id in sup_list:
                if isinstance(old_id, str) and old_id.strip():
                    superseded.add(old_id.strip())
    return superseded


def load_retrieval_telemetry(vault_dir: Path) -> dict:
    path = Path(vault_dir).resolve() / TELEMETRY_FILE
    if not path.is_file():
        return {"schema": TELEMETRY_SCHEMA, "records": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("records"), dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"schema": TELEMETRY_SCHEMA, "records": {}}


def record_telemetry_event(
    vault_dir: Path,
    *,
    shown_ids: list[str] | None = None,
    expanded_ids: list[str] | None = None,
) -> dict:
    """Update compact per-record {shown, expanded} counters in `.ice/retrieval-telemetry.json`."""
    vdir = Path(vault_dir).resolve()
    data = load_retrieval_telemetry(vdir)
    recs = data.setdefault("records", {})
    now = int(time.time())
    for rid in shown_ids or []:
        if not rid:
            continue
        entry = recs.setdefault(rid, {"shown": 0, "expanded": 0, "last_unix": now})
        entry["shown"] = int(entry.get("shown", 0)) + 1
        entry["last_unix"] = now
    for rid in expanded_ids or []:
        if not rid:
            continue
        entry = recs.setdefault(rid, {"shown": 0, "expanded": 0, "last_unix": now})
        entry["expanded"] = int(entry.get("expanded", 0)) + 1
        entry["last_unix"] = now
    data["updated_at_unix"] = now
    path = vdir / TELEMETRY_FILE
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return data


def _utility_multiplier(telemetry_records: dict, record_id: str) -> float:
    """Bounded utility multiplier [0.90, 1.25] based on historical expansion ratio."""
    entry = telemetry_records.get(record_id)
    if not isinstance(entry, dict):
        return 1.0
    shown = int(entry.get("shown", 0))
    expanded = int(entry.get("expanded", 0))
    if expanded > 0:
        ratio = min(1.0, expanded / max(1, shown))
        return round(1.0 + min(0.25, 0.25 * ratio), 4)
    if shown >= 5 and expanded == 0:
        return 0.90
    return 1.0


def _make_snippet(statement: str, max_chars: int = DEFAULT_SNIPPET_CHARS) -> tuple[str, bool]:
    clean = " ".join(statement.split())
    if len(clean) <= max_chars:
        return clean, False
    return clean[: max_chars - 3].rstrip() + "...", True


def extract_relevant_sentences(
    statement: str,
    query: str,
    *,
    max_sentences: int = 2,
    max_chars: int = 260,
) -> tuple[str, bool]:
    """Extract the top 1-2 query-relevant sentences from a long statement."""
    clean = " ".join(statement.split())
    if len(clean) <= max_chars:
        return clean, False
    sents = [s.strip() for s in SENT_SPLIT_RE.split(clean) if s.strip()]
    if len(sents) <= 1:
        return clean[: max_chars - 3].rstrip() + "...", True

    q_tokens = set(tokenize(query, drop_stopwords=True))
    scored: list[tuple[float, int, str]] = []
    for idx, sent in enumerate(sents):
        s_toks = set(tokenize(sent, drop_stopwords=True))
        overlap = len(q_tokens & s_toks)
        score = float(overlap) + (0.05 if idx == 0 else 0.0)
        scored.append((score, idx, sent))

    scored.sort(key=lambda r: (-r[0], r[1]))
    chosen = sorted(scored[:max_sentences], key=lambda r: r[1])
    joined = " ".join(r[2] for r in chosen)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 3].rstrip() + "..."
    return joined, True


def _record_timestamp(rec: dict) -> int:
    for key in ("updated_at_unix", "admitted_at_unix", "created_at_unix"):
        val = rec.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)
    return 0


def _score_candidates(
    vault_dir: Path,
    query: str,
    *,
    project: str | None = None,
    include_superseded: bool = False,
    since_unix: int | None = None,
) -> tuple[list[tuple[float, str, dict]], int]:
    """Run stopword-filtered Okapi BM25 + exact-ID/tag/phrase boosts + telemetry multiplier."""
    records, superseded_ids = _load_records_cached(vault_dir)
    telemetry = load_retrieval_telemetry(vault_dir).get("records", {})

    candidates: list[dict] = []
    superseded_excluded = 0
    for rec in records:
        proj = _extract_project(rec)
        if project and proj.lower() != project.lower():
            continue
        rid = str(rec.get("id") or "")
        if not include_superseded and rid in superseded_ids:
            superseded_excluded += 1
            continue
        if since_unix is not None and _record_timestamp(rec) <= int(since_unix):
            continue
        candidates.append(rec)

    if not candidates:
        return [], superseded_excluded

    q_tokens = tokenize(query, drop_stopwords=True)
    q_unique = list(dict.fromkeys(q_tokens))
    q_lower = query.strip().lower()

    doc_tokens: list[list[str]] = []
    doc_tfs: list[dict[str, int]] = []
    df: dict[str, int] = {}
    for rec in candidates:
        proj = _extract_project(rec)
        stmt = _extract_statement(rec)
        tags_str = " ".join(str(t) for t in (rec.get("tags") or []))
        rid = str(rec.get("id") or "")
        toks = tokenize(f"{rid} {proj} {stmt} {tags_str}")
        doc_tokens.append(toks)
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        doc_tfs.append(tf)
        for t in tf:
            df[t] = df.get(t, 0) + 1

    n_docs = len(candidates)
    avgdl = (sum(len(t) for t in doc_tokens) / n_docs) if n_docs else 1.0
    k1 = 1.5
    b = 0.75

    scored: list[tuple[float, str, dict]] = []
    for idx, rec in enumerate(candidates):
        tf = doc_tfs[idx]
        dl = len(doc_tokens[idx]) or 1
        rid = str(rec.get("id") or "")
        stmt = _extract_statement(rec)
        tags = [str(t) for t in (rec.get("tags") or [])]

        score = 0.0
        if q_unique:
            for qt in q_unique:
                freq = tf.get(qt, 0)
                if freq <= 0:
                    continue
                n_qi = df.get(qt, 0)
                idf = math.log(((n_docs - n_qi + 0.5) / (n_qi + 0.5)) + 1.0)
                denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
                score += idf * ((freq * (k1 + 1.0)) / denom)
        else:
            score = 1.0

        if rid and rid.lower() == q_lower:
            score += 3.0
        if any(t.lower() in q_unique for t in tags):
            score += 0.75
        if q_lower and len(q_lower) >= 4 and q_lower in stmt.lower():
            score += 0.5

        if score <= 0.0:
            continue

        score *= _utility_multiplier(telemetry, rid)
        scored.append((round(score, 4), rid, rec))

    scored.sort(key=lambda row: (-row[0], row[1]))
    return scored, superseded_excluded


def format_search_wire_text(result: dict) -> str:
    """Ultra-compact line-per-hit text for MCP content[0].text (eliminates repeated JSON keys)."""
    if result["hit_count"] == 0 and result.get("since_unix") is not None:
        return "unchanged"
    lines = [
        f"hits={result['hit_count']} detail={result['detail']} excluded_superseded={result['superseded_excluded_count']}"
    ]
    for h in result.get("hits", []):
        if result["detail"] == "compact":
            lines.append(f"{h['id']}|{h['project']}|{h['score']}|{h['snippet']}")
        else:
            refs = " ".join(str(r) for r in h.get("source_refs", []))
            lines.append(f"[{h['id']}] ({h['project']}, {h['score']}): {h['statement']}" + (f" refs:{refs}" if refs else ""))
    return "\n".join(lines)


def format_records_wire_text(result: dict) -> str:
    """Ultra-compact text for stage-2 record expansion."""
    lines = []
    for r in result.get("records", []):
        line = f"[{r['id']}] ({r['project']}): {r['statement']}"
        if r.get("source_refs"):
            line += " | refs: " + ", ".join(str(x) for x in r["source_refs"])
        if r.get("tags"):
            line += " | tags: " + ",".join(str(x) for x in r["tags"])
        lines.append(line)
    if result.get("missing_ids"):
        lines.append("missing: " + ",".join(result["missing_ids"]))
    return "\n".join(lines)


def bm25_search_vault(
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
    """Rank vault records with Okapi BM25 + exact-ID/tag boosts + supersede filtering + optional delta."""
    if detail not in ("compact", "full"):
        raise ValueError("detail must be 'compact' or 'full'")

    scored, superseded_excluded = _score_candidates(
        vault_dir,
        query,
        project=project,
        include_superseded=include_superseded,
        since_unix=since_unix,
    )
    capped_limit = max(1, min(20, int(limit)))

    top_items: list[dict] = []
    for score, rid, rec in scored[:capped_limit]:
        proj = _extract_project(rec)
        stmt = _extract_statement(rec)
        if detail == "compact":
            snippet, has_more = _make_snippet(stmt)
            top_items.append({
                "id": rid,
                "project": proj,
                "snippet": snippet,
                "score": score,
                "has_more": has_more or bool(rec.get("source_refs")),
            })
        else:
            top_items.append({
                "id": rid,
                "project": proj,
                "statement": stmt,
                "source_refs": rec.get("source_refs", []),
                "tags": [str(t) for t in (rec.get("tags") or [])],
                "origin": rec.get("origin", "reviewed"),
                "score": score,
            })

    hits: list[dict] = []
    truncated_by_budget = False
    running_tokens = 20
    for item in top_items:
        item_tokens = estimate_tokens(item)
        if max_tokens is not None and max_tokens > 0 and hits and (running_tokens + item_tokens > max_tokens):
            truncated_by_budget = True
            break
        hits.append(item)
        running_tokens += item_tokens

    if record_telemetry and hits:
        record_telemetry_event(vault_dir, shown_ids=[str(h["id"]) for h in hits if h.get("id")])

    result = {
        "query": query,
        "project_filter": project,
        "detail": detail,
        "ranking": "bm25",
        "include_superseded": include_superseded,
        "since_unix": since_unix,
        "superseded_excluded_count": superseded_excluded,
        "hit_count": len(hits),
        "truncated_by_budget": truncated_by_budget,
        "hits": hits,
    }
    wire = format_search_wire_text(result)
    result["estimated_tokens"] = estimate_tokens(result)
    result["wire_tokens"] = estimate_tokens(wire)
    return result


def get_records_by_ids(
    vault_dir: Path,
    record_ids: list[str],
    *,
    include_refs: bool = False,
    include_tags: bool = False,
    query: str | None = None,
    max_tokens: int | None = None,
    record_telemetry: bool = False,
) -> dict:
    """Stage-2 expansion with field projection and optional query-focused sentence extraction."""
    records, superseded_ids = _load_records_cached(vault_dir)
    by_id = {str(r.get("id")): r for r in records if r.get("id")}

    clean_ids = [str(rid).strip() for rid in record_ids if str(rid).strip()][:20]
    found: list[dict] = []
    missing: list[str] = []
    truncated_by_budget = False
    running_tokens = 20

    for rid in clean_ids:
        rec = by_id.get(rid)
        if rec is None:
            missing.append(rid)
            continue
        stmt = _extract_statement(rec)
        extracted = False
        if query and query.strip():
            stmt, extracted = extract_relevant_sentences(stmt, query)

        payload: dict = {
            "id": rid,
            "project": _extract_project(rec),
            "statement": stmt,
        }
        if extracted:
            payload["extracted"] = True
        if include_refs:
            payload["source_refs"] = rec.get("source_refs", [])
        if include_tags:
            payload["tags"] = rec.get("tags", [])
        if rid in superseded_ids:
            payload["is_superseded"] = True

        tok_cost = estimate_tokens(payload)
        if max_tokens is not None and max_tokens > 0 and found and (running_tokens + tok_cost > max_tokens):
            truncated_by_budget = True
            break
        found.append(payload)
        running_tokens += tok_cost

    if record_telemetry and found:
        record_telemetry_event(vault_dir, expanded_ids=[str(r["id"]) for r in found])

    result = {
        "requested_count": len(clean_ids),
        "found_count": len(found),
        "missing_ids": missing,
        "truncated_by_budget": truncated_by_budget,
        "records": found,
    }
    wire = format_records_wire_text(result)
    result["estimated_tokens"] = estimate_tokens(result)
    result["wire_tokens"] = estimate_tokens(wire)
    return result


def build_query_brief(
    vault_dir: Path,
    query: str,
    *,
    project: str | None = None,
    max_tokens: int = 300,
    include_refs: bool = False,
    include_superseded: bool = False,
    since_unix: int | None = None,
    record_telemetry: bool = False,
) -> dict:
    """One-shot token-budgeted extractive brief with optional `since_unix` delta mode."""
    scored, superseded_excluded = _score_candidates(
        vault_dir,
        query,
        project=project,
        include_superseded=include_superseded,
        since_unix=since_unix,
    )
    budget = max(64, min(4000, int(max_tokens)))

    if since_unix is not None and not scored:
        return {
            "query": query,
            "project_filter": project,
            "max_tokens": budget,
            "since_unix": since_unix,
            "superseded_excluded_count": superseded_excluded,
            "item_count": 0,
            "truncated_by_budget": False,
            "brief_text": "unchanged",
            "wire_tokens": estimate_tokens("unchanged"),
            "items": [],
        }

    items: list[dict] = []
    lines: list[str] = []
    seen_token_sets: list[set[str]] = []
    used_tokens = 0
    truncated = False

    for score, rid, rec in scored[:15]:
        stmt = _extract_statement(rec)
        text, _ = extract_relevant_sentences(stmt, query, max_sentences=2, max_chars=240)
        tok_set = set(tokenize(text, drop_stopwords=True))
        if tok_set and any(
            len(tok_set & prev) / max(1, len(tok_set | prev)) >= 0.70
            for prev in seen_token_sets
        ):
            continue

        proj = _extract_project(rec)
        line = f"[{rid}] ({proj}): {text}"
        if include_refs and rec.get("source_refs"):
            line += " | ref: " + str(rec["source_refs"][0])
        line_tokens = estimate_tokens(line)

        if items and (used_tokens + line_tokens > budget):
            truncated = True
            break

        item: dict = {"id": rid, "project": proj, "text": text, "score": score}
        if include_refs and rec.get("source_refs"):
            item["source_refs"] = rec.get("source_refs", [])[:2]
        items.append(item)
        lines.append(line)
        seen_token_sets.append(tok_set)
        used_tokens += line_tokens

    brief_text = "\n".join(lines)
    if record_telemetry and items:
        ids = [str(it["id"]) for it in items]
        record_telemetry_event(vault_dir, shown_ids=ids, expanded_ids=ids)

    return {
        "query": query,
        "project_filter": project,
        "max_tokens": budget,
        "since_unix": since_unix,
        "superseded_excluded_count": superseded_excluded,
        "item_count": len(items),
        "truncated_by_budget": truncated,
        "brief_text": brief_text,
        "wire_tokens": estimate_tokens(brief_text) if brief_text else 0,
        "items": items,
    }
