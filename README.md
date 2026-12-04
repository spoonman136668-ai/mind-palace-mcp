# Mind-Palace MCP

A **zero-dependency, token-efficient, hands-off durable memory MCP server** for AI assistants (Claude Desktop, Cursor, VS Code, Windsurf, Gemini CLI, Codex CLI).

Pure Python 3.10+ stdlib. No vector database required, no paid embedding APIs, no cloud lock-in — your memory lives in a local `.ice/` JSON vault you own.

## Why Mind-Palace?
- **75–90% fewer retrieval tokens:** Okapi BM25 ranking + supersede filtering + dense wire text + one-shot `mindpalace_brief` (hard 300-token cap) + field-projected stage-2 expansion (`mindpalace_get_records`).
- **Hands-off 3-tier safety engine:**
  - **Tier 1 (`AUTO_ADMIT`):** Low-risk, non-conflicting memories save automatically, rebuild local search snapshots, and support 1-command `undo`.
  - **Tier 2 (`QUARANTINE_FOR_REVIEW`):** Secrets/API keys, prompt injections, `__global__` governance rules, and supersede conflicts are automatically quarantined for 1-command `approve` or `dismiss`.
  - **Tier 3 (`SKIP_DUPLICATE`):** O(1) `event_key` dedupe + near-duplicate Jaccard filtering.
- **Two profiles:** `--profile personal` (everyday user notes auto-admit without URLs) or `--profile strict` (requires `source_refs` for engineering/research vaults).
- **Self-improving ranking:** Opt-in local utility telemetry boosts memories that actually get expanded and decays noise.

## 60-Second Quickstart

```bash
git clone https://github.com/spoonman136668-ai/mind-palace-mcp.git
cd mind-palace-mcp
pip install -e .

# Generate drop-in MCP config for Claude Desktop / Cursor / VS Code / Gemini CLI
mind-palace mcp-config --enable-hands-off-write --profile personal --auto-init
```

Paste the printed JSON into your AI client's MCP configuration. On first launch, `--auto-init` creates a clean local `.ice/` vault automatically.

## Common CLI Commands

```bash
# Initialize a clean vault explicitly
mind-palace init

# Import existing Markdown or text notes (idempotent, secret-checked)
mind-palace import --file notes.md --project Personal --profile personal

# One-shot 300-token BM25 brief
mind-palace brief --query "coffee preferences" --max-tokens 300

# Two-stage search -> expand
mind-palace search --query "deployment" --limit 5
mind-palace get --ids auto-1234567890ab

# Review quarantined items
mind-palace quarantine list
mind-palace quarantine approve --target q-1234567890
mind-palace quarantine dismiss --target q-1234567890

# Undo an auto-admitted record
mind-palace undo --record-id auto-1234567890ab
```

## MCP Tools Exposed
- **Read-only (default):** `mindpalace_brief`, `mindpalace_search`, `mindpalace_get_records`, `mindpalace_status`
- **Hands-off write (`--enable-hands-off-write`):** adds `mindpalace_propose_memory`, `mindpalace_undo_memory`, `mindpalace_quarantine`

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## License
MIT
