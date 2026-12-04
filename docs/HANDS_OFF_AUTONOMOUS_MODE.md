# Mind-Palace Hands-Off Autonomous Mode

Mind-Palace now supports a **3-tier hands-off autonomous intake engine** (`tools/mpai_hands_off_intake.py`) and a **cross-platform CLI** (`tools/mpai_public_quickstart_cli.py`) designed to work seamlessly both in private mobile-first workflows and in future public releases.

## How the 3-Tier Policy Works (Zero Paid API Calls)

1. **Tier 1 — `AUTO_ADMIT` (Hands-Off Default):**
   - Low-risk, schema-valid, secret-free, injection-free, non-duplicate proposals with valid `source_refs` are admitted automatically into the vault's `records.json`.
   - Every auto-admitted record is explicitly tagged `origin: "auto_admitted"` and `reversible: true`, recorded in `.ice/processed-event-keys.json` for O(1) duplicate checks, and logged in `auto-admit-undo.jsonl` for 1-command rollback (`undo --record-id <id>`).
2. **Tier 2 — `QUARANTINE_FOR_REVIEW` (Conflict & Safety Gate Only):**
   - Only proposals that touch `__global__` governance, supersede existing records, lack `source_refs`, or trigger secret/prompt-injection filters are parked in `quarantine.jsonl` with a concise 1-tap mobile review summary.
3. **Tier 3 — `SKIP_DUPLICATE` (O(1) Deduplication):**
   - Exact `event_key` matches in `.ice/processed-event-keys.json` or statement near-duplicates (`>= 0.78` Jaccard similarity in the same project) are silently skipped.

## Quick Commands (Windows / macOS / Linux)

```bash
# Check read-only vault status
python3 tools/mpai_public_quickstart_cli.py --vault-dir .ice status

# Initialize a fresh empty vault (for personal testing or future public release)
python3 tools/mpai_public_quickstart_cli.py --vault-dir ~/.mind-palace init

# Run hands-off 3-tier intake on a JSON proposal
python3 tools/mpai_public_quickstart_cli.py --vault-dir ~/.mind-palace propose --file proposal.json

# O(1) check if an event_key was already processed
python3 tools/mpai_public_quickstart_cli.py --vault-dir ~/.mind-palace dedupe --event-key my-key-01

# Print drop-in MCP stdio config for Claude Desktop / Cursor / VS Code / Gemini CLI
python3 tools/mpai_public_quickstart_cli.py --vault-dir ~/.mind-palace mcp-config
```

## Optional GitHub Actions Mobile Auto-Intake Snippet

To run this automatically whenever a comment lands on your intake issue (zero terminal required from mobile), add a workflow in `.github/workflows/mpai-hands-off-intake.yml`:

```yaml
name: Mind-Palace Hands-Off Auto-Intake
on:
  issue_comment:
    types: [created]
jobs:
  auto-intake:
    if: github.event.issue.number == <YOUR_INTAKE_ISSUE_NUMBER> && github.event.comment.author_association == 'OWNER'
    runs-on: [self-hosted, Windows]
    steps:
      - uses: actions/checkout@v4
      - name: Run 3-tier hands-off status check
        run: python -B tools/mpai_public_quickstart_cli.py --vault-dir .ice status
```
