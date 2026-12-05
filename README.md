# Mind-Palace MCP

A **zero-dependency, token-efficient, hands-off durable memory MCP server** for AI assistants (**Claude Desktop, Claude Code, Cursor, VS Code, Windsurf, Gemini CLI, Codex CLI**).

Pure Python 3.10+ stdlib. No vector database, no paid embedding APIs, no cloud account — your memory stays 100% local in a plain JSON folder (`.ice/`) that you own and control.

---

## Why Mind-Palace?
* **75–90% fewer retrieval tokens:** Okapi BM25 search + supersede filtering + dense wire output + one-shot `mindpalace_brief` (hard 300-token cap) + field-projected stage-2 expansion (`mindpalace_get_records`).
* **Hands-off 3-tier safety engine:**
  * **Auto-Admit:** Low-risk, non-conflicting memories save automatically, rebuild your local search index, and can be reversed with 1-command `undo`.
  * **Quarantine:** Potential secrets/API keys, prompt injections, `__global__` governance rules, and conflicting edits that supersede older memories are automatically held in quarantine until you approve or dismiss them.
  * **Dedupe:** O(1) duplicate detection + near-duplicate filtering prevents memory bloat.
* **Self-improving search:** Opt-in local utility tracking gently boosts memories you actually use and decays noise over time — zero LLM calls required.

---

## Verified Benchmarks (300-Record Vault, Pure Python)

Run it yourself in under a second (`python3 tools/mpai_benchmark.py` — 100% synthetic data, zero API keys):

| Retrieval Mode | Avg Tokens / Query | Token Reduction | Accuracy / Latency |
| :--- | ---: | ---: | :--- |
| Legacy full 8-hit JSON dump | 1,097.6 tok | baseline | — |
| Stage-1 compact wire (`mindpalace_search`, 5 hits) | 151.0 tok | **-86.2%** | Recall@3: **10/10** |
| Two-stage (`search` 5 + projected `get_records` 2) | 287.6 tok | **-73.8%** | Superseded hidden: **10/10** |
| One-shot extractive brief (`mindpalace_brief`, 300 cap) | 119.0 tok | **-89.2%** | Median warm latency: **~5.2 ms** |
| Session delta refresh (`since_unix`, unchanged) | 3.0 tok | **-99.7%** | Zero redundant context |

---

## Step-by-Step Setup (Takes ~60 Seconds)

### Prerequisites
* **Python 3.10 or newer** (Windows, macOS, or Linux)
* **Git** (or download the repo ZIP from GitHub)

### 1. Clone and install
```bash
git clone https://github.com/spoonman136668-ai/mind-palace-mcp.git
cd mind-palace-mcp
pip install -e .
```
*(No external packages are downloaded — `mind-palace-mcp` uses only the Python standard library.)*

### 2. Generate your MCP config
For most personal users (hands-off saving, everyday notes allowed without links, automatic vault creation):
```bash
mind-palace mcp-config --enable-hands-off-write --profile personal --auto-init
```

Want **read-only mode** or **strict engineering mode** (requires source links/commits for auto-admit)? See [Choosing Your Mode](#choosing-your-mode) below.

### 3. Paste the JSON into your AI app
Copy the JSON printed in Step 2 into your AI client's MCP configuration file, then restart the app:

| AI App | Where to paste the MCP config |
| :--- | :--- |
| **Claude Desktop (macOS)** | `~/Library/Application Support/Claude/claude_desktop_config.json` |
| **Claude Desktop (Windows)** | `%APPDATA%\Claude\claude_desktop_config.json` |
| **Cursor** | `~/.cursor/mcp.json` (or `.cursor/mcp.json` in a workspace) |
| **VS Code (Copilot / Cline / Roo)** | `.vscode/mcp.json` or your extension's MCP settings JSON |
| **Claude Code / Gemini CLI** | Your CLI's `settings.json` / `mcpServers` block |

If your config file already has other servers under `"mcpServers"`, just paste the `"mind-palace": { ... }` entry inside your existing `"mcpServers"` object.

### 4. Start using it naturally
Once restarted, your AI assistant automatically sees Mind-Palace's tools. You don't need to memorize commands — just talk normally:
* *"Remember that I prefer metric units and live in Eastern Time."* → auto-saved via `mindpalace_propose_memory`
* *"What do you remember about my home network setup?"* → pulled via `mindpalace_brief` (~200–300 tokens)
* *"Show me anything waiting in quarantine."* → checked via `mindpalace_quarantine`
* *"Undo that last memory."* → reverted via `mindpalace_undo_memory`

---

## Choosing Your Mode

| Mode | Command to generate config | Best for |
| :--- | :--- | :--- |
| **Personal Hands-Off** *(recommended)* | `mind-palace mcp-config --enable-hands-off-write --profile personal --auto-init` | Everyday personal assistant memory (notes don't need URLs; secrets & injections still blocked) |
| **Strict Engineering** | `mind-palace mcp-config --enable-hands-off-write --profile strict --auto-init` | Technical/research vaults where every auto-admitted fact must include a `source_refs` link or commit |
| **Read-Only** | `mind-palace mcp-config` | Safe read-only querying of an existing vault (writes disabled) |

*(Tip: Pass `--vault-dir /path/to/my-vault` before any subcommand if you want to store your `.ice/` folder outside the repo, e.g. in Dropbox/iCloud/OneDrive.)*

---

## Everyday CLI Commands

You can also inspect or manage your vault directly from the terminal:

```bash
# Check vault record counts, projects, and pending quarantine items
mind-palace status

# Import existing Markdown or text notes (idempotent — safe to re-run, secrets auto-quarantined)
mind-palace import --file ~/notes.md --project Personal --profile personal

# One-shot 300-token BM25 brief
mind-palace brief --query "travel preferences" --max-tokens 300

# Two-stage search (compact stubs) -> expand only the IDs you want
mind-palace search --query "deployment" --limit 5
mind-palace get --ids auto-1234567890ab

# Review quarantined items
mind-palace quarantine list
mind-palace quarantine approve --target q-1234567890
mind-palace quarantine dismiss --target q-1234567890

# Revert an auto-admitted record
mind-palace undo --record-id auto-1234567890ab

# Rebuild local search snapshots (pure Python, works on Windows/macOS/Linux)
mind-palace rebuild-index
```

---

## MCP Tools Exposed

* **Read-only (always available):**
  * `mindpalace_brief` — Preferred 1-shot lookup: deduplicated BM25 extractive brief under a hard token cap (default `300` tokens).
  * `mindpalace_search` — Stage-1 BM25 search returning compact 80-char stubs (`include_superseded=false` by default).
  * `mindpalace_get_records` — Stage-2 expansion by ID (omits bulky `source_refs` and `tags` by default; supports optional `query` sentence extraction).
  * `mindpalace_status` — Vault record counts, projects, and quarantine queue size.
* **Hands-off write (`--enable-hands-off-write`):**
  * `mindpalace_propose_memory` — Runs the 3-tier safety engine and auto-rebuilds snapshots on `AUTO_ADMIT`.
  * `mindpalace_undo_memory` — 1-command revert of any `auto_admitted` record.
  * `mindpalace_quarantine` — List, approve, or dismiss quarantined proposals.

---

## Using with Web & Mobile AI Chats (Remote HTTP MCP)

Web and mobile AI apps (**Claude.ai**, **ChatGPT custom MCP connectors**, mobile/cloud agents) connect over **HTTPS (`POST /mcp`)** instead of local stdio. Follow these 4 steps on **Windows, macOS, or Linux**:

### Step 1: Generate a private access token
Pick any random secret (at least 16 characters) so only *your* AI client can reach your vault:
```bash
python3 -c "import secrets; print(secrets.token_urlsafe(32))"
```
Copy the printed token (you'll paste it in Steps 2 and 4).

### Step 2: Start Mind-Palace in HTTP mode
* **macOS / Linux:**
  ```bash
  export MIND_PALACE_AUTH_TOKEN="PASTE_YOUR_TOKEN_HERE"
  mind-palace mcp --transport http --port 8765 --enable-hands-off-write --profile personal --auto-init
  ```
* **Windows (PowerShell):**
  ```powershell
  $env:MIND_PALACE_AUTH_TOKEN = "PASTE_YOUR_TOKEN_HERE"
  mind-palace mcp --transport http --port 8765 --enable-hands-off-write --profile personal --auto-init
  ```
*(Quick check: open `http://127.0.0.1:8765/health` in your browser — you should see `{"status":"ok",...}`.)*

### Step 3: Give it an HTTPS URL (free, no port forwarding)
Open a **second terminal** and start a free Cloudflare Tunnel (or use Tailscale Funnel / Fly.io / Render):
* **Install once:** `winget install Cloudflare.cloudflared` (Windows) or `brew install cloudflared` (macOS)
* **Start tunnel:**
  ```bash
  cloudflared tunnel --url http://127.0.0.1:8765
  ```
Copy the `https://....trycloudflare.com` URL it prints.

### Step 4: Connect your web or mobile AI app
In your web AI client's **Connectors / Integrations / Custom MCP** settings, enter:
* **Server URL:** `https://<your-tunnel-url>/mcp`
* **Auth Header:** `Authorization: Bearer PASTE_YOUR_TOKEN_HERE`

That's it — your web and mobile chats now have live access to `mindpalace_brief`, `mindpalace_propose_memory`, `mindpalace_quarantine`, and `mindpalace_undo_memory` (all unauthorized requests are rejected with `401 Unauthorized`).

---

## Syncing Your Vault Privately on GitHub

Want to back up your memories or share them across multiple machines? Keep your vault in a **private** GitHub repo:

1. **Separate Private Vault Repo *(recommended)*:**
   * Create a new **private** GitHub repo (e.g. `my-mind-palace-vault`) and clone it locally.
   * Point Mind-Palace at it with `--vault-dir`:
     ```bash
     mind-palace --vault-dir ~/my-mind-palace-vault/.ice init
     mind-palace --vault-dir ~/my-mind-palace-vault/.ice mcp-config --enable-hands-off-write --profile personal --auto-init
     ```
   * Commit and push `~/my-mind-palace-vault/.ice` privately whenever you want to sync across machines, while keeping `mind-palace-mcp` clean for easy `git pull` updates.
2. **All-in-One Private Copy:**
   * Create your own **private** copy of this repo (via **Use this template → Private** if enabled, or by cloning and pushing to a new private repo — note that GitHub does not allow direct public forks to be made private).
   * Remove `.ice/` from `.gitignore` in your private copy so Git tracks your vault.

---

## Privacy & Safety
* **100% local:** Your memories are stored on your own disk in `.ice/records.json`. Nothing is sent to external APIs or telemetry servers.
* **Git-safe by default:** `.ice/` is listed in `.gitignore` so you won't accidentally commit personal memories if you fork or clone the repo.
* **Built-in guardrails:** Proposals containing API tokens/private keys or prompt-injection phrases are automatically quarantined even in `personal` mode.

## Running Tests
```bash
python3 -m unittest discover -s tests -v
```

## License
[MIT](LICENSE)
