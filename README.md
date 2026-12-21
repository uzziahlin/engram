<div align="center">

# 🧠 Engram

**Long-term memory for AI coding agents**

A local-first memory system that gives your AI coding assistant persistent engineering knowledge — across sessions, across projects, across time.

[![CI](https://github.com/uzziahlin/engram/actions/workflows/ci.yml/badge.svg)](https://github.com/uzziahlin/engram/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.89%2B-orange.svg)](https://www.rust-lang.org/)

[Installation](#-installation) · [Integration](#-integration) · [Tools Reference](#-tools-reference) · [Configuration](#-configuration) · [Architecture](#-architecture)

</div>

---

## Why Engram?

AI coding assistants are powerful — but they forget everything between sessions. Engram fixes this by providing **structured, persistent memory** that any MCP-compatible agent can read and write.

- **🔍 Retrieval-first design** — memories are only useful if they're found. BM25 + intent classification + reranking ensures relevant context surfaces automatically.
- **🏠 100% local** — all data in SQLite on your machine. No cloud, no API keys, no telemetry.
- **📦 Zero config** — works out of the box. Just point your agent at the binary.
- **🔗 MCP standard** — works with any MCP-compatible tool: Claude Code, Cursor, Codex CLI, Windsurf, and more.
- **🏗️ Structured memory types** — not a bag of text. Episodic, Decision, Failure, and Procedural memories each capture different engineering knowledge.

## Memory Types

| Type | What it stores | Example |
|------|---------------|---------|
| **Episodic** | Task history, sessions | "Refactored auth module, touched login.rs and session.rs" |
| **Decision** | Architecture choices + rationale | "Chose SQLite over PostgreSQL for local-first design" |
| **Failure** | Bugs, incidents + root cause | "FTS5 crash on SQL keywords — fixed with phrase query escaping" |
| **Procedural** | Workflows, conventions | "Deploy steps: test → build → tag → push → CI" |

---

## 🚀 Installation

### Quick Install (recommended)

```bash
curl -fsSL https://raw.githubusercontent.com/uzziahlin/engram/main/install.sh | sh
```

This downloads the prebuilt binary for your platform, installs it to `~/.engram/bin/engram`, initializes the database, and **auto-configures any MCP client it detects** (Claude Code, Cursor, Windsurf, Codex CLI, Gemini CLI). Just restart your editor afterward.

**Supported platforms** (auto-detected by the installer):

| OS | Architecture | Target |
|----|--------------|--------|
| macOS | Apple Silicon | `aarch64-apple-darwin` |
| macOS | Intel | `x86_64-apple-darwin` |
| Linux | x86_64 | `x86_64-unknown-linux-gnu` |
| Linux | ARM64 | `aarch64-unknown-linux-gnu` |
| Windows | x86_64 (WSL / Git Bash) | `x86_64-pc-windows-msvc` |

The release binary is self-contained — SQLite is bundled and the git library is pure-Rust, so there are **no system OpenSSL/libgit2 dependencies** to install.

> Environment overrides: `ENGRAM_VERSION=x.y.z` to pin a version, `ENGRAM_INSTALL_DIR=<dir>` for a custom install location.

### Build from Source (developers)

Build locally and run the **same flow as the install script** — build → install to `~/.engram/bin` → init the database → configure detected MCP clients — via the bundled `Makefile`:

```bash
git clone https://github.com/uzziahlin/engram.git
cd engram
make            # build → install → init → configure (equivalent to install.sh)
```

Useful targets (run `make help` for the full list):

| Command | What it does |
|---|---|
| `make` / `make all` | Build, install to `~/.engram/bin`, init the DB, configure MCP clients |
| `make build` | Just compile the release binary |
| `make install` | Build + copy the binary into `INSTALL_DIR` |
| `make configure CLIENTS="claude cursor"` | (Re)configure only the listed MCP clients |
| `make uninstall` | Remove the binary and engram entries from MCP configs (`PURGE=1` also deletes `~/.engram`) |
| `make clean` | Remove cargo build artifacts |

Overridable variables: `INSTALL_DIR` (default `~/.engram/bin`), `CLIENTS` (`auto`, or a space-separated subset of `claude cursor windsurf codex gemini`), `DATA_DIR`, `PURGE`. The Makefile shares its install/configure logic with `install.sh` through `scripts/engram-common.sh`, so both paths behave identically.

Prefer raw cargo? It still works:

```bash
cargo build --release    # binary lands in cargo's target dir (honors CARGO_TARGET_DIR)
cargo install --path .   # or install system-wide into ~/.cargo/bin

cargo build --release --features semantic   # opt-in: local embedding semantic search (larger binary; see [semantic] config)
cargo build --release --features jieba      # opt-in: word-level Chinese tokenization (jieba dictionary, ~5 MB)
```

On macOS the `semantic` build automatically links the system Accelerate.framework for embedding inference (~+81% reindex throughput, zero extra dependencies — see the platform note under Architecture); Linux/Windows builds are unchanged and backend-free.

Requires Rust 1.89+ and a C compiler (only for the bundled SQLite via `rusqlite`; the git layer is pure-Rust `gix`). No external databases or services needed.

### Verify

```bash
# smoke-test the binary — prints usage, no DB or --project needed
engram --help
# run as the MCP server (stdio) — this is what your editor launches with no args:
engram
```

---

## 🔌 Integration

Engram speaks the [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) over stdio. Any MCP-compatible tool can connect.

> 💡 The **Quick Install** script above already writes the correct MCP config for any client it detects — the manual JSON snippets below are only needed for custom setups or if a client wasn't installed at install time.

### Claude Code

Add to your project's `.mcp.json` or your global `~/.claude/settings.json`:

```json
{
  "mcpServers": {
    "engram": {
      "command": "engram",
      "args": []
    }
  }
}
```

Then add to your project's `CLAUDE.md` so Claude knows when to use memory:

```markdown
# Memory Guidelines
When to write:
- After completing significant features → create_episodic
- After making architecture decisions → create_decision
- After fixing bugs → create_failure (with root cause analysis)
- After establishing workflows → create_procedural

When to read:
- Before starting new tasks → search_memory
- Before modifying files → related_files
- When needing project context → architectural_decisions
```

Instead of hand-writing the memory guidelines above, generate them per project:

```bash
engram init-guide            # writes ENGRAM.md (project_id defaults to the dir name)
                             # then asks whether to add `@ENGRAM.md` to CLAUDE.md
```

`@ENGRAM.md` uses Claude Code's import syntax, so the guide loads with your `CLAUDE.md`.

#### Automatic memory formation (hooks)

Instead of relying on the agent remembering to write memories, wire engram to
Claude Code's `Stop` hook and every session is distilled into an episodic
memory automatically. Add to your project's `.claude/settings.json` (or
`~/.claude/settings.json` for all projects):

```json
{
  "hooks": {
    "SessionEnd": [
      {
        "hooks": [
          { "type": "command", "command": "engram hook --project myproj" }
        ]
      }
    ]
  }
}
```

`engram hook` reads the hook payload (transcript path, session id, working
directory) from stdin, distills the session transcript into one episodic
memory tagged `session-import`, and reports `skipped` (not an error) for
sessions with nothing worth recording. `--project` defaults to the payload
`cwd`'s directory name. Pair it with a weekly `engram maintain --apply` to
consolidate duplicates and prune the query log.

`SessionEnd` fires once per session with the complete transcript — the
recommended wiring. `Stop` (every agent turn) also works: imports are
**idempotent per session** — re-importing refreshes the existing memory in
place instead of stacking near-duplicates, so the memory tracks the session
as it grows. Transcripts from Codex CLI (`~/.codex/sessions/**/rollout-*.jsonl`)
and Gemini CLI (`~/.gemini/tmp/<project>/chats/session-*.jsonl`) are parsed
too — the format is sniffed per line.

**Read-side automation (`--brief`)**: `engram install-hooks --brief` additionally
wires a `SessionStart` entry running `engram brief --project <id>`, so every
new session begins with the project's current decisions, recent failures, and
procedures already in context — no searching required:

```bash
engram install-hooks --brief   # SessionEnd (write) + SessionStart (read) in one go
```

#### Gemini CLI

Gemini CLI has native hooks with the same entry shape in
`~/.gemini/settings.json` (project-level: `<dir>/.gemini/settings.json`), and
its `SessionEnd` payload feeds `engram hook` unchanged. One command wires it —
the installer merges into the existing file (which also holds your theme,
auth, `mcpServers`, and other tools' hooks — only engram's own entries are
touched, and a backup is written first):

```bash
engram install-hooks --client gemini --project myproj --brief
```

which is equivalent to adding to `settings.json`:

```json
{
  "hooks": {
    "SessionEnd": [
      { "hooks": [ { "type": "command", "command": "engram hook --project myproj" } ] }
    ],
    "SessionStart": [
      { "hooks": [ { "type": "command", "command": "engram brief --project myproj" } ] }
    ]
  }
}
```

`engram uninstall-hooks --client gemini` removes exactly the engram entries
and leaves every other tool's hooks alone.

### Cursor

Add to your Cursor MCP settings (`Settings → MCP`):

```json
{
  "mcpServers": {
    "engram": {
      "command": "engram",
      "args": []
    }
  }
}
```

### Codex CLI (OpenAI)

Add to `~/.codex/mcp.json`:

```json
{
  "mcpServers": {
    "engram": {
      "command": "engram",
      "args": []
    }
  }
}
```

### Gemini CLI

`~/.gemini/settings.json` uses the same `mcpServers` shape (and also carries
your hooks/theme/auth — the Quick Install script merges without overwriting
when `~/.gemini` exists):

```json
{
  "mcpServers": {
    "engram": {
      "command": "engram",
      "args": []
    }
  }
}
```

### Windsurf

Add to `.windsurf/mcp.json` in your project:

```json
{
  "mcpServers": {
    "engram": {
      "command": "engram",
      "args": []
    }
  }
}
```

### Any MCP Client

Engram uses stdio transport with no required arguments. Point any MCP client at the `engram` binary:

```json
{
  "command": "engram",
  "args": []
}
```

Optional environment variables:
- `RUST_LOG=debug` — enable verbose logging (to stderr, not stdout)

---

## 🛠️ Tools Reference

All tools require a `project_id` parameter for multi-project isolation. `search_memory` also accepts `project_id = "*"` to search across all projects (global knowledge — user preferences, shared workflows).

### Read Tools

| Tool | Description | Key Parameters |
|------|-------------|----------------|
| `session_brief` | One-call context assembly for session start: key decisions, recent failures, active procedures, pending reflection suggestions (+ optional focused search hits) as a text brief + structured sections, within the memory token budget | `project_id`, `focus` |
| `distill_backlog` | Prioritized worklist for the distill loop: raw `session-import` memories awaiting distillation, oldest first, each with `age_days`, `error_count`/`file_count` signals and a content preview | `project_id` |
| `search_memory` | Full-text search across all memory types — results carry each memory's full payload (root_cause/fix, rationale/tradeoffs, steps…) | `query`, `limit`, `memory_type`, `tags`, `before` |
| `get_memory` | Fetch one memory's complete record by id | `memory_type`, `id` |
| `related_files` | Find entities related to a file via relationship graph | `file`, `project_id` |
| `timeline` | Get a timeline of memory events for the past N days | `days`, `project_id` |
| `recent_failures` | List recent failure/incident memories | `limit`, `project_id` |
| `architectural_decisions` | List architecture decision records (current by default — superseded ones only with `include_superseded`) | `limit`, `include_superseded`, `project_id` |
| `query_stats` | Aggregate past search queries by frequency, avg hit count, and adoption (retrieval feedback) | `days`, `limit`, `project_id` |
| `mark_relevance` | Feedback on a search result: `useful` (+0.1 importance, counts as adopted) / `irrelevant` (−0.1) — tunes future rankings | `project_id`, `memory_type`, `id`, `feedback` |

### Write Tools

| Tool | Description | Key Parameters |
|------|-------------|----------------|
| `create_episodic` | Record a task, debug session, or feature implementation | `summary`, `content`, `files_touched`, `importance`, `tags` |
| `create_decision` | Record an architectural or design decision; pass `supersedes` when it replaces an earlier one (old record is flagged + downranked, kept as history) | `title`, `context`, `rationale`, `tradeoffs`, `related_files`, `supersedes` |
| `create_failure` | Record an incident with root cause analysis | `incident`, `root_cause`, `fix`, `prevention`, `severity` |
| `create_procedural` | Record a workflow or convention | `workflow_name`, `steps`, `related_tools` |
| `ingest_commits` | Distill git history into one episodic memory per (type, scope) milestone | `repo_path`, `count`, `project_id` |
| `collect_sources` | Gather structured evidence from a project for bootstrap (no writes) | `repo_path`, `dimensions`, `max_commits`, `project_id` |

> **Write dedup**: the `create_*` tools refuse byte-identical duplicates — they return the existing memory with `status: "duplicate"` instead of writing (toggle with `[retrieval] write_dedup`). Near-duplicate cleanup stays a job for `consolidate_memories`.

### Lifecycle Tools

| Tool | Description | Key Parameters |
|------|-------------|----------------|
| `forget_memory` | Soft-delete (archive) a memory; reversible | `project_id`, `memory_type`, `id` |
| `restore_memory` | Un-archive a memory | `project_id`, `memory_type`, `id` |
| `update_memory` | Patch fields of an existing memory | `project_id`, `memory_type`, `id`, …fields |
| `forget_batch` | Archive by tags/before date (dry-run by default) | `project_id`, `memory_type`, `tags`, `before`, `apply` |
| `list_archived` | List archived (soft-deleted) memories | `project_id`, `memory_type`, `limit` |
| `consolidate_memories` | Detect and archive near-duplicate memories (dry-run by default) | `project_id`, `include_near_dup`, `apply` |

### Reflection Tools

| Tool | Description | Key Parameters |
|------|-------------|----------------|
| `reflect` | Scan active failures for recurring tags and propose preventive procedural rules; dry-run by default, `apply` persists them as pending suggestions | `project_id`, `apply`, `min_occurrences` |
| `list_suggestions` | List pending reflection proposals awaiting confirmation | `project_id` |
| `confirm_suggestion` | Promote a pending proposal into a searchable procedural memory (gated by `[reflection] agent_confirm`) | `project_id`, `id` |
| `reject_suggestion` | Discard a pending proposal without creating a procedural memory | `project_id`, `id` |

### Prompts

Engram also exposes MCP **prompts** (server-side templates any MCP client can fetch):

| Prompt | Description | Arguments |
|-------|-------------|-----------|
| `engram.bootstrap` | Seed memory for an existing project: gather evidence via `collect_sources`, then distill it into structured memories with quality bars | `project_id`, `repo_path`, `dimensions` |
| `engram.distill` | Refine raw `session-import` memories (auto-written by `engram hook`) into clean typed memories: decisions, failures with root cause, procedures | `project_id` |

---

## ⚙️ Configuration

Engram works with zero configuration. Optionally create `~/.engram/config.toml`:

```toml
[storage]
database_path = "~/.engram/memory.db"  # SQLite database location
query_log_retention_days = 90            # `engram maintain` prunes older query_log rows

[retrieval]
default_limit = 10                       # Default result count when a tool omits `limit`
recency_half_life_days = 30              # Recency decay half-life (days) for reranking
intent_routing = true                    # Intent keywords adjust ranking weights (soft); every memory type is always searched
graph_expansion = true                   # Append up to 2 graph-adjacent memories (shared files/tools) below the ranked hits
write_dedup = true                       # create_* returns the existing memory instead of writing a byte-identical copy
# Ranking-signal weights, normalized to sum 1 at load. Relevance (the BM25 /
# semantic match) is the dominant signal; the others only break ties.
weight_relevance = 0.5
weight_recency = 0.15
weight_importance = 0.2
weight_type = 0.15
[context]
context_window_tokens = 200000           # LLM context window size
memory_budget_percent = 15               # % of context for memories

[mcp]
worker_threads = 1                       # Concurrent request handlers (default 1 = FIFO sequential; raise only if your client pipelines independent requests)

[reflection]
min_occurrences = 3                     # minimum active failures sharing a tag before a preventive rule is proposed
agent_confirm = true                    # false → the MCP confirm_suggestion tool refuses; suggestions are
                                         # confirmed only by a human via `engram confirm-suggestion`

[security]                              # Guards for agent-supplied repo_path (prompt-injection defense)
allowed_roots = []                      # Non-empty: ingest/collect only accept paths under these roots
                                         # (home dir and / are always rejected)

[http]                                  # Optional MCP Streamable-HTTP transport (stdio stays the default)
enabled = false                         # true → serve POST /mcp (Bearer-token gated, constant-time compare)
bind = "127.0.0.1:8742"
auth_token = ""                         # REQUIRED when enabled — startup refuses an empty token
                                         # initialize returns an mcp-session-id header; later requests
                                         # must carry it (unknown → 404); DELETE /mcp ends the session

[semantic]                               # Semantic search — only active in builds compiled with --features semantic
enabled = false                          # Turn on embedding-based retrieval
model_id = "sentence-transformers/all-MiniLM-L6-v2"   # fetched once into ~/.engram/models on first run
# model_path = "/path/to/model-dir"      # Air-gapped override: dir with config.json/tokenizer.json/model.safetensors
top_k = 50                               # Vector candidates fused with BM25 (max-injection)
```

Data is stored in `~/.engram/memory.db` by default.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      MCP Client (stdio)                      │
│              Claude Code / Cursor / Codex / ...              │
└──────────────────────────┬──────────────────────────────────┘
                           │ JSON-RPC
┌──────────────────────────▼──────────────────────────────────┐
│                      MCP Server (26 tools)                   │
├─────────────────────────────────────────────────────────────┤
│                   MemoryToolProvider trait                    │
├─────────────┬─────────────────┬─────────────────────────────┤
│  Retrieval  │   Repository    │     Relationship Graph     │
│  Pipeline   │   (SQLite+FTS5) │        (SQLite)            │
├─────────────┤                 ├─────────────────────────────┤
│ Intent →    │  Episodic       │  Entities: File, Fn,        │
│ Route →     │  Decision       │  Module, Service, Commit    │
│ BM25 →      │  Failure        │                             │
│ Rerank →    │  Procedural     │  Relations: DependsOn,      │
│ Assemble    │                 │  Calls, FixedBy, Refs       │
└─────────────┴─────────────────┴─────────────────────────────┘
```

**Key design decisions:**

- **No async runtime** — SQLite is local and synchronous; tokio would add complexity for no benefit
- **Dual-write pipeline** — main tables + FTS5 virtual tables in the same SQLite transaction
- **Project isolation** — all memories scoped by `project_id`, supporting multi-project workflows
- **BM25 via FTS5** — built into SQLite, no external search engine needed
- **CJK-aware search** — Chinese/Japanese/Korean queries get character-level segmentation (spaces inserted between CJK runes), and FTS5 reserved words in a query are escaped so terms like `UNIQUE` or `AND` match as text rather than column filters. The intent classifier recognizes Chinese keywords too (e.g. 调试/修复, 架构/决策).
- **Ranking signals** — `search_memory` reranks BM25 results with weights normalized to sum 1: relevance (the normalized BM25 — or fused semantic — score) dominates; recency (exponential half-life decay against the real clock), per-record `importance`, and a narrow memory-type prior only break ties. Classified intents raise *relevance* (the query matched that domain), never the static priors. The relationship graph contributes second-tier candidates: memories sharing a file/tool entity with the top hits are appended at low rank, marked `graph_neighbor: true`. Decisions replaced via a `supersedes` chain are score-halved and flagged `superseded: true` — history stays reachable but never outranks its replacement.
- **Connection pool + concurrency** — the repository uses an r2d2 pool over WAL-mode SQLite (multi-reader, single-writer via `busy_timeout`); concurrent reads no longer serialize. MCP request handling dispatches to a bounded worker pool (`[mcp] worker_threads`, default 1 = FIFO sequential — safe for stdio clients that pipeline dependent requests; raise only for independent workloads).
- **Semantic search (optional)** — build with `--features semantic` to add local embedding retrieval via [candle](https://github.com/huggingface/candle) (pure Rust, no native runtime). Query and memories are embedded with a BERT model (default all-MiniLM-L6-v2); a candidate's relevance becomes its two-arm reciprocal-rank fusion score — `1/(60+bm25_rank) + 1/(60+cosine_rank)`, each arm contributing only when the candidate ranked in it, normalized to [0,1] with a 0.5 ceiling for single-signal candidates. (The earlier `max(normalized BM25, cosine)` blend was retired: embedding cosine has a heavy noise floor — MiniLM scores unrelated pairs 0.25-0.45, right where weak-but-real BM25 matches land — so the max let noise override lexical evidence; ranks cannot override each other's scale.) Vectors are stored as BLOBs in SQLite and scored by brute-force cosine over the active set (no separate vector index), so semantic search suits thousands — not millions — of memories per project. Texts longer than the model's positional cap (512 tokens) are split into sentence-aligned chunks at blank-line paragraph boundaries (each chunk embedded and stored as its own row, schema v11); a memory matches by its BEST chunk, so the `min_cosine` floor applies at chunk level — a memory enters the vector arm when any of its chunks clears the floor. BM25/FTS always index the full text regardless of length. The model is fetched once into `~/.engram/models/` (or supply `[semantic] model_path` for air-gapped use); inference is fully offline thereafter. **Off by default** — the standard build pulls in none of it and stays self-contained. Archived memories are excluded automatically; changing `model_id` makes existing vectors inert until memories are re-indexed.
- **Evaluating semantic quality manually** — the real-model path cannot run in CI (the first `--features semantic` run downloads ~90 MB of model weights), so verify retrieval quality by hand when it matters: 1) build with `--features semantic` and set `[semantic] enabled = true`; 2) `engram reindex --project myproj` to embed all active memories; 3) run a handful of **paraphrase** queries (same intent, different wording than the stored text) through `search_memory` twice — once with `[semantic] enabled = true`, once `false` — and check the intended memory ranks top-3 in both runs. Paraphrases are the queries semantic search exists for; verbatim keyword queries should not regress. If semantic results are uniformly poor after a `model_id` change, re-run `reindex` (old vectors are inert under a new model).

**Platform note — compute backend is asymmetric by design.** macOS builds of the semantic feature link the system **Accelerate.framework** through candle's `accelerate` backend (declared target-specifically in `Cargo.toml`; the framework ships with the OS, so the binary stays self-contained with zero dynamic dependencies). Measured off→on: reindex throughput **+81%** (same-host same-session 66-69 → 122.6-122.8 rows/s, plus probe-block口径 32.4 → 58.6; the CHANGELOG headline cites **+65%** against the earlier v0.18.0 baseline 74-76 → 122-124 — both baselines are real, only the reference point differs) with zero precision delta. Linux and Windows compile the exact same backend-free candle-core as before: Linux x86_64's counterpart, candle's `mkl` feature, is deliberately NOT enabled (network-fetched, dynamically linked MKL would break the self-contained, offline-friendly release contract) and `aarch64-linux` has no candle backend. GGUF quantized inference was measured and **falsified** for this workload (Q8_0 ran at 0.23-0.35x of base f32 speed — candle's GGUF matmul path is unoptimized for this model shape; the 3.8x disk/memory savings only pay off in air-gapped deployments), so the default f32 path stands on every platform.

---

## 💻 CLI Usage

Engram also works as a command-line tool:

```bash
# Search memories (query uses --query, not a positional arg)
engram search --project myproj --query "authentication refactor"

# Create memories
engram create-episodic --project myproj --summary "Fixed memory leak" --importance 0.7
engram create-decision --project myproj --title "Use SQLite" --context "local-first" --rationale "zero config"
engram create-failure --project myproj --incident "FTS5 crash" --root-cause "..." --fix "..." --prevention "..." --severity 4
engram create-procedural --project myproj --name "deploy" --steps "test,build,push"

# Ingest git history (one memory per type/scope milestone)
engram ingest --project myproj --repo .

# Fetch one memory's full record by id
engram get --project myproj --type failure --id <id>

# Session-start brief: decisions + recent failures + procedures + suggestions
engram brief --project myproj                     # plain text (what a SessionStart hook injects)
engram brief --project myproj --focus "auth"      # also include top search hits for the task

# Retrieval quality: score the golden corpus through the active config
engram eval                                       # per-case table + MRR/NDCG@5/hit@3
engram eval --json                                # machine-readable

# Adoption feedback → importance: dry-run proposals, then apply
engram tune --project myproj --days 30            # evidence-backed ±0.1 proposals
engram tune --project myproj --apply

# Distill a session transcript into a memory (Claude Code, Codex CLI, or
# Gemini CLI JSONL; wire to a Stop/SessionEnd hook)
# NOTE: --transcript takes a SINGLE file path — no shell globs (quoted globs
# are treated literally and unquoted ones break the arg parsing). The hook
# wiring (`engram install-hooks`) resolves the transcript path automatically.
engram session-import --project myproj --transcript ~/.claude/projects/.../session.jsonl --dry-run
engram session-import --project myproj --transcript ~/.codex/sessions/.../rollout-2026-11-01.jsonl --dry-run

# One-shot health pass: dedup + FTS repair + query-log prune + staleness
# report + orphan-entity preview + knowledge gaps (frequent zero-hit queries)
engram maintain --apply

# Store observability: memory counts, retrieval feedback, adoption rates
engram stats --days 30

# Backup (SQLite hot backup, safe while the MCP server runs; keeps newest 10)
engram backup --keep 10

# Export/import memories as JSON (idempotent by id — safe to re-import)
engram export --project myproj --out memories.json
engram import --file memories.json

# View history
engram timeline --project myproj --days 7

# Retrieval feedback: which queries are common / return few results
engram queries --project myproj --days 7
engram recent-failures --project myproj
engram decisions --project myproj

# Generate an agent guide for this project (ENGRAM.md) and optionally import it
engram init-guide --project myproj

# Forget / restore / update individual memories
engram forget --project myproj --type episodic --id <id>
engram restore --project myproj --type episodic --id <id>
engram update --project myproj --type failure --id <id> --set severity=5

# Batch forget by tag (dry-run by default, add --apply to commit)
engram forget-batch --project myproj --tag bootstrap          # preview
engram forget-batch --project myproj --tag bootstrap --apply  # commit

# List archived memories and deduplicate
engram list-archived --project myproj
engram consolidate --project myproj          # report exact duplicates (dry-run)
engram consolidate --project myproj --near   # also report near-duplicates (fuzzy)
engram consolidate --project myproj --apply  # archive duplicates

# Re-index embeddings (requires the `semantic` feature)
engram reindex --project myproj              # re-embed all active memories
engram reindex --project myproj --dry-run    # preview without writing
```

---

## 🔄 Bootstrapping an Existing Project

When you adopt Engram on a project that already has history, the `engram.bootstrap` prompt + `collect_sources` tool seed memory from what's already there — git history, docs, past decisions, CI, fixes — instead of starting from zero.

**How it works:** Engram only *gathers evidence* (it stays local and LLM-free). Your agent reads that evidence and writes the actual memories, following the quality bars in the bootstrap prompt. The result is high-signal, traceable memories — not a noisy dump.

1. Have your MCP client fetch the `engram.bootstrap` prompt (the same guidance is in `docs/bootstrap.md`).
2. The prompt instructs the agent to call `collect_sources`, distill the evidence into the four memory types, and tag everything `bootstrap` for later review/cleanup.

What `collect_sources` gathers per dimension:

| Dimension | Carriers scanned | Target memory |
|-----------|------------------|---------------|
| `git` | commit themes (clustered by type/scope), migration & breaking signals | episodic |
| `decisions` | docs (README/ADR/CLAUDE.md), `// WHY:` / `//!` annotations, dependency manifests | decision |
| `failures` | `fix:` / `hotfix:` commits, CHANGELOG "Fixed" sections | failure |
| `workflow` | CI pipelines, Makefile/justfile/scripts, lint & convention config | procedural |

```bash
# CLI equivalent
engram collect --project myproj --repo .                          # all dimensions
engram collect --project myproj --repo . --dimensions git,decisions
```

Re-running is idempotent — commits already stored as episodic memories are skipped.

---

## 🗺️ Roadmap

- [x] SQLite + FTS5 storage with 4 memory types
- [x] MCP server (stdio transport)
- [x] BM25 retrieval with intent classification
- [x] Relationship graph (entities + relations in SQLite, queried via indexed adjacency)
- [x] Git integration (auto-ingest commits)
- [x] Project bootstrap (collect_sources + prompts)
- [x] CLI interface
- [x] Memory consolidation (dedup + soft-delete lifecycle: forget/restore/update)
- [x] Embedding-based semantic search (candle + RRF fusion, behind the `semantic` feature)
- [x] Reflection engine (failure-to-rule distillation with confirm/reject lifecycle + knowledge-gap reporting via `engram maintain`)
- [x] Write automation (`engram hook` — Claude Code Stop/SessionEnd hooks distill sessions automatically)
- [x] Graph-participating retrieval (shared-entity neighbors as second-tier search candidates)
- [x] HTTP MCP transport (Streamable HTTP via `[http]` config, Bearer-token gated)
- [x] Cross-project global search (`project_id = "*"`)
- [x] Word-level Chinese tokenization (`--features jieba`, auto FTS rebuild on switch)
- [x] Adoption feedback loop (get_memory tracking + `mark_relevance` tool)
- [x] Backup / export / import
- [x] Retrieval eval harness (`engram eval` — golden corpus + MRR/NDCG, pinned regression baselines)
- [x] Feedback-driven tuning (`engram tune` — adoption evidence → bounded importance adjustments)
- [x] Session brief (`session_brief` tool + `engram brief`; SessionStart hook wiring via `install-hooks --brief`)
- [x] Decision supersede chains (`create_decision supersedes=…`)
- [x] Write-time exact-duplicate guard
- [x] Codex CLI transcript import (automatic memory capture beyond Claude Code)
- [x] Gemini CLI capture (transcript import + `install-hooks --client gemini` hook/MCP presets)
- [x] Distill quality loop (`engram.distill` prompt + `distill_backlog` prioritized worklist)
- [x] Cross-type timeline (per-day counts for all four memory types, `memory_type`/`until` filters)
- [ ] Multi-agent memory sharing (auth/scoping design first)

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, code style, and PR guidelines.

## License

[MIT](LICENSE) © 2025-2026 Uzziah
