//! Retrieval-quality evaluation harness: a golden corpus + golden query set
//! scored against the REAL search pipeline (intent → BM25 (+filters) →
//! graph expansion → rerank).
//!
//! The ranking math has been rebuilt several times (v0.3 unified ordering,
//! v0.4 ranking rebuild, v0.5 cross-type BM25 calibration) and each change
//! was judged by hand. This module makes retrieval quality measurable:
//!
//! - `seed_corpus` writes a fixed, realistic engineering-knowledge corpus
//!   (deterministic ids, timestamps relative to `now`) into a repository —
//!   including graph-linked rows (shared file entities), Chinese-content
//!   rows, and a second project for global-search cases.
//! - `golden_cases()` returns queries — English and Chinese, across
//!   intents, with optional explicit filters and project scopes — each
//!   with the memory ids a *good* ranking should surface, best first.
//! - `run_eval` pushes every query through `DefaultMemoryProvider::search_core`
//!   and scores the outcome with MRR / NDCG@k / primary-hit@3.
//!
//! `engram eval` runs the same harness from the CLI; the unit tests at the
//! bottom pin the current quality as a regression baseline — an intentional
//! ranking change updates the thresholds (or the corpus) consciously.

use crate::mcp::server::DefaultMemoryProvider;
use crate::models::{DecisionMemory, EpisodicMemory, FailureMemory, ProceduralMemory};
use crate::storage::MemoryRepository;

use anyhow::Result;

/// Project id the golden corpus lives in. Isolated on purpose: the harness
/// never touches a real database (the CLI seeds an in-memory repo).
pub const EVAL_PROJECT: &str = "engram-eval";

/// Second project a few corpus memories live in, so the global-search
/// (`project_id = "*"`) path is exercised against cross-project hits.
pub const EVAL_ALT_PROJECT: &str = "engram-eval-alt";

/// One golden query: `expected` lists memory ids a good ranking surfaces,
/// best match first (grades for NDCG descend with position). The optional
/// filter fields route the case through the corresponding search paths
/// (explicit filters, global scope) — measured, not aspirational.
#[derive(Default)]
pub struct GoldenCase {
    pub id: &'static str,
    pub query: &'static str,
    pub expected: &'static [&'static str],
    /// Explicit `memory_type` filter (None = search all kinds).
    pub memory_type: Option<&'static str>,
    /// Explicit `tags` filter (empty = no tag filter).
    pub tags: &'static [&'static str],
    /// Explicit `before` cutoff, as days before the corpus seeding `now`
    /// (the corpus timestamps are `now - age_days*86400`, so a cutoff
    /// strictly between two ages is deterministic).
    pub before_days: Option<i64>,
    /// Project scope override; None = EVAL_PROJECT, Some("*") = global.
    pub project: Option<&'static str>,
}

/// Plain (unfiltered, EVAL_PROJECT-scoped) golden case — the shape every
/// original case uses.
fn case(id: &'static str, query: &'static str, expected: &'static [&'static str]) -> GoldenCase {
    GoldenCase {
        id,
        query,
        expected,
        memory_type: None,
        tags: &[],
        before_days: None,
        project: None,
    }
}

/// The golden query set. Kept deliberately sharp: each case targets one
/// retrieval behavior — cross-type ranking, intent keywords, CJK, explicit
/// filters, graph expansion, global scope. When a ranking change moves a
/// case here, decide whether the case or the change is wrong — that
/// judgment is the whole point of this harness.
pub fn golden_cases() -> Vec<GoldenCase> {
    vec![
        case(
            "failure-fts5-keywords",
            "FTS5 crash on SQL keywords",
            &["f-fts5-keywords"],
        ),
        case(
            "failure-cjk-backfill",
            "Chinese search returns nothing",
            &["f-cjk-backfill"],
        ),
        case(
            "failure-wal-growth",
            "database file keeps growing WAL",
            &["f-wal-growth"],
        ),
        case(
            "decision-storage",
            "why SQLite instead of Postgres",
            &["d-sqlite-storage"],
        ),
        case(
            "decision-no-async",
            "why no tokio async runtime",
            &["d-no-async"],
        ),
        case(
            "decision-embeddings",
            "embedding model choice local inference",
            &["d-candle-embeddings"],
        ),
        case(
            "episodic-auth-refactor",
            "authentication refactor login session",
            &["e-auth-refactor"],
        ),
        case(
            "episodic-http-transport",
            "HTTP transport bearer token",
            &["e-http-transport"],
        ),
        case("procedural-release", "release 发布流程", &["p-release"]),
        case(
            "procedural-review",
            "code review 代码评审 checklist",
            &["p-review"],
        ),
        case(
            "procedural-incident",
            "incident response steps",
            &["p-incident"],
        ),
        GoldenCase {
            // Both a failure (the incident) and the decision that resolved the
            // strategy are relevant; the failure is the stronger match.
            id: "cross-type-migration",
            query: "migration broke search index",
            expected: &["f-cjk-backfill", "d-sqlite-storage"],
            ..GoldenCase::default()
        },
        // ── Paraphrase cases: queries that do NOT reuse the memory's exact
        // wording. The original set's queries were near-verbatim copies of
        // their targets — it measured lexical echo, not retrieval. These
        // must still rank via partial/synonym overlap.
        case(
            "paraphrase-ship-release",
            "how do we publish a new version",
            &["p-release"],
        ),
        case(
            "paraphrase-db-bloat",
            "database growing maintenance cleanup",
            &["f-wal-growth"],
        ),
        // ── Distractor cases: a near-miss memory shares part of the query
        // vocabulary; the better-matching target must still win.
        GoldenCase {
            // f-auth-expiry shares "login/session/token" with e-auth-refactor;
            // the query's expiry wording must disambiguate.
            id: "distractor-login-expiry",
            query: "login sessions expired immediately after rotation",
            expected: &["f-auth-expiry"],
            ..GoldenCase::default()
        },
        GoldenCase {
            // d-transport-choice discusses transport choice (incl. HTTP); the
            // bearer-token wording belongs to the episodic.
            id: "distractor-bearer-auth",
            query: "HTTP transport bearer token auth",
            expected: &["e-http-transport"],
            ..GoldenCase::default()
        },
        GoldenCase {
            // Exercises the query-term coverage signal: "release" alone hits
            // p-release strongly, but p-review matches 3 of the 4 terms
            // (checklist/review/clippy) and must outrank the single-term hit.
            id: "coverage-release-vs-review",
            query: "release checklist review clippy",
            expected: &["p-review", "p-release"],
            ..GoldenCase::default()
        },
        // ── Graph-expansion case: the corpus now contains memories linked
        // by shared File entities (see e-graph-fuse / e-graph-cache /
        // d-graph-rrf-choice). The query textually hits e-graph-fuse only;
        // the entity-sharing memories must surface as graph_neighbor
        // second-tier results (asserted precisely in the test module —
        // golden scoring only pins the primary hit).
        case(
            "graph-shared-file-neighbor",
            "reciprocal rank fusion candidate lists",
            &["e-graph-fuse"],
        ),
        // ── Filter cases: the explicit memory_type/tags/before paths were
        // completely outside the eval until now. Expected sets are EXACT
        // (asserted in filter_cases_return_exactly_the_expected_set).
        GoldenCase {
            id: "filter-memory-type-failure",
            query: "Chinese search returned nothing",
            expected: &["f-cjk-backfill"],
            memory_type: Some("failure"),
            ..GoldenCase::default()
        },
        GoldenCase {
            // "workflow" matches p-release/p-incident/p-bugfix textually;
            // the tags filter must reduce that to the release-tagged one.
            id: "filter-tags-release",
            query: "workflow",
            expected: &["p-release"],
            tags: &["release"],
            ..GoldenCase::default()
        },
        GoldenCase {
            // p-review (age 16d) predates the cutoff; p-release (age 12d)
            // does not and must be excluded by `before`.
            id: "filter-before-excludes-recent",
            query: "release checklist review clippy",
            expected: &["p-review"],
            before_days: Some(14),
            ..GoldenCase::default()
        },
        // ── CJK cases: Chinese queries against Chinese-content memories
        // (the corpus's Chinese rows used to be zero). cjk-paraphrase is a
        // pure-Chinese rewording — no verbatim sentence overlap.
        case("cjk-lock-direct", "数据库文件被锁死", &["f-cjk-lock"]),
        case(
            "cjk-paraphrase-backup",
            "每天晚上自动备份数据",
            &["p-cjk-backup"],
        ),
        // ── Cross-language cases: Chinese queries against ENGLISH-content
        // memories (slice-3: cross-language recall is a NEW capability of
        // the P2 multilingual model — same-topic EN×CN cosines measured
        // 0.5479 / 0.4887, pinned in `retrieval::embedding`). Query texts
        // stay in the anchor pairs' thematic system (DB lock/WAL growth,
        // nightly backup) and deliberately carry the shared English
        // tokens (`WAL`, `back up the database`): BM25 ranks through
        // those, the semantic arm contributes the cross-language cosine —
        // so the pure-BM25 baselines below stay honest AND the real-model
        // baseline measures the semantic contribution on top.
        case(
            "crosslang-wal-growth",
            "WAL 一直无限增长，从没 checkpoint 过",
            &["f-wal-growth"],
        ),
        case(
            "crosslang-nightly-backup",
            "每天晚上自动备份数据 nightly checkpoint WAL",
            &["p-nightly"],
        ),
        // ── Long-doc tail case (schema v11 chunking): the query targets the
        // TAIL section of a >512-token memory. Under the pre-v11 truncation
        // the tail had NO vector at all (the stored vector was the first-512-
        // token prefix, bit-identical to the whole text's encode); with
        // chunking the tail is its own `chunk_idx` row. BM25 recalls the tail
        // through FTS either way (FTS indexes the full text), so this case
        // keeps the pure-BM25 baseline honest — the semantic-arm contract it
        // exists for is pinned by real_model_golden_rank_baseline: the
        // reindex must store ≥2 chunk rows for e-longdoc-tls (truncation
        // stores exactly one prefix vector) and the tail query's best-chunk
        // cosine must clear the min_cosine floor (the arm can vouch for the
        // tail on its own).
        case(
            "longdoc-tail-recall",
            "TLS certificate rotation automation",
            &["e-longdoc-tls"],
        ),
        // ── Global case: project_id="*" must surface hits from BOTH corpus
        // projects (measured order) with each hit carrying its owning
        // project (asserted in global_search_hits_carry_owner_project).
        GoldenCase {
            id: "global-vector-cache",
            query: "vector cache reload",
            expected: &["e-graph-cache", "e-alt-vector-cache"],
            project: Some("*"),
            ..GoldenCase::default()
        },
    ]
}

/// Body of the long-doc corpus row (`e-longdoc-tls`, schema v11's chunking
/// case): a realistic ops-runbook text comfortably past the model's 512-token
/// positional cap (≈ 1560 tokens through the real tokenizer — `chunk_text`
/// yields 5 chunks per row: 4 steady-state windows + the tail's OWN chunk
/// row; measured by the v0.20.2 reindex_attribution_probe, 2026-12-12), with
/// steady-state filler sections and the ONE distinctive tail topic (TLS
/// certificate rotation) the `longdoc-tail-recall` golden query targets.
/// Every line ends in a sentence terminator or newline, so `chunk_text`'s
/// sentence-boundary snapping can align chunk edges with the section
/// structure.
pub(crate) const LONGDOC_CONTENT: &str = "\
Steady-state notes from the quarterly ingest-fleet assessment. Everything below reflects the fleet as it ran during the last quiet month.

Ingest workers pull each batch from the queue and acknowledge it only after the idempotency key is durably recorded, so a retry after a crash replays the same batch without duplicating events.
Retry storms stay bounded by the jittered backoff schedule; a worker that exhausts its attempts parks the batch in the dead-letter queue with the original payload attached for triage.
Queue lag pages when the oldest pending batch exceeds five minutes, and the runbook response is to shed low-priority topics first rather than widening the worker pool blindly.
Backpressure propagates from the sink consumers upward: when a sink slows, its partition fills and the dispatcher stops scheduling that partition instead of buffering unbounded.
Every worker publishes a heartbeat with its current batch offset; the fleet dashboard treats a missing heartbeat for three intervals as an implicit outage and marks the shard degraded.
Schema drift between producers and the ingest contract fails the batch validation gate before the queue, so a bad producer cannot poison downstream state.
The fleet configuration is regenerated from the template repository every deploy; hand-edits on the nodes are reverted by the config agent within one polling interval.
Observability section: each pipeline stage exports per-batch counters and stage-latency histograms tagged by shard, so a regression is attributable to a specific stage and shard without cross-tagging ambiguity.
The golden dashboard tracks end-to-end delivery latency from producer ack to sink commit; its p99 stayed under 900 milliseconds across the assessment window.
Alert thresholds were re-derived from the quiet-month percentiles rather than copy-carried from the previous quarter, which retired two pages that had fired only on benign weekend dips.
On-call handoffs include the current dead-letter depth and the oldest parked batch id; a handoff without those two numbers is considered incomplete.
The tracing sampler keeps one in ten thousand requests fully traced; sample selection is deterministic on the request id so a replayed trace reconstructs the same path.
Capacity section: the fleet ran at forty percent of its provisioned throughput during the assessment window, leaving headroom for the seasonal spike without an emergency scale-out.
Worker pools are sized against the measured per-batch processing cost, not the provisioned core count; the difference matters when a slow sink inflates the effective batch time.
Disk headroom on the buffer nodes stayed above sixty percent; the compaction cadence reclaims enough space that no buffer node entered the low-water alert band.
Network saturation was observed only during the weekly snapshot window; snapshot traffic is now rate-limited to keep it off the interactive-latency budget.
Failures section: two worker restarts occurred during the window, both caused by the kernel scheduler bug already tracked upstream; neither produced data loss because the batch ack contract held.
One dead-letter spike traced to a producer emitting malformed envelopes; the fix landed on the producer side and the parked batches were replayed after the schema hotfix.
The pager stayed quiet outside business hours for the whole month, which the team treats as the signal that the alert re-derivation succeeded.
Runbook hygiene: every page that fired has a runbook entry; entries missing a decision step were rewritten during the assessment rather than queued for later.
Drills section: the quarterly failover drill ran against a shadow cluster; the switchover took four minutes and the runbook's ordering assumptions held without edits.
The drill exposed one gap: the shadow cluster's queue backlog was not drained before the switchover, so the drill replayed a small tail of batches idempotently, which is acceptable and now documented.
Certificate and secrets handling for the fleet follows the platform defaults; node credentials are short-lived and re-issued on every boot, so a leaked boot credential has a minutes-long blast radius.
Fleet nodes sync their clocks against the internal stratum servers; clock skew alerts fire at fifty milliseconds because the batch ordering assumptions depend on it.
The snapshot restore path was exercised once this quarter; restore time measured under the runbook's thirty-minute objective with the buffer nodes warming from the same snapshot.
Vendor image updates roll through the canary ring first and soak for two days; the rollouts section of the tracker records the soak evidence before the fleet ring proceeds.
Cost section: the fleet's per-event cost stayed flat month over month; the dominant line item remains the buffer node storage, which the compaction cadence keeps within its budget band.
The report generator for the fleet assessment reads the same per-shard counters the dashboards use, so assessment numbers and dashboard numbers cannot drift apart.
Assessors of future quarterly notes should keep the section ordering stable; the diff-based audit tooling assumes the section headers remain in place.
Historical deep dives live in the appendix archive; nothing in this steady-state note should duplicate appendix content, it should only link it.
Appendix links were re-pointed after the docs migration, and every link in this note resolves under the current docs tree.
The fleet's audit log retention follows the platform policy; audit queries from the assessment were answered from the retained window without requesting exceptions.
Nothing in this note changes the batch contract; producers integrating against the ingest interface should rely on the contract document, not these notes.
Quarterly notes are append-only between assessments; corrections arrive as a new dated entry rather than an in-place rewrite of a published section.
Operator feedback on this note's structure goes through the runbook assessment rotation, which owns the section template.

Section 9: TLS certificate rotation automation.
The certificate rotation job renews the edge TLS certificates seven days before expiry, writes the renewed pem file to the secret store, and restarts the proxy listeners without dropping connections.
Rotation alerts fire when the certificate check job cannot reach the ACME endpoint twice in a row, so an operator can renew manually before anything expires.
Every renewal event lands in the audit stream with the serial number of the renewed certificate, which is what the quarterly compliance export reads.
";

/// Seed the golden corpus into `repo`. Ids are fixed (`f-*`/`d-*`/`p-*`/`e-*`)
/// so golden cases can name them; timestamps are `now - age_days*86400` so the
/// reranker's recency decay sees a stable relative ordering regardless of when
/// the harness runs.
pub fn seed_corpus(repo: &MemoryRepository, now: i64) -> Result<()> {
    let ts = |age_days: i64| now - age_days * 86400;

    let failures = [
        FailureMemory {
            id: "f-fts5-keywords".into(),
            project_id: EVAL_PROJECT.into(),
            incident: "FTS5 search crashed when the query contained SQL keywords like UNIQUE"
                .into(),
            root_cause: "Raw user input flowed into the MATCH expression; UNIQUE and AND were \
                         parsed as column filters, not text terms"
                .into(),
            fix: "Escape the query into FTS5 phrase syntax before matching".into(),
            prevention: "Always route search terms through the phrase-quoting sanitizer".into(),
            severity: 4,
            tags: vec!["search".into(), "fts5".into()],
            created_at: ts(9),
            updated_at: ts(9),
        },
        FailureMemory {
            id: "f-cjk-backfill".into(),
            project_id: EVAL_PROJECT.into(),
            incident: "Chinese search returned nothing after the schema migration".into(),
            root_cause: "The FTS tags backfill skipped CJK preprocessing, so migrated Chinese \
                         text was indexed as one unmatchable token"
                .into(),
            fix: "Rebuild the FTS index through the same preprocessing as the write path".into(),
            prevention: "Migrations that rewrite indexed text must reuse the write-path \
                         preprocessing, never a raw SQL copy"
                .into(),
            severity: 3,
            tags: vec!["search".into(), "migration".into(), "cjk".into()],
            created_at: ts(21),
            updated_at: ts(21),
        },
        FailureMemory {
            id: "f-ci-flaky".into(),
            project_id: EVAL_PROJECT.into(),
            incident: "CI pipeline intermittently red on parallel test runs".into(),
            root_cause: "Integration tests shared one SQLite file; concurrent runners                          locked each other"
                .into(),
            fix: "Give each test a throwaway database in its own tempdir".into(),
            prevention: "Never share mutable fixtures across parallel tests".into(),
            severity: 3,
            tags: vec!["ci".into(), "testing".into()],
            created_at: ts(11),
            updated_at: ts(11),
        },
        FailureMemory {
            id: "f-dep-audit".into(),
            project_id: EVAL_PROJECT.into(),
            incident: "Dependency audit flagged an outdated HTTP client with a known CVE"
                .into(),
            root_cause: "The lockfile had not been regenerated after the advisory dropped"
                .into(),
            fix: "Bump the crate, regenerate the lockfile, add an audit step to CI".into(),
            prevention: "cargo audit in CI catches stale vulnerable deps automatically".into(),
            severity: 2,
            tags: vec!["security".into(), "deps".into()],
            created_at: ts(44),
            updated_at: ts(44),
        },
        FailureMemory {
            id: "f-auth-expiry".into(),
            project_id: EVAL_PROJECT.into(),
            incident: "Login sessions expired immediately after the token rotation deploy"
                .into(),
            root_cause: "The rotation wrote new expiry timestamps in milliseconds while the \
                         validator read seconds"
                .into(),
            fix: "Normalize all expiry math to seconds at the session-store boundary".into(),
            prevention: "Keep one time unit per domain concept; assert it in tests".into(),
            severity: 3,
            tags: vec!["auth".into(), "login".into()],
            created_at: ts(28),
            updated_at: ts(28),
        },
        FailureMemory {
            id: "f-wal-growth".into(),
            project_id: EVAL_PROJECT.into(),
            incident: "The database file and its WAL kept growing without bound over months \
                       of use"
                .into(),
            root_cause: "Archived rows kept their FTS and embedding payload; WAL was never \
                         checkpointed"
                .into(),
            fix: "Periodic gc + wal_checkpoint(TRUNCATE) via the maintain command".into(),
            prevention: "Schedule a weekly maintenance pass".into(),
            severity: 2,
            tags: vec!["storage".into(), "ops".into()],
            created_at: ts(35),
            updated_at: ts(35),
        },
        FailureMemory {
            // Chinese-content failure: until this row the CJK query path had
            // zero Chinese-content memories to hit in the eval corpus.
            // Worded to avoid 发/布/流/程 — those chars appear in the
            // procedural-release golden query (发布流程), and per-character
            // CJK tokens carry huge IDF in a mostly-English corpus, easily
            // outranking the intended English hit.
            id: "f-cjk-lock".into(),
            project_id: EVAL_PROJECT.into(),
            incident: "多进程写入时数据库文件被锁死".into(),
            root_cause: "多个进程同时打开同一个数据库文件，写锁互相阻塞".into(),
            fix: "所有写入收敛到同一个进程内的连接池".into(),
            prevention: "不要让多个进程直接写同一个文件".into(),
            severity: 3,
            tags: vec!["storage".into(), "cjk".into()],
            created_at: ts(18),
            updated_at: ts(18),
        },
    ];

    let decisions = [
        DecisionMemory {
            id: "d-sqlite-storage".into(),
            project_id: EVAL_PROJECT.into(),
            title: "Use SQLite with FTS5 as the memory store".into(),
            context: "Need local-first storage with full-text search and zero configuration".into(),
            rationale: "SQLite bundles BM25 via FTS5, needs no server or API keys, and keeps \
                        every memory in one file on the user's machine; Postgres would trade \
                        the local-first guarantee for scale we do not have"
                .into(),
            tradeoffs: "Single-writer concurrency; brute-force vector scan instead of a \
                        dedicated index"
                .into(),
            related_files: vec![],
            tags: vec!["storage".into(), "architecture".into()],
            importance: 0.8,
            superseded_by: None,
            created_at: ts(40),
            updated_at: ts(40),
        },
        DecisionMemory {
            id: "d-no-async".into(),
            project_id: EVAL_PROJECT.into(),
            title: "No async runtime: synchronous SQLite everywhere".into(),
            context: "Whether to build the MCP server on tokio".into(),
            rationale: "SQLite is local and synchronous; an async runtime would add complexity \
                        and dependency weight for no throughput benefit"
                .into(),
            tradeoffs: "Concurrency comes from a bounded worker pool over an r2d2 connection \
                        pool instead of async tasks"
                .into(),
            related_files: vec![],
            tags: vec!["architecture".into()],
            importance: 0.7,
            superseded_by: None,
            created_at: ts(38),
            updated_at: ts(38),
        },
        DecisionMemory {
            id: "d-config-format".into(),
            project_id: EVAL_PROJECT.into(),
            title: "TOML as the user configuration format".into(),
            context: "Choosing the config file format for ~/.engram/config.toml".into(),
            rationale: "TOML maps cleanly onto typed structs with serde, fails loudly on                         typos, and is the Rust-ecosystem default users expect"
                .into(),
            tradeoffs: "Less expressive than YAML for deeply nested data; that ceiling is \
                        far above what a config file here needs"
                .into(),
            related_files: vec![],
            tags: vec!["config".into()],
            importance: 0.5,
            superseded_by: None,
            created_at: ts(33),
            updated_at: ts(33),
        },
        DecisionMemory {
            id: "d-backup-retention".into(),
            project_id: EVAL_PROJECT.into(),
            title: "Online SQLite backups with N-generation retention".into(),
            context: "How to protect the single-file memory database".into(),
            rationale: "The online backup API copies pages without locking out readers; \
                        keeping the last five generations bounds disk usage while covering \
                        a bad-write window of weeks"
                .into(),
            tradeoffs: "Backups are whole-file copies; incremental page-level deltas would \
                        complicate restore for little space win at this scale"
                .into(),
            related_files: vec![],
            tags: vec!["ops".into(), "backup".into()],
            importance: 0.6,
            superseded_by: None,
            created_at: ts(50),
            updated_at: ts(50),
        },
        DecisionMemory {
            id: "d-transport-choice".into(),
            project_id: EVAL_PROJECT.into(),
            title: "stdio as the default MCP transport".into(),
            context: "Which transport the server should primarily speak".into(),
            rationale: "Every MCP client launches stdio servers natively; HTTP adds an auth \
                        surface and a bind address to secure for a single-user local tool"
                .into(),
            tradeoffs: "Remote/multi-client setups need the optional HTTP listener".into(),
            related_files: vec![],
            tags: vec!["transport".into(), "architecture".into()],
            importance: 0.6,
            superseded_by: None,
            created_at: ts(26),
            updated_at: ts(26),
        },
        DecisionMemory {
            id: "d-candle-embeddings".into(),
            project_id: EVAL_PROJECT.into(),
            title: "Local embeddings via pure-Rust candle, feature-gated".into(),
            context: "Semantic search needs an embedding model without a native runtime or \
                      API key"
                .into(),
            rationale: "candle runs BERT inference fully offline in-process; gating it behind a \
                        feature keeps the default binary self-contained"
                .into(),
            tradeoffs: "Brute-force cosine scoring suits thousands of memories, not millions"
                .into(),
            related_files: vec![],
            tags: vec!["retrieval".into(), "semantic".into()],
            importance: 0.6,
            superseded_by: None,
            created_at: ts(18),
            updated_at: ts(18),
        },
        DecisionMemory {
            // Graph-linked decision: shares the embedding_service.rs File
            // entity with e-graph-fuse/e-graph-cache, so graph expansion can
            // surface it (or them) as second-tier neighbors.
            id: "d-graph-rrf-choice".into(),
            project_id: EVAL_PROJECT.into(),
            title: "Combine lexical and vector hits by reciprocal rank".into(),
            context: "How to merge FTS candidates with vector-neighborhood candidates when \
                      their score scales are incomparable"
                .into(),
            rationale: "Rank-based merging is scale-blind: a cosine noise floor and a \
                        calibrated text score each contribute a rank instead of one \
                        overwriting the other"
                .into(),
            tradeoffs: "Ranks discard magnitude; two candidates one rank apart are \
                        treated as close regardless of raw score gaps"
                .into(),
            related_files: vec![
                "src/retrieval/fusion.rs".into(),
                "src/mcp/embedding_service.rs".into(),
            ],
            tags: vec!["retrieval".into(), "semantic".into()],
            importance: 0.6,
            superseded_by: None,
            created_at: ts(22),
            updated_at: ts(22),
        },
    ];

    let procedures = [
        ProceduralMemory {
            id: "p-release".into(),
            project_id: EVAL_PROJECT.into(),
            workflow_name: "Release workflow".into(),
            steps: vec![
                "Run the full test suite".into(),
                "Build the release binary for all targets".into(),
                "Update CHANGELOG and bump the version".into(),
                "Tag the commit and push".into(),
                "Let CI publish the release artifacts".into(),
            ],
            related_tools: vec!["cargo".into(), "git".into()],
            tags: vec!["release".into(), "workflow".into()],
            importance: 0.7,
            created_at: ts(12),
            updated_at: ts(12),
        },
        ProceduralMemory {
            id: "p-review".into(),
            project_id: EVAL_PROJECT.into(),
            workflow_name: "Code review checklist".into(),
            steps: vec![
                "Check tests cover the changed paths".into(),
                "Verify clippy passes with -D warnings".into(),
                "Read the diff for unintended behavior changes".into(),
                "Confirm documentation and CHANGELOG are updated".into(),
            ],
            related_tools: vec![],
            tags: vec!["review".into(), "quality".into()],
            importance: 0.5,
            created_at: ts(16),
            updated_at: ts(16),
        },
        ProceduralMemory {
            id: "p-incident".into(),
            project_id: EVAL_PROJECT.into(),
            workflow_name: "Incident response".into(),
            steps: vec![
                "Reproduce the failure locally".into(),
                "Identify the root cause before fixing".into(),
                "Record a failure memory with root cause and prevention".into(),
                "Verify the fix and close the loop".into(),
            ],
            related_tools: vec![],
            tags: vec!["incident".into(), "workflow".into()],
            importance: 0.6,
            created_at: ts(7),
            updated_at: ts(7),
        },
        ProceduralMemory {
            id: "p-bugfix".into(),
            project_id: EVAL_PROJECT.into(),
            workflow_name: "Bugfix workflow".into(),
            steps: vec![
                "Reproduce the bug with a minimal failing case".into(),
                "Write the regression test first".into(),
                "Fix the cause, not the symptom".into(),
                "Record a failure memory with root cause and prevention".into(),
            ],
            related_tools: vec![],
            tags: vec!["bugfix".into(), "workflow".into()],
            importance: 0.6,
            created_at: ts(20),
            updated_at: ts(20),
        },
        ProceduralMemory {
            id: "p-onboarding".into(),
            project_id: EVAL_PROJECT.into(),
            workflow_name: "New contributor onboarding".into(),
            steps: vec![
                "Clone and build with cargo build".into(),
                "Read the architecture section of the README".into(),
                "Run the test suite once before changing anything".into(),
                "Pick a starter issue labeled good-first-issue".into(),
            ],
            related_tools: vec![],
            tags: vec!["onboarding".into()],
            importance: 0.4,
            created_at: ts(25),
            updated_at: ts(25),
        },
        ProceduralMemory {
            id: "p-nightly".into(),
            project_id: EVAL_PROJECT.into(),
            workflow_name: "Nightly maintenance pass".into(),
            steps: vec![
                "Back up the database".into(),
                "Prune the query log past retention".into(),
                "Consolidate duplicate memories".into(),
                "Checkpoint the WAL".into(),
            ],
            related_tools: vec![],
            tags: vec!["maintenance".into(), "ops".into()],
            importance: 0.5,
            created_at: ts(8),
            updated_at: ts(8),
        },
        ProceduralMemory {
            // Chinese-content procedural; the cjk-paraphrase-backup case
            // queries it with DIFFERENT wording (每晚 vs 每天晚上), so the
            // case measures partial CJK overlap, not verbatim echo.
            // "任务" instead of "流程": 流/程 sit in the procedural-release
            // golden query (发布流程) and per-char CJK tokens carry huge IDF.
            id: "p-cjk-backup".into(),
            project_id: EVAL_PROJECT.into(),
            workflow_name: "每晚维护任务".into(),
            steps: vec![
                "备份整个数据库文件".into(),
                "清理过期的查询日志".into(),
                "合并重复的记忆条目".into(),
            ],
            related_tools: vec![],
            tags: vec!["maintenance".into(), "cjk".into()],
            importance: 0.5,
            created_at: ts(10),
            updated_at: ts(10),
        },
    ];

    let episodic = [
        EpisodicMemory {
            id: "e-auth-refactor".into(),
            project_id: EVAL_PROJECT.into(),
            session_id: "s-auth".into(),
            summary: "Refactored the auth module to token-based sessions".into(),
            content: "Replaced cookie login state in login.rs and session.rs with signed \
                      bearer-token sessions; all login flows now go through one helper"
                .into(),
            files_touched: vec![],
            related_commits: vec![],
            importance: 0.6,
            tags: vec!["auth".into(), "refactor".into()],
            created_at: ts(3),
            updated_at: ts(3),
        },
        EpisodicMemory {
            id: "e-ci-arm-runners".into(),
            project_id: EVAL_PROJECT.into(),
            session_id: "s-ci".into(),
            summary: "Added native ARM runners to the CI build matrix".into(),
            content: "Cross-compiling aarch64 Linux was slower than emulated runners; \
                      native arm64 jobs cut the workflow from 25 minutes to 6"
                .into(),
            files_touched: vec![],
            related_commits: vec![],
            importance: 0.5,
            tags: vec!["ci".into(), "build".into()],
            created_at: ts(5),
            updated_at: ts(5),
        },
        EpisodicMemory {
            id: "e-query-log".into(),
            project_id: EVAL_PROJECT.into(),
            session_id: "s-qlog".into(),
            summary: "Wired the query log and adoption tracking into search".into(),
            content: "Every search now records its result ids; reading a memory later \
                      marks it adopted so rankings can learn from real usage"
                .into(),
            files_touched: vec![],
            related_commits: vec![],
            importance: 0.6,
            tags: vec!["retrieval".into(), "feedback".into()],
            created_at: ts(2),
            updated_at: ts(2),
        },
        EpisodicMemory {
            id: "e-http-transport".into(),
            project_id: EVAL_PROJECT.into(),
            session_id: "s-http".into(),
            summary: "Added the Streamable HTTP MCP transport with bearer auth".into(),
            content: "Optional HTTP listener behind a config flag; startup refuses an empty \
                      auth token; stdio stays the default transport"
                .into(),
            files_touched: vec![],
            related_commits: vec![],
            importance: 0.5,
            tags: vec!["transport".into(), "http".into()],
            created_at: ts(6),
            updated_at: ts(6),
        },
        EpisodicMemory {
            // Graph-linked: e-graph-fuse and e-graph-cache share the
            // embedding_service.rs File entity (as does d-graph-rrf-choice),
            // giving the eval corpus real graph edges — until these the
            // graph-expansion path was dead code in the harness.
            id: "e-graph-fuse".into(),
            project_id: EVAL_PROJECT.into(),
            session_id: "s-fuse".into(),
            summary: "Fused BM25 and vector candidates by reciprocal rank".into(),
            content: "replaced the max-injection score with reciprocal rank fusion across \
                      the two ranked candidate lists"
                .into(),
            files_touched: vec!["src/mcp/embedding_service.rs".into()],
            related_commits: vec![],
            importance: 0.6,
            tags: vec!["retrieval".into(), "semantic".into()],
            created_at: ts(4),
            updated_at: ts(4),
        },
        EpisodicMemory {
            id: "e-graph-cache".into(),
            project_id: EVAL_PROJECT.into(),
            session_id: "s-fuse".into(),
            summary: "Vector cache reloads on PRAGMA data_version change".into(),
            content: "cached embedding vectors are reloaded when another process commits, \
                      so a stale set never serves"
                .into(),
            files_touched: vec![
                "src/mcp/embedding_service.rs".into(),
                "src/storage/repository.rs".into(),
            ],
            related_commits: vec![],
            importance: 0.5,
            tags: vec!["retrieval".into(), "semantic".into()],
            created_at: ts(9),
            updated_at: ts(9),
        },
        EpisodicMemory {
            // Second-project twin for the global-search case: same topic
            // vocabulary as e-graph-cache, different project.
            id: "e-alt-vector-cache".into(),
            project_id: EVAL_ALT_PROJECT.into(),
            session_id: "s-alt".into(),
            summary: "Cross-project vector cache warmup".into(),
            content: "the wildcard project search reloads vector caches per project; this \
                      memory lives in the alt project only"
                .into(),
            files_touched: vec![],
            related_commits: vec![],
            importance: 0.5,
            tags: vec!["retrieval".into()],
            created_at: ts(13),
            updated_at: ts(13),
        },
        EpisodicMemory {
            // The long-doc row (>512 tokens): steady-state ingest-fleet ops
            // notes whose TAIL section (Section 9) carries the one
            // distinctive topic — TLS certificate rotation — that the
            // longdoc-tail-recall query targets. Vocabulary is deliberately
            // disjoint from every other golden query (no release/review/
            // backup/WAL/cache words; the proxy "restarts", it does not
            // "reload"), so the case measures tail recall without cross-case
            // pollution. Body length ≈ 1560 tokens through the real tokenizer:
            // `chunk_text` packs the steady-state paragraphs into 4 windows
            // (one oversized paragraph splits into two sentence-snapped
            // windows) and the tail lands in its OWN chunk_idx row — 5 chunks
            // per row, measured by reindex_attribution_probe 2026-12-12.
            id: "e-longdoc-tls".into(),
            project_id: EVAL_PROJECT.into(),
            session_id: "s-ops".into(),
            summary: "Ingest fleet steady-state ops notes".into(),
            content: LONGDOC_CONTENT.into(),
            files_touched: vec![],
            related_commits: vec![],
            importance: 0.5,
            tags: vec!["ops".into(), "ingest".into()],
            created_at: ts(14),
            updated_at: ts(14),
        },
    ];

    for m in &failures {
        repo.create_failure(m)?;
    }
    for m in &decisions {
        repo.create_decision(m)?;
    }
    for m in &procedures {
        repo.create_procedural(m)?;
    }
    for m in &episodic {
        repo.create_episodic(m)?;
    }
    Ok(())
}

/// Per-case scoring outcome.
#[derive(Debug, Clone)]
pub struct CaseReport {
    pub case_id: String,
    pub query: String,
    pub expected: Vec<String>,
    /// Ranked result ids, in pipeline order.
    pub ranked: Vec<String>,
    /// 1-based rank of the primary (first) expected id; None = miss.
    pub primary_rank: Option<usize>,
    /// 1/rank of the first expected id found (0.0 on total miss).
    pub reciprocal_rank: f64,
    /// NDCG over the top `EVAL_K` results (graded by expected position).
    pub ndcg: f64,
}

/// Aggregate scores over the whole golden set.
#[derive(Debug, Clone)]
pub struct EvalReport {
    pub cases: Vec<CaseReport>,
    pub case_count: usize,
    /// Mean reciprocal rank.
    pub mrr: f64,
    /// Mean NDCG@{EVAL_K}.
    pub ndcg: f64,
    /// Fraction of cases whose primary expected id ranked in the top 3.
    pub primary_hit_at_3: f64,
}

/// Cutoff for NDCG and the returned ranking window.
pub const EVAL_K: usize = 5;

/// Run every golden case through the provider's real search pipeline and
/// score the outcome. `seed_corpus` must have been called on the provider's
/// repository first (see `harness()`). Cases carrying explicit filters or a
/// project override route through the corresponding search paths, so the
/// golden set exercises them end to end.
pub fn run_eval(provider: &DefaultMemoryProvider) -> Result<EvalReport> {
    let mut cases = Vec::new();
    for case in golden_cases() {
        // `before_days` is relative to the corpus seeding `now` (see
        // seed_corpus); harness seeding and this `now` are milliseconds
        // apart, and cutoffs sit between whole-day ages, so the comparison
        // is deterministic.
        let now = jiff::Timestamp::now().as_second();
        let before = case.before_days.map(|d| now - d * 86_400);
        let tags: Vec<String> = case.tags.iter().map(|t| t.to_string()).collect();
        let results = provider.search_core(
            case.query,
            case.project.unwrap_or(EVAL_PROJECT),
            case.memory_type,
            &tags,
            before,
            EVAL_K,
        )?;
        let ranked: Vec<String> = results.iter().map(|r| r.id.clone()).collect();

        let primary_rank = ranked
            .iter()
            .position(|id| id == case.expected[0])
            .map(|i| i + 1);
        let first_hit_rank = case
            .expected
            .iter()
            .filter_map(|e| ranked.iter().position(|id| id == *e))
            .min()
            .map(|i| i + 1);
        let reciprocal_rank = first_hit_rank.map(|r| 1.0 / r as f64).unwrap_or(0.0);

        // Graded relevance by expected position: first expected = len, then
        // descending — a strict ordering signal for NDCG.
        let grade = |idx: usize| (case.expected.len() - idx) as f64;
        let mut dcg = 0.0;
        for (rank_idx, id) in ranked.iter().take(EVAL_K).enumerate() {
            if let Some(exp_idx) = case.expected.iter().position(|e| e == id) {
                dcg += grade(exp_idx) / (rank_idx as f64 + 2.0).log2();
            }
        }
        let ideal_len = case.expected.len().min(EVAL_K);
        let idcg: f64 = (0..ideal_len)
            .map(|i| grade(i) / (i as f64 + 2.0).log2())
            .sum();
        let ndcg = if idcg > 0.0 { dcg / idcg } else { 0.0 };

        cases.push(CaseReport {
            case_id: case.id.to_string(),
            query: case.query.to_string(),
            expected: case.expected.iter().map(|s| s.to_string()).collect(),
            ranked,
            primary_rank,
            reciprocal_rank,
            ndcg,
        });
    }

    let case_count = cases.len();
    let mrr = cases.iter().map(|c| c.reciprocal_rank).sum::<f64>() / case_count as f64;
    let ndcg = cases.iter().map(|c| c.ndcg).sum::<f64>() / case_count as f64;
    let primary_hit_at_3 = cases
        .iter()
        .filter(|c| c.primary_rank.is_some_and(|r| r <= 3))
        .count() as f64
        / case_count as f64;

    Ok(EvalReport {
        cases,
        case_count,
        mrr,
        ndcg,
        primary_hit_at_3,
    })
}

/// Build a provider over a freshly seeded in-memory repository. The harness
/// never opens the user's database.
pub fn harness(config: crate::config::Config) -> Result<DefaultMemoryProvider> {
    let repo = MemoryRepository::new_in_memory()?;
    repo.initialize_schema()?;
    seed_corpus(&repo, jiff::Timestamp::now().as_second())?;
    Ok(DefaultMemoryProvider::new(repo, config))
}

// ─── Scale corpus (shared: scale/saturation tests + `engram bench`) ──────

/// Row count of the standard scale corpus (280 groups × 4 kinds) — the size
/// the scale/saturation tests pin behavior at, and the default scale for
/// `engram bench`.
pub(crate) const SCALE_CORPUS_ROWS: usize = 1120;

/// The needle id seeded by [`seed_scale_corpus`] (the corpus's only
/// "zephyr" row, living in project scale-a).
pub(crate) const SCALE_NEEDLE: &str = "zephyr-migration-decision";

/// Seed a deterministic synthetic scale corpus into `repo`: 4 kinds × 3
/// projects, `rows` rows total (rounded up to the next multiple of 4 — each
/// group writes one episodic, decision, failure and procedural row). Every
/// row combines a rotating topic word (shared across many rows) with
/// row-unique discriminative text: the common word lands in ~1/3 of all
/// rows; `zephyr` in exactly one ([`SCALE_NEEDLE`], group 0, project
/// scale-a). Returns the number of rows written.
pub(crate) fn seed_scale_corpus(repo: &MemoryRepository, rows: usize) -> usize {
    const TOPICS: [&str; 8] = [
        "storage",
        "transport",
        "auth",
        "build",
        "release",
        "search",
        "config",
        "logging",
    ];
    const PROJECTS: [&str; 3] = ["scale-a", "scale-b", "scale-c"];
    // ~33% of rows carry this word — common, but far under the 50% IDF
    // clamp even before per-kind isolation stopped mattering.
    const SCALE_COMMON_WORD: &str = "boilerplate";
    let needle = "zephyr-migration-decision";
    let groups = rows.div_ceil(4);
    let mut rows = 0usize;
    let mut needle_written = false;

    for i in 0..groups {
        let topic = TOPICS[i % TOPICS.len()];
        let project = PROJECTS[i % 7 % 3]; // ~57%/29%/14% split
        let common = if i % 3 == 0 {
            SCALE_COMMON_WORD
        } else {
            "plumbing"
        };
        let disc = format!("marker{i:04}");
        // Length variation: rows with different body lengths score
        // differently for the same term (bm25 length normalization) —
        // without it the formulaic corpus produces exact score ties and
        // no discrimination to assert on.
        let filler = format!("context padding sentence {i} ",).repeat(i % 9);

        let ep = EpisodicMemory {
            id: format!("sc-ep-{i:04}"),
            project_id: project.into(),
            session_id: format!("s{i}"),
            summary: format!("{topic} session {disc}"),
            content: format!("worked on {topic} internals with {disc} and {common} {filler}"),
            files_touched: vec![format!("src/{topic}_{i}.rs")],
            related_commits: vec![],
            importance: 0.5,
            tags: vec![topic.into()],
            created_at: 1_000_000 + i as i64,
            updated_at: 1_000_000 + i as i64,
        };
        let _ = repo.create_episodic(&ep);
        rows += 1;

        let dec = DecisionMemory {
            id: format!("sc-de-{i:04}"),
            project_id: project.into(),
            title: format!("{topic} architecture {disc}"),
            context: format!("{topic} subsystem context {common} {filler}"),
            rationale: format!("{disc} rationale for {topic} design {filler}"),
            tradeoffs: format!("{topic} tradeoffs {common}"),
            related_files: vec![],
            tags: vec![topic.into()],
            importance: 0.5,
            superseded_by: None,
            created_at: 1_000_000 + i as i64,
            updated_at: 1_000_000 + i as i64,
        };
        let _ = repo.create_decision(&if dec.id == "sc-de-0000" {
            // The needle: the ONE row mentioning zephyr. i==0 → project
            // scale-a, topic "storage".
            DecisionMemory {
                id: needle.into(),
                title: "zephyr storage migration".into(),
                context: format!("migrating storage to zephyr {common}"),
                rationale: format!("zephyr handles {topic} load {disc}"),
                tradeoffs: "zephyr is new".into(),
                ..dec
            }
        } else {
            dec
        });
        rows += 1;
        if i == 0 {
            needle_written = true;
        }

        let fai = FailureMemory {
            id: format!("sc-fa-{i:04}"),
            project_id: project.into(),
            incident: format!("{topic} outage {disc}"),
            root_cause: format!("{topic} race in {disc} path {common} {filler}"),
            fix: format!("serialize {disc} access"),
            prevention: "add regression test".into(),
            severity: 3,
            tags: vec![topic.into()],
            created_at: 1_000_000 + i as i64,
            updated_at: 1_000_000 + i as i64,
        };
        let _ = repo.create_failure(&fai);
        rows += 1;

        let pro = ProceduralMemory {
            id: format!("sc-pr-{i:04}"),
            project_id: project.into(),
            workflow_name: format!("{topic} workflow {disc}"),
            steps: vec![
                format!("run {topic} checks for {disc}"),
                format!("verify {common}"),
                format!("record {filler}"),
            ],
            related_tools: vec!["cargo".into()],
            tags: vec![topic.into()],
            importance: 0.5,
            created_at: 1_000_000 + i as i64,
            updated_at: 1_000_000 + i as i64,
        };
        let _ = repo.create_procedural(&pro);
        rows += 1;
    }
    assert!(needle_written);
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retrieval::bm25::BM25Retriever;
    // Semantic golden tests insert rows through the provider trait (the
    // repository rides inside it and eval.rs must not reach into it).
    #[cfg(feature = "semantic")]
    use crate::mcp::server::MemoryToolProvider;

    fn report() -> EvalReport {
        let provider = harness(crate::config::Config::default()).unwrap();
        run_eval(&provider).unwrap()
    }

    #[test]
    fn corpus_seeds_all_types() {
        let repo = MemoryRepository::new_in_memory().unwrap();
        repo.initialize_schema().unwrap();
        seed_corpus(&repo, 1_700_000_000).unwrap();
        // 7 failures + 7 decisions + 7 procedures + 8 episodic = 29 rows
        // (batch 4 added the graph-linked trio, the Chinese pair, and the
        // alt-project episodic; the chunking slice added the long-doc row
        // e-longdoc-tls). Corpus size matters beyond variety: SQLite's
        // bm25 IDF has no +1 smoothing — any term present in >=50% of a
        // table's rows scores ~0 — so a 2-3 row table zeroes most of its own
        // vocabulary.
        assert_eq!(
            repo.list_recent_failures(EVAL_PROJECT, 50).unwrap().len(),
            7
        );
        assert_eq!(
            repo.list_recent_decisions(EVAL_PROJECT, 50).unwrap().len(),
            7
        );
        // Episodic arrays: 7 pre-existing rows (6 EVAL_PROJECT + the
        // alt-project twin) + the long-doc row = 8 across projects.
        assert_eq!(
            repo.list_active_episodic(None).unwrap().len(),
            8,
            "the long-doc row raised the episodic count"
        );
        assert_eq!(
            repo.list_projects().unwrap(),
            vec![EVAL_PROJECT.to_string(), EVAL_ALT_PROJECT.to_string()]
        );
        // Graph edges exist: the shared embedding_service.rs File entity
        // links e-graph-fuse, e-graph-cache, and d-graph-rrf-choice.
        let neighbors = repo
            .neighbor_memories(EVAL_PROJECT, &["e-graph-fuse".to_string()], 5)
            .unwrap();
        let neighbor_ids: std::collections::HashSet<&str> =
            neighbors.iter().map(|(_, id)| id.as_str()).collect();
        assert!(
            neighbor_ids.contains("e-graph-cache") && neighbor_ids.contains("d-graph-rrf-choice"),
            "corpus must carry real graph edges, got {neighbor_ids:?}"
        );
    }

    #[test]
    fn print_metrics_baseline() {
        // Not an assertion — prints current aggregate metrics so baseline
        // re-pinning copies observed numbers. Run with -- --nocapture.
        let r = report();
        println!(
            "METRICS cases={} mrr={:.4} ndcg={:.4} hit@3={:.4}",
            r.case_count, r.mrr, r.ndcg, r.primary_hit_at_3
        );
    }

    #[test]
    fn every_case_finds_its_primary_in_top_3() {
        let r = report();
        let misses: Vec<&CaseReport> = r
            .cases
            .iter()
            .filter(|c| c.primary_rank.is_none_or(|rank| rank > 3))
            .collect();
        assert!(
            misses.is_empty(),
            "golden cases whose primary result fell out of the top 3: {misses:#?}"
        );
    }

    #[test]
    fn aggregate_quality_baseline() {
        // Regression baseline for the CURRENT pipeline. Re-measured 2026-12-02
        // on the v0.9.0 per-bucket search path (search_unified): identical to
        // the numbers first measured 2026-10 after batch 4 extended the
        // corpus 22 → 28 rows and the case set 17 → 24 (graph /
        // explicit-filter / CJK-content / global cases) — MRR 1.000 /
        // NDCG@5 0.9979 / hit@3 100%. The one imperfect case is
        // cross-type-migration (NDCG 0.950): under the whole-corpus IDF
        // the f-fts5-keywords distractor slips between the two expected ids
        // (RR stays 1.0) — the per-type tables suppressed it only because
        // their IDF corpora were isolated, which is exactly the artifact
        // the unified table removes. The pre-batch-4 17-case numbers
        // (1.000 / 0.997 / 100%) still hold case-for-case: no existing
        // expectation moved. A ranking change that moves these numbers
        // must either be a measured improvement (run `engram eval` before
        // and after) or come with an updated corpus/threshold — never a
        // silent drift.
        //
        // History, so the numbers stay honest: the 2026-09 baseline (0.764 /
        // 0.825) was measured with a cross-type calibration bug that zeroed
        // the BM25 contribution entirely (normalize_bm25 negated an
        // already-positive type_best → sigmoid(0) = 0) — those scores came
        // from the reranker's static priors alone. It also predated the
        // query-term coverage signal and the stopword filter. The 0.6.0
        // baseline (1.000 / 1.000) was achieved on the per-type calibration
        // layer whose sigmoid scale was tuned against this same small
        // corpus — it saturated as corpora grew, which is what the unified
        // table + per-query monotone normalization replace.
        //
        // Corpus-size caveat: SQLite bm25 IDF has no +1 smoothing — a term
        // in >=50% of the WHOLE corpus scores ~0 (per-type isolation made
        // that threshold per-kind, zeroing common words in small kinds) — so
        // keep the corpus diverse when adding cases; scale behavior is
        // pinned separately by the scale_corpus_* tests below.
        //
        // Slice-3 update (2026-12, deliberate threshold change): the
        // cross-language cases (crosslang-wal-growth / crosslang-nightly-
        // backup — Chinese queries against ENGLISH-content memories) rank
        // 2/3 under PURE BM25 (measured 2026-12: MRR 0.9551, NDCG 0.9647,
        // hit@3 1.0). Their lexical bridge to the English docs is only the
        // English tokens inside the query (`WAL`, `checkpoint`), while
        // stray CJK per-char tokens (`一`, `数`, `据`, …) surface the
        // Chinese near-neighbors above them — that is lexical retrieval
        // being honest, not a regression, and the cross-language rank
        // contract is carried by the SEMANTIC arm instead (pinned by
        // real_model_golden_rank_baseline + the crosslang stub test
        // below). The MRR floor moves 0.99 → 0.94 to absorb those two
        // designed sub-1.0 ranks (one more rank-1→2 slip anywhere else
        // still breaks it); NDCG and hit@3 floors are unchanged.
        let r = report();
        assert!(r.mrr >= 0.94, "MRR regressed below 0.94: {}", r.mrr);
        assert!(r.ndcg >= 0.95, "NDCG@5 regressed below 0.95: {}", r.ndcg);
        assert!(
            r.primary_hit_at_3 >= 0.99,
            "primary hit@3 regressed: {}",
            r.primary_hit_at_3
        );
    }

    #[test]
    fn metrics_math_on_known_ranking() {
        // Hand-checked: expected [A, B], ranking [B, X, A].
        // RR = 1/1 (B found at rank 1). NDCG@5: grades A=2, B=1.
        // DCG = 1/log2(2) + 2/log2(4) = 1 + 1 = 2. IDCG = 2/log2(2) + 1/log2(3)
        // ≈ 2 + 0.6309 = 2.6309 → NDCG ≈ 0.7604.
        let ranked = ["B".to_string(), "X".to_string(), "A".to_string()];
        let expected = ["A", "B"];
        let first_hit = expected
            .iter()
            .filter_map(|e| ranked.iter().position(|id| id == *e))
            .min()
            .map(|i| i + 1)
            .unwrap();
        assert_eq!(first_hit, 1);
        let grade = |idx: usize| (expected.len() - idx) as f64;
        let mut dcg = 0.0;
        for (i, id) in ranked.iter().take(EVAL_K).enumerate() {
            if let Some(e) = expected.iter().position(|x| *x == id) {
                dcg += grade(e) / (i as f64 + 2.0).log2();
            }
        }
        let idcg: f64 = (0..expected.len().min(EVAL_K))
            .map(|i| grade(i) / (i as f64 + 2.0).log2())
            .sum();
        assert!(
            (dcg - 2.0).abs() < 1e-9,
            "DCG should be exactly 2.0, got {dcg}"
        );
        assert!((dcg / idcg - 0.7604).abs() < 1e-3);
    }

    // ─── Batch 4: graph / filter / negative / CJK / global dimensions ──
    // These pin the search-pipeline dimensions the golden aggregate does
    // not isolate. Every expectation below is measured, not aspirational.

    /// Query textually hits e-graph-fuse; the memories sharing its File
    /// entity must surface as second-tier results flagged graph_neighbor,
    /// ranked below every true hit.
    #[test]
    fn graph_shared_file_entity_surfaces_graph_neighbor() {
        let provider = harness(crate::config::Config::default()).unwrap();
        let results = provider
            .search_core(
                "reciprocal rank fusion candidate lists",
                EVAL_PROJECT,
                None,
                &[],
                None,
                EVAL_K,
            )
            .unwrap();
        let hit_pos = results.iter().position(|r| r.id == "e-graph-fuse");
        assert!(
            hit_pos.is_some_and(|p| p == 0),
            "the textual hit must rank first, got {:?}",
            results.iter().map(|r| r.id.clone()).collect::<Vec<_>>()
        );
        let neighbor = results
            .iter()
            .find(|r| r.id == "e-graph-cache")
            .expect("memory sharing the top hit's File entity must surface");
        assert_eq!(
            neighbor
                .detail
                .get("graph_neighbor")
                .and_then(|v| v.as_bool()),
            Some(true),
            "second-tier graph result must be flagged graph_neighbor"
        );
        let neighbor_pos = results
            .iter()
            .position(|r| r.id == "e-graph-cache")
            .unwrap();
        assert!(
            neighbor_pos > hit_pos.unwrap(),
            "graph neighbor must rank below the true hit"
        );
    }

    /// The filter golden cases must return EXACTLY their expected sets —
    /// filters previously sat completely outside the eval, and the graph /
    /// vector penetration bugs of earlier rounds were exactly "one extra
    /// row leaked through a filter".
    #[test]
    fn filter_cases_return_exactly_the_expected_set() {
        let provider = harness(crate::config::Config::default()).unwrap();
        for case in golden_cases() {
            if !case.id.starts_with("filter-") {
                continue;
            }
            let now = jiff::Timestamp::now().as_second();
            let before = case.before_days.map(|d| now - d * 86_400);
            let tags: Vec<String> = case.tags.iter().map(|t| t.to_string()).collect();
            let results = provider
                .search_core(
                    case.query,
                    case.project.unwrap_or(EVAL_PROJECT),
                    case.memory_type,
                    &tags,
                    before,
                    EVAL_K,
                )
                .unwrap();
            let mut got: Vec<&str> = results.iter().map(|r| r.id.as_str()).collect();
            got.sort_unstable();
            let mut want: Vec<&str> = case.expected.to_vec();
            want.sort_unstable();
            assert_eq!(
                got, want,
                "case {} must return exactly its expected set",
                case.id
            );
        }
    }

    /// A query hitting nothing must return NOTHING — not static-prior
    /// filler. (The 2026-09 era scored 0.764 MRR on reranker priors alone;
    /// this pins that an empty candidate list stays empty end to end.)
    #[test]
    fn zero_hit_query_returns_empty_not_static_fillers() {
        let provider = harness(crate::config::Config::default()).unwrap();
        let results = provider
            .search_core(
                "zzzqxv blorptastic nonexistentterm",
                EVAL_PROJECT,
                None,
                &[],
                None,
                EVAL_K,
            )
            .unwrap();
        assert!(
            results.is_empty(),
            "zero-hit query must return no results, got {:?}",
            results.iter().map(|r| r.id.clone()).collect::<Vec<_>>()
        );
    }

    /// Recall floor: a query whose only match is a weak partial overlap
    /// (AND fails, OR fallback finds one shared term) must still return
    /// that match — recall beats silence for mid-tail queries.
    #[test]
    fn weak_partial_match_still_returned() {
        let provider = harness(crate::config::Config::default()).unwrap();
        let results = provider
            .search_core(
                "xylophone onboarding",
                EVAL_PROJECT,
                None,
                &[],
                None,
                EVAL_K,
            )
            .unwrap();
        assert!(
            results.iter().any(|r| r.id == "p-onboarding"),
            "the only (weak) match must still be returned, got {:?}",
            results.iter().map(|r| r.id.clone()).collect::<Vec<_>>()
        );
    }

    /// Global search must mix both corpus projects and carry each hit's
    /// owning project (the batch-4 global case in the golden set covers
    /// ranking; this pins attribution).
    #[test]
    fn global_search_hits_carry_owner_project() {
        let provider = harness(crate::config::Config::default()).unwrap();
        let results = provider
            .search_core("vector cache reload", "*", None, &[], None, EVAL_K)
            .unwrap();
        let owner_of = |id: &str| -> Option<&str> {
            results
                .iter()
                .find(|r| r.id == id)
                .map(|r| r.project_id.as_str())
        };
        assert_eq!(owner_of("e-graph-cache"), Some(EVAL_PROJECT));
        assert_eq!(owner_of("e-alt-vector-cache"), Some(EVAL_ALT_PROJECT));
        // Every hit must name a corpus project it truly belongs to — no
        // wildcard leakage of an unowned id.
        for r in &results {
            let known = r.project_id == EVAL_PROJECT || r.project_id == EVAL_ALT_PROJECT;
            assert!(
                known,
                "hit {} carries unknown project {}",
                r.id, r.project_id
            );
        }
    }

    // ─── Scale / saturation suite ────────────────────────────────────
    // The golden corpus is 22 rows; these tests pin behavior at ≥1000 rows,
    // where the per-type-table era had two failure modes: (a) the sigmoid
    // calibration (tuned on 22 rows) saturated and lost discrimination, and
    // (b) a common word in ≥50% of a SMALL kind's rows scored ~0 for that
    // kind because IDF was computed per kind. The unified table computes IDF
    // over the whole corpus; relevance is a per-query monotone normalization
    // with no fixed-scale constant. The corpus itself is the module-level
    // [`seed_scale_corpus`], shared with `engram bench`.

    fn scale_repo() -> MemoryRepository {
        let repo = MemoryRepository::new_in_memory().unwrap();
        repo.initialize_schema().unwrap();
        seed_scale_corpus(&repo, SCALE_CORPUS_ROWS);
        repo
    }

    #[test]
    fn scale_corpus_discriminative_query_hits_needle_and_keeps_spread() {
        let repo = scale_repo();
        let rows: i64 = {
            let conn = repo.connection().unwrap();
            conn.query_row("SELECT COUNT(*) FROM memories_fts", [], |r| r.get(0))
                .unwrap()
        };
        let needle = SCALE_NEEDLE;
        assert!(rows >= 1000, "corpus must be >=1000 rows, got {rows}");

        // (a) Discriminative multi-token query: the needle (only row with
        // "zephyr") must be top-1, ranked above ~350 "storage" rows.
        let r = BM25Retriever::search_all(&repo, "zephyr storage", "scale-a", 10).unwrap();
        assert!(!r.is_empty());
        assert_eq!(r[0].id, needle, "needle must rank first: {r:?}");
        assert!(r[0].relevance_score > 0.0);

        // Single common-topic query over the whole corpus: the top of the
        // result set must still DISCRIMINATE (the old sigmoid calibration
        // saturated at scale and tied strong with weak matches). Measured
        // 2026-10 on the 1120-row corpus: max/min ≈ 1.13 across the top
        // 100; the 1.1 threshold catches collapse (ratio → 1.0), not noise.
        let r = BM25Retriever::search_all(&repo, "storage", "*", 100).unwrap();
        assert_eq!(r.len(), 100);
        let max = r[0].relevance_score;
        let min = r
            .iter()
            .map(|x| x.relevance_score)
            .fold(f32::INFINITY, f32::min);
        assert!(
            min > 0.0,
            "top-100 scores must stay positive (got min {min})"
        );
        assert!(
            max / min >= 1.1,
            "top-100 relevance spread collapsed (max {max} / min {min} < 1.1) — saturation regression"
        );
    }

    #[test]
    fn scale_corpus_common_word_still_scores() {
        // (b) A word present in ~1/3 of ALL rows must still produce ranked,
        // non-zero-scored results. Under the per-type tables this was the
        // small-kind zeroing bug: the word sat in >=50% of a 2-3 row kind's
        // corpus and scored ~0 there.
        let repo = scale_repo();
        let r = BM25Retriever::search_all(&repo, "boilerplate", "*", 10).unwrap();
        assert_eq!(r.len(), 10, "a 33%-corpus word has hundreds of matches");
        assert!(
            r.iter().all(|x| x.relevance_score > 0.0),
            "scores must stay positive: {:?}",
            r.iter()
                .map(|x| (x.id.clone(), x.relevance_score))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn scale_corpus_project_scoping_returns_only_that_project() {
        // (c) project hex filter: scoped search must not leak other projects'
        // rows even when they match the same terms.
        let repo = scale_repo();
        let r = BM25Retriever::search_all(&repo, "storage", "scale-b", 10).unwrap();
        assert!(!r.is_empty());
        assert!(
            r.iter().all(|x| x.project_id == "scale-b"),
            "scoped search leaked foreign rows: {:?}",
            r.iter()
                .map(|x| (x.id.clone(), x.project_id.clone()))
                .collect::<Vec<_>>()
        );
    }

    // ─── Semantic golden tests (feature = "semantic") ────────────────
    // The fusion path (EmbeddingService::fuse + the round-7 gates: two-arm
    // RRF, BM25-arm admission, min_cosine floor) was previously only testable
    // with injected scores at the fusion.rs level or with stubs inside mcp's
    // own test module — the golden harness itself always ran pure BM25
    // because a real embedder needs a model download. These tests swap a
    // deterministic lookup-table embedder into the harness provider
    // (DefaultMemoryProvider::swap_embedder_for_test) and pin the fusion
    // behavior END TO END on the golden corpus, in the exact state a
    // deployment reaches after `engram reindex`.
    //
    // Layer-1 scope note: everything here runs on the lookup stub and pins
    // BEHAVIOR CONTRACTS only. Real-model measurements — the Chinese [UNK]
    // rate (MiniLM-era pilot 75.8-87.5%, multilingual default 0%, pinned by
    // cjk_unk_rate_multilingual_zero below), the Chinese cosine distribution
    // against the 0.25 min_cosine floor (pinned by the corrected_pipeline_*
    // anchor tests in retrieval::embedding), and the Chinese BM25 relevance
    // band under jieba vs per-char (model-independent) — belong to dedicated
    // measurement sessions before any gate/threshold behavior changes (see
    // semantic_cjk_heavy_query_degenerates_empty_current_state below for the
    // pinned current state).

    /// Deterministic lookup-table stub embedder for the semantic golden
    /// tests. Texts registered at construction return their axis's unit
    /// vector — two texts sharing an axis are cosine-1 paraphrases; every
    /// OTHER text is assigned the lowest free axis on first embed, so all
    /// unregistered texts are exactly orthogonal to each other and to every
    /// registered axis (cosine 0 < the 0.25 min_cosine floor: they can never
    /// enter the vector arm). Fully deterministic on the fixed corpus and
    /// fixed query set. Third stub embedder in the tree (the private
    /// StubEmbedder in embedding_service.rs and RecordingEmbedder in
    /// server_tests.rs predate it) — promote to a shared test fixture only
    /// if a fourth consumer appears.
    #[cfg(feature = "semantic")]
    struct QueryTargetEmbedder {
        /// Wide enough that the corpus, the queries, and every test-inserted
        /// row each get a private axis.
        dim: usize,
        /// Registered text → its fixed axis (shared by a paraphrase pair).
        axes: std::collections::HashMap<String, usize>,
        /// First-seen axis assignment for unregistered texts, so a repeat
        /// embed of the same text returns the same vector (multi-search
        /// tests re-embed the same query).
        assigned: std::sync::Mutex<std::collections::HashMap<String, usize>>,
    }

    #[cfg(feature = "semantic")]
    impl QueryTargetEmbedder {
        const DIM: usize = 128;

        /// `pairs` maps a text to its axis; give a target's embedding text
        /// and the query the SAME axis to make them cosine-1 paraphrases.
        fn new(pairs: &[(&'static str, usize)]) -> Self {
            Self {
                dim: Self::DIM,
                axes: pairs.iter().map(|(t, a)| (t.to_string(), *a)).collect(),
                assigned: std::sync::Mutex::new(std::collections::HashMap::new()),
            }
        }

        fn unit_vector(&self, axis: usize) -> Vec<f32> {
            let mut v = vec![0.0; self.dim];
            v[axis] = 1.0;
            v
        }

        fn axis_of(&self, text: &str) -> usize {
            if let Some(&axis) = self.axes.get(text) {
                return axis;
            }
            let mut assigned = self.assigned.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&axis) = assigned.get(text) {
                return axis;
            }
            let axis = (0..self.dim)
                .find(|a| {
                    !self.axes.values().any(|&b| b == *a) && !assigned.values().any(|&b| b == *a)
                })
                .expect("QueryTargetEmbedder: out of axes");
            assigned.insert(text.to_string(), axis);
            axis
        }
    }

    #[cfg(feature = "semantic")]
    impl crate::retrieval::embedding::EmbeddingProvider for QueryTargetEmbedder {
        fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
            Ok(texts
                .iter()
                .map(|t| self.unit_vector(self.axis_of(t)))
                .collect())
        }
        fn dim(&self) -> usize {
            self.dim
        }
        fn model_id(&self) -> &str {
            "eval-stub"
        }
    }

    /// Golden harness with `embedder` swapped in and the whole corpus (both
    /// projects) backfilled under the stub's model id — the exact state a
    /// deployment reaches after `engram reindex`. Config-aware form for the
    /// knobs tests need to drive (e.g. `semantic.cjk_bm25_arm_gate`); the
    /// plain `semantic_harness` keeps the default config.
    #[cfg(feature = "semantic")]
    fn semantic_harness_with(
        config: crate::config::Config,
        embedder: QueryTargetEmbedder,
    ) -> Result<DefaultMemoryProvider> {
        let mut provider = harness(config)?;
        provider.swap_embedder_for_test(Box::new(embedder));
        provider.reindex_embeddings(None, false, false)?;
        Ok(provider)
    }

    /// Golden harness with `embedder` swapped in and the whole corpus (both
    /// projects) backfilled under the stub's model id — the exact state a
    /// deployment reaches after `engram reindex`.
    #[cfg(feature = "semantic")]
    fn semantic_harness(embedder: QueryTargetEmbedder) -> Result<DefaultMemoryProvider> {
        semantic_harness_with(crate::config::Config::default(), embedder)
    }

    /// 1-based rank of `id` in an already-ranked result list.
    #[cfg(feature = "semantic")]
    fn rank_of(results: &[crate::retrieval::bm25::SearchResult], id: &str) -> Option<usize> {
        results.iter().position(|r| r.id == id).map(|i| i + 1)
    }

    /// Primary (first) id of an already-ranked result list.
    #[cfg(feature = "semantic")]
    fn results_first_id(results: &[crate::retrieval::bm25::SearchResult]) -> Option<&str> {
        results.first().map(|r| r.id.as_str())
    }

    /// Ids of an already-ranked result list, in rank order.
    #[cfg(feature = "semantic")]
    fn result_ids(results: &[crate::retrieval::bm25::SearchResult]) -> Vec<&str> {
        results.iter().map(|r| r.id.as_str()).collect()
    }

    // Embedding texts of the corpus rows the semantic cases pivot on — must
    // track seed_corpus's wording (the joins are the models' embedding_text:
    // failure = incident + "\n" + root_cause, episodic = summary + "\n" +
    // content). A drift here surfaces as a failing test below, not silence.
    #[cfg(feature = "semantic")]
    const WAL_GROWTH_TEXT: &str = "The database file and its WAL kept growing without bound over months of use\nArchived rows kept their FTS and embedding payload; WAL was never checkpointed";
    #[cfg(feature = "semantic")]
    const QUERY_LOG_TEXT: &str = "Wired the query log and adoption tracking into search\nEvery search now records its result ids; reading a memory later marks it adopted so rankings can learn from real usage";
    #[cfg(feature = "semantic")]
    const GRAPH_CACHE_TEXT: &str = "Vector cache reloads on PRAGMA data_version change\ncached embedding vectors are reloaded when another process commits, so a stale set never serves";
    /// p-nightly's embedding text (procedural = workflow_name + "\n" +
    /// steps joined by spaces), the English-content target of the
    /// crosslang-nightly-backup case.
    #[cfg(feature = "semantic")]
    const NIGHTLY_TEXT: &str = "Nightly maintenance pass\nBack up the database Prune the \
         query log past retention Consolidate duplicate memories Checkpoint the WAL";
    /// f-cjk-lock's embedding text (failure = incident + "\n" + root_cause),
    /// the pivot of the CJK paraphrase case — Chinese text through the same
    /// joins as the English consts above.
    #[cfg(feature = "semantic")]
    const CJK_LOCK_TEXT: &str =
        "多进程写入时数据库文件被锁死\n多个进程同时打开同一个数据库文件，写锁互相阻塞";

    /// Round-7 "paraphrase structural suppression" fix, end to end: the
    /// paraphrase-db-blink golden query shares an axis with its target
    /// (cosine rank 0) while every other row is orthogonal, and the target
    /// must come out at primary rank 1 through fuse → rerank — not
    /// suppressed by whatever BM25 evidence the corpus's lexical rows
    /// produce (the pre-v0.9-A code let a single BM25 arm tie or beat a
    /// perfect cosine match).
    #[cfg(feature = "semantic")]
    #[test]
    fn semantic_rank0_paraphrase_holds_primary_rank() {
        const PARAPHRASE_QUERY: &str = "database growing maintenance cleanup";
        let provider = semantic_harness(QueryTargetEmbedder::new(&[
            (WAL_GROWTH_TEXT, 0),
            (PARAPHRASE_QUERY, 0),
        ]))
        .unwrap();
        let results = provider
            .search_core(PARAPHRASE_QUERY, EVAL_PROJECT, None, &[], None, EVAL_K)
            .unwrap();
        assert_eq!(
            rank_of(&results, "f-wal-growth"),
            Some(1),
            "the semantic rank-0 paraphrase target must hold primary rank, got {:?}",
            results.iter().map(|r| r.id.as_str()).collect::<Vec<_>>()
        );
    }

    /// The round-7 P1-1 BM25-arm gate, end to end: a lexical fluke row that
    /// rides the query's corpus-unique token ("cleanup" — no other row has
    /// it) through the OR fallback lands at 1-of-4 coverage, inside the
    /// measured noise band below `BM25_ARM_MIN_RELEVANCE` — it must NOT
    /// claim a BM25 arm rank that lets it over the semantic rank-0 target.
    /// The fusion.rs pure-function regression, replayed on the real
    /// pipeline: fresh + high importance so that IF the gate leaks the fluke
    /// into the arm at rank 0, its reranker priors beat the target and the
    /// regression is loud.
    #[cfg(feature = "semantic")]
    #[test]
    fn bm25_fluke_noise_cannot_suppress_semantic_rank0() {
        const PARAPHRASE_QUERY: &str = "database growing maintenance cleanup";
        let provider = semantic_harness(QueryTargetEmbedder::new(&[
            (WAL_GROWTH_TEXT, 0),
            (PARAPHRASE_QUERY, 0),
        ]))
        .unwrap();
        // Inserted AFTER reindex, so the write path itself embeds the fluke
        // under the stub — its embedding text is unregistered → orthogonal
        // axis, i.e. no cosine arm either.
        let fluke = provider
            .create_episodic(crate::mcp::server::CreateEpisodicInput {
                project_id: EVAL_PROJECT.into(),
                session_id: "s-fluke".into(),
                summary: "cleanup".into(),
                content: "scheduled the annual zorb festival and repainted the bandstand".into(),
                files_touched: vec![],
                related_commits: vec![],
                importance: 0.9,
                tags: vec!["fluke".into()],
            })
            .unwrap();
        let fluke_id = fluke["id"].as_str().unwrap().to_string();

        let results = provider
            .search_core(PARAPHRASE_QUERY, EVAL_PROJECT, None, &[], None, EVAL_K)
            .unwrap();
        let target_rank = rank_of(&results, "f-wal-growth");
        assert_eq!(
            target_rank,
            Some(1),
            "semantic rank-0 target must outrank the gated fluke, got {:?} (fluke {fluke_id})",
            results.iter().map(|r| r.id.as_str()).collect::<Vec<_>>()
        );
        if let Some(r) = rank_of(&results, &fluke_id) {
            assert!(
                r > target_rank.unwrap(),
                "the fluke (rank {r}) must not outrank the semantic target"
            );
        }
    }

    /// Vector-only materialization: a BM25 zero-hit query (no token overlap
    /// with any corpus row — pinned corpus-wide by
    /// zero_hit_query_returns_empty_not_static_fillers) must still surface
    /// its semantic target, fetched back through the same
    /// archived/wildcard-aware path as BM25 hits with its identity fields
    /// intact — and the caller's explicit filters must apply to the vector
    /// arm too (type_ok / tags_ok / before_ok), not just to the lexical side.
    #[cfg(feature = "semantic")]
    #[test]
    fn vector_only_materialization_respects_explicit_filters() {
        const ZERO_HIT_QUERY: &str = "zzzqxv blorptastic nonexistentterm";
        let provider = semantic_harness(QueryTargetEmbedder::new(&[
            (QUERY_LOG_TEXT, 0),
            (ZERO_HIT_QUERY, 0),
        ]))
        .unwrap();

        let results = provider
            .search_core(ZERO_HIT_QUERY, EVAL_PROJECT, None, &[], None, EVAL_K)
            .unwrap();
        assert_eq!(
            results.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
            vec!["e-query-log"],
            "the zero-hit query must return ONLY the materialized vector-only hit"
        );
        assert_eq!(results[0].project_id, EVAL_PROJECT);
        assert_eq!(results[0].memory_type, "episodic");

        // The same query under a filter the target fails must come back
        // empty — the vector arm must not bypass explicit filters.
        let by_type = provider
            .search_core(
                ZERO_HIT_QUERY,
                EVAL_PROJECT,
                Some("failure"),
                &[],
                None,
                EVAL_K,
            )
            .unwrap();
        assert!(
            by_type.is_empty(),
            "memory_type filter must apply to vector-only hits"
        );
        let by_tags = provider
            .search_core(
                ZERO_HIT_QUERY,
                EVAL_PROJECT,
                None,
                &["nonexistent-tag".to_string()],
                None,
                EVAL_K,
            )
            .unwrap();
        assert!(
            by_tags.is_empty(),
            "tags filter must apply to vector-only hits"
        );
        // e-query-log was seeded 2 days ago; a 3-day cutoff excludes it.
        let now = jiff::Timestamp::now().as_second();
        let by_time = provider
            .search_core(
                ZERO_HIT_QUERY,
                EVAL_PROJECT,
                None,
                &[],
                Some(now - 3 * 86_400),
                EVAL_K,
            )
            .unwrap();
        assert!(
            by_time.is_empty(),
            "before filter must apply to vector-only hits"
        );
    }

    /// The min_cosine floor as behavior: with every vector exactly
    /// orthogonal (all cosines 0 < the 0.25 floor) the vector arm is EMPTY
    /// for every golden case — nothing may be materialized and no vector
    /// rank may be injected, so each case's degenerate ranking must stay an
    /// order-preserving subsequence of the pure-BM25 baseline, starting at
    /// the same head.
    ///
    /// NOT the contract (measured, so the test does not rot into a
    /// tautology): exact list equality with the baseline. Even with an empty
    /// vector arm, `EmbeddingService::fuse` still runs the BM25-arm gate —
    /// sub-`BM25_ARM_MIN_RELEVANCE` candidates lose their arm and (having no
    /// cosine rank either) drop out of the fused list, and the survivors are
    /// re-scored on arm ranks instead of calibrated BM25 relevance. The
    /// CJK-heavy procedural-release/review/incident queries are the observed
    /// fully-empty cases: every candidate sits below the gate — pinned
    /// explicitly per query by
    /// semantic_cjk_heavy_query_degenerates_empty_current_state. What the
    /// floor itself must guarantee is narrower and pinned here: no filler in,
    /// no survivor reordered, no primary moved.
    #[cfg(feature = "semantic")]
    #[test]
    fn all_orthogonal_stub_degenerates_to_bm25_baseline() {
        let degenerate = semantic_harness(QueryTargetEmbedder::new(&[])).unwrap();
        let baseline = harness(crate::config::Config::default()).unwrap();
        let deg = run_eval(&degenerate).unwrap();
        let base = run_eval(&baseline).unwrap();
        for (d, b) in deg.cases.iter().zip(base.cases.iter()) {
            assert_eq!(d.case_id, b.case_id);
            // Order-preserving subsequence: the empty vector arm must add no
            // filler and must not reorder the surviving BM25-arm candidates.
            let mut base_iter = b.ranked.iter();
            for id in &d.ranked {
                assert!(
                    base_iter.any(|x| x == id),
                    "case {}: degenerate result {id} is missing from (or out of order in) the baseline {:?}",
                    d.case_id, b.ranked
                );
            }
            // The head is the primary: when the degenerate run keeps any
            // result, its first must be the baseline's primary.
            if let Some(head) = d.ranked.first() {
                assert_eq!(
                    b.ranked.first(),
                    Some(head),
                    "case {}: the floor must not move the primary result",
                    d.case_id
                );
            }
        }
    }

    /// The observed CJK degradation, pinned as a CURRENT-STATE contract: the
    /// three mixed Chinese/English golden queries (procedural-release /
    /// procedural-review / procedural-incident) come back EMPTY with semantic
    /// enabled under the all-orthogonal stub. Measured on this corpus under
    /// BOTH tokenizers (per-char and jieba): every BM25 candidate's calibrated
    /// relevance lands at ~0.55-0.62 — the query's unmatched CJK tokens
    /// depress the coverage factor — below the 0.7 `BM25_ARM_MIN_RELEVANCE`
    /// gate, and with no cosine rank either (stub vectors all orthogonal) the
    /// gate drops every candidate from the fused list (see
    /// `EmbeddingService::fuse` and
    /// all_orthogonal_stub_degenerates_to_bm25_baseline). Pure BM25 ranks each
    /// query's primary first (aggregate_quality_baseline, MRR 1.000), so
    /// semantic ON is strictly WORSE than semantic OFF for these queries.
    /// This is the documented defect, pinned so it cannot drift silently in
    /// either direction: when a per-language/per-model gate policy lands
    /// (layer-2 measurement first — see the section header comment above),
    /// flip this assertion to non-empty with the primary held.
    ///
    /// (The pure-Chinese "每天晚上自动备份数据" query is ALSO fully empty
    /// under the jieba CI build, but under per-char its target still clears
    /// the gate and surfaces — its emptiness is tokenizer-dependent, so it is
    /// deliberately not pinned here.)
    #[cfg(feature = "semantic")]
    #[test]
    fn semantic_cjk_heavy_query_degenerates_empty_current_state() {
        let degenerate = semantic_harness(QueryTargetEmbedder::new(&[])).unwrap();
        for query in [
            "release 发布流程",
            "code review 代码评审 checklist",
            "incident response steps",
        ] {
            let results = degenerate
                .search_core(query, EVAL_PROJECT, None, &[], None, EVAL_K)
                .unwrap();
            assert!(
                results.is_empty(),
                "the CJK-heavy query {query:?} is an observed fully-empty case under the \
                 semantic gate; a non-empty result means the gate policy changed — re-pin \
                 consciously, got {:?}",
                results.iter().map(|r| r.id.as_str()).collect::<Vec<_>>()
            );
        }
    }

    /// Chinese paraphrase through the same seam: the CJK target's embedding
    /// text and a pure-Chinese paraphrase query share a stub axis (cosine
    /// rank 0) while every other row is orthogonal, and the target must hold
    /// primary rank 1 — the Chinese twin of
    /// semantic_rank0_paraphrase_holds_primary_rank. This pins that the
    /// injection seam and the lookup stub work for CJK text end to end, so
    /// the mixed-query emptiness pinned by
    /// semantic_cjk_heavy_query_degenerates_empty_current_state is a GATE
    /// semantics issue (calibrated BM25 relevance vs the 0.7 threshold), not
    /// an injection-layer issue. Verified under both tokenizers (per-char and
    /// jieba): on this query the target is dual-armed — its BM25 calibrated
    /// relevance clears the gate — so no single-armed tie can displace it.
    #[cfg(feature = "semantic")]
    #[test]
    fn semantic_cjk_shared_axis_paraphrase_holds_rank0() {
        const PARAPHRASE_QUERY: &str = "多个进程并发写同一个数据库文件";
        let provider = semantic_harness(QueryTargetEmbedder::new(&[
            (CJK_LOCK_TEXT, 0),
            (PARAPHRASE_QUERY, 0),
        ]))
        .unwrap();
        let results = provider
            .search_core(PARAPHRASE_QUERY, EVAL_PROJECT, None, &[], None, EVAL_K)
            .unwrap();
        assert_eq!(
            rank_of(&results, "f-cjk-lock"),
            Some(1),
            "the CJK rank-0 paraphrase target must hold primary rank, got {:?}",
            results.iter().map(|r| r.id.as_str()).collect::<Vec<_>>()
        );
    }

    /// Cross-language twins of the two rank-0 paraphrase tests above: the
    /// crosslang golden queries (Chinese) share a stub axis with their
    /// ENGLISH-content targets' embedding texts (cosine rank 0), and each
    /// target must hold primary rank 1 through the full fusion path. Pure
    /// BM25 leaves these primaries at rank 2/3 — the query's lexical bridge
    /// to the English doc is only the English tokens it carries, and stray
    /// CJK per-char tokens surface the Chinese near-neighbors first (see
    /// aggregate_quality_baseline's slice-3 note). The stub pins that a
    /// PERFECT cross-language vector signal overrides that lexical noise
    /// end to end; in production the real model's measured same-topic EN×CN
    /// cosine (0.5479 / 0.4887, pinned in `retrieval::embedding`) is what
    /// carries it, and real_model_golden_rank_baseline is the standing
    /// witness.
    #[cfg(feature = "semantic")]
    #[test]
    fn semantic_crosslang_shared_axis_holds_rank0() {
        const CROSSLANG_WAL_QUERY: &str = "WAL 一直无限增长，从没 checkpoint 过";
        const CROSSLANG_NIGHTLY_QUERY: &str = "每晚的例行任务会自动备份数据并 checkpoint WAL";
        let provider = semantic_harness(QueryTargetEmbedder::new(&[
            (WAL_GROWTH_TEXT, 0),
            (CROSSLANG_WAL_QUERY, 0),
            (NIGHTLY_TEXT, 1),
            (CROSSLANG_NIGHTLY_QUERY, 1),
        ]))
        .unwrap();
        let wal_results = provider
            .search_core(CROSSLANG_WAL_QUERY, EVAL_PROJECT, None, &[], None, EVAL_K)
            .unwrap();
        assert_eq!(
            rank_of(&wal_results, "f-wal-growth"),
            Some(1),
            "the cross-language rank-0 target must hold primary rank, got {:?}",
            result_ids(&wal_results)
        );
        let nightly_results = provider
            .search_core(
                CROSSLANG_NIGHTLY_QUERY,
                EVAL_PROJECT,
                None,
                &[],
                None,
                EVAL_K,
            )
            .unwrap();
        assert_eq!(
            rank_of(&nightly_results, "p-nightly"),
            Some(1),
            "the cross-language rank-0 target must hold primary rank, got {:?}",
            result_ids(&nightly_results)
        );
    }

    /// Global scope through the semantic arm: the `*` wildcard takes the
    /// same (project, model) cache path, fusion must keep every hit's owning
    /// project, and the alt-project twin (also reindexed) must survive
    /// fusion alongside the dual-armed match. Mirrors
    /// global_search_hits_carry_owner_project under fusion — the wildcard
    /// semantic path must not fall back or crash.
    #[cfg(feature = "semantic")]
    #[test]
    fn global_scope_semantic_fusion_keeps_owner_projects() {
        const GLOBAL_QUERY: &str = "vector cache reload";
        let provider = semantic_harness(QueryTargetEmbedder::new(&[
            (GRAPH_CACHE_TEXT, 0),
            (GLOBAL_QUERY, 0),
        ]))
        .unwrap();
        let results = provider
            .search_core(GLOBAL_QUERY, "*", None, &[], None, EVAL_K)
            .unwrap();
        // Dual-armed (BM25 + cosine rank 0) → the semantic match tops the list.
        assert_eq!(
            results.first().map(|r| r.id.as_str()),
            Some("e-graph-cache"),
            "the dual-armed semantic match must rank first, got {:?}",
            results.iter().map(|r| r.id.as_str()).collect::<Vec<_>>()
        );
        assert_eq!(
            results
                .iter()
                .find(|r| r.id == "e-graph-cache")
                .map(|r| r.project_id.as_str()),
            Some(EVAL_PROJECT)
        );
        let alt = results
            .iter()
            .find(|r| r.id == "e-alt-vector-cache")
            .expect("alt-project twin must survive fusion in global scope");
        assert_eq!(alt.project_id, EVAL_ALT_PROJECT);
        // No wildcard leakage of an unowned id (same contract as the BM25
        // global test).
        for r in &results {
            assert!(
                r.project_id == EVAL_PROJECT || r.project_id == EVAL_ALT_PROJECT,
                "wildcard hit {} carries unknown project {}",
                r.id,
                r.project_id
            );
        }
    }

    /// The flip side of semantic_cjk_heavy_query_degenerates_empty_current_state
    /// — that test's doc says: "when a per-language/per-model gate policy
    /// lands, flip this assertion to non-empty with the primary held". The
    /// policy landed as `SemanticConfig::cjk_bm25_arm_gate` (default None =
    /// the pinned empty state stays bit-for-bit; THIS test pins the opt-in
    /// flip): with a CJK gate configured, the Chinese-mixed golden queries
    /// AND the pure-Chinese backup query return non-empty results with
    /// their primary in the list.
    ///
    /// Measured on this corpus under BOTH tokenizers (per-char and jieba):
    /// the primaries' calibrated BM25 relevance is 0.48 / 0.5357 per-char
    /// and 0.5667 / 0.61 jieba (mixed queries) plus 0.5125 jieba / 0.7400
    /// per-char (the pure-Chinese backup query) — every one above the
    /// calibrated 0.45, every one below the English-calibrated 0.7 (layer-2
    /// anchor-2 measurement, see `fusion::BM25_ARM_MIN_RELEVANCE` for the
    /// full band table, including the 0.4269 per-char fluke that 0.45
    /// blocks). 0.45 clears under BOTH builds (0.5125 jieba and 0.7400
    /// per-char), so the backup case needs no cfg split — the
    /// tokenizer-dependent baseline emptiness of that query stays
    /// deliberately not pinned in
    /// semantic_cjk_heavy_query_degenerates_empty_current_state. With the
    /// stub's vectors all orthogonal (empty cosine arm) the ONLY thing
    /// un-empting these queries is the gate change — nothing else could
    /// have.
    ///
    /// Deliberately NOT flipped: `incident response steps` — pure English,
    /// zero CJK characters, so the language gate must not apply to it. Its
    /// degenerate emptiness (calibrated 0.5667 < 0.7) is the query_best/
    /// coverage compound mechanism, a different defect the CJK split does
    /// not touch (layer-2 anchors 2/4 own it); pinned empty here so the
    /// gate's scope stays honest.
    #[cfg(feature = "semantic")]
    #[test]
    fn cjk_bm25_arm_gate_config_rescues_cjk_mixed_queries() {
        let mut config = crate::config::Config::default();
        config.semantic.cjk_bm25_arm_gate = Some(0.45);
        let provider = semantic_harness_with(config, QueryTargetEmbedder::new(&[])).unwrap();
        for (query, primary) in [
            ("release 发布流程", "p-release"),
            ("code review 代码评审 checklist", "p-review"),
            // Pure-Chinese query, 0.5125 jieba / 0.7400 per-char — both
            // ≥ 0.45, so this case passes under both builds.
            ("每天晚上自动备份数据", "p-cjk-backup"),
        ] {
            let results = provider
                .search_core(query, EVAL_PROJECT, None, &[], None, EVAL_K)
                .unwrap();
            assert!(
                !results.is_empty(),
                "the configured CJK gate must rescue {query:?}, got empty"
            );
            assert!(
                rank_of(&results, primary).is_some(),
                "primary {primary} must survive fusion for {query:?}, got {:?}",
                results.iter().map(|r| r.id.as_str()).collect::<Vec<_>>()
            );
        }
        let english = provider
            .search_core(
                "incident response steps",
                EVAL_PROJECT,
                None,
                &[],
                None,
                EVAL_K,
            )
            .unwrap();
        assert!(
            english.is_empty(),
            "the pure-English query's emptiness is the query_best/coverage compound \
             mechanism, not the language gate — got {:?}",
            english.iter().map(|r| r.id.as_str()).collect::<Vec<_>>()
        );
    }

    // ─── S3-A: the opt-in vector-arm kill switch for pure-Chinese queries ──

    /// The cross-topic noise row used by the S3-A golden tests: a Chinese
    /// failure memory whose text shares ZERO characters with either
    /// pure-Chinese golden query (`数据库文件被锁死` / `每天晚上自动备份数据`,
    /// verbatim sets checked char by char), so it can never hold a BM25 arm
    /// under either tokenizer — its only possible evidence is the vector
    /// arm. Registered on the query's stub axis, it reproduces the measured
    /// inversion shape: vector-only evidence outranking (or displacing) the
    /// true target.
    #[cfg(feature = "semantic")]
    const CJK_NOISE_TEXT: &str = "流水线告警值班轮换安排\n巡检节点状态并同步值班表";

    /// Insert the S3-A noise row as a severity-5 failure: severity 5 gives
    /// it the max rerank prior (importance 1.0, failure type prior 0.9, and
    /// a fresh created_at), so — with its vector-only rank-0 relevance tied
    /// with the target's BM25-only rank-0 — it stably outranks the true
    /// target on the reranker under ANY plan weights (two prior dimensions
    /// strictly better, none worse). That makes the knob-off inversion a
    /// stable assertion rather than a tie-break coin flip.
    #[cfg(feature = "semantic")]
    fn insert_cjk_noise_row(provider: &DefaultMemoryProvider) -> String {
        let noise = provider
            .create_failure(crate::mcp::server::CreateFailureInput {
                project_id: EVAL_PROJECT.into(),
                incident: "流水线告警值班轮换安排".into(),
                root_cause: "巡检节点状态并同步值班表".into(),
                fix: "修复动作收敛到值守交接清单".into(),
                prevention: "以后排班变更走审批记录".into(),
                severity: 5,
                tags: vec!["cjk-noise".into()],
            })
            .unwrap();
        noise["id"].as_str().unwrap().to_string()
    }

    /// S3-A golden, the fuse-side kill switch end to end: with
    /// `disable_cjk_vector_arm` ON, a pure-Chinese query ranks by the BM25
    /// arm alone and a vector-arm-driven inversion DISAPPEARS.
    ///
    /// The stub deterministically reproduces the inversion SHAPE the knob
    /// defends against: the noise row shares the query's stub axis, so its
    /// vector-only rank 0 outranks the BM25-only target. The real-model
    /// measurement that MOTIVATED the knob — the MiniLM-era verbatim
    /// inversion, true target 0.7232 < cross-topic 0.7427 — is FIXED under
    /// the P2 multilingual default (0.7467 > 0.4347, pinned by
    /// `corrected_pipeline_chinese_measure_bands` in retrieval::embedding),
    /// so the knob remains an opt-in protective mechanism (default `None` =
    /// off) whose default value is re-decided by the P2 recalibration slice;
    /// both measurement records live on
    /// `fusion::CJK_VECTOR_ARM_DISABLE_RATIO`. Knob OFF (default config):
    /// the noise row rides its vector-only rank 0 to the top — the inversion
    /// shape, pinned so the knob-on assertion cannot rot into a tautology.
    /// Knob ON: the vector arm is skipped BEFORE the embed, the noise row
    /// (no BM25 arm, zero lexical overlap) drops out of the fused list
    /// entirely, and the true target holds primary rank on its BM25 arm
    /// alone.
    #[cfg(feature = "semantic")]
    #[test]
    fn disable_cjk_vector_arm_knob_ranks_pure_chinese_by_bm25() {
        const VERBATIM_QUERY: &str = "数据库文件被锁死";
        let axes = || QueryTargetEmbedder::new(&[(CJK_NOISE_TEXT, 0), (VERBATIM_QUERY, 0)]);

        // Knob OFF (default config): the measured inversion, on the stub.
        let provider = semantic_harness(axes()).unwrap();
        let noise_id = insert_cjk_noise_row(&provider);
        let results = provider
            .search_core(VERBATIM_QUERY, EVAL_PROJECT, None, &[], None, EVAL_K)
            .unwrap();
        let target_rank = rank_of(&results, "f-cjk-lock").unwrap_or_else(|| {
            panic!(
                "f-cjk-lock must hold a BM25 arm: {:?}",
                results.iter().map(|r| r.id.as_str()).collect::<Vec<_>>()
            )
        });
        let noise_rank = rank_of(&results, &noise_id).unwrap_or_else(|| {
            panic!(
                "the vector-only noise row must surface: {:?}",
                results.iter().map(|r| r.id.as_str()).collect::<Vec<_>>()
            )
        });
        assert!(
            noise_rank < target_rank,
            "knob off: the cross-topic noise doc must outrank the true target (the measured \
             verbatim inversion), got noise #{noise_rank} vs target #{target_rank}: {:?}",
            results.iter().map(|r| r.id.as_str()).collect::<Vec<_>>()
        );

        // Knob ON: the vector arm is skipped — the noise row (BM25-empty)
        // vanishes and the true target holds primary rank on BM25 alone.
        let mut knob_on = crate::config::Config::default();
        knob_on.semantic.disable_cjk_vector_arm = Some(true);
        let provider_on = semantic_harness_with(knob_on, axes()).unwrap();
        let noise_id_on = insert_cjk_noise_row(&provider_on);
        let results_on = provider_on
            .search_core(VERBATIM_QUERY, EVAL_PROJECT, None, &[], None, EVAL_K)
            .unwrap();
        assert_eq!(
            rank_of(&results_on, "f-cjk-lock"),
            Some(1),
            "knob on: the true target must hold primary rank on the BM25 arm alone, got {:?}",
            results_on.iter().map(|r| r.id.as_str()).collect::<Vec<_>>()
        );
        assert!(
            !results_on.iter().any(|r| r.id == noise_id_on),
            "knob on: the skipped vector arm must not materialize the cross-topic noise row \
             ({noise_id_on}), got {:?}",
            results_on.iter().map(|r| r.id.as_str()).collect::<Vec<_>>()
        );
    }

    /// S3-A golden, the no-collateral-damage side: mixed queries (CJK ratio
    /// 0.33, far below the 0.9 trigger) keep the vector arm EVEN with the
    /// knob on — their rank-0 correctness rides on it (the measured mixed
    /// signal is the single surviving English token, against a fuse margin
    /// of 0.0014). The knob-on run must produce the IDENTICAL ranking to
    /// the default-config run on the same corpus and axes.
    #[cfg(feature = "semantic")]
    #[test]
    fn disable_cjk_vector_arm_knob_leaves_mixed_queries_untouched() {
        const MIXED_QUERY: &str = "release 发布流程";
        // p-release's embedding text (procedural = workflow_name + "\n" +
        // steps.join(" ")) — must track seed_corpus.
        const RELEASE_TEXT: &str = "Release workflow\nRun the full test suite Build the \
             release binary for all targets Update CHANGELOG and bump the version Tag the \
             commit and push Let CI publish the release artifacts";
        let axes = || QueryTargetEmbedder::new(&[(RELEASE_TEXT, 0), (MIXED_QUERY, 0)]);

        let default_provider = semantic_harness(axes()).unwrap();
        let default_results = default_provider
            .search_core(MIXED_QUERY, EVAL_PROJECT, None, &[], None, EVAL_K)
            .unwrap();

        let mut knob_on = crate::config::Config::default();
        knob_on.semantic.disable_cjk_vector_arm = Some(true);
        let knob_provider = semantic_harness_with(knob_on, axes()).unwrap();
        let knob_results = knob_provider
            .search_core(MIXED_QUERY, EVAL_PROJECT, None, &[], None, EVAL_K)
            .unwrap();

        assert_eq!(
            result_ids(&default_results),
            result_ids(&knob_results),
            "the mixed query (ratio 0.33 < 0.9) must rank identically with and without the \
             knob — the vector arm must stay on for it"
        );
        assert_eq!(
            results_first_id(&knob_results),
            Some("p-release"),
            "the mixed query's vector rank-0 primary must be intact, got {:?}",
            result_ids(&knob_results)
        );
    }

    /// S3-A golden, the orthogonality composition: with BOTH knobs set
    /// (`disable_cjk_vector_arm = true` + `cjk_bm25_arm_gate = 0.45`), a
    /// pure-Chinese query gets BM25-only fusion under the CONFIGURED gate —
    /// the kill switch removes the vector arm, the gate still rescues the
    /// measured pure-Chinese target (0.5125 jieba / 0.7400 per-char, both ≥
    /// 0.45). Each knob does exactly its own job in the combined config.
    #[cfg(feature = "semantic")]
    #[test]
    fn disable_cjk_vector_arm_knob_and_cjk_bm25_gate_are_orthogonal() {
        const BACKUP_QUERY: &str = "每天晚上自动备份数据";
        let axes = || QueryTargetEmbedder::new(&[(CJK_NOISE_TEXT, 0), (BACKUP_QUERY, 0)]);

        // Gate only (knob off): the gate rescues the target AND the vector
        // arm still materializes the noise row — both mechanisms visible.
        let mut gate_only = crate::config::Config::default();
        gate_only.semantic.cjk_bm25_arm_gate = Some(0.45);
        let gate_provider = semantic_harness_with(gate_only, axes()).unwrap();
        let gate_noise_id = insert_cjk_noise_row(&gate_provider);
        let gate_results = gate_provider
            .search_core(BACKUP_QUERY, EVAL_PROJECT, None, &[], None, EVAL_K)
            .unwrap();
        assert!(
            rank_of(&gate_results, "p-cjk-backup").is_some(),
            "gate 0.45 must rescue the pure-Chinese target, got {:?}",
            gate_results
                .iter()
                .map(|r| r.id.as_str())
                .collect::<Vec<_>>()
        );
        assert!(
            rank_of(&gate_results, &gate_noise_id).is_some(),
            "gate only: the vector arm must still be on (the noise row surfaces), got {:?}",
            gate_results
                .iter()
                .map(|r| r.id.as_str())
                .collect::<Vec<_>>()
        );

        // Both knobs: the noise row vanishes (kill switch) while the target
        // stays rescued (gate still applies to this query).
        let mut both = crate::config::Config::default();
        both.semantic.disable_cjk_vector_arm = Some(true);
        both.semantic.cjk_bm25_arm_gate = Some(0.45);
        let both_provider = semantic_harness_with(both, axes()).unwrap();
        let both_noise_id = insert_cjk_noise_row(&both_provider);
        let both_results = both_provider
            .search_core(BACKUP_QUERY, EVAL_PROJECT, None, &[], None, EVAL_K)
            .unwrap();
        assert!(
            rank_of(&both_results, "p-cjk-backup").is_some(),
            "both knobs: the configured gate must still rescue the target, got {:?}",
            both_results
                .iter()
                .map(|r| r.id.as_str())
                .collect::<Vec<_>>()
        );
        assert!(
            !both_results.iter().any(|r| r.id == both_noise_id),
            "both knobs: the kill switch must skip the vector arm (noise row {both_noise_id} \
             gone), got {:?}",
            both_results
                .iter()
                .map(|r| r.id.as_str())
                .collect::<Vec<_>>()
        );
    }

    // ─── Layer-2 anchor 1: CJK [UNK] rate through the real tokenizer ────

    /// Layer-2 anchor-1 measurement, re-pinned for the P2 default model
    /// (paraphrase-multilingual-MiniLM-L12-v2). The MiniLM-era pilot
    /// measured the same golden-set Chinese text at 75.8–87.5% [UNK] —
    /// MiniLM's 30522-token vocabulary holds only 265 single-character CJK
    /// tokens (0.87%, mostly Japanese kanji leaked from bert's training
    /// corpus), so Chinese text turned into [UNK] sequences, every [UNK]
    /// shared one vector, and mean-pooling made the Chinese cosine arm a
    /// high-similarity noise source the 0.25 `min_cosine` floor could not
    /// filter. That root cause is exactly what the P2 model switch
    /// eliminates: the XLM-R vocabulary (250037 tokens) covers Chinese
    /// fully, and the REAL `tokenizers` crate path measures ZERO [UNK] on
    /// every anchor text below (a nonzero rate would mean the default
    /// model or its tokenizer changed).
    ///
    /// Two first-principles corrections from the pilot, the reason this
    /// test has no jieba variant (both hold for the multilingual tokenizer
    /// too):
    /// - jieba is IRRELEVANT to [UNK]: jieba shapes the BM25/FTS side only,
    ///   while the embedder's tokenizer sees the raw text either way, so
    ///   "Chinese text through jieba, then the embedder" encodes identically
    ///   to the raw text. A "jieba UNK rate" does not exist as a concept.
    /// - Truncation is IRRELEVANT here: the published tokenizer.json
    ///   carries a 128-token truncation, but the embed path overrides it
    ///   to min(max_position_embeddings, 512) = 512 (embedding.rs
    ///   `from_local`); every measured text sits far below both limits, so
    ///   the rate is unaffected either way.
    ///
    /// Scope: tokenizer.json only (8.7 MB) — no model weights, no 470 MB
    /// download; the real-model cosine distributions belong to the
    /// `corrected_pipeline_*_bands` anchor tests in `retrieval::embedding`.
    /// Rate denominator = the text's CJK characters in the
    /// `is_cjk_character` sense (the same detection the BM25-side language
    /// gate uses).
    #[cfg(feature = "semantic")]
    #[test]
    #[ignore = "needs the multilingual tokenizer.json (8.7 MB, no model weights):\n  \
            mkdir -p ~/.engram/models/paraphrase-multilingual-MiniLM-L12-v2 && curl -L --fail -C - -o \
            ~/.engram/models/paraphrase-multilingual-MiniLM-L12-v2/tokenizer.json \
            https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/main/tokenizer.json\n  \
            then run: cargo test --locked --features semantic -- --ignored cjk_unk_rate --nocapture"]
    fn cjk_unk_rate_multilingual_zero() {
        use tokenizers::Tokenizer;

        let path =
            crate::mcp::embedding_service::model_dir(&crate::config::SemanticConfig::default())
                .join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&path).unwrap_or_else(|e| {
            panic!(
                "load {} first (see the #[ignore] note): {e}",
                path.display()
            )
        });
        // XLM-R vocabulary: the unknown token is `<unk>` (MiniLM's WordPiece
        // used `[UNK]`).
        let unk_id = tokenizer
            .token_to_id("<unk>")
            .expect("XLM-R vocab carries <unk>");

        // (label, text) — texts are the golden rows' REAL embedding texts
        // (failure = incident + "\n" + root_cause; procedural =
        // workflow_name + "\n" + steps joined by spaces) and the golden
        // queries: the pure-Chinese ones, the cross-language queries
        // (Chinese × English-content targets, slice-3) and the mixed
        // Chinese/English golden query — exactly the pilot's corpus plus
        // the paraphrase query and the first unrelated sentence (all six
        // measured at 0% in the P2 harness run; the slice-3 additions
        // share that 0%).
        const ANCHOR_TEXTS: &[(&str, &str)] = &[
            (
                "f-cjk-lock embedding text",
                "多进程写入时数据库文件被锁死\n多个进程同时打开同一个数据库文件，写锁互相阻塞",
            ),
            ("query 数据库文件被锁死", "数据库文件被锁死"),
            ("query 每天晚上自动备份数据", "每天晚上自动备份数据"),
            (
                "p-cjk-backup embedding text",
                "每晚维护任务\n备份整个数据库文件 清理过期的查询日志 合并重复的记忆条目",
            ),
            (
                "query 多个进程并发写同一个数据库文件",
                "多个进程并发写同一个数据库文件",
            ),
            (
                "unrelated 构建脚本句",
                "构建脚本把静态检查和单测分开跑，提交前必须全部通过",
            ),
            (
                "crosslang query WAL 一直无限增长，从没 checkpoint 过",
                "WAL 一直无限增长，从没 checkpoint 过",
            ),
            (
                "crosslang query 每天晚上自动备份数据 nightly checkpoint WAL",
                "每天晚上自动备份数据 nightly checkpoint WAL",
            ),
            ("mixed query release 发布流程", "release 发布流程"),
        ];

        for (label, text) in ANCHOR_TEXTS {
            let encoding = tokenizer.encode(*text, true).expect("encode golden text");
            let unk = encoding
                .get_ids()
                .iter()
                .filter(|id| **id == unk_id)
                .count();
            let cjk = text
                .chars()
                .filter(|c| crate::storage::repository::is_cjk_character(*c))
                .count();
            assert!(cjk > 0, "{label}: no CJK characters?!");
            // For the record, the MiniLM pilot rates on these same texts:
            // 81.1% / 87.5% / 80.0% / 75.8% (and 80.0% / 76.0% on the two
            // added rows) — the root cause of the Chinese noise bands. The
            // multilingual vocabulary covers CJK fully: the rate is ZERO,
            // not merely low.
            println!(
                "{label}: {unk} [UNK] / {cjk} CJK chars = {:.1}% (MiniLM pilot: \
                 75.8-87.5% on these texts)",
                unk as f32 * 100.0 / cjk as f32
            );
            assert_eq!(
                unk, 0,
                "{label}: {unk} [UNK] tokens through the default tokenizer — the \
                 multilingual vocabulary covers CJK fully (MiniLM measured 75.8-87.5% on \
                 these texts); a nonzero rate means the default model or its tokenizer \
                 changed — re-derive the P2 bands and re-pin consciously"
            );
        }

        // Extended corpus: near-pure-Chinese lines from every doc in the
        // project's docs/ directory, printed as a band (NOT asserted — doc
        // prose shifts with edits; the golden anchors above carry the
        // contract). Engineering docs dilute even Chinese lines with English
        // terms and full-width punctuation (neither is an `is_cjk_character`
        // char), so 0.6 of WHITESPACE-STRIPPED chars is the practical
        // "Chinese line" cut — the pilot's prose-sampling step, kept loose.
        let docs_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("docs");
        let mut doc_cjk = 0usize;
        let mut doc_unk = 0usize;
        if let Ok(entries) = std::fs::read_dir(&docs_dir) {
            for entry in entries.filter_map(|e| e.ok()) {
                let path = entry.path();
                if path.extension().is_some_and(|e| e != "md") {
                    continue;
                }
                let Ok(content) = std::fs::read_to_string(&path) else {
                    continue;
                };
                for line in content.lines() {
                    let stripped: String = line.chars().filter(|c| !c.is_whitespace()).collect();
                    let cjk = stripped
                        .chars()
                        .filter(|c| crate::storage::repository::is_cjk_character(*c))
                        .count();
                    if cjk < 5 || (cjk as f32 / stripped.chars().count() as f32) < 0.6 {
                        continue;
                    }
                    let encoding = tokenizer.encode(&*stripped, true).expect("encode doc line");
                    let unk = encoding
                        .get_ids()
                        .iter()
                        .filter(|id| **id == unk_id)
                        .count();
                    doc_cjk += cjk;
                    doc_unk += unk;
                    println!(
                        "doc line ({} CJK chars): {unk} [UNK] = {:.1}%  «{}»",
                        cjk,
                        unk as f32 * 100.0 / cjk as f32,
                        stripped.chars().take(30).collect::<String>()
                    );
                }
            }
        }
        if doc_cjk > 0 {
            println!(
                "docs/ aggregate: {doc_unk} [UNK] / {doc_cjk} CJK chars = {:.1}%",
                doc_unk as f32 * 100.0 / doc_cjk as f32
            );
        } else {
            println!("docs/: no near-pure-Chinese lines found (prose drift) — golden anchors carry the contract");
        }
    }

    // ─── P2 recalibration: real-model golden rank baseline ───────────────

    /// The long-doc tail query, verbatim the `longdoc-tail-recall` golden
    /// case's query. Shared by the real-model baseline's chunk probe (the
    /// query vector is embedded before the embedder moves into the provider).
    #[cfg(feature = "semantic")]
    const LONGDOC_TAIL_QUERY: &str = "TLS certificate rotation automation";

    /// The golden set ranked by the REAL multilingual embedder through the
    /// REAL pipeline (swap + reindex — the exact state a deployment reaches
    /// after `engram reindex`), replacing the stub: the standing evidence
    /// base for the P2 recalibration decisions (the `min_cosine` floor, the
    /// S3-A knob default re-decision) and the monitoring baseline any future
    /// model switch is judged against. Prints the FULL per-case rank table
    /// (`--nocapture`), including every case's full top-5 so an unrelated
    /// row sitting high is visible even where the assertions below (kept
    /// deliberately loose, 防脆断) would not fire.
    ///
    /// Assertions (loose by design):
    /// - the paraphrase-class and cjk-class cases — the ones whose primary
    ///   carries little or no verbatim lexical overlap — rank ≤ 2: the real
    ///   semantic arm must at least not LOSE them versus the pure-BM25
    ///   baseline (MRR 1.000, aggregate_quality_baseline). ONE cjk case is
    ///   repinned to ≤ 3 since 2026-12-10: cjk-paraphrase-backup — under
    ///   one f32-accumulation run context it moves 1→3 with the pipeline
    ///   blameless (the MRR record table below has the attribution); a
    ///   slide beyond 3 reopens the investigation;
    /// - the distractor cases' near-miss row must not WIN: the better
    ///   target outranks it (negative control, "unrelated rows don't take
    ///   the top");
    /// - no case returns EMPTY: with the real model the min_cosine floor +
    ///   BM25-arm gate must never produce the CJK-heavy fully-empty
    ///   degradation (the 0.7-gate emptiness is a stub-orthogonal artifact;
    ///   real embeddings give the CJK queries a real cosine arm — measured
    ///   bands in `retrieval::embedding`).
    ///
    /// Known measured baseline, NOT asserted (visible in the table, judged
    /// on each re-run): the exact ranks. One case measurably degrades under
    /// the real model vs the pure-BM25 baseline — procedural-review
    /// («code review 代码评审 checklist») primary rank 5 (baseline: 1),
    /// displaced by e-query-log/p-release/p-incident — the one observed
    /// instance of mixed-query fusion degradation and the concrete
    /// monitoring point the S3-A knob's flip condition watches (see
    /// `fusion::CJK_VECTOR_ARM_DISABLE_RATIO`'s doc). A future model bump
    /// is judged against THIS table.
    ///
    /// MRR record table (real model, 27 cases, this machine):
    /// - **0.9192 AND 0.8936, BOTH observed 2026-12-10 on the SAME
    ///   machine** — 0.9192 under the single-test filtered context (`cargo
    ///   test --lib --features semantic -- --ignored
    ///   real_model_golden_rank_baseline`), 0.8936 under the full 12-test
    ///   `--ignored` suite context. The real-model f32 accumulation order
    ///   is RUN-CONTEXT-DEPENDENT (rayon gemm partitioning varies with the
    ///   execution context; non-deterministic, mechanism unconfirmed — and
    ///   semantic content unaffected: the batch pipeline's equivalence
    ///   lock pins batch-vs-single vectors at ≤ 1 ulp, 1.006e-7, cosine
    ///   gap 1.5e-13). The four-release digit-for-digit era (v0.13.0 →
    ///   v0.16.0, incl. the SQLite 3.53→3.54 and chrono→jiff re-runs)
    ///   most likely rode an execution context that happened to be stable;
    ///   **the digit-for-digit monitoring era ENDS as of 2026-12-10** —
    ///   monitoring is now this loose class-assertion BAND (≤2 / ≤3 below)
    ///   plus the AGGREGATE metric range **mrr 0.89-0.93** (observed
    ///   0.8936 / 0.9192 on the 26-case set; ndcg 0.9083, hit@3 0.9231
    ///   identical in both contexts);
    /// - the context delta is exactly ONE boundary case:
    ///   cjk-paraphrase-backup («每天晚上自动备份数据») primary 1→3
    ///   (ΔMRR = (1−1/3)/26 = 0.0256; hit@3 unchanged — the case still
    ///   holds top-3), which is why its assertion is repinned to ≤3 while
    ///   every other case keeps its contract; BOTH context metrics pass
    ///   the repinned assertions. Opening conditions unchanged: this case
    ///   sliding beyond rank 3 — or ANY other case losing its rank
    ///   contract, or mrr leaving 0.89-0.93 — reopens the investigation
    ///   and re-derives the bands.
    /// - **Case-set change (2026-12-11, chunking slice 1): 26 → 27 cases** —
    ///   longdoc-tail-recall joins (schema v11's chunking case: the tail
    ///   section of a >512-token memory, recallable via BM25 either way; the
    ///   semantic-arm contract is the chunk probe below). The two historical
    ///   aggregate values were 26-case numbers; re-expressed on 27 cases
    ///   with the new case at rank 1 they re-derive to ≈ 0.9222 / 0.8975, so
    ///   the monitoring band widened 0.92 → 0.93 on the upper edge ONLY
    ///   (the lower edge 0.89 already covered 0.8975). The 26-case records
    ///   above stay verbatim — they measured the 26-case set.
    #[cfg(feature = "semantic")]
    #[test]
    #[ignore = "requires local model in ~/.engram/models; run manually with --features semantic"]
    fn real_model_golden_rank_baseline() {
        use crate::retrieval::embedding::EmbeddingProvider;

        let config = crate::config::SemanticConfig::default();
        let dir = crate::mcp::embedding_service::model_dir(&config);
        crate::retrieval::embedding::ensure_model(&config.model_id, &dir).unwrap();
        let embedder =
            crate::retrieval::embedding::CandleBertEmbedder::from_local(&dir, &config.model_id)
                .unwrap();
        // Chunked-tail probe vector (schema v11): embed the long-doc tail
        // query BEFORE the embedder moves into the provider, so the
        // best-chunk assertion below needs no second model load.
        let longdoc_query_vec = embedder.embed(&[LONGDOC_TAIL_QUERY]).unwrap().remove(0);
        let mut provider = harness(crate::config::Config::default()).unwrap();
        provider.swap_embedder_for_test(Box::new(embedder));
        provider.reindex_embeddings(None, false, false).unwrap();

        let report = run_eval(&provider).unwrap();
        println!(
            "── real-model golden rank table ({} cases, model {}) ──",
            report.case_count, config.model_id
        );
        for c in &report.cases {
            println!(
                "{:<30} primary_rank={:?} top5={:?}  «{}»",
                c.case_id, c.primary_rank, c.ranked, c.query
            );
        }
        println!(
            "METRICS(real model) cases={} mrr={:.4} ndcg={:.4} hit@3={:.4}",
            report.case_count, report.mrr, report.ndcg, report.primary_hit_at_3
        );

        // Loose class assertions (see doc above): the weak-lexical cases the
        // semantic arm exists to carry.
        for case_id in [
            "paraphrase-ship-release",
            "paraphrase-db-bloat",
            "cjk-lock-direct",
        ] {
            let c = report
                .cases
                .iter()
                .find(|c| c.case_id == case_id)
                .unwrap_or_else(|| panic!("case {case_id} missing from the report"));
            assert!(
                c.primary_rank.is_some_and(|r| r <= 2),
                "{case_id} must rank ≤2 under the real model (measured {:?}, top5={:?}) — \
                 the semantic arm lost a weak-lexical case it should carry",
                c.primary_rank,
                c.ranked
            );
        }
        // cjk-paraphrase-backup repinned to ≤3 (2026-12-10, slice-3
        // verification): under one run context this ONE boundary case sits
        // at primary rank 3 (the other observed context measures 0.9192
        // with it inside the ≤2 band) — real-model f32 accumulation order
        // is run-context-dependent (see the doc's MRR record table); both
        // contexts pass this band. A slide beyond rank 3 reopens the
        // investigation.
        let cjk_backup = report
            .cases
            .iter()
            .find(|c| c.case_id == "cjk-paraphrase-backup")
            .unwrap_or_else(|| panic!("case cjk-paraphrase-backup missing from the report"));
        assert!(
            cjk_backup.primary_rank.is_some_and(|r| r <= 3),
            "cjk-paraphrase-backup must still hold top-3 under the real model (repinned \
             from ≤2 after the 2026-12-10 run-context-dependent f32 accumulation \
             finding, measured {:?}, top5={:?}) — a slide beyond 3 reopens the \
             investigation",
            cjk_backup.primary_rank,
            cjk_backup.ranked
        );
        // Negative control: the distractor cases' near-miss row must not
        // outrank the true target (measured: target 1 < near-miss 2).
        for (case_id, target, near_miss) in [
            (
                "distractor-login-expiry",
                "f-auth-expiry",
                "e-auth-refactor",
            ),
            (
                "distractor-bearer-auth",
                "e-http-transport",
                "e-auth-refactor",
            ),
        ] {
            let c = report
                .cases
                .iter()
                .find(|c| c.case_id == case_id)
                .unwrap_or_else(|| panic!("case {case_id} missing from the report"));
            let target_rank = c.ranked.iter().position(|id| id == target);
            let miss_rank = c.ranked.iter().position(|id| id == near_miss);
            assert!(
                target_rank.is_some_and(|r| r <= 3)
                    && miss_rank.is_none_or(|miss| target_rank.unwrap() < miss),
                "{case_id}: the near-miss row must not win (measured target rank 1 < \
                 near-miss rank 2), got target {target_rank:?} vs near-miss {miss_rank:?}: \
                 {:?}",
                c.ranked
            );
        }
        // Cross-language cases (Chinese query × English-content doc): the
        // real cross-language cosine (0.5479 / 0.4887 measured) is REAL but
        // WEAK next to the same-language Chinese paraphrase band (0.72+),
        // so the English target rides the vector arm in BEHIND the Chinese
        // near-neighbors. Measured: crosslang-wal-growth rank 2;
        // crosslang-nightly-backup rank 5 (p-cjk-backup — the 0.72
        // same-language paraphrase — outranks it by design of the model, not
        // a defect). The contract: cross-language recall EXISTS — the
        // English-content target must surface at all (the MiniLM-era arm
        // measured cross-language pairs near-orthogonal, below the floor:
        // nothing surfaced) — and the stronger signal also holds top-3.
        for (case_id, target) in [
            ("crosslang-wal-growth", "f-wal-growth"),
            ("crosslang-nightly-backup", "p-nightly"),
        ] {
            let c = report
                .cases
                .iter()
                .find(|c| c.case_id == case_id)
                .unwrap_or_else(|| panic!("case {case_id} missing from the report"));
            assert!(
                c.ranked.iter().any(|id| id == target),
                "{case_id}: the English-content target {target} must surface under the real \
                 model (cross-language recall exists), got {:?}",
                c.ranked
            );
        }
        let wal_case = report
            .cases
            .iter()
            .find(|c| c.case_id == "crosslang-wal-growth")
            .unwrap();
        assert!(
            wal_case.primary_rank.is_some_and(|r| r <= 3),
            "crosslang-wal-growth must hold a top-3 rank under the real model (measured 2), \
             got {:?}: {:?}",
            wal_case.primary_rank,
            wal_case.ranked
        );

        // ── Chunked long-doc tail recall (schema v11, the
        // longdoc-tail-recall case's semantic-arm contract). Two facts
        // together, either of which a truncation-era store FAILS:
        // 1. the reindex stored ≥2 chunk rows for e-longdoc-tls — under
        //    pre-v11 truncation a >512-token text stores exactly ONE prefix
        //    vector (the stored bytes are the whole text's truncated encode);
        // 2. the tail query's BEST-chunk cosine clears the 0.25 min_cosine
        //    floor — under truncation the only vector was the prefix, the
        //    tail topic sat in the doc-level unrelated band against it, and
        //    the vector arm could not vouch for the tail at all (BM25 still
        //    recalled it through FTS; the arm's ability to carry tail
        //    content ALONE is what chunking restores).
        let loaded = provider
            .repo_for_test()
            .load_active_embeddings(EVAL_PROJECT, &config.model_id)
            .unwrap();
        let longdoc_chunks: Vec<&Vec<f32>> = loaded
            .iter()
            .filter(|(id, _, _)| id == "e-longdoc-tls")
            .map(|(_, _, v)| v)
            .collect();
        assert!(
            longdoc_chunks.len() >= 2,
            "the reindex must chunk the >512-token long-doc row into ≥2 vector rows \
             (truncation would store exactly one prefix vector), got {}",
            longdoc_chunks.len()
        );
        let best_chunk = longdoc_chunks
            .iter()
            .map(|v| {
                v.iter()
                    .zip(&longdoc_query_vec)
                    .map(|(x, y)| x * y)
                    .sum::<f32>()
            })
            .fold(f32::MIN, f32::max);
        println!(
            "longdoc tail probe: {} chunk rows, best-chunk cosine {best_chunk:.4} \
             (min_cosine floor 0.25)",
            longdoc_chunks.len()
        );
        assert!(
            best_chunk >= 0.25,
            "the tail query's best-chunk cosine ({best_chunk:.4}) must clear the 0.25 \
             min_cosine floor — the vector arm must be able to vouch for the long doc's \
             tail on its own (under truncation only the prefix vector existed)"
        );
        let longdoc_case = report
            .cases
            .iter()
            .find(|c| c.case_id == "longdoc-tail-recall")
            .unwrap_or_else(|| panic!("case longdoc-tail-recall missing from the report"));
        assert!(
            longdoc_case.primary_rank.is_some_and(|r| r <= 3),
            "longdoc-tail-recall must surface its tail-section target in the top-3 under \
             the real model (measured {:?}, top5={:?}) — chunked tail content lost its \
             recall",
            longdoc_case.primary_rank,
            longdoc_case.ranked
        );
        for c in &report.cases {
            assert!(
                !c.ranked.is_empty(),
                "case {} (query «{}») returned EMPTY under the real model — the fusion \
                 gates must not reproduce the CJK-heavy fully-empty degradation",
                c.case_id,
                c.query
            );
            assert!(
                c.primary_rank.is_some(),
                "case {} (query «{}») lost its primary entirely under the real model: \
                 ranked={:?}",
                c.case_id,
                c.query,
                c.ranked
            );
        }
    }

    // ─── Reindex attribution probe (v0.18.0 release forensics) ──────────

    /// The reindex attribution probe — v0.18.0's release-forensics
    /// methodology re-runnable as a measurement tool. PRINT ONLY, no
    /// thresholds (measurement-tool convention): its job is to attribute
    /// the non-forward floor BEFORE a performance slice is scoped, not to
    /// gate anything.
    ///
    /// **2026-12-12 measured baseline this probe re-derives** (v0.18.0
    /// release forensics, 1120-row scale corpus): **forward 13.14 ms/row
    /// (≈99%)**, all non-forward components TOGETHER **0.05 ms/row
    /// (≈0.3%)** — the reindex throughput ceiling is the forward pass;
    /// any tokenize/upsert/collect optimization is bounded by that 0.3%
    /// floor. Future perf work: re-run this probe first, attribute second,
    /// optimize third.
    ///
    /// **accelerate 口径 (2026-12-11)**: on macOS the forward pass runs
    /// through the system Accelerate.framework (the target-specific
    /// `candle-core/accelerate` declaration in Cargo.toml) — the probe's
    /// off→on对照 measured reindex **32.4→58.6 rows/s (+81%)** at probe
    /// scale with ZERO precision delta (golden band unchanged). Features
    /// are compile-time, so one binary cannot toggle it: the printed
    /// `accelerate backend` line reports the build's compile-time state
    /// (macOS = on, anything else = N/A) and the reader judges the fresh
    /// numbers against the recorded pair above.
    ///
    /// Methodology (each line = per-row average over one
    /// `REINDEX_BLOCK`-sized slice of the scale corpus, the same short
    /// formulaic shape the v0.18 forensics measured):
    /// - `tokenize per-text` — the per-text `encode` loop `embed` Phase 1
    ///   actually runs;
    /// - `tokenize encode_batch` — the tokenizer's native batch API, the
    ///   对照 that decides whether a Phase-1 rework is worth anything;
    /// - `forward` — `forward_with_batch_retry` over the PRE-tokenized
    ///   encodings in embed()'s own length-sorted shape: the direct forward
    ///   cost, isolated rather than re-derived by subtraction;
    /// - `embed e2e` — the whole `embed` call (tokenize + sort + forward +
    ///   pool), the denominator the forward share is expressed against;
    /// - `upsert per-row` — per-memory writes, each its own implicit
    ///   transaction (the pre-v11 reindex write shape);
    /// - `upsert single-tx` — the same writes inside ONE explicit
    ///   transaction, the 对照 that isolates the SQLite commit cadence;
    /// - `reindex e2e` — the real `reindex_embeddings` over the same block
    ///   (chunk collection + embed + chunk-set writes), rows/s from the
    ///   report.
    #[cfg(feature = "semantic")]
    #[test]
    #[ignore = "requires local model in ~/.engram/models; run manually with --features semantic"]
    fn reindex_attribution_probe() {
        use crate::retrieval::embedding::{CandleBertEmbedder, EmbeddingProvider};
        use std::time::Instant;
        use tokenizers::Tokenizer;

        let config = crate::config::SemanticConfig::default();
        let dir = crate::mcp::embedding_service::model_dir(&config);
        crate::retrieval::embedding::ensure_model(&config.model_id, &dir).unwrap();
        let embedder = CandleBertEmbedder::from_local(&dir, &config.model_id).unwrap();

        // One REINDEX_BLOCK-sized slice of the scale corpus: the
        // forensic-corpus shape (short formulaic rows, 4 kinds).
        let repo = MemoryRepository::new_in_memory().unwrap();
        repo.initialize_schema().unwrap();
        seed_scale_corpus(&repo, crate::mcp::embedding_service::REINDEX_BLOCK);
        let mut rows: Vec<(String, &'static str, String)> = Vec::new();
        for m in repo.list_active_episodic(None).unwrap() {
            rows.push((m.id.clone(), "episodic", m.embedding_text()));
        }
        for m in repo.list_active_decision(None).unwrap() {
            rows.push((m.id.clone(), "decision", m.embedding_text()));
        }
        for m in repo.list_active_failure(None).unwrap() {
            rows.push((m.id.clone(), "failure", m.embedding_text()));
        }
        for m in repo.list_active_procedural(None).unwrap() {
            rows.push((m.id.clone(), "procedural", m.embedding_text()));
        }
        assert_eq!(rows.len(), crate::mcp::embedding_service::REINDEX_BLOCK);
        let texts: Vec<&str> = rows.iter().map(|(.., t)| t.as_str()).collect();
        let n = texts.len();

        // Separate tokenizer instance over the SAME tokenizer.json — the
        // embedder's own tokenizer is private and the probe only needs the
        // per-row cost of identical encodes.
        let probe_tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();

        // 1. tokenize per-text (embed Phase 1's actual shape).
        let t0 = Instant::now();
        let mut encs: Vec<tokenizers::Encoding> = Vec::with_capacity(n);
        for t in &texts {
            encs.push(probe_tok.encode(*t, true).unwrap());
        }
        let tokenize_per_row = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;

        // 2. tokenize encode_batch (the对照).
        let t0 = Instant::now();
        let batch_encs = probe_tok.encode_batch(texts.clone(), true).unwrap();
        let encode_batch_per_row = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
        assert_eq!(batch_encs.len(), n);

        // 3. forward, pre-tokenized, embed()'s length-sorted batch shape.
        let mut sorted: Vec<&tokenizers::Encoding> = encs.iter().collect();
        sorted.sort_by_key(|a| a.get_ids().len());
        let t0 = Instant::now();
        let fw = embedder.forward_with_batch_retry(&sorted).unwrap();
        let forward_per_row = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
        assert!(
            fw.iter().all(|v| !v.is_empty()),
            "probe forward must succeed"
        );

        // 4. embed e2e (tokenize + sort + forward + pool).
        let t0 = Instant::now();
        let vectors = embedder.embed(&texts).unwrap();
        let embed_per_row = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
        assert_eq!(vectors.len(), n);

        // 5. upsert per-row (pre-v11 reindex write shape: per-memory writes,
        // each its own implicit transaction). Blob-size-faithful stand-ins:
        // dim × 4 bytes, matching real vectors' write cost.
        let dim = embedder.dim();
        let model_id = embedder.model_id().to_string();
        let stand_in: Vec<f32> = vec![0.5; dim];
        let t0 = Instant::now();
        for (id, ty, _) in &rows {
            repo.upsert_embedding(id, ty, "scale-a", &stand_in, &model_id, dim)
                .unwrap();
        }
        let upsert_row_per_row = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;

        // 6. upsert single-transaction (the commit-cadence对照).
        repo.connection()
            .unwrap()
            .execute("DELETE FROM memory_embeddings", [])
            .unwrap();
        let mut conn = repo.connection().unwrap();
        let t0 = Instant::now();
        {
            let tx = conn
                .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
                .unwrap();
            let mut ins = tx
                .prepare(
                    "INSERT INTO memory_embeddings \
                     (memory_id, memory_type, chunk_idx, project_id, vector, model_id, dim, created_at) \
                     VALUES (?1,?2,0,?3,?4,?5,?6, strftime('%s','now'))",
                )
                .unwrap();
            for (id, ty, _) in &rows {
                let blob: Vec<u8> = stand_in.iter().flat_map(|x| x.to_le_bytes()).collect();
                ins.execute(rusqlite::params![
                    id, ty, "scale-a", blob, model_id, dim as i64
                ])
                .unwrap();
            }
            drop(ins);
            tx.commit().unwrap();
        }
        let upsert_tx_per_row = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
        drop(conn);

        // 7. reindex e2e over the same block (force: the probe's own upserts
        // above populated the same model_id's rows).
        let mut provider =
            crate::mcp::server::DefaultMemoryProvider::new(repo, crate::config::Config::default());
        provider.swap_embedder_for_test(Box::new(embedder));
        let t0 = Instant::now();
        let report = provider.reindex_embeddings(None, true, false).unwrap();
        let reindex_per_row = t0.elapsed().as_secs_f64() * 1000.0 / report.embedded.max(1) as f64;
        let reindex_rows_per_s = report.embedded as f64 / t0.elapsed().as_secs_f64();
        assert_eq!(report.embedded, n, "the probe block must re-embed fully");

        println!("── reindex attribution probe ({n} rows, model {model_id}) ──");
        // Compile-time backend state, not a toggle: features unify at build
        // time, so the off→on对照 is the RECORDED probe pair (32.4→58.6
        // rows/s, see the doc above), judged against this run's fresh
        // numbers. macOS = on by construction — the ONLY candle-core
        // declaration this crate compiles with on macOS carries
        // `features = ["accelerate"]` (Cargo.toml target section), and
        // cargo features are additive, so no build of engram can silently
        // drop it. Label ↔ Cargo.toml stay in lockstep by construction.
        #[cfg(target_os = "macos")]
        let accelerate_backend = "on (system Accelerate.framework via candle-core/accelerate)";
        #[cfg(not(target_os = "macos"))]
        let accelerate_backend = "N/A (non-macOS build: Linux x86_64's mkl \
             counterpart conflicts with the self-contained binary, \
             aarch64-linux has no equivalent)";
        println!("  accelerate backend     : {accelerate_backend}");
        println!("  tokenize per-text loop : {tokenize_per_row:8.3} ms/row");
        println!("  tokenize encode_batch  : {encode_batch_per_row:8.3} ms/row");
        println!("  forward (pre-tokenized): {forward_per_row:8.3} ms/row");
        println!("  embed e2e              : {embed_per_row:8.3} ms/row");
        println!("  upsert per-row         : {upsert_row_per_row:8.3} ms/row");
        println!("  upsert single-tx batch : {upsert_tx_per_row:8.3} ms/row");
        println!("  reindex e2e            : {reindex_per_row:8.3} ms/row ({reindex_rows_per_s:.1} rows/s)");
        println!(
            "  decomposition: forward = {:.1}% of embed e2e, non-forward = {:.3}% \
             (2026-12-12 forensics baseline: 99% / 0.3%)",
            forward_per_row / embed_per_row * 100.0,
            (embed_per_row - forward_per_row) / embed_per_row * 100.0
        );

        // ── mixed long-doc form (bucketing-second-stage evidence) ────────
        //
        // Second corpus segment: the real-library victim-row shape — long
        // rows (>2000 chars, the measured ~21% share) mixed into the same
        // short scale-corpus shape. LONGDOC_CONTENT (the golden long-doc
        // body, comfortably past the positional cap) is the long-row
        // template: reindex's chunk_text turns each long memory into several
        // ≤cap-token chunk rows, and the FLATTENED chunk rows — not the
        // memories — are what the length bucketing and the padded forwards
        // see. `seed_scale_corpus` itself is untouched (bench shares it);
        // the long rows are seeded directly here.
        //
        // PRINT ONLY, no thresholds (measurement-tool convention above).
        // The pad ratio is the DIRECT measurement of the bucketing-second-
        // stage gain upper bound: Σ pad tokens / Σ real tokens over the
        // EXACT batches embed() runs for this corpus shape (per-text
        // tokenize → stable length sort → EMBED_BATCH chunks → pad to the
        // batch's Smax), replicated per reindex block.
        const MIXED_SHORT_ROWS: usize = 200; // 50 scale-corpus groups × 4 kinds
        const MIXED_LONG_ROWS: usize = 56; // 14 per kind → 56/256 = 21.9% ≈ ~21%
        let mixed_embedder = CandleBertEmbedder::from_local(&dir, &config.model_id).unwrap();

        // The tokenizer SHAPE `from_local` gives the embedder: the published
        // tokenizer.json's built-in truncation (128!) and Fixed padding are
        // overridden — truncation at the model's positional cap, no padding —
        // exactly embedding.rs `from_local`. Without this, `probe_tok`'s
        // 128-token file truncation would silently clip every long chunk and
        // the S measurements below would be fiction.
        let model_cap = {
            let cfg: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                    .unwrap();
            cfg["max_position_embeddings"].as_u64().unwrap_or(512) as usize
        }
        .min(512);
        let mut mixed_tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        mixed_tok
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: model_cap,
                ..Default::default()
            }))
            .unwrap();
        mixed_tok.with_padding(None);

        let mixed_repo = MemoryRepository::new_in_memory().unwrap();
        mixed_repo.initialize_schema().unwrap();
        seed_scale_corpus(&mixed_repo, MIXED_SHORT_ROWS);
        for i in 0..(MIXED_LONG_ROWS / 4) {
            let ts = 2_000_000 + i as i64;
            // One LONGDOC body per row, in the field each kind's
            // `embedding_text` actually embeds (title+rationale /
            // incident+root_cause / summary+content / name+steps); the
            // non-embedded fields carry short labels.
            mixed_repo
                .create_episodic(&EpisodicMemory {
                    id: format!("ld-ep-{i:02}"),
                    project_id: "scale-a".into(),
                    session_id: format!("ld{i}"),
                    summary: "ingest fleet quarterly assessment long-doc row".into(),
                    content: LONGDOC_CONTENT.into(),
                    files_touched: vec![],
                    related_commits: vec![],
                    importance: 0.5,
                    tags: vec!["longdoc".into()],
                    created_at: ts,
                    updated_at: ts,
                })
                .unwrap();
            mixed_repo
                .create_decision(&DecisionMemory {
                    id: format!("ld-de-{i:02}"),
                    project_id: "scale-a".into(),
                    title: "ingest fleet quarterly assessment long-doc row".into(),
                    context: "full assessment notes recorded in the rationale".into(),
                    rationale: LONGDOC_CONTENT.into(),
                    tradeoffs: "none beyond the assessment notes".into(),
                    related_files: vec![],
                    tags: vec!["longdoc".into()],
                    importance: 0.5,
                    superseded_by: None,
                    created_at: ts,
                    updated_at: ts,
                })
                .unwrap();
            mixed_repo
                .create_failure(&FailureMemory {
                    id: format!("ld-fa-{i:02}"),
                    project_id: "scale-a".into(),
                    incident: "ingest fleet quarterly assessment long-doc row".into(),
                    root_cause: LONGDOC_CONTENT.into(),
                    fix: "see the assessment notes in the root cause".into(),
                    prevention: "steady-state monitoring per the notes".into(),
                    severity: 2,
                    tags: vec!["longdoc".into()],
                    created_at: ts,
                    updated_at: ts,
                })
                .unwrap();
            mixed_repo
                .create_procedural(&ProceduralMemory {
                    id: format!("ld-pr-{i:02}"),
                    project_id: "scale-a".into(),
                    workflow_name: "ingest fleet quarterly assessment long-doc row".into(),
                    steps: vec![LONGDOC_CONTENT.into()],
                    related_tools: vec![],
                    tags: vec!["longdoc".into()],
                    importance: 0.5,
                    created_at: ts,
                    updated_at: ts,
                })
                .unwrap();
        }

        // Collect (id, kind, embedding text) per memory — the probe-side
        // mirror of the short-corpus collection above — then measure the
        // victim-share and chunk each text into the flatten reindex feeds.
        let mut mixed_rows: Vec<(String, &'static str, String)> = Vec::new();
        for m in mixed_repo.list_active_episodic(None).unwrap() {
            mixed_rows.push((m.id.clone(), "episodic", m.embedding_text()));
        }
        for m in mixed_repo.list_active_decision(None).unwrap() {
            mixed_rows.push((m.id.clone(), "decision", m.embedding_text()));
        }
        for m in mixed_repo.list_active_failure(None).unwrap() {
            mixed_rows.push((m.id.clone(), "failure", m.embedding_text()));
        }
        for m in mixed_repo.list_active_procedural(None).unwrap() {
            mixed_rows.push((m.id.clone(), "procedural", m.embedding_text()));
        }
        assert_eq!(mixed_rows.len(), MIXED_SHORT_ROWS + MIXED_LONG_ROWS);
        let over_2000 = mixed_rows.iter().filter(|(.., t)| t.len() > 2000).count();
        let mixed_groups: Vec<(String, &'static str, Vec<String>)> = mixed_rows
            .into_iter()
            .map(|(id, kind, text)| {
                let chunks = mixed_embedder.chunk_text(&text);
                (id, kind, chunks)
            })
            .collect();

        // reindex's exact block shape: the flatten accumulates until
        // REINDEX_BLOCK rows (groups never split across blocks; an oversized
        // group runs alone) — mirror of the block loop in
        // `EmbeddingService::reindex`, so the batch stats below measure the
        // batches the REAL reindex forwards, not a hypothetical one-block
        // shape.
        let mut mixed_blocks: Vec<Vec<&(String, &'static str, Vec<String>)>> = Vec::new();
        let mut cur: Vec<&(String, &'static str, Vec<String>)> = Vec::new();
        let mut cur_rows = 0usize;
        for g in &mixed_groups {
            if !cur.is_empty()
                && cur_rows + g.2.len() > crate::mcp::embedding_service::REINDEX_BLOCK
            {
                mixed_blocks.push(std::mem::take(&mut cur));
                cur_rows = 0;
            }
            cur_rows += g.2.len();
            cur.push(g);
        }
        if !cur.is_empty() {
            mixed_blocks.push(cur);
        }

        let mut flatten_rows = 0usize;
        let mut mixed_forward_ms = 0.0f64;
        let mut mixed_embed_ms = 0.0f64;
        let mut pad_tokens = 0u64;
        let mut real_tokens = 0u64;
        let mut batches = 0usize;
        let mut cap_rows = 0usize; // encodings at the positional cap
        let mut cap_batches = 0usize; // batches whose Smax == the cap
        let mut cap_free_batch_rows: Vec<usize> = Vec::new();
        let mut smax_seq: Vec<usize> = Vec::new();
        for block in &mixed_blocks {
            let texts: Vec<&str> = block
                .iter()
                .flat_map(|(.., chunks)| chunks.iter().map(String::as_str))
                .collect();
            let nb = texts.len();
            flatten_rows += nb;
            let mut encs: Vec<tokenizers::Encoding> = Vec::with_capacity(nb);
            for t in &texts {
                encs.push(mixed_tok.encode(*t, true).unwrap());
            }
            // embed()'s bucketing shape: stable length sort, EMBED_BATCH
            // chunks, each padding to the chunk's longest row.
            let mut sorted: Vec<&tokenizers::Encoding> = encs.iter().collect();
            sorted.sort_by_key(|a| a.get_ids().len());
            for chunk in sorted.chunks(crate::retrieval::embedding::EMBED_BATCH) {
                let lens: Vec<usize> = chunk.iter().map(|e| e.get_ids().len()).collect();
                let smax = *lens.iter().max().unwrap();
                let sum: usize = lens.iter().sum();
                pad_tokens += ((smax * lens.len()) - sum) as u64;
                real_tokens += sum as u64;
                batches += 1;
                smax_seq.push(smax);
                cap_rows += lens.iter().filter(|&&l| l == model_cap).count();
                if smax == model_cap {
                    cap_batches += 1;
                } else {
                    cap_free_batch_rows.push(lens.len());
                }
            }
            // forward, pre-tokenized, embed()'s length-sorted batch shape
            // (same methodology as the short-corpus forward line above).
            let t0 = Instant::now();
            let fw = mixed_embedder.forward_with_batch_retry(&sorted).unwrap();
            mixed_forward_ms += t0.elapsed().as_secs_f64() * 1000.0;
            assert!(fw.iter().all(|v| !v.is_empty()));
            // embed e2e over the same block texts (tokenize + sort + forward
            // + pool) — the denominator shape of the short-corpus embed line.
            let t0 = Instant::now();
            let vectors = mixed_embedder.embed(&texts).unwrap();
            mixed_embed_ms += t0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(vectors.len(), nb);
        }
        assert!(
            flatten_rows > MIXED_SHORT_ROWS + MIXED_LONG_ROWS,
            "long rows must chunk into extra flatten rows"
        );

        // reindex e2e over the mixed corpus (the real function: chunk
        // collection + embed + chunk-set writes; force, fresh repo).
        let mut mixed_provider = crate::mcp::server::DefaultMemoryProvider::new(
            mixed_repo,
            crate::config::Config::default(),
        );
        mixed_provider.swap_embedder_for_test(Box::new(mixed_embedder));
        let t0 = Instant::now();
        let mixed_report = mixed_provider
            .reindex_embeddings(None, true, false)
            .unwrap();
        let mixed_elapsed = t0.elapsed().as_secs_f64();
        assert_eq!(
            mixed_report.embedded,
            MIXED_SHORT_ROWS + MIXED_LONG_ROWS,
            "the mixed corpus must re-embed fully"
        );

        println!(
            "── mixed long-doc form ({} memories → {flatten_rows} flatten chunk rows; \
             >2000-char share {over_2000} = {:.1}% ≈ the real-library victim form) ──",
            MIXED_SHORT_ROWS + MIXED_LONG_ROWS,
            over_2000 as f64 / (MIXED_SHORT_ROWS + MIXED_LONG_ROWS) as f64 * 100.0
        );
        println!(
            "  forward (pre-tokenized): {:8.3} ms/flatten-row",
            mixed_forward_ms / flatten_rows as f64
        );
        println!(
            "  embed e2e              : {:8.3} ms/flatten-row",
            mixed_embed_ms / flatten_rows as f64
        );
        println!(
            "  reindex e2e            : {:8.3} ms/memory ({:.1} rows/s, \
             {} memories → {flatten_rows} flatten rows)",
            mixed_elapsed * 1000.0 / (MIXED_SHORT_ROWS + MIXED_LONG_ROWS) as f64,
            mixed_report.embedded as f64 / mixed_elapsed,
            mixed_report.embedded
        );
        let embed_batch = crate::retrieval::embedding::EMBED_BATCH;
        println!(
            "  pad ratio Σ(Smax-len)/Σlen: {:.3} ({} pad / {} real tokens over \
             {batches} batches of ≤{embed_batch} rows, reindex block shape) — the \
             bucketing-second-stage gain upper bound",
            pad_tokens as f64 / real_tokens as f64,
            pad_tokens,
            real_tokens,
        );
        println!(
            "  batch composition: cap rows (len == {model_cap}) {cap_rows}, \
             cap-triggered batches (Smax == cap) {cap_batches}/{batches}, \
             cap-free batch row counts {cap_free_batch_rows:?}, \
             Smax sequence {smax_seq:?}"
        );
    }
}
