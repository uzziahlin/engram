use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Top-level configuration for the engram memory runtime.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub storage: StorageConfig,
    #[serde(default)]
    pub retrieval: RetrievalConfig,
    #[serde(default)]
    pub context: ContextConfig,
    #[serde(default)]
    pub mcp: McpConfig,
    #[serde(default)]
    pub semantic: SemanticConfig,
    #[serde(default)]
    pub reflection: ReflectionConfig,
    #[serde(default)]
    pub security: SecurityConfig,
    #[serde(default)]
    pub http: HttpConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageConfig {
    #[serde(default = "StorageConfig::default_database_path")]
    pub database_path: PathBuf,
    /// query_log rows older than this are pruned by `engram maintain`.
    /// query_log grows by one row per search and has no natural bound.
    #[serde(default = "StorageConfig::default_query_log_retention_days")]
    pub query_log_retention_days: u64,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            database_path: Self::default_database_path(),
            query_log_retention_days: Self::default_query_log_retention_days(),
        }
    }
}

impl StorageConfig {
    fn default_database_path() -> PathBuf {
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".engram")
            .join("memory.db")
    }

    fn default_query_log_retention_days() -> u64 {
        90
    }
}

/// Expand a leading `~` to the user's home directory.
///
/// Handles both `~` and `~/path` forms; any other input is returned unchanged.
/// Does not expand `~user` (another user's home) — that is out of scope and
/// not exposed by the `dirs` crate.
fn expand_tilde(path: &std::path::Path) -> PathBuf {
    let Some(s) = path.to_str() else {
        return path.to_path_buf();
    };
    if s == "~" {
        return dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
    }
    if let Some(rest) = s.strip_prefix("~/") {
        return dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(rest);
    }
    path.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_tilde_expands_home_prefix() {
        let home = dirs::home_dir().expect("home dir should be available in test env");
        assert_eq!(expand_tilde(std::path::Path::new("~")), home);
        assert_eq!(
            expand_tilde(std::path::Path::new("~/.engram/memory.db")),
            home.join(".engram/memory.db")
        );
    }

    #[test]
    fn expand_tilde_passes_through_absolute_and_relative_paths() {
        assert_eq!(
            expand_tilde(std::path::Path::new("/var/data/memory.db")),
            PathBuf::from("/var/data/memory.db")
        );
        assert_eq!(
            expand_tilde(std::path::Path::new("relative/path.db")),
            PathBuf::from("relative/path.db")
        );
    }

    #[test]
    fn load_from_file_expands_tilde_in_database_path() {
        let dir = std::env::temp_dir();
        let config_path = dir.join("engram_tilde_test_config.toml");
        std::fs::write(
            &config_path,
            "[storage]\ndatabase_path = \"~/.engram/memory.db\"\n",
        )
        .unwrap();
        let config = Config::load_from_file(&config_path).expect("config should load");
        let _ = std::fs::remove_file(&config_path);

        let home = dirs::home_dir().expect("home dir should be available in test env");
        assert_eq!(
            config.storage.database_path,
            home.join(".engram").join("memory.db"),
            "tilde must be expanded to an absolute home path"
        );
    }

    #[test]
    fn retrieval_half_life_defaults_to_30_days() {
        assert_eq!(RetrievalConfig::default().recency_half_life_days, 30);
    }

    #[test]
    fn mcp_worker_threads_defaults_to_1() {
        // Default 1 = sequential request processing (safe for stdio MCP where
        // a single client pipelines dependent requests, e.g. create-then-search).
        // Raising worker_threads opts into concurrent processing.
        assert_eq!(McpConfig::default().worker_threads, 1);
    }

    #[test]
    fn semantic_defaults_off_with_multilingual_model() {
        let c = SemanticConfig::default();
        assert!(!c.enabled);
        assert_eq!(
            c.model_id,
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        );
        assert_eq!(c.top_k, 50);
        assert!(c.model_path.is_none());
        assert!((c.min_cosine - 0.25).abs() < 1e-6);
        // Language-aware gate knob defaults to None: zero behavior change
        // until explicitly configured.
        assert!(c.cjk_bm25_arm_gate.is_none());
        // S3-A vector-arm kill switch defaults to None for the same reason.
        assert!(c.disable_cjk_vector_arm.is_none());
    }

    #[test]
    fn min_cosine_out_of_range_is_rejected() {
        let dir = std::env::temp_dir();
        for bad in ["1.5", "-0.1"] {
            let path = dir.join("engram_min_cosine_test.toml");
            std::fs::write(&path, format!("[semantic]\nmin_cosine = {bad}\n")).unwrap();
            assert!(
                Config::load_from_file(&path).is_err(),
                "min_cosine {bad} must fail validation"
            );
            let _ = std::fs::remove_file(&path);
        }
    }

    /// The CJK gate override is a relevance-like fraction in [0, 1] — same
    /// bounds and same NaN hazard as `min_cosine` (NaN makes every `>=`
    /// comparison false, silently emptying the BM25 arm for CJK queries).
    #[test]
    fn cjk_bm25_arm_gate_out_of_range_is_rejected() {
        let dir = std::env::temp_dir();
        for bad in ["1.5", "-0.1", "nan"] {
            let path = dir.join("engram_cjk_gate_test.toml");
            std::fs::write(&path, format!("[semantic]\ncjk_bm25_arm_gate = {bad}\n")).unwrap();
            assert!(
                Config::load_from_file(&path).is_err(),
                "cjk_bm25_arm_gate {bad} must fail validation"
            );
            let _ = std::fs::remove_file(&path);
        }
        // An in-range value parses and round-trips.
        let path = dir.join("engram_cjk_gate_ok.toml");
        std::fs::write(&path, "[semantic]\ncjk_bm25_arm_gate = 0.4\n").unwrap();
        let loaded = Config::load_from_file(&path).expect("in-range gate must parse");
        assert!((loaded.semantic.cjk_bm25_arm_gate.unwrap() - 0.4).abs() < 1e-6);
        let _ = std::fs::remove_file(&path);
    }

    /// Pin `known_section_keys` to the actual serde field sets: a struct
    /// field added without updating the table fails here, and the unknown-key
    /// warning goes stale with it. Every Option must be filled before
    /// serializing — toml cannot represent None.
    #[test]
    fn known_section_keys_match_serde_fields() {
        let mut config = Config::default();
        config.semantic.model_path = Some(PathBuf::from("model-dir"));
        let parsed = toml::Value::try_from(&config).expect("config serializes to toml");
        let table = parsed.as_table().expect("top-level table");
        for (section, value) in table {
            let fields = value.as_table().expect("section table").keys().cloned();
            let known = Config::known_section_keys(section);
            for f in fields {
                assert!(
                    known.contains(&f.as_str()),
                    "[{section}] serde field '{f}' is missing from known_section_keys — add it so unknown-key warnings stay accurate"
                );
            }
        }
    }

    #[test]
    fn unknown_keys_reports_typos_and_tolerates_rrf_k() {
        let parsed: toml::Value = toml::from_str(
            r#"
[sotrage]                       # typo'd section
database_path = "x"
[retrieval]
defalut_limit = 5               # typo'd key
default_limit = 10              # fine
[semantic]
rrf_k = 60                      # tolerated historical key
enabled = false
unknown_future_key = 1          # not tolerated
"#,
        )
        .unwrap();
        let mut unknown = Config::unknown_keys(&parsed);
        unknown.sort(); // toml tables iterate in key order, not file order
        assert_eq!(
            unknown,
            vec![
                "[sotrage]".to_string(),
                "retrieval.defalut_limit".to_string(),
                "semantic.unknown_future_key".to_string()
            ],
            "{unknown:?}"
        );
    }

    #[test]
    fn load_from_file_warns_but_accepts_unknown_keys() {
        let dir = std::env::temp_dir();
        let config_path = dir.join("engram_unknown_key_test_config.toml");
        std::fs::write(
            &config_path,
            "[retrieval]\nwrite_dedup = true\ndefalut_limit = 10\n[semantic]\nrrf_k = 60\n",
        )
        .unwrap();
        // Must load fine (warn only) — the tolerated key and the typo do not block startup.
        let config = Config::load_from_file(&config_path).expect("unknown keys warn, never fail");
        let _ = std::fs::remove_file(&config_path);
        assert!(config.retrieval.write_dedup);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalConfig {
    /// Default `limit` for search/list tools when the caller omits it.
    #[serde(default = "RetrievalConfig::default_limit")]
    pub default_limit: usize,
    #[serde(default = "RetrievalConfig::default_recency_half_life_days")]
    pub recency_half_life_days: u64,
    /// Intent-aware ranking: classified intent keywords adjust the reranker's
    /// type/recency/importance weights. Every type is always searched — routing
    /// is soft, it never narrows the sources (recall first).
    #[serde(default = "RetrievalConfig::default_intent_routing")]
    pub intent_routing: bool,
    /// Graph-based second-tier retrieval: memories sharing an entity (file/
    /// tool) with the top search hits are appended as low-rank context.
    #[serde(default = "RetrievalConfig::default_graph_expansion")]
    pub graph_expansion: bool,
    /// Write-time exact-duplicate guard: create_* returns the existing
    /// memory instead of storing a byte-identical copy (same normalized
    /// dedup text as consolidation uses). Off restores unconditional writes.
    #[serde(default = "RetrievalConfig::default_write_dedup")]
    pub write_dedup: bool,
    /// Global ranking-signal weights. Defaults reproduce the pre-config
    /// hard-coded values, so an absent `[retrieval]` section is a no-op.
    /// `weight_relevance` scales the BM25 score; the other three are the base
    /// values the per-intent planner adjusts (max-increments) on top of.
    #[serde(default = "RetrievalConfig::default_weight_relevance")]
    pub weight_relevance: f32,
    #[serde(default = "RetrievalConfig::default_weight_recency")]
    pub weight_recency: f32,
    #[serde(default = "RetrievalConfig::default_weight_importance")]
    pub weight_importance: f32,
    #[serde(default = "RetrievalConfig::default_weight_type")]
    pub weight_type: f32,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            default_limit: Self::default_limit(),
            recency_half_life_days: Self::default_recency_half_life_days(),
            intent_routing: Self::default_intent_routing(),
            graph_expansion: Self::default_graph_expansion(),
            write_dedup: Self::default_write_dedup(),
            weight_relevance: Self::default_weight_relevance(),
            weight_recency: Self::default_weight_recency(),
            weight_importance: Self::default_weight_importance(),
            weight_type: Self::default_weight_type(),
        }
    }
}

impl RetrievalConfig {
    fn default_limit() -> usize {
        10
    }
    fn default_recency_half_life_days() -> u64 {
        30
    }
    fn default_intent_routing() -> bool {
        true
    }
    fn default_graph_expansion() -> bool {
        true
    }
    fn default_write_dedup() -> bool {
        true
    }
    // Defaults sum to 1.0: relevance is the dominant signal (the query terms
    // matched), the static priors only break ties. The planner renormalizes
    // after per-intent adjustments, so custom values may use any scale.
    fn default_weight_relevance() -> f32 {
        0.5
    }
    fn default_weight_recency() -> f32 {
        0.15
    }
    fn default_weight_importance() -> f32 {
        0.2
    }
    fn default_weight_type() -> f32 {
        0.15
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextConfig {
    #[serde(default = "ContextConfig::default_context_window_tokens")]
    pub context_window_tokens: usize,
    #[serde(default = "ContextConfig::default_memory_budget_percent")]
    pub memory_budget_percent: u8,
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            context_window_tokens: Self::default_context_window_tokens(),
            memory_budget_percent: Self::default_memory_budget_percent(),
        }
    }
}

impl ContextConfig {
    fn default_context_window_tokens() -> usize {
        200_000
    }
    fn default_memory_budget_percent() -> u8 {
        15
    }
}

/// MCP server config. stdio is the only transport implemented; `transport`
/// was removed after lingering as a dead knob — re-add it together with an
/// actual HTTP transport, not before.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpConfig {
    #[serde(default = "McpConfig::default_worker_threads")]
    pub worker_threads: usize,
}

impl Default for McpConfig {
    fn default() -> Self {
        Self {
            worker_threads: Self::default_worker_threads(),
        }
    }
}

impl McpConfig {
    fn default_worker_threads() -> usize {
        1
    }
}

/// Semantic / embedding retrieval config. Disabled by default to keep the
/// release binary self-contained; only takes effect with `--features semantic`.
///
/// NOTE: the old `rrf_k` knob was removed — it had no observable effect
/// (rank-based fusion is scale-blind, see `retrieval::fusion`). Configs still
/// carrying `rrf_k` keep parsing; the key is ignored.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "SemanticConfig::default_model_id")]
    pub model_id: String,
    /// Override model directory (air-gapped / user-provided). When None, the
    /// model is fetched on first run into `~/.engram/models/<model_id>`.
    #[serde(default)]
    pub model_path: Option<PathBuf>,
    #[serde(default = "SemanticConfig::default_top_k")]
    pub top_k: usize,
    /// Cosine floor for the vector arm: candidates below it never enter the
    /// vector ranking nor get materialized as vector-only hits (round-7
    /// P1-2 — without a floor, the embedder's noise floor made every query
    /// "match" ~top_k documents and zero-hit queries return filler). 0.25
    /// was sized just under the pre-P2 MiniLM default's measured
    /// unrelated-pair band on the corrected embed pipeline (unrelated ≈
    /// 0.08, paraphrase ≈ 0.37; before the P0 fix — the tokenizer.json's
    /// built-in Fixed-128 padding + PAD-inclusive mean, see
    /// `retrieval::embedding` — ALL pairs collapsed into 0.62-0.91 and this
    /// floor never fired). The P2 default model
    /// (paraphrase-multilingual-MiniLM-L12-v2) re-measures: query-level
    /// Chinese unrelated ≤ 0.24 and true paraphrase ≥ 0.72, so 0.25 still
    /// separates the query-level bands. Doc-level unrelated pairs sit
    /// partially above it — Chinese 0.17-0.34, English 0.13-0.37 with a
    /// same-register outlier at 0.47 (auth-refactor×nightly: two corpus
    /// docs about genuinely disjoint topics that still land in the
    /// near-domain band on register alone) — all pinned by the anchor
    /// tests in `retrieval::embedding`.
    ///
    /// DECIDED, P2 recalibration slice (2026-12): the floor STAYS 0.25. The
    /// raise-to-0.38 criterion (English doc-level unrelated upper edge
    /// ≤ 0.36 AND weak-true lower edge ≥ 0.42) fails on the upper edge:
    /// that 0.47 unrelated outlier overlaps the English weak-true band
    /// (0.4279-0.5620), so no threshold separates register-level noise
    /// from real same-topic pairs — raising the floor would trade known
    /// noise leakage for dropping measured weak-true pairs. The
    /// real-model golden rank baseline (`retrieval::eval::
    /// real_model_golden_rank_baseline`, 27 cases) shows the 0.25 floor
    /// dropping nothing: every case non-empty, the weak-lexical
    /// paraphrase/cjk cases rank 1-2. Raise it if your corpus produces
    /// noisy weak hits, lower it only if genuinely relevant memories are
    /// being dropped.
    ///
    /// SEMANTIC CHANGE (schema v11 chunking, 2026-12 slice 1): the floor
    /// moved from MEMORY level to CHUNK level. Long memories store one
    /// vector per sentence-aligned chunk and the vector arm scores a memory
    /// by its BEST chunk (`vector::top_k_max_cosine`), so this floor now
    /// filters the best-chunk score: a memory enters the arm when ANY of
    /// its chunks clears the floor. Every within-cap memory (and every
    /// pre-v11 store before a reindex) owns exactly one chunk-0 row and
    /// scores bit-identically to the old whole-text cosine — the semantic
    /// only widens for texts that previously lost their tail to truncation.
    /// No recalibration was needed for the measured bands above (they are
    /// whole-text/query-level pairs, i.e. the single-chunk subset).
    #[serde(default = "SemanticConfig::default_min_cosine")]
    pub min_cosine: f32,
    /// Language-aware override of the semantic fusion's BM25-arm gate for
    /// CJK-heavy queries (`None` = default = behavior unchanged; this knob
    /// only takes effect when explicitly set). The measured 0.7 gate
    /// (`fusion::BM25_ARM_MIN_RELEVANCE`) is calibrated on English queries;
    /// layer-2 measurement (2026-12, see the constant's doc) showed Chinese
    /// mixed queries land at calibrated BM25 relevance 0.43–0.61 across
    /// both tokenizers — every candidate drops below 0.7 and the query
    /// returns EMPTY. Setting this applies the lower gate to queries whose
    /// CJK character ratio reaches `fusion::CJK_GATE_TRIGGER_RATIO` (0.1);
    /// pure-English queries keep 0.7.
    ///
    /// Measured calibration (2026-12, layer-2 anchor 2 — full band table on
    /// `fusion::BM25_ARM_MIN_RELEVANCE`): the only measured gap between the
    /// one false positive (0.4269, a per-char single-character fluke that
    /// jieba never produces) and the lowest true target (0.4800) is
    /// [0.4269, 0.4800), so **0.45** is the recommended value — it blocks
    /// the fluke and rescues every measured true target (0.4800 / 0.5357 /
    /// 0.5667 mixed, 0.5125 pure-CJK jieba, 0.7400 pure-CJK per-char),
    /// tightest margin 0.03. Calibrated on the 28-row golden corpus;
    /// re-measure on CJK-heavy corpora before tightening. Model-INDEPENDENT
    /// by construction: the 0.45 gap is measured on BM25 calibrated
    /// relevance under BOTH tokenizers (per-char and jieba), a lexical
    /// quantity that never touches the embedding model — switching
    /// `semantic.model_id` does NOT require re-measuring this gate (only
    /// `min_cosine` moves with a model swap; see its doc).
    #[serde(default)]
    pub cjk_bm25_arm_gate: Option<f32>,
    /// S3-A opt-in kill switch for the semantic fusion's VECTOR arm on
    /// pure-Chinese queries (`None` = default = behavior unchanged;
    /// `Some(true)` enables the split; `Some(false)` is an explicit off,
    /// identical to `None`). When enabled, a query whose CJK character
    /// ratio reaches `fusion::CJK_VECTOR_ARM_DISABLE_RATIO` (0.9 —
    /// near-pure Chinese only) skips the vector arm entirely and falls
    /// back to the BM25 arm's ranking. The knob was introduced on the
    /// pre-P2 MiniLM default's measurements, where the Chinese cosine arm
    /// was pure [UNK]-noise (all 17 measured unrelated pairs
    /// 0.4536–0.6874, paraphrase band overlapping with no separating
    /// threshold, verbatim queries ranked inverted). The P2 default model
    /// (paraphrase-multilingual-MiniLM-L12-v2) restored a real Chinese
    /// signal band — paraphrase ≥ 0.72, the verbatim inversion fixed,
    /// cross-language recall now exists — and the P2 recalibration slice
    /// has RE-DECIDED the default: it STAYS `None` (bit-for-bit unchanged).
    /// Evidence: the three restored-signal measurements (verbatim fix
    /// 0.7467 > cross-topic 0.4347; the real paraphrase band 0.7242-0.7667;
    /// cross-language recall 0.5479 / 0.4887 — all pinned in
    /// `retrieval::embedding`), where disabling the arm would now LOSE
    /// recall instead of filtering noise; plus the standing real-model
    /// golden rank baseline (`retrieval::eval::
    /// real_model_golden_rank_baseline`, 27 cases, all non-empty) as the
    /// permanent monitor. FLIP TRIGGER: pure-Chinese queries' fused top-k
    /// measurably degrading against the BM25-only ranking on that baseline
    /// re-opens this default (the one measured degradation so far is a
    /// MIXED-query fusion effect — procedural-review rank 5 vs baseline 1 —
    /// which this knob does not touch; its measured repair shape is this
    /// knob + `cjk_bm25_arm_gate` together). Mixed queries keep the
    /// vector arm: their rank-0 correctness rides on surviving English
    /// tokens.
    ///
    /// Orthogonal to `cjk_bm25_arm_gate`, and the two can be set
    /// together — that combination is the measured repair shape for
    /// pure-Chinese queries: BM25-only fusion, gated. With only this knob
    /// set, a pure-Chinese query still sees the default 0.7 BM25 gate
    /// (`fusion::BM25_ARM_MIN_RELEVANCE`): candidates whose calibrated
    /// relevance clears it keep the arm, everything else drops out of the
    /// fused list.
    #[serde(default)]
    pub disable_cjk_vector_arm: Option<bool>,
}

impl Default for SemanticConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            model_id: Self::default_model_id(),
            model_path: None,
            top_k: Self::default_top_k(),
            min_cosine: Self::default_min_cosine(),
            cjk_bm25_arm_gate: None,
            disable_cjk_vector_arm: None,
        }
    }
}

impl SemanticConfig {
    /// P2 (2026-12): paraphrase-multilingual-MiniLM-L12-v2 replaced
    /// all-MiniLM-L6-v2 as the default — its XLM-R vocabulary (250037
    /// tokens) eliminates the Chinese [UNK] artifact outright (0% vs the
    /// MiniLM-era 75.8-87.5%), and the re-measured bands are pinned by the
    /// anchor tests in `retrieval::embedding`. A config.toml
    /// `[semantic] model_id` line still switches models: the directory is
    /// derived from the id's last `/` segment (see
    /// `mcp::embedding_service::model_dir`), and reindexing re-embeds
    /// everything because query-time vectors are filtered by `model_id`.
    fn default_model_id() -> String {
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2".to_string()
    }
    fn default_top_k() -> usize {
        50
    }
    fn default_min_cosine() -> f32 {
        0.25
    }
}

/// Reflection engine config. The reflection pass scans active failures, groups
/// them by tag, and proposes a preventive procedural rule whenever a tag recurs
/// at least `min_occurrences` times.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReflectionConfig {
    /// Minimum active failures sharing a tag before a preventive rule is
    /// proposed. Default 3.
    #[serde(default = "ReflectionConfig::default_min_occurrences")]
    pub min_occurrences: usize,
    /// Whether the AGENT may confirm pending suggestions via the MCP
    /// `confirm_suggestion` tool. Default true (current behavior). Set false
    /// to enforce the documented "awaiting human confirmation" model:
    /// confirmation then happens only via `engram confirm-suggestion` on the
    /// CLI, and the MCP tool refuses with guidance.
    #[serde(default = "ReflectionConfig::default_agent_confirm")]
    pub agent_confirm: bool,
}

impl Default for ReflectionConfig {
    fn default() -> Self {
        Self {
            min_occurrences: Self::default_min_occurrences(),
            agent_confirm: Self::default_agent_confirm(),
        }
    }
}

impl ReflectionConfig {
    fn default_min_occurrences() -> usize {
        3
    }
    fn default_agent_confirm() -> bool {
        true
    }
}

/// MCP Streamable-HTTP transport config (see `src/mcp/http.rs`). Disabled by
/// default — stdio remains the primary transport.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HttpConfig {
    #[serde(default)]
    pub enabled: bool,
    /// Bind address, e.g. "127.0.0.1:8742".
    #[serde(default = "HttpConfig::default_bind")]
    pub bind: String,
    /// Bearer token REQUIRED when enabled — an open memory server is a
    /// data exfiltration channel; startup refuses an empty token.
    #[serde(default)]
    pub auth_token: String,
}

impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            bind: Self::default_bind(),
            auth_token: String::new(),
        }
    }
}

impl HttpConfig {
    fn default_bind() -> String {
        "127.0.0.1:8742".to_string()
    }
}

/// Filesystem-access guard config. `repo_path` arguments come from the MCP
/// client (ultimately the agent, which can be steered by prompt injection);
/// see `src/path_guard.rs` for the enforcement rules.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SecurityConfig {
    /// When non-empty, `ingest_commits`/`collect_sources` only accept
    /// `repo_path` values under one of these roots (canonical comparison).
    /// Empty (default) = no allowlist; the home directory and filesystem
    /// root are rejected unconditionally either way.
    #[serde(default)]
    pub allowed_roots: Vec<PathBuf>,
}

/// Top-level section names of `Config` (the serde field set of the root
/// struct). `warn_unknown_keys` consults this plus [`Config::known_section_keys`].
const KNOWN_ROOT_KEYS: &[&str] = &[
    "storage",
    "retrieval",
    "context",
    "mcp",
    "semantic",
    "reflection",
    "security",
    "http",
];

/// Keys tolerated but NOT part of the schema: historical names that were
/// removed, listed as `(section, key)` so a typo anywhere else still warns.
/// `rrf_k` tuned the pre-RRF max-injection fusion constant; it never had an
/// observable effect (rank-based fusion is scale-blind — see the
/// `[semantic]` note below), and configs still carrying it keep parsing.
const TOLERATED_KEYS: &[(&str, &str)] = &[("semantic", "rrf_k")];

impl Config {
    /// Serde field names of each config section, mirroring the structs above.
    /// Pinned against the actual serde field sets by
    /// `known_section_keys_match_serde_fields` — a new field that misses this
    /// table fails that test, so unknown-key warnings cannot go stale.
    fn known_section_keys(section: &str) -> &'static [&'static str] {
        match section {
            "storage" => &["database_path", "query_log_retention_days"],
            "retrieval" => &[
                "default_limit",
                "recency_half_life_days",
                "intent_routing",
                "graph_expansion",
                "write_dedup",
                "weight_relevance",
                "weight_recency",
                "weight_importance",
                "weight_type",
            ],
            "context" => &["context_window_tokens", "memory_budget_percent"],
            "mcp" => &["worker_threads"],
            "semantic" => &[
                "enabled",
                "model_id",
                "model_path",
                "top_k",
                "min_cosine",
                "cjk_bm25_arm_gate",
                "disable_cjk_vector_arm",
            ],
            "reflection" => &["min_occurrences", "agent_confirm"],
            "security" => &["allowed_roots"],
            "http" => &["enabled", "bind", "auth_token"],
            _ => &[],
        }
    }

    /// Paths of config keys absent from the schema: top-level sections as
    /// `[name]`, inner keys as `section.key`. Tolerated historical keys are
    /// excluded. Split from the warning side so tests can assert the list.
    fn unknown_keys(parsed: &toml::Value) -> Vec<String> {
        let mut unknown = Vec::new();
        let Some(table) = parsed.as_table() else {
            return unknown;
        };
        for (key, value) in table {
            if !KNOWN_ROOT_KEYS.contains(&key.as_str()) {
                unknown.push(format!("[{key}]"));
                continue;
            }
            let known = Self::known_section_keys(key);
            if let Some(sub) = value.as_table() {
                for sk in sub.keys() {
                    if !known.contains(&sk.as_str())
                        && !TOLERATED_KEYS.iter().any(|(s, k)| s == key && k == sk)
                    {
                        unknown.push(format!("{key}.{sk}"));
                    }
                }
            }
        }
        unknown
    }

    /// Warn (never fail) about config keys the schema does not know. Serde
    /// silently drops them, which used to turn a typo'd section/key into a
    /// no-op knob running on defaults. `deny_unknown_fields` would break
    /// forward/backward compatibility (older/newer binaries meeting newer/
    /// older configs), so a warning is the whole contract.
    fn warn_unknown_keys(parsed: &toml::Value) {
        for path in Self::unknown_keys(parsed) {
            tracing::warn!(
                "ignored unknown config key: {path} (not in the schema; check for a typo)"
            );
        }
    }

    /// Load configuration from a TOML file, falling back to defaults for missing fields.
    pub fn load_from_file(path: &std::path::Path) -> anyhow::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        let parsed: toml::Value = toml::from_str(&content)?;
        Self::warn_unknown_keys(&parsed);
        let mut config: Config = Config::deserialize(parsed)?;
        // User-facing config paths may use the `~` home shorthand (e.g. "~/.engram/memory.db").
        // `~` is a shell convention, not an OS path feature — if left unexpanded, SQLite treats
        // it as a relative path and creates a literal `~/` directory under the process cwd.
        // Expand it at the config boundary so the rest of the system sees an absolute path.
        config.storage.database_path = expand_tilde(&config.storage.database_path);
        config.security.allowed_roots = config
            .security
            .allowed_roots
            .iter()
            .map(|p| expand_tilde(p))
            .collect();
        // Validate on every load path, not just `load()` — embedders and tests
        // that use `load_from_file` directly must not bypass range checks.
        config.validate()?;
        Ok(config)
    }

    /// Load configuration with priority: CLI > env vars > config file > defaults.
    /// For MVP, this supports config file and defaults only.
    pub fn load() -> anyhow::Result<Self> {
        let config_path = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".engram")
            .join("config.toml");

        if !config_path.exists() {
            return Ok(Self::default());
        }

        let config = Self::load_from_file(&config_path)?;
        config.validate()?;
        Ok(config)
    }

    /// Validate configuration fields are within acceptable ranges.
    fn validate(&self) -> anyhow::Result<()> {
        if self.context.memory_budget_percent == 0 || self.context.memory_budget_percent > 50 {
            anyhow::bail!(
                "context.memory_budget_percent must be between 1 and 50, got {}",
                self.context.memory_budget_percent
            );
        }
        if self.context.context_window_tokens < 1000 {
            anyhow::bail!(
                "context.context_window_tokens must be >= 1000, got {}",
                self.context.context_window_tokens
            );
        }
        if self.retrieval.default_limit == 0 || self.retrieval.default_limit > 1000 {
            anyhow::bail!(
                "retrieval.default_limit must be between 1 and 1000, got {}",
                self.retrieval.default_limit
            );
        }
        // Weight sanity: finite, non-negative, not all-zero. NaN would poison
        // every partial_cmp in the reranker (NaN == NaN compares Equal), and a
        // negative weight silently inverts the ranking.
        let r = &self.retrieval;
        for (name, v) in [
            ("weight_relevance", r.weight_relevance),
            ("weight_recency", r.weight_recency),
            ("weight_importance", r.weight_importance),
            ("weight_type", r.weight_type),
        ] {
            if !v.is_finite() {
                anyhow::bail!("retrieval.{name} must be a finite number, got {v}");
            }
            if v < 0.0 {
                anyhow::bail!("retrieval.{name} must be >= 0, got {v}");
            }
        }
        if r.weight_relevance + r.weight_recency + r.weight_importance + r.weight_type <= 0.0 {
            anyhow::bail!(
                "retrieval weight_* must not all be zero (sum = {})",
                r.weight_relevance + r.weight_recency + r.weight_importance + r.weight_type
            );
        }
        if self.mcp.worker_threads == 0 || self.mcp.worker_threads > 64 {
            anyhow::bail!(
                "mcp.worker_threads must be between 1 and 64, got {}",
                self.mcp.worker_threads
            );
        }
        if self.reflection.min_occurrences == 0 {
            anyhow::bail!("reflection.min_occurrences must be >= 1, got 0",);
        }
        if self.http.enabled && self.http.auth_token.trim().is_empty() {
            anyhow::bail!(
                "http.enabled requires http.auth_token — refusing to start an \
                 unauthenticated memory server"
            );
        }
        if (self.semantic.enabled || cfg!(feature = "semantic")) && self.semantic.top_k == 0 {
            anyhow::bail!("semantic.top_k must be >= 1, got 0");
        }
        // NaN would make every `>= min_cosine` comparison false (the vector
        // arm silently vanishes); a value above 1.0 or below 0 is nonsense
        // for a cosine similarity.
        if !self.semantic.min_cosine.is_finite() || !(0.0..=1.0).contains(&self.semantic.min_cosine)
        {
            anyhow::bail!(
                "semantic.min_cosine must be between 0.0 and 1.0, got {}",
                self.semantic.min_cosine
            );
        }
        // Same bounds and same NaN hazard as min_cosine — this one gates a
        // calibrated relevance fraction, only ever compared with `>=`.
        if let Some(gate) = self.semantic.cjk_bm25_arm_gate {
            if !gate.is_finite() || !(0.0..=1.0).contains(&gate) {
                anyhow::bail!(
                    "semantic.cjk_bm25_arm_gate must be between 0.0 and 1.0, got {}",
                    gate
                );
            }
        }
        Ok(())
    }
}
