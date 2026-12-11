use crate::config::Config;
#[cfg(feature = "semantic")]
use crate::retrieval::bm25::SearchResult;
#[cfg(feature = "semantic")]
use crate::storage::repository::MemoryRepository;
#[cfg(feature = "semantic")]
use anyhow::Result;
#[cfg(feature = "semantic")]
use serde::Serialize;
#[cfg(feature = "semantic")]
use std::collections::HashSet;

/// Result of a `reindex_embeddings` run; serialized as the CLI's JSON output.
#[cfg(feature = "semantic")]
#[derive(Debug, Default, Serialize)]
pub struct ReindexReport {
    pub total: usize,
    pub embedded: usize,
    pub skipped: usize,
    pub failed: usize,
    pub dry_run: bool,
}

/// Local directory the model lives in: the explicit `model_path` override, or
/// the default cache location `~/.engram/models/<model basename>`. Shared by
/// [`EmbeddingService::init_embedder`] and the startup prefetch in `main.rs`
/// so the two can never disagree about where the files are.
#[cfg(feature = "semantic")]
pub(crate) fn model_dir(config: &crate::config::SemanticConfig) -> std::path::PathBuf {
    config.model_path.clone().unwrap_or_else(|| {
        dirs::home_dir()
            .unwrap_or_default()
            .join(".engram/models")
            .join(config.model_id.rsplit('/').next().unwrap_or("model"))
    })
}

pub struct EmbeddingService {
    #[cfg(feature = "semantic")]
    embedder: std::sync::Mutex<EmbedderSlot>,
    /// One-time initialization gate. The ~90MB model download happens OUTSIDE
    /// `embedder`'s mutex (double-checked: lock `init_lock`, re-check the
    /// slot, download, then take `embedder` to publish) so concurrent searches
    /// don't queue on the model fetch — they queue HERE instead, waiting for
    /// the winner to succeed or fail (never re-downloading in parallel).
    /// Lock order is always `init_lock` → `embedder`, never inverted.
    #[cfg(feature = "semantic")]
    init_lock: std::sync::Mutex<()>,
    #[cfg(feature = "semantic")]
    lazy_config: Box<crate::config::SemanticConfig>,
    /// Per-(project, model) vector cache: brute-force cosine used to
    /// re-deserialize every vector from SQLite on EVERY query (~15 MB per
    /// 10k memories). Entries are evicted wholesale on any write — coarse,
    /// but obviously correct (materialization drops ids that are gone or
    /// archived; see `get_active_*`).
    #[cfg(feature = "semantic")]
    vector_cache: std::sync::Mutex<VectorCache>,
}

/// Lazy embedder slot with bounded retry: a failed init (network hiccup
/// during the one-time model fetch, corrupted download) must not disable
/// semantic search for the whole process lifetime — retry at most once per
/// [`RETRY_INTERVAL_SECS`] instead.
#[cfg(feature = "semantic")]
struct EmbedderSlot {
    embedder: Option<std::sync::Arc<dyn crate::retrieval::embedding::EmbeddingProvider>>,
    next_retry_at: i64,
}

#[cfg(feature = "semantic")]
const RETRY_INTERVAL_SECS: i64 = 600;

/// Rows per reindex block handed to `embed`. The block — not the forward —
/// is the length-bucketing window: `embed` stable-sorts each block's
/// encodings by token length and forwards them in `EMBED_BATCH` (16) batches,
/// so every padded forward pads to a same-length neighborhood instead of the
/// block's global longest row. 256 rows in flight are ~1 MB of vectors —
/// negligible — while the sort spans nearly the whole pending set (a global
/// sort would buy almost nothing over this). `pub(crate)` so the reindex
/// attribution probe seeds exactly one block-sized slice of the scale corpus.
#[cfg(feature = "semantic")]
pub(crate) const REINDEX_BLOCK: usize = 256;

/// One cached vector with its memory identity: (memory_id, memory_type, vec).
#[cfg(feature = "semantic")]
pub type VectorEntry = (String, String, Vec<f32>);

/// One cached vector set: the project's active vectors plus the
/// `PRAGMA data_version` observed when they were loaded.
#[cfg(feature = "semantic")]
struct CachedVectors {
    /// `PRAGMA data_version` of the connection that loaded `vectors`. SQLite
    /// bumps this on a connection when ANOTHER connection commits — and leaves
    /// it unchanged for same-connection commits. It is therefore a free
    /// cross-process invalidation signal (a CLI process writing the DB is seen
    /// by the MCP server's next search), complementing — not replacing — the
    /// in-process `invalidate_vectors` (same-process writes do NOT bump it).
    data_version: i64,
    vectors: std::sync::Arc<Vec<VectorEntry>>,
}

/// (project_id, model_id) → the project's cached active vectors.
/// The `("*", model)` wildcard entry goes through the exact same path, so the
/// data_version check covers global search too.
#[cfg(feature = "semantic")]
type VectorCache = std::collections::HashMap<(String, String), CachedVectors>;

impl EmbeddingService {
    pub fn new(config: &Config) -> Self {
        #[cfg(feature = "semantic")]
        {
            Self {
                embedder: std::sync::Mutex::new(EmbedderSlot {
                    embedder: None,
                    next_retry_at: 0,
                }),
                init_lock: std::sync::Mutex::new(()),
                lazy_config: Box::new(config.semantic.clone()),
                vector_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
            }
        }
        #[cfg(not(feature = "semantic"))]
        {
            let _ = config;
            Self {}
        }
    }

    /// Test seam: build the service around a stub embedder (no model files,
    /// deterministic vectors) so the semantic path is testable in CI.
    #[cfg(feature = "semantic")]
    pub fn with_embedder(
        embedder: Box<dyn crate::retrieval::embedding::EmbeddingProvider>,
    ) -> Self {
        Self {
            embedder: std::sync::Mutex::new(EmbedderSlot {
                embedder: Some(std::sync::Arc::from(embedder)),
                next_retry_at: i64::MAX,
            }),
            init_lock: std::sync::Mutex::new(()),
            lazy_config: Box::new(crate::config::SemanticConfig::default()),
            vector_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    /// Test seam: swap the embedder IN PLACE, keeping the lazy config this
    /// service was built with. Unlike [`Self::with_embedder`] (which resets
    /// config to defaults — correct for the fusion-math unit tests), the
    /// provider-level swap (`DefaultMemoryProvider::swap_embedder_for_test`)
    /// must preserve it: harness configs set semantic knobs the fusion path
    /// reads from the lazy config (e.g. `cjk_bm25_arm_gate`), and silently
    /// resetting them here would make the config-to-fusion chain untestable
    /// end to end.
    #[cfg(all(test, feature = "semantic"))]
    pub(crate) fn swap_embedder_for_test(
        &mut self,
        embedder: Box<dyn crate::retrieval::embedding::EmbeddingProvider>,
    ) {
        let mut slot = self.embedder.lock().unwrap_or_else(|e| e.into_inner());
        slot.embedder = Some(std::sync::Arc::from(embedder));
        // Same never-backoff semantics `with_embedder` gives its stubs: the
        // stub cannot fail init, so a stale backoff must not keep it hidden.
        slot.next_retry_at = i64::MAX;
    }

    /// Lazily resolve the embedder: model download + load happens on FIRST
    /// USE, not at server startup — it used to block the MCP initialize
    /// handshake for the whole ~90 MB first-run fetch.
    ///
    /// Double-checked: the fast path holds `embedder` only to clone the Arc;
    /// the slow path downloads OUTSIDE both locks. Concurrent first searches
    /// serialize on `init_lock` — the first caller fetches the model while
    /// the others WAIT, then observe either the finished embedder or the
    /// failure's retry backoff (never a second download). A failure keeps
    /// the existing [`RETRY_INTERVAL_SECS`] backoff.
    #[cfg(feature = "semantic")]
    fn embedder(
        &self,
    ) -> Option<std::sync::Arc<dyn crate::retrieval::embedding::EmbeddingProvider>> {
        {
            let slot = self.embedder.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(embedder) = slot.embedder.clone() {
                return Some(embedder);
            }
            if jiff::Timestamp::now().as_second() < slot.next_retry_at {
                return None; // a recent init failed: back off instead of retrying
            }
        }
        // Slow path: exactly one thread downloads; latecomers block here
        // until it finishes (succeeds or fails), then re-check below.
        let _init_gate = self.init_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut slot = self.embedder.lock().unwrap_or_else(|e| e.into_inner());
        // Re-check after the wait: the winner may have succeeded…
        if let Some(embedder) = slot.embedder.clone() {
            return Some(embedder);
        }
        // …or failed and armed the backoff while we were queued.
        if jiff::Timestamp::now().as_second() < slot.next_retry_at {
            return None;
        }
        let initialized = Self::init_embedder(&self.lazy_config);
        if initialized.is_none() {
            // Failed: back off instead of re-attempting (and re-fetching) on
            // every search call.
            slot.next_retry_at = jiff::Timestamp::now().as_second() + RETRY_INTERVAL_SECS;
        }
        slot.embedder = initialized;
        slot.embedder.clone()
    }

    /// Drop cached vectors for a project (any write that can change the
    /// active vector set). `None` = drop everything (reindex, model change).
    ///
    /// A specific project's write ALSO drops the `("*", model)` global-search
    /// entry: the wildcard key never equals a real project id, so before this
    /// fix the global cache survived every invalidation and served stale
    /// (even archived) vectors for the life of the process.
    #[cfg(feature = "semantic")]
    pub fn invalidate_vectors(&self, project: Option<&str>) {
        let mut cache = self.vector_cache.lock().unwrap_or_else(|e| e.into_inner());
        match project {
            Some(p) => {
                cache.retain(|(proj, _), _| proj != p && proj != "*");
            }
            None => cache.clear(),
        }
    }

    /// Load the active vectors for (project, model), through the cache.
    ///
    /// Cross-process invalidation: `PRAGMA data_version` is read on a pooled
    /// connection before every lookup (one cheap pragma, no query). A value
    /// different from the cached entry's means SOME other connection/process
    /// committed since the load — reload instead of serving stale vectors
    /// (e.g. an `engram reindex` in a CLI process that the long-lived MCP
    /// server would otherwise never observe). Same-process writes are handled
    /// by `invalidate_vectors`, as before.
    #[cfg(feature = "semantic")]
    fn cached_vectors(
        &self,
        repo: &MemoryRepository,
        project_id: &str,
        model_id: &str,
    ) -> Result<std::sync::Arc<Vec<VectorEntry>>> {
        let key = (project_id.to_string(), model_id.to_string());
        let data_version: i64 = {
            let conn = repo.connection()?;
            conn.query_row("PRAGMA data_version", [], |r| r.get(0))?
        };
        {
            let cache = self.vector_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = cache.get(&key) {
                if hit.data_version == data_version {
                    return Ok(std::sync::Arc::clone(&hit.vectors));
                }
                // Stale: another connection committed since the load — reload.
            }
        }
        let loaded: Vec<VectorEntry> = repo.load_active_embeddings(project_id, model_id)?;
        let arc = std::sync::Arc::new(loaded);
        let mut cache = self.vector_cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.insert(
            key,
            CachedVectors {
                data_version,
                vectors: std::sync::Arc::clone(&arc),
            },
        );
        Ok(arc)
    }

    /// Build the embedding model from config (semantic enabled + model available).
    /// Returns None (logging a warning) on any failure so the server still runs
    /// in pure-BM25 mode.
    #[cfg(feature = "semantic")]
    fn init_embedder(
        config: &crate::config::SemanticConfig,
    ) -> Option<std::sync::Arc<dyn crate::retrieval::embedding::EmbeddingProvider>> {
        use crate::retrieval::embedding::{ensure_model, CandleBertEmbedder};
        if !config.enabled {
            return None;
        }
        let dir = model_dir(config);
        // Only auto-fetch when no explicit path was given (air-gapped users
        // provide model_path and we never touch the network).
        if config.model_path.is_none() {
            if let Err(e) = ensure_model(&config.model_id, &dir) {
                tracing::warn!(
                    "semantic enabled but model fetch failed ({e}); retrying later, BM25-only meanwhile"
                );
                return None;
            }
        }
        match CandleBertEmbedder::from_local(&dir, &config.model_id) {
            Ok(e) => {
                tracing::info!("semantic search enabled: model {}", config.model_id);
                Some(std::sync::Arc::new(e))
            }
            Err(e) => {
                tracing::warn!(
                    "semantic model load failed ({e}); retrying later, BM25-only meanwhile"
                );
                None
            }
        }
    }

    /// Embed `text` and store the vectors for `id`. No-op when the embedder is
    /// absent. Failures are logged, never fatal (embedding is an enhancement).
    ///
    /// Chunked writes (schema v11): `chunk_text` splits a text beyond the
    /// positional cap into sentence-aligned chunks, each embedded and stored
    /// as its own `chunk_idx` row; a within-cap text produces exactly one
    /// chunk — the whole text — and lands in the identical single chunk-0 row
    /// the pre-chunking pipeline wrote (single-chunk equivalence, ≤ 2e-7).
    /// The write is the atomic chunk-set replace ([`MemoryRepository::
    /// replace_embedding_chunks`]): ALL chunk vectors must succeed or nothing
    /// is written, so a re-embed never leaves a half-updated or
    /// stale-tailed chunk set (the previous vectors survive a failure —
    /// same failure shape the per-row upsert had).
    #[cfg(feature = "semantic")]
    pub fn index(
        &self,
        repo: &MemoryRepository,
        memory_type: &str,
        id: &str,
        project_id: &str,
        text: &str,
    ) {
        if let Some(e) = self.embedder() {
            let chunks = e.chunk_text(text);
            let refs: Vec<&str> = chunks.iter().map(String::as_str).collect();
            match e.embed(&refs) {
                // The all-or-nothing guard: embed's per-position failure
                // contract returns an EMPTY vector for a failed chunk —
                // writing a partial chunk set would silently drop coverage
                // (and writing an empty vector was the pre-v11 wart here).
                Ok(v) if v.len() == refs.len() && v.iter().all(|vec| !vec.is_empty()) => {
                    if let Err(err) = repo.replace_embedding_chunks(
                        id,
                        memory_type,
                        project_id,
                        &v,
                        e.model_id(),
                        e.dim(),
                    ) {
                        tracing::warn!("replace_embedding_chunks failed for {id}: {err}");
                    }
                    self.invalidate_vectors(Some(project_id));
                }
                Ok(_) => {
                    tracing::warn!(
                        "embed failed for {id}: a chunk encoded empty; previous vectors kept"
                    );
                }
                Err(err) => tracing::warn!("embed failed for {id}: {err}"),
            }
        }
    }

    /// Backfill embeddings for active memories. `project=None` = all projects.
    /// Default skips memories already embedded for the current model; `force`
    /// re-embeds all. `dry_run` counts without writing. Errors when the embedder
    /// is absent (semantic disabled or model load failed).
    ///
    /// Rows are COLLECTED first — the skip/`dry_run` semantics run at
    /// collection time with the same report counting the old per-row loop
    /// had — and embedded in blocks of [`REINDEX_BLOCK`]: `embed` stable-sorts
    /// each block's encodings by token length and forwards them in
    /// `EMBED_BATCH` batches, so every padded forward pads to a same-length
    /// neighborhood instead of the whole block's longest row (the slice-4
    /// reindex gain — the old 16-row batches sorted nothing and paid the S²
    /// pad waste). reindex is the one path that embeds thousands of texts in
    /// a row; the batch=1 forward was its structural bottleneck (v0.16.0
    /// baseline: 38-42 rows/s).
    ///
    /// Chunking (schema v11, slice 1): each memory's embedding text goes
    /// through `chunk_text` at COLLECTION time, and the pending set becomes
    /// chunk GROUPS — a within-cap memory is a 1-chunk group (identical to
    /// the pre-chunking row), a long memory contributes each chunk as an
    /// INDEPENDENT row into the block's flatten (chunk 独立成行进批), so the
    /// length bucketing and the batched forwards see chunks exactly like any
    /// other text. After the block's embed returns, each group's vectors are
    /// reassembled position-for-position (a group is never split across
    /// blocks — one oversized group may exceed the block size alone; embed
    /// batches internally) and written through [`MemoryRepository::
    /// replace_embedding_chunks`]: the atomic all-or-nothing chunk-set write
    /// that also clears stale chunk rows when the re-embed produced fewer
    /// chunks than before. Report counting stays per-MEMORY (a group is one
    /// `embedded`/`failed` row — `total` counts memories, not chunks);
    /// per-group failures (any chunk encoding empty, or an upsert error) are
    /// logged and counted as `failed`, never aborting the block, and the
    /// group's PREVIOUS chunk set survives (the write never happened).
    #[cfg(feature = "semantic")]
    pub fn reindex(
        &self,
        repo: &MemoryRepository,
        project: Option<&str>,
        force: bool,
        dry_run: bool,
    ) -> Result<ReindexReport> {
        let embedder = self.embedder().ok_or_else(|| {
            anyhow::anyhow!(
                "semantic search is not active: enable [semantic] in ~/.engram/config.toml \
                 and ensure the model is available"
            )
        })?;
        let model_id = embedder.model_id().to_string();
        let already = if force {
            HashSet::new()
        } else {
            repo.embedded_ids(project, &model_id)?
        };

        let mut report = ReindexReport {
            dry_run,
            ..Default::default()
        };
        // Collect (kind, id, project_id, chunk_texts) for every row that
        // would be embedded: already-embedded rows count as skipped, dry_run
        // counts them as would-embed WITHOUT collecting (no embed, no write).
        let mut pending: Vec<(&'static str, String, String, Vec<String>)> = Vec::new();
        for m in repo.list_active_episodic(project)? {
            report.total += 1;
            if !force && already.contains(&m.id) {
                report.skipped += 1;
            } else if dry_run {
                report.embedded += 1; // would embed
            } else {
                let chunks = embedder.chunk_text(&m.embedding_text());
                pending.push(("episodic", m.id, m.project_id, chunks));
            }
        }
        for m in repo.list_active_decision(project)? {
            report.total += 1;
            if !force && already.contains(&m.id) {
                report.skipped += 1;
            } else if dry_run {
                report.embedded += 1; // would embed
            } else {
                let chunks = embedder.chunk_text(&m.embedding_text());
                pending.push(("decision", m.id, m.project_id, chunks));
            }
        }
        for m in repo.list_active_failure(project)? {
            report.total += 1;
            if !force && already.contains(&m.id) {
                report.skipped += 1;
            } else if dry_run {
                report.embedded += 1; // would embed
            } else {
                let chunks = embedder.chunk_text(&m.embedding_text());
                pending.push(("failure", m.id, m.project_id, chunks));
            }
        }
        for m in repo.list_active_procedural(project)? {
            report.total += 1;
            if !force && already.contains(&m.id) {
                report.skipped += 1;
            } else if dry_run {
                report.embedded += 1; // would embed
            } else {
                let chunks = embedder.chunk_text(&m.embedding_text());
                pending.push(("procedural", m.id, m.project_id, chunks));
            }
        }
        // Blocks over the FLATTENED chunk texts: groups are never split
        // across blocks (a group larger than the block runs alone — embed
        // batches internally, so the only cost is bucketing scope).
        let mut bi = 0usize;
        while bi < pending.len() {
            let mut bj = bi;
            let mut texts: Vec<&str> = Vec::new();
            while bj < pending.len() {
                let group_len = pending[bj].3.len();
                if !texts.is_empty() && texts.len() + group_len > REINDEX_BLOCK {
                    break;
                }
                texts.extend(pending[bj].3.iter().map(String::as_str));
                bj += 1;
            }
            match embedder.embed(&texts) {
                Ok(vectors) if vectors.len() == texts.len() => {
                    let mut pos = 0usize;
                    for (kind, id, project_id, chunks) in &pending[bi..bj] {
                        let vecs = &vectors[pos..pos + chunks.len()];
                        pos += chunks.len();
                        if vecs.iter().any(|v| v.is_empty()) {
                            // Per-position embed failure (tokenize, or a
                            // forward that failed even as a single text):
                            // embed() never lets one text poison its batch.
                            // The whole GROUP stays unwritten — a partial
                            // chunk set would silently lose coverage.
                            tracing::warn!("reindex embed failed for {id} (a chunk encoded empty)");
                            report.failed += 1;
                            continue;
                        }
                        match repo.replace_embedding_chunks(
                            id,
                            kind,
                            project_id,
                            vecs,
                            embedder.model_id(),
                            embedder.dim(),
                        ) {
                            Ok(()) => report.embedded += 1,
                            Err(e) => {
                                tracing::warn!("reindex upsert failed for {id}: {e}");
                                report.failed += 1;
                            }
                        }
                    }
                }
                Ok(_) => {
                    // Malformed provider output (position count mismatch):
                    // nothing can be reassembled — count every group failed
                    // rather than writing a mispaired chunk set.
                    for (_, id, _, _) in &pending[bi..bj] {
                        tracing::warn!(
                            "reindex embed failed for {id}: provider returned a \
                             mismatched vector count"
                        );
                        report.failed += 1;
                    }
                }
                Err(e) => {
                    // Unreachable with the current embed() contract (per-text
                    // failures come back as empty vectors), but the report
                    // must stay exact if a swapped-in provider errors
                    // wholesale: every group of the block counts as failed.
                    for (_, id, _, _) in &pending[bi..bj] {
                        tracing::warn!("reindex embed failed for {id}: {e}");
                        report.failed += 1;
                    }
                }
            }
            bi = bj;
        }
        if !dry_run {
            self.invalidate_vectors(None);
        }
        tracing::info!(
            "reindex: total={} embedded={} skipped={} failed={} dry_run={}",
            report.total,
            report.embedded,
            report.skipped,
            report.failed,
            report.dry_run
        );
        Ok(report)
    }

    /// Semantic fusion: blend vector top-K with the BM25 candidates.
    /// Vector-only hits are materialized (through the archived-filtering,
    /// wildcard-aware `fetch_by_ids`) so they can surface even when BM25
    /// missed them entirely.
    ///
    /// Fusion semantics — two-arm RRF with two quality gates (round-7
    /// v0.9-A). A candidate's relevance becomes
    /// `fusion::rrf_two_arm(bm25_rank, cosine_rank)` — the reciprocal-rank
    /// fusion of the BM25 ranking and the vector ranking, each arm
    /// contributing only when the candidate actually ranked in it (absent
    /// arm = missing evidence, not last place — semantics is a vector-only
    /// candidate's ONLY signal). Single-arm rank-0 is worth exactly 0.7 for
    /// EITHER arm (symmetric), full dual evidence 1.0 (see `rrf_two_arm`).
    /// The gates decide WHO gets an arm at all:
    ///
    /// - **BM25-arm gate** (`fusion::bm25_arm_admits`): candidates whose
    ///   calibrated BM25 relevance is below the effective gate do NOT enter
    ///   the BM25 arm's rank sequence — OR-fallback noise must not claim
    ///   rank 0 over a perfect semantic match. The fused list is the union
    ///   of the two arms, so a sub-gate candidate the cosine arm does not
    ///   rank either is dropped from the results entirely — the measured
    ///   CJK-mixed-query full-empty cases in the eval golden set are exactly
    ///   this shape (see `fusion::BM25_ARM_MIN_RELEVANCE` for the measured
    ///   calibration behind the threshold). The effective gate is
    ///   language-aware since the CJK split (`fusion::effective_bm25_arm_gate`):
    ///   by default it is `BM25_ARM_MIN_RELEVANCE` for every query — the
    ///   measured 0.7 is English-calibrated and the Chinese mixed queries
    ///   drop below it (calibrated 0.43–0.61 measured on both tokenizers) —
    ///   and only a explicitly configured `SemanticConfig::cjk_bm25_arm_gate`
    ///   lowers it for CJK-heavy queries, un-empting those cases; the pure
    ///   BM25 path and unconfigured configs keep the old behavior bit-for-bit.
    /// - **Vector-arm gate** (`min_cosine`): `top_k_max_cosine` results below
    ///   the configured cosine floor are dropped ONCE here, which covers
    ///   both consumers — the vector ARM ranking (no rank for noise) and
    ///   the vector-only MATERIALIZATION below (noise is never fetched
    ///   back into the result set). Without a floor MiniLM's noise floor
    ///   made every query "match" ~top_k documents and a zero-hit query
    ///   return filler (round-7 P1-2). Since schema v11 the floor is
    ///   CHUNK-level: it applies to a memory's best-chunk cosine (see the
    ///   chunked-scoring note below the arm), not to one whole-text vector.
    /// - **Vector-arm kill switch** (`SemanticConfig::disable_cjk_vector_arm`,
    ///   opt-in): a near-pure-Chinese query (ratio >=
    ///   `fusion::CJK_VECTOR_ARM_DISABLE_RATIO`) skips the vector arm
    ///   ENTIRELY — the embed is bypassed, no cosine ranks are computed,
    ///   and nothing is materialized from the arm; the query ranks by the
    ///   BM25 arm alone, under the same BM25-arm gate as any other query
    ///   (the two knobs are orthogonal and compose). Default configs never
    ///   take this path; see `fusion::CJK_VECTOR_ARM_DISABLE_RATIO` for
    ///   the measured rationale.
    ///
    /// Rationale for rank-based fusion over the older
    /// `max(normalized_bm25, cosine)`: cosine's noise floor sits exactly
    /// where calibrated weak BM25 matches land, so max-injection let noise
    /// override lexical evidence. Ranks cannot override each other's scale;
    /// they only add. The reranker consumes the fused relevance with
    /// unchanged weights.
    ///
    /// Explicit filters (`memory_type`/`tags`/`before`) apply to vector-only
    /// candidates too — the vector path must not bypass them.
    ///
    /// Returns `bm25` unchanged when the embedder is absent or embedding fails.
    #[cfg(feature = "semantic")]
    #[allow(clippy::too_many_arguments)]
    pub fn fuse(
        &self,
        repo: &MemoryRepository,
        query: &str,
        project_id: &str,
        bm25: Vec<SearchResult>,
        top_k: usize,
        memory_type: Option<&str>,
        tags: &[String],
        before: Option<i64>,
    ) -> Result<Vec<SearchResult>> {
        use std::collections::HashMap;

        let Some(embedder) = self.embedder() else {
            return Ok(bm25);
        };

        // S3-A (opt-in, `SemanticConfig::disable_cjk_vector_arm`): a
        // near-pure-Chinese query (ratio >= `fusion::CJK_VECTOR_ARM_DISABLE_RATIO`)
        // skips the vector arm entirely — the measured Chinese cosine bands
        // make the arm pure noise for such queries (see the constant's doc
        // for the record). The decision happens BEFORE the embed: the query
        // vector would never be read, so the forward pass is bypassed too.
        // ORTHOGONALITY: the BM25-arm gate below is untouched — with
        // `cjk_bm25_arm_gate` also configured it still applies to this query
        // (BM25-only fusion, gated); mixed queries keep the arm.
        let cjk_vector_arm_skipped = crate::retrieval::fusion::cjk_vector_arm_disabled(
            query,
            self.lazy_config.disable_cjk_vector_arm,
        );

        let query_vec = if cjk_vector_arm_skipped {
            tracing::info!(
                "vector arm skipped for pure-Chinese query (semantic.disable_cjk_vector_arm): \
                 fusing on the BM25 arm only"
            );
            Vec::new()
        } else {
            match embedder.embed(&[query]) {
                Ok(mut v) if !v.is_empty() => v.remove(0),
                Ok(_) => return Ok(bm25),
                Err(err) => {
                    // Degradation must be observable, not a silent BM25-only path.
                    tracing::warn!("semantic query embed failed, BM25-only fallback: {err}");
                    return Ok(bm25);
                }
            }
        };

        let loaded = self.cached_vectors(repo, project_id, embedder.model_id())?;
        if loaded.is_empty() {
            // Likely a model_id change stranded all vectors: tell the user
            // how to recover instead of silently degrading to BM25.
            tracing::warn!(
                "semantic active but project {project_id:?} has no embeddings for model {}; \
                 run `engram reindex` to (re)build them",
                embedder.model_id()
            );
            return Ok(bm25);
        }
        let type_of: HashMap<String, String> = loaded
            .iter()
            .map(|(id, ty, _)| (id.clone(), ty.clone()))
            .collect();
        // Borrow the vectors instead of cloning every one (the old path
        // duplicated the whole project's blobs per query). `cosine_ranked`
        // keeps the descending order — the vector ARM ranking, after the
        // min_cosine floor: everything below it is dropped so the arm
        // ranking AND the vector-only materialization below both see
        // only candidates the embedder actually vouches for.
        //
        // CHUNKED SCORING (schema v11): `loaded` holds one row per CHUNK of
        // long memories, so the arm ranks by each memory's BEST chunk
        // cosine (`top_k_max_cosine`) — a memory matches if any of its
        // chunks matches. SEMANTIC CHANGE, documented: `min_cosine` moved
        // from MEMORY level to CHUNK level — the floor now filters a
        // memory's best-chunk score (any-chunk clears it → the memory
        // enters the arm) instead of one whole-text vector's score. For
        // every pre-chunking store (and every within-cap memory, the
        // overwhelming majority) there is exactly one chunk-0 row and the
        // score is bit-identical to the old whole-text cosine; the semantic
        // only WIDENS for texts that previously lost their tail to
        // truncation. The QUERY itself is one vector (queries are short; a
        // >cap query degrades to its prefix exactly as it always did) —
        // max-cosine runs query × every chunk of every memory.
        let min_cosine = self.lazy_config.min_cosine;
        let cosine_ranked = if cjk_vector_arm_skipped {
            // The skipped arm contributes no ranks and nothing to
            // materialize; everything below (the BM25-arm gate, the union
            // of the arms, the RRF rescoring) runs unchanged on an empty
            // vector list — the same shape the all-orthogonal golden tests
            // already pin.
            Vec::new()
        } else {
            let mut ranked = crate::retrieval::vector::top_k_max_cosine(
                &query_vec,
                loaded.iter().map(|(id, _, v)| (id.as_str(), v.as_slice())),
                top_k,
            );
            ranked.retain(|(_, score)| *score >= min_cosine);
            ranked
        };

        // BM25 arm gate: sub-threshold candidates stay in the result set
        // (they can still rank via the cosine arm) but never claim a BM25
        // rank — see `fusion::BM25_ARM_MIN_RELEVANCE` for the measured
        // calibration behind the threshold. The effective gate is
        // language-aware: unchanged (0.7) everywhere unless
        // `semantic.cjk_bm25_arm_gate` is configured, in which case CJK-heavy
        // queries (ratio >= `fusion::CJK_GATE_TRIGGER_RATIO`) use it — the
        // measured 0.7 is English-calibrated and drops every candidate for
        // the Chinese mixed queries.
        let bm25_gate = crate::retrieval::fusion::effective_bm25_arm_gate(
            query,
            self.lazy_config.cjk_bm25_arm_gate,
        );
        let bm25_ids: Vec<String> = bm25
            .iter()
            .filter(|r| {
                crate::retrieval::fusion::bm25_arm_admits_with(r.relevance_score, bm25_gate)
            })
            .map(|r| r.id.clone())
            .collect();
        let mut by_id: HashMap<String, SearchResult> =
            bm25.into_iter().map(|r| (r.id.clone(), r)).collect();

        // Materialize vector-only candidates that survive the caller's
        // explicit filters, exactly like the BM25 side did. `cosine_ranked`
        // is already floor-filtered, so noise below `min_cosine` is never
        // materialized (the second half of the vector-arm gate).
        let missing: Vec<(String, String)> = cosine_ranked
            .iter()
            .map(|(id, _)| id)
            .filter(|id| !by_id.contains_key(*id))
            .filter_map(|id| type_of.get(id).map(|ty| (ty.clone(), id.clone())))
            .collect();
        for sr in crate::retrieval::bm25::BM25Retriever::fetch_by_ids(repo, &missing, project_id)? {
            let type_ok = memory_type.is_none_or(|mt| sr.memory_type == mt);
            let tags_ok = tags.is_empty() || sr.tags.iter().any(|t| tags.contains(t));
            let before_ok = before.is_none_or(|b| sr.created_at < b);
            if type_ok && tags_ok && before_ok {
                by_id.entry(sr.id.clone()).or_insert(sr);
            }
        }

        // RRF relevance: the BM25 arm ranks by the gated caller's input
        // order (BM25-sorted — filters retain order), the vector arm by
        // cosine order. Candidates absent from an arm keep the other arm
        // alone; absent from BOTH they never enter `fused` below (the union
        // of the two arms) and are dropped here — the 0.0 relevance this
        // loop assigns them is never seen by the reranker.
        let bm25_rank_of: HashMap<&str, usize> = bm25_ids
            .iter()
            .enumerate()
            .map(|(rank, id)| (id.as_str(), rank))
            .collect();
        let cosine_rank_of: HashMap<&str, usize> = cosine_ranked
            .iter()
            .map(|(id, _)| id.as_str())
            .enumerate()
            .map(|(rank, id)| (id, rank))
            .collect();
        for (id, r) in by_id.iter_mut() {
            r.relevance_score = crate::retrieval::fusion::rrf_two_arm(
                bm25_rank_of.get(id.as_str()).copied(),
                cosine_rank_of.get(id.as_str()).copied(),
            );
        }

        // Deterministic merged order by the same RRF (tie-break only — the
        // caller re-sorts). vec_ids in COSINE order, not HashMap order: the
        // arm's ranks must be real ranks, and HashMap iteration order would
        // leak random per-process tie-breaks into the caller's stable sort.
        let vec_ids: Vec<String> = cosine_ranked.into_iter().map(|(id, _)| id).collect();
        let fused = crate::retrieval::fusion::rrf_fuse(
            &[bm25_ids, vec_ids],
            crate::retrieval::fusion::RRF_K,
        );
        Ok(fused
            .into_iter()
            .filter_map(|id| by_id.remove(&id))
            .collect())
    }

    #[cfg(feature = "semantic")]
    pub fn is_active(&self) -> bool {
        self.embedder().is_some()
    }
}

#[cfg(all(test, feature = "semantic"))]
mod tests {
    use super::*;
    use crate::models::EpisodicMemory;
    use crate::storage::MemoryRepository;

    /// Deterministic stub: 4-dim vector from a cheap character hash. Similar
    /// texts produce similar vectors (same prefix), different texts don't.
    struct StubEmbedder;
    impl crate::retrieval::embedding::EmbeddingProvider for StubEmbedder {
        fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
            Ok(texts
                .iter()
                .map(|t| {
                    let mut v = vec![0.0f32; 4];
                    for (i, b) in t.bytes().take(16).enumerate() {
                        v[i % 4] += b as f32;
                    }
                    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    if norm > 0.0 {
                        v.iter().map(|x| x / norm).collect()
                    } else {
                        v
                    }
                })
                .collect())
        }
        fn dim(&self) -> usize {
            4
        }
        fn model_id(&self) -> &str {
            "stub-model"
        }
    }

    fn mem(id: &str, summary: &str) -> EpisodicMemory {
        EpisodicMemory {
            id: id.into(),
            project_id: "p".into(),
            session_id: "s".into(),
            summary: summary.into(),
            content: summary.into(),
            files_touched: vec![],
            related_commits: vec![],
            importance: 0.5,
            tags: vec![],
            created_at: 1,
            updated_at: 1,
        }
    }

    #[test]
    fn fuse_materializes_vector_hits_with_rrf_relevance() {
        let repo = MemoryRepository::new_in_memory().unwrap();
        repo.initialize_schema().unwrap();
        let target = mem("v1", "rust language features");
        repo.create_episodic(&target).unwrap();
        let other = mem("v2", "completely unrelated words");
        repo.create_episodic(&other).unwrap();

        let svc = EmbeddingService::with_embedder(Box::new(StubEmbedder));
        svc.index(&repo, "episodic", "v1", "p", "rust language features");
        svc.index(&repo, "episodic", "v2", "p", "completely unrelated words");

        // BM25 side finds only the textually matching v2.
        let bm25 = crate::retrieval::bm25::BM25Retriever::search_by_type(
            &repo,
            "unrelated",
            "p",
            "episodic",
            10,
        )
        .unwrap();
        assert_eq!(bm25.len(), 1);
        assert_eq!(bm25[0].id, "v2");

        // Query embedding equals v1's embedding (same text) → v1 must be
        // materialized as a vector-only hit. Under two-arm RRF a single-arm
        // candidate at rank 0 scores exactly 0.7 (the single-arm ceiling,
        // symmetric across arms since v0.9-A), NOT the old max()'s cosine
        // ~1.0 nor the pre-v0.9-A 0.5.
        let fused = svc
            .fuse(
                &repo,
                "rust language features",
                "p",
                bm25,
                5,
                None,
                &[],
                None,
            )
            .unwrap();
        assert_eq!(fused.len(), 2, "vector-only hit must be materialized");
        let v1 = fused.iter().find(|r| r.id == "v1").unwrap();
        assert!(
            (v1.relevance_score - 0.7).abs() < 1e-4,
            "single-arm rank-0 candidate must score the 0.7 ceiling, got {}",
            v1.relevance_score
        );
        // v2 is BM25 rank 0 AND present in the vector list (rank 1 of 2):
        // dual evidence must outrank the vector-only perfect match.
        let v2 = fused.iter().find(|r| r.id == "v2").unwrap();
        let expected_v2 = crate::retrieval::fusion::rrf_two_arm(Some(0), Some(1));
        assert!(
            (v2.relevance_score - expected_v2).abs() < 1e-4,
            "dual-evidence candidate must score rrf(bm25=0, cosine=1) = {expected_v2}, got {}",
            v2.relevance_score
        );
        assert!(v2.relevance_score > v1.relevance_score);
    }

    /// Round-7 P1-2 regression: with `min_cosine` (default 0.25), a vector
    /// arm whose every candidate sits below the floor is EMPTY — nothing is
    /// ranked and nothing vector-only is materialized, so a query with no
    /// real semantic match returns NOTHING instead of filler. A zero-vector
    /// stub stands in for "every cosine below the floor" (`cosine()` is 0.0
    /// on zero-norm input); without the gate this query returned the
    /// document as a rank-0 vector hit.
    #[test]
    fn vector_arm_below_min_cosine_is_empty_not_filler() {
        struct ZeroEmbedder;
        impl crate::retrieval::embedding::EmbeddingProvider for ZeroEmbedder {
            fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
                Ok(texts.iter().map(|_| vec![0.0f32; 4]).collect())
            }
            fn dim(&self) -> usize {
                4
            }
            fn model_id(&self) -> &str {
                "zero-model"
            }
        }
        let repo = MemoryRepository::new_in_memory().unwrap();
        repo.initialize_schema().unwrap();
        repo.create_episodic(&mem("v1", "alpha")).unwrap();

        let svc = EmbeddingService::with_embedder(Box::new(ZeroEmbedder));
        svc.index(&repo, "episodic", "v1", "p", "alpha");
        let fused = svc
            .fuse(&repo, "unrelated garbage", "p", vec![], 5, None, &[], None)
            .unwrap();
        assert!(
            fused.is_empty(),
            "below-floor vector arm must not materialize filler, got {:?}",
            fused.iter().map(|r| r.id.clone()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn fuse_balances_arms_instead_of_letting_cosine_override_bm25() {
        // End-to-end (stub embedder, no model download) version of the
        // fusion.rs shootout: a candidate with BOTH a BM25 rank and a
        // (weaker) cosine rank must outrank a candidate whose only evidence
        // is the top cosine slot — the exact ordering max-injection got
        // wrong when the cosine leader was a noise-floor neighbor.
        let repo = MemoryRepository::new_in_memory().unwrap();
        repo.initialize_schema().unwrap();
        // "textual": the true lexical match (BM25 rank 0). "neighbor":
        // query-identical text → cosine 1.0, but no BM25 hit for the query.
        repo.create_episodic(&mem("textual", "textual evidence match"))
            .unwrap();
        repo.create_episodic(&mem("neighbor", "query twin words here"))
            .unwrap();

        let svc = EmbeddingService::with_embedder(Box::new(StubEmbedder));
        svc.index(&repo, "episodic", "textual", "p", "textual evidence match");
        svc.index(&repo, "episodic", "neighbor", "p", "query twin words here");

        let bm25 = crate::retrieval::bm25::BM25Retriever::search_by_type(
            &repo, "textual", "p", "episodic", 10,
        )
        .unwrap();
        assert_eq!(bm25[0].id, "textual");

        // Query embeds to the neighbor's exact vector (cosine 1.0 → vector
        // rank 0) while "textual" keeps only its BM25 arm plus a weak cosine.
        let fused = svc
            .fuse(
                &repo,
                "query twin words here",
                "p",
                bm25,
                5,
                None,
                &[],
                None,
            )
            .unwrap();
        let textual = fused.iter().find(|r| r.id == "textual").unwrap();
        let neighbor = fused.iter().find(|r| r.id == "neighbor").unwrap();
        // Measured arm ranks: textual = (bm25 0, cosine 1); neighbor =
        // (bm25 absent, cosine 0). Dual evidence must win.
        assert!(
            textual.relevance_score > neighbor.relevance_score,
            "RRF must rank the dual-evidence match ({}) above the cosine-only twin ({})",
            textual.relevance_score,
            neighbor.relevance_score
        );
    }

    #[test]
    fn fuse_respects_explicit_memory_type_filter() {
        // A vector hit of the WRONG type must not bypass an explicit
        // memory_type filter (the 2026-09 review's filter-penetration bug).
        let repo = MemoryRepository::new_in_memory().unwrap();
        repo.initialize_schema().unwrap();
        let target = mem("v1", "rust language features");
        repo.create_episodic(&target).unwrap();

        let svc = EmbeddingService::with_embedder(Box::new(StubEmbedder));
        svc.index(&repo, "episodic", "v1", "p", "rust language features");

        let fused = svc
            .fuse(
                &repo,
                "rust language features",
                "p",
                vec![],
                5,
                Some("failure"), // user asked for failures only
                &[],
                None,
            )
            .unwrap();
        assert!(
            fused.is_empty(),
            "episodic vector hit must not leak through memory_type=failure"
        );
    }

    #[test]
    fn vector_cache_invalidates_on_index() {
        // Writing a new embedding must evict the project's cached vectors —
        // otherwise a stale cache would serve the pre-write set forever.
        let repo = MemoryRepository::new_in_memory().unwrap();
        repo.initialize_schema().unwrap();
        repo.create_episodic(&mem("v1", "alpha")).unwrap();
        repo.create_episodic(&mem("v2", "beta")).unwrap();

        let svc = EmbeddingService::with_embedder(Box::new(StubEmbedder));
        svc.index(&repo, "episodic", "v1", "p", "alpha");
        // Prime the cache with an empty vector set.
        let _ = svc
            .fuse(&repo, "alpha", "p", vec![], 5, None, &[], None)
            .unwrap();
        svc.index(&repo, "episodic", "v2", "p", "beta");
        let fused = svc
            .fuse(&repo, "beta", "p", vec![], 5, None, &[], None)
            .unwrap();
        assert!(
            fused.iter().any(|r| r.id == "v2"),
            "cache must reflect the newly indexed vector"
        );
    }

    #[test]
    fn vector_cache_reloads_when_another_process_writes() {
        // Cross-process invalidation: a DIFFERENT repository handle (standing
        // in for the CLI process) commits an embedding after this service
        // cached its vector set. No in-process invalidation fires, but
        // `PRAGMA data_version` moves — the next search must reload instead of
        // serving the stale set forever.
        let tmp = tempfile::TempDir::new().unwrap();
        let db = tmp.path().join("vectors.db");
        let repo = MemoryRepository::new(&db).unwrap();
        repo.initialize_schema().unwrap();
        repo.create_episodic(&mem("v1", "alpha words")).unwrap();
        repo.create_episodic(&mem("v2", "beta words")).unwrap();

        let svc = EmbeddingService::with_embedder(Box::new(StubEmbedder));
        svc.index(&repo, "episodic", "v1", "p", "alpha words");
        // Prime the cache: only v1 is embedded at this point.
        let first = svc
            .fuse(&repo, "beta", "p", vec![], 5, None, &[], None)
            .unwrap();
        assert!(
            !first.iter().any(|r| r.id == "v2"),
            "precondition: v2 has no vector yet"
        );

        // "Another process" writes v2's embedding through its own connection.
        let repo2 = MemoryRepository::new(&db).unwrap();
        repo2
            .upsert_embedding(
                "v2",
                "episodic",
                "p",
                &[0.1, 0.2, 0.3, 0.4],
                "stub-model",
                4,
            )
            .unwrap();

        let fused = svc
            .fuse(&repo, "beta", "p", vec![], 5, None, &[], None)
            .unwrap();
        assert!(
            fused.iter().any(|r| r.id == "v2"),
            "data_version bump from the other process must trigger a reload"
        );
    }
}
