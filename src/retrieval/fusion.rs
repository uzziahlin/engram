//! Reciprocal Rank Fusion (RRF) of multiple ranked id lists.
//!
//! Library-agnostic: fuses ranked id lists (e.g. BM25 ranks + vector ranks)
//! into one ranking by `score(id) = Σ 1/(k + rank)`, robust to score-scale
//! differences across sources. See
//! `docs/superpowers/plans/2026-06-22-semantic-search-spike.md` Task 2.

use std::collections::HashMap;

use crate::storage::repository::is_cjk_character;

/// Reciprocal-rank damping constant, shared by [`rrf_fuse`] and
/// [`rrf_two_arm`]. 60 is the canonical value from the RRF literature: large
/// enough that rank differences within the top ~10 stay gentle, small enough
/// that rank 1 vs rank 100 still matters.
pub const RRF_K: f32 = 60.0;

/// Relevance a candidate ranked ONLY in one arm can reach, at that arm's
/// rank 0. Round-7 (v0.9-A) moved this from 0.5 to 0.7: at 0.5, a BM25-only
/// rank-0 hit — including OR-fallback noise — EXACTLY tied a cosine-only
/// rank-0 perfect semantic match (and any dual-armed noise beat it), so the
/// paraphrase-shaped queries semantic search exists for were structurally
/// suppressed. 0.7 rebalances: one perfect single signal is now worth 70% of
/// full dual evidence instead of exactly half, while dual evidence keeps its
/// strict priority (every dual lands in `(0.7, 1.0]`).
pub const SINGLE_ARM_CEILING: f32 = 0.7;

/// Minimum calibrated BM25 relevance (`SearchResult::relevance_score` — the
/// per-query `raw/query_best` normalization times the query-term coverage
/// factor) a candidate needs to enter the BM25 arm's rank sequence during
/// semantic fusion. Below it the candidate stops claiming BM25 arm ranks —
/// weak lexical evidence must not outrank a perfect semantic match — and
/// when the cosine arm does not rank it either, it is DROPPED from the fused
/// list entirely: fusion returns the union of the two arms, so a sub-gate
/// candidate without a cosine rank never reaches the reranker (pinned end to
/// end by the semantic golden tests in eval.rs). CJK-heavy queries can
/// override this via `SemanticConfig::cjk_bm25_arm_gate` — see
/// [`effective_bm25_arm_gate`].
///
/// Measured calibration (2026-11, eval corpus 28 rows + scale corpus 1120
/// rows), which is why this is 0.7 and not the 0.4 first sketched for it:
/// - true full-coverage matches (the AND path): 0.78–1.0;
/// - weak but REAL partial matches (2-of-4 content tokens): 0.44–0.675;
/// - OR-fallback noise — one rare-token fluke at normalized 1.0 — lands at
///   `0.35 + 0.65/n_tokens`: 0.675 for 1-of-2, 0.567 for 1-of-3, down
///   through 0.39–0.45 tails on the scale corpus. The round-7 review
///   measured the same band as 0.51–0.68.
///
/// A 0.4 gate would have kept essentially the whole noise band (including
/// the 0.55-fluke case round-7 pinned as a regression), and the fluke band
/// overlaps the weak-partial band outright — the coverage factor cannot
/// tell a rare-token fluke from a genuine 2-of-4 match (both normalize to
/// ~0.675). 0.7 sits in the only measured gap (0.68, 0.78): everything at
/// or below the noise band loses its arm; every measured full-coverage true
/// match keeps it. Cost, accepted and stated: real partial matches with
/// calibrated relevance in [0.44, 0.675] also lose the arm on the semantic
/// path — they surface through the cosine arm instead (a partial lexical
/// overlap usually implies one); when it does not, they drop out of the
/// fused list outright (the measured CJK-mixed-query full-empty golden cases
/// are exactly this shape). The pure-BM25 path
/// never gates: without an embedder there is no fusion and no suppression.
///
/// Why 0.7 is ENGLISH-calibrated and what CJK queries actually measure
/// (layer-2 pilot, 2026-12, tokenizer-only pipeline — see the
/// `cjk_unk_rate_multilingual_zero` measurement test in eval.rs): on the
/// pre-P2 MiniLM default the vocabulary held just 265 single-character CJK
/// tokens of 30522 (0.87%, mostly Japanese kanji leaked from the bert
/// training corpus), so golden-set Chinese text landed at 75.8–87.5% [UNK]
/// through the real tokenizer and every [UNK] shared one vector —
/// mean-pooling made the Chinese cosine arm a high-similarity noise source
/// the 0.25 min_cosine floor could not filter. (The P2 switch to
/// paraphrase-multilingual-MiniLM-L12-v2 eliminated that root cause — 0%
/// [UNK] on the same texts — and its re-measured cosine bands are the input
/// for the pending vector-arm re-decision on
/// [`CJK_VECTOR_ARM_DISABLE_RATIO`]; the BM25-side numbers below are
/// model-independent and unaffected.) Two first-principles corrections
/// recorded with that measurement: jieba pre-segmentation has ZERO effect
/// on the embedder's tokens (jieba only shapes the BM25/FTS side), and the
/// tokenizer's built-in truncation of 128 is overridden to 512 on the embed
/// path (embedding.rs `from_local`). On the BM25 side the same golden
/// queries measure calibrated relevance 0.43–0.61 across BOTH tokenizers
/// (per-char and jieba: `release 发布流程` 0.48/0.5667, `code review 代码评审
/// checklist` 0.5357/0.61) — the unmatched CJK tokens depress the coverage
/// factor — so under this 0.7 gate every candidate is dropped and the
/// queries return EMPTY (pinned by
/// `semantic_cjk_heavy_query_degenerates_empty_current_state`). The
/// language-aware override [`effective_bm25_arm_gate`] exists for exactly
/// that shape; its value is deliberately configurable (default
/// None = this constant everywhere).
///
/// The Chinese BM25 relevance band IS now measured (layer-2 anchor 2,
/// 2026-12, the 28-row golden corpus under BOTH tokenizers — pinned in
/// eval.rs `cjk_bm25_arm_gate_config_rescues_cjk_mixed_queries`; the
/// per-char/jieba values below are exact calibrated-relevance observations
/// from that corpus):
/// - true targets: 0.4800 / 0.5357 per-char and 0.5667 / 0.6100 jieba on
///   the mixed golden queries, plus 0.5125 jieba / 0.7400 per-char on the
///   pure-Chinese backup query — a rescuable band of [0.48, 0.61]
///   (mixed) + 0.5125 (pure-CJK jieba) / 0.74 (pure-CJK per-char), which
///   almost exactly overlaps the English weak-partial band above;
/// - the ONE false positive in that rescuable band: 0.4269, a per-char
///   single-character high-IDF fluke (the `程` of `release 发布流程`
///   OR-matching f-cjk-lock's `进程`) — it does not exist under jieba,
///   whose word-level segmentation naturally filters it;
/// - all 7 sub-0.4 observations are secondary rows, NOT a single true
///   target among them.
///
/// The only measured gap separating the fluke from every true target is
/// [0.4269, 0.4800), so the recommended `cjk_bm25_arm_gate` calibration is
/// **0.45** (upper-middle of that gap, the same calibration logic as this
/// constant's 0.7): it blocks the observed per-char fluke AND rescues every
/// measured true target, tightest margin 0.03 (0.4800). Honest caveat: the
/// calibration corpus is small (28 rows, 11 observed candidates) —
/// re-measure on CJK-heavy corpora before tightening further. English
/// queries never see this value: [`CJK_GATE_TRIGGER_RATIO`] keeps them on
/// this constant.
pub const BM25_ARM_MIN_RELEVANCE: f32 = 0.7;

/// Fraction of CJK characters (in the [`is_cjk_character`] sense, i.e.
/// ideographs, kana, hangul AND CJK punctuation) a query must reach before
/// [`effective_bm25_arm_gate`] applies the configured CJK override. Simple
/// proportional detection on purpose: no heavyweight language classifier
/// until the layer-2 measurements say one is needed. 0.1 is the measured
/// floor for the golden mixed queries (`release 发布流程` ≈ 0.33, `code
/// review 代码评审 checklist` ≈ 0.15) while keeping a stray CJK character
/// in an otherwise-English query (ratio < 0.1) on the English gate. Purely
/// English queries never reach it — their observed degenerate cases (e.g.
/// `incident response steps`, calibrated 0.5667 < 0.7 with zero CJK
/// characters) are the query_best/coverage compound mechanism, a different
/// defect the language gate deliberately does not touch.
pub const CJK_GATE_TRIGGER_RATIO: f32 = 0.1;

/// Fraction of CJK characters a query must reach before the OPT-IN vector-arm
/// kill switch (`SemanticConfig::disable_cjk_vector_arm`) skips the vector
/// arm for that query, fusing on the BM25 arm only. The mirror image of
/// [`CJK_GATE_TRIGGER_RATIO`] on the other arm — with the OPPOSITE direction,
/// which is why the two constants cannot be shared: that one is a LOW floor
/// ("any CJK-heavy query may need the BM25-arm rescue"), this one is a HIGH
/// purity bar ("only a virtually pure-Chinese query loses the vector arm").
///
/// Measured basis (layer-2, 2026-12, through the corrected embed pipeline —
/// the pinned numbers live in the `corrected_pipeline_chinese_measure_bands`
/// anchor test, the full record in `retrieval::embedding`). The indictment
/// below was measured on the PRE-P2 MiniLM default, where the Chinese
/// cosine arm was pure [UNK]-noise; it is kept as the record of WHY the
/// knob exists:
/// - all 17 measured Chinese unrelated pairs (doc-doc, doc-query,
///   query-query) scored 0.4536-0.6874: the 0.25 `min_cosine` floor could
///   not filter a single one of them;
/// - the Chinese "paraphrase" band [0.5369, 0.9052] overlapped that band
///   outright, and the score was strictly monotone in SURVIVING-CHARACTER
///   overlap (three shared characters 0.9052 > one 0.7232 > zero 0.5369) —
///   the arm measured shared high-frequency characters, not semantics, so
///   no per-pair threshold could separate unrelated from paraphrase (the
///   Chinese-specific-`min_cosine` alternative was rejected on this data);
/// - same-query ranking was INVERTED for verbatim queries: `数据库文件被锁死`
///   scored its true target 0.7232, BELOW a cross-topic Chinese document's
///   0.7427;
/// - cross-language pairs were near-orthogonal (same-topic EN×CN
///   -0.03–0.13, every one below the floor), so disabling the arm lost no
///   cross-language recall — there was none to lose.
///
/// P2 decision (2026-12, the recalibration slice): the default model
/// switched to paraphrase-multilingual-MiniLM-L12-v2, which restores a real
/// Chinese signal band — query-level unrelated 5/6 below the floor
/// (-0.0587-0.2397), paraphrase 0.7242-0.7667, the verbatim inversion
/// FIXED (0.7467 > 0.4347), cross-language pairs strongly non-orthogonal
/// (0.5479 / 0.4887); only the doc-level unrelated band (0.17-0.34) still
/// sits partially above the floor (all pinned by the anchor test). On that
/// evidence the default-value re-decision LANDED: the knob stays `None` =
/// default (bit-for-bit unchanged) — with the arm now carrying a real
/// signal, disabling it would LOSE paraphrase and cross-language recall
/// instead of filtering noise. Standing monitor: the real-model golden
/// rank baseline (`retrieval::eval::real_model_golden_rank_baseline`, 26
/// cases, all non-empty). Flip trigger: PURE-Chinese queries' fused top-k
/// measurably degrading against the BM25-only ranking on that baseline
/// re-opens this default; the measured repair shape is this knob +
/// `cjk_bm25_arm_gate` together (the one observed degradation so far is a
/// MIXED-query fusion effect — procedural-review rank 5 vs baseline 1 —
/// which this 0.9-ratio knob deliberately does not touch).
///
/// Why 0.9: the pure-Chinese golden queries measure ratio 1.0 and are
/// exactly the shape the measurement indicts, while the mixed golden
/// queries (0.33 / 0.15) MUST NOT trigger — their rank-0 correctness rides
/// on the arm (the mixed query's vector signal is carried by its single
/// surviving English token, against a measured fuse margin of only 0.0014),
/// and the golden mixed cases are pinned separately in eval.rs. 0.9 keeps
/// every measured non-pure shape on the arm with a wide margin and every
/// measured pure-Chinese query crosses it; the 0.5-0.9 band is unmeasured,
/// but also unoccupied by the corpus and common query shapes.
///
/// This constant gates NOTHING by itself: [`cjk_vector_arm_disabled`]
/// applies it only when the config knob is explicitly on, so the default
/// behavior is bit-for-bit unchanged.
pub const CJK_VECTOR_ARM_DISABLE_RATIO: f32 = 0.9;

/// Whether a candidate's calibrated BM25 relevance earns it a rank in the
/// fusion's BM25 arm (see [`BM25_ARM_MIN_RELEVANCE`] for the measured
/// rationale). Pure gating policy, split out so the round-7 regression test
/// can pin the noise/genuine boundary without an embedder.
pub fn bm25_arm_admits(calibrated_relevance: f32) -> bool {
    bm25_arm_admits_with(calibrated_relevance, BM25_ARM_MIN_RELEVANCE)
}

/// [`bm25_arm_admits`] against an explicit gate — the language-aware form.
/// The default gate and a configured CJK gate both funnel through here so
/// the `>=` boundary semantics cannot drift between the two paths.
pub fn bm25_arm_admits_with(calibrated_relevance: f32, gate: f32) -> bool {
    calibrated_relevance >= gate
}

/// Share of a text's characters that are CJK (see [`is_cjk_character`]).
/// Empty text is 0.0 by definition (no characters, no CJK dominance).
pub fn cjk_char_ratio(text: &str) -> f32 {
    let total = text.chars().count();
    if total == 0 {
        return 0.0;
    }
    let cjk = text.chars().filter(|c| is_cjk_character(*c)).count();
    cjk as f32 / total as f32
}

/// The BM25-arm gate actually in force for a query. Default (`None`
/// configured — and every query under it) is [`BM25_ARM_MIN_RELEVANCE`],
/// unchanged behavior; only when a CJK gate is explicitly configured AND
/// the query's CJK ratio reaches [`CJK_GATE_TRIGGER_RATIO`] does the
/// configured value apply. Zero behavior change out of the box, opt-in per
/// config; the starting value should stay conservative until the Chinese
/// BM25 relevance band (layer-2 anchor 2) is measured — see
/// [`BM25_ARM_MIN_RELEVANCE`] for the measurement record.
pub fn effective_bm25_arm_gate(query: &str, cjk_bm25_arm_gate: Option<f32>) -> f32 {
    match cjk_bm25_arm_gate {
        Some(gate) if cjk_char_ratio(query) >= CJK_GATE_TRIGGER_RATIO => gate,
        _ => BM25_ARM_MIN_RELEVANCE,
    }
}

/// Whether the vector arm is disabled for `query` under the S3-A knob
/// (`SemanticConfig::disable_cjk_vector_arm`; see
/// [`CJK_VECTOR_ARM_DISABLE_RATIO`] for the measured rationale). Policy
/// split out as a pure function so the knob/ratio contract is testable
/// without an embedder, mirroring [`effective_bm25_arm_gate`].
///
/// Orthogonality contract: this kills the COSINE arm only. The BM25-arm
/// gate ([`effective_bm25_arm_gate`]) is evaluated independently and still
/// applies to a disabled-arm query — a pure-Chinese query can lose its
/// vector arm while `cjk_bm25_arm_gate` simultaneously rescues its BM25
/// arm (the measured repair shape: BM25-only fusion, gated at 0.45).
pub fn cjk_vector_arm_disabled(query: &str, disable_cjk_vector_arm: Option<bool>) -> bool {
    disable_cjk_vector_arm == Some(true) && cjk_char_ratio(query) >= CJK_VECTOR_ARM_DISABLE_RATIO
}

/// Fuse multiple ranked lists of ids into one, by RRF: `score(id) = Σ 1/(k + rank)`.
/// `rank` is the 0-based position within each input list. Returns ids sorted by
/// fused score descending; equal scores break ties by id ascending so the
/// output is deterministic across runs (HashMap iteration order must not leak).
pub fn rrf_fuse(lists: &[Vec<String>], k: f32) -> Vec<String> {
    let mut scores: HashMap<String, f32> = HashMap::new();
    for list in lists {
        for (rank, id) in list.iter().enumerate() {
            *scores.entry(id.clone()).or_insert(0.0) += 1.0 / (k + rank as f32);
        }
    }
    let mut ids: Vec<(String, f32)> = scores.into_iter().collect();
    ids.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    ids.into_iter().map(|(id, _)| id).collect()
}

/// Two-arm RRF relevance for semantic fusion. Each arm contributes only when
/// the candidate actually ranked in that list — an ABSENT arm is missing
/// evidence, not a last-place rank: a vector-only candidate's semantics is
/// its only signal (and symmetrically for BM25-only candidates), so treating
/// absence as rank-∞ would bury exactly the candidates fusion exists to
/// surface.
///
/// Normalization (round-7 v0.9-A, replacing the flat `×RRF_K/2` that capped
/// every single-signal candidate at 0.5) is CLASS-WISE, because the two
/// fixed anchors — dual-arm full evidence = 1.0 and single-arm rank-0 = 0.7
/// ([`SINGLE_ARM_CEILING`]) — cannot both come from one linear scale of the
/// raw sum:
///
/// - both arms present: `0.7 + 0.3 × raw/(2/RRF_K)` — the raw reciprocal sum
///   relative to the dual-arm maximum, so `(0, 0)` → 1.0 and the within-dual
///   ordering is exactly the raw RRF ordering;
/// - one arm present: `0.7 × RRF_K/(RRF_K + rank)` — rank-0 is exactly the
///   0.7 ceiling for EITHER arm (BM25-only and cosine-only are symmetric),
///   decaying to 0 as the rank deepens;
/// - no arm: 0.0.
///
/// Consequences, all pinned by tests: any dual-armed candidate strictly
/// beats any single-armed one (`(0.7, 1.0]` vs `[0, 0.7]`), and each class
/// is order-preserving in its ranks. The deliberate tradeoff (same
/// class-priority the 0.5-ceiling design had, just rebalanced): a weak dual
/// can outrank a strong single — dual evidence is structurally preferred,
/// the 0.7 floor just keeps the crush proportionate (dual(0,1) is 1.42× a
/// perfect single now, where the old scale made it 1.98×).
///
/// Why ranks instead of the pre-RRF `max(normalized_bm25, cosine)`: embedding
/// cosine has a heavy noise floor (at design time unrelated pairs were
/// believed to score 0.25-0.45 — right where calibrated BM25 scores for
/// weak-but-real matches land — so max-injection let pure noise override
/// real lexical evidence). Ranks are scale-blind by construction — a
/// noise-floor cosine can at best earn its own arm's rank, never overwrite
/// the other arm's. (2026-12 re-measure on the corrected embed pipeline,
/// see `retrieval::embedding`: unrelated ≈ 0.08, paraphrase ≈ 0.37 — the
/// rank-blindness argument stands regardless of where the floor actually
/// sits.)
pub fn rrf_two_arm(bm25_rank: Option<usize>, cosine_rank: Option<usize>) -> f32 {
    let arm = |rank: usize| 1.0 / (RRF_K + rank as f32);
    match (bm25_rank, cosine_rank) {
        (Some(r1), Some(r2)) => {
            SINGLE_ARM_CEILING + (1.0 - SINGLE_ARM_CEILING) * (arm(r1) + arm(r2)) * RRF_K / 2.0
        }
        (Some(r), None) | (None, Some(r)) => SINGLE_ARM_CEILING * RRF_K / (RRF_K + r as f32),
        (None, None) => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuses_two_lists_by_reciprocal_rank() {
        let bm25 = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let vec_ = vec!["c".to_string(), "a".to_string(), "d".to_string()];
        let fused = rrf_fuse(&[bm25, vec_], 60.0);
        // 'a' appears high in both → should rank first; 'c' second; unique tails after.
        assert_eq!(fused[0], "a");
        assert!(fused.contains(&"d".to_string()));
    }

    #[test]
    fn empty_lists_yield_empty() {
        assert!(rrf_fuse(&[], 60.0).is_empty());
    }

    // ─── Two-arm RRF relevance (semantic fusion input) ──────────────
    // Injected-score unit tests: the whole point of extracting
    // `rrf_two_arm` as a pure function is that the fusion tradeoff is
    // testable WITHOUT downloading an embedding model.

    /// The shootout the old max-injection lost: a true lexical match with a
    /// weak calibrated BM25 score (0.35) plus a weak-but-present cosine
    /// (0.30, rank ~10 in the vector list) vs. an unrelated document riding
    /// MiniLM's cosine noise floor (0.42, vector rank 0, no BM25 hit).
    /// max() ranks the noise above the match; RRF ranks the match above the
    /// noise because the noise has no BM25 arm to add.
    #[test]
    fn rrf_ranks_true_match_above_cosine_noise_floor_where_max_did_not() {
        // Old semantics, computed inline for the side-by-side (old-vs-new)
        // claim: max(normalized_bm25, cosine.clamp(0,1)).
        let true_match = (0.35f32, 0.30f32); // (bm25, cosine)
        let noise = (0.0f32, 0.42f32); // no BM25 hit, cosine noise floor
        assert!(
            noise.1.max(noise.0) > true_match.1.max(true_match.0),
            "precondition: under max() the noise doc (0.42) outranks the match (0.35)"
        );
        // Semantics: strong BM25 + weak cosine vs absent BM25 + top cosine.
        // (The noise doc here would ALSO fail the BM25-arm gate in the real
        // fuse path — no BM25 hit means no arm at all — but the pure function
        // is asserted at its own level: dual evidence beats a perfect single.)
        let rrf_true = rrf_two_arm(Some(0), Some(10));
        let rrf_noise = rrf_two_arm(None, Some(0));
        assert!(
            rrf_true > rrf_noise,
            "RRF must rank the dual-evidence match ({rrf_true}) above the cosine-only noise doc ({rrf_noise})"
        );
    }

    /// Mirror image: a strong lexical match that the vector arm missed must
    /// still outrank weak BM25 matches — the BM25 arm alone carries it.
    #[test]
    fn rrf_ranks_strong_bm25_match_above_weaker_bm25_with_equal_cosine() {
        // Same cosine rank, different BM25 ranks → BM25 ordering preserved.
        assert!(rrf_two_arm(Some(0), Some(5)) > rrf_two_arm(Some(7), Some(5)));
        // Same BM25 rank, different cosine ranks → cosine ordering preserved.
        assert!(rrf_two_arm(Some(3), Some(0)) > rrf_two_arm(Some(3), Some(9)));
    }

    /// Single-signal candidates keep that signal's ordering: relevance is
    /// strictly decreasing in the present arm's rank, absent arm or not.
    #[test]
    fn rrf_preserves_order_within_a_single_arm() {
        let mut prev_bm25_only = rrf_two_arm(Some(0), None);
        for rank in 1..50 {
            let next = rrf_two_arm(Some(rank), None);
            assert!(
                next < prev_bm25_only,
                "BM25-only order broken at rank {rank}"
            );
            prev_bm25_only = next;
        }
        let mut prev_vec_only = rrf_two_arm(None, Some(0));
        for rank in 1..50 {
            let next = rrf_two_arm(None, Some(rank));
            assert!(
                next < prev_vec_only,
                "cosine-only order broken at rank {rank}"
            );
            prev_vec_only = next;
        }
    }

    /// The round-7 v0.9-A invariants, replacing the 0.5-ceiling ones: dual
    /// full evidence = 1.0; EITHER single arm at rank 0 = exactly 0.7
    /// (symmetric — the whole point of the v0.9-A fix); no arm = 0; every
    /// dual-armed candidate strictly beats every single-armed one, at ANY
    /// rank combination; the band structure is (0.7, 1.0] vs [0, 0.7].
    #[test]
    fn rrf_bounds_and_single_arm_ceiling() {
        assert!((rrf_two_arm(Some(0), Some(0)) - 1.0).abs() < 1e-6);
        // Single-arm symmetry: a BM25-only true match and a cosine-only
        // perfect match are worth EXACTLY the same — under the old 0.5
        // ceiling the BM25 side could only tie or (with any cosine rank on
        // the noise) win, which is what structurally suppressed paraphrases.
        assert!((rrf_two_arm(Some(0), None) - SINGLE_ARM_CEILING).abs() < 1e-6);
        assert!((rrf_two_arm(None, Some(0)) - SINGLE_ARM_CEILING).abs() < 1e-6);
        assert_eq!(rrf_two_arm(None, None), 0.0);
        assert!(rrf_two_arm(Some(0), Some(1)) < 1.0);
        // Dual evidence strictly beats either arm alone at ANY rank pair —
        // including deep-rank duals vs the strongest single.
        for r in [1usize, 5, 25, 60, 200] {
            assert!(
                rrf_two_arm(Some(0), Some(r)) > rrf_two_arm(Some(0), None),
                "dual (0,{r}) must beat single bm25 rank 0"
            );
            assert!(
                rrf_two_arm(Some(r), Some(0)) > rrf_two_arm(None, Some(0)),
                "dual ({r},0) must beat single cosine rank 0"
            );
        }
        // And the dual band's infimum stays above the single band's maximum.
        let weakest_dual = rrf_two_arm(Some(500), Some(500));
        assert!(
            weakest_dual > rrf_two_arm(Some(0), None),
            "weakest dual {weakest_dual} must still beat a perfect single"
        );
    }

    /// Round-7 P1-1 regression, at the fusion level: BM25 OR-fallback noise
    /// (calibrated relevance 0.55, arm rank 0) must NOT claim a BM25 arm, so
    /// a cosine-only rank-0 perfect semantic match wins — under the old code
    /// the noise kept rank 0 and either tied the 0.5-capped cosine match or
    /// (with any cosine rank of its own) beat it outright.
    #[test]
    fn round7_bm25_noise_below_gate_cannot_suppress_perfect_cosine_match() {
        let noise_relevance = 0.55f32;
        // Gate: the noise keeps its result-set slot but loses the arm.
        assert!(
            !bm25_arm_admits(noise_relevance),
            "relevance 0.55 (measured OR-fallback noise band 0.39-0.675) must not enter the arm"
        );
        let noise_bm25_arm = if bm25_arm_admits(noise_relevance) {
            Some(0usize)
        } else {
            None
        };
        // Noise: no BM25 arm, no cosine rank either (pure lexical fluke) →
        // fused relevance 0.0. In the real fuse path absent-from-BOTH means
        // the candidate never enters the fused list at all (dropped, not
        // carried by reranker priors — see EmbeddingService::fuse, which
        // fuses only the union of the two arms); this pure-function level
        // just pins the 0.0.
        let noise_fused = rrf_two_arm(noise_bm25_arm, None);
        // True paraphrase match: cosine rank 0, nothing lexical.
        let match_fused = rrf_two_arm(None, Some(0));
        assert!(
            match_fused > noise_fused,
            "cosine-only perfect match ({match_fused}) must beat gated BM25 noise ({noise_fused})"
        );
        // Under the PRE-v0.9-A code this same noise held arm rank 0 and
        // scored raw(1/RRF_K) × RRF_K/2 = 0.5 — exactly the old cosine-only
        // cap, so the noise TIED the perfect semantic match (and any cosine
        // rank on the noise pushed it strictly above). Pinned so the test
        // cannot rot into a tautology.
        let old_noise_single_arm_rank0 = (1.0 / RRF_K) * RRF_K / 2.0;
        assert!((old_noise_single_arm_rank0 - 0.5).abs() < 1e-6);
    }

    /// Gate boundary, pinned to the measured calibration: full-coverage true
    /// matches (measured ≥ 0.78) are admitted; the top of the measured
    /// noise/fluke band (0.675 = a 1-of-2-token fluke at normalized 1.0, and
    /// coincidentally also the best 2-of-4 partial) and everything below is
    /// not. The exact 0.7 boundary is admitted (>=, not >) — a candidate
    /// whose lexical evidence alone matches a perfect semantic match has
    /// earned the arm.
    #[test]
    fn bm25_arm_gate_boundary_matches_measured_bands() {
        assert!(bm25_arm_admits(1.0));
        assert!(
            bm25_arm_admits(0.78),
            "weakest measured full-coverage true match"
        );
        assert!(
            bm25_arm_admits(BM25_ARM_MIN_RELEVANCE),
            "boundary is inclusive"
        );
        assert!(!bm25_arm_admits(0.675), "top of the measured fluke band");
        assert!(!bm25_arm_admits(0.55), "the round-7 regression noise value");
        assert!(!bm25_arm_admits(0.39), "scale-corpus junk tail");
        assert!(!bm25_arm_admits(0.0));
    }

    // ─── Language-aware BM25-arm gate (CJK query splitting) ─────────────

    /// CJK ratio detection, pinned on the three shapes the golden set and
    /// the config knob actually see: pure Chinese (every char CJK), pure
    /// English (zero CJK), and the mixed golden queries (ratios measured in
    /// the constants' doc). Also pins the exact-ratio values the trigger
    /// threshold was sized against.
    #[test]
    fn cjk_char_ratio_detects_pure_mixed_and_english() {
        // Pure Chinese: every character is CJK.
        assert!((cjk_char_ratio("每天晚上自动备份数据") - 1.0).abs() < 1e-6);
        // Pure English: no CJK at all.
        assert!((cjk_char_ratio("incident response steps") - 0.0).abs() < 1e-6);
        assert_eq!(cjk_char_ratio(""), 0.0);
        // Mixed golden queries — the measured shapes between the extremes.
        let release = cjk_char_ratio("release 发布流程");
        assert!(
            (release - 4.0 / 12.0).abs() < 1e-6,
            "4 CJK chars of 12 total, got {release}"
        );
        let review = cjk_char_ratio("code review 代码评审 checklist");
        assert!(
            (review - 4.0 / 26.0).abs() < 1e-6,
            "4 CJK chars of 26 total, got {review}"
        );
    }

    /// The default is BYTE-FOR-BYTE the old behavior: with no configured
    /// CJK gate, every query — pure Chinese, mixed, English — uses
    /// [`BM25_ARM_MIN_RELEVANCE`], so `bm25_arm_admits` and
    /// `bm25_arm_admits_with(.., default)` agree everywhere.
    #[test]
    fn effective_gate_defaults_to_unchanged_for_every_language() {
        for query in [
            "每天晚上自动备份数据",
            "release 发布流程",
            "incident response steps",
            "",
        ] {
            assert_eq!(
                effective_bm25_arm_gate(query, None),
                BM25_ARM_MIN_RELEVANCE,
                "unconfigured gate must not split by language for {query:?}"
            );
        }
    }

    /// A configured CJK gate applies ONLY to queries whose CJK ratio
    /// reaches [`CJK_GATE_TRIGGER_RATIO`]: the mixed golden queries (the
    /// measured degenerate shapes) cross it, a stray CJK character in an
    /// English query does not, and a CJK gate never leaks onto pure-English
    /// queries. Also pins the equivalence `Some(BM25_ARM_MIN_RELEVANCE)` ≡
    /// `None` for CJK queries — the config knob can restate the default.
    #[test]
    fn configured_cjk_gate_applies_only_to_cjk_heavy_queries() {
        let query_mixed = "release 发布流程";
        let query_english = "incident response steps";
        let query_lean_cjk = "fix bug"; // zero CJK
                                        // Mixed query crosses the trigger ratio (4/12 ≈ 0.33 >= 0.1).
        assert_eq!(
            effective_bm25_arm_gate(query_mixed, Some(0.4)),
            0.4,
            "configured CJK gate must apply to the mixed golden query"
        );
        // Pure English and near-English queries keep the measured English
        // gate even with a CJK override configured.
        for q in [query_english, query_lean_cjk] {
            assert_eq!(
                effective_bm25_arm_gate(q, Some(0.4)),
                BM25_ARM_MIN_RELEVANCE,
                "CJK override must not leak onto {q:?}"
            );
        }
        // A stray CJK character in a long English query stays under the
        // trigger ratio (1 CJK char of 20 = 0.05 < 0.1).
        assert!(
            cjk_char_ratio("search the database 数据") < CJK_GATE_TRIGGER_RATIO,
            "stray-CJK shape must stay on the English gate"
        );
        // Restating the measured default through the knob is equivalent.
        assert_eq!(
            effective_bm25_arm_gate(query_mixed, Some(BM25_ARM_MIN_RELEVANCE)),
            effective_bm25_arm_gate(query_mixed, None)
        );
    }

    /// The `>=` boundary semantics are shared by both gate paths: a
    /// candidate exactly AT the gate is admitted, one just below is not —
    /// whichever gate is in force.
    #[test]
    fn bm25_arm_admits_with_shares_boundary_semantics() {
        assert!(bm25_arm_admits_with(0.48, 0.4), "at the gate (equality)");
        assert!(!bm25_arm_admits_with(0.3999, 0.4), "just below");
        assert!(bm25_arm_admits_with(0.5667, 0.7) == bm25_arm_admits(0.5667));
    }

    // ─── S3-A: opt-in vector-arm disable for pure-Chinese queries ────────

    /// The knob/ratio contract of [`cjk_vector_arm_disabled`]: the arm is
    /// only ever skipped when the config knob is EXPLICITLY on AND the
    /// query is near-pure Chinese (ratio ≥
    /// [`CJK_VECTOR_ARM_DISABLE_RATIO`]). Every default or explicitly-off
    /// config keeps the arm for every language; a configured knob must
    /// still keep the arm for the mixed golden queries (0.33 / 0.15 —
    /// their rank-0 correctness rides on it) and for English, and must
    /// trigger on the pure-Chinese golden queries (ratio 1.0 — the
    /// measured inversion shapes).
    #[test]
    fn cjk_vector_arm_disabled_matches_knob_and_ratio_contract() {
        // Unconfigured and explicitly-off configs: no query ever loses the
        // arm — zero behavior change out of the box.
        for knob in [None, Some(false)] {
            for query in [
                "数据库文件被锁死",
                "每天晚上自动备份数据",
                "release 发布流程",
                "incident response steps",
                "",
            ] {
                assert!(
                    !cjk_vector_arm_disabled(query, knob),
                    "knob {knob:?} must never disable the arm for {query:?}"
                );
            }
        }
        // Configured: the pure-Chinese golden queries (ratio 1.0) trigger.
        for query in ["数据库文件被锁死", "每天晚上自动备份数据"] {
            assert!(
                cjk_vector_arm_disabled(query, Some(true)),
                "the measured pure-Chinese inversion shape {query:?} must lose the arm"
            );
        }
        // ...while the mixed golden queries and English keep it. Their CJK
        // ratios are pinned exactly by
        // cjk_char_ratio_detects_pure_mixed_and_english above.
        for query in [
            "release 发布流程",
            "code review 代码评审 checklist",
            "incident response steps",
            "",
        ] {
            assert!(
                !cjk_vector_arm_disabled(query, Some(true)),
                "the configured knob must not touch {query:?} — mixed queries ride on the arm"
            );
        }
        // Some(false) is an explicit restatement of the default.
        assert_eq!(
            cjk_vector_arm_disabled("数据库文件被锁死", Some(false)),
            cjk_vector_arm_disabled("数据库文件被锁死", None)
        );
    }

    /// The 0.5-0.9 boundary band, first-sampled 2026-12 (layer-2 round 4,
    /// SECTION E: six probes × three configs × both tokenizers, all rank 1,
    /// no regression). Previously this band was declared "unmeasured,
    /// unoccupied" (see [`CJK_VECTOR_ARM_DISABLE_RATIO`]); these six probes
    /// are its first and only occupants, pinned here so the 0.9 trigger
    /// semantics cannot drift. Two shapes:
    /// - three mixed queries carrying one surviving English token
    ///   (lock/wal) — ratios 0.58-0.81, in the band's LOWER half;
    /// - three numeric-boundary queries (`…了30次` / `…了3次` /
    ///   `…超时5分钟`) — the most common "quasi-pure-Chinese" shape in real
    ///   queries, straddling the 0.9 line.
    #[test]
    fn cjk_boundary_band_probes_pinned() {
        // (probe query, exact cjk_char_ratio). Ratios hand-checked against
        // `is_cjk_character` (CJK ideographs only — ASCII digits, latin
        // letters and spaces are NOT CJK).
        let probes: [(&str, f32); 6] = [
            ("数据库文件锁死 lock", 7.0 / 12.0),                     // 0.5833
            ("数据库文件被锁死 写锁冲突 lock", 12.0 / 18.0),         // 0.6667
            ("多进程写入冲突数据库文件被锁死死锁 wal", 17.0 / 21.0), // 0.8095
            ("数据库文件被锁死了30次", 10.0 / 12.0),                 // 0.8333
            ("数据库文件被锁死了3次", 10.0 / 11.0),                  // 0.9091
            ("数据库文件被锁死超时5分钟", 12.0 / 13.0),              // 0.9231
        ];
        for (probe, expected) in probes {
            let ratio = cjk_char_ratio(probe);
            assert!(
                (ratio - expected).abs() < 1e-6,
                "{probe:?}: ratio {ratio}, expected {expected}"
            );
        }

        // Trigger boundary from BELOW (>= 0.9, knob on): the four sub-0.9
        // probes keep the vector arm — measured A2 == A0 bit-identical scores
        // (rank 1 at 0.8527/0.8540), the mixed probes' English token riding
        // the arm is untouched.
        for (probe, _) in probes.iter().take(4) {
            assert!(
                !cjk_vector_arm_disabled(probe, Some(true)),
                "knob-on must NOT strip the vector arm below the 0.9 line: {probe:?}"
            );
        }
        // Trigger boundary from ABOVE: the two numeric probes past 0.9 lose
        // the arm — measured rank 1 held (0.7040 BM25-only vs 0.8527 dual),
        // only the noise rows vanished.
        for (probe, _) in probes.iter().skip(4) {
            assert!(
                cjk_vector_arm_disabled(probe, Some(true)),
                "knob-on must strip the arm past the 0.9 line: {probe:?}"
            );
        }
        // Default configs keep the arm for every probe (zero behavior change
        // out of the box — the knob is opt-in).
        for knob in [None, Some(false)] {
            for (probe, _) in probes {
                assert!(
                    !cjk_vector_arm_disabled(probe, knob),
                    "knob {knob:?} must never disable the arm for {probe:?}"
                );
            }
        }
    }

    /// The exact >= boundary of the 0.9 trigger, constructed in isolation: a
    /// query whose CJK ratio is EXACTLY
    /// [`CJK_VECTOR_ARM_DISABLE_RATIO`] crosses it (9 CJK chars of 10 =
    /// 0.9), one asymptotically below does not — the trigger is inclusive on
    /// the disabled side, mirroring the BM25-arm gate's `>=` semantics.
    #[test]
    fn cjk_vector_arm_boundary_is_inclusive_at_0_9() {
        let at = "中文中文中中字字字a"; // 9 CJK of 10 chars = 0.9 exactly
        assert!((cjk_char_ratio(at) - 0.9).abs() < 1e-6);
        assert!(
            cjk_vector_arm_disabled(at, Some(true)),
            "ratio exactly 0.9 must trigger (>= semantics)"
        );
        let below = "中文中文中中字字字ab"; // 9 CJK of 11 chars ≈ 0.818
        assert!(cjk_char_ratio(below) < CJK_VECTOR_ARM_DISABLE_RATIO);
        assert!(
            !cjk_vector_arm_disabled(below, Some(true)),
            "ratio below 0.9 must keep the arm"
        );
    }
}
