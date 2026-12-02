//! Reciprocal Rank Fusion (RRF) of multiple ranked id lists.
//!
//! Library-agnostic: fuses ranked id lists (e.g. BM25 ranks + vector ranks)
//! into one ranking by `score(id) = Σ 1/(k + rank)`, robust to score-scale
//! differences across sources. See
//! `docs/superpowers/plans/2026-06-22-semantic-search-spike.md` Task 2.

use std::collections::HashMap;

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
/// end by the semantic golden tests in eval.rs). A future per-language /
/// per-model gate policy must re-decide whether such candidates should be
/// retained.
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
pub const BM25_ARM_MIN_RELEVANCE: f32 = 0.7;

/// Whether a candidate's calibrated BM25 relevance earns it a rank in the
/// fusion's BM25 arm (see [`BM25_ARM_MIN_RELEVANCE`] for the measured
/// rationale). Pure gating policy, split out so the round-7 regression test
/// can pin the noise/genuine boundary without an embedder.
pub fn bm25_arm_admits(calibrated_relevance: f32) -> bool {
    calibrated_relevance >= BM25_ARM_MIN_RELEVANCE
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
/// cosine has a heavy noise floor (MiniLM scores unrelated pairs 0.25-0.45,
/// right where calibrated BM25 scores for weak-but-real matches land), so
/// max-injection let pure noise override real lexical evidence. Ranks are
/// scale-blind by construction — a noise-floor cosine can at best earn its
/// own arm's rank, never overwrite the other arm's.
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
}
