//! Pure vector math for semantic retrieval (library-agnostic, always compiled).

use std::collections::HashMap;

/// Cosine similarity of two equal-length vectors. Returns 0.0 on length mismatch
/// or zero-norm input (degenerate, treated as "no similarity").
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// Return the top-`k` candidates by cosine similarity to `query`, highest
/// first, as `(id, cosine)` pairs — the score feeds the fused relevance.
/// `candidates` yields borrowed `(id, vector)` pairs so callers can score
/// straight out of a cache without cloning every blob. Ties broken by input order.
pub fn top_k_cosine<'a>(
    query: &[f32],
    candidates: impl IntoIterator<Item = (&'a str, &'a [f32])>,
    k: usize,
) -> Vec<(String, f32)> {
    let mut scored: Vec<(usize, &str, f32)> = candidates
        .into_iter()
        .enumerate()
        .map(|(i, (id, v))| (i, id, cosine(query, v)))
        .collect();
    // Sort by score desc; ties broken by original input index (stable order).
    scored.sort_by(|x, y| {
        y.2.partial_cmp(&x.2)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(x.0.cmp(&y.0))
    });
    scored
        .into_iter()
        .take(k)
        .map(|(_, id, score)| (id.to_string(), score))
        .collect()
}

/// Chunk-aware top-k (schema v11): a candidate id may own SEVERAL rows — one
/// per chunk of its text (see `retrieval::embedding`'s `chunk_text`). Every
/// row is scored, each id keeps its MAX chunk cosine (a memory matches if ANY
/// of its chunks matches — the fuse-side semantics of chunking), and the top-k
/// ids come back highest-first with that best score. Ties broken by first-seen
/// order — the same stable discipline as [`top_k_cosine`], applied to the
/// candidate's first chunk encounter.
pub fn top_k_max_cosine<'a>(
    query: &[f32],
    candidates: impl IntoIterator<Item = (&'a str, &'a [f32])>,
    k: usize,
) -> Vec<(String, f32)> {
    // First-seen order per id + its best chunk score so far.
    let mut best: HashMap<&str, (usize, f32)> = HashMap::new();
    for (i, (id, v)) in candidates.into_iter().enumerate() {
        let score = cosine(query, v);
        let entry = best.entry(id).or_insert_with(|| (i, f32::MIN));
        if score > entry.1 {
            entry.1 = score;
        }
    }
    let mut scored: Vec<(usize, String, f32)> = best
        .into_iter()
        .map(|(id, (order, score))| (order, id.to_string(), score))
        .collect();
    // Best score desc; ties broken by the first-seen order (stable).
    scored.sort_by(|x, y| {
        y.2.partial_cmp(&x.2)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(x.0.cmp(&y.0))
    });
    scored
        .into_iter()
        .take(k)
        .map(|(_, id, score)| (id, score))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_basics() {
        assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
        assert_eq!(cosine(&[1.0], &[1.0, 2.0]), 0.0); // length mismatch
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 1.0]), 0.0); // zero norm
    }

    #[test]
    fn top_k_orders_and_truncates() {
        let cands = [
            ("a".to_string(), vec![1.0, 0.0]),
            ("b".to_string(), vec![0.0, 1.0]),
            ("c".to_string(), vec![0.9, 0.1]),
        ];
        let got = top_k_cosine(
            &[1.0, 0.0],
            cands.iter().map(|(id, v)| (id.as_str(), v.as_slice())),
            2,
        );
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].0, "a");
        assert!(
            (got[0].1 - 1.0).abs() < 1e-6,
            "score must be returned for relevance injection"
        );
        assert_eq!(got[1].0, "c");
    }

    /// The chunk-aware reduce: duplicate ids (one row per chunk) collapse to
    /// their MAX score — a memory matches if ANY chunk matches — and
    /// single-row candidates behave exactly like `top_k_cosine`.
    #[test]
    fn top_k_max_cosine_reduces_chunks_to_their_best() {
        let cands = [
            // "a" owns two chunks: a weak head and a strong tail.
            ("a".to_string(), vec![0.0, 1.0]),
            ("b".to_string(), vec![0.9, 0.1]),
            ("a".to_string(), vec![1.0, 0.0]),
            ("c".to_string(), vec![0.5, 0.5]),
        ];
        let got = top_k_max_cosine(
            &[1.0, 0.0],
            cands.iter().map(|(id, v)| (id.as_str(), v.as_slice())),
            3,
        );
        let a = got.iter().find(|(id, _)| id == "a").unwrap();
        assert!(
            (a.1 - 1.0).abs() < 1e-6,
            "'a' must score its BEST chunk (1.0), not its first (0.0)"
        );
        assert_eq!(got[0].0, "a");
        assert_eq!(got.len(), 3, "duplicate-id rows must collapse to one entry");
        // 4 candidate rows, 3 distinct ids: k=3 must return all three ids
        // ordered by best score (a=1.0, b=0.9, c≈0.5).
        assert_eq!(
            [got[0].0.as_str(), got[1].0.as_str(), got[2].0.as_str()],
            ["a", "b", "c"]
        );
    }
}
