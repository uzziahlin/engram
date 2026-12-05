//! Local embedding provider backed by candle (pure Rust).
//!
//! Compiled only with `--features semantic`. The default build pulls in none
//! of this and keeps the binary self-contained. Model weights are local
//! safetensors (fetched once into `~/.engram/models/` or user-provided), so
//! inference is fully offline after the first run.
//!
//! 2026-12 P0 correction (measured on the pre-P2 MiniLM default, see the
//! `corrected_pipeline_english_anchor_bands` test): the published
//! `tokenizer.json` for MiniLM-style models ships a built-in
//! `padding: Fixed 128`, which `from_local` now overrides to `None`, and
//! `embed` feeds the real attention mask to `forward()` instead of candle's
//! implicit all-ones default. Before that fix every encode was padded to
//! exactly 128 ids, so [PAD] both attended AND averaged into each vector —
//! all pairs' cosines collapsed into 0.62-0.91, the 0.25 `min_cosine` floor
//! never fired, and the semantic arm served one high-noise hit per query.
//! Corrected, the English bands returned to design priors (MiniLM: unrelated
//! ≈ 0.08, paraphrase ≈ 0.37).
//!
//! 2026-12 P2 model switch: the default model is now
//! paraphrase-multilingual-MiniLM-L12-v2 (XLM-R vocabulary, 250037 tokens,
//! dim 384 unchanged), replacing all-MiniLM-L6-v2. MiniLM's 30522-token
//! vocabulary held only 265 single-character CJK tokens, so Chinese text
//! encoded 75.8-87.5% [UNK], every [UNK] shared one vector, and the Chinese
//! cosine arm was pure noise rather than a degradable signal (2026-12
//! layer-2 measurement, 35 pairs, bit-identical across two runs: all 17
//! unrelated pairs 0.4536-0.6874 above the floor, the "paraphrase" band
//! [0.5369, 0.9052] strictly monotone in surviving-character overlap rather
//! than semantics, same-query verbatim ranking inverted 0.7232 < 0.7427,
//! cross-language pairs near-orthogonal -0.03-0.13 — the record that drove
//! the S3-A `disable_cjk_vector_arm` knob, preserved in
//! `retrieval::fusion::CJK_VECTOR_ARM_DISABLE_RATIO`'s doc). The
//! multilingual vocabulary eliminates the root cause: [UNK] rate 0% on the
//! same texts (pinned by `cjk_unk_rate_multilingual_zero` in
//! `retrieval::eval`), and the re-measured bands carry real signal (pinned
//! by `corrected_pipeline_chinese_measure_bands` below):
//! - query-level Chinese unrelated pairs 5/6 BELOW the 0.25 `min_cosine`
//!   floor (-0.0587-0.2397; the sixth, 0.4485, shares nightly-auto time
//!   semantics with its "unrelated" partner — a genuine near-neighbor);
//! - Chinese paraphrase anchors land in a real signal band 0.7242-0.7667,
//!   separated from query-level noise by ≈ 0.48, and the same-query
//!   verbatim inversion is FIXED (true target 0.7467 > cross-topic 0.4347);
//! - same-topic cross-language pairs became strongly non-orthogonal
//!   (0.5479 / 0.4887): cross-language recall now exists where MiniLM had
//!   none;
//! - English anchors improved (unrelated 0.1273 < 0.15, paraphrase 0.5373,
//!   separation 0.29 → 0.41).
//!
//! Residual, DECIDED (P2 recalibration slice, 2026-12): doc-level
//! unrelated pairs sit partially above the 0.25 floor — Chinese 0.17-0.34,
//! English 0.13-0.37 with a same-register outlier at 0.47
//! (auth-refactor×nightly, pinned by
//! `corrected_pipeline_english_doc_level_measure_bands`) — and the
//! raise-to-0.38 criterion FAILED on that outlier: it overlaps the
//! English weak-true band (0.4279-0.5620) with no separating threshold, so
//! the floor stays 0.25 and the S3-A knob stays `None` = default (both
//! decisions recorded in the config docs; the standing monitor is the
//! real-model golden rank baseline in `retrieval::eval`).
//!
//! Truncation victim surface (N1, refined 2026-12 — this documents WHY the
//! truncation below is observable only through a warning, not through scores):
//! `from_local` truncates at `max_position_embeddings.min(512)` — exactly 512
//! for both the MiniLM and the multilingual model — and the tokenizer's
//! tokenize-time early-exit makes everything past that cap invisible to the
//! model: the embedding of a text cut to its first 512 tokens is
//! BIT-IDENTICAL to the embedding of the full text (measured on a 781-token
//! Chinese ops manual; 269 of 781 tokens, 34%, dropped — all from the tail).
//! The measured victim surface (MiniLM-era numbers; the mechanism is
//! model-independent, the multilingual re-measure is pending):
//! - English/mixed long documents: the vector arm loses the tail topic —
//!   the measured English tail-topic cosine fell 0.3482 (full text) →
//!   0.3169 (truncated). `embed` warns with the exact dropped-token count
//!   when this happens (one warn per truncated text; each memory is
//!   embedded once per write, so this cannot flood).
//! - Pure-Chinese long documents: under MiniLM there was NO measurable
//!   end-to-end damage — BM25/FTS index the full text regardless of the
//!   vector cap, and a Chinese tail section embedded ALONE scored 0.1822
//!   against its own topic query, below the 0.25 floor: the truncation loss
//!   was unobservable in the cosine channel because there was no Chinese
//!   signal there to lose. Under the multilingual model the Chinese arm
//!   DOES carry signal (the P2 bands above), so tail truncation of
//!   pure-Chinese documents is now a live victim surface pending
//!   re-measurement — the truncation warning fires for both languages
//!   either way.
//!
//! So the mitigation remains observability (the dropped-token warning), not
//! chunking — chunking stays deferred, and re-deriving chunk boundaries
//! against the multilingual bands is part of the P2 follow-up slice.

use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config, DTYPE};
use std::path::Path;
use tokenizers::Tokenizer;

/// Produces fixed-dim, L2-normalized embeddings for text.
pub trait EmbeddingProvider: Send + Sync {
    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;
    fn dim(&self) -> usize;
    fn model_id(&self) -> &str;
}

/// BERT sentence embedder running on candle/CPU.
pub struct CandleBertEmbedder {
    model: BertModel,
    tokenizer: Tokenizer,
    /// Second tokenizer instance with truncation AND padding disabled: used
    /// only by the truncation warning to count a text's FULL token length
    /// (the truncated `tokenizer` early-exits past `max_len`, so the dropped
    /// tail's size is invisible there — see `warn_truncation`).
    length_tokenizer: Tokenizer,
    device: Device,
    dim: usize,
    /// The positional-embedding cap the `tokenizer` truncates at.
    max_len: usize,
    model_id: String,
}

impl CandleBertEmbedder {
    /// Load from a local directory containing `config.json`, `tokenizer.json`,
    /// and `model.safetensors`.
    pub fn from_local(dir: &Path, model_id: &str) -> Result<Self> {
        let device = Device::Cpu;
        let config: Config = serde_json::from_str(
            &std::fs::read_to_string(dir.join("config.json"))
                .with_context(|| format!("read config.json in {}", dir.display()))?,
        )?;
        let mut tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(anyhow::Error::msg)
            .context("load tokenizer.json")?;
        // Truncate at the model's positional-embedding limit (BERT: 512).
        // Without this, a long memory (the MCP frame cap allows 16 MiB texts)
        // builds a [1, seq, hidden] tensor that OOMs or near-hangs the single
        // worker thread — and previously failed forward() so the memory never
        // got a vector at all.
        let max_len = config.max_position_embeddings.min(512) as usize;
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: max_len,
                ..Default::default()
            }))
            .map_err(anyhow::Error::msg)
            .context("configure tokenizer truncation")?;
        // Truncation observability (N1): the truncated tokenizer early-exits
        // past max_len tokens, so once a text is truncated nothing in its
        // Encoding reveals how MUCH was dropped. This second instance keeps
        // the tokenizer.json's no-truncation form (the published file's
        // built-in truncation of 128 must be explicitly disabled, as must its
        // Fixed-128 padding) so `embed` can count the full token length and
        // warn with the exact dropped-token count.
        let mut length_tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(anyhow::Error::msg)
            .context("load tokenizer.json")?;
        length_tokenizer
            .with_truncation(None)
            .map_err(anyhow::Error::msg)
            .context("disable tokenizer.json built-in truncation")?;
        length_tokenizer.with_padding(None);
        // Disable padding, overriding the tokenizer.json's built-in
        // `padding: Fixed 128`: batch=1 needs none, and without this every
        // encode() returns exactly 128 ids — [PAD] (id 0) rides into
        // forward()'s attention AND into the mean pool below, collapsing all
        // cosine similarities into a flat 0.62-0.91 band where the 0.25
        // min_cosine floor can never separate noise from signal (the 2026-12
        // P0 defect; see the module docs for the measured bands).
        tokenizer.with_padding(None);
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], DTYPE, &device)
                .context("mmap model.safetensors")?
        };
        let dim = config.hidden_size;
        let model = BertModel::load(vb, &config).context("load BertModel")?;
        Ok(Self {
            model,
            tokenizer,
            length_tokenizer,
            device,
            dim,
            max_len,
            model_id: model_id.to_string(),
        })
    }

    /// Log the truncation loss for one encode. `enc` is the truncated encode
    /// of `text` (its `overflowing` is non-empty). The exact dropped count
    /// requires re-tokenizing the full text WITHOUT truncation: the truncated
    /// tokenizer early-exits past `max_len`, so its Encoding cannot see how
    /// much was dropped (the overflowing remnant there is just the headroom
    /// between the tokenize budget and the special-token reservation, not the
    /// loss). The extra tokenize pass of the full text is paid only by
    /// truncated texts.
    fn warn_truncation(&self, text: &str, enc: &tokenizers::Encoding) {
        // Content tokens kept by the truncated encode ([CLS]/[SEP] excluded
        // via the special-tokens mask).
        let kept = enc
            .get_special_tokens_mask()
            .iter()
            .filter(|m| **m == 0)
            .count();
        // add_special_tokens=false → no [CLS]/[SEP], so the id count IS the
        // full content-token count.
        let total = self
            .length_tokenizer
            .encode(text, false)
            .map(|full| full.get_ids().len());
        match total {
            Ok(total) if total > kept => {
                let dropped = total - kept;
                let max_len = self.max_len;
                tracing::warn!(
                    "embedding truncated: {dropped} of {total} tokens dropped past the \
                     {max_len}-token limit; the stored vector covers only the first {kept} \
                     (BM25/FTS still index the full text)"
                );
            }
            _ => {
                let max_len = self.max_len;
                tracing::warn!(
                    "embedding truncated past the {max_len}-token limit; tail tokens have no \
                     vector (BM25/FTS still index the full text)"
                );
            }
        }
    }
}

impl EmbeddingProvider for CandleBertEmbedder {
    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(texts.len());
        for t in texts {
            let enc = self
                .tokenizer
                .encode(*t, true)
                .map_err(anyhow::Error::msg)?;
            // Truncation observability (N1): overflowing is non-empty exactly
            // when this encode was truncated (content > max_len − 2 special
            // tokens) — without this, a long memory's tail would be dropped
            // from the vector SILENTLY (bit-identical to a 512-token prefix,
            // see the module docs for the measured victim surface). At most
            // one warn per truncated text per embed call: embed is called
            // once per memory write (index/reindex) or per query, never in a
            // loop, so this cannot flood.
            if !enc.get_overflowing().is_empty() {
                self.warn_truncation(t, &enc);
            }
            // batch=1 with padding disabled → seq holds exactly the real
            // tokens ([CLS] + content + [SEP], truncated at max_len). The
            // attention mask still rides into forward() explicitly — candle
            // turns an all-ones/None mask into no masking, i.e. [PAD] would
            // attend if padding ever came back, so the mask makes the
            // contract explicit rather than incidental.
            let ids = Tensor::new(enc.get_ids(), &self.device)?.unsqueeze(0)?; // [1, seq]
            let type_ids = ids.zeros_like()?;
            let attention_mask = Tensor::new(
                enc.get_attention_mask()
                    .iter()
                    .map(|m| *m as i64)
                    .collect::<Vec<i64>>(),
                &self.device,
            )?
            .unsqueeze(0)?; // [1, seq]
            let n_tokens = ids.dim(1)?;
            let hidden = self.model.forward(&ids, &type_ids, Some(&attention_mask))?; // [1, seq, hidden]
                                                                                      // Mean over the real tokens only: since padding is disabled,
                                                                                      // seq_len IS the valid-token count, so every averaged position
                                                                                      // carries content (the broken pipeline divided by the padded 128
                                                                                      // and averaged [PAD] embeddings in).
            let mean = (hidden.sum(1)? / n_tokens as f64)?; // [1, hidden]
            let v: Vec<f32> = mean.squeeze(0)?.to_vec1()?;
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            out.push(if norm > 0.0 {
                v.iter().map(|x| x / norm).collect()
            } else {
                v
            });
        }
        Ok(out)
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }
}

/// Ensure model files exist in `dir`; fetch from the HuggingFace Hub on first
/// run when missing. Air-gapped users provide the files (or `model_path`) and
/// no network is touched.
pub fn ensure_model(model_id: &str, dir: &Path) -> Result<()> {
    let needed = ["config.json", "tokenizer.json", "model.safetensors"];
    if needed.iter().all(|f| dir.join(f).exists()) {
        return Ok(());
    }
    std::fs::create_dir_all(dir).with_context(|| format!("create model dir {}", dir.display()))?;
    let api = hf_hub::api::sync::Api::new().context("init hf-hub api")?;
    let repo = api.model(model_id.to_string());
    for f in needed {
        if dir.join(f).exists() {
            continue;
        }
        let cached = repo
            .get(f)
            .with_context(|| format!("download {f} for {model_id}"))?;
        std::fs::copy(&cached, dir.join(f))
            .with_context(|| format!("copy {f} into {}", dir.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires local model in ~/.engram/models; run manually with --features semantic"]
    fn embeds_and_normalizes() {
        let dir = dirs::home_dir()
            .unwrap()
            .join(".engram/models/paraphrase-multilingual-MiniLM-L12-v2");
        ensure_model(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            &dir,
        )
        .unwrap();
        let e = CandleBertEmbedder::from_local(
            &dir,
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
        .unwrap();
        let v = e.embed(&["hello world"]).unwrap();
        assert_eq!(v[0].len(), e.dim());
        let norm: f32 = v[0].iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-3,
            "must be L2-normalized, got {norm}"
        );
    }

    /// The 2026-12 P0 correction anchor, re-pinned for the P2 default model
    /// (paraphrase-multilingual-MiniLM-L12-v2, 470 MB, cached in
    /// `~/.engram/models/`). With the corrected pipeline — padding disabled
    /// in `from_local`, real attention mask into `forward`, mean over valid
    /// tokens only — the English design priors that the `min_cosine = 0.25`
    /// floor is sized against hold, and hold BETTER than the MiniLM-era
    /// measurements:
    /// - unrelated pair ≈ 0.1273 (well under the floor; MiniLM measured
    ///   0.0787; the broken pipeline measured 0.62+, which is why every
    ///   query got top_k noise hits);
    /// - paraphrase pair ≈ 0.5373 (above the floor, so real paraphrase
    ///   matches survive it; MiniLM 0.3687, broken pipeline 0.76);
    /// - separation ≈ 0.41 (MiniLM 0.29) — the P2 switch improved the
    ///   English side rather than degrading it.
    ///
    /// The texts are the golden-corpus shapes: `f-wal-growth`'s embedding
    /// text (failure = incident + "\n" + root_cause), the
    /// `paraphrase-db-bloat` query, and a same-domain-but-unrelated CI
    /// sentence from the 2026-12 measurement. If a future tokenizer/model
    /// change re-flattens these bands, this fails loudly instead of silently
    /// disabling the floor again.
    #[test]
    #[ignore = "requires local model in ~/.engram/models; run manually with --features semantic"]
    fn corrected_pipeline_english_anchor_bands() {
        let dir = dirs::home_dir()
            .unwrap()
            .join(".engram/models/paraphrase-multilingual-MiniLM-L12-v2");
        ensure_model(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            &dir,
        )
        .unwrap();
        let e = CandleBertEmbedder::from_local(
            &dir,
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
        .unwrap();
        const WAL_GROWTH: &str = "The database file and its WAL kept growing without bound over months of use\nArchived rows kept their FTS and embedding payload; WAL was never checkpointed";
        const PARAPHRASE: &str = "database growing maintenance cleanup";
        const UNRELATED: &str =
            "The license header check runs as a separate CI job before each release";
        let v = e.embed(&[WAL_GROWTH, PARAPHRASE, UNRELATED]).unwrap();
        // Already L2-normalized by embed → the dot product IS the cosine.
        let cosine =
            |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() };
        let unrelated = cosine(&v[0], &v[2]);
        let paraphrase = cosine(&v[0], &v[1]);
        println!(
            "corrected-pipeline anchors: unrelated {unrelated:.4} (measured 0.1273), \
             paraphrase {paraphrase:.4} (measured 0.5373)"
        );
        assert!(
            unrelated < 0.15,
            "unrelated pair must sit well under the 0.25 min_cosine floor \
             (measured 0.1273 on the P2 multilingual model; MiniLM was 0.0787), \
             got {unrelated}"
        );
        assert!(
            paraphrase > 0.30,
            "paraphrase pair must clear the 0.25 min_cosine floor \
             (measured 0.5373 on the P2 multilingual model; MiniLM was 0.3687), \
             got {paraphrase}"
        );
        assert!(
            paraphrase - unrelated > 0.15,
            "the paraphrase/unrelated separation must hold \
             (measured 0.41 on the P2 multilingual model vs 0.29 on MiniLM), \
             got {paraphrase} - {unrelated}"
        );
    }

    /// The 2026-12 P2 multilingual re-measurement, pinned (replaces the
    /// S3-A-era MiniLM bands, whose full [UNK]-noise record lives in
    /// `retrieval::fusion::CJK_VECTOR_ARM_DISABLE_RATIO`'s doc). Real model,
    /// real embed path; the texts are the golden-corpus shapes verbatim —
    /// the two Chinese docs' embedding texts (failure = incident + "\n" +
    /// root_cause, episodic = summary + "\n" + content), the three Chinese
    /// golden queries — plus the three same-domain engineering sentences
    /// from the measurement itself and two English docs as the
    /// cross-language control. Measured band table (bit-identical across two
    /// runs; the P2 harness record is the reference):
    /// - the 17 Chinese unrelated pairs split into THREE groups on the
    ///   multilingual model: 5/6 query-level true-unrelated pairs BELOW the
    ///   0.25 `min_cosine` floor (-0.0587-0.2397) — the floor now filters
    ///   Chinese query-level noise; doc-level true-unrelated pairs
    ///   0.1661-0.3456, partially ABOVE the floor (same looseness as the
    ///   English doc-level pairs; ranking still separates them from
    ///   paraphrase ≥ 0.72 — recalibration is the P2 follow-up slice); and
    ///   4 same-domain semantic near-neighbors 0.4218-0.6628 (u1×u2
    ///   same-domain CI/test sentences, lock×backup-doc same-domain ops,
    ///   q-backup×u3 shared nightly-auto time semantics, para×u1 the one
    ///   doc-level outlier) — expected on a healthy model, not noise;
    /// - Chinese paraphrase anchors in a REAL signal band: three-overlap
    ///   0.7667 / true-target 0.7467 / zero-overlap 0.7242 (MiniLM's
    ///   [UNK]-artifact band was 0.5369-0.9052, with the zero-overlap
    ///   paraphrase INSIDE its unrelated cluster);
    /// - same-query inversion FIXED: q_verbatim's true target 0.7467 > the
    ///   cross-topic Chinese doc 0.4347 (MiniLM had it inverted 0.7232 <
    ///   0.7427);
    /// - cross-language same-topic pairs strongly non-orthogonal: lock×wal
    ///   0.5479, backup×nightly 0.4887 (MiniLM: -0.03 / 0.13) —
    ///   cross-language recall now EXISTS.
    ///
    /// These numbers are the evidence base for the P2 recalibration slice
    /// (min_cosine / gates / the S3-A knob default re-decision); if a future
    /// model/tokenizer change moves the bands, this fails loudly instead of
    /// letting the recalibration rot into folklore.
    #[test]
    #[ignore = "requires local model in ~/.engram/models; run manually with --features semantic"]
    fn corrected_pipeline_chinese_measure_bands() {
        let dir = dirs::home_dir()
            .unwrap()
            .join(".engram/models/paraphrase-multilingual-MiniLM-L12-v2");
        ensure_model(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            &dir,
        )
        .unwrap();
        let e = CandleBertEmbedder::from_local(
            &dir,
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
        .unwrap();
        const CJK_LOCK: &str =
            "多进程写入时数据库文件被锁死\n多个进程同时打开同一个数据库文件，写锁互相阻塞";
        const CJK_BACKUP: &str =
            "每晚维护任务\n备份整个数据库文件 清理过期的查询日志 合并重复的记忆条目";
        const Q_VERBATIM: &str = "数据库文件被锁死";
        const Q_PARA: &str = "多个进程并发写同一个数据库文件";
        const Q_BACKUP: &str = "每天晚上自动备份数据";
        const UNREL_1: &str = "构建脚本把静态检查和单测分开跑，提交前必须全部通过";
        const UNREL_2: &str = "代码合并之前必须通过所有自动化测试和人工审查环节";
        const UNREL_3: &str = "部署流水线每天凌晨自动构建镜像并推送到内部仓库";
        const EN_WAL: &str = "The database file and its WAL kept growing without bound over months of use\nArchived rows kept their FTS and embedding payload; WAL was never checkpointed";
        const EN_NIGHTLY: &str = "Nightly maintenance pass\nBack up the database Prune the query log past retention Consolidate duplicate memories Checkpoint the WAL";

        let v = e
            .embed(&[
                CJK_LOCK, CJK_BACKUP, Q_VERBATIM, Q_PARA, Q_BACKUP, UNREL_1, UNREL_2, UNREL_3,
                EN_WAL, EN_NIGHTLY,
            ])
            .unwrap();
        // Already L2-normalized by embed → the dot product IS the cosine.
        let cosine =
            |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() };
        let (lock, backup, verbatim, para, q_backup, u1, u2, u3, wal, nightly) = (
            &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9],
        );

        // ── Query-level true-unrelated pairs: 5 of 6 BELOW the 0.25 floor
        // (the floor's working domain on the multilingual model). The sixth
        // (q-backup×u3) is the known nightly-auto near-neighbor, pinned with
        // the near-domain group below.
        let query_unrelated: [(&str, f32); 5] = [
            ("verbatim×u1", cosine(verbatim, u1)),
            ("verbatim×u2", cosine(verbatim, u2)),
            ("verbatim×u3", cosine(verbatim, u3)),
            ("q-backup×u1", cosine(q_backup, u1)),
            ("q-backup×u2", cosine(q_backup, u2)),
        ];
        let mut max_query_unrel = f32::MIN;
        for (label, c) in query_unrelated {
            println!("query-level unrelated {label}: {c:.4}");
            assert!(
                c < 0.25,
                "query-level unrelated pair {label} = {c:.4} must sit UNDER the 0.25 \
                 min_cosine floor (measured band -0.0587-0.2397): a higher score means \
                 the multilingual query-level band drifted — re-derive the floor"
            );
            max_query_unrel = max_query_unrel.max(c);
        }

        // ── Doc-level true-unrelated pairs: 0.1661-0.3456, partially above
        // the 0.25 floor (the known partial-PASS: same looseness as the
        // English doc-level pairs; top_k ranking still separates them from
        // the ≥ 0.72 paraphrase band).
        let doc_unrelated: [(&str, f32); 8] = [
            ("lock×u1", cosine(lock, u1)),
            ("lock×u2", cosine(lock, u2)),
            ("lock×u3", cosine(lock, u3)),
            ("backup-doc×u1", cosine(backup, u1)),
            ("backup-doc×u2", cosine(backup, u2)),
            ("backup-doc×u3", cosine(backup, u3)),
            ("para×u2", cosine(para, u2)),
            ("para×u3", cosine(para, u3)),
        ];
        for (label, c) in doc_unrelated {
            println!("doc-level unrelated {label}: {c:.4}");
            assert!(
                (0.15..=0.40).contains(&c),
                "doc-level unrelated pair {label} = {c:.4} left the measured band \
                 0.1661-0.3456 — re-derive the doc-level part of the recalibration slice"
            );
        }
        // Point anchor inside the doc-level band (the old MiniLM anchor
        // lock×u1 0.5925 re-measures at 0.3113).
        let b1 = cosine(lock, u1);
        println!("doc-level anchor lock×u1 {b1:.4} (measured 0.3113)");
        assert!(
            (0.26..=0.36).contains(&b1),
            "the lock×unrelated anchor measured 0.3113, got {b1:.4}"
        );

        // ── Same-domain semantic near-neighbors: expectedly HIGH on a model
        // whose scores track semantics (each pair shares a genuine topic or
        // time semantics), pinned per-pair so a drift in either direction is
        // loud.
        let near_domain: [(&str, f32, f32, f32); 4] = [
            ("u1×u2", cosine(u1, u2), 0.60, 0.72), // measured 0.6628
            ("lock×backup-doc", cosine(lock, backup), 0.47, 0.58), // measured 0.5255
            ("q-backup×u3", cosine(q_backup, u3), 0.39, 0.51), // measured 0.4485
            ("para×u1", cosine(para, u1), 0.36, 0.48), // measured 0.4218
        ];
        for (label, c, lo, hi) in near_domain {
            println!("near-domain {label}: {c:.4}");
            assert!(
                (lo..=hi).contains(&c),
                "near-domain pair {label} = {c:.4} left its measured window \
                 ({lo}-{hi}) — re-derive the unrelated-band grouping"
            );
        }

        // ── The paraphrase band: a REAL signal band now. MiniLM's
        // [UNK]-artifact band was 0.5369-0.9052, strictly monotone in
        // surviving-character overlap and overlapping its unrelated cluster;
        // the multilingual model scores all three anchors in one tight
        // semantic band regardless of character overlap.
        let para_three = cosine(lock, para); // 0.7667 measured
        let true_target = cosine(lock, verbatim); // 0.7467 measured
        let para_zero = cosine(backup, q_backup); // 0.7242 measured
        println!(
            "paraphrase bands: three-overlap {para_three:.4}, one-overlap {true_target:.4}, \
             zero-overlap {para_zero:.4} (measured 0.7667 / 0.7467 / 0.7242)"
        );
        for (label, c) in [
            ("three-overlap", para_three),
            ("true-target", true_target),
            ("zero-overlap", para_zero),
        ] {
            assert!(
                (0.70..=0.82).contains(&c),
                "the {label} paraphrase anchor = {c:.4} left the measured signal band \
                 0.7242-0.7667: below 0.70 loses the floor's headroom, above 0.82 hints \
                 at a returning pseudo-similarity artifact — re-derive the bands"
            );
        }
        assert!(
            para_zero - max_query_unrel > 0.30,
            "the true paraphrase band must separate from query-level noise (measured \
             0.7242 - 0.2397 = 0.4845; conservatively 0.2757 including the near-neighbor \
             pair), got {para_zero:.4} - {max_query_unrel:.4}"
        );

        // ── Same-query ranking: the MiniLM-era verbatim inversion is FIXED —
        // the true target scores ABOVE the cross-topic doc through the vector
        // arm. This is the anchor the S3-A knob default re-decision stands on.
        let cross_topic = cosine(verbatim, backup);
        println!(
            "verbatim ranking: true target {true_target:.4} > cross-topic {cross_topic:.4} \
             (measured 0.7467 > 0.4347; MiniLM had it inverted 0.7232 < 0.7427)"
        );
        assert!(
            true_target > cross_topic,
            "the verbatim ranking must stay FIXED (measured: true target 0.7467 > \
             cross-topic doc 0.4347 on the multilingual model), got true target \
             {true_target:.4} vs cross-topic {cross_topic:.4}"
        );

        // ── Cross-language recall: same-topic EN×CN pairs are strongly
        // non-orthogonal (MiniLM had them near-orthogonal below the floor) —
        // the arm now contributes cross-language recall.
        let d1 = cosine(lock, wal); // same topic (DB failure): 0.5479
        let d2 = cosine(q_backup, nightly); // same topic (backup): 0.4887
        println!("cross-language: lock×wal {d1:.4}, backup×nightly {d2:.4}");
        assert!(
            d1 >= 0.40 && d2 >= 0.40,
            "same-topic cross-language pairs must be strongly non-orthogonal (measured \
             0.5479 / 0.4887 — a NEW capability the MiniLM arm did not have), got \
             {d1:.4} / {d2:.4}"
        );
    }

    /// English doc-level band measurement, pinned (P2 recalibration slice,
    /// the English twin of `corrected_pipeline_chinese_measure_bands`). The
    /// Chinese doc-level measurement found true-unrelated doc pairs at
    /// 0.1661-0.3456 — partially above the 0.25 `min_cosine` floor — with
    /// the same looseness attributed to the English doc-level pairs; this
    /// test MEASURES that claim instead of leaving it folklore. Texts are
    /// the golden corpus's REAL embedding texts verbatim (failure =
    /// incident + "\n" + root_cause, decision = title + "\n" + rationale,
    /// procedural = workflow_name + "\n" + steps joined, episodic =
    /// summary + "\n" + content) plus same-domain engineering sentences in
    /// the u1/u2/u3 style of the Chinese table, so the numbers transfer
    /// 1:1 to the `min_cosine` decision.
    ///
    /// Measured band table (2026-12, the P2 harness record):
    /// - true-unrelated doc pairs 0.1273-0.3672 (8 pairs): the English
    ///   doc-level noise floor sits just under the Chinese one — same
    ///   looseness, 0.38 would NOT separate this band;
    /// - ONE same-style unrelated outlier, auth-refactor×nightly 0.4668:
    ///   two corpus-shaped engineering-activity docs about genuinely
    ///   disjoint topics (auth sessions vs nightly maintenance) still land
    ///   in the near-domain band purely on register — the pair that fails
    ///   the raise-to-0.38 criterion A on its own;
    /// - a designed weak-true pair that the model REJECTS,
    ///   cache×rrf-dec 0.1955 (vector-cache reload vs RRF fusion choice —
    ///   same retrieval-design domain, disjoint mechanisms): recorded here
    ///   as the boundary case "domain kinship is not relevance" and
    ///   grouped with unrelated;
    /// - weak-true doc pairs 0.4279-0.5620 (5 pairs): same topic, different
    ///   document — the pairs a RAISED floor must not drop. The lower edge
    ///   (sqlite-dec×wal 0.4279 / fts5×backfill 0.4290) clears the 0.42
    ///   criterion with a thin margin, but the unrelated outlier above it
    ///   (0.4668) overlaps that band — no threshold separates the two, so
    ///   the floor stays 0.25 (the config doc carries the decision).
    #[test]
    #[ignore = "requires local model in ~/.engram/models; run manually with --features semantic"]
    fn corrected_pipeline_english_doc_level_measure_bands() {
        let dir = dirs::home_dir()
            .unwrap()
            .join(".engram/models/paraphrase-multilingual-MiniLM-L12-v2");
        ensure_model(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            &dir,
        )
        .unwrap();
        let e = CandleBertEmbedder::from_local(
            &dir,
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
        .unwrap();
        const WAL: &str = "The database file and its WAL kept growing without bound over months of use\nArchived rows kept their FTS and embedding payload; WAL was never checkpointed";
        const NIGHTLY: &str = "Nightly maintenance pass\nBack up the database Prune the query log past retention Consolidate duplicate memories Checkpoint the WAL";
        const BACKUP_DEC: &str = "Online SQLite backups with N-generation retention\nThe online backup API copies pages without locking out readers; keeping the last five generations bounds disk usage while covering a bad-write window of weeks";
        const SQLITE_DEC: &str = "Use SQLite with FTS5 as the memory store\nSQLite bundles BM25 via FTS5, needs no server or API keys, and keeps every memory in one file on the user's machine; Postgres would trade the local-first guarantee for scale we do not have";
        const TRANSPORT_DEC: &str = "stdio as the default MCP transport\nEvery MCP client launches stdio servers natively; HTTP adds an auth surface and a bind address to secure for a single-user local tool";
        const RRF_DEC: &str = "Combine lexical and vector hits by reciprocal rank\nRank-based merging is scale-blind: a cosine noise floor and a calibrated text score each contribute a rank instead of one overwriting the other";
        const AUTH_EXPIRY: &str = "Login sessions expired immediately after the token rotation deploy\nThe rotation wrote new expiry timestamps in milliseconds while the validator read seconds";
        const AUTH_REFACTOR: &str = "Refactored the auth module to token-based sessions\nReplaced cookie login state in login.rs and session.rs with signed bearer-token sessions; all login flows now go through one helper";
        const DEP_AUDIT: &str = "Dependency audit flagged an outdated HTTP client with a known CVE\nThe lockfile had not been regenerated after the advisory dropped";
        const CI_ARM: &str = "Added native ARM runners to the CI build matrix\nCross-compiling aarch64 Linux was slower than emulated runners; native arm64 jobs cut the workflow from 25 minutes to 6";
        const ONBOARDING: &str = "New contributor onboarding\nClone and build with cargo build Read the architecture section of the README Run the test suite once before changing anything Pick a starter issue labeled good-first-issue";
        const BACKFILL: &str = "Chinese search returned nothing after the schema migration\nThe FTS tags backfill skipped CJK preprocessing, so migrated Chinese text was indexed as one unmatchable token";
        const FTS5: &str = "FTS5 search crashed when the query contained SQL keywords like UNIQUE\nRaw user input flowed into the MATCH expression; UNIQUE and AND were parsed as column filters, not text terms";
        const CACHE: &str = "Vector cache reloads on PRAGMA data_version change\ncached embedding vectors are reloaded when another process commits, so a stale set never serves";
        // Same-domain-but-unrelated sentences, the English mirror of the
        // Chinese u1/u2/u3 (CI/test/deploy shapes, disjoint from every doc
        // topic above).
        const U_LICENSE: &str =
            "The license header check runs as a separate CI job before each release";
        const U_BUILD: &str = "The build pipeline runs static checks and unit tests as separate steps, and every commit must pass both";
        const U_MERGE: &str = "Every change waits for the full automated test suite and a human review sign-off before merging";
        const U_DEPLOY: &str = "The deploy pipeline builds images automatically each dawn and pushes them to the internal registry";

        let v = e
            .embed(&[
                WAL,
                NIGHTLY,
                BACKUP_DEC,
                SQLITE_DEC,
                TRANSPORT_DEC,
                RRF_DEC,
                AUTH_EXPIRY,
                AUTH_REFACTOR,
                DEP_AUDIT,
                CI_ARM,
                ONBOARDING,
                BACKFILL,
                FTS5,
                CACHE,
                U_LICENSE,
                U_BUILD,
                U_MERGE,
                U_DEPLOY,
            ])
            .unwrap();
        // Already L2-normalized by embed → the dot product IS the cosine.
        let cosine =
            |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() };
        let (
            wal,
            nightly,
            backup_dec,
            sqlite_dec,
            transport_dec,
            rrf_dec,
            auth_expiry,
            auth_refactor,
            dep_audit,
            ci_arm,
            onboarding,
            backfill,
            fts5,
            cache,
            u_license,
            u_build,
            u_merge,
            u_deploy,
        ) = (
            &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9], &v[10], &v[11],
            &v[12], &v[13], &v[14], &v[15], &v[16], &v[17],
        );

        println!("── English doc-level TRUE-UNRELATED pairs ──");
        // Main band, measured 0.1273-0.3672 → pinned [0.12, 0.38]: a 0.38
        // floor would NOT separate this band (its top edge survives).
        let unrelated: [(&str, f32); 9] = [
            ("auth-expiry×wal", cosine(auth_expiry, wal)),
            ("transport-dec×dep-audit", cosine(transport_dec, dep_audit)),
            ("ci-arm×backup-dec", cosine(ci_arm, backup_dec)),
            ("onboarding×backfill", cosine(onboarding, backfill)),
            ("wal×u-license", cosine(wal, u_license)),
            ("wal×u-build", cosine(wal, u_build)),
            ("nightly×u-merge", cosine(nightly, u_merge)),
            ("cache×u-deploy", cosine(cache, u_deploy)),
            ("cache×rrf-dec", cosine(cache, rrf_dec)), // designed weak-true, model-rejected (0.1955)
        ];
        for (label, c) in unrelated {
            println!("unrelated {label}: {c:.4}");
            assert!(
                (0.12..=0.38).contains(&c),
                "unrelated pair {label} = {c:.4} left the measured band 0.1273-0.3672 \
                 (cache×rrf-dec measured 0.1955) — re-derive the English doc-level bands \
                 and re-check the min_cosine decision"
            );
        }

        // The one unrelated OUTLIER: same register, disjoint topics, still
        // near-domain (measured 0.4668). Pinned per-pair like the Chinese
        // near-domain windows — this pair alone fails the raise-to-0.38
        // criterion (it overlaps the weak-true lower edge below).
        let outlier = cosine(auth_refactor, nightly);
        println!("unrelated outlier auth-refactor×nightly: {outlier:.4}");
        assert!(
            (0.42..=0.52).contains(&outlier),
            "the same-register outlier auth-refactor×nightly measured 0.4668, got \
             {outlier:.4} — re-derive the English doc-level bands"
        );

        println!("── English doc-level WEAK-TRUE pairs (same topic, different doc) ──");
        // Measured 0.4279-0.5620 → pinned [0.42, 0.60]. The 0.42 lower edge
        // is the criterion-A number: a raised floor must keep these pairs.
        let weak_true: [(&str, f32); 5] = [
            ("wal×nightly", cosine(wal, nightly)),
            ("wal×backup-dec", cosine(wal, backup_dec)),
            ("sqlite-dec×wal", cosine(sqlite_dec, wal)),
            ("fts5×backfill", cosine(fts5, backfill)),
            (
                "auth-refactor×auth-expiry",
                cosine(auth_refactor, auth_expiry),
            ),
        ];
        for (label, c) in weak_true {
            println!("weak-true {label}: {c:.4}");
            assert!(
                (0.42..=0.60).contains(&c),
                "weak-true pair {label} = {c:.4} left the measured band 0.4279-0.5620 — \
                 below 0.42 a raised min_cosine would DROP a real same-topic pair; \
                 above 0.60 hints at register-level pseudo-similarity — re-derive"
            );
        }
    }

    /// N1 truncation accounting anchor, against the REAL tokenizer/model
    /// (run manually with --features semantic). Pins the three facts the
    /// truncation warning is built on:
    /// - a >512-token text IS truncated by `from_local`'s tokenizer (ids ==
    ///   the positional cap, overflowing non-empty — the warn's trigger);
    /// - the dropped count the warn reports is exactly
    ///   `full ids (no truncation, no special tokens) − kept content tokens`
    ///   (the truncated tokenizer early-exits, so its Encoding cannot see the
    ///   loss — the length_tokenizer re-tokenizes the full text for it);
    /// - embed still succeeds with a normalized vector: truncation loses tail
    ///   COVERAGE, not the whole embedding.
    #[test]
    #[ignore = "requires local model in ~/.engram/models; run manually with --features semantic"]
    fn truncation_dropped_token_accounting() {
        let dir = dirs::home_dir()
            .unwrap()
            .join(".engram/models/paraphrase-multilingual-MiniLM-L12-v2");
        ensure_model(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            &dir,
        )
        .unwrap();
        let e = CandleBertEmbedder::from_local(
            &dir,
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
        .unwrap();
        let long = "The database file was locked by a concurrent writer and the WAL kept growing \
                    without bound during the nightly checkpoint window\n\
                    Every night the maintenance job backs up the whole database file and prunes \
                    the expired query logs past retention"
            .repeat(30);
        let v = e.embed(&[&long]).unwrap();
        let norm: f32 = v[0].iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-3,
            "must be L2-normalized, got {norm}"
        );

        let enc = e.tokenizer.encode(&*long, true).unwrap();
        assert_eq!(
            enc.get_ids().len(),
            e.max_len,
            "truncated to the positional cap"
        );
        assert!(
            !enc.get_overflowing().is_empty(),
            "truncation must be detectable via overflowing"
        );
        let kept = enc
            .get_special_tokens_mask()
            .iter()
            .filter(|m| **m == 0)
            .count();
        let full = e
            .length_tokenizer
            .encode(&*long, false)
            .unwrap()
            .get_ids()
            .len();
        assert!(
            full > kept,
            "the full text must tokenize to more tokens than the kept content ({full} vs {kept})"
        );
        println!(
            "truncation accounting: full {full} tokens, kept {kept}, dropped {} (the warn's number)",
            full - kept
        );
    }
}
