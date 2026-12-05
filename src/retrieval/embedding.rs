//! Local embedding provider backed by candle (pure Rust).
//!
//! Compiled only with `--features semantic`. The default build pulls in none
//! of this and keeps the binary self-contained. Model weights are local
//! safetensors (fetched once into `~/.engram/models/` or user-provided), so
//! inference is fully offline after the first run.
//!
//! 2026-12 P0 correction (measured, see the `corrected_pipeline_english_anchor_bands`
//! test): the published `tokenizer.json` for MiniLM-style models ships a
//! built-in `padding: Fixed 128`, which `from_local` now overrides to
//! `None`, and `embed` feeds the real attention mask to `forward()` instead
//! of candle's implicit all-ones default. Before that fix every encode was
//! padded to exactly 128 ids, so [PAD] both attended AND averaged into each
//! vector — all pairs' cosines collapsed into 0.62-0.91, the 0.25
//! `min_cosine` floor never fired, and the semantic arm served one
//! high-noise hit per query. Corrected, the English bands return to design
//! priors: unrelated ≈ 0.08, paraphrase ≈ 0.37.
//!
//! Known residual limit (NOT fixable by floors/gates — the mitigation IS the
//! query-level language split, S3-A: `SemanticConfig::disable_cjk_vector_arm`
//! together with `retrieval::fusion::CJK_VECTOR_ARM_DISABLE_RATIO`): through
//! this same corrected pipeline Chinese text is still [UNK]-dominated (70-88%
//! of tokens; every [UNK] shares one vector, the survivors are high-frequency
//! function characters), and the measured bands make the Chinese cosine arm
//! pure noise rather than a degradable signal (2026-12 layer-2 measurement,
//! 35 pairs, bit-identical across two runs — pinned by
//! `corrected_pipeline_chinese_measure_bands` below):
//! - ALL 17 measured Chinese unrelated pairs — doc-doc, doc-query,
//!   query-query — score 0.4536-0.6874: the 0.25 `min_cosine` floor cannot
//!   filter a single one of them;
//! - the score is strictly monotone in SURVIVING-CHARACTER overlap, not
//!   semantics: the paraphrase pair sharing three characters (同/一/文)
//!   measures 0.9052, the verbatim pair sharing one 0.7232, the
//!   zero-overlap paraphrase pair 0.5369 — so the "paraphrase" band
//!   [0.5369, 0.9052] overlaps the unrelated band outright and NO per-pair
//!   threshold can separate them (a Chinese-specific `min_cosine` is dead
//!   on this data);
//! - same-query ranking is INVERTED for verbatim queries: `数据库文件被锁死`
//!   scores its true target 0.7232, BELOW a cross-topic Chinese document's
//!   0.7427 — the arm does not carry ranking semantics for Chinese;
//! - cross-language pairs are near-orthogonal (same-topic EN×CN
//!   -0.03–0.13, every one below the floor), so the arm contributes no
//!   cross-language recall at all.
//!
//! (Correction of an earlier wording here: it cited "0.5369 below 0.5925" as
//! the ranking failure, but those two numbers come from DIFFERENT query
//! pairs — the zero-overlap backup paraphrase vs the lock-doc×unrelated pair
//! — so that was a cross-pair comparison, not a ranking inversion. The
//! same-query inversion above is the real measured case.)
//!
//! Truncation victim surface (N1, refined 2026-12 — this documents WHY the
//! truncation below is observable only through a warning, not through scores):
//! `from_local` truncates at `max_position_embeddings.min(512)` — exactly 512
//! for MiniLM — and the tokenizer's tokenize-time early-exit makes everything
//! past that cap invisible to the model: the embedding of a text cut to its
//! first 512 tokens is BIT-IDENTICAL to the embedding of the full text
//! (measured on a 781-token Chinese ops manual; 269 of 781 tokens, 34%,
//! dropped — all from the tail). The measured victim surface:
//! - English/mixed long documents: the vector arm loses the tail topic —
//!   the measured English tail-topic cosine fell 0.3482 (full text) →
//!   0.3169 (truncated). `embed` warns with the exact dropped-token count
//!   when this happens (one warn per truncated text; each memory is
//!   embedded once per write, so this cannot flood).
//! - Pure-Chinese long documents: NO measurable end-to-end damage — BM25/FTS
//!   index the full text regardless of the vector cap, and the Chinese
//!   cosine arm is [UNK]-noise anyway: a Chinese tail section embedded
//!   ALONE scores 0.1822 against its own topic query, below the 0.25
//!   `min_cosine` floor — the truncation loss is unobservable in the cosine
//!   channel because there was no Chinese signal there to lose.
//!
//! So the mitigation is observability for the English/mixed surface, not
//! chunking (chunking is deferred to the multilingual-model era, P2).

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
            .join(".engram/models/all-MiniLM-L6-v2");
        ensure_model("sentence-transformers/all-MiniLM-L6-v2", &dir).unwrap();
        let e =
            CandleBertEmbedder::from_local(&dir, "sentence-transformers/all-MiniLM-L6-v2").unwrap();
        let v = e.embed(&["hello world"]).unwrap();
        assert_eq!(v[0].len(), e.dim());
        let norm: f32 = v[0].iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-3,
            "must be L2-normalized, got {norm}"
        );
    }

    /// The 2026-12 P0 correction anchor, measured against the REAL model
    /// (all-MiniLM-L6-v2, 90 MB, cached in `~/.engram/models/`). With the
    /// corrected pipeline — padding disabled in `from_local`, real attention
    /// mask into `forward`, mean over valid tokens only — the English design
    /// priors that the `min_cosine = 0.25` floor was sized against hold
    /// again:
    /// - unrelated pair ≈ 0.0787 (well under the floor; the broken pipeline
    ///   measured 0.62+, which is why every query got top_k noise hits);
    /// - paraphrase pair ≈ 0.3687 (above the floor, so real paraphrase
    ///   matches survive it; broken pipeline 0.76).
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
            .join(".engram/models/all-MiniLM-L6-v2");
        ensure_model("sentence-transformers/all-MiniLM-L6-v2", &dir).unwrap();
        let e =
            CandleBertEmbedder::from_local(&dir, "sentence-transformers/all-MiniLM-L6-v2").unwrap();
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
            "corrected-pipeline anchors: unrelated {unrelated:.4} (measured 0.0787), \
             paraphrase {paraphrase:.4} (measured 0.3687)"
        );
        assert!(
            unrelated < 0.15,
            "unrelated pair must sit well under the 0.25 min_cosine floor \
             (measured 0.0787 on the corrected pipeline), got {unrelated}"
        );
        assert!(
            paraphrase > 0.30,
            "paraphrase pair must clear the 0.25 min_cosine floor \
             (measured 0.3687 on the corrected pipeline), got {paraphrase}"
        );
        assert!(
            paraphrase - unrelated > 0.15,
            "the paraphrase/unrelated separation must have recovered \
             (measured 0.29 corrected vs ~0.14 under the broken pipeline), \
             got {paraphrase} - {unrelated}"
        );
    }

    /// The 2026-12 layer-2 Chinese measurement, pinned (the S3-A evidence
    /// base). Real model, real embed path; the texts are the golden-corpus
    /// shapes verbatim — the two Chinese docs' embedding texts (failure =
    /// incident + "\n" + root_cause, episodic = summary + "\n" + content),
    /// the three Chinese golden queries — plus the three same-domain
    /// engineering sentences from the measurement itself and two English
    /// docs as the cross-language control. Measured band table
    /// (bit-identical across two runs and across build profiles):
    /// - 17 Chinese unrelated pairs (doc-doc, doc-query, query-query):
    ///   0.4536-0.6874 — EVERY one above the 0.25 `min_cosine` floor, so
    ///   the floor filters no Chinese noise at all;
    /// - "paraphrase" band [0.5369, 0.9052], strictly monotone in
    ///   surviving-character overlap (同/一/文 → 0.9052, one char → 0.7232,
    ///   zero chars → 0.5369) and OVERLAPPING the unrelated band — no
    ///   per-pair threshold separates them;
    /// - same-query inversion: q_verbatim's true target 0.7232 < the
    ///   cross-topic Chinese doc 0.7427;
    /// - cross-language pairs near-orthogonal (-0.03 / 0.13).
    ///
    /// These numbers are the rationale for
    /// `SemanticConfig::disable_cjk_vector_arm` +
    /// `fusion::CJK_VECTOR_ARM_DISABLE_RATIO`; if a future model/tokenizer
    /// change moves the bands, this fails loudly instead of letting the
    /// S3-A decision rot into folklore.
    #[test]
    #[ignore = "requires local model in ~/.engram/models; run manually with --features semantic"]
    fn corrected_pipeline_chinese_measure_bands() {
        let dir = dirs::home_dir()
            .unwrap()
            .join(".engram/models/all-MiniLM-L6-v2");
        ensure_model("sentence-transformers/all-MiniLM-L6-v2", &dir).unwrap();
        let e =
            CandleBertEmbedder::from_local(&dir, "sentence-transformers/all-MiniLM-L6-v2").unwrap();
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

        // ── The 17 measured Chinese unrelated pairs: every one ABOVE the
        // 0.25 floor and inside one narrow cluster ("unrelated ≈ 0.6" is
        // the shared-[UNK]-vector artifact, not semantics).
        let unrelated: [(&str, f32); 17] = [
            ("lock×u1", cosine(lock, u1)),
            ("lock×u2", cosine(lock, u2)),
            ("lock×u3", cosine(lock, u3)),
            ("backup-doc×u1", cosine(backup, u1)),
            ("backup-doc×u2", cosine(backup, u2)),
            ("backup-doc×u3", cosine(backup, u3)),
            ("u1×u2", cosine(u1, u2)),
            ("lock×backup-doc", cosine(lock, backup)),
            ("verbatim×u1", cosine(verbatim, u1)),
            ("verbatim×u2", cosine(verbatim, u2)),
            ("verbatim×u3", cosine(verbatim, u3)),
            ("para×u1", cosine(para, u1)),
            ("para×u2", cosine(para, u2)),
            ("para×u3", cosine(para, u3)),
            ("q-backup×u1", cosine(q_backup, u1)),
            ("q-backup×u2", cosine(q_backup, u2)),
            ("q-backup×u3", cosine(q_backup, u3)),
        ];
        let mut max_unrel = f32::MIN;
        for (label, c) in unrelated {
            println!("unrelated {label}: {c:.4}");
            assert!(
                c >= 0.40,
                "unrelated pair {label} = {c:.4} must sit WELL above the 0.25 min_cosine \
                 floor (measured band 0.4536-0.6874): a lower score means the shared-UNK \
                 artifact vanished — re-derive the floor and the S3-A decision"
            );
            assert!(
                c <= 0.72,
                "unrelated pair {label} = {c:.4} must stay inside the measured narrow \
                 cluster (measured max 0.6874): a higher score would make the floor even \
                 more powerless than measured — re-derive the S3-A decision"
            );
            max_unrel = max_unrel.max(c);
        }
        // Point anchor inside the band (the B1 measurement the module docs
        // and the fusion constants cite).
        let b1 = cosine(lock, u1);
        println!(
            "chinese unrelated band: [0.4536, {max_unrel:.4}] measured, anchor lock×u1 \
             {b1:.4} (measured 0.5925)"
        );
        assert!(
            (0.55..=0.65).contains(&b1),
            "the lock×unrelated anchor measured 0.5925, got {b1:.4}"
        );

        // ── The "paraphrase" band, strictly monotone in surviving-character
        // overlap: three shared chars (同/一/文) > one char (文) > zero
        // chars. The scores rank CHARACTER OVERLAP, not semantics.
        let para_three = cosine(lock, para); // 0.9052 measured
        let true_target = cosine(lock, verbatim); // 0.7232 measured
        let para_zero = cosine(backup, q_backup); // 0.5369 measured
        println!(
            "paraphrase bands: three-overlap {para_three:.4}, one-overlap {true_target:.4}, \
             zero-overlap {para_zero:.4} (measured 0.9052 / 0.7232 / 0.5369)"
        );
        assert!(
            para_three >= 0.85,
            "the three-overlap paraphrase pair measured 0.9052 — a near-perfect score \
             produced by a [UNK]-artifact arm, got {para_three:.4}"
        );
        assert!(
            (0.50..=0.58).contains(&para_zero),
            "the zero-overlap paraphrase pair measured 0.5369 — a TRUE paraphrase scoring \
             inside the unrelated band, got {para_zero:.4}"
        );
        assert!(
            para_three > true_target && true_target > para_zero,
            "scores must be strictly monotone in surviving-character overlap \
             (measured 0.9052 > 0.7232 > 0.5369), got {para_three:.4} / {true_target:.4} / \
             {para_zero:.4}"
        );
        assert!(
            para_zero < max_unrel,
            "the zero-overlap paraphrase ({para_zero:.4}) must land INSIDE the unrelated \
             band (max {max_unrel:.4}): the bands overlap, so no per-pair threshold can \
             separate them — the reason the Chinese-specific-`min_cosine` alternative \
             was rejected"
        );

        // ── The same-query inversion: q_verbatim's true target (the lock
        // doc) scores BELOW the cross-topic backup doc. Same query, two
        // documents — the arm does not carry ranking semantics here. (An
        // earlier wording of the module docs cited 0.5369 < 0.5925 as "the"
        // inversion; those numbers come from different query pairs. THIS is
        // the real same-query case.)
        let cross_topic = cosine(verbatim, backup);
        println!(
            "verbatim inversion: cross-topic {cross_topic:.4} > true target {true_target:.4} \
             (measured 0.7427 > 0.7232)"
        );
        assert!(
            cross_topic > true_target,
            "the verbatim inversion must hold (measured: true target 0.7232 < cross-topic \
             doc 0.7427), got cross-topic {cross_topic:.4} vs true target {true_target:.4}"
        );

        // ── Cross-language orthogonality: same-topic EN×CN pairs sit near
        // zero, far below the floor — the arm contributes no cross-language
        // recall, so disabling it for Chinese queries loses nothing.
        let d1 = cosine(lock, wal); // same topic (DB failure): -0.0323
        let d2 = cosine(q_backup, nightly); // same topic (backup): 0.1322
        println!("cross-language: lock×wal {d1:.4}, backup×nightly {d2:.4}");
        assert!(
            d1 <= 0.15 && d2 <= 0.15,
            "same-topic cross-language pairs must stay near-orthogonal (measured -0.0323 / \
             0.1322, all below the 0.25 floor), got {d1:.4} / {d2:.4}"
        );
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
            .join(".engram/models/all-MiniLM-L6-v2");
        ensure_model("sentence-transformers/all-MiniLM-L6-v2", &dir).unwrap();
        let e =
            CandleBertEmbedder::from_local(&dir, "sentence-transformers/all-MiniLM-L6-v2").unwrap();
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
