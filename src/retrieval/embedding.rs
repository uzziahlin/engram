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
//! Known residual limit (NOT fixable by floors/gates — needs a language
//! split, tracked separately): through this same corrected pipeline Chinese
//! text is still [UNK]-dominated (76-88% of tokens; every [UNK] shares one
//! vector), so Chinese unrelated pairs score 0.59-0.61 and a golden Chinese
//! query ranks its true target (cosine 0.5369) BELOW an unrelated Chinese
//! sentence (0.5925) — MiniLM's semantic ranking fails on Chinese, and the
//! Chinese cosine arm must be disabled/degraded at the query level rather
//! than re-tuned.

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
    device: Device,
    dim: usize,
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
            device,
            dim,
            model_id: model_id.to_string(),
        })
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
}
