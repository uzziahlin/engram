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
//! So the historical mitigation was observability (the dropped-token warning)
//! alone; 2026-12 slice-1 chunking REPLACED the silent truncation loss: texts
//! beyond the positional cap are now split into sentence-aligned chunks (see
//! `chunk_text`), each chunk embedded on its own and stored as its own
//! `memory_embeddings` row (schema v11, `chunk_idx`), with the fuse side
//! scoring a memory by its best chunk. The truncation warning below stays for
//! the direct-`embed` callers (and for the rare chunk whose boundary
//! re-tokenization would still overflow — which `chunk_text` verifies against
//! before emitting).
//!
//! 2026-12 slice-3 batching: `embed` now groups its input into chunks of
//! [`EMBED_BATCH`] (16), pads each chunk to the BATCH's longest sequence and
//! runs ONE forward per chunk, replacing the per-text batch=1 forward loop
//! (the measured reindex bottleneck: 38-42 rows/s on the bench corpus). The
//! P0 invariants are preserved by construction and pinned by the
//! `batch_pipeline_matches_single_text_semantics` equivalence lock (real
//! model, per-text cosine AND component max_abs_diff ≤ 2e-7 against the
//! v0.16.0 single-text pipeline kept verbatim in the tests; the accepted
//! drift is the measured gemm-level 1-2 ulp, max 1.3e-7):
//! - pad-to-batch-longest goes together with the MASKED mean (PAD hidden
//!   states are nonzero — they pass LayerNorm — so dividing by Smax or
//!   averaging them back in re-flattens every cosine into the P0 noise
//!   band);
//! - the explicit attention mask still rides into `forward` (candle's
//!   additive form `(1 - mask) * f32::MIN` gives every PAD column exactly
//!   zero softmax weight);
//! - the mean denominator is the row's real token count.
//!
//! Per-text failures (tokenize, or a forward that still fails after the
//! batch is retried at half size down to single texts) come back as EMPTY
//! vectors at their position — one bad text never poisons its batch. B=1
//! pads to its own length, i.e. no padding at all: `index`/`fuse` keep
//! their single-text calls with unchanged semantics.
//!
//! 2026-12 slice-4 length bucketing: within one `embed` call, Phase 2 now
//! forwards the successful encodings in STABLE token-length order (a sort
//! over an index array — the encodings never move, nothing is cloned), so
//! each [`EMBED_BATCH`] chunk pads to its own length neighborhood instead of
//! the call's global longest sequence: the attention cost is S² per batch
//! and a uniform short corpus was paying Babel-512 prices for it. The
//! stability requirement is load-bearing, not stylistic: equal-length texts
//! keep their input order, so an all-same-length corpus produces
//! byte-identical batches — and byte-identical vectors — to the unsorted
//! pipeline. The bucketing window is the whole `embed` call; `reindex` is
//! the caller that cares, and it now hands `embed` 256-row blocks (see
//! `embedding_service`) so the sort spans a wide window while each forward
//! stays at [`EMBED_BATCH`]. The maximal-pad-pressure shape this removes
//! from `embed`'s reach (one 512-token row dragging 15 short ones to Smax)
//! stays pinned by the direct `forward_padded_batch` pressure test below —
//! the sort would otherwise have silently retired that coverage.
//!
//! 2026-12 compute-backend platform asymmetry (deliberate): on macOS the
//! forward pass runs through the system Accelerate.framework — Cargo.toml's
//! target-specific declaration adds `candle-core/accelerate` (the framework
//! ships with the OS, so the binary stays self-contained and there are zero
//! dynamic dependencies). Measured off→on on the attribution probe: reindex
//! 32.4→58.6 rows/s (+81%), short-query latency 9.17→5.31 ms, zero
//! precision delta (the golden band is unchanged). Linux x86_64's
//! counterpart, candle's `mkl` feature, is NOT enabled: it pulls a
//! network-fetched, dynamically linked MKL that breaks the release binary's
//! self-contained, offline-friendly contract; `aarch64-linux` has no
//! candle backend at all. Linux/Windows therefore compile the exact same
//! accelerate-free candle-core as before — `cargo tree --target ... -e
//! features` is the check. The GGUF quantization route was measured and
//! FALSIFIED on 2026-12-11 (probe: Q8_0 at 0.23-0.35x of base f32 speed on
//! this model shape — candle's GGUF matmul path is unoptimized here; the
//! 3.8x disk/memory savings only pay off in air-gapped deployments), so
//! quantized inference is archived, not pursued.

use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config, DTYPE};
use std::path::Path;
use tokenizers::Tokenizer;

/// Produces fixed-dim, L2-normalized embeddings for text.
///
/// Failure contract (slice-3 batching): a per-text failure — tokenize, or a
/// forward pass that still fails after the batch is retried at half size
/// down to single texts — comes back as an EMPTY vector at that text's
/// position. One bad text never poisons its batch's other results; callers
/// treat empty rows as per-row failures (warn + count) and reserve `Err`
/// for structural errors.
pub trait EmbeddingProvider: Send + Sync {
    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;
    fn dim(&self) -> usize;
    fn model_id(&self) -> &str;

    /// Split `text` into embed-sized chunks (the slice-1 chunking contract).
    ///
    /// - A text within the provider's positional cap comes back as a SINGLE
    ///   element: the text VERBATIM. Callers then run the exact pre-chunking
    ///   pipeline (one `embed` of the whole text), which is what the
    ///   single-chunk equivalence lock (`batch_pipeline_matches_single_text_
    ///   semantics`, ≤ 2e-7) pins.
    /// - A longer text comes back as ≥ 2 chunks: a gapless byte partition of
    ///   the input (chunks concatenated == the text), each within the cap so
    ///   no chunk is silently truncated at tokenize time, sentence-aligned
    ///   where the tokenizer's offsets allow. Order is text order — chunk i
    ///   precedes chunk i+1, so `chunk_idx` in the vector store is the
    ///   document order.
    ///
    /// Default: the whole text as one chunk — correct for cap-less or stub
    /// providers; only the real BERT embedder overrides this.
    fn chunk_text(&self, text: &str) -> Vec<String> {
        vec![text.to_owned()]
    }
}

/// Max texts per forward pass. 16 is the throughput/memory balance: the
/// worst-case attention temporary is [B, heads, S, S] f32 ≈ 192 MB at
/// B=16 / S=512 (the positional cap every encode truncates at), and a
/// failed chunk degrades to half-size retries down to single texts rather
/// than erroring out. `embed` chunks larger inputs itself, in stable
/// token-length order (see the module docs); `reindex` feeds 256-row blocks
/// that this chunking then splits — the block, not the forward, is the
/// bucketing scope.
pub(crate) const EMBED_BATCH: usize = 16;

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
    /// Vocabulary id used to pad batch rows to the batch's longest sequence.
    /// Resolved from the vocab BY NAME, never hardcoded: this multilingual
    /// model's `<pad>` is id 1 (id 0 is `<s>`), so a hardcoded 0 would pad
    /// with the CLS token — an invisible P0-class defect (pad rows would
    /// carry CLS-like hidden states that only the masked mean keeps out).
    pad_id: u32,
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
        // `with_padding(None)` erased the tokenizer.json's built-in padding
        // config, so the batch pad id is re-resolved from the vocab by name
        // (see the `pad_id` field doc for why it must not be hardcoded 0).
        let pad_id = ["[PAD]", "<pad>"]
            .iter()
            .find_map(|t| tokenizer.token_to_id(t))
            .context("tokenizer vocab has no [PAD]/<pad> token to pad batches with")?;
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
            pad_id,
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

    /// Content-token capacity of ONE chunk: the positional cap minus the two
    /// special tokens. `encode(text, add_special_tokens=true)` truncates to
    /// `max_len` TOTAL ids — measured by `truncation_dropped_token_accounting`
    /// (encoded length == max_len, kept content == max_len − 2) — so a chunk
    /// of at most `max_len − 2` content tokens re-encodes to exactly `max_len`
    /// ids: at the cap, never past it.
    fn chunk_capacity(&self) -> usize {
        self.max_len.saturating_sub(2)
    }

    /// Slice-1 chunking (schema v11's write-side counterpart). See the trait
    /// method's contract; this implementation:
    ///
    /// 1. Fast path — one no-truncation tokenize of the whole text
    ///    (`length_tokenizer`, the same instance the truncation warning
    ///    uses). Within [`Self::chunk_capacity`] → the text VERBATIM as the
    ///    only chunk: the pre-chunking pipeline bit-for-bit.
    /// 2. PARAGRAPH-FIRST packing — blank-line paragraph boundaries are HARD
    ///    edges: paragraphs are greedily packed into windows of
    ///    [`Self::chunk_capacity`], but no chunk ever merges ACROSS a blank
    ///    line, and a paragraph larger than the window falls back to
    ///    sentence-aligned token windows INSIDE the paragraph.
    /// 3. Sentence-aligned windows — inside an oversized paragraph, token
    ///    windows of the capacity have their ends snapped BACK to the nearest
    ///    sentence boundary in the window's back half (never below half the
    ///    window: degenerate one-sentence-per-two-chunk splits would double
    ///    storage for nothing).
    /// 4. Verification — every emitted piece is re-tokenized (no truncation)
    ///    and accepted only when it still fits the capacity. Boundary
    ///    re-tokenization can in principle re-merge pieces differently than
    ///    the outer encoding assumed (a lost merge can only ADD pieces — the
    ///    risk is overflow, exactly what would silently truncate the chunk's
    ///    tail); a piece that overflows recurses on its own tokenization and
    ///    shrinks strictly. This upgrades "fits the cap" from hope to
    ///    guarantee: NO chunk can ever enter the tokenizer's truncation.
    ///
    /// Byte ranges are gapless at every level (paragraph ranges cover the
    /// text; chunk k+1 starts at chunk k's end; the last chunk runs to the
    /// text's end), so chunks concatenated == the input — no token lost,
    /// none duplicated.
    ///
    /// Why paragraphs are HARD edges (measured, not stylistic): the first
    /// real-model run showed the tail-dilution failure mode — a short tail
    /// section (a handful of sentences) merged into the last full window
    /// becomes ~10% of a 510-token chunk, and a tail-topic query's best-chunk
    /// cosine lands at 0.16, BELOW the 0.25 `min_cosine` floor: chunking
    /// existed, but the vector arm still could not vouch for the tail.
    /// Paragraph isolation puts the tail in its own chunk and the same
    /// probe measures 0.46. Sentence boundaries stay the preference WITHIN
    /// a paragraph; blank lines are where authors already declared "new
    /// topic here".
    ///
    /// Remaining strategy decisions, argued (the "first version takes the
    /// simple correct form" line):
    /// - NO overlap (stride == window): overlapping windows duplicate their
    ///   overlap into two chunks — double storage and double forwards for a
    ///   max-cosine scorer that gains nothing from near-identical duplicate
    ///   candidates (the same region cannot match the same query "more").
    ///   If measured recall someday argues for overlap, it is a one-line
    ///   change behind the window loop — deliberately not spent now.
    /// - The query side is NOT chunked: `fuse` embeds the query once and
    ///   scores it against every chunk of every candidate (max cosine).
    ///   Queries are short; a >cap query degrades to its prefix exactly as
    ///   it always did (its warning still fires via the embed path).
    fn chunk_windows(&self, text: &str, out: &mut Vec<String>) {
        let cap = self.chunk_capacity();
        let full = match self.length_tokenizer.encode(text, false) {
            Ok(enc) => enc,
            Err(_) => {
                // Defer to embed's per-text failure contract: emit the whole
                // text and let embed()'s tokenize fail that one position.
                out.push(text.to_owned());
                return;
            }
        };
        let n = full.get_ids().len();
        if n <= cap {
            // Fast path: the text VERBATIM (never a reconstructed substring —
            // the single-chunk equivalence lock holds only for the untouched
            // input).
            out.push(text.to_owned());
            return;
        }
        // Slow path: paragraph-first packing (see the doc — HARD blank-line
        // edges). `group_*` accumulates consecutive short paragraphs; a long
        // paragraph flushes the group and windows inside itself.
        let mut group_start = 0usize;
        let mut group_end = 0usize;
        let mut group_tokens = 0usize;
        let mut group_open = false;
        for (b0, b1) in paragraph_ranges(text) {
            let seg = &text[b0..b1];
            let seg_tokens = self
                .length_tokenizer
                .encode(seg, false)
                .map(|e| e.get_ids().len())
                .unwrap_or(0);
            if seg_tokens > cap {
                if group_open {
                    self.flush_group(text, group_start, group_end, cap, out);
                    group_open = false;
                }
                self.window_by_tokens(seg, out);
                continue;
            }
            if group_open && group_tokens + seg_tokens > cap {
                self.flush_group(text, group_start, group_end, cap, out);
                group_open = false;
            }
            if !group_open {
                group_start = b0;
                group_open = true;
            }
            group_end = b1;
            group_tokens += seg_tokens;
        }
        if group_open {
            self.flush_group(text, group_start, group_end, cap, out);
        }
    }

    /// Emit the accumulated byte range as one chunk, or — when boundary
    /// re-tokenization pushed it past the capacity (rare) — re-window it by
    /// its own tokenization ([`Self::chunk_windows`]; strictly smaller input,
    /// so the recursion terminates).
    fn flush_group(&self, text: &str, b0: usize, b1: usize, cap: usize, out: &mut Vec<String>) {
        let piece = &text[b0..b1];
        match self.length_tokenizer.encode(piece, false) {
            Ok(enc) if enc.get_ids().len() <= cap => out.push(piece.to_owned()),
            _ => self.chunk_windows(piece, out),
        }
    }

    /// Sentence-aligned token windows over one text KNOWN to exceed the
    /// capacity (the oversized-paragraph fallback). The caller picks the
    /// snap discipline; see [`Self::chunk_windows`] for the strategy notes.
    fn window_by_tokens(&self, text: &str, out: &mut Vec<String>) {
        let cap = self.chunk_capacity();
        let full = match self.length_tokenizer.encode(text, false) {
            Ok(enc) => enc,
            Err(_) => {
                out.push(text.to_owned());
                return;
            }
        };
        let n = full.get_ids().len();
        if n <= cap {
            out.push(text.to_owned());
            return;
        }
        let offsets = full.get_offsets();
        let mut start = 0usize;
        while start < n {
            let mut end = (start + cap).min(n);
            if end < n {
                // Snap the window's end back to the nearest sentence boundary
                // in the back half (chunk keeps ≥ half the window).
                let floor = start + cap / 2;
                for k in (floor + 1..=end).rev() {
                    if ends_sentence_before(text, offsets[k].0) {
                        end = k;
                        break;
                    }
                }
            }
            let b0 = if start == 0 {
                0
            } else {
                floor_to_char_boundary(text, offsets[start].0)
            };
            let b1 = if end == n {
                text.len()
            } else {
                floor_to_char_boundary(text, offsets[end].0)
            };
            let piece = &text[b0..b1];
            match self.length_tokenizer.encode(piece, false) {
                Ok(enc) if enc.get_ids().len() <= cap => out.push(piece.to_owned()),
                _ => {
                    // Boundary-effect overflow (rare): re-window THIS piece by
                    // its own tokenization — strictly smaller inputs, so the
                    // recursion terminates.
                    self.chunk_windows(piece, out);
                }
            }
            start = end;
        }
    }

    /// Forward-encode the tokenized encodings in [`EMBED_BATCH`] chunks.
    /// `pub(crate)` only so the reindex attribution probe (`retrieval::eval`)
    /// can time the forward pass DIRECTLY over pre-tokenized encodings —
    /// the decomposition table needs the forward cost isolated, not
    /// re-derived by subtraction from `embed`. Not part of any public API.
    ///
    /// A failed chunk (OOM etc.) is retried at HALF the batch size, recursively
    /// down to single texts, so one pathological text can never poison its
    /// batch: a text whose single-text forward still fails comes back as an
    /// EMPTY vector at its position (the same per-position failure contract
    /// as tokenize failures), never as an error for the whole call. The
    /// caller picks the order — `embed` passes its encodings length-sorted
    /// (via references, no reordering of the owned `Vec`) so each chunk pads
    /// to a same-length neighborhood; output positions mirror the input
    /// slice exactly.
    pub(crate) fn forward_with_batch_retry(
        &self,
        encs: &[&tokenizers::Encoding],
    ) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(encs.len());
        for chunk in encs.chunks(EMBED_BATCH) {
            out.extend(self.forward_chunk(chunk)?);
        }
        Ok(out)
    }

    fn forward_chunk(&self, encs: &[&tokenizers::Encoding]) -> Result<Vec<Vec<f32>>> {
        match self.forward_padded_batch(encs) {
            Ok(vectors) => Ok(vectors),
            Err(_) if encs.len() > 1 => {
                // Batch-level failure (most plausibly an OOM at this batch
                // size): split and retry each half, down to single texts.
                let mid = encs.len() / 2;
                let mut head = self.forward_chunk(&encs[..mid])?;
                head.extend(self.forward_chunk(&encs[mid..])?);
                Ok(head)
            }
            Err(e) => {
                tracing::warn!("embed forward failed for a single text: {e}");
                Ok(vec![Vec::new()])
            }
        }
    }

    /// One padded forward pass over a whole chunk: pad every row to the
    /// BATCH's longest sequence, then mean-pool each row over its VALID
    /// tokens only. B=1 pads to its own length — no padding, the exact
    /// tensor shape the pre-batch pipeline fed — so single-text callers
    /// (`index`, `fuse`) keep bit-comparable semantics.
    ///
    /// The two P0 constraints ride along unchanged:
    /// - the explicit attention mask keeps every PAD column at exactly-zero
    ///   softmax weight (candle builds the additive mask as
    ///   `(1 - mask) * f32::MIN` — PAD cannot attend into the real tokens
    ///   even though its own hidden states are computed);
    /// - the mean denominator is the row's real token count. PAD hidden
    ///   states are NOT zero (they pass LayerNorm), so dividing by the
    ///   padded length or averaging them in would re-flatten every cosine
    ///   into the P0 noise band — the per-row narrow below simply drops
    ///   them.
    fn forward_padded_batch(&self, encs: &[&tokenizers::Encoding]) -> Result<Vec<Vec<f32>>> {
        let seq = encs
            .iter()
            .map(|e| e.get_ids().len())
            .max()
            .context("empty encode batch")?;
        let mut ids_rows = Vec::with_capacity(encs.len());
        let mut mask_rows = Vec::with_capacity(encs.len());
        for enc in encs {
            let mut ids = enc.get_ids().to_vec();
            let mut mask: Vec<i64> = enc.get_attention_mask().iter().map(|m| *m as i64).collect();
            ids.resize(seq, self.pad_id);
            mask.resize(seq, 0); // every PAD column: attention weight exactly 0
            ids_rows.push(ids);
            mask_rows.push(mask);
        }
        let ids = Tensor::new(ids_rows, &self.device)?; // [B, seq]
        let type_ids = ids.zeros_like()?; // segment A everywhere (PAD included; masked out)
        let attention_mask = Tensor::new(mask_rows, &self.device)?; // [B, seq]
        let hidden = self.model.forward(&ids, &type_ids, Some(&attention_mask))?; // [B, seq, hidden]
        let mut out = Vec::with_capacity(encs.len());
        for (row, enc) in encs.iter().enumerate() {
            let valid = enc.get_ids().len();
            // Masked mean over the row's real tokens only: narrow to the
            // valid prefix and divide by its length (see the P0 notes above
            // for why the pad tail must not enter the average).
            let mean = hidden.get(row)?.narrow(0, 0, valid)?.sum(0)?; // [hidden]
            let v: Vec<f32> = (mean / valid as f64)?.to_vec1()?;
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            out.push(if norm > 0.0 {
                v.iter().map(|x| x / norm).collect()
            } else {
                v
            });
        }
        Ok(out)
    }
}

impl EmbeddingProvider for CandleBertEmbedder {
    fn chunk_text(&self, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        self.chunk_windows(text, &mut out);
        out
    }

    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        // Phase 1 — per-text tokenize, preserving the per-text truncation
        // warn (N1): overflowing is non-empty exactly when this encode was
        // truncated (content > max_len − 2 special tokens) — without this, a
        // long memory's tail would be dropped from the vector SILENTLY
        // (bit-identical to a 512-token prefix, see the module docs for the
        // measured victim surface). At most one warn per truncated text per
        // embed call. A tokenize failure fails ONLY its own position (empty
        // vector, see the trait's failure contract) — it must not poison the
        // batch's other texts.
        let mut tokenized: Vec<Option<tokenizers::Encoding>> = Vec::with_capacity(texts.len());
        for t in texts {
            match self.tokenizer.encode(*t, true) {
                Ok(enc) => {
                    if !enc.get_overflowing().is_empty() {
                        self.warn_truncation(t, &enc);
                    }
                    tokenized.push(Some(enc));
                }
                Err(e) => {
                    tracing::warn!("embed tokenize failed (one text encoded as empty): {e}");
                    tokenized.push(None);
                }
            }
        }
        // Phase 2 — batched forward over the successful encodings, results
        // written back position-for-position; failed positions stay empty.
        let mut ok = Vec::with_capacity(tokenized.len());
        let mut ok_pos = Vec::with_capacity(tokenized.len());
        for (i, enc) in tokenized.into_iter().enumerate() {
            if let Some(enc) = enc {
                ok.push(enc);
                ok_pos.push(i);
            }
        }
        // Length bucketing (slice-4): the forward runs over the encodings in
        // STABLY sorted token-length order, so each EMBED_BATCH chunk pads to
        // its own neighborhood's longest sequence instead of the call's
        // global longest — attention is S² per batch and a uniform short
        // corpus was paying 512-cap prices for it. The sort is over an index
        // array (the owned Encodings in `ok` never move; only references are
        // reordered — zero clones), and `sort_by` MUST stay a STABLE sort:
        // equal-length texts keep their input order, so an all-same-length
        // corpus produces byte-identical batches — and byte-identical
        // vectors — to the unsorted pipeline (sort_unstable_by would shuffle
        // ties and that guarantee would be gone).
        let mut idx: Vec<usize> = (0..ok.len()).collect();
        idx.sort_by(|&a, &b| ok[a].get_ids().len().cmp(&ok[b].get_ids().len()));
        let sorted: Vec<&tokenizers::Encoding> = idx.iter().map(|&j| &ok[j]).collect();
        let vectors = self.forward_with_batch_retry(&sorted)?;
        // Backfill: the j-th output vector belongs to ok[idx[j]], whose
        // original input position is ok_pos[idx[j]] — the existing ok_pos
        // mapping composed with the sort permutation. Failed positions were
        // never in `ok` and keep their empty vector.
        let mut out = vec![Vec::new(); texts.len()];
        for (j, vector) in idx.into_iter().zip(vectors) {
            out[ok_pos[j]] = vector;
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

/// Whether the byte position `pos` in `text` is a sentence boundary — the
/// chunk-window snap signal. A boundary is the token start right AFTER a
/// sentence end; the end is detected on the text before `pos` with trailing
/// spaces/tabs trimmed (a token after `"...end. Then"` starts at `Then`, with
/// the terminator one space back). Rules:
/// - a newline qualifies directly (log-style lines end without punctuation);
/// - unambiguous terminators (`。！？；!?;`) qualify;
/// - ASCII `.` qualifies only when it ends a WORD — the char before the dot
///   must not be a digit, so decimals and version numbers (`3.5`, `v0.18.0`)
///   never split mid-number even when a token boundary lands right after
///   the dot.
fn ends_sentence_before(text: &str, pos: usize) -> bool {
    let Some(head) = text.get(..pos) else {
        return false; // non-boundary offset (defensive): never snap here
    };
    let trimmed = head.trim_end_matches([' ', '\t']);
    if trimmed.ends_with('\n') {
        return true;
    }
    match trimmed.chars().next_back() {
        Some('。' | '！' | '？' | '；' | '!' | '?' | ';') => true,
        Some('.') => !trimmed[..trimmed.len() - '.'.len_utf8()]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_numeric()),
        _ => false,
    }
}

/// Byte ranges of the blank-line paragraphs of `text`: split points are
/// `\n\n` runs (v1 takes the strict two-newline form; blank lines padded
/// with spaces are a refinement, not needed by the corpora this serves).
/// The ranges are GAPLESS and cover the whole text — each paragraph keeps
/// its trailing newline, so concatenating the slices reproduces the input
/// (the gapless-partition guarantee of `chunk_windows` survives the
/// paragraph pass).
fn paragraph_ranges(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut ranges = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        if bytes[i] == b'\n' && bytes[i + 1] == b'\n' {
            ranges.push((start, i + 1)); // previous paragraph keeps the first \n
            start = i + 1; // next paragraph begins at the second \n
        }
        i += 1;
    }
    ranges.push((start, text.len()));
    ranges
}

/// Snap a byte offset DOWN to a char boundary. Tokenizer offsets are char
/// boundaries in practice; the floor only keeps a stray normalization
/// artifact from panicking a slice. Chunk k+1's start is computed from the
/// SAME offset as chunk k's end, so both floor identically and the partition
/// stays gapless.
fn floor_to_char_boundary(text: &str, mut pos: usize) -> usize {
    while pos > 0 && !text.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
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

    /// The chunk-window snap signal (pure text logic — CI-runnable, no
    /// model). Terminators snap (including across trailing spaces — the
    /// token AFTER a sentence starts at its first word); ASCII `.` only
    /// when it ends a word, not inside `3.5` / `v0.18.0`; newline always;
    /// any non-terminator position — including non-boundary offsets —
    /// never snaps.
    #[test]
    fn ends_sentence_before_terminators() {
        let t = "Nightly job ran. Then 3.5 seconds passed。Next\nline ends here";
        let p = |s: &str| t.find(s).unwrap();
        assert!(
            ends_sentence_before(t, p("Then")),
            "'.' + trailing space snaps"
        );
        assert!(
            !ends_sentence_before(t, p("seconds")),
            "'.' inside 3.5 must NOT snap"
        );
        assert!(ends_sentence_before(t, p("Next")), "'。' snaps");
        assert!(ends_sentence_before(t, p("line")), "'\\n' snaps");
        assert!(
            !ends_sentence_before(t, p("Nightly")),
            "word start is not a boundary"
        );
        assert!(
            !ends_sentence_before(t, p("here")),
            "no terminator before a plain word"
        );
        assert!(
            !ends_sentence_before(t, t.len()),
            "text end without a terminator"
        );
        // Version-number boundaries: a token edge right after the dot must
        // not snap mid-number.
        let v = "reindex ships in v0.18.0 now";
        let pv = v.find("now").unwrap();
        assert!(
            !ends_sentence_before(v, pv),
            "the '.' before '0' is a version dot, not a sentence end"
        );
        // Mid-character offset (defensive path): never snaps, never panics.
        let cjk = "数据库文件被锁死";
        let mid = 1usize; // inside the first CJK char's 3-byte UTF-8 sequence
        assert!(!ends_sentence_before(cjk, mid));
        assert_eq!(floor_to_char_boundary(cjk, mid), 0);
        assert_eq!(floor_to_char_boundary(cjk, 0), 0);
    }

    /// Paragraph ranges: gapless coverage (slices concatenated reproduce the
    /// input), blank-line edges honored, no blank line → single paragraph.
    #[test]
    fn paragraph_ranges_are_gapless_and_honor_blank_lines() {
        let t = "para one line 1\npara one line 2\n\npara two\n\npara three tail";
        let ranges = paragraph_ranges(t);
        let slices: Vec<&str> = ranges.iter().map(|(a, b)| &t[*a..*b]).collect();
        assert_eq!(slices.len(), 3, "two blank lines → three paragraphs");
        assert!(slices[0].starts_with("para one line 1"));
        assert!(slices[1].contains("para two"));
        assert!(slices[2].contains("para three tail"));
        // Gapless coverage: the slices concatenate to the input byte-for-byte.
        let joined: String = slices.concat();
        assert_eq!(joined, t);
        // A longer newline run still partitions gaplessly (empty middle
        // paragraphs are legal: they pack as zero tokens).
        let t3 = "a\n\n\nb";
        let slices3: Vec<&str> = paragraph_ranges(t3)
            .iter()
            .map(|(a, b)| &t3[*a..*b])
            .collect();
        assert_eq!(slices3.concat(), t3);
        // No blank line → exactly one paragraph spanning the whole text.
        let one = paragraph_ranges("single\nparagraph\nwith newlines");
        assert_eq!(one, vec![(0, "single\nparagraph\nwith newlines".len())]);
    }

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

    /// The v0.16.0 single-text pipeline, kept VERBATIM as the equivalence
    /// baseline for `batch_pipeline_matches_single_text_semantics` — the
    /// pre-batch `embed` body: batch=1 forward, no padding, mean over the
    /// sequence length (which IS the valid-token count when nothing is
    /// padded). Do not "modernize" it; its whole value is being the
    /// historical semantics the golden-set numbers were measured on.
    fn legacy_single_embed(e: &CandleBertEmbedder, text: &str) -> Result<Vec<f32>> {
        let enc = e.tokenizer.encode(text, true).map_err(anyhow::Error::msg)?;
        let ids = Tensor::new(enc.get_ids(), &e.device)?.unsqueeze(0)?; // [1, seq]
        let type_ids = ids.zeros_like()?;
        let attention_mask = Tensor::new(
            enc.get_attention_mask()
                .iter()
                .map(|m| *m as i64)
                .collect::<Vec<i64>>(),
            &e.device,
        )?
        .unsqueeze(0)?; // [1, seq]
        let n_tokens = ids.dim(1)?;
        let hidden = e.model.forward(&ids, &type_ids, Some(&attention_mask))?; // [1, seq, hidden]
        let mean = (hidden.sum(1)? / n_tokens as f64)?; // [1, hidden]
        let v: Vec<f32> = mean.squeeze(0)?.to_vec1()?;
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        Ok(if norm > 0.0 {
            v.iter().map(|x| x / norm).collect()
        } else {
            v
        })
    }

    /// The batch-vs-single EQUIVALENCE LOCK (slice-3 guard against a P0
    /// recurrence). The same text set runs through BOTH pipelines:
    /// - the production `embed` (batched: pad-to-batch-longest + additive
    ///   attention mask + masked mean over valid tokens), and
    /// - `legacy_single_embed` above, the v0.16.0 single-text semantics.
    ///
    /// The set is deliberately variable-length — an empty string ([CLS][SEP]
    /// only), short CJK/EN sentences, golden-corpus doc shapes, mid-length
    /// mixed-language texts and a >512-token text on the truncation path —
    /// and spans TWO chunks (18 texts > EMBED_BATCH), so the padded-batch
    /// math is exercised at every position of a full 16-row chunk padded to
    /// the long text's Smax AND in the 2-row remainder chunk. If masked mean
    /// ever regresses to a padded mean, or a PAD column attends again, the
    /// per-text cosine collapses by 0.1+ (the P0 signature) and the
    /// assertions below fail loudly; the accepted baseline drift is the
    /// measured gemm-level 1-2 ulp (max 1.3e-7), bounded at 2e-7.
    ///
    /// Slice-1 chunking note: this lock pins `embed()` itself, which does NOT
    /// chunk — chunking lives in `chunk_text` and its callers. A single-chunk
    /// (≤ capacity) text therefore rides this lock unchanged (same text in,
    /// same vector out), and the chunked path carries the same bound through
    /// `chunked_long_doc_splits_and_recalls_tail` below (per-chunk batch vs
    /// single ≤ 2e-7). The >512-token fixture here still exercises the
    /// truncation behavior — which now only DIRECT embed callers reach.
    #[test]
    #[ignore = "requires local model in ~/.engram/models; run manually with --features semantic"]
    fn batch_pipeline_matches_single_text_semantics() {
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
        // Position 0 on purpose: the >512-token text makes the WHOLE first
        // 16-row chunk pad to Smax = 512, the maximal-pressure masked-mean
        // case.
        let long = "The database file was locked by a concurrent writer and the WAL kept \
                    growing without bound during the nightly checkpoint window\n\
                    Every night the maintenance job backs up the whole database file and \
                    prunes the expired query logs past retention"
            .repeat(30);
        let texts: Vec<String> = vec![
            long,
            String::new(),
            "hello world".into(),
            "数据库文件被锁死".into(),
            "多进程写入时数据库文件被锁死\n多个进程同时打开同一个数据库文件，写锁互相阻塞".into(),
            "deploy pipeline builds images 每天凌晨自动构建镜像并推送到内部仓库".into(),
            "The database file and its WAL kept growing without bound over months of use\nArchived rows kept their FTS and embedding payload; WAL was never checkpointed".into(),
            "Nightly maintenance pass\nBack up the database Prune the query log past retention Consolidate duplicate memories Checkpoint the WAL".into(),
            "Login sessions expired immediately after the token rotation deploy\nThe rotation wrote new expiry timestamps in milliseconds while the validator read seconds".into(),
            "New contributor onboarding\nClone and build with cargo build Read the architecture section of the README".into(),
            "构建脚本把静态检查和单测分开跑，提交前必须全部通过".into(),
            "The license header check runs as a separate CI job before each release".into(),
            "Use SQLite with FTS5 as the memory store\nSQLite bundles BM25 via FTS5, needs no server or API keys".into(),
            "每晚维护任务\n备份整个数据库文件 清理过期的查询日志 合并重复的记忆条目".into(),
            "Combine lexical and vector hits by reciprocal rank\nRank-based merging is scale-blind".into(),
            "FTS5 search crashed when the query contained SQL keywords like UNIQUE".into(),
            "Vector cache reloads on PRAGMA data_version change\ncached embedding vectors are reloaded when another process commits".into(),
            // The remainder chunk (2 texts past EMBED_BATCH): mixed lengths,
            // no Smax outlier — the other padding extreme.
            "Refactored the auth module to token-based sessions\nReplaced cookie login state with signed bearer-token sessions".into(),
            "构建与测试流水线 separating static checks and unit tests is a merge gate".into(),
        ];
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let batch = e.embed(&refs).unwrap();
        assert_eq!(batch.len(), texts.len());
        let mut max_component_diff = 0f32;
        let mut max_cosine_gap = 0f64;
        for (i, t) in texts.iter().enumerate() {
            let single = legacy_single_embed(&e, t).unwrap();
            assert_eq!(single.len(), e.dim());
            assert_eq!(
                batch[i].len(),
                e.dim(),
                "row {i} must be a full-dim vector, not an empty failure marker"
            );
            // Direction lock: both vectors are re-normalized in f64 before
            // the dot. The STORED f32 vectors are only ~1-2 ulp short of
            // exactly unit (f32 norm + per-component f32 division), so their
            // raw dot deviates from 1 by up to ~2 ulp of the norm scale —
            // measured 4.6e-7, an artifact of the stored representation that
            // says nothing about the pipeline (it can even exceed 1). f64
            // re-normalization isolates the actual angle between the two
            // vectors: for the accepted 1-2 ulp component drift the angle is
            // ~1e-12, while a P0 recurrence (PAD rows averaged back in, or a
            // PAD column attending) collapses the cosine by 0.1+.
            let dot: f64 = batch[i]
                .iter()
                .zip(&single)
                .map(|(x, y)| (*x as f64) * (*y as f64))
                .sum();
            let norm_a: f64 = batch[i]
                .iter()
                .map(|x| (*x as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            let norm_b: f64 = single
                .iter()
                .map(|y| (*y as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            let cosine = dot / (norm_a * norm_b);
            let component: f32 = batch[i]
                .iter()
                .zip(&single)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            max_component_diff = max_component_diff.max(component);
            max_cosine_gap = max_cosine_gap.max((1.0 - cosine).abs());
            println!(
                "text {i} ({} chars): cosine {cosine:.9}, max component diff {component:.3e}",
                t.chars().count()
            );
        }
        println!(
            "equivalence lock: max component diff {max_component_diff:.3e} (≤ 2e-7), \
             max cosine gap {max_cosine_gap:.3e}"
        );
        assert!(
            max_component_diff <= 2e-7,
            "batch and single-text pipelines diverged beyond gemm-level ulp noise \
             (max {max_component_diff:.3e} > 2e-7): a masked-mean or attention-mask \
             regression is back — this is the P0 recurrence guard"
        );
        assert!(
            max_cosine_gap <= 2e-7,
            "batch vs single cosine drifted {max_cosine_gap:.3e} > 2e-7 (P0 recurrence guard)"
        );
    }

    /// High-pad-ratio PRESSURE lock on `forward_padded_batch` (slice-4
    /// coverage restore). `embed` now length-sorts its encodings before
    /// batching, so the old equivalence lock's worst case — a full 16-row
    /// chunk where every row pads to a 512-token row's Smax — can no longer
    /// arise THROUGH `embed` (the sort batches the long row with same-length
    /// neighbors instead). The maximal-pressure masked-mean path must stay
    /// locked regardless: this test bypasses `embed`'s sort and drives
    /// `forward_padded_batch` DIRECTLY with 1 × 512-token text + 15 short
    /// texts of mixed shape (empty, CJK, EN, golden-doc), the exact batch a
    /// pre-sort embed call built, and asserts every row against
    /// `legacy_single_embed` at the same 2e-7 bound. If masked mean ever
    /// regresses to a padded mean, or a PAD column attends, these rows
    /// collapse by 0.1+ and fail here exactly like the lock above.
    #[test]
    #[ignore = "requires local model in ~/.engram/models; run manually with --features semantic"]
    fn forward_padded_batch_high_pad_ratio_matches_single_text() {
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
        // Row 0: the 512-token cap text. Rows 1-15: short and varied. One
        // full EMBED_BATCH chunk, as a pre-sort `embed` call would have
        // received it.
        let long = "The database file was locked by a concurrent writer and the WAL kept \
                    growing without bound during the nightly checkpoint window\n\
                    Every night the maintenance job backs up the whole database file and \
                    prunes the expired query logs past retention"
            .repeat(30);
        let short_texts: [&str; 15] = [
            "",
            "hello world",
            "数据库文件被锁死",
            "多进程写入时数据库文件被锁死\n多个进程同时打开同一个数据库文件，写锁互相阻塞",
            "deploy pipeline builds images 每天凌晨自动构建镜像并推送到内部仓库",
            "The database file and its WAL kept growing without bound over months of use",
            "Nightly maintenance pass\nBack up the database Prune the query log past retention",
            "Login sessions expired immediately after the token rotation deploy",
            "New contributor onboarding\nClone and build with cargo build",
            "构建脚本把静态检查和单测分开跑，提交前必须全部通过",
            "The license header check runs as a separate CI job before each release",
            "Use SQLite with FTS5 as the memory store",
            "每晚维护任务\n备份整个数据库文件 清理过期的查询日志 合并重复的记忆条目",
            "Combine lexical and vector hits by reciprocal rank",
            "FTS5 search crashed when the query contained SQL keywords like UNIQUE",
        ];
        let mut all_texts: Vec<&str> = Vec::with_capacity(1 + short_texts.len());
        all_texts.push(&long);
        all_texts.extend_from_slice(&short_texts);

        let mut encs: Vec<tokenizers::Encoding> = Vec::with_capacity(all_texts.len());
        for t in &all_texts {
            encs.push(e.tokenizer.encode(*t, true).unwrap());
        }
        assert_eq!(
            encs[0].get_ids().len(),
            e.max_len,
            "pressure precondition: row 0 must sit exactly at the truncation cap"
        );
        // The batch must be pad-dominated or the lock proves nothing: with
        // the cap row at Smax and 15 short rows, ≥ 90% of all columns are PAD.
        let batch_len = encs.len();
        let smax = encs.iter().map(|enc| enc.get_ids().len()).max().unwrap();
        let total_valid: usize = encs.iter().map(|enc| enc.get_ids().len()).sum();
        let pad_ratio = 1.0 - total_valid as f64 / (batch_len * smax) as f64;
        println!("pressure batch: {batch_len} rows, Smax {smax}, pad ratio {pad_ratio:.3}");
        assert!(
            pad_ratio > 0.9,
            "the batch must be pad-dominated for this lock to mean anything, got {pad_ratio:.3}"
        );

        let refs: Vec<&tokenizers::Encoding> = encs.iter().collect();
        let batch = e.forward_padded_batch(&refs).unwrap();
        assert_eq!(batch.len(), batch_len);
        let mut max_component_diff = 0f32;
        let mut max_cosine_gap = 0f64;
        for (i, t) in all_texts.iter().enumerate() {
            let single = legacy_single_embed(&e, t).unwrap();
            assert_eq!(single.len(), e.dim());
            assert_eq!(
                batch[i].len(),
                e.dim(),
                "row {i} must be a full-dim vector, not an empty failure marker"
            );
            // Same f64 re-normalized angle as the lock above: isolates the
            // actual direction drift from the stored-f32 norm artifact.
            let dot: f64 = batch[i]
                .iter()
                .zip(&single)
                .map(|(x, y)| (*x as f64) * (*y as f64))
                .sum();
            let norm_a: f64 = batch[i]
                .iter()
                .map(|x| (*x as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            let norm_b: f64 = single
                .iter()
                .map(|y| (*y as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            let cosine = dot / (norm_a * norm_b);
            let component: f32 = batch[i]
                .iter()
                .zip(&single)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            max_component_diff = max_component_diff.max(component);
            max_cosine_gap = max_cosine_gap.max((1.0 - cosine).abs());
            println!(
                "row {i} ({} chars): cosine {cosine:.9}, max component diff {component:.3e}",
                t.chars().count()
            );
        }
        println!(
            "high-pad pressure lock: max component diff {max_component_diff:.3e} (≤ 2e-7), \
             max cosine gap {max_cosine_gap:.3e}"
        );
        assert!(
            max_component_diff <= 2e-7,
            "high-pad-ratio batch diverged from single-text beyond gemm-level ulp noise \
             (max {max_component_diff:.3e} > 2e-7): a masked-mean or attention-mask \
             regression is back under maximal padding — the P0 recurrence guard"
        );
        assert!(
            max_cosine_gap <= 2e-7,
            "high-pad-ratio batch vs single cosine drifted {max_cosine_gap:.3e} > 2e-7 \
             (P0 recurrence guard)"
        );
    }

    /// Slice-1 chunking lock, against the REAL tokenizer/model. Pins the five
    /// facts the schema-v11 write path stands on:
    ///
    /// 1. Fast path: a within-capacity text chunks to `[text]` VERBATIM —
    ///    the single-chunk contract the equivalence lock rides on.
    /// 2. A >cap text splits into ≥2 chunks and EVERY chunk re-verifies:
    ///    content tokens ≤ cap under the no-truncation tokenizer AND an
    ///    empty `overflowing` under the truncated one — no chunk can ever
    ///    silently lose its tail (the failure mode chunking exists to kill).
    /// 3. Chunks concatenated == the input: a gapless partition — no token
    ///    lost between windows, none duplicated (snap-back moves the boundary
    ///    earlier, never leaves a hole).
    /// 4. Each chunk's BATCHED vector matches the legacy single-text
    ///    pipeline at the equivalence-lock bound (≤ 2e-7) — chunking changed
    ///    WHAT gets embedded, not HOW.
    /// 5. Tail-recall contrast: the tail-topic query scores the BEST chunk
    ///    above the 0.25 `min_cosine` floor, while the whole-text TRUNCATED
    ///    vector (exactly v0.18.0's stored vector for this text) sits
    ///    unrelated-band below it — the measured truncation loss this slice
    ///    restores, asserted as a strict `best_chunk > truncated` gap plus
    ///    the floor. PARAGRAPH ISOLATION IS LOAD-BEARING here: the first
    ///    (sentence-window-only) implementation merged the short tail
    ///    section into the last full window — tail ≈ 10% of a 510-token
    ///    chunk — and the same query measured best-chunk 0.1637, BELOW the
    ///    floor. With blank-line paragraph edges the tail is its own chunk
    ///    (golden-corpus path measured 0.4620).
    ///
    /// The corpus shapes mirror the golden rows: an episodic-style ops log
    /// (English, sentence-per-line paragraphs) with a distinctive tail
    /// section, plus a pure-Chinese doc exercising the CJK terminator snap.
    #[test]
    #[ignore = "requires local model in ~/.engram/models; run manually with --features semantic"]
    fn chunked_long_doc_splits_and_recalls_tail() {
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

        // ── 1. fast path: single chunk, verbatim ──
        assert_eq!(
            e.chunk_text("hello world"),
            vec!["hello world".to_string()],
            "within-cap text must come back untouched (single-chunk equivalence)"
        );

        // ── English long doc: ops-log body + distinctive tail section ──
        // Paragraph-shaped like the golden row: a large steady-state body,
        // then a BLANK-LINE break before the tail section so paragraph-first
        // packing must isolate the tail.
        let mut text: String = (0..40)
            .map(|i| {
                format!(
                    "Operations log entry {i}: the ingest worker processed its batch and the \
                     commit cadence held steady across the fleet overnight."
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        text.push_str("\n\n");
        text.push_str(
            "Section 9: TLS certificate rotation automation.\n\
             The certificate rotation job renews the edge TLS certificates seven days before \
             expiry and writes the renewed pem file to the secret store.\n\
             Rotation alerts fire when the certificate check job cannot reach the ACME \
             endpoint twice in a row.",
        );

        let chunks = e.chunk_text(&text);
        assert!(
            chunks.len() >= 2,
            "a >cap text must split, got {} chunk(s)",
            chunks.len()
        );
        assert!(
            chunks
                .iter()
                .any(|c| c.contains("TLS certificate rotation")),
            "the tail section must own a chunk (paragraph isolation) — merged into a \
             full window it dilutes below the min_cosine floor (measured 0.1637)"
        );
        let cap = e.chunk_capacity();
        for (i, c) in chunks.iter().enumerate() {
            let enc = e.length_tokenizer.encode(c.as_str(), false).unwrap();
            assert!(
                enc.get_ids().len() <= cap,
                "chunk {i} exceeded the content capacity ({} > {cap})",
                enc.get_ids().len()
            );
            let trunc = e.tokenizer.encode(c.as_str(), true).unwrap();
            assert!(
                trunc.get_overflowing().is_empty(),
                "chunk {i} hit the tokenizer's truncation — its tail would vanish silently"
            );
            println!(
                "chunk {i}: {} chars, {} content tokens",
                c.chars().count(),
                enc.get_ids().len()
            );
        }
        assert_eq!(
            chunks.concat(),
            text,
            "chunks must be a gapless partition of the input"
        );

        // ── 4. per-chunk batch equivalence (the lock, extended to chunks) ──
        let refs: Vec<&str> = chunks.iter().map(String::as_str).collect();
        let batch = e.embed(&refs).unwrap();
        assert_eq!(batch.len(), chunks.len());
        for (i, c) in chunks.iter().enumerate() {
            let single = legacy_single_embed(&e, c.as_str()).unwrap();
            let diff: f32 = batch[i]
                .iter()
                .zip(&single)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff <= 2e-7,
                "chunk {i} batch vector diverged from the single-text pipeline \
                 ({diff:.3e} > 2e-7) — the equivalence lock does not cover the chunked path"
            );
        }

        // ── 5. tail-recall contrast ──
        const TAIL_QUERY: &str = "TLS certificate rotation automation renew expiry";
        let q = e.embed(&[TAIL_QUERY]).unwrap().remove(0);
        let cosine =
            |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() };
        for (i, v) in batch.iter().enumerate() {
            println!("chunk {i} cosine vs tail query: {:.4}", cosine(&q, v));
        }
        let best_chunk = batch.iter().map(|v| cosine(&q, v)).fold(f32::MIN, f32::max);
        // The v0.18.0 whole-text vector: embed still truncates its input at
        // the positional cap, so this IS the stored vector a pre-chunking
        // binary would have served for `text`.
        let truncated = e.embed(&[&text]).unwrap().remove(0);
        let whole_truncated = cosine(&q, &truncated);
        println!(
            "tail recall: best chunk {best_chunk:.4} vs whole-text truncated \
             {whole_truncated:.4} ({} chunks)",
            chunks.len()
        );
        assert!(
            best_chunk >= 0.25,
            "the tail-topic query's best-chunk cosine must clear the 0.25 min_cosine \
             floor — the vector arm must be able to vouch for the tail on its own \
             (golden-corpus path measured 0.4620 with paragraph isolation; merged-tail \
             measured 0.1637), got {best_chunk:.4}"
        );
        assert!(
            best_chunk > whole_truncated,
            "chunking must beat the truncated whole-text vector for tail content \
             (best chunk {best_chunk:.4} vs truncated {whole_truncated:.4}) — the truncation \
             loss this slice restores is gone"
        );

        // ── CJK variant: the '。'/newline snap through the real tokenizer ──
        let mut cjk_doc: String = (0..30)
            .map(|i| format!("{i} 号节点：采集任务按计划完成，检查点节奏保持稳定，无需人工介入。"))
            .collect::<Vec<_>>()
            .join("\n");
        cjk_doc.push_str("\n\n第九节：TLS 证书轮换自动化。证书轮换任务会在到期前七天自动续期。");
        let cjk_chunks = e.chunk_text(&cjk_doc);
        assert!(
            cjk_chunks.len() >= 2,
            "a >cap CJK text must split, got {} chunk(s)",
            cjk_chunks.len()
        );
        assert_eq!(
            cjk_chunks.concat(),
            cjk_doc,
            "CJK partition must be gapless"
        );
        for (i, c) in cjk_chunks.iter().enumerate() {
            let enc = e.length_tokenizer.encode(c.as_str(), false).unwrap();
            assert!(enc.get_ids().len() <= cap, "CJK chunk {i} exceeded the cap");
            let trunc = e.tokenizer.encode(c.as_str(), true).unwrap();
            assert!(
                trunc.get_overflowing().is_empty(),
                "CJK chunk {i} hit the tokenizer's truncation"
            );
        }
        println!(
            "cjk doc: {} chars → {} chunks",
            cjk_doc.chars().count(),
            cjk_chunks.len()
        );
    }
}
