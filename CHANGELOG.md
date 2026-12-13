# Changelog

All notable changes to engram are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.20.3] - 2026-12-13

### Changed
- **dirs 5.0.1 → 6.0.0**（Cargo.toml caret 范围修正）：公共 API 零增删改（19 个 pub fn，home_dir() 签名与全平台实现逐位一致——crates.io 源码包 diff 取证）；lock 去重收益（engram 与 hf-hub 0.5.0 的 dirs 引用合一至 6.0.0，冗余条目移除：dirs 5.0.1、dirs-sys 0.4.1 及其独占传递闭包 redox_users 0.4.6 / windows-sys 0.48.0 / windows-targets 0.48.5 与 7 个 windows_* 0.48.5 平台占位条目，共 12 条，其余依赖零变更）；engram 侧 19 处 dirs::home_dir() 用法零代码适配

## [0.20.2] - 2026-12-12

### Changed
- **reindex 收集段四段同构循环收拢为局部 `collect_pending!` 宏**（`embedding_service.rs`）：episodic/decision/failure/procedural 四段逐字同构 10 行循环参数化（差异点仅 `list_active_X` 方法名与 kind 字面量），`impl_memory_crud!` 宏族先例形态、不动模型层。零行为变化——四计数（total/embedded/skipped/failed）语义由 `reindex_backfills_then_recalls` 真模型四路径断言（embed/skip/force/dry-run）钉住；`eval.rs` 探针的同构收集循环不动（测量工具保持基线可复现）。新增第 5 种记忆类型的同步面从 ≥3 处收敛为 1 处。
- **`reindex_attribution_probe` 新增 mixed long-doc 语料段**（#[ignore] 测量工具扩展，print-only 无阈值）：200 短 + 56 长（LONGDOC_CONTENT 模板，>2000 字符占比 21.9% ≈ 真实库受害行形态），`seed_scale_corpus` 与 bench 基线零变化；混合段 tokenizer 复制 `from_local` 形态（512 truncation、禁 padding）避开 tokenizer.json 内置 128 truncation 的测量污染。输出追加 "mixed long-doc form" 段：forward/embed e2e/reindex e2e rows/s、**pad 比例 Σ(Smax−len)/Σlen**（分桶第二段收益上界的直接测量）与批组成统计（cap 触发数、Smax 序列）。
- **裁决数据（2026-12-12 实测）**：pad 比例 **0.093**（8953/96279 tokens over 30 batches）——长度分桶第二段（Smax 跳变切批/token 预算装箱）收益上界 ≈9.3%，非大杠杆；真正主导是长 chunk 真实 token 的注意力 S² 计算（mixed 段 forward 83.3 ms/flatten-row vs 短文段 7.5，reindex 6.1 vs 131.9 rows/s），分桶无法回收该部分；Smax 序列显示长文端一阶段排序已近最优（同长扎堆）、cap 触发 0 次。**「长度分桶第二段」正式证伪销档**（探针输出在案可复查）。

### Fixed
- 探针测量口径修正（随 b 顺带）：`LONGDOC_CONTENT` 实测每行 ≈2300+ tokens（chunk 产出 5 chunks），与既有注释「≈800/≈1500 tokens」均不符——本次未动注释正文，实测数字以探针输出为准（两处陈旧注释待下批刷新）。

## [0.20.1] - 2026-12-12

### Changed
- **MCP list_tools 的 25 个工具 inputSchema 由 `*Input` struct 单一事实源生成**（schemars 1.2.3）——`server.rs` 手写 JSON 与 Input struct 的双事实源漂移风险面（设计文档 §2.2 认定的「加一个工具 6 处同步」成本）消掉第⑤处手写形态。生成形态经归一管线与手写**逐工具全等**（快照测试 26 工具双向覆盖 + 共享 struct 一致性断言）：根级 $schema/$defs/title/description 剥离、字段 format/title/default/minimum/maximum 归一、serde default 镜像经 x-default 机制显式声明后改名恢复、Option 的 nullable 合并、enum 走 extend 注入避免 anyOf/$ref（0.8 PoC 客户端兼容教训）。`update_memory` 为唯一手写例外（patch 字段经 serde(flatten) 进自由 Map 无 derive 来源，双重防漂移：例外注释 + 快照锁定）。MCP 协议输出零变化（集成 165 断言全过）；新依赖 schemars 1.2.3（MSRV 1.85+ 兼容，deny 四项 ok）。


## [0.20.0] - 2026-12-11

> macOS performance: the system Accelerate framework backend (candle's `accelerate` feature) — reindex **74-76 → 122-124 rows/s (+65%)**, fused query latency nearly halved (8.6-18.4 → 4.5-9.7 ms), zero precision loss (golden band unchanged), zero new dynamic dependencies. Plus the int8-quantization prerequisite officially falsified and archived.

### Added
- **macOS Accelerate backend** (target-specific `candle-core/accelerate` under `cfg(target_os = "macos")`): the system BLAS framework ships with the OS — zero dynamic dependencies, zero precision loss. Feature unification semantics documented at the declaration site (the target-specific section upgrades the same candle-core instance candle-transformers depends on, ONLY when the build target matches). Verified by a four-way evidence chain: `Compiling accelerate-src` build log + `otool -L` linking Accelerate.framework + `cargo tree -e features` showing the feature ONLY on darwin targets (Linux/Windows trees byte-identical to HEAD) + throughput numbers. Linux x86_64's counterpart (`mkl`) conflicts with the self-contained principle and is deliberately not enabled; aarch64-linux has no counterpart — platform asymmetry documented in README/ARCHITECTURE-adjacent docs.
- **Measured before/after (same machine, same session)**: 1120-row reindex 66-69 → 122.6-122.8 rows/s; 10 000-row 62.1 → 110.7 rows/s; fused query medians 4.5/5.6/9.7 ms (vs 8.6-18.4). Golden band 27 cases mrr 0.9222 in [0.89, 0.93] — accelerate's zero-precision-loss confirmed. Intel mac verified too (cross-compile builds and links Accelerate).
- **Attribution probe extended** with the accelerate口径 (compile-time backend state line: macOS = on, other platforms = N/A with reasons).

### Changed
- **int8-quantization prerequisite officially falsified and archived**: the candle 0.10.2 GGUF path measured Q8_0 at 0.23-0.35x speed (SLOWER — candle's QMatMul is a per-column vec_dot without tiling, loses to the gemm crate's optimized GEMM; "weight-streaming-bound" doesn't hold for a 384-dim model whose largest weight matrix is 2.36 MB and stays cache-resident; K-quants are disabled by the 384-dim block size; Q4_0 breaks precision at cos min 0.969). Quantization's remaining value is disk/memory 3.8x for air-gapped users only — archived in the embedding module docs, not pursued. The probe artifacts (/tmp/quant-probe methodology) and the分层 tolerance framework design notes are preserved in the round archive.


## [0.19.0] - 2026-12-11

> Chunking (the P2-era leftover, slice 1): texts longer than the model's positional cap now store one vector per chunk instead of a truncated prefix — **66 real-library rows that were recall-invisible at their tails become retrievable** (recall@10 55→62, top3 36→58, miss 11→4 in a same-DB before/after experiment). Plus the performance-attribution correction probe (v0.18.0's "tokenize/upsert floor" attribution was a measurement error).

### Added
- **schema v11**: `memory_embeddings` gains the chunk dimension — primary key `(memory_id, memory_type, chunk_idx)` via a single-IMMEDIATE-transaction table rebuild (the old `(memory_id, memory_type)` key guarantees at most one row per memory, so `chunk_idx = 0` backfill cannot collide; idempotent by column probe). Fresh DDL mirror + migration test.
- **Chunked embedding**: `EmbeddingProvider::chunk_text` (default = verbatim single chunk, so short texts keep bit-equivalent vectors — the equivalence lock passes unchanged); the BERT embedder implements **paragraph-hard-boundary greedy packing + in-paragraph sentence windows + per-chunk pre-flight verification** (a chunk never enters the tokenizer truncation, verified by empty-overflowing assertion; chunks concatenate back to the original text — gapless). The paragraph hard boundary is a measured design fix: sentence-only windows diluted short tail sections into full windows (best-chunk cosine 0.1637, below the 0.25 floor); paragraph packing restores it to 0.8362.
- **Chunk-aware fusion**: `top_k_max_cosine` — a memory matches if ANY of its chunks matches (max over chunk cosines), first-seen stable tie-break; `min_cosine` semantics become chunk-level (documented in config; single-chunk behavior is bit-equivalent, the semantics only relax for texts that were previously truncated). BM25 full-text indexing unchanged.
- **Golden corpus long-doc case** `longdoc-tail-recall` (≈1500-token doc, tail-section query): tail content rank 1 under chunking. Golden set 26→27 cases; MRR band re-derived 0.89-0.93 (measured 0.8975).
- **`reindex_attribution_probe`** (`#[ignore]`, print-only): solidifies the attribution methodology — tokenize (encode_batch 2.29x vs per-row) / upsert (single-transaction 5.4x vs per-row) / forward / e2e decomposition. **Attribution correction for v0.18.0**: forward is ≈13.14 ms/row = **99% of end-to-end**; the v0.18.0 CHANGELOG claim of a "tokenize/upsert floor ≈8.4 ms/row (45%)" was a measurement error (real floor ≈0.05 ms/row, 0.3%) — a tokenize/upsert optimization slice would have been worthless, and this probe prevents re-deriving that from the wrong baseline.

### Fixed
- Real-library before/after experiment (isolated copy of the real DB, v0.18.0 vs new binary): **recall@10 55→62, top3 36→58, miss 11→4 across the 66 >2000-char episodic rows**; 828 tail-chunk vector rows landed, failed=0. (4 rows softened 1→4/7→MISS — vector-arm candidate competition, listed in the experiment notes.)


## [0.18.0] - 2026-12-10

> Performance baseline slice 4: length-bucketed batching — the measured second lever from v0.17.0. Reindex throughput 46-52 → 74-76 rows/s (1.5-1.6x), with an honest note on where the remaining headroom lives.

### Changed
- **embed() stable-sorts encodings by token length** before batching: short texts stop paying 512-cap attention prices for long neighbors — the pad-to-batch-longest waste (≈56% on uniform 9-length-tier corpora) drops below 20%. The implementation is an index-array **stable sort** (the owned Encodings never move, zero clones), composed with the existing ok_pos mapping for backfill; **stable sort is load-bearing** — equal-length texts keep their input order so an all-same-length corpus produces byte-identical batches and vectors (sort_unstable would break that guarantee).
- **reindex feeds 256-row blocks** (REINDEX_BLOCK) instead of 16-row chunks: the sort window becomes block-wide 256 rows (≈1 MB, sort quality essentially global) while embed internally still chunks at EMBED_BATCH=16. Skip/dry_run semantics and per-row report counting preserved row-for-row.
- **Throughput, measured**: 1120-row reindex 46-52 → 74.4-76.0 rows/s (1.5-1.6x, two independent runs); 10 000-row 67.7-70.5 rows/s. Below the 85-130 prediction band, and the probe data explains why: the non-forward floor (tokenize + collect + SQLite upsert ≈ 8.4 ms/row) is ~45% of end-to-end time on this corpus of short formulaic texts — the prediction assumed forward ≈ 100% share. The predicted 2.4x/row forward-share improvement is real; length-bucket sorting captured the part of it that is reachable end-to-end. The remaining lever is the tokenize/upsert floor (a separate optimization).

### Security
- **High-pad-ratio pressure lock added**: the equivalence-lock fixture's extreme case (a 16-row chunk all padded to Smax=512) becomes unreachable after embed-internal sorting reorders the fixture — a new direct-call pressure test (1×512-token + 15 short texts, pad ratio 0.907) locks masked-mean correctness at ≤2e-7 (measured 1.192e-7, cosine gap 1.8e-13). The embed-path equivalence lock still passes (1.006e-7).
- Golden band re-run: MRR 0.9192 ×2 in the [0.89, 0.92] band; ndcg drifted 0.9083→0.9275 (improvement direction, 1-2 ulp batch-composition change — the band does not pin ndcg).


## [0.17.0] - 2026-12-10

> Performance baseline slice 3: batched embed — reindex throughput 38-42 → 46-52 rows/s, plus a monitoring-regime change for the golden-rank baseline (the digit-for-digit era ends).

### Changed
- **Batched embed** (`EMBED_BATCH = 16`): `embed()` now groups texts — pad-to-batch-longest, a single forward with the explicit additive attention mask (PAD softmax weight exactly 0), row-wise narrow masked mean (the P0 constraints' batch equivalents — a naive sum/Smax would be the recurrence); `pad_id` is resolved from the vocab **by name** (this model's `<pad>` is 1, not 0 — hardcoding 0 would use CLS as PAD); per-position failure contract (tokenize/forward failures return that position's zero vector — batch-halving retry on forward failure, never poisoning the batch); reindex collects then embeds in batches (skip/dry_run semantics preserved row-for-row); index/fuse single-query calls unchanged; storage layer untouched.
- **Throughput, honestly**: 1120-row reindex 41→52 rows/s (1.25x), 10 000-row 38.4→46.7 rows/s (1.19-1.21x) — below the 3-6x expectation, and the probe data explains why: same-length batches reach 2.4x/row (the batching mechanism is healthy) but variable-length batches lose the gain to pad-to-longest's attention S² growth (corpus shape ≈1.8x Smax/mean). Length-bucket sorting is the measured second lever, deliberately out of this slice. Fused query latency unchanged; needle top-1 sentinel intact.

### Monitoring regime change
- **Golden-rank baseline re-pinned: the digit-for-digit era ends.** The real-model f32 accumulation is **run-context dependent** — same machine, same day: single-test-filter context measures MRR 0.9192, full-suite context measures 0.8936 (ndcg 0.9083 / hit@3 0.9231 identical in both; the feature-set dimension is one observed context variable). The rayon gemm partitioning varies with execution context (mechanism TBD, semantics unaffected — the ≤1 ulp equivalence lock is the proof). One borderline case (cjk-paraphrase-backup) re-pinned to rank ≤3 with documented re-open conditions (>3, any other case failing, or MRR leaving the 0.89-0.92 band → investigation reopens); the four-version 0.9192 record is preserved in the eval.rs MRR table.

### Security
- **Equivalence lock test** (real model, #[ignore]): batched vs legacy single-text pipeline component max_abs_diff 1.006e-7 (≈1 ulp, ≤2e-7 asserted), f64-renormalized angle gap 1.5e-13 — the P0-recurrence guard (a masked-mean error would show 0.1+ immediately).


## [0.16.0] - 2026-12-10

> Performance baseline slice 2: machine-readable `--json` output + the semantic dimensions (model-load / reindex throughput / fused-vs-BM25 latency) — completing the offline benchmark harness started in v0.15.0.

### Added
- **`engram bench --json`**: the report is now machine-readable on stdout — `engram-bench-v1` schema (epoch timestamp, build version/profile/features, tier, seed throughput, per-query latency, consolidation per-kind timings, semantic block), timings unified in milliseconds; unknown flags still fail-loud and there is deliberately no `--out` file flag (stdout redirection per the init-discipline).
- **Semantic dimensions in bench** (`--features semantic` + local model; **graceful degradation** — when the model can't load, a stderr warning explains and the BM25-only numbers still stand with `semantic: null`): model-load timing is measured **separately from inference** via an explicit warm step (`search_core`'s own `is_active()` check would otherwise fold the 0.35–5 s model load into the first warmup — the naive "baseline first, warm later" ordering was measured to contaminate the BM25 baseline through the empty-vector-arm fuse path, so the harness runs dual connections with the baseline provider hard-disabled); reindex throughput timed around the full embedding pass; fused-vs-BM25 comparison columns in the same table with the needle top-1 sentinel preserved. First measured baselines (release, 1120-row tier, two independent runs): model load 0.35–1.0 s; reindex 1120 rows 26.6–29.8 s (**38–42 rows/s — the batch-1 embed path is now a measured structural bottleneck** and the natural next optimization); fused latency 8.6–18.1 ms vs BM25 0.4–1.8 ms. An `#[ignore]` 8-row smoke test locks the full chain (seed → warm → reindex → fused query, needle top-1 asserted) without asserting timings.

### Fixed
- CONTRIBUTING.md MSRV drift ("Rust 1.75+" → "1.89+", the v0.14.0-era value).

## [0.15.0] - 2026-12-09

> Performance baseline slice 1: the `engram bench` subcommand (offline, CI-gate-free timing harness) + `init` fail-loud.

### Added
- **`engram bench [rows]`**: seeds the scale corpus (default 1120 rows, optional amplified tier e.g. `bench 10000`) into an isolated temp DB and prints a median-of-5 timing table (1 untimed warmup, std Instant, no statistical assertions — deliberately flake-proof): retrieval latency of three representative queries through the full BM25 search pipeline, and per-kind consolidation dry-run (`plan_for_kind`) timing — the acceptance meter for roadmap 3.3's "10k rows in seconds" (first baseline: 10 000-row plan totals ≈ 9 ms). Output honestly annotates the build profile (release timings are the representative ones; debug builds warn on stderr). First measured baselines: seed 1120 rows ≈ 86–110 ms; top-3 query medians 0.4–1.8 ms (1120 rows) / 1.0–5.5 ms (10 000 rows); consolidation dry-run ≈ 1 ms / ≈ 9 ms respectively. `seed_scale_corpus` moved to `pub(crate)` with a `rows` parameter, shared by the bench and the existing scale tests (default-tier behavior byte-identical).

### Fixed
- **`engram init` is now fail-loud on arguments**: previously `init(_args)` silently ignored every flag — `init --data-dir /tmp/x` built the DB at the configured/default path while the user believed the flag took effect (misleading-UX class). Any non-empty argument now errors out naming the received args and the config path; the DB-creating core is split into `init_impl(config)` so tests exercise it against explicit temp configs and never touch the real HOME.

## [0.14.1] - 2026-12-08

### Changed
- **chrono → jiff 1.1 migration** — closes the RUSTSEC-2026-0543 (chrono unmaintained) ignore, the last self-owned unmaintained entry in deny.toml. 38 call sites moved from `Utc::now().timestamp()` to `Timestamp::now().as_second()` (epoch-second semantics unchanged; backup filename stamps deliberately stay on `Timestamp::now()`, not `Zoned::now()`, so no local-timezone variable enters names); the three formatting sites adapted to jiff's `Result`-returning `from_second` with the bare-number fallback kept identical, plus two new boundary tests (epoch 0 → "1970-01-01"; out-of-range → bare number). `created_at` remains an i64 epoch second everywhere — storage schema, MCP responses, and all external output byte-for-byte unchanged. Golden-set real-model baseline re-run: **MRR 0.9192, digit-for-digit identical** to the v0.14.0 record. The deny.toml ignore is removed with its re-check condition documented in place (re-add if chrono is ever re-introduced); the design doc's dependency list updated.

## [0.14.0] - 2026-12-07

> **Dependency milestone: rusqlite 0.41 / bundled SQLite 3.54.1 / MSRV 1.89** — closes the RUSTSEC-2026-0459 ignore that v0.13.1 queued as a separate batch.

### Changed
- **rusqlite 0.31 → 0.41.1, r2d2_sqlite 0.24 → 0.36.0, `libsqlite3-sys` → 0.39.1 (bundled SQLite 3.54.1)** — the RUSTSEC-2026-0459 patched line; the deny.toml ignore is removed with its re-check condition documented in place (re-add if `libsqlite3-sys` ever regresses below 0.39). The API migration measured at seven mechanical `limit as i64` parameter bindings (rusqlite 0.32 removed the `usize` `ToSql` impl), matching the repo's existing precedent — zero semantic change.
- **MSRV 1.85 → 1.89** (rusqlite 0.41 declares 1.89): Cargo.toml `rust-version`, the CI msrv matrix, and the README badge/text all updated.
- **Golden-set real-model baseline re-run after the SQLite 3.53 → 3.54 bump: MRR 0.9192 / NDCG 0.9275 / hit@3 0.9231 — digit-for-digit identical** to the v0.13.0 record (26 cases): the batch's only behavioral risk surface measured zero drift. Full verification chain green (check/clippy/test/test-features/deny four-ok/release build/black-box 165 PASS).

### Security
- **`serde_json` 1.0.157** (lockfile): RUSTSEC-2026-0649 (RawValue deserialization skips JSON validation) / RUSTSEC-2026-0650 (stack overflow on untrusted input) — the advisory-db refresh landed mid-batch; fixed at the lockfile level per the v0.13.1 hygiene practice, no ignore entries needed.

## [0.13.3] - 2026-12-07

### Fixed
- **Supply-chain audit job green again (follow-up to 0.13.2)**: the v0.13.2 audit fix misdiagnosed the mechanism. The real one: `cargo-deny-action@v2` composes the final CLI as `<arguments> <command>` and silently appends its DEFAULT command (`check`) after the arguments — so `check` inside the arguments string duplicated into `[WHICH]` ("invalid value 'check'", the 0.13.0-era failure), while dropping it left a section name in the required `<COMMAND>` position ("unrecognized subcommand 'advisories'", 0.13.2's failure). The invocation is now `command: check` + `arguments: --all-features` — verified locally against the exact composed form (advisories/bans/licenses/sources all ok).

### Security
- **License allowlist completes its first-ever real run** (all previous runs crashed before reaching the checks): two ecosystem-conventional licenses on transitive deps are now explicitly allowed with rationale — MPL-2.0 (`option-ext` via dirs→hf-hub; weak file-level copyleft, standard Rust-ecosystem allowlist item) and CDLA-Permissive-2.0 (`webpki-roots`/`webpki-root-certs`, the Mozilla root-store data license rustls projects routinely allow). Zero product code change.

## [0.13.2] - 2026-12-06

### Fixed
- **CI Test job green again (environment-drift fix, no product change)**: two long-standing main-CI-only failures, both caused by CI environment updates and unrelated to any code diff —
  1. **Supply-chain audit**: the cargo-deny CLI installed by `cargo-deny-action@v2` dropped/repurposed the `check` subcommand (`invalid value 'check' for '[WHICH]...'`), so `arguments: --all-features check advisories licenses bans` stopped parsing. The check sections are now passed directly (`--all-features advisories licenses bans`).
  2. **Test (integration step)**: the black-box suite's 2.5A ingests commits from `$REPO_ROOT` — actions/checkout's default **shallow clone** (depth=1) makes the git collector's revwalk fail (`An object with id … could not be found`), and the non-JSON error text crashed the suite's `jq` parse (exit 5). The Test job now checks out with `fetch-depth: 0` (full history is what "ingest from the real repo" semantically needs), and the suite's 2.5A `jq` call no longer aborts under `set -e` — a non-JSON tool text now lands in the assertion's `actual=` instead of killing the job.

## [0.13.1] - 2026-12-05

### Security
- **Dependency hygiene batch** — the RustSec advisory-DB update hit 19 advisories on the existing tree (no code change in this release; lockfile/manifests only). Fixed at the lockfile level: `anyhow` 1.0.105 (RUSTSEC-2026-0190), `crossbeam-epoch` 0.9.21 (RUSTSEC-2026-0204), `h2` 0.4.21 (RUSTSEC-2026-0258), `rustls` 0.23.48 (RUSTSEC-2026-0285/0346/0348/0349), `url` 2.5.9 (RUSTSEC-2026-0592), `webpki-roots`/`webpki-root-certs` 1.0.12 (RUSTSEC-2026-0381/0383), `zstd` 0.13.6 / `zstd-safe` 7.4.2 / `zstd-sys` 2.2.0 (RUSTSEC-2026-0391/0398/0403/0410).
- **`deny.toml` ignores with rationale (12)**: unmaintained ×3 (chrono — direct dep, jiff migration queued as its own batch; fxhash via jieba-rs; paste via gemm/candle); zip ×8 (the ≥9.0 fix is blocked by candle-core's `^7` version req — follows candle upstream; engram never calls zip itself); libsqlite3-sys bundled-SQLite <3.54.0 (RUSTSEC-2026-0459 — local-only attack vector requiring the victim to open an attacker-crafted `db`+`-wal` pair, outside the single-user local-first threat model; the fix needs rusqlite 0.41 + MSRV 1.89 and is queued as a separate batch).

## [0.13.0] - 2026-12-05

> **P2 complete — the semantic arm's default embedding model switches to the multilingual MiniLM** (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`), repairing the Chinese vector arm end to end and adding cross-language recall. Upgrading requires a full `engram reindex` (existing vectors were produced by the old model).

### Changed
- **Default model → multilingual MiniLM (P2 slice 1)**: Chinese UNK rate 75.8–87.5% → **0%** (the old model's tokenizer shattered Chinese text into `<unk>`); the Chinese verbatim inversion FIXED (true target 0.7467 > cross-topic 0.4347); the Chinese paraphrase band becomes a real signal (0.7242–0.7667, no longer overlapping the unrelated band); cross-language (CN query × EN doc) recall appears for the first time (0.4887 / 0.5479, previously near-orthogonal); English anchors improve too (unrelated 0.1273 < 0.15, separation 0.29 → 0.41). All bands re-pinned by `#[ignore]` anchor tests.
- **`min_cosine` floor recalibration DECIDED: stays 0.25 (P2 slice 2)**: the new English doc-level measurement anchor found the raise-to-0.38 criterion failing — a same-register unrelated outlier (auth-refactor×nightly 0.4668) overlaps the weak-true band (0.4279–0.5620) with no separating threshold, so raising the floor would trade known noise leakage for dropping measured weak-true pairs; the real-model golden rank baseline (26 cases, MRR 0.9192) confirms the 0.25 floor drops nothing.
- **`disable_cjk_vector_arm` default re-decision LANDED: stays `None` (P2 slice 2)**: the three MiniLM-era indictments (fake-high paraphrase band, verbatim inversion, zero cross-language recall) are all overturned by the multilingual model — with the arm now carrying real signal, disabling it would lose recall instead of filtering noise. Opt-in semantics unchanged; the flip trigger (pure-Chinese fused top-k measurably degrading vs BM25-only on the standing baseline) is documented on both the config field and the fusion constant.
- **`cjk_bm25_arm_gate` 0.45 confirmed model-independent (P2 slice 2)**: the gate is measured on BM25 calibrated relevance under both tokenizers — a lexical quantity that never touches the embedding model; switching `semantic.model_id` does not require re-measuring it (doc).

### Added
- **Real-model golden rank baseline** (`#[ignore]`): all 26 golden cases ranked through the real pipeline (embedder swap + reindex — the exact post-`engram reindex` deployment state), full per-case table with `--nocapture`; loose class assertions (paraphrase/cjk rank ≤ 2, distractor negative control, cross-language recall exists, no case empty) — the standing monitor any future model switch is judged against.
- **Cross-language golden cases ×2 (P2 slice 3)**: Chinese queries against English-content memories (`crosslang-wal-growth` / `crosslang-nightly-backup`), with a stub rank-0 twin test pinning that a perfect cross-language vector signal overrides lexical noise end to end — the capability the MiniLM era measured at zero.
- **English doc-level measurement anchor** (`#[ignore]`, P2 slice 2): 9 unrelated + 5 weak-true doc pairs on verbatim golden-corpus embedding texts (main band 0.1273–0.3672, same-register outlier 0.4668, weak-true 0.4279–0.5620) — the data behind the floor decision.
- **UNK anchors extended (P2 slice 3)**: the cross-language and mixed golden queries join the 0%-UNK contract (`cjk_unk_rate_multilingual_zero`).

## [0.12.0] - 2026-12-05

### Added
- **N1 truncation observability**: the 512-token hard truncation previously discarded the tail **silently** (no log). Now `CandleBertEmbedder` carries a second no-truncation/no-padding tokenizer instance purely for counting (`length_tokenizer` — the main tokenizer early-exits past max_len in tokenizers 0.23.1, so the overflowing pieces are invisible there); on truncation a warn logs the exact dropped-token count (`full − kept`, formula verified on tokenizers 0.23.1/0.23.2). Paid only when truncation actually fires (short texts zero-cost); `#[ignore]` anchor test `truncation_dropped_token_accounting` (full 1230 / kept 510 / dropped 720) pins the accounting.
- **0.5–0.9 boundary band pinned**: six CJK-ratio probes (0.583/0.667/0.810 below-trigger, 0.833/0.909/0.923 above) + the exact 9/10 = 0.9 inclusive boundary — first samples of the previously unsampled band, confirming the 0.9 trigger threshold is safe (all rank 1, no degradation).

### Changed
- **N2 victim-surface precision** (`embedding.rs` doc): the truncation damage is on **English/mixed long documents** (vector-arm distortion 0.3482→0.3169 truncated); pure-Chinese long documents take no measurable retrieval damage from truncation (BM25 full-text carries recall; the tail alone embeds at 0.1822, below the 0.25 floor — the vector arm is noise there anyway), which is why the mitigation is observability rather than chunking.

## [0.11.0] - 2026-12-04

> **S3-A: opt-in kill switch for the Chinese semantic vector arm** — full-panorama cosine measurement (35 unique pairs, two runs digit-for-digit) proved that on the corrected pipeline, Chinese embeddings are semantically meaningless: 17 unrelated-pair cosines ALL fall in [0.4536, 0.6874] (the 0.25 floor catches none), the Chinese paraphrase band [0.5369, 0.9052] overlaps the unrelated band with no separation point, and scores are driven by shared surviving ultra-common characters (three-char overlap 0.9052 > one-char 0.7232 > zero 0.5369, strictly monotonic) — plus a same-query rank inversion (verbatim target 0.7232 < cross-topic doc 0.7427). Disabling the vector arm for pure-Chinese queries is data-proven lossless: BM25-only ranking on the golden corpus is correct and rescue via `cjk_bm25_arm_gate` continues to work.

### Added
- **`[semantic] disable_cjk_vector_arm` (optional, default unset = behavior unchanged)**: when set, queries with CJK char ratio ≥ 0.9 (`fusion::CJK_VECTOR_ARM_DISABLE_RATIO` — opposite direction from the BM25 gate's 0.1, independent constant with its own measurement doc) **skip the vector arm entirely** — the short-circuit fires before the embed (no model forward, no cosine rank, no vector-only materialization), and the query falls through to pure-BM25 fusion; `cjk_bm25_arm_gate` (0.45) still applies and the two knobs are orthogonal (combination semantics pinned by golden test T3: BM25-only fusion under the configured gate).
- **Chinese cosine-band anchor tests** (`#[ignore]`, real model path — model already local): 17 unrelated-pair band [0.4536, 0.6874], paraphrase anchor 0.9052, true-target 0.7232, cross-lingual near-orthogonal pairs, English anchors regression (0.0787/0.3687) — all digit-for-digit against the measurement report, two runs identical.

### Changed
- `embedding.rs` module doc precision fix: the earlier "0.5369 < 0.5925" was a **cross-pair** comparison; the real same-query rank inversion case is the verbatim query (0.7232 < 0.7427). Full panorama band table recorded.
- Design-truth notes: `cjk_char_ratio` implementation and the 0.9 trigger are new; the 0.5–0.9 trigger band has no golden-corpus samples (conservative — 0.9 does not depend on the unsampled band).

### Compatibility
- Default `None` = behavior bit-for-bit unchanged (all 7 existing semantic golden tests untouched, pinned by T2 mixed-query bitwise-identical assertion); the knob is additive and orthogonal to `cjk_bm25_arm_gate`.

## [0.10.1] - 2026-12-03

> **P0 embedding-pipeline fix** — the released tokenizer carries `padding: Fixed 128` which engram never overrode, and `forward` ran without an attention mask, so mean pooling averaged all 128 positions **including [PAD]**. Every pairing's cosine was squashed into 0.62–0.91, making `min_cosine` 0.25 effectively inert. This release restores the design priors. **⚠️ After upgrading, run `engram reindex`** — existing vector caches were produced by the old pipeline and are semantically stale (model_id intentionally unchanged; see notes).

### Fixed
- **tokenizer padding disabled** (`embedding.rs from_local`): `with_padding(None)` after the truncation override — batch=1 needs no padding; without the override every encode returned exactly 128 ids and [PAD] entered attention AND the mean.
- **attention mask into forward + masked mean**: `get_attention_mask()` → `[1, seq]` Tensor → `BertModel::forward(..., Some(&mask))` (candle treats 0/1 as keep/mask); mean denominator = valid token count, matching sentence-transformers official mean pooling (CLS/SEP included, all attention=1 positions). The mask still rides into forward explicitly as a defensive contract: if batching ever re-enables padding, the masking semantics cannot silently regress.

### Verified (real-model anchor tests, `#[ignore]`)
- English unrelated: **0.0787** (< 0.15, below min_cosine 0.25) — exactly matches the corrected-pipeline prediction, digit for digit.
- English paraphrase: **0.3687** (> 0.30) — digit-for-digit.
- paraphrase/unrelated gap: **0.29** (the broken pipeline only managed ~0.14).

### Known remaining limitation (documented, deferred)
- Chinese unrelated pairs remain 0.59+ under the corrected pipeline (backup query to its true target 0.5369 < to an unrelated sentence 0.5925) — MiniLM's Chinese semantic-arm **ranking** is broken ([UNK]-dominated, 76–88%), which no floor/gate tuning can rescue; language-split gating (landed in v0.10.0) covers the BM25 side, the semantic-arm split (S3) and a multilingual model (P2) are re-evaluated after this fix. Doc notes carried in `embedding.rs`.

### Also in this release
- `cjk_bm25_arm_gate` calibrated **0.4 → 0.45** (docs + flip test): the measured Chinese true-target band is [0.48, 0.61] (mixed) / 0.5125 (pure-Chinese jieba) / 0.74 (per-char), the only observed false positive is a per-char single-char fluke at 0.4269, and the unique observation gap is [0.4269, 0.4800) — 0.45 sits mid-gap-upper, blocks the fluke, rescues every observed true target. Flip test gains the pure-Chinese backup case (0.5125 jieba / 0.74 per-char, both builds ≥ 0.45 — no cfg split needed; the v0.9.3 tokenizer-dependent golden-shape question is dissolved).

## [0.10.0] - 2026-12-03

> Layer-2 CJK investigation lands: the root cause of empty Chinese-query results is now measured and formalized, and the recommended P1 fix — a language-aware BM25-arm gate — ships as an **opt-in config knob with zero behavior change by default**.

### Added
- **`[semantic] cjk_bm25_arm_gate` (optional, default unset = behavior unchanged)**: a language-aware BM25-arm gate. When set (e.g. `0.4`), queries whose CJK character ratio ≥ 0.1 (`fusion::CJK_GATE_TRIGGER_RATIO`) use the configured gate instead of the English-calibrated 0.7 — rescuing CJK-heavy queries that the English-calibrated gate zeroes out. The golden-set flip case demonstrates exactly this: with the knob set, the two CJK mixed queries revive with their primaries held; with it unset, the pinned empty-state contract (v0.9.3) stays exactly as-is. Config validated `[0,1]` finite at load (min_cosine precedent); known-keys table pinned by test.
- **Layer-2 UNK-rate measurement formalized** (`cjk_unk_rate_matches_pilot_numbers`, `#[ignore]` — real tokenizers path, no model download): pins the pilot measurements that motivated this change — MiniLM's 30522-token vocabulary contains only 265 single-char CJK tokens (0.87%), so golden-corpus Chinese texts tokenize to **75.8%–87.5% [UNK]** (f-cjk-lock 83.3%, `数据库文件被锁死` 87.5%, `每天晚上自动备份数据` 80.0%, p-cjk-backup 75.8%; docs aggregate 79.4%). Consequence: Chinese embeddings are dominated by [UNK] vectors — **high-similarity garbage that the 0.25 floor cannot filter**, which is why "lower the gate" alone was rejected in favor of language-aware splitting.
- **Two first-principles corrections recorded**: (1) `BertPreTokenizer` splits CJK per-character, so jieba pre-tokenization has ZERO effect on MiniLM [UNK] rates (jieba only affects the BM25/FTS side); (2) the tokenizer.json default truncation of 128 is overridden to 512 on the embed path (`embedding.rs from_local`).

### Changed
- `fusion`: gate application refactored into `effective_bm25_arm_gate(query, configured)` + `bm25_arm_admits_with` (the 0.7 constant delegates to it — backward compatible); `BM25_ARM_MIN_RELEVANCE` doc now records the measured Chinese calibrated band 0.43–0.61 (dual tokenizer) alongside the English bands.
- Test seam: `EmbeddingService::swap_embedder_for_test` now swaps **in place** (preserving `lazy_config`) instead of rebuilding the whole service — required so the configured gate reaches `fuse`; embedder-slot semantics (never-backoff reset) mirror `with_embedder` exactly.

### Known scope notes
- The flip covers the two CJK **mixed** golden queries; the pure-English `incident response steps` empty case is a query_best-normalization × coverage mechanism (language-independent, deliberately NOT flipped — pinned to stay empty under the gate to prevent scope drift). A pure-Chinese query (`每天晚上自动备份数据`, jieba calibrated 0.5125) benefits from the gate too but its golden shape is tokenizer-dependent — calibration deferred to the remaining layer-2 anchor (BM25 band measurement under jieba vs per-char; model cosine-distribution anchor not yet run).
- The default `0.4` suggestion is NOT yet Chinese-calibrated — it is a conservative rescue value; calibrate after the remaining layer-2 measurement.

## [0.9.3] - 2026-12-02

### Added
- **Two CJK golden-set cases pinning the observed semantic behavior for Chinese queries** (all `#[cfg(feature = "semantic")]`, dual-tokenizer verified — jieba and per-char builds both pass): (1) `semantic_cjk_heavy_query_degenerates_empty_current_state` pins the observed defect as the current contract — CJK-heavy queries (release/review/incident cases) return EMPTY under semantic fusion because every candidate falls below the 0.7 BM25-arm gate (calibrated 0.55–0.62, instrumented), while the same queries score MRR 1.000 on the pure-BM25 baseline; the assertion message states it must flip to non-empty once a per-language/per-model gate policy lands (layer-2 measurement first); (2) `semantic_cjk_shared_axis_paraphrase_holds_rank0` proves the injection seam and stub work for Chinese texts — a Chinese paraphrase sharing the target's unit axis holds rank 0, isolating the defect to gate semantics rather than the injection layer.

### Fixed
- **Five fuse doc/comments corrected to match actual behavior** (`fusion.rs` `BM25_ARM_MIN_RELEVANCE` doc ×2 + test comment, `embedding_service.rs` fuse doc + inline comment): the docs previously claimed sub-gate candidates "stay in the result set via the cosine arm or the reranker's static priors" — in reality a sub-gate candidate with no cosine rank is DROPPED from the fused list entirely (fusion returns the union of the two arms); the measured-band narrative is retained, and a future per-language/per-model gate policy is flagged as the place where retention gets re-decided. Zero behavior change.
- **Doc typo**: the English paraphrase golden test referenced case `paraphrase-db-blink`; the actual case id is `paraphrase-db-bloat` (comment fix; the v0.9.0 historical CHANGELOG entry is left as-is per convention).

> Layer-2 note (deferred to a dedicated session): real-model measurement of the Chinese pipeline — MiniLM [UNK] rate, Chinese BM25 relevance bands under jieba vs per-char tokenization, cosine distribution vs the 0.25 floor — plus the composite full-empty mechanism (query_best normalization dimension discovered during this round). Layer 1 only pins behavior; no threshold or retention-policy change.

## [0.9.2] - 2026-12-02

### Added
- **Semantic golden-set injection seam + deterministic stub embedder** (all under `#[cfg(feature = "semantic")]`, runs in the CI test-features job): a test-only swap seam on `DefaultMemoryProvider` (`swap_embedder_for_test`, ≤14 lines, mirrors the existing `EmbeddingService::with_embedder` test seam) plus a lookup-table stub embedder that maps registered target/query texts onto shared unit axes and gives every other text an exactly-orthogonal axis — so the real fusion path (`rrf_two_arm`, BM25 arm gate, `min_cosine` floor) can be driven end to end on the golden corpus without any model download in CI.
- **Five fusion-semantics tests pinning the round-7 behavior end to end** (previously covered only by pure-function unit tests): paraphrase rank-0 holds primary rank; gated BM25 fluke noise cannot suppress a perfect cosine match; vector-only materialization respects explicit filters (project/type/tag/before); the all-orthogonal run degenerates to an order-preserving subsequence of the BM25 baseline (no filler, no reorder, no moved primary — degeneration contract verified by instrumentation, NOT an exact-match pass-through: the gate still rewrites relevance and drops sub-floor candidates even with an empty vector arm); and the `"*"` wildcard scope keeps owner projects through fusion without leakage.

### Fixed
- **CI**: none needed — the new tests ride the existing test-features job.

> Known doc/code mismatch surfaced during testing (pre-existing, unchanged here): `EmbeddingService::fuse`'s doc says gate-below candidates "surface via the reranker's static priors", but the code drops them entirely when no cosine arm rescues them — a semantic decision for a future round.

## [0.9.1] - 2026-12-02

### Added
- **MCP `confirm_suggestion` test coverage closed the two real gaps**: (1) the `reflection.agent_confirm = false` gate branch — confirm must refuse with an `agent_confirm` error, leave the suggestion pending (unconsumed), and promote nothing; (2) the v0.9.0 CLI-parity index path — with an embedder attached, a successful confirm triggers exactly one new embed call whose text is the promoted procedural's `embedding_text()`, and the vector is persisted under the embedder's model (`load_active_embeddings` gains exactly one procedural row). Asserted against a test-local `RecordingEmbedder` (the built-in stub is private and has no observation hooks); the index case is `#[cfg(feature = "semantic")]` and runs in the CI test-features job.

### Fixed
- **`aggregate_quality_baseline` comment contradiction**: the eval baseline claimed "never a silent drift" while its date still said 2026-10 — re-measured on the v0.9.0 per-bucket `search_unified` path (2026-12-02): identical numbers (MRR 1.000 / NDCG 0.9979 / hit@3 100%, cross-type-migration NDCG 0.950), comment now records the re-measurement.
- **CI clippy job now runs `--locked`** like every other job (check/test/build/release) — the whole pipeline is lock-consistent.

## [0.9.0] - 2026-12-01

### Changed
- **Unknown config keys now warn instead of silently vanishing**: `Config::load_from_file` diffs every top-level section and its keys against the serde field sets and logs a warning for anything the schema does not know (`[sotrage]`, `defalut_limit` — the key was dropped silently, the knob ran on defaults, and nothing told you). `deny_unknown_fields` would break older/newer config compat, so a warning is the whole contract. `semantic.rrf_k` (removed in round-5 — rank-based fusion made it a no-op) joins an explicit tolerance list with its history in a comment, so old configs keep parsing, warned but unblocked. The per-section key table is pinned to the serde field sets by a test, so a new field that misses the table fails CI.
- **`engram import` follows the same write semantics as the provider's create tools**: it now goes through `create_*_dedup` (with `[retrieval] write_dedup` on, a byte-identical ACTIVE row under a different id is reported as `duplicates` instead of double-written; the id-based `skipped_existing` semantics are unchanged), and the semantic embedding index is written AFTER the row exists — the old order-before-create could leave an orphan vector when the create failed.
- **`confirm_suggestion` indexes the promoted procedural memory on BOTH transports** (`engram confirm-suggestion` on the CLI, and the MCP provider tool — whose confirm path was the last one without the index call, so a rule confirmed through MCP stayed invisible to vector retrieval until a manual `engram reindex`; no-op without the embedder, compiled out without the `semantic` feature).
- **Round-7 semantic-retrieval rebalance (`--features semantic`)**: the flat `×RRF_K/2` fusion normalization — which capped every single-signal candidate at exactly 0.5, tying a BM25-only rank-0 hit (including OR-fallback noise) with a cosine-only rank-0 perfect match and structurally suppressing the paraphrase-shaped queries semantic search exists for — is replaced by class-wise normalization in `rrf_two_arm`: dual-armed candidates land in `(0.7, 1.0]`, a single-arm rank-0 in EITHER arm is exactly 0.7 (`fusion::SINGLE_ARM_CEILING`, moved from 0.5 to 0.7). Two gates join the fusion inputs, both sitting in measured gaps: the **BM25 arm gate** (`fusion::bm25_arm_admits`, threshold `fusion::BM25_ARM_MIN_RELEVANCE` = 0.7 calibrated relevance, between the OR-fallback noise band and true full-coverage matches — gated candidates stay in the result set via the cosine arm or the reranker priors; the pure-BM25 path never gates) and the **vector-arm floor** `[semantic].min_cosine` (new knob, default 0.25, validated finite within [0,1] at config load — candidates below it are dropped before fusion, so MiniLM noise no longer fills the vector arm, and an arm entirely below the floor is empty rather than filler). Independent of the embedder, plain-BM25 `search_unified` now judges the AND→OR fallback **per kind bucket, each with its own LIMIT**: a kind whose AND misses no longer loses its OR-only rows because another kind AND-matched, and a foreign kind dominating the global raw ranking no longer starves a subset query's pool. All pinned by fusion/bm25/embedding regression tests (no embedder download needed).
- Documentation drift cleanup across README (26-tool count, `distill_backlog` + the four reflection tools in the Tools Reference, Linux ARM64 platform row, Gemini CLI in the Quick Install client list, `min_occurrences` in the `[reflection]` example, four completed Roadmap items, single-file `--transcript` example with a note that globs are not supported), install.sh and justfile client lists (gemini), `docs/记忆系统设计文档.md` (a historical-design-document banner + implementation-status notes on the three most misleading sections: unified FTS, SQLite adjacency graph instead of Petgraph, entity type set), and the root `ENGRAM.md` regenerated to match the current guide template (session_brief rhythm, distill/reflection loop, mark_relevance feedback).

### Fixed
- **tests/integration_test.sh no longer drifts from the tool count** (third recurrence: asserted 23 vs actual 26): the tools/list assertion is dynamic — the expected name list is compared against the ACTUAL set in both directions (missing tools and extra tools are both reported, with expected-vs-actual name dumps on failure), so adding a tool only ever requires updating `EXPECTED_TOOLS`. The suite also ran 10+ assertions against shapes that no longer exist (JSON-RPC errors for business failures, the pre-v7 `entities[]` related_files output, -32601 for unknown tools, an empty-query fallback that jq'd non-JSON text under `set -e`) — all aligned with current behavior, and the whole suite now runs in CI (the test job builds the release binary and runs it with an isolated HOME).
- **Gemini transcripts no longer lose file-edit evidence that arrives late**: `$patch`/`$set` bookkeeping lines are collected before parsing and their updates replayed onto the matching message lines (content fills only an empty field; `toolCalls` merge per call id, filling missing/empty `result`/`displayName`/`description`), so a tool-call result that only reaches the transcript in a later patch line is parsed instead of silently dropped.

## [0.8.0] - 2026-11-03

Iteration round 6 — "memory from auto-capture to auto-formation": the
distillation loop's signal repaired and given a prioritized worklist (batch A),
capture extended to Gemini CLI (batch B), and the timeline query face made
cross-type (batch C).

### Added - broader capture: Gemini CLI transcripts + hook/MCP presets (v0.8-B)
- **Gemini CLI session transcripts are now parsed** by `session-import`/`engram hook` (`~/.gemini/tmp/<project>/chats/session-*.jsonl`, sniffed per line like Claude/Codex): `user`/`gemini` message lines with string-or-parts content are flattened into prompts/conclusions, file-edit evidence comes from `toolCalls[]` (apply_patch-style `*** Update File:` markers in tool results plus path-like tokens in `displayName`/`description` — heuristic and bounded), assistant text starting with the existing error-marker phrases doubles as failure evidence, and `type:"info"` notices plus the `$set`/`$patch`/`$rewindTo` bookkeeping lines are skipped without polluting the digest.
- **`engram install-hooks`/`uninstall-hooks` gain `--client claude|gemini`** (default `claude`, zero breakage): Gemini's native hooks use the same `{hooks: {"<Event>": …}}` shape and the same `engram hook` stdin payload, so only the target differs — `~/.gemini/settings.json` for `--global`, `<dir>/.gemini/settings.json` for project-level. The merge/backup/idempotent/uninstall machinery is reused as-is, which matters extra on Gemini because that one file also holds theme, auth, `mcpServers`, and other tools' hooks — uninstalls remove only entries carrying the `engram hook`/`engram brief` markers.
- **The install script (`scripts/engram-common.sh`) registers the engram MCP server into `~/.gemini/settings.json`** when `~/.gemini` exists (or via `ENGRAM_CLIENTS=gemini`): same `mcpServers` shape, merged into the file without touching its other keys, still refusing to rewrite an unparseable config. `engram session-import --transcript <gemini jsonl> --dry-run` distills a Gemini transcript without writing.

### Changed - timeline is cross-type with filtering (v0.8-C)
- **The `timeline` MCP tool now counts all four memory types per day, not just episodic** — its description claimed "memory events" while the query silently counted `episodic_memories` only, so decisions/failures/procedures were invisible to "what changed in this project since last week". Each event row is now `{day, counts:{episodic, decision, failure, procedural, total}}` (the old `date`/`episodic_count` keys are gone), the response top level carries `{project_id, days, events}` plus `memory_type`/`until` when supplied, and two filters join the input schema (declared explicitly with `additionalProperties: false`): `memory_type` (validated like the other tools — an unknown value is a clear error; the non-matching columns stay 0 so the shape never changes) and `until` (window end as an absolute unix timestamp, exclusive; omitted means now). Archived memories remain excluded. `engram timeline` shares the exact MCP renderer via the provider (`--type`/`--until` flags added; its old `date`/`episodic_count` JSON keys are gone too) and `engram help` describes the new flags.

### Added - distill quality loop (v0.8-A)
- **`distill_backlog` MCP tool + `engram distill-backlog` CLI** — the prioritized worklist for the `engram.distill` prompt: raw session-import memories awaiting distillation, ordered oldest first (longest-rotting dumps at the top), each item carrying `age_days`, `error_count`/`file_count` (parsed from the session-import content template headers; `null` when the section is absent) and a one-line content `preview`, with the total backlog count at the top level. The prompt's step 1 now pulls its materials from this list (oldest-first + signal overview) instead of a blind `search_memory` tag scan, then fetches full text per item via `get_memory`. The agent guide's "When to READ" section gained the matching entry point.

### Fixed - distill-loop backlog counting
- **Distilling used to GROW the distillation backlog instead of draining it.** The backlog counters (`count_session_imports`, consumed by session_brief and `engram maintain`) and the stale-aging pass (`downgrade_stale_session_imports`) matched the `session-import` tag alone — but the distill prompt's step 3 tells the agent to KEEP that source tag on the typed memory it produces (plus `distilled`), so every distillation added a row that re-matched the same filter. User-visible effect: the "N raw session-import memories awaiting distillation" hint in every session brief could never reach zero, and the aging pass demoted distilled typed memories along with raw dumps. All three consumers now share one WHERE fragment that additionally excludes rows tagged `distilled`, so the backlog only clears through real distillation. `count_session_imports` returns `(count, oldest_created_at)` and session_brief's backlog line now shows "oldest N days ago"; the shared predicate is pinned by regression tests on the counting, aging, and worklist paths.

## [0.7.0] - 2026-11-02

Iteration rounds 4+5 (two deep reviews): the feedback loop's causal chain
repaired, retrieval moved onto a single unified FTS index, concurrency
contracts pushed down from the transports into the data layer, the
`update_memory` tool contract fixed, the eval harness scaled up, and the CLI
converged onto the same provider path as MCP.

### Fixed - CLI/MCP behavior unification (batch 5)
Round-5 review: 13 CLI commands still bypassed `DefaultMemoryProvider` and
talked to the repository directly — six of them with real behavior forks
(semantic vector-cache/index inconsistency, adoption not accounted, output
field drift, a second merge-patch implementation).

- **The remaining 13 CLI commands route through the provider** (`forget`, `restore`, `forget-batch`, `list-archived`, `consolidate`, `update`, `get`, `recent-failures`, `decisions`, `queries`, `collect`, plus `session-import`/`import` embedding): forget/restore/forget-batch/consolidate now invalidate the semantic vector cache (CLI-side archives used to leave stale vectors until a manual reindex); `update` deletes its second inline merge-patch and inherits batch-3 semantics for free — updating an archived memory fails with "restore it first", an edit colliding with another active row's content hash errors naming the conflict, and semantic builds re-embed the updated text (`--set k=v` keeps its JSON-parse-then-string value semantics); `get` records an adoption event, so CLI reads now count toward `query_stats` adoption rates and `engram tune`; `collect` shares the MCP orchestration (path_guard + allowed_roots + commit dedup) instead of a ~15-line duplicate; `session-import` and `import` index embeddings for what they write (compiled out without the semantic feature — zero cost otherwise).
- **CLI read commands gain the MCP fields** (same renderers now): `recent-failures` includes `prevention` and `tags` (prevention is the core of a failure record — the old CLI renderer hid it), `decisions` includes `related_files` and `tags`, `forget`/`restore` include a machine-readable `status`, `update` echoes `applied`/`updated_at`. `engram queries` output now matches MCP `query_stats` exactly (days window clamped to 0..=3650, `result_count_avg` rounded; the CLI-only per-query `adopted` field is gone — adoption aggregates remain in `engram stats`). `list-archived`/`forget-batch` limits now default to `[retrieval].default_limit` like MCP instead of a CLI-local 20.
- **`optional_str` no longer swallows a following flag as a value** (`--session --dry-run` used to bind "--dry-run" as the session id; the same guard `require_str` already enforced with an error).
- **Near-dup consolidation excludes session-import template scaffold**: the content-template phrases ("User prompts:", "Assistant conclusions (latest last):", "Files touched (…):", bullet dashes, section counts) are now shared constants consumed by BOTH the session-import content builder and the consolidation word-set computation, which drops them for episodic memories. Two templated imports from different sessions sharing ~15 scaffold words with one real word of difference scored raw Jaccard ≈ 0.90 — over the 0.85 threshold — so `consolidate --near` archived one of them; a regression test pins the raw-hazard precondition and the fixed outcome.
- **The 64 MB transcript read is head+tail instead of head-only** (8 MB head for session meta + tail-priority remainder): a session's final conclusions and latest edits live at the END of the transcript, which the head-first cut dropped exactly when it mattered; the skip marker names how many bytes were cut.

### Changed - dead code removed (batch 5)
- `git_integration/listener.rs` renamed to `git.rs` (nothing in it listens — it is polling-free history access); the unused `auto_generate_episodic` / `process_recent_commits` / `estimate_importance` / `extract_tags` (superseded by milestone clustering) and their tests are deleted (~170 lines). `git_collector::collect` (unreferenced outside its own tests) is deleted — the orchestrating `collectors::collect` and the tests use `collect_from_events`. `ConsolidationEngine::jaccard_similarity` is gone as public API; the production comparison (`set_similar`) moved to module scope and the tests exercise it directly.

### Fixed - update_memory tool contract
- **`update_memory` silently no-op'd under strict MCP clients, and reported success anyway**: the inputSchema declared only project_id/memory_type/id, with the patch fields riding on `additionalProperties: true` — strict clients strip keys the schema doesn't declare, so the server received an empty patch and still answered `status: "updated"`, changing nothing but updated_at. Agents read the memory back unchanged, retried with more parameters, and looped (user-visible as parameter amplification; DB evidence: `updated_at == created_at` store-wide — not one update had ever landed; the server-side merge itself was correct, verified over raw JSON-RPC). The schema now declares every patchable field flat (per-type applicability in each field's description — no anyOf/$ref, which most MCP clients can't digest) with `additionalProperties: false`; a patch with nothing to apply is an isError distinguishing three causes (empty patch / only protected keys / fields of another memory_type, listing the applicable fields); a partial match applies the valid fields and reports the rest; and the response echoes `applied` (field → new value, no verification get_memory needed) plus `ignored` (field → reason, omitted when empty). `updated_at` joined the protected keys (it is server-stamped — a patch value for it never took effect and used to be silently overwritten). An anti-drift test pins the schema's declared field set to the model structs' serialized fields, so a new model field that misses the schema fails CI instead of reintroducing the silent-strip bug.

Batch 4 — eval coverage for the remaining dimensions + scale-blind semantic
fusion (2026-10): the eval harness exercised none of graph expansion,
explicit filters, zero-hit behavior, Chinese-content memories, or global
search, and semantic fusion let cosine noise override BM25.

### Changed - semantic fusion (batch 4, `--features semantic` only)
- **Two-arm RRF replaces max-injection in `EmbeddingService::fuse`**: a candidate's relevance becomes `1/(60+bm25_rank) + 1/(60+cosine_rank)` (`fusion::rrf_two_arm`), normalized to [0,1] by the theoretical best `2/k` so a single-signal candidate caps at 0.5. An arm the candidate did not rank in is ABSENT (contributes nothing), not last place — semantics is a vector-only candidate's only signal, symmetrically for BM25-only candidates. Rationale: MiniLM's cosine noise floor (0.25-0.45 for unrelated pairs) sits exactly where calibrated weak BM25 matches land, so the old `max(normalized_bm25, cosine)` let pure noise override real lexical evidence — with semantic enabled, BM25 was effectively off for the whole vector neighborhood. Ranks are scale-blind by construction; the reranker consumes the fused score as its relevance input with unchanged weights, and the default (non-semantic) build is untouched. Unit tests inject synthetic ranks/scores (no model download) and pin the shootout: a 0.42-cosine noise doc that beat a 0.35 BM25 match under max() loses to it under RRF. The internal merged-order tie-break now feeds rrf_fuse the vector ids in COSINE order (they used to come out of a HashMap — random per-process tie-breaks could leak into the caller's stable sort). README gains a "how to manually evaluate semantic retrieval quality" section (reindex → paraphrase queries → compare with semantic on/off), since the real-model path cannot run in CI.

### Added - eval dimensions (batch 4)
- **The golden set grew from 17 to 24 cases and the corpus from 22 to 28 rows**, adding: graph-linked memories (a shared `src/mcp/embedding_service.rs` File entity across two episodic memories and a decision — until now the graph-expansion path was dead code in the harness because every corpus row had empty files/tools) with a case asserting the shared-entity memory surfaces as a flagged `graph_neighbor` below the true hit; three explicit-filter cases (`memory_type=failure`, `tags=[release]`, `before` cutoff excluding the newer match) asserted to return EXACTLY their expected sets; two Chinese-content cases (a direct Chinese query and a pure-Chinese paraphrase with different wording — the corpus previously had zero Chinese rows for CJK queries to hit); and a global `project_id="*"` case with a second project in the corpus, asserting hits carry their owning project. Negative tests pin that a zero-hit query returns empty (not static-prior filler) and that a weak partial match is still returned (recall floor). All expectations are measured, not aspirational.
- **A 30-day longitudinal feedback-loop simulation** (tuning.rs): memories served at rotating ranks → some adopted → a few explicitly endorsed → `tune --apply` every 5 days → serving continues. Pins the batch-1 fixes as a closed loop: adopted memories' importance is monotone non-decreasing and stops at the 0.9 ceiling; never-read mid-tail memories sink exactly to the 0.2 floor and no further; a 'useful'-endorsed memory is never demoted; failure severity never moves (failures_skipped); and a same-day re-search burst does not dilute the adoption rate (the tune right after the burst still promotes, rate computed over distinct days while impressions keep the raw count).

Batch 3 — concurrency contracts moved from the transport layer into the data
layer (2026-10): correctness no longer depends on "the transport happens to
serialize handler calls" (worker_threads > 1 and multiple processes are real
configurations).

### Fixed - concurrency contracts (batch 3)
- **Every CRUD/write transaction now opens with `BEGIN IMMEDIATE`** (macros-generated create/update/delete, `archive`/`restore`/`archive_batch`, `record_adoption`, `create_decision_with_supersede`, `confirm_suggestion`, `gc_archived`, `downgrade_stale_session_imports`, the graph write paths, and the legacy FTS-tags migration). The write lock is taken up front, where `busy_timeout` applies — a deferred transaction upgrading on its first write can return SQLITE_BUSY without honoring it. No call path holds two transactions on two connections at once (entity linking runs inside the caller's transaction).
- **Write-time dedup is now a database constraint, not a check-then-act race** (migration v10): the four main tables gain a `content_hash` column (sha256 over the same dedup text the old SQL expression concatenated — now one set of Rust builders shared by the write path, consolidation, and the backfill) and a PARTIAL UNIQUE INDEX per table on `(project_id, content_hash) WHERE archived_at IS NULL AND content_hash IS NOT NULL`. With `write_dedup` on, the INSERT itself is the guard: `create_*_dedup` maps a unique-index collision to the existing row's id and the tool answers "duplicate" — two concurrent identical creates used to BOTH pass `find_exact_duplicate` (an O(N) full scan on the session-hook hot path) and double-write; now exactly one wins. With `write_dedup` off, rows carry a NULL hash and never participate in the index — duplicates are created freely, by design. Boundary semantics: `restore` of an archived row whose hash collides with an active row WINS over dedup bookkeeping (the restored row's hash is released to NULL, logged); an `update` whose new text hashes onto another tracked ACTIVE row fails with an explicit error naming the conflicting memory (updates are explicit edits and must not silently merge); the v10 backfill hashes ACTIVE rows only (archived stay NULL) and keeps only the EARLIEST of pre-existing duplicates tracked, so creating the index cannot fail on stores that already hold duplicates.
- **The vector cache invalidates across processes**: cached vector sets record the `PRAGMA data_version` observed at load, and every vector search re-reads it (one cheap pragma). A bump (some OTHER connection/process committed — e.g. `engram reindex` in a CLI while the MCP server runs) forces a reload; previously the MCP process held stale vectors indefinitely until an in-process write happened to fire. The `("*", model)` wildcard entry goes through the same path; same-process write invalidation is unchanged (SQLite does not bump data_version for same-connection commits).
- **stdio and HTTP share ONE frame-validation core** (`validate_frame` / `rejection_response` / `handle_isolated` in transport.rs): -32700 vs -32600 classification, batch rejection, the jsonrpc-version check, and panic isolation can no longer drift — the HTTP batch rejection used to surface as an opaque serde type error where stdio printed a clear message, and HTTP's panic responses omitted the panic payload. An equivalence test feeds the same malformed-frame matrix through both transports and asserts identical error codes and messages.
- **`id: null` frames are requests, not notifications** (JSON-RPC 2.0 allows the null id): `Option<Value>` deserialization made it indistinguishable from a MISSING id, so such requests were silently dropped. The id KEY's presence is now authoritative; `id: null` gets a correlated response (`"id": null`).
- **Archived memories are tombstones**: `update_*` and `delete_*` no longer match rows with `archived_at IS NULL` missing — a forgotten memory cannot be silently modified or hard-deleted (to change it, restore it first). Updating an archived memory returns "cannot update …: memory is archived; restore it first" instead of a bogus "no row"; hard delete returns false and leaves the row; `forget` on an already-archived row stays idempotent; `gc_archived` remains the only path that physically removes archived rows.
- **First-use embedding init no longer blocks all concurrent searches on the model download**: `embedder()` was holding its mutex for the whole ~90MB fetch. Double-checked now — the lock is held only to check/clone; the download runs outside both locks with a one-shot gate (latecomers wait for the winner to succeed or fail instead of re-downloading in parallel); the 600s failure backoff is unchanged.

Batch 2 — unified FTS index (2026-10): one BM25 table for all four memory
kinds, whole-corpus IDF, and the retrieval-layer rewrite that follows from it.

### Changed - unified FTS (batch 2)
- **Migration v9 replaces the four per-type FTS tables with ONE unified `memories_fts` table** (contentless, `porter unicode61`, columns `title, body, tags, project, kind`). Per-type tables computed bm25 IDF over four isolated corpora, so raw scores were incomparable across types (retrieval needed a whole cross-type calibration layer) and any term present in >=50% of a SMALL kind's rows scored ~0 (SQLite bm25 IDF has no +1 smoothing — a 3-row kind zeroed half its own vocabulary). One table gives every query a single IDF scale over the whole corpus. Column mapping per kind: title = summary/title/incident/workflow_name; body = content+files / context+rationale+tradeoffs / root_cause+fix+prevention / steps+related_tools; tags unchanged. bm25 column weights are (title 2.5, body 1.0, tags 1.5, project 0, kind 0).
- **Project and kind filtering moved into the MATCH expression** (`AND project:"<sha256-hex>"`, `AND kind:"<type>"` — weight-0 columns, exact index-side filtering instead of post-filtering the ranked stream). The project column stores the project id's SHA-256 hex: a fixed-length `[0-9a-f]` token that survives the tokenizer under any configuration (raw ids could contain CJK or FTS metacharacters); the main-table materialization query still re-checks project/archived defensively. Unified FTS rowids encode `(kind, main rowid)` as `main_rowid * 4 + kind_index` — a contentless table stores no column values, so materialization decodes its way back to the main tables. A query containing a kind name as a business word (e.g. "failure") now also matches that kind's filter column with zero score contribution — recall-widening, not a filter bypass.
- **AND→OR fallback is now decided ONCE over the whole corpus** (inside `search_unified`): the per-type tables re-decided per kind, so one kind could match under AND semantics while another had already fallen back to OR. Behavior change for multi-token queries that AND-match in some kinds but not others.
- **relevance is a per-query monotone normalization**: `raw_bm25 / query_best` (query_best = the best raw score of THIS query's result set; all-zero → all 0). Ordering by relevance is always identical to ordering by the raw score, values are bounded [0,1], and no fixed-scale constant is involved — the old `SIGMOID_SCALE = 2.0` was calibrated against the 22-row eval corpus and saturated as corpora grew. Absolute relevance stays incomparable ACROSS queries (inherent to bm25); ranking and within-result relative scores are what the reranker and agents consume. The per-type `raw / type_best * sigmoid(type_best)` calibration layer and `normalize_bm25` are gone. The query-term coverage signal (0.35 floor) is retained.
- **Index invariant is now "one FTS row per ACTIVE main row"**: `archive`/`archive_batch` delete the FTS row in the same transaction, `restore` re-inserts it, and the v9 backfill + `rebuild_fts` index only `archived_at IS NULL` rows. Previously archived memories kept stale FTS rows that search filtered out at join time — harmless but invisible to `fts_drift`; now drift is an exact active-row gate. `engram maintain`'s FTS repair, `fts_drift`, and the integrity check all target the unified table; the four legacy per-type tables are dropped by v9.
- **Search materialization is batched**: unified hits are decoded per kind and fetched with one `rowid IN (…)` query per kind (500-row chunks), replacing four per-kind searches that each re-ran MATCH; `fetch_by_ids` (vector-only hits, graph neighbors) is likewise one batched query per kind instead of a `get_active_*` round-trip per id. `neighbor_memories`' per-id 4-EXISTS type probe became one IN-batch probe per kind.
- **Eval baseline re-pinned for the unified index** (22-row corpus, 17 cases): MRR 1.000 / NDCG@5 0.997 / hit@3 100% (was 1.000 / 1.000 / 100% under the per-type calibration layer whose sigmoid scale was tuned on this corpus). The only moved case is `cross-type-migration`: the `f-fts5-keywords` distractor now ranks between the two expected ids — the per-type IDF isolation used to suppress it; the golden expectation is unchanged because the relevance judgment is unchanged. New scale/saturation suite pins behavior at 1120 synthetic rows: a unique "zephyr" needle ranks top-1 over ~350 same-topic rows, top-100 relevance spread stays ≥1.1x (measured 1.13; saturation collapse would tie it at 1.0), a word present in ~33% of ALL rows still returns fully-scored results (the per-type small-kind zeroing bug), and project-scoped queries return only that project's rows.

Deep review round 4 (2026-10): four P1 correctness fixes, a latent ranking
bug that had silenced BM25 in cross-type scoring, and the "knowledge
formation" loop (distill / reflection / related_files) actually wired up.

### Fixed - correctness (P1)
- **HTTP transport ran the handler 4-way concurrent on its accept threads**, breaking the serial-handler contract the write paths rely on: two simultaneous identical `create_*` POSTs both passed the write-dedup guard and double-wrote, and `[mcp] worker_threads` was silently ignored (the startup log even reported it). Handler calls now go through the same bounded worker dispatcher as stdio (default 1 = serial); accept threads keep only connection reading/validation, and fast-path methods (`ping`/`tools/list`/…) still answer inline so health probes stay responsive during long tool calls.
- **Global search (`project_id = "*"`)**: the graph-expansion path always returned empty (`r2.project_id = '*'` matched nothing); vector-only semantic candidates from other projects were dropped at materialization (strict project getters); and the `("*", model)` vector cache survived every invalidation for the life of the process - serving stale (even archived) vectors. All three paths now honor the wildcard, materialize through archived-filtering getters (`get_active_*`), and the wildcard cache entry is dropped on any project write.
- **Global search results are actionable now**: every `search_memory` result item carries its owning `project_id` (a `"*"` hit previously could not be fed to `get_memory`/`mark_relevance`/`forget_memory`, which all require the exact project — cross-project knowledge was visible but dead-ended; the field also survives the over-budget detail strip). And graph-expansion neighbors respect the caller's explicit `memory_type`/`tags`/`before` filters with the same semantics as the vector path — a `memory_type=failure` search could surface episodic neighbors sharing a file, and a `before` cutoff could surface newer ones.
- **`create_decision` + `supersedes` is now one transaction** (`create_decision_with_supersede`): a failed supersede used to leave the new decision committed with the chain broken, and the retry then hit the write-dedup guard which returned early WITHOUT performing the supersede. Bad `supersedes` ids now fail before any write; the dedup "duplicate" path performs the missing supersede on the existing record.
- **Feedback-signal integrity**: adoption events are deduplicated per memory per 24h window (one "search -> read -> mark useful" cycle used to write TWO events, and a `get_memory` loop could push `engram tune`'s adoption rate above 1.0); `mark_relevance` has a 24h cooldown per memory (a client loop could previously swing importance to the bounds); graph-expansion neighbors are excluded from query_log impressions (they never matched the query - `tune` systematically demoted them); the tuner caps adoption rate at 1.0.
- **The feedback loop actually closes now** (migration v8: `memory_feedback` table): `mark_relevance`'s 24h cooldown is keyed on explicit feedback rows instead of `adoptions` — the documented search → get_memory → mark_relevance flow always tripped the adoption-based cooldown, so explicit feedback NEVER took effect; 'irrelevant' now shares the same symmetric per-memory cooldown (it previously wrote no cooldown signal at all and could be looped to the importance floor). `engram tune` computes the adoption rate over distinct UTC days on BOTH sides (the numerator was day-deduplicated while the denominator counted every search, so a same-day search→read→re-search cycle could only depress the rate — the most-served memories were the hardest to promote), refuses to demote memories with explicit 'useful' feedback in the window, and no longer auto-adjusts failure severity at all (severity is an operational record of incident impact; skipped failures are reported as `failures_skipped` for manual review).
- **Cross-type BM25 calibration had been contributing exactly zero** since it shipped: `normalize_bm25` negated an already-positivized `type_best` -> sigmoid(0) = 0, so all ranking came from the reranker's static priors. (The 0.6.0 eval baseline of MRR 0.764 was achieved on statics alone.)

### Fixed - design/consistency
- **HTTP transport is actually wired up now** (`[http] enabled = true` starts it; previously `run_http` had no caller and the README/CHANGELOG claims were false). Hardened along the way: constant-time Bearer-token comparison, `WWW-Authenticate` on 401, exact `/mcp` path matching, and `mcp-session-id` sessions (`initialize` mints one, unknown ids -> 404, `DELETE /mcp` terminates).
- **Fresh-DB migration path made real**: the CREATE statements now encode the complete v7 schema (`decision_memories.importance`, `reflection_suggestions.rejected_occurrence_count` were missing), and a fresh database is detected BEFORE any table exists and stamped directly - previously every new DB was misclassified as "legacy" and re-ran the whole migration chain, including two full FTS rebuilds. DDL and FTS-rebuild transactions use `BEGIN IMMEDIATE` (cold-start races no longer hit the deferred-upgrade SQLITE_BUSY path).
- **importance/severity validation moved into the storage layer** (CRUD-macro sanitize on every create/update): the CLI accepted `--importance 99`, and `update_memory` merge-patches merged raw values. NaN maps to the neutral 0.5.
- **One write path**: CLI `create-*` and `ingest` now route through the same provider the MCP tools use (the CLI path previously skipped importance validation AND semantic embedding - CLI-written memories were invisible to semantic search until a manual reindex). CLI `ingest` also validates `repo_path` through path_guard; CLI `collect` passes the configured `allowed_roots` (it silently dropped them). CLI `timeline` uses the repository accessor instead of a second inline SQL implementation.
- **`ingest_commits` accounting**: `skipped_duplicates`/`total_commits_scanned` count against what was actually available (a shallow repo with 5 commits and count=20 reported "15 skipped").
- **`engram maintain` no longer rebuilds FTS unconditionally** - a row-count drift check gates the rebuild (dry-run now writes nothing; previously even dry-run did a full FTS delete+reinsert).
- **stdio transport**: the 16 MiB frame cap is enforced WHILE reading (a multi-GB single line was fully allocated before the check ran); the request queue is bounded (64 frames, then back-pressure) instead of unbounded; batch (top-level array) requests fail with an explicit -32600; CRLF frames accepted; `initialize` negotiates the protocol version (echoes a supported client version) instead of hardcoding.
- **`related_files` returns memories agents can consume**: `{memory_type, id, summary, relation}` per touching memory (the old output listed Memory-entity names, which are bare UUIDs `get_memory` cannot be called with). Unknown files report `found: false` explicitly.
- **Session-import hook races**: deterministic per-(project, session) memory ids make the primary key arbitrate concurrent Stop/SessionEnd firings (the loser refreshes instead of double-creating). Unchanged transcripts are skipped via a (mtime, size) fingerprint - Stop fired on every turn re-read and re-parsed up to 64 MB each time. Skip outcomes are typed errors, not string matching. `install-hooks` shell-quotes the project id (a directory named `My Project` silently bound `--project My`; metacharacters were executed).
- **Storage housekeeping**: `supersede_decision` is a single targeted UPDATE (no full-row rewrite, no FTS/graph rebuild); `record_adoption` writes run in one transaction; `stats_snapshot` no longer holds two pool connections.

### Changed - retrieval quality
- **Query-term coverage signal** in cross-type calibration: a doc's calibrated BM25 score scales with how many of the query's terms it actually contains (0.35 floor), fixing the documented weakness where a single-rare-term hit outranked a multi-term match. `search_by_type` now delegates to `search_by_types` (one normalization path). Minimal stopword list dropped from FTS queries and the coverage denominator. FTS5 per-column bm25 weights (title-ish columns 2.5-3.0x, tags 1.5x, body 1.0x). Deployment intent no longer raises recency (migrate-style queries usually want historical decisions; a 30-day half-life was suppressing exactly those). `plan.sources` dead code and the no-op `[semantic] rrf_k` knob removed (fusion is documented max-injection; configs carrying `rrf_k` still parse).
- **Eval corpus doubled to 22 memories / 17 golden cases**, adding paraphrase queries (no verbatim overlap with targets), distractor memories, and a coverage-sensitive case. New baseline: MRR 1.000 / NDCG@5 1.000 / hit@3 100% (old: 0.764 / 0.825 - measured with BM25 dead). Corpus-size caveat documented: SQLite bm25 IDF has no +1 smoothing, so a term in >=50% of a table's rows scores ~0 - keep type corpora at 6+ diverse rows.
- **Consolidation**: near-duplicate comparison materializes word sets once per record (was two HashSet builds per pair over an inherent O(N^2)); procedural memories compare by step SEQUENCE (LCS) - order-blind Jaccard scored `{test,build,deploy}` vs `{deploy,build,test}` at 1.0 and archived the newer one.

### Added - knowledge-formation loop
- **Distillation has triggers now**: `session_brief` reports the raw-session-import backlog and points at the `engram.distill` prompt; `engram maintain` reports the same backlog, runs the reflection pass on `--apply` (recurring failures became pending suggestions only if someone remembered the `reflect` command), and ages raw session-imports (>90 days, importance -> 0.2 - distilling into typed memories is the promotion path). The generated ENGRAM.md guide covers when to refine.
- **`[reflection] agent_confirm`** (default true): set false to enforce the documented "awaiting human confirmation" model - the MCP `confirm_suggestion` tool then refuses and points at `engram confirm-suggestion`.
- **Semantic robustness**: a failed embedder init (network hiccup during the one-time model fetch) retries every 10 minutes instead of disabling semantic search for the process lifetime; vector scoring borrows cached vectors instead of cloning every blob per query.

### Fixed - install/publish trust
- `install.sh` checksum verification is fail-closed (a missing `.sha256` asset previously installed an unverified binary silently) and `ENGRAM_VERSION=v0.6.0` no longer builds a `/download/vv0.6.0/` URL. `engram-common.sh` refuses to rewrite MCP client configs it cannot parse (it used to overwrite them with `{}`), release/CI build `aarch64-unknown-linux-gnu` on a native arm runner (install.sh accepted the target but no artifact existed - ARM Linux installs 404'd), and release tags run clippy/fmt like CI does.

## [0.6.0] - 2026-09-19

Iteration round 3 — the self-improving loop closes: retrieval quality is
measured (`eval`), adoption evidence is consumed (`tune`), memory is in
context without searching (`brief`), decisions age out (`supersedes`),
writes stop polluting (dedup), and capture spans clients (Codex).

### Added
- **`engram install-hooks` / `uninstall-hooks`**: one-command wiring for automatic memory capture — merges a `SessionEnd` entry invoking `engram hook` into Claude Code settings (project-level by default, `--global` for all projects). Preserves existing hooks, backs the file up to `settings.json.bak`, refuses to touch settings it cannot parse, and is idempotent. `init-guide` offers the same wiring interactively (`--hooks`/`--no-hooks` flags for scripts). `--brief` additionally wires a `SessionStart` entry running `engram brief` (context injection, see below).
- **`session_brief` MCP tool / `engram brief`**: one-call context assembly for session start — key decisions, recent failures, active procedures, and pending reflection suggestions as a compact text brief plus structured sections, within the memory token budget. Optional `focus` also returns top search hits for the task at hand. Decisions superseded by a newer one are excluded (current constraints only). Wire it to Claude Code's `SessionStart` hook via `install-hooks --brief` and memory is in context without the agent searching first.
- **`engram eval`**: retrieval-quality regression harness — seeds a golden engineering corpus into an in-memory DB (never touches the real store) and scores a golden query set (EN + 中文, all four memory types) through the REAL pipeline with the ACTIVE config. Reports per-case rank, MRR, NDCG@5, and primary-hit@3 (`--json` for machine output). Baselines are pinned by unit tests, so ranking changes must move the numbers consciously. The harness already surfaced a known weakness, documented in its tests: on multi-term OR-fallback queries a single-rare-term hit can outrank a lexically stronger match (query-term coverage is the candidate fix for the next ranking iteration).
- **`engram tune`**: closes the adoption feedback loop automatically — memories served ≥3 times with ≥50% adoption rate get +0.1 importance (severity for failures); served ≥5 times and never adopted get −0.1. Bounded (0.2..0.9), dry-run by default, `--apply` writes via the same path `mark_relevance` uses. Backed by a new per-event `adoptions` table (migration-free standalone table): `query_log.adopted` only counted per-query totals and could not say WHICH memory was adopted.
- **Decision supersede chain** (migration v7: `decision_memories.superseded_by`): `create_decision` accepts `supersedes` (CLI: `--supersedes`); the replaced decision stays searchable as history but is flagged (`superseded: true`, `superseded_by: <id>`) and score-halved + re-sorted so it cannot outrank its replacement. `architectural_decisions` excludes superseded records by default (`include_superseded: true` for history); re-superseding re-points the chain head. `update_memory` can also patch `superseded_by` directly.
- **Write-time exact-duplicate guard** (`[retrieval] write_dedup`, default on): `create_*` tools and CLI creates return the existing memory (`status: "duplicate"`) instead of storing a byte-identical copy — agents retry writes, and identical rows were pollution that only `consolidate` would later clean. Byte-exact only (same dedup text consolidation hashes); near-duplicates remain `consolidate --near` territory. Repo-level writers (`session-import` upsert, ingest dedup-by-commit) keep their own idempotency.
- **Codex CLI transcript support**: `session-import`/`engram hook` now parse both Claude Code and Codex CLI session JSONL (format sniffed per line) — user prompts/assistant conclusions from `message` items, file targets from `apply_patch` `*** Update/Add/Delete File:` markers, error evidence from failed `function_call_output`s. Automatic memory capture is no longer Claude-Code-only.

### Changed
- `session-import`/`hook` skip Codex-injected `<user_instructions>`/`<environment_context>` blocks, mirroring the Claude wrapper filter.
- `install-hooks` is idempotent per event (a SessionEnd entry no longer blocks installing a SessionStart entry); `uninstall-hooks` removes both wirings.
- CLI `USAGE` help now lists all dispatched commands (it previously omitted `get`/`maintain`/`stats`/`backup`/`export`/`import`).
- `record_adoption` records the memory type alongside the event (feeds `engram tune`).

## [0.5.0] - 2026-09-08

Iteration round 2 — feedback loop, write quality, ops, and engineering-debt payoff.

### Added
- **Adoption feedback loop**: `get_memory` records which search results were actually read (24h window), `query_stats` reports adoption counts/rates, and the new `mark_relevance` MCP tool lets the agent flag a result `useful` (+0.1 importance) or `irrelevant` (−0.1) — importance now evolves with real usage (migration v5 adds `query_log.adopted`).
- **`engram stats`**: one-glance observability — memory counts per type/project, entity graph size, reflection states, retrieval feedback (query volume, zero-hit and adoption rates, top adopted/unanswered queries).
- **`engram backup / export / import`**: SQLite hot backup (safe while the server runs, retention `--keep N`), and idempotent-by-id JSON export/import.
- **HTTP MCP transport** (`[http]` config, off by default): Streamable-HTTP subset on tiny_http (no async runtime) — `POST /mcp` with mandatory Bearer token; startup refuses an empty token.
- **`engram.distill` prompt**: refines raw `session-import` memories into clean typed memories (decisions / failures with root cause / procedures) with quality bars, then archives the originals.
- **Transcript error extraction**: `session-import`/`hook` now captures `is_error` tool results as failure evidence (`has-errors` tag) — raw material for failure memories and the reflection engine.
- **Cross-project global search**: `project_id = "*"` on `search_memory` spans all projects (global knowledge); semantic + graph paths honor it too.
- **`--features jieba`**: word-level Chinese tokenization (embedded jieba dictionary). A `meta` table records which tokenizer built the FTS index; switching builds triggers exactly one automatic rebuild.
- Transport test suite: the stdio transport (`run_transport`, now reader/writer-generic) is directly tested — parse vs invalid-request distinction, jsonrpc version check, notifications, panic isolation, the 16 MiB frame cap, multi-worker dispatch.
- Semantic stub tests: a deterministic embedder exercises fuse (vector-only materialization, cosine injection, filter enforcement) and the vector cache in CI — no model download needed.

### Changed
- **Contentless FTS5** (migration v6): shadow tables store the inverted index only — the document text is no longer duplicated, halving database size; search joins by rowid.
- **Cross-type BM25 calibration**: each type's scores are rescaled to `raw/type_best × sigmoid(type_best)`, so a weak match in one table no longer outranks a strong match in another.
- **decision/procedural importance** is a real field now (migration v4; tools accept `importance`, failure feedback maps to severity) — the reranker weight is no longer dead for those types.
- **Token budget covers the `results` array** too: over budget, detail fields are stripped from the lowest-ranked results first (`detail_omitted: true`, re-fetchable via `get_memory`); previously only the `context` field was bounded.
- Semantic: the embedding model loads lazily on first use (the ~90 MB first-run download no longer blocks the MCP initialize handshake), and vectors are cached per project with write-time invalidation (was: full reload + deserialize on every query).

### Engineering debt
- **MSRV bumped 1.75 → 1.85**: the dependency tree (candle/tokenizers/jieba → rand 0.9/0.10) now pulls edition-2024 manifests that cargo 1.75 cannot even parse under `--locked`; pinning dozens of transitive crates was judged unmaintainable. 1.85 is the first edition-2024-capable stable.
- `repository.rs` split into `schema.rs` (DDL/migrations/tokenization), `graph.rs` (entities/relations/neighbors), `embeddings.rs` (vector store) — 4,600 lines down to 3,200 in the core file.
- Composer dead code removed (`ContentType`/`detect_content_type`).
- CI: new `test-features` job runs the jieba + semantic test suites.

## [0.4.0] - 2026-09-08

Deep-review fix batch (2026-09-08 全链路审查, see `docs/deep-review-2026-09.md`) plus the first feedback-loop / write-automation / graph-retrieval iterations.

### Added
- **`engram hook`**: Claude Code hook entry point — reads the Stop/SessionEnd hook payload from stdin (`transcript_path`, `session_id`, `cwd`) and distills the transcript into a memory via session-import. Empty sessions report `skipped`, not an error. Makes memory formation zero-config (see README §Integration).
- **Session-import is idempotent per session**: re-importing the same `(project, session)` refreshes the existing episodic memory in place (upsert) instead of stacking near-duplicates — a `Stop` hook firing every turn now converges to exactly one memory that tracks the session as it grows. `SessionEnd` remains the recommended one-shot wiring.
- **Graph-based retrieval**: `search_memory` now appends up to 2 memories that share an entity (file/tool) with the top hits, marked `graph_neighbor: true` at fixed low rank — the relationship graph finally participates in search. Toggle with `[retrieval].graph_expansion` (default true).
- **Knowledge-gap report** in `engram maintain`: frequent queries that consistently return zero results (the cheapest signal for what memory to write next).
- **Orphan entity GC**: `engram gc --apply` now also deletes File/Tool entities no relation references (previously unbounded growth + `related_files` noise); `maintain` previews the count.
- **`[security] allowed_roots`** config: restrict `ingest_commits`/`collect_sources` `repo_path` to configured roots.
- MCP transport: JSON-RPC `jsonrpc` version validation, and `ping`/`tools/list`/`prompts/list`/`initialize` are answered inline so a long tool call cannot starve client health probes.

### Changed
- **Ranking math rebuilt**: weights normalized to sum 1.0 (relevance dominant at 0.5), BM25 sigmoid rescaled to the real FTS5 score range, type-prior spread narrowed, and intents now raise *relevance* instead of only the query-independent priors — previously the static `failure>decision>episodic>procedural` prior effectively decided cross-type ranking regardless of the query.
- **CJK search fixed for mixed-script text**: the preprocessor now splits CJK↔latin boundaries (`用Rust写` used to index as one unmatchable token) and preprocesses tags/files columns; schema migration v2 rebuilds existing FTS indexes with the new tokenization.
- **Multi-token queries try AND first**, falling back to OR on empty results (was always-OR: "rust memory system" matched anything containing "system").
- **FTS rowid alignment** (schema migration v2): FTS rows now share the main table's rowid, making update/delete FTS maintenance O(log n) instead of a full index scan per operation (verified via EXPLAIN QUERY PLAN).
- **git ingest is lazy**: the rev walk sorts by commit time and stops after N — the entire history (100k+ commits on monorepos) is no longer decoded to fetch the newest 20.
- **CLI `search` uses the full MCP pipeline** (intent → plan → rerank → optional semantic fuse); it was a bare-BM25 fork that ranked differently from the MCP tool.
- Milestone clustering splits themes on >30-day gaps: years-apart `fix` commits no longer merge into one meaningless "milestone".
- Tool failures now return MCP `result.isError = true` (business errors) or `-32602` (bad params / unknown tool) instead of blanket `-32603`; a broken config file is fatal for the MCP server too (it used to silently fall back to the default database — splitting data across two stores).
- Semantic (feature build): cosine scores are injected into relevance (they were computed then discarded), explicit `memory_type`/`tags`/`before` filters apply to vector-only hits, `update_memory` re-embeds changed text, embeddings truncate at the model's 512-token limit (long inputs used to OOM/near-hang), and model changes with zero vectors now point at `engram reindex`.
- Collector heuristics: TODO/NOTE no longer flood the annotation budget; py/sh/sql/lua `#`/`--` decision comments are recognized; CHANGELOG "Fixed" sections match exact words; repo-root `.circleci`/`.buildkite` configs are found; conventional-commit types are whitelist-checked; fix-detection scans the subject only; file collection walks are budgeted (entries/depth/time), deterministic (sorted), and read via streaming truncation (a multi-GB file can no longer OOM the collector).
- `repo_path` from MCP clients is validated (must exist, be a directory, not the home directory or `/`; optional allowlist above).

### Fixed
- `get_*`/`update_*` enforce `project_id` in SQL (isolation no longer depends on every caller remembering to check); update can no longer move a memory across projects.
- `limit` clamped to 1..=1000 and `days` to 0..=3650 on every tool (`limit=1000000` previously flowed into SQL; extreme `days` overflowed the timestamp arithmetic).
- Empty queries and typo'd `memory_type` values are loud errors instead of silent empty results; `prompts/get` validates required arguments.
- Startup no longer runs two full-table dedup writes on every command (one-time, index-existence guarded).
- Reflection re-arm: rejecting a proposal no longer silences the tag forever — it re-proposes after `min_occurrences` NEW failures (migration v3).
- near-dup consolidation pre-filters by length ratio before building word sets (the O(n²) hot path), and stale "time-window merging" docs corrected.

## [0.3.0] - 2026-09-07

Read-path completion, lifecycle automation, and a deep-review fix batch.

### Added
- **`get_memory` MCP tool** (and `engram get` CLI): fetch one memory's complete record by id — structured fields (root_cause/fix/prevention, context/rationale/tradeoffs, steps) were previously write-only.
- **`search_memory` returns full payloads**: results now carry each memory's type-specific fields plus tags, so agents read knowledge in one call instead of a teaser summary. New `tags` (any-match) and `before` filters; CLI `search` gains `--tag`/`--before`.
- **`engram session-import`**: distills a Claude Code session transcript (JSONL) into one episodic memory — wire it to a Stop/SessionEnd hook for zero-effort memory formation (see `docs/claude-code-setup.md` §7).
- **`engram maintain`**: one-shot health pass — exact-duplicate consolidation (soft-archive), FTS index rebuild (repairs orphans/missing rows/re-applies CJK preprocessing), `query_log` retention prune (new `[storage].query_log_retention_days`, default 90), staleness report (`--repo`), and a GC preview. Never physically deletes.
- **`rebuild_fts`** repository method powering the repair above.
- MCP `ping` method (liveness probe required by newer clients).

### Changed
- **Intent routing is now soft**: every search covers all four memory types; classified intent only adjusts reranker weights. Hard source-narrowing cost recall (a Workflow query could no longer surface a decision record).
- **Unified ranking**: the context composer no longer re-sorts by fixed type priority — it preserves the reranker's order, so `results` and `context` agree within one response.
- **`ingest_commits` clusters into milestones**: one episodic memory per Conventional-Commit (type, scope) theme instead of one per commit (the noisy output git_collector's own docs advise against). Dedup now happens *before* memory generation; count clamped to 1000 (CLI parity).
- `recent_failures` / `architectural_decisions` return complete records (root_cause/fix/prevention, context/tradeoffs).
- Tool `limit` defaults now come from `[retrieval].default_limit` (was a hardcoded protocol default of 10).
- Release profile uses `panic = "unwind"` + `catch_unwind` isolation in the stdio transport, so one panicking request returns a JSON-RPC internal error instead of killing the MCP server. (0.2.0's changelog claimed this; the code now matches.)
- `serverInfo.version` from `CARGO_PKG_VERSION` (was hardcoded "0.1.0").
- collect: one shared git history walk for the git + failures dimensions (was walked twice); commit handles are reused instead of re-loaded for the newest N.
- Keyword heuristics (ingest tags/importance, fix-commit detection) match on word boundaries — "fixture" no longer counts as "fix", "docker" as "docs".
- Collector classification (workflow/docs kinds) matches on repo-relative paths — the checkout location no longer skews buckets.
- CLI `update --set` parses values as JSON when possible (numbers/bools/arrays work; everything used to fail type-check as strings) and warns on unknown keys.
- Dead config knobs removed (`storage.wal_mode`, `mcp.transport`, `[graph]`); `mcp.worker_threads` is now validated (1–64).
- GC batches deletes per memory kind in one transaction (was one commit per row) and `per_type` now reports actually-deleted counts.

### Fixed
- **FTS `tags` migration backfill skipped CJK preprocessing**, making migrated Chinese content permanently unsearchable; backfill now goes through the same preprocessing as the write path.
- **Updating a nonexistent id created orphan FTS rows** and silently returned success; updates now fail loudly and skip the index write.
- **Updates didn't refresh entity links** — stale `related_files` edges for removed files/tools; update now rebuilds the memory's graph edges.
- **`confirm_suggestion` was not atomic** (three pooled connections, two transactions): a crash between them permanently wedged the suggestion at `pending` with a PK conflict on retry. Now one transaction, idempotent under retries; empty-step suggestions are refused.
- **Reflection suggestions resurrected**: `reject` no longer lets the same proposal come back on the next `reflect --apply`, and confirmed rules are not re-proposed (block on any prior suggestion for the tag).
- **`get_ingested_commits` counted archived memories**, permanently blocking re-import of their commits after archiving.
- Legacy DBs with duplicate graph relations no longer fail startup at `CREATE UNIQUE INDEX` (pre-index dedup, mirroring the reflection-suggestions pattern).
- CLI `search` (all types) no longer swallows database errors as empty results, and merges results across types by score instead of fixed type order.
- CLI `timeline`/`queries` use saturating day arithmetic (debug builds panicked on huge `--days`); `optional_num` rejects NaN/inf.
- `engram init` warns on a broken config instead of silently using defaults.
- CJK character detection now covers Hangul.

## [0.2.0] - 2026-07-20

Open-source readiness pass — see `docs/开源就绪修复计划.md` for the full plan.

### Added
- `SECURITY.md` — vulnerability disclosure policy, response SLA, and a documented threat model for a local-first MCP server.
- Supply-chain governance: `deny.toml` (cargo-deny) gating advisories/licenses/bans, plus a CI `audit` job.
- Dependabot configuration for Cargo dependencies and GitHub Actions.
- Declared Minimum Supported Rust Version (`rust-version = "1.75"` in `Cargo.toml`) verified by a dedicated CI `msrv` job.
- `rust-toolchain.toml` pinning the development toolchain.
- `CHANGELOG.md` and `CODE_OF_CONDUCT.md`.

### Changed
- Documentation aligned with reality: MCP tool count is 22 (was 18); the relationship graph is documented as SQLite-backed (indexed adjacency via `related_files`), not an in-memory petgraph engine.
- CI build matrix aligned with the release matrix (added `macos-13` / `x86_64-apple-darwin`).
- The Release workflow now runs `cargo test` before building any artifacts.

### Fixed
- **GC no longer deletes live memories**: physical deletion now requires `archived_at IS NOT NULL`, closing a race where a memory restored between GC candidate collection and deletion was silently destroyed.
- **Reflection uniqueness**: `reflection_suggestions` enforces uniqueness on `(project_id, pattern_tag)` for pending rows, preventing duplicate suggestions under concurrent reflection.
- **Removed dead code**: the in-memory `GraphEngine` (petgraph) module and its dependency — relationship data lives in SQLite tables.
- **Hardened test coverage**: `sanitize_fts_query` now has direct injection-vector unit tests; the misleadingly-named rollback test was fixed or renamed.
- DoS hardening: bounded request body size, clamped tool-input lengths/counts, and `catch_unwind` isolation so a future panic cannot abort the server.

## [0.1.0] - 2026-06

Initial public preview.

### Added
- SQLite + FTS5 storage with four memory types: Episodic, Decision, Failure, Procedural.
- MCP server over stdio transport.
- BM25 retrieval with intent classification, intent-based source routing, and reranking (recency + importance + type-prior, configurable).
- Relationship graph (entities + relations) powering `related_files`.
- Git integration (auto-ingest commits via pure-Rust `gix`).
- Project bootstrap (`collect_sources` + `engram.bootstrap` prompt).
- CLI interface.
- Memory lifecycle: `forget` / `restore` / `update` / `forget_batch` / `consolidate` (soft-delete + dedup).
- Reflection engine (failure → procedural suggestions, gated behind pending review).
- Embedding-based semantic search (candle + Reciprocal Rank Fusion, behind the opt-in `semantic` feature).
- Retrieval feedback loop (`query_log`, `query_stats`).
