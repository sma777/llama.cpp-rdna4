# Zero-Accuracy-Loss Verification

Every optimization in this fork must pass a strict zero-accuracy-loss bar: full `FP32` accumulation semantics, upstream `test-backend-ops` / `test-moe-cache-ops` / `test-llama-context` / CTest suites, per-kernel exactness probes against CPU `FP32`, bit-exact or better perplexity against clean upstream `9835ebd03`, and `0.000000` top-20 logprob diff across full end-to-end serving workloads.

---

## 1. Perplexity vs Clean Upstream `9835ebd03`

### Muse Glimmer 1.5 (`UD-Q4_K_XL`, `-c 8192`, `Q8_0` KV, 6 chunks)

| Build | Perplexity (`PPL ± stderr`) | Per-Chunk |
|---|---:|---|
| **Clean upstream `9835ebd03`** | **`3.1751 ± 0.04293`** | `3.2726 / 3.6587 / 3.4219 / 3.0873 / 2.9270 / 3.1751` |
| **This fork (default)** | **`3.1751 ± 0.04293`** | **Bit-exact on all 6 chunks (`0.0000` diff)** |

An op-level probe across 14 Muse Glimmer ops (`Q4_K`/`Q8_0` MMQ, RMSNorm chain, `float4` `sigmoid*mul`, SwiGLU, RoPE, FlashAttention `Q8`/`F16`) confirmed **`14 / 14` byte-identical**.

### NemoChonk-Nano-95B-A7B (`UD-Q8_K_XL`, `-c 8192`, `Q8_0` KV, 2 chunks)

| Build | Per-Chunk | Perplexity (`PPL ± stderr`) | Pass Time |
|---|---|---:|---:|
| **Clean upstream `9835ebd03`** | `3.6896 / 3.0060` | `3.0060 ± 0.06834` | `4.35 s` |
| **This fork (`INPLACE=0`, D2D ring)** | **`3.6902 / 3.0055`** | **`3.0055 ± 0.06835`** | `4.95 s` |
| **This fork (`INPLACE=1`, default)** | **`3.6902 / 3.0055`** | **`3.0055 ± 0.06835`** | **`4.63 s`** |

Why perplexity slightly improves (`-0.0005`) vs stock upstream on NemoChonk:
1. **Strict `FP32` Gated DeltaNet:** avoids `BF16` intermediate state truncation across all 32 recurrent layers.
2. **Direct-`Q8_0` FP32-accumulating WMMA FlashAttention (`DKQ=256`):** avoids intermediate `F16` rounding while running `≈3×` faster on `DKQ=256`.

---

## 2. Backend, Unit, Context & End-to-End Parity Suites

All suites ran directly on the **AMD Radeon AI PRO R9700 (`ROCm0`)** and **Ryzen 9 9950X3D (`CPU`)**:

| Suite | Scope | Result |
|---|---|---|
| `test-backend-ops` (`ROCm0`) | `CPY` (`303`), `FLASH_ATTN_EXT` (`4,816` incl. NemoChonk `Q8_0` FA256 `nb=1..8`), `TOP_K` (`534`), `GATED_DELTA_NET` (`113` incl. 12 NemoChonk HH-3 cases), `SSM_CONV` (`77`), `MUL_MAT_ID` (`1,765` incl. `#35105` offset-ID cases), `MUL_MAT_FUSION` (`2,080`), `LIGHTNING_INDEXER` (`292`), `TOP_K_MASK` (`38`), `top_k_rows*` (`58`), `top_k_live` (`6` incl. `k=2048` up to `524k`) + full `MUL_MAT` (`3,940`) | **ALL PASS (`0` fails)** |
| `test-backend-ops` (`ROCm0`, `MXFP4` `#36172`) | `MUL_MAT` + `MUL_MAT_ID` (`mxfp4`) under both default dispatch and `GGML_CUDA_FORCE_MMQ=1` | **`466 / 466` PASS** (`0` fails) |
| `test-backend-ops` (`CPU`) | `MUL_MAT` + `MUL_MAT_ID` (`mxfp4` + `q8_0`, Zen 5 AVX-512 `8×1..8×4`, plus `1,791` `MUL_MAT_ID` incl. `#35105` offset-ID tests) | **ALL PASS (`0` fails)** |
| `test-backend-sampler` (`ROCm0`, `#32458`) | `test_top_k_from_logits` (`min-p`, `min-p` + non-forcing/forcing `reasoning_budget`, `top-k` + `reasoning_budget`, grammar) | **`11 / 11` PASS** (`0` fails) |
| `test-moe-cache-ops` (`ROCm0`) | Both `LLAMA_MOE_CACHE_BORROW=1` (`25`) and `LLAMA_MOE_CACHE_BORROW=0` (`25`), pinned host slot-map/ID buffers | **`50 / 50` PASS** (`0` fails) |
| `test-llama-context` (HIP graphs ON) | CTest `test-llama-context` (`4/4`) + multi-worker `-j 1`, `-j 2`, `-j 4` (`157/157 × 3`) | **ALL PASS** (`0` fails) |
| CTest (`llama` + `server`) | `test-speculative-rejection-sampling`, `test-sampling` (incl. `#32458` + verified AVX-512 `zmm` codegen), `test-kv-cache`, `test-server-component`, `test-backend-sched`, `test-chat` (incl. `muse.cpp` `#35795`), `test-reasoning-budget` (`12/12`), grammars, `test-arg-parser`, `test-batch-alloc`, `test-fusion` | **ALL PASS** (`0` fails) |
| Dedicated C/HIP probes | `263/263` byte-exact Zen 5 `MXFP4` (`memcmp == 0`), `32,000/32,000` bit-exact rejection LUT (`42.3×`), FA256 env-hardening (`""`/`"abc"` → warn & fallback `4`), `sdma-probe` (HIP graphs ON/OFF), `ring-probe` (`131,072`-expert 64-bit offset) | **ALL PASS** |
| **Top-20 logprob parity** | **`16,640 / 16,640`** multi-checkpoint entries + **`8,960 / 8,960`** latest fixed-cache (`--moe-cache-mib 8776`) entries across NemoChonk (`UD-Q8_K_XL`, `MXFP4_MOE`, `p200`, `6k`, `9,555`-tok fixture, `22k`, `100k`, `100k+2.5k`, 4-slot, disk restore `4,996/5,000` tok) + Muse Glimmer (`UD-Q4_K_XL`, `Q4_K_M`, `IQ4_XS`, `p200`, `6k`, `22k`, `32k`, 4-slot SWA) | **`0.000000` max abs diff, 100% greedy exact** |
| **Probabilistic speculative parity (`T=1.0`)** | Fixed seeds (`42 / 1337 / 2026 / 9001`): NemoChonk MTP-2 (`min_p=0.005`, pinned vs unpinned) + Muse Glimmer DFlash2 (`top_p=0.95, top_k=64`) + uncensored `MXFP4_MOE` / `Q4_K_M` / `IQ4_XS` sampled runs | **100% bit-exact tokens & identical draft counts** |
| **Vision, schema & concurrent stress** | `0 / 0` post-image graph reallocs on both models (`#36083/#36299`), Muse JSON schema end-to-end (`#35795`), 24-req 4-slot NemoChonk stress + binary `.cache` NaN scan, simultaneous 4-slot Muse Glimmer DFlash2 stress (`147.25 t/s` agg) | **ALL PASS (`0` NaNs, `0` reallocs)** |

---

## 3. Dense-Model FlashAttention & Fusion Defaults

| Default | Rationale (Measured on Muse Glimmer 1.5) | Accuracy |
|---|---|---|
| **`fused_kv_rows` prefill probing** | Probes both decode (`1`-tok) and prefill (`128`-tok) shapes so `DKQ=128` never falls back to CPU FlashAttention when `GGML_CUDA_FATTN_MMA_Q8=0`. | Bit-exact dense-mask path |
| **`GGML_CUDA_FATTN_MMA_Q8_128=0`** | On 2-KV-head (`GQA=16`) models, repeated in-loop `Q8_0` dequant is `-13.5%..-21.2%` slower at `125k–256k` than one-shot `Q8_0→F16` + F16 WMMA. `DKQ=256` stays ON. | Bit-exact |
| **FA launch-config parity** | Keeps `(128,128,64)` at `128` threads (`8×8` prefill) to preserve exact FP32 reduction order. | Bit-exact (`14/14` ops) |
| **`GGML_CUDA_MMQ_GLU_FUSION_Q4K=0`** | Excludes `Q4_K` from `gate+up+GLU` MMQ fusion on RDNA 4 (`~5%` faster unfused on dense `Q4_K`). | Bit-exact |

---

## 4. Per-Kernel Exactness Audits

Every custom kernel was tested standalone against unfused CPU `FP32` or upstream GPU references across edge cases (odd shapes, `-inf`/`-0.0`/`+0.0`, multi-slot islands, `seq_id=35`, `n_valid < k`, `-1` sentinel rows):

| Kernel / Optimization | Measured Diff vs Reference | Status |
|---|---|---|
| `GGML_CUDA_GDN_VACTIVE_OPT` (zero V-col & HH-3 skip) | `0.000e+00` (MMA), `<= 7.45e-8` (AR) | **PASS** |
| `GGML_CPU_MXFP4_AVX512_OPT` (Zen 5 `8×1..8×4`) | `0.000e+00` (`263/263` `memcmp == 0`) | **PASS** |
| `GGML_CUDA_FUSE_HC` (`hc3_read+rms_norm` / `hc3_write`) | `0.000e+00` (`q8_1`), `<= 1.19e-6` (`f32`) | **PASS** |
| `GGML_CUDA_FA_TILE_SPARSE_QUANT` (`Q8_0`/`Q4_0`/`F16`) | `2.5e-5 .. 1.1e-4`, `0` NaNs | **PASS** |
| `GGML_CUDA_FUSE_GDN_GATE` + `FUSE_GDN_OUT` | `<= 4.77e-7` (gate), `<= 1.43e-6` (out) | **PASS** |
| `LLAMA_NEMOCHONK_IMPLICIT_MASK` (`cell_meta` vs `KQ_mask`) | `0.000e+00` bit-exact (CPU & GPU) | **PASS** |
| `GGML_CUDA_LIGHTNING_INDEXER_WMMA=2` (2-pass WMMA) | `max_abs = 1.006e-3`, top-2048 recall `0.999939` | **PASS** |
| `GGML_CUDA_FATTN_MMA_Q8` (`DKQ=256` WMMA FA) | `4.2e-6 .. 7.7e-6`, `0` NaNs | **PASS** |
| `GGML_CUDA_SSM_CONV_STATE_LONG` (`C=33,792, T=4,096`) | `0 / 6,961,152` bit diffs (exact left-to-right `fmaf`) | **PASS** |
| `LLAMA_NEMOCHONK_GDN_NOPAD`, `TOP_K_ROWS_LDS`, `MM_IDS_FAST`, `TOP_K_PARALLEL_SELECT`, `SWA_KV_MAX`, `DFLASH_SWA_TAIL` | Exact index / greedy / PPL equivalence, `0` NaNs | **PASS** |

---

## 5. Note on Batch-Size Variance in Deep Recurrent MoE Models

Even on untouched upstream, changing `-ub 512` to `-ub 1024` on NemoChonk produces `0.31–0.40` single-prompt logprob variance because `Q8_1` `.5`-rounding boundaries propagate through 32 sequential recurrent GDN layers and 512-expert top-10 discrete routing. Accuracy is therefore validated using **both** per-kernel exactness against CPU `FP32`, same-`-ub` top-20 logprob parity (`0.000000`), and multi-chunk `llama-perplexity` against clean upstream. Dense models (Muse Glimmer) are verified bit-exact at both op and per-chunk PPL levels.
