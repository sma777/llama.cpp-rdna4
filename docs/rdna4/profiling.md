# Silicon Profiling (`rocprofv3` Hardware Traces on RDNA 4)

Every major optimization in this fork was guided directly by AMD `rocprofv3` hardware kernel & DMA timeline captures on the **AMD Radeon AI PRO R9700 (`gfx1201`)**.

---

## 1. Eliminating GPU Idle & Unlocking PCIe 5.0 SDMA Overlap (NemoChonk, `~45k` KV Cycle)

Initial profiling of sparse FlashAttention + host-streamed MoE exposed two hidden bottlenecks:
- **`18.6%` (`237.2 ms`) PURE GPU + DMA IDLE:** `3,953` shattered H2D copies (`38 µs` dead gap each) because same-backend MoE D2D copies ran on `compute_stream` and synchronized against `sdma_stream` on every cached expert, plus `53.0 ms` in single-threaded CPU `KQ_mask` fills.
- **Compute + DMA Overlap:** only **`0.4%`** (`0.7 ms`).

Enabling persistent GPU `cell_meta` implicit masks, same-backend D2D offloading, cross-split host prefetch, 2-pass WMMA indexing, and bitonic/warp `top_k` transformed utilization:

| Metric (`~45k` KV cycle, per 1k tokens) | Stock upstream | This fork | Delta |
|---|---:|---:|---:|
| **GPU Compute Utilization** | `66.7%` | **`89.6%`** | **`+22.9 pp`** |
| **Pure GPU + DMA Idle** | `18.6%` | **`2.4%`** | **`-90.2%` idle eliminated** |
| **DMA Hidden Behind Compute** | `0.4%` (`0.7 ms`) | **`76.6%` (`505.6 ms`)** | **Full-pipeline overlap** |
| **PCIe 5.0 Effective Bandwidth / Copies** | `3,953` shattered copies | **`55.6 GB/s`** (`211` copies) | **`18.7×` fewer copies** |
| **`lightning_indexer`** | `37.0 ms / 1k-tok` | **`17.15 ms / 1k-tok`** | **`2.16×`** |
| **`top_k_radix_select_skip`** | `16.6 ms / 1k-tok` | **`< 1.7 ms / 1k-tok`** | **`~10×`** |
| **Decode `top_k_rows`** | `61.0 µs / call` | **`7.3 µs / call`** | **`8.35×`** |

---

## 2. Kernel-Level Trace: WMMA `Q8_0` FA, Lookahead Ring & Remaining Fusions (NemoChonk)

End-to-end capture of the same mixed workload (`57k` cold prefill + `1.8k` incremental + `256`-token decode), `1M` unified ctx, `-ub 4096 -b 4096`, `Q8_0` KV:

### Overall Wall-Clock & Compute/DMA Overlap (Full Fork)

| Trace Metric | Full Fork |
|---|---:|
| **Total Wall Span (GPU+DMA)** | **`36,416.1 ms`** |
| **Kernel Execution Sum** | **`24,478.1 ms`** (`436,364` launches) |
| **Total H2D PCIe Traffic** | `621.34 GB` |
| **DMA Hidden Behind Compute** | **`8,733.0 ms` (`76.2%`)** |
| **Exposed (Un-hidden) DMA** | **`2,733.8 ms`** |

### Kernel Times (Full Fork)

| Subsystem / Kernel | Time | Notes |
|---|---:|---|
| **FlashAttention (Prefill `DKQ=DV=256, Q8_0`)** | **`1,821.6 ms`** (`135×` WMMA) | `≈3×` vs the F16-convert path ([benchmarks](benchmarks.md) §7 microbench) |
| **FlashAttention Combine** | **`8.1 ms`** | |
| **SSM Conv (fused)** | **`468.7 ms`** | single fused kernel (`4.45×` microbench vs the unfused upstream path) |
| **MoE ID Routing (`mm_ids_helper`)** | **out of the Top 20** | 3-stage parallel (`4.59×` microbench vs the serial upstream helper) |
| **Sparse `top_k_rows_grouped` (in-LDS)** | **`255.3 ms`** | in-LDS dedup, concat eliminated |
| **GDN `Q`/`V` Padding (`pad_f32`)** | **`19.4 ms`** | zero-column / zero-pad skip |

### Remaining Top Kernels & Decode Sync Ceiling (`rocprofv3`)

| Rank | Kernel | Total Time | Calls | Bottleneck Class |
|---:|---|---:|---:|---|
| 1 | `mul_mat_q<MXFP4, 80>` (RDNA 4 MMQ routed experts) | `3,354.5 ms` | `2,380` | Compute + GDDR6 / PCIe 5.0 |
| 2 | `mul_mat_vec_f_bf16_vec8_hip` (Wave32 BF16 GEMV) | `1,941.7 ms` | `43,014` | **`598–627 GB/s` (`93–98%` GDDR6 peak!)** |
| 3 | `gated_delta_net_cuda<float, 128, r=3>` (strict FP32 GDN) | `1,827.9 ms` | `4,928` | Strict FP32 recurrent math |
| 4 | `flash_attn_ext_f16<256, 256, 4, 8, Q8_0>` (WMMA FA) | `1,821.6 ms` | `135` | RDNA 4 WMMA tensor cores |
| 5 | `quantize_mmq_q8_1` (activation quantizer) | `1,331.6 ms` | `600` | Memory bandwidth |
| 6 | `softcap_relu_sqr_f32_vec4` (fused 5-op FFN) | `1,243.1 ms` | `10,084` | Memory bandwidth |
| 7 | `lightning_indexer_kernel_tile_wmma` (2-pass WMMA) | `907.7 ms` | `8,298` | RDNA 4 WMMA tensor cores |
| 8 | `hipBLASLt` GEMM (`MT128x128x32`) | `2,474.7 ms` *(top 4 shapes)* | `2,476` | RDNA 4 WMMA tensor cores |

A follow-up `rocprofv3` `--hip-runtime-trace` capture on steady-state 256-token MTP-2 decode confirmed that dense BF16 GEMV kernels already run at **598–627 GB/s (`93–98%` of R9700's 640 GB/s GDDR6 ceiling)** and PCIe 5.0 H2D SDMA runs at **47.5 GB/s**, while lazy `host_read_events` + the `256 KiB` SDMA threshold cut `hipStreamSynchronize` calls **`10,686× → 4,081×`** (`-1,148.7 ms` host sync overhead) and `hipStreamWaitEvent` **`9,554× → 3,441×`** (`-16.3 ms`).

---

## 3. ISA Register & Spill Discipline (RDNA 4 `gfx1201`)

- **`flash_attn_ext_f16` (direct `Q8_0` WMMA, `DKQ=256`):** `Q_in_reg=false` slashed per-lane scratch spills **`408–460 B → 76 B`**, enabling high wave occupancy alongside `16×16×16` WMMA.
- **`top_k_rows_grouped_lds_kernel`:** `0 B` spills, pure in-LDS bitonic dedup (`256` threads / `8,192` keys).
- **`lightning_indexer_kernel_vec_small_heads`:** `71` VGPRs, `0 B` spills, `2.3 KiB` LDS.
- **`hc3_read_rms_norm_f32_kernel` / `hc3_write_f32_vec4_kernel`:** `26–30` VGPRs, `0 B` spills.

---

## 4. Muse Glimmer 1.5 — `Q4_K` MMQ Prefill Profile

`rocprofv3` kernel-trace + memory-copy-trace of a 1-chunk perplexity pass (upstream `24cb04996` reference):

- **Kernel busy `6,394 ms`, trace span `8,543 ms` → `25.2%` idle / host-submission gap.** `1,769` copies / `357 ms` / `18.6 GB`, `0` copies overlapping kernels.

| Rank | Kernel | Total Time | Calls | Share |
|---:|---|---:|---:|---:|
| 1 | **`mul_mat_q<Q4_K>` (RDNA 4 WMMA)** | **`5,256 ms`** | `6,616` | **`82.2%` of kernel busy** |
| 2 | `flash_attn_ext_f16<128,128,8,8>` | `409 ms` | `832` | `6.4%` |
| 3 | `unary_gated` (SiLU) | `148 ms` | — | `2.3%` |
| 4 | `quantize_mmq_q8_1` | `140 ms` | `6,624` | `2.2%` |
| 5 | `rms_norm_f32` (+ mul) | `92 + 37 ms` | — | `2.0%` |
| 6 | `rms_norm_mul_rope` | `33 ms` | — | `0.5%` |
| 7 | FA `stream_k_fixup` | `30 ms` | — | `0.5%` |
| 8 | `mul_mat_vec_q` | `30 ms` | — | `0.5%` |
| — | `sigmoid` gated / `fwht` / softcap / scale / `dequantize_q8_0_f16` | `20 / 33 / 22 / 5 ms` | — | remainder |

**Takeaway:** dense Glimmer prefill is dominated by `Q4_K` MMQ (`82.2%`) — the RDNA 4 WMMA integer-dot path is already the right kernel; the remaining headroom is activation-quantizer reuse and the host-submission gap (section 5), not the GEMM itself. Dense decode is GDDR6-bandwidth-bound (`34.0 t/s` dense; DFlash2 lifts it `1.8×–4.5×`).

---

## 5. The Residual `+3.3%` Host Inter-Kernel Gap — Root Cause

Muse Glimmer PPL wall: fork **`43.5 s`** vs reference **`42.1 s`** (`+3.3%`), **PPL bit-exact**. The delta is *not* GPU work:

- **GPU kernel busy parity** under `rocprofv3` (`6,370` vs `6,393 ms/chunk`); the fork's `Q4_K` MMQ is slightly *faster* per shape; FlashAttention identical.
- **Entire delta is host submission latency:** median inter-kernel gap **`14.5 µs` (fork) vs `3.3 µs` (reference)**; gaps inflate after pool-scratch ops (MMQ / quantize / FA-mma / fixup).

**Ruled out by measurement:**
- Clocks (identical `sclk`/`mclk` samples), kernel ISA (identical VGPR / LDS / scratch / kernarg / grid), copy overlap (`5.5 ms/chunk`), HIP graphs (gap persists with `GGML_CUDA_DISABLE_GRAPHS=1`), extra threads (`19` vs `19`, workers idle), backend dispatch (a host-side probe measured `1.5–2.4 µs/compute` on **both** builds), and every fork toggle (all-off did not help).

**The SDMA per-node range check is *not* the cause.** In `ggml-cuda.cu` the per-node `ggml_backend_cuda_sdma_wait_node()` is gated behind `!use_cuda_graph` — with HIP graphs enabled (this build) it is **skipped entirely during graph replay**. Even on the non-graph path, both `sdma_wait_node()` and the `sdma_node_overlaps()` assert early-return on `!sdma_in_flight` (a single boolean), so when no MoE uploads are in flight (`n_copies == 0`, and Glimmer is dense with **no MoE cache**) the check is `O(1)`, not a range scan.

**Attribution:** diffuse host-side overhead in the scheduler / `llama` layer *above* the backend (MoE-cache machinery, `fused_kv_rows` probing, and extra graph splits that exist even for dense models). Server prefill/decode are GPU-bound and unaffected (see [benchmarks](benchmarks.md) §8). Upstream work on asynchronous scheduler copies, per-topology graph arenas, and skipping the per-step speculative prompt copy targets exactly this class of host overhead.