# Empirical Findings & Audited Upstream PRs

Not every promising optimization or open upstream PR actually improves throughput or preserves accuracy on **AMD RDNA 4 (`gfx1201`) + dual-CCD Zen 5 (Ryzen 9 9950X3D)** under a strict **zero-accuracy-loss (`0.000000` top-20 logprob diff, `0.0000` PPL diff)** bar.

This document summarizes what was tested on real silicon — both what **failed, drifted, or regressed** (and was disabled or excluded) and what **passed and remains enabled by default**.

---

## 1. Candidates & Upstream PRs That Failed, Drifted, or Regressed

| Candidate / Upstream PR | Expected Benefit | Measured Reality on R9700 + 9950X3D | Resolution |
|---|---|---|---|
| **PR `#33411`** *(RDNA 4 `mul_mat_q_few_hip`)* | Faster small-batch (`n=1..8`) quantized HIP GEMM on `gfx1201` | Hit a Clang 24 / ROCm 10.2 `708 B` register spill on `Q8_0` (`-77%`); even after curing the spill (`nstages=1`), end-to-end server parity caught **silent numerical divergence on `gfx1201`** (persisted with `GGML_CUDA_DISABLE_GRAPHS=1`): Glimmer `22k` `max_abs_logprob_diff = 12.48` (DFlash2 acceptance collapsed `34.65% → 14.19%`, `101.4 → 55.9 t/s`), Glimmer `6k` `3.20` (`0.68` graphs-off), `0/3` sampled seed match on both models | **Excluded** (reverted; exact `0.000000` parity restored) |
| **PR `#36325`** *(FA `fattn_limit_KQ_sum` + `VKQ_batch`)* | Lower FlashAttention overhead on tiled KV paths | **Degraded perplexity on both models:** NemoChonk `3.0055 → 3.0056` (`+13.5%` slower PPL wall time `22.24 → 25.72 s`), Muse Glimmer `3.1751 → 3.1759` | **Excluded** (reverted; bit-exact `3.0055` / `3.1751` restored) |
| **PR `#33537`** *(DFlash output-row slicing & `has_encoder`)* | Reclaim ~500–600 MiB draft compute VRAM | Saved **`0 MiB` VRAM** (`+29–45 MiB` actual) on R9700 with DFlash2 while regressing Muse Glimmer `6k` prefill **`-10.5% to -10.9%`** and decode **`-3.1% to -4.1%`** | **Excluded** (reverted; Glimmer `6k` recovered `1,180 → 1,190 t/s`) |
| **Unreviewed prompt-cache PRs (`#25592`, `#33177`, `#35981`)** | Avoid full prompt re-prefill on partial prefix edits | `#25592`: `0` reviews & known speculative-decoding bug (`#25819`); `#33177`: `0` reviews & degrades sparse-attention indexer models; `#35981`: `0` reviews, 1-slot Metal prototype | **Excluded** (real-world agent re-prefills were traced to client mid-history rewriting + small `--cache-ram` / FIFO checkpoints) |
| **PR `#34600`** *(16-row dynamic atomic CPU `MUL_MAT_ID`)* | Balance CCD0 V-Cache vs CCD1 clock stragglers | **Regressed 16-thread small-batch `MXFP4` by `-2%` to `-6%`** (`n=1/4/8`) from cross-CCD atomic contention | **Defaulted OFF** (`GGML_CPU_MMID_DYNAMIC_SMALL=0`); static partitioning delivers **`+15%..+22%`** |
| **PR `#35190`** *(RDNA 4 MMVQ warp/block widening)* | Higher decode GEMV bandwidth | **Numerical drift:** shifted 2 top-20 logprob rows on Muse Glimmer `p200` by **`0.184`** with no NemoChonk gain | **Defaulted OFF** (`GGML_CUDA_MMVQ_RDNA4_TUNED=0`) |
| **PR `#31156`** *(multi-topology graph arenas)* | Cut graph rebuild overhead across changing shapes | **Regressed both models:** slowed NemoChonk and caused `3` extra graph reallocs (`-3.8%` cold pp) on Muse Glimmer | **Defaulted OFF** (`LLAMA_GRAPH_ARENAS_DISABLE=1`) |
| **Direct-`Q8_0` WMMA FA on `Q=2/3` (`MIN_Q=2`)** | Faster MTP-2 verification (`Q=3`) | **Numerical drift:** shifted NemoChonk top-20 logprobs by up to **`0.945`** on all 3 parity prompts | **Default kept at `4`** (with strict malformed-env fallback) |
| **512-block `top_k` `BLOCK_SKIP`** | Finer sparsity skipping at `380k–1M` context | **Regressed `380k` by `-5.2%` to `-7.7%`** (`8×` higher radix histogram traffic) | **Default kept at `64`** (`+85 t/s` cold & `+93 t/s` incr at `380k`) |
| **64-bit `int64_t` inside `mmq-load-tiles.cuh` K-loops** | Prevent 32-bit `offset_x` overflow on huge MoE banks | **Regressed Muse Glimmer `Q4_K` prefill by `-7.5%` to `-13%`** | **Fixed properly:** kept 32-bit tile loaders and hoisted a single 64-bit `offset_x * bs_x` shift outside the K-loop |
| **Unconditional GDN zero-padding (`hh=0,1` & `col>=64`)** | Zero unused slice elements for generic callers | **6× global VRAM writes (`~5 GiB/ubatch`)** across 32 NemoChonk layers (`-6.1%` GDN) | **Fixed cleanly:** generic callers stay zero-filled; NemoChonk opts out via `op_params[5]=1` |
| **Unconditional `sdma_need_war` on `<32 KiB` copies** | Prevent WAR hazards after main-stream fallbacks | Stalled unrelated MoE SDMA prefetches (`-1%` pp & tg) | **Replaced with address-range overlap tracking (`sdma_main_ranges`)** |
| **NemoChonk MTP `n_max=3` / `4`** | Longer draft chains | `n_max=3` crosses `Q=4` FA (`0.45–1.40` logprob drift) and drops `par4`; `n_max=4` regresses everywhere | **Keep `--spec-draft-n-max 2`** |
| **Direct-`Q8_0` WMMA FA on `DKQ=128` 2-KV-head (`GQA=16`)** | Avoid `Q8_0→F16` KV conversion on Muse Glimmer | Repeated in-loop dequant lost to one-shot convert + F16 WMMA (`125k -13.5%`, `256k -21.2%`) | **Defaulted OFF** (`GGML_CUDA_FATTN_MMA_Q8_128=0`); `DKQ=256` stays ON (`≈3×`) |
| **`Q4_K` `gate+up+GLU` MMQ fusion on RDNA 4** | Fuse dense FFN projections | **`~5%` slower** on dense `Q4_K` (`+293 ms/chunk`) | **Excluded `Q4_K` on RDNA 4 by default** |
| **HIP shader small-D2D copy kernel (PR `#28178`)** | Faster small D2D copies via compute shader | **Regressed 4-slot MoE decode (`par4`) by `-6.4%`** from CU contention | **Defaulted OFF on RDNA 4** (`GGML_CUDA_CPY_D2D_KERNEL_MAX=0`) |
| **GDN `float4` LDS transpose + wave-balanced `num_warps`** | Coalesced 128-bit loads & higher occupancy | **`rocprofv3`: `-35%` on `22k` prefill** (`+258.8 ms`) and **`-22%` on decode** (`+11.4 ms`) | **Reverted** |
| **16-way privatized LDS `top_k` histogram + decode `blocks_per_row`** | Reduce LDS atomic contention | **`rocprofv3`: `-91%` on `22k` prefill** (`27.9 → 53.2 ms`) and `-1.7%..-4.1%` decode | **Reverted** |
| **HIP grouped MMVQ / Deferred post-verify `process_ranges()`** | Fewer decode launches / skip rejected draft work | Slower on both models (`-1.0%..-1.3%` from losing CPU-sampling / `ctx_dft` overlap) | **Reverted** |
| **Lower MoE ring threshold (`min_sel_per_exp < 8`) or copy coalescing** | Reduce latency on `33..409`-tok short prompts | **Regressed by `+20%` to `+99%`** (`435–651 ms` default vs `662–1,063 ms`) | **Kept defaults (`min_sel_per_exp=8`, `copy_coalesce=0`)** |

---

## 2. Verified Wins Enabled by Default

Every active optimization passed full correctness verification (`0.000000` top-20 logprob diff across `16,640` entries, `0.0000` PPL diff, bit-exact `T=1.0` speculative sampling, full ROCm0/CPU/CTest suites) and real-world throughput checks:

1. **Decode sync, pinned MoE host buffers & SDMA overhead reduction:** Lazy stream-ordered `host_read_events` (`hipStreamSynchronize` `10,686× → 4,081×`), pinned `ROCm_Host` MoE cache slot-map/ID buffers + coalesced `sdma_done_ev` (`+1.5%–4.0%` additional NemoChonk decode), `256 KiB` SDMA H2D threshold (`hipStreamWaitEvent` `9,554× → 3,441×`), pure-tensor `GGML_OP_CUSTOM` SDMA whitelist, and `sched_dirty` idle-sync skip.
2. **Speculative & hybrid GPU/CPU sampling:** Conditional `common_sampler_clone()` (eliminates ~3 MiB/step copy on MTP-2), skip redundant `seq_rm` on full acceptance, `4`-slot `gf_res_prev` DFlash2 graph key + batched multi-slot inject, `O(|cur_p| + |q|)` rejection-sampling LUT (`42.3×` faster, bit-exact), and hybrid `#32458` GPU `top_k` + runtime-dispatched AVX-512 `min_p` prefilter (including non-forcing `reasoning_budget` fix).
3. **Aligned 32-bit `MXFP4` MMQ loads (`#36172`) & sparse `n_kv_max` bound (`#35176`):** `+0.5%–1.2%` across NemoChonk `MXFP4_MOE` prefill and decode (`0.000000` logprob diff, `466/466` `MXFP4` ops passing both default and `FORCE_MMQ=1`).
4. **RDNA 4 decode & prefill micro-kernels:** `mmq-few` dead-half skip, vectorized 32/64-bit `Q8_0` FA loads, zero-LDS `Q=1..7` `lightning_indexer`, wave32 `shfl_xor` `top_k_mask`, 128T `uint4` `Q8_0→F16` dequantizer, $O(T+E)$ `ggml_cuda_mul_mat_id` counting sort (`#36189`), and `mmq-vec-dot` `dA` hoist (`+4.3%` `MXFP4`).
5. **Serving, vision & prompt-cache robustness:** Conversation-switch prompt-cache save (`#35898`, restoring `2,191 / 2,207` tokens, `>99%` prefill saved), post-image worst-case graph reservation (`#36083/#36299`, `0 / 0` post-image reallocs), Muse `response_format` JSON schema prompt injection (`#35795`), `--swa-full` full-cell save/restore (`#35961`), and exponentially stepped `--moe-cache-fit` retries (`#34469`).
6. **Byte-exact Zen 5 AVX-512 `MXFP4` (`8×1..8×4`) + `quantize_row_q8_0`:** `263/263` byte-identical shapes with `+15.3%..+33.2%` faster 16-thread `MUL_MAT_ID` and `+32%` faster activation quantization.
7. **Zero-D2D in-place `3 × 180` MoE streaming ring + range-tracked SDMA overlap:** `+10.8%` `22k` prefill over D2D ring, `+473–551 MiB` VRAM reclaimed, `76.2%` DMA hidden behind compute.
8. **Sparse attention, strict-`FP32` GDN & dense SWA:** Persistent `cell_meta` implicit mask (`+4,089 MiB` VRAM), direct-`Q8_0` `DKQ=256` WMMA FA (`≈3×`), 2-pass exact WMMA `lightning_indexer` (`2.22×`), fused `top_k_rows_to_mask` & NaN-hardened `top_k_live`, strict-`FP32` unpadded Householder-3 GDN (`2.17×`), fused `ssm_conv_state_long_f32` (`4.45×`, `0`-bit diff), parallel `mm_ids_helper` (`4.59×`), and SWA KV bounding + DFlash2 prompt tail (`+1.3%–2.5%` on Muse Glimmer).
9. **Audit hardening:** Strict `GGML_CUDA_FATTN_Q8_256_MIN_Q` parsing, `GGML_CUDA_FA_TILE_SPARSE_QUANT=0` diagnostic switch fix, `flush_host_read()` on scheduler error returns, XTC `cur_p` offset preservation in sampler clone/copy, pre-sized MoE ring `loc_cap`, fusion boundary guards across pending SDMA/forks, aliasing and PDL sync fixes, duplicate SWA KV position tracking, DFlash2 checkpoint history verification, and `lightning_indexer` FP16 clamping.

---

## 3. Why Many Diagnostic Env Vars Exist (and Why You Can Ignore Them)

Every kernel change was placed behind a `getenv()` toggle during development so single-variable A/B tests did not require recompiling 200+ HIP translation units. Normal users never need them:
- **Dense models:** set **0** environment variables.
- **Host-offloaded MoE models (`--moe-cache-fit` on 32 GiB VRAM):** set **only the 4 variables** in Tier 1 of [`knobs-and-config.md`](knobs-and-config.md).
