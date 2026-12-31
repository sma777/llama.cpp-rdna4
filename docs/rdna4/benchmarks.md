# Benchmarks & Production Telemetry

All isolated benchmarks ran on a dedicated server instance (no competing GPU load, clean prompt cache):
- **GPU:** AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, 32 GiB GDDR6, PCIe 5.0 ×16, DPM `manual` + `COMPUTE`, PCIe ASPM `performance`)
- **CPU:** AMD Ryzen 9 9950X3D (16 physical cores pinned `--cpu-range 0-15 --cpu-strict 1 --poll 100`)
- **OS / Toolchain:** CachyOS Linux (`7.4.0-6-cachyos`), ROCm `10.2.0` (`AMD clang 24.0.0git`), GCC `16.2.1`
- **Context & KV:** `1,048,576` unified context (`-c 1048576 --kv-unified --kv-unified-preempt -np 4`), `Q8_0` KV (`-ctk q8_0 -ctv q8_0 -fa on`), `-lm dio`

Current same-session measurements on upstream base **`9835ebd03`** are reported in **Part A (Sections 1–3)**. Earlier characterization sweeps, kernel microbenchmarks, and 17-hour production telemetry on prior upstream bases are clearly separated in **Part B (Sections 4–8)**.

---

# Part A — Current Benchmarks on Upstream Base `9835ebd03`

## 1. Same-Session A/B vs Clean Upstream `9835ebd03`

Measured back-to-back against a clean upstream `9835ebd03` reference compiled with identical flags (`-lm dio`, `1M` unified ctx, `-np 4`, `Q8_0` KV, CPU `mmproj`, isolated caches).

### 1.1 NemoChonk-Nano-95B-A7B (`UD-Q8_K_XL` + MTP-2, `FIT_TARGET=4096`)

| Configuration | `-ub / -b` | Cold Load | `6k` (`8,267` tok) pp / tg | `22k` (`30,245` tok) pp / tg | `T=1.0` Chat Decode | `par4` Aggregate | PPL (`-c 8192`, 2 chunks) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Clean upstream `9835ebd03`** | `512 / 512`* | `12.9 s` | `775.8 / 50.66` | `850.0 / 44.22` | `48.04 t/s` | `74.55 t/s` | `3.0060 ± 0.06834` |
| **This fork (`INPLACE=0`, D2D ring)** | `4096 / 4096` | `12.8 s` | `2,396.9 / 65.35` | `2,648.3 / 62.91` | `63.03 t/s` | `101.16 t/s` | `3.0055 ± 0.06835` (`4.95 s/pass`) |
| **This fork (`INPLACE=1`, default)** | **`4096 / 4096`** | **`12.3–13.1 s`** | **`2,407.5 / 63.1–65.5`** | **`2,925–2,935 / 56.0–62.7`** | **`68.39 t/s`** | **`108.54 t/s`** | **`3.0055 ± 0.06835` (`4.67 s/pass`)** |

*\*Clean upstream OOMs at `-ub >= 2048` on 32 GiB VRAM with 1M unified context. `INPLACE=1` adds **`+10.8%`** on `22k` prefill (`2,648.3 → 2,934.5 t/s`) and `-6.5%` PPL pass time over D2D ring copies with identical greedy outputs and PPL. (`--backend-sampling` was also A/B tested on `T=1.0` chat decode and measured `56.28 t/s` vs `63.16 t/s`, so CPU sampling remains default.)*

**Additional `9835ebd03` NemoChonk checks:**
- **Long context (`1M` unified ctx, `GGML_CUDA_TOP_K_MAX_BLOCKS=64`):** `100k` cold **`2,634 t/s`** (`tg 46.63 t/s`), `100k + 2.5k` incremental **`2,047 t/s`** (`tg 72.54 t/s`), `125k` cold **`2,583 t/s`**, `380k` cold **`2,110 t/s`** (`tg 45.3 t/s`), `380k + 2.5k` incremental **`1,433 t/s`** (`tg 64.64 t/s`).
- **Live `284k`-token real session:** `284,195` cold tokens at **`2,195.7 t/s`** (`129.4 s`, peak `3,873.9 t/s`), `60.3 t/s` decode at 285k (`0` graph reallocs), `99.8%` prefix cache hit on follow-up (`1,355` new tokens in `1.39 s`).
- **Decode sync & speculative runtime wins:** Lazy `host_read_events`, `256 KiB` SDMA threshold, `GGML_OP_CUSTOM` SDMA whitelist, `sched_dirty`, conditional sampler cloning, and `O(|cur_p|+|q|)` + AVX-512 sampling added **`+3.2%–4.6%`** pure decode throughput across `6k`, `22k`, `100k`, `100k+2.5k`, `T=1.0`, and `par4` (`108.54 agg t/s`) at identical draft acceptance.
- **Conversation-switch cache restore (`#35898`):** Turn 3 restored **`2,191 / 2,207`** tokens (`16` tokens processed vs `2,125` cold, **`>99%` prefill saved**) with preserved `[THINK]` reasoning and tool calls.

### 1.2 Muse Glimmer 1.5 (`UD-Q4_K_XL` + DFlash2, `-ub 2048`)

| Configuration | `6k` (`8,392` tok) pp / tg | `22k` (`30,703` tok) pp / tg | `32k` (`44,639` tok) pp / tg | Coding / Reasoning tg | 4-Slot `32k` KV pp / tg | PPL (`6×8k`) |
|---|---:|---:|---:|---:|---:|---:|
| **Clean upstream `9835ebd03`** | `1,239.0 / 113.73` | `1,233.1 / 74.45` | `1,186.8 / 121.00` | `62.59 / 94.93` | `1,301.2 / 121.62` | `3.1751 ± 0.04293` |
| **This fork (`SWA_KV_MAX=0, TAIL=0`)** | `1,237.6 / 114.81` | `1,238.1 / 75.57` | `1,190.5 / 122.85` | `63.41 / 96.11` | `1,304.6 / 123.52` | `3.1751 ± 0.04293` |
| **This fork (`SWA_KV_MAX=1, TAIL=1`, default)** | **`1,254.5 / 119.79`** | **`1,263.1 / 119.88`** | **`1,216.2 / 123.62`** | **`63.39 / 96.06`** | **`1,320.3 / 123.96`** | **`3.1751 ± 0.04293` (bit-exact)** |

---

## 2. Multi-Checkpoint & Aligned `MXFP4` (`#36172` + `#35176`) Verification

Measured on the final release build (`1M` unified `Q8_0` KV, `-np 4`) across four checkpoints using standardized `6,755` / `24,658` / `112,217`-token NemoChonk prompts and `6,446` / `1,616`-token Glimmer prompts:

| Model & Config | Peak VRAM / RAM | `6k` pp / tg | `22k` pp / tg | `100k` pp / tg | Sampled Chat pp / tg | Parity (`max_lp_diff`) |
|---|---:|---:|---:|---:|---:|---|
| **NemoChonk `UD-Q8_K_XL` + MTP-2** | `29.3 / 60.5 GB` | `2,463.0 / 83.58` | `2,865.0 / 79.65` | `2,674.5 / 73.81` | `2,481.2 / 58.06` (`44.3%` acc) | **`0.000000`** |
| **NemoChonk-Uncensored `MXFP4_MOE` (no MTP)** | `29.5 / 58.2 GB` | `2,557.0 / 53.02` | — | — | `2,537.2 / 56.66` | **`0.000000`** |
| **NemoChonk-Uncensored `MXFP4_MOE` + MTP-2** | `29.6 / 59.3 GB` | `2,396.3 / 72.08` | **`2,693.1 / 92.23`** | **`2,524.5 / 84.35`** | `2,437.8 / 70.66` (`44.3%` acc) | **`0.000000`** |
| **Muse Glimmer-Uncensored `Q4_K_M` + DFlash2** | `31.9 GB` *(tight)* | `1,190.0 / 130.28` | — | — | `1,210.4 / 75.14` (`20.0%` acc) | **`0.000000`** |
| **Muse Glimmer-Uncensored `IQ4_XS` + DFlash2** | `30.2 GB` *(+2.4 GB free)* | `1,233.8 / 82.87` | — | — | **`1,523.7 / 87.64`** (`22.4%` acc) | **`0.000000`** |

- **Effect of `#36172` (aligned 32-bit `MXFP4` MMQ loads) + `#35176` (`indexer_top_k` as `n_kv_max`):** `+0.5%–1.2%` across NemoChonk `MXFP4_MOE` prefill & decode (`22k 2,666→2,693 / 91.6→92.2 t/s`, `100k 2,508→2,524 t/s`, `no-MTP 52.5→53.0 t/s`), `+1.0%` warm `6k` on stock NemoChonk (`2,437→2,463 t/s`), and neutral-to-slightly-faster on Muse Glimmer (`1,180→1,190 t/s`), with `0.000000` logprob diff across all `16,640` entries.
- **Simultaneous 4-slot concurrent DFlash2 stress (`IQ4_XS`, mixed prompts):** **`147.25 t/s`** aggregate decode, `0` non-finite outputs, `0` slot errors.

### 2.1 Pinned MoE Host Buffers, Hybrid Sampler & Upstream Fixes A/B

Same-session A/B comparing the prior `#36172 + #35176` build against adding pinned `ROCm_Host` MoE cache slot-map/ID buffers + coalesced `sdma_done_ev`, hybrid `#32458` GPU `top_k` + non-forcing `reasoning_budget` AVX-512 `min_p`, and verified upstream fixes (`#36083/#36299`, `#35795`, `#35961`, `#34469`, `#36189`). NemoChonk greedy and 3-seed runs pinned `--moe-cache-mib 8776` on both builds to eliminate dynamic VRAM-fit variance:

| Model & Workload | Prior Fork Build | Latest Build | Delta / Parity |
|---|---:|---:|---|
| **NemoChonk `6k` greedy (`6,755` tok, `82/90` acc)** | `2,421.6 / 76.89` | **`2,415.3 / 78.03`** | **`+1.5%` tg**, `128/128` exact, `0.000000` diff (`2,560` lp) |
| **NemoChonk `22k` greedy (`24,658` tok, `59/72` acc)** | `2,866.0 / 74.54` | **`2,858.7 / 75.79`** | **`+1.7%` tg**, `96/96` exact, `0.000000` diff (`1,920` lp) |
| **NemoChonk `3-seed T=1.0` avg (`2,255` tok, MTP-2)** | `60.70 t/s` | **`61.59 t/s`** | **`+1.5%` tg**, **`3/3` bit-exact** (identical draft counts) |
| **NemoChonk `par4` (4 concurrent streams)** | `47.58 t/s` | **`49.46 t/s`** | **`+4.0%` agg**, `0` non-finite |
| **NemoChonk PPL (`-c 8192`, 2 chunks)** | `3.0055 ± 0.06835` | **`3.0055 ± 0.06835`** | **`0.0000` diff on all chunks** |
| **Muse Glimmer `22k` greedy / `3-seed T=1.0` / `par4`** | `101.41 / 73.16 / 45.32` | **`101.51 / 73.28 / 45.54`** | **Neutral**, `4,480/4,480` lp `0.000000` diff, **`3/3` seeds exact**, PPL **`3.1751`** bit-exact |

- **Post-image vision stability (`#36083/#36299`):** `0 / 0` graph reallocs before/after image batches and across two subsequent text turns on both NemoChonk and Muse Glimmer.
- **Muse JSON schema (`#35795`):** confirmed schema injection in system prompt and valid structured JSON output on Muse Glimmer.

---

## 3. Parameter Sweeps (`9835ebd03`)

- **NemoChonk `--spec-draft-n-max` (`2 / 3 / 4`, `cpu_share=0.80`):** `n_max=2` won on `22k` (`2,934.7 / 53.71`), `par4` (`104.7–105.2 agg t/s`), and exact `0.0` logprob parity (`n_max=3` crosses `Q=4` FA with `0.45–1.40` drift and drops `par4` to `100.6`; `n_max=4` drops `par4` to `81.3`).
- **NemoChonk `--moe-cache-cpu-share` (`0.65..0.90`):** `0.80` gave the best balance across `22k`, `par4`, and identical verification step latency (`34.98 ms/step`).
- **Muse Glimmer DFlash2 `--spec-draft-n-max` (`4 / 6 / 8 / 12 / 15`):** `n_max=12–15` remained optimal (`122.6 t/s` greedy / `98.5 t/s` sampled on stock Glimmer).
- **Short-prompt MoE sweep (`33..410` tok):** Default `min_sel_per_exp=8` + `copy_coalesce=0` (`435–651 ms`) beat lower ring thresholds (`778–785 ms`) and copy coalescing (`662–1,063 ms`).

---

# Part B — Historical Characterization & Microbenchmarks (Earlier Upstream Bases)

The tables below were collected during kernel development on earlier upstream bases (prior to `9835ebd03`) and are preserved separately for hardware scaling context.

## 4. MoE Streaming Ring & Chunk-Size Sweep (`1M` Ctx, `-ub 4096`)

| Configuration | MoE Cache | `6k` pp / tg | `12k` pp / tg | `22k` pp / tg | `par2` / `par4` agg tg | Notes |
|---|---:|---:|---:|---:|---:|---|
| `RING=0` *(full-tensor staging)* | `8,397 MiB` | `2,491.4 / 67.49` | `2,488.8 / 64.00` | `2,591.8 / 71.25` | — | Baseline without ring |
| **Default (`3×180` ring, `cs=0.80`)** | **`8,870 MiB` (`+551`)** | **`2,566.9 / 71.78`** | **`2,565.4 / 68.33`** | **`2,670.7 / 71.78`** | **`83.24 / 105.46`** | **Balanced default** |
| `3×64` ring (`cs=0.80`) | **`9,347 MiB` (`+1,028`)** | — | — | `2,376.2 / 71.93` | **`84.51 / 113.57`** | `+8.2%` `par4`, `-11%` pp |

## 5. Multi-Slot Long-Context Scaling (`272k` 3-Slot & `380k` Single-Slot)

| Workload | Measured Throughput |
|---|---:|
| **Slot A: `125k` cold (`125,484` tok)** | **`2,498.8 t/s`** (`53.2 s`) |
| **Slot B: `125k` @ `125k–250k` unified KV** | **`2,381.8 t/s`** (`54.7 s`) |
| **Slot C: `22k` @ `250k+` unified KV** | **`2,658.1 / 71.59 t/s`** |
| **3-Slot Parallel Decode @ `272k` Live KV** | **`101.98 agg t/s`** |
| **`380k` Cold (`380,540` tok) / `380k+2.5k` Incr** | **`2,017.7 / 68.38 t/s`** · **`1,337.0 / 70.01 t/s`** |

## 6. Mixed Decode + Background Prefill Pause (`LLAMA_SERVER_DECODE_PREFILL_CHUNK`)

Slot 0 streaming decode while Slot 1 submits a `26k`-token background prefill:

| `LLAMA_SERVER_DECODE_PREFILL_CHUNK` | Max Token Pause | Pauses `> 1 s` | Background Prefill |
|---:|---:|---:|---:|
| **`0` (default)** | `1,584 ms` | `> 0` | **`2,590.6 t/s`** |
| **`1024`** | **`925.9 ms`** | **`0`** | `~1,050–1,200 t/s` |
| **`512`** | **`866.9 ms`** | **`0`** | Lower |

## 7. Isolated Kernel Microbenchmarks (R9700 / Ryzen 9 9950X3D)

| Optimization | Kernel / Workload | Upstream Path (OFF) | Fork (ON) | Speedup |
|---|---|---:|---:|---:|
| **Direct-`Q8_0` WMMA FA** | `flash_attn_ext_f16` (`DKQ=DV=256, Q8_0`) | `1,191 / 3,999 µs` | **`402 / 1,281 µs`** | **`2.96× / 3.12×`** |
| **Parallel `mm_ids_helper`** | `360` experts × `4,096` tokens | `1,871 µs` | **`408 µs`** | **`4.59×`** |
| **Fused Long `ssm_conv_state`** | `ssm_conv_state_long_f32` (`C=33,792, T=4,096`) | `9,491 µs` | **`2,131 µs`** | **`4.45×`** |
| **Unpadded Householder-3 GDN** | `gated_delta_net` (`t=256, S=1, v_active=64`) | `1,133 µs` | **`521 µs`** | **`2.17×`** |
| **Parallel `top_k`** | `65k × 16` / `262k × 64` | `164 / 440 µs` | **`138 / 387 µs`** | **`1.19× / 1.14×`** |
| **In-LDS `top_k_rows_grouped`** | Grouped sparse index dedup (`0 B` spill) | `354 µs` | **`286 µs`** | **`1.24×`** |
| **Bitonic `top_k_rows` (decode)** | `N=2048` rank sort → bitonic sort | `61.0 µs` | **`7.3 µs`** | **`8.35×`** |
| **2-Pass WMMA Indexer** | `lightning_indexer` (`262k` KV) | `3,439 µs` | **`1,546 µs`** | **`2.22×`** |
| **ROCm0 `MXFP4 MUL_MAT_ID`** | `mmq-vec-dot` `dA` hoist (`m=k=2880, n=512`) | `696.6 µs` (`48.77 TF`) | **`668.1 µs` (`50.85 TF`)** | **`+4.3%`** |
| **Zen 5 AVX-512 `MXFP4` (`8×1..8×4`)** | 16T CPU `MUL_MAT_ID` (`n=1 / 4 / 8 / 512`) | `42.0 / 178.6 / 368.7 / 15,699 µs` | **`36.4 / 146.6 / 301.2 / 11,786 µs`** | **`+15% / +22% / +22% / +33%`** |
| **Zen 5 AVX-512 `quantize_row_q8_0`** | Activation quantizer (`K=2880`, bit-exact) | `0.286 µs` | **`0.217 µs`** | **`1.32×`** |

## 8. Historical Production Telemetry & Muse Glimmer `-ub` Sweep

- **17-Hour Continuous NemoChonk Production Run:** `1,483` completed requests, `0` restarts/crashes/hangs, `420,100` HIP graphs reused (`0 / 1,483` reallocs), max active context **`733,896` tokens**, prefill p90/peak **`2,218.5 / 2,745.0 t/s`**, decode median/p90/peak **`58.6 / 69.7 / 84.3 t/s`**, `64.6%` MTP acceptance.
- **Muse Glimmer 1.5 `-ub` Sweep (base `24cb04996`, `1M` `Q8_0` KV + DFlash2):** `-ub 512`: `1,230 / 1,202 / 904 / 696 t/s` (`6k / 22k / 125k / 256k`); **`-ub 2048` (recommended)**: **`1,336 / 1,236 / 983 / 773 t/s`** (`+8.6%` over `512`, peak `29.56 GB` VRAM at `256k`); `-ub 4096`: OOM at load on 32 GiB VRAM. Dense decode without draft: `34.0 t/s`; with DFlash2 chat prompts: `62.0` (coding, `15.2%` acc), `113.7` (prose, `31.9%`), `152.6 t/s` (reasoning, `46.0%`) — `1.8×–4.5×` speedup.
