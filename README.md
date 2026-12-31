# llama.cpp-rdna4

> **Unofficial `ggml-org/llama.cpp` (`9835ebd03`) fork optimized for AMD RDNA 4 (`gfx1201`) and Zen 5** — tuned for large hybrid MoE + Gated DeltaNet + sparse-attention models and dense transformers, with **zero accuracy loss**.

Developed and verified on an **AMD Radeon AI PRO R9700 (32 GiB)** + **AMD Ryzen 9 9950X3D (96 GB DDR5)** at **1,048,576 unified context** (`-np 4`, `Q8_0` KV cache, GPU speculative decoding, CPU-offloaded vision):

- **NemoChonk-Nano-95B-A7B (`UD-Q8_K_XL` and `MXFP4_MOE`)** — hybrid MoE + Gated DeltaNet + sparse attention, GPU MTP draft (`n_max=2`).
- **Muse Glimmer 1.5 30B (`UD-Q4_K_XL`, `Q4_K_M`, `IQ4_XS`)** — dense 30B sliding-window transformer, GPU DFlash2 draft (`n_max=15`).

Every verified optimization is **enabled by default**. Dense models require **zero environment variables**, and host-offloaded MoE models on 32 GiB VRAM require **only four** MoE-cache / prefetch variables. Experimental or unreviewed upstream PRs that drifted logprobs or regressed performance on RDNA 4 were tested and either disabled by default or excluded — see **[Empirical Findings](docs/rdna4/findings.md)**.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Upstream Base](https://img.shields.io/badge/upstream-ggml--org%2Fllama.cpp%209835ebd03-blue)](https://github.com/ggml-org/llama.cpp)
[![Target GPU](https://img.shields.io/badge/GPU-AMD%20RDNA%204%20%28gfx1201%29-red)](docs/rdna4/profiling.md)
[![Accuracy](https://img.shields.io/badge/accuracy-0%25%20loss%20%280.0%20top--20%20logprob%20err%29-brightgreen)](docs/rdna4/verification.md)

---

## Measured Results vs Clean Upstream `9835ebd03`

Same-session A/B comparisons against a clean upstream `9835ebd03` reference build on identical hardware, models, and `1M` unified `Q8_0` KV settings (`-np 4`, `-lm dio`).

### NemoChonk-Nano-95B-A7B (`UD-Q8_K_XL` + MTP `Q8_0` draft)

| Metric | Upstream `9835ebd03` (`-ub 512`*) | This Fork (`-ub 4096`) | Result |
|---|---:|---:|---:|
| **Perplexity (`-c 8192`, `Q8_0` KV, 2 chunks)** | `3.0060 ± 0.06834` | **`3.0055 ± 0.06835`** | **Zero loss (`-0.0005`)** |
| **Prefill `6k` (`8,267` tok)** | `775.8 t/s` | **`2,407.5 t/s`** | **`3.10×`** |
| **Prefill `22k` (`30,245` tok)** | `850.0 t/s` | **`2,934.5 t/s`** | **`3.45×`** |
| **Decode (`6k` / `22k`, greedy MTP-2)** | `50.66 / 44.22 t/s` | **`63.1–65.5 / 56.0–62.7 t/s`** | **`+25%–29% / +27%–42%`** |
| **Decode (`T=1.0` chat sampling)** | `48.04 t/s` | **`68.39 t/s`** | **`+42.4%`** |
| **Parallel decode (`4` slots, aggregate)** | `74.55 t/s` | **`108.54 t/s`** | **`+45.6%`** |
| **Long context (`100k` / `100k+2.5k` / `380k`)** | OOM at `-ub >= 2048` | **`2,634 / 2,047 / 2,110 t/s`** | `72.5 t/s` decode @ 102k |
| **Conversation-switch cache save (`#35898`)** | Re-prefills outgoing turn | **`2,191 / 2,207` tok restored** | **`>99%` prefill saved** |

*\*Clean upstream OOMs at `-ub 2048`/`4096` with `1M` unified context on 32 GiB VRAM, so the upstream reference runs at `-ub 512` (maximum that fits).*

Also verified on **`NemoChonk-Nano-95B-A7B-Uncensored` (`MXFP4_MOE`)** (`22k` `2,693 / 92.2 t/s`, `100k` `2,524 / 84.4 t/s` with `mtp-Q8_0`) where aligned 32-bit `MXFP4` MMQ loads (`#36172`) and sparse `n_kv_max` bounding (`#35176`) add `+0.5%–1.2%`, and pinned `ROCm_Host` MoE cache slot-map/ID buffers + coalesced SDMA done events add a further **`+1.5%–1.7%`** single-stream (`76.89 → 78.03 t/s` @ `6k`, `74.54 → 75.79 t/s` @ `22k`, `60.70 → 61.59 t/s` `T=1.0`) and **`+4.0%`** 4-slot concurrent NemoChonk decode (`47.58 → 49.46 t/s`) with `0.000000` logprob diff.

### Muse Glimmer 1.5 30B (`UD-Q4_K_XL` + DFlash2 `Q8_0` draft, `-ub 2048`)

| Metric | Upstream `9835ebd03` | This Fork | Result |
|---|---:|---:|---|
| **Perplexity (`-c 8192`, `Q8_0` KV, 6 chunks)** | `3.1751 ± 0.04293` | **`3.1751 ± 0.04293`** | **Bit-exact on all 6 chunks** |
| **Prefill `6k` (`8,392` tok)** | `1,239.0 t/s` | **`1,254.5 t/s`** | **`+1.3%`** (`+8.6%` vs `-ub 512`) |
| **Prefill `22k` (`30,703` tok)** | `1,233.1 t/s` | **`1,263.1 t/s`** | **`+2.4%`** |
| **Prefill `32k` (`44,639` tok)** | `1,186.8 t/s` | **`1,216.2 t/s`** | **`+2.5%`** |
| **DFlash2 decode (coding / reasoning)** | `62.59 / 94.93 t/s` | **`63.39 / 96.06 t/s`** | **`+1.3% / +1.2%`** (`1.8×–4.5×` dense) |
| **4-slot `32k` unified KV (`pp / tg`)** | `1,301.2 / 121.62 t/s` | **`1,320.3 / 123.96 t/s`** | **`+1.5% / +1.9%`** |

### Accuracy Verification Summary

- **Top-20 logprob parity:** **`0.000000`** max absolute error across **`16,640 / 16,640`** multi-checkpoint entries plus **`8,960 / 8,960`** fixed-cache regression entries across NemoChonk (`UD-Q8_K_XL` and `MXFP4_MOE`) and Muse Glimmer (`UD-Q4_K_XL`, `Q4_K_M`, `IQ4_XS`), including long-context (`100k`), multi-slot, and server-restart disk-cache restore.
- **Probabilistic speculative decoding (`T=1.0`, fixed seeds):** **100% bit-exact** across repeated multi-seed suites (NemoChonk MTP-2 + Muse Glimmer DFlash2, identical draft acceptance counts), plus `32,000/32,000` bit-exact rejection-sampling distribution (`42.3×` faster LUT + hybrid `#32458` GPU `top_k` / AVX-512 `min_p` prefilter, including non-forcing `reasoning_budget`).
- **Zen 5 CPU `MXFP4` exactness:** **`263 / 263`** shapes byte-identical (`memcmp == 0`) with `+15.3%` to `+33.2%` higher 16-thread `MUL_MAT_ID` throughput and `+32%` faster `quantize_row_q8_0`.
- **Backend, context, vision & concurrency tests:** **`10,078 / 10,078`** ROCm0 backend ops + **`466 / 466`** `MXFP4` ops (default and `GGML_CUDA_FORCE_MMQ=1`) + `#35105` offset-ID tests (`1,765` ROCm0 / `1,791` CPU) + full `MUL_MAT`, **`11 / 11`** `test-backend-sampler` `top_k` cases, **`50 / 50`** MoE cache ops, `test-llama-context` with HIP graphs ON (`4/4` CTest + `-j 1/2/4` `157/157 × 3`), `0 / 0` post-image vision graph reallocs (`#36083/#36299`), Muse JSON schema end-to-end (`#35795`), and simultaneous 4-slot concurrent DFlash2 stress (`147.25 t/s` aggregate, `0` non-finite).

> Full details: **[Verification](docs/rdna4/verification.md)** · **[Benchmarks](docs/rdna4/benchmarks.md)** · **[Empirical Findings](docs/rdna4/findings.md)**

---

## Scope — Which Models Benefit?

Gains depend on which subsystems a model uses:

| Model Family | Expected Impact | Active Optimizations |
|---|---|---|
| **NemoChonk-Nano-95B-A7B** | **Large (`3.1×–3.5×` pp, `+25%–46%` tg)** | All shared HIP/CPU/SDMA kernels plus implicit `cell_meta` mask (`+4 GiB` VRAM), MoE hoist, strict-FP32 Householder-3 GDN, fused `top_k_live` & `top_k_rows_to_mask`, sparse `n_kv_max` bound (`#35176`), aligned 32-bit `MXFP4` MMQ loads (`#36172`), and HC3 / `softcap+relu+sqr` fusions. |
| **Other Hybrid MoE / GDN / Sparse-Attention Models** *(e.g. Qwen 3.5/4, DeepSeek V3.2/V4, GLM-5)* | **High** | `3×180` lookahead MoE streaming ring with in-place GPU cache reads, range-tracked async SDMA overlap, parallel `mm_ids_helper`, byte-exact Zen 5 AVX-512 `MXFP4`, aligned 32-bit `MXFP4` MMQ loads, 2-pass WMMA `lightning_indexer`, parallel `top_k`, bitonic `top_k_rows`, fused `ssm_conv`, and `#35898` switch cache save. |
| **Muse Glimmer 1.5** *(dense SWA transformer)* | **`+1.3%–2.5%` pp, `+1.2%–1.9%` tg, bit-exact PPL** | `LLAMA_SWA_KV_MAX=1`, `LLAMA_DFLASH_SWA_TAIL=1`, `fused_kv_rows` prefill probing, `DKQ=128` FA selection, batched 4-slot DFlash2 inject, `float4` `sigmoid*mul` + post/pre-norm fusions, and `#35898`. |
| **Other Dense Transformers** *(e.g. Llama, Gemma)* | **Modest** | General RDNA 4 kernels/fusions, lazy host-read sync, AVX-512 sampler prefilter, and `#35898` switch cache save. |

---

## Quick Start

### 1. Build from Source (`gfx1201` + Zen 5)

```bash
git clone https://github.com/sma777/llama.cpp-rdna4.git
cd llama.cpp-rdna4

cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DGGML_HIP=ON \
  -DGPU_TARGETS=gfx1201 \
  -DAMDGPU_TARGETS=gfx1201 \
  -DGGML_HIP_GRAPHS=ON \
  -DGGML_HIP_NO_VMM=ON \
  -DGGML_CUDA_FA=ON \
  -DGGML_NATIVE=ON \
  -DGGML_LTO=OFF \
  -DLLAMA_OPENSSL=ON \
  -DLLAMA_BUILD_TESTS=OFF

cmake --build build --target llama-server llama-cli llama-bench llama-perplexity -j "$(nproc)"
```

*(Or download the prebuilt Linux `x86_64` `gfx1201` release archive from [**Releases**](https://github.com/sma777/llama.cpp-rdna4/releases) and verify with `sha256sum -c SHA256SUMS.txt`.)*

### 2. Launch Muse Glimmer 1.5 (Dense Model — **0 Env Vars**)

```bash
./build/bin/llama-server \
  -m /path/to/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --mmproj /path/to/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf --no-mmproj-offload \
  -md /path/to/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 15 --spec-draft-sampling probabilistic \
  -ngld 99 -ctkd q8_0 -ctvd q8_0 \
  --device ROCm0 -ngl 99 -nr -lm dio \
  -c 1048576 --kv-unified --kv-unified-preempt -np 4 \
  -ctk q8_0 -ctv q8_0 -fa on -ub 2048 -b 2048 \
  --cache-ram 16384 --fit on --fit-target 3072 \
  -t 16 -tb 16 --cpu-range 0-15 --cpu-strict 1 --poll 100 \
  --jinja --temp 1.0 --top-p 0.95 --top-k 64 \
  --host 127.0.0.1 --port 8080 --metrics
```

### 3. Launch NemoChonk 95B-A7B (Host-Offloaded MoE — **Only 4 Env Vars**)

```bash
export LLAMA_MOE_CACHE_BORROW=0           # Share parent compute buffer with MTP draft (+3.1 GiB VRAM)
export LLAMA_MOE_CACHE_IN_GRAPH=0         # Keep PCIe 5.0 SDMA host->GPU streaming (~55 GB/s)
export GGML_SCHED_PREFETCH_HOST_WEIGHTS=2 # Full cross-split host MoE weight prefetch
export LLAMA_SCHED_COPY_SKIP_IDS_SYNC=32  # Skip prefill expert-ID sync on large batches

./build/bin/llama-server \
  -m /path/to/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-BF16.gguf --no-mmproj-offload --image-max-tokens 3025 \
  -md /path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-sampling probabilistic \
  -ngld 99 -ctkd q8_0 -ctvd q8_0 \
  --device ROCm0 -ngl 99 -nr -lm dio \
  -c 1048576 --kv-unified --kv-unified-preempt -np 4 \
  -ctk q8_0 -ctv q8_0 -fa on -ub 4096 -b 4096 \
  --fit on --fit-target 4096 --moe-cache-fit --moe-cache-cpu-share 0.80 \
  --cache-ram 12288 --checkpoint-min-step 20480 --ctx-checkpoints 40 \
  --cache-disk /path/to/cache/llama-disk --cache-disk-max-size 65536 --cache-disk-min-tokens 1024 \
  -t 16 -tb 16 --cpu-range 0-15 --cpu-strict 1 --poll 100 \
  --jinja --reasoning on --reasoning-effort max --reasoning-format auto \
  --reasoning-preserve --reasoning-budget -1 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 \
  --host 127.0.0.1 --port 8080 --metrics
```

> **Tip for long-context agentic workloads (`>250k` tokens):** `--cache-ram 12288 --checkpoint-min-step 20480 --ctx-checkpoints 40` keeps ~`819k` tokens of recurrent checkpoint history without FIFO eviction while leaving ample OS RAM on 96 GB hosts. Also disable client-side mid-history prompt rewriting (e.g. retroactive tool-output pruning), which invalidates KV prefix matches regardless of server cache size.

> **Optional workload knobs:** only 3 optional env vars exist for special trade-offs (`GGML_CUDA_MOE_STREAM_CHUNK=64`, `LLAMA_SERVER_DECODE_PREFILL_CHUNK=1024`, `GGML_CUDA_LIGHTNING_INDEXER_WMMA=0`). See [`docs/rdna4/knobs-and-config.md`](docs/rdna4/knobs-and-config.md).

---

## Documentation

- **[Empirical Findings & Audited PRs](docs/rdna4/findings.md)** — What worked on silicon vs. which upstream PRs (`#33411`, `#36325`, `#34600`, `#35190`, `#31156`, `#33537`, unreviewed cache PRs) were disabled, fixed, or excluded.
- **[Benchmarks & Telemetry](docs/rdna4/benchmarks.md)** — Same-session `9835ebd03` A/B results, historical characterization sweeps (clearly separated), kernel microbenchmarks, and 17-hour production telemetry.
- **[Zero-Accuracy-Loss Verification](docs/rdna4/verification.md)** — Backend ops, perplexity, `16,640` top-20 logprob parity, bit-exact `T=1.0` speculative sampling, HIP-graph context tests, and concurrent stress.
- **[Silicon Profiling](docs/rdna4/profiling.md)** — `rocprofv3` hardware kernel & DMA traces on R9700 (`gfx1201`).
- **[Configuration & OS Tuning](docs/rdna4/knobs-and-config.md)** — Tiered env-var guide, sanitized `.env` / runner / systemd units, and Linux RDNA 4 `COMPUTE` DPM + PCIe ASPM + TTM tuning.

---

## Active Optimizations (Summary)

1. **Sparse Attention & Indexer:** Direct-`Q8_0` FP32-accumulating RDNA 4 WMMA FlashAttention (`DKQ=256`, `Q >= 4`), vectorized 32/64-bit `Q8_0` FA loads, direct-quant sparse `kv_rows` FA tile kernel with `-1` sentinel skip, `indexer_top_k` as `n_kv_max` bound (`#35176`), persistent `16 MiB` GPU `cell_meta` implicit mask (`+4,089 MiB` VRAM), 2-pass exact FP16+residual WMMA `lightning_indexer` (`2.22×` @ 262k) + zero-LDS `Q=1..7` decode indexer, in-LDS bitonic `top_k_rows` (`8.35×`), wave32 `shfl_xor` `top_k_mask`, zero-sort `top_k_rows_to_mask`, and NaN-hardened fused `top_k_live` (`64`-block `BLOCK_SKIP`).
2. **Decode Sync, MoE Streaming & PCIe 5.0 SDMA:** Lazy stream-ordered `host_read_events` (`hipStreamSynchronize` `10,686× → 4,081×`), pinned `ROCm_Host` MoE cache slot-map/ID buffers + coalesced `sdma_done_ev` (`+1.5%–4.0%` decode), `256 KiB` SDMA H2D threshold (`hipStreamWaitEvent` `9,554× → 3,441×`), pure-tensor `GGML_OP_CUSTOM` SDMA whitelist, `sched_dirty` idle-sync skip, `3 × 180` lookahead MoE ring with zero-D2D in-place GPU cache reads (`+10.8%` `22k` pp, `+473–551 MiB` VRAM), 64-bit `offset_x * bs_x` pointer hoist (keeping 32-bit K-loops), dedicated `sdma_stream` with 16-event WAR/RAW rings and address-range overlap tracking (`76.2%` DMA hidden behind compute), 3-stage parallel `mm_ids_helper` (`4.59×`) + $O(T+E)$ counting sort (`#36189`), RDNA 4 `mmq-few` dead-half skip, aligned 32-bit `MXFP4` MMQ loads (`#36172`), and WMMA `mmq-vec-dot` `dA` hoist (`+4.3%`).
3. **Gated DeltaNet & SSM Conv (`FP32`):** Strict-`FP32` unpadded Householder `r=3` GDN (`2.17×`) with caller-gated dead zero-pad skip (`~5 GiB/ubatch` fewer VRAM writes), fused long-token `ssm_conv_state_long_f32` (`4.45×`, `0`-bit diff), and strict-`FP32` GDN gate/output + 3-stream hyper-connection + `softcap+relu+sqr` fusions.
4. **Zen 5 CPU Offload & Speculative Sampling:** Byte-exact AVX-512 `MXFP4` `8×1..8×4` (`+15.3%..+33.2%` 16T `MUL_MAT_ID`, `263/263` byte-identical), AVX-512 `quantize_row_q8_0` (`+32%`), conditional `common_sampler_clone()` (eliminates ~3 MiB/step copy on MTP-2), skip redundant `seq_rm` on full draft acceptance, `O(|cur_p| + |q|)` rejection-sampling LUT (`42.3×` faster, `32,000/32,000` bit-exact), and hybrid `#32458` GPU `top_k` + runtime-dispatched AVX-512 `min_p` prefilter (active during non-forcing `reasoning_budget`).
5. **Dense SWA Models & Agentic Serving:** `4`-slot `gf_res_prev` DFlash2 graph-cache key, batched multi-slot DFlash2 on-device feature inject, 128-thread `uint4` `Q8_0→F16` dequantizer, `LLAMA_SWA_KV_MAX=1`, `LLAMA_DFLASH_SWA_TAIL=1`, `fused_kv_rows` prefill probing, RDNA 4 `Q4_K` MMQ GLU-fusion exclusion, `float4` `sigmoid*mul` + post/pre-norm fusions, plus verified upstream serving & robustness fixes (`#35898`, `#36083/#36299` post-image graph reservation, `#35795` Muse JSON schema injection, `#35961` `--swa-full` slot save/restore, `#34469` `--moe-cache-fit` exponential retry, `#35511`, `#35183`, `#34368`, `#35746`).

---

## Testbed Hardware & Toolchain

| Component | Specification |
|---|---|
| **GPU** | AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, 64 CUs, 32 GiB GDDR6 @ 640 GB/s, PCIe 5.0 ×16) |
| **CPU** | AMD Ryzen 9 9950X3D (16 cores / 32 threads, Zen 5, AVX-512 VNNI/BF16, CCD0 3D V-Cache) |
| **RAM** | 96 GB DDR5 |
| **OS & Kernel** | CachyOS Linux (`7.4.0-6-cachyos`), Btrfs `nodatacow` (`chattr +C`) on disk prompt cache |
| **Toolchain** | ROCm `10.2.0` (`AMD clang 24.0.0git`), `hipBLASLt`, `rocprofv3`, GCC `16.2.1` (`-march=native`, `-DGGML_LTO=OFF`) |

---

## License

Unofficial fork of [**`ggml-org/llama.cpp`**](https://github.com/ggml-org/llama.cpp) based on upstream commit **`9835ebd03`**. MIT License — see [`LICENSE`](LICENSE).
