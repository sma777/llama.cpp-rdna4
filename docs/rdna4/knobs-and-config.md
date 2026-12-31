# Configuration, Runtime Knobs & Linux RDNA 4 OS Tuning

Settings are organized into **three tiers**:
- **Tier 1 — Normal Users:** **0 env vars** for dense models (Muse Glimmer 1.5, etc.), **4 env vars** for host-offloaded MoE models (NemoChonk).
- **Tier 2 — Optional Workload Tuning:** **3 env vars** for specific throughput-vs-latency trade-offs.
- **Tier 3 — Developer Appendix:** internal bisection/fallback switches — **not needed for normal use**.

All examples use `127.0.0.1:8080` and placeholder `/path/to/...` paths.

---

## Tier 1 — Normal User Settings

Every verified kernel, Zen 5 AVX-512 `MXFP4` path, lookahead `3×180` streaming ring, in-place cache read, implicit mask, SWA KV bound, DFlash2 prompt tail, fused `top_k_live`, aligned 32-bit `MXFP4` MMQ load, and `#35898` conversation-switch cache save is **ON by default**. Unproven or drifting PRs are **OFF by default** (see [`findings.md`](findings.md)).

### Dense Models (e.g. Muse Glimmer 1.5)
**Environment variables required: `0`.** Launch `llama-server` directly (see §5).

### Host-Offloaded MoE Models (`--moe-cache-fit` on 32 GiB R9700, e.g. NemoChonk)
**Environment variables required: `4`.**

| Variable | Recommended | Code Default | Why Set It |
|---|---:|---:|---|
| `LLAMA_MOE_CACHE_BORROW` | **`0`** | `1` | Shares the parent compute buffer with the GPU MTP draft (**`+3.1 GiB` VRAM** for MoE cache). |
| `LLAMA_MOE_CACHE_IN_GRAPH` | **`0`** | `1` | Keeps PCIe 5.0 SDMA `hipMemcpyAsync` streaming (`~55 GB/s`) instead of shader PCIe reads. |
| `GGML_SCHED_PREFETCH_HOST_WEIGHTS` | **`2`** | `0` | Enables full cross-split host MoE weight prefetching ahead of compute. |
| `LLAMA_SCHED_COPY_SKIP_IDS_SYNC` | **`32`** | `0` | Skips per-layer host expert-ID sync when `n_tokens >= 32 * n_used` (required for `PREFETCH=2`). |

---

## Tier 2 — Optional Workload Tuning (3 Knobs)

| Variable | Default | When to Change |
|---|---:|---|
| `GGML_CUDA_MOE_STREAM_CHUNK` | `180` | Set to **`64`** for peak 4-slot concurrent MoE decode (`+477 MiB` more VRAM MoE cache, **`+8%` `par4`** at `~11%` lower prefill). |
| `LLAMA_SERVER_DECODE_PREFILL_CHUNK` | `0` | Set to **`1024`** to cap worst-case token pauses during simultaneous decode + background prefill (`1,584 ms → 926 ms`, `0` pauses `>1 s`). |
| `GGML_CUDA_LIGHTNING_INDEXER_WMMA` | `2` | `2` = 2-pass exact FP16+residual WMMA (`2.22×` faster); set `0` only to debug scalar FP32 indexing. |

---

## 1. Key CLI Flag Decisions (NemoChonk)

1. **`-lm dio`:** loads weights directly into pinned `ROCm_Host` memory without duplicating `~58 GB` in the OS page cache (`+12%` pp, `+9–20%` tg over `mmap+mlock`, `~12–15 s` cold load).
2. **`--fit on --fit-target 4096 --moe-cache-fit --moe-cache-cpu-share 0.80`:** keeps `~2.2 GiB` real free VRAM after ROCm / `hipBLASLt` workspaces while packing `~8,790–8,870 MiB` of hot MoE experts into VRAM at `-ub 4096`.
3. **`--spec-draft-n-max 2`:** optimal for NemoChonk MTP (`n_max=3` crosses `Q=4` FA with `0.45–1.40` drift and drops `par4`).
4. **`--image-max-tokens 3025`:** matches the model's native vision token limit instead of the default `2116` cap.
5. **Prompt Cache & Checkpoints for Long Agentic Sessions (`--cache-ram 12288 --checkpoint-min-step 20480 --ctx-checkpoints 40`):**
   - `--cache-ram 0` **disables `--cache-disk`**, and any prompt whose serialized state exceeds `--cache-ram` is skipped. NemoChonk (`Q8_0` KV) state is `~6.5 KiB/token` (`~6.4 GiB` at 1M), so `6656 MiB` is the minimum for 1M prompts and `12288 MiB` (`12 GiB`) holds multiple active long conversations in RAM before spilling to NVMe while leaving ample OS RAM on 96 GB hosts.
   - Default checkpoints (`32 × 8192 = 262k`) evict older recurrent checkpoints FIFO once sessions exceed `262k` tokens. Setting `--checkpoint-min-step 20480 --ctx-checkpoints 40` extends checkpoint coverage to **`~819k` tokens** so minor suffix/tail edits don't force a full re-prefill.
   - **Client tip:** disable retroactive mid-history prompt rewriting (such as proactive tool-output pruning) in agent harnesses; modifying an early message breaks prefix matching regardless of server cache size.
   - Use Btrfs `nodatacow` (`chattr +C`) or ext4/XFS for `--cache-disk`.
6. **CPU Pinning (`-t 16 -tb 16 --cpu-range 0-15 --cpu-strict 1 --poll 100`):** on Ryzen 9 9950X3D, CPUs `0–15` are all 16 physical cores (zero SMT contention for Zen 5 AVX-512 `MXFP4`).

---

## 2. Sanitized `.env` Configuration (NemoChonk)

Save as `~/.config/llama-rdna4/q8kv.env` and adjust `/path/to/...`:

```bash
# NemoChonk-Nano-95B-A7B-Preview UD-Q8_K_XL — Q8_0 KV Cache (1M unified ctx, -np 4)
# Validated on AMD Radeon AI PRO R9700 (32 GiB) + Ryzen 9 9950X3D (96 GB DDR5)

: "${LLAMA_BIN:=/path/to/llama.cpp-rdna4/build/bin/llama-server}"

: "${MODEL_PATH:=/path/to/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf}"
: "${MMPROJ_PATH:=/path/to/models/mmproj-BF16.gguf}"
: "${MMPROJ_OFFLOAD:=0}"

: "${DRAFT_MODEL_PATH:=/path/to/models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf}"
: "${SPEC_TYPE:=draft-mtp}"
: "${SPEC_DRAFT_N_MAX:=2}"
: "${SPEC_DRAFT_SAMPLING:=probabilistic}"
: "${DRAFT_NGL:=99}"

: "${DEVICE:=ROCm0}"
: "${N_GPU_LAYERS:=99}"
: "${KV_TYPE:=q8_0}"
: "${DRAFT_KV_TYPE:=q8_0}"
: "${CTX_SIZE:=1048576}"
: "${N_PARALLEL:=4}"

# 12288 MiB (12 GiB) keeps --cache-disk active and caches multiple long agentic sessions.
# Minimum for a single 1M prompt is 6656 MiB.
: "${CACHE_RAM_MIB:=12288}"
: "${CACHE_DISK_PATH:=${HOME}/.cache/llama-rdna4-disk}"
: "${CACHE_DISK_MAX_SIZE_MIB:=65536}"
: "${CACHE_DISK_MIN_TOKENS:=1024}"

: "${FIT_TARGET_MIB:=4096}"
: "${LOAD_MODE:=dio}"
: "${MOE_CACHE_MIB:=}"
: "${MOE_CACHE_CPU_SHARE:=0.80}"
: "${UBATCH_SIZE:=4096}"
: "${BATCH_SIZE:=4096}"

# Tier 1: the only 4 env vars needed for host-offloaded MoE on 32 GiB R9700
: "${LLAMA_MOE_CACHE_BORROW:=0}"
: "${LLAMA_MOE_CACHE_IN_GRAPH:=0}"
: "${GGML_SCHED_PREFETCH_HOST_WEIGHTS:=2}"
: "${LLAMA_SCHED_COPY_SKIP_IDS_SYNC:=32}"

# Full reasoning defaults (preserves [THINK] across multi-turn tool calls)
: "${REASONING_MODE:=on}"
: "${REASONING_EFFORT:=max}"
: "${REASONING_FORMAT:=auto}"
: "${REASONING_PRESERVE:=1}"
: "${REASONING_BUDGET:=-1}"

: "${THREADS:=16}"
: "${THREADS_BATCH:=16}"
: "${CPU_RANGE:=0-15}"
: "${POLL:=100}"

# Official NemoChonk sampling defaults
: "${SAMPLING_TEMP:=1.0}"
: "${TOP_P:=1.0}"
: "${TOP_K:=0}"
: "${MIN_P:=0.005}"

: "${HOST:=127.0.0.1}"
: "${PORT:=8080}"
: "${ALIAS:=nemochonk-q8}"
: "${EXTRA_ARGS:=--image-max-tokens 3025 --checkpoint-min-step 20480 --ctx-checkpoints 40}"
```

---

## 3. Sanitized Runner Script (`llama-rdna4-run`)

Save as `~/.local/bin/llama-rdna4-run` (`chmod +x`):

```bash
#!/usr/bin/env bash
set -euo pipefail

ENV_FILE="${1:-${HOME}/.config/llama-rdna4/q8kv.env}"
if [[ ! -f "$ENV_FILE" ]]; then
  echo "ERROR: env file not found: $ENV_FILE" >&2
  exit 1
fi

# shellcheck disable=SC1090
source "$ENV_FILE"

for var in \
  LLAMA_MOE_CACHE_BORROW LLAMA_MOE_CACHE_IN_GRAPH \
  GGML_SCHED_PREFETCH_HOST_WEIGHTS LLAMA_SCHED_COPY_SKIP_IDS_SYNC \
  GGML_CUDA_MOE_STREAM_CHUNK LLAMA_SERVER_DECODE_PREFILL_CHUNK \
  GGML_CUDA_LIGHTNING_INDEXER_WMMA GGML_CUDA_DISABLE_GRAPHS; do
  if [[ -n "${!var:-}" ]]; then
    export "$var"
  fi
done

BIN_DIR="$(dirname "$LLAMA_BIN")"
export LD_LIBRARY_PATH="${BIN_DIR}:/opt/rocm/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

ARGS=(
  -m "$MODEL_PATH"
  --device "${DEVICE:-ROCm0}"
  -ngl "${N_GPU_LAYERS:-99}"
  -nr
  -lm "${LOAD_MODE:-dio}"
  -c "${CTX_SIZE:-1048576}"
  --kv-unified
  --kv-unified-preempt
  -np "${N_PARALLEL:-4}"
  -ctk "${KV_TYPE:-q8_0}"
  -ctv "${KV_TYPE:-q8_0}"
  -fa on
  --cache-ram "${CACHE_RAM_MIB:-12288}"
  --fit on
  --fit-target "${FIT_TARGET_MIB:-4096}"
  -t "${THREADS:-16}"
  -tb "${THREADS_BATCH:-16}"
  --cpu-range "${CPU_RANGE:-0-15}"
  --cpu-strict 1
  --poll "${POLL:-100}"
  --jinja
  --reasoning "${REASONING_MODE:-on}"
  --reasoning-effort "${REASONING_EFFORT:-max}"
  --reasoning-format "${REASONING_FORMAT:-auto}"
  --reasoning-budget "${REASONING_BUDGET:--1}"
  --temp "${SAMPLING_TEMP:-1.0}"
  --top-p "${TOP_P:-1.0}"
  --top-k "${TOP_K:-0}"
  --min-p "${MIN_P:-0.005}"
  --host "${HOST:-127.0.0.1}"
  --port "${PORT:-8080}"
  --alias "${ALIAS:-nemochonk-q8}"
  --metrics
)

[[ "${REASONING_PRESERVE:-1}" == "1" ]] && ARGS+=(--reasoning-preserve)

if [[ -n "${CACHE_DISK_PATH:-}" ]]; then
  mkdir -p "$CACHE_DISK_PATH"
  ARGS+=(--cache-disk "$CACHE_DISK_PATH")
  [[ -n "${CACHE_DISK_MAX_SIZE_MIB:-}" ]] && ARGS+=(--cache-disk-max-size "$CACHE_DISK_MAX_SIZE_MIB")
  [[ -n "${CACHE_DISK_MIN_TOKENS:-}" ]] && ARGS+=(--cache-disk-min-tokens "$CACHE_DISK_MIN_TOKENS")
fi

if [[ -n "${MMPROJ_PATH:-}" ]]; then
  ARGS+=(--mmproj "$MMPROJ_PATH")
  [[ "${MMPROJ_OFFLOAD:-0}" == "0" ]] && ARGS+=(--no-mmproj-offload)
fi

if [[ -n "${DRAFT_MODEL_PATH:-}" ]]; then
  ARGS+=(
    -md "$DRAFT_MODEL_PATH"
    --spec-type "${SPEC_TYPE:-draft-mtp}"
    --spec-draft-n-max "${SPEC_DRAFT_N_MAX:-2}"
    --spec-draft-sampling "${SPEC_DRAFT_SAMPLING:-probabilistic}"
    -ngld "${DRAFT_NGL:-99}"
    -ctkd "${DRAFT_KV_TYPE:-${KV_TYPE:-q8_0}}"
    -ctvd "${DRAFT_KV_TYPE:-${KV_TYPE:-q8_0}}"
  )
fi

if [[ -n "${MOE_CACHE_MIB:-}" ]]; then
  ARGS+=(-cmoe --moe-cache-mib "$MOE_CACHE_MIB")
else
  ARGS+=(--moe-cache-fit)
fi

[[ -n "${MOE_CACHE_CPU_SHARE:-}" ]] && ARGS+=(--moe-cache-cpu-share "$MOE_CACHE_CPU_SHARE")
[[ -n "${UBATCH_SIZE:-}" ]] && ARGS+=(-ub "$UBATCH_SIZE")
[[ -n "${BATCH_SIZE:-}" ]] && ARGS+=(-b "$BATCH_SIZE")

if [[ -n "${EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=($EXTRA_ARGS)
  ARGS+=("${EXTRA_ARR[@]}")
fi

exec "$LLAMA_BIN" "${ARGS[@]}"
```

---

## 4. Example Systemd Unit & Linux RDNA 4 OS Tuning

Save as `~/.config/systemd/user/llama-rdna4-q8kv.service`:

```ini
[Unit]
Description=llama.cpp RDNA 4 Server (Q8_0 KV, 1M unified ctx)
After=network-online.target

[Service]
Type=simple
ExecStart=%h/.local/bin/llama-rdna4-run %h/.config/llama-rdna4/q8kv.env
LimitCORE=0
LimitMEMLOCK=infinity
TimeoutStartSec=600
TimeoutStopSec=60
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
```

### Linux RDNA 4 `COMPUTE` DPM Profile, PCIe ASPM & TTM Headroom

- **DPM `COMPUTE` + PCIe ASPM `performance`:** prevents Wayland DPMS sleep / ASPM transitions from triggering `amdgpu` ring resets during sustained ROCm inference. Find your GPU PCI address with `lspci -D | grep -i amd` and verify profile `5` is `COMPUTE` in `/sys/bus/pci/devices/<PCI_ADDR>/pp_power_profile_mode`:

```ini
# /etc/systemd/system/rdna4-compute-tuning.service
[Unit]
Description=AMD RDNA 4 COMPUTE DPM profile and PCIe ASPM performance
After=multi-user.target

[Service]
Type=oneshot
ExecStart=/bin/sh -c 'echo manual > /sys/bus/pci/devices/<PCI_ADDR>/power_dpm_force_performance_level && echo 5 > /sys/bus/pci/devices/<PCI_ADDR>/pp_power_profile_mode && echo performance > /sys/module/pcie_aspm/parameters/policy'
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
```

- **Optional TTM pinned-memory headroom (96 GB hosts):** Linux defaults `ttm.pages_limit` to 50% of RAM (~47 GiB on 96 GB). Raising it to `64 GiB` gives extra pinned GTT/SDMA headroom for large host-offloaded MoE weights:

```bash
echo 'options ttm pages_limit=16777216' | sudo tee /etc/modprobe.d/ttm.conf && sudo mkinitcpio -P
```

- **Btrfs disk prompt cache:** disable copy-on-write on the empty directory:

```bash
mkdir -p ~/.cache/llama-rdna4-disk && chmod 700 ~/.cache/llama-rdna4-disk && chattr +C ~/.cache/llama-rdna4-disk
```

- **Reclaim & dirty-writeback tuning for 96 GB hosts with pinned `ROCm_Host` MoE weights (`-lm dio`) + multi-GiB disk prompt cache saves:** prevents large (`3–4.5 GiB`) cache flushes from exhausting default free-RAM watermarks and triggering direct-reclaim stalls or premature swap:

```ini
# /etc/sysctl.d/99-nvme-emergency-swap.conf
vm.swappiness = 1
vm.page-cluster = 1
vm.min_free_kbytes = 262144
vm.watermark_scale_factor = 150
vm.dirty_background_bytes = 268435456
vm.dirty_bytes = 1073741824
```

---

## 5. Sanitized Muse Glimmer 1.5 Configuration (**0 Env Vars**)

Dense 30B model — no MoE cache, no env vars needed. Use `-ub 2048 -b 2048` (`4096` OOMs with DFlash2 + 1M ctx on 32 GiB):

```bash
/path/to/llama.cpp-rdna4/build/bin/llama-server \
  -m /path/to/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --mmproj /path/to/models/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf --no-mmproj-offload \
  -md /path/to/models/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 15 --spec-draft-sampling probabilistic \
  -ngld 99 -ctkd q8_0 -ctvd q8_0 \
  --device ROCm0 -ngl 99 -nr -lm dio \
  -c 1048576 --kv-unified --kv-unified-preempt -np 4 \
  -ctk q8_0 -ctv q8_0 -fa on -ub 2048 -b 2048 \
  --cache-ram 16384 --fit on --fit-target 3072 \
  -t 16 -tb 16 --cpu-range 0-15 --cpu-strict 1 --poll 100 \
  --jinja --temp 1.0 --top-p 0.95 --top-k 64 \
  --host 127.0.0.1 --port 8080 --alias muse-glimmer-1.5 --metrics
```

---

## Tier 3 — Developer / Ablation / Fallback Appendix

> **Normal users: stop here.** Everything below is compiled to its verified optimal default and exists only for kernel bisection or non-RDNA 4 fallback.

### Audited-Off / Opt-In Switches (Default OFF)

| Variable | Default | Why Default OFF |
|---|---:|---|
| `GGML_CUDA_FATTN_Q8_256_MIN_Q` | `4` | Min `Q` for direct-`Q8_0` WMMA FA on `DKQ=256` (strict parsing; malformed values warn & fall back to `4`). `2`/`3` drifted NemoChonk top-20 logprobs by up to `0.945`. |
| `GGML_CUDA_MMVQ_RDNA4_TUNED` | `0` | PR `#35190` MMVQ tuning. Drifted 2 Glimmer `p200` logprob rows by `0.184`. |
| `LLAMA_GRAPH_ARENAS_DISABLE` | `1` | PR `#31156` multi-topology arenas (`0` enables). Regressed both models. |
| `GGML_CPU_MMID_DYNAMIC_SMALL` | `0` | PR `#34600` small-batch atomic CPU `MUL_MAT_ID`. Regressed 9950X3D `n=1..8` by `-2%..-6%`. |
| `GGML_CUDA_TOP_K_MAX_BLOCKS` | `64` | `512` inflated histogram traffic `8×` (`-5.2%..-7.7%` at `380k`). |
| `GGML_CUDA_FATTN_MMA_Q8_128` | `0` | Direct-`Q8_0` WMMA FA on `DKQ=128` 2-KV-head models (`-13.5%..-21.2%` at `125k–256k`). |
| `GGML_CUDA_MMQ_GLU_FUSION_Q4K` | `0` *(RDNA4)* | `gate+up+GLU` MMQ fusion on dense `Q4_K` (`~5%` slower on RDNA 4). |
| `GGML_CUDA_CPY_D2D_KERNEL_MAX` | `0` | PR `#28178` shader small-D2D copy (`-6.4%` on `par4` on R9700). |
| `LLAMA_MOE_PREFILL_CPU_SHARE` | `0.0` | Experimental CPU share of host MoE during prefill. |

### Internal Kernel Fallback Switches (Default ON)

Set to `0` only to bisect a kernel against upstream:
- **MoE Ring & SDMA:** `LLAMA_MOE_CACHE_PIN_HOST=1`, `GGML_SCHED_LAZY_HOST_READ_SYNC=1`, `GGML_CUDA_MOE_SDMA_SAFE=1`, `GGML_CUDA_SDMA_D2D=1`, `GGML_CUDA_MOE_STREAM_RING=1`, `GGML_CUDA_MOE_STREAM_SLOTS=3`, `GGML_CUDA_MOE_RING_INPLACE=1`, `LLAMA_NEMOCHONK_HOIST_MOE=1`, `GGML_CUDA_GRAPH_SRC_TYPE_CHECK=1`.
- **Sparse Attention & Indexer:** `GGML_CUDA_FATTN_MMA_Q8=1`, `GGML_CUDA_FA_TILE_SPARSE_QUANT=1`, `LLAMA_NEMOCHONK_IMPLICIT_MASK=1`, `LLAMA_NEMOCHONK_SPARSE_FA_ROWS=1`, `LLAMA_NEMOCHONK_SPARSE_FA_GROUP=4`, `LLAMA_NEMOCHONK_INDEXER_TILE_Q=64`, `LLAMA_NEMOCHONK_INDEXER_COMPACT_IDX=1`, `LLAMA_NEMOCHONK_TOP_K_FUSED_LIVE=1`, `GGML_CUDA_LIGHTNING_INDEXER_TILE_MODE=2`, `GGML_CUDA_LIGHTNING_INDEXER_OPT=1`, `GGML_CUDA_LIGHTNING_INDEXER_MASK_SKIP=1`, `GGML_CUDA_TOP_K_OPT=1`, `GGML_CUDA_TOP_K_BLOCK_SKIP=1`, `GGML_CUDA_TOP_K_PARALLEL_SELECT=1`, `GGML_CUDA_TOP_K_ROWS_LDS=1`.
- **GDN, SSM & Fusions:** `GGML_CUDA_GDN_VACTIVE_OPT=1`, `GGML_CUDA_GDN_MMA_V=-1`, `LLAMA_NEMOCHONK_GDN_NOPAD=1`, `GGML_CUDA_SSM_CONV_STATE_LONG=1`, `GGML_CUDA_FUSE_GDN_GATE=1`, `GGML_CUDA_FUSE_GDN_OUT=1`, `GGML_CUDA_FUSE_HC=1`, `GGML_CUDA_FUSE_SOFTCAP_RELU_SQR=1`, `GGML_CUDA_FUSE_SIGMOID_MUL=1`, `GGML_CUDA_FUSE_POST_PRE_NORM=1`.
- **GEMM/GEMV, SWA & CPU:** `GGML_CUDA_MM_IDS_FAST=1`, `GGML_CUDA_MMVF_BF16_OPT=1`, `GGML_CUDA_MMVF_BF16_MAX_BATCH=5`, `GGML_CUDA_MMQ_FEW_WMMA_MXFP4=1`, `GGML_CUDA_MMQ_FEW_WMMA_ID=1`, `GGML_CPU_MXFP4_AVX512_OPT=1`, `LLAMA_SAMPLER_SIMD_PREFILTER=1`, `LLAMA_SWA_KV_MAX=1`, `LLAMA_DFLASH_SWA_TAIL=1`.
