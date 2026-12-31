#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"
#include <cstdlib>

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static constexpr uint32_t TOP_K_NEG_INF_BITS = 0xFF800000U;
static constexpr uint32_t TOP_K_NEG_INF_KEY  = ~TOP_K_NEG_INF_BITS;

template <bool LIVE_ONLY>
static __device__ __forceinline__ uint32_t top_k_float_bits(float value) {
    const uint32_t bits = __float_as_uint(value);
    if constexpr (LIVE_ONLY) {
        const uint32_t magnitude = bits & 0x7FFFFFFFU;
        if (magnitude > 0x7F800000U) {
            return TOP_K_NEG_INF_BITS;
        }
        if (magnitude == 0) {
            return 0;
        }
    }
    return bits;
}

static __device__ __forceinline__ uint32_t top_k_order_bits(uint32_t bits) {
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

template <bool LIVE_ONLY>
static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    return top_k_order_bits(top_k_float_bits<LIVE_ONLY>(value));
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS, bool BLOCK_SKIP, bool LIVE_ONLY>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        const uint8_t * __restrict__ block_flags,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;
    if constexpr (BLOCK_SKIP) {
        if (shift < 32 - RADIX_BITS && (block_flags[blockIdx.x] & 1u) == 0u) {
            return;
        }
    }

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    if (shift == 32 - RADIX_BITS) {
        int cnt_bin0   = 0;
        int cnt_bin128 = 0;
        for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
            const float v = row_src[col];
            const uint32_t bits = top_k_float_bits<LIVE_ONLY>(v);
            if (bits == TOP_K_NEG_INF_BITS) {
                cnt_bin0++;
            } else if (bits == 0x00000000U) {
                cnt_bin128++;
            } else {
                atomicAdd(&histogram[top_k_order_bits(bits) >> 24], 1);
            }
        }
        constexpr int warp_size = ggml_cuda_get_physical_warp_size();
        const int lane = tid % warp_size;
        cnt_bin0   = warp_reduce_sum<warp_size>(cnt_bin0);
        cnt_bin128 = warp_reduce_sum<warp_size>(cnt_bin128);
        if (lane == 0) {
            if (cnt_bin0)   { atomicAdd(&histogram[0],   cnt_bin0);   }
            if (cnt_bin128) { atomicAdd(&histogram[128], cnt_bin128); }
        }
    } else {
        const top_k_radix_state state = states[row];
        for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered<LIVE_ONLY>(row_src[col]);
            if ((key & state.prefix_mask) == state.prefix) {
                atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
            }
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS, bool FIRST_PASS, bool BLOCK_SKIP, bool LIVE_ONLY>
static __global__ void top_k_radix_histogram_vec4(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        const uint8_t * __restrict__ block_flags,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;
    if constexpr (BLOCK_SKIP && !FIRST_PASS) {
        if ((block_flags[blockIdx.x] & 1u) == 0u) {
            return;
        }
    }

    const int row       = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid       = threadIdx.x;
    const float4 * row_src4 = reinterpret_cast<const float4 *>(src + (size_t) row * ncols);
    const int64_t col4_begin = ((int64_t) row_block * block_cols) >> 2;
    const int64_t col4_end   = min((int64_t) row_block * block_cols + block_cols, (int64_t) ncols) >> 2;
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    if constexpr (FIRST_PASS) {
        // Register-accumulate the two hottest bins (-INFINITY -> bin 0, +0.0f -> bin 128)
        // to avoid 32-way LDS atomic bank conflicts on masked / ReLU-zero lightning_indexer rows.
        int cnt_bin0   = 0;
        int cnt_bin128 = 0;
        auto accum = [&](float val) {
            const uint32_t bits = top_k_float_bits<LIVE_ONLY>(val);
            if (bits == TOP_K_NEG_INF_BITS) {
                cnt_bin0++;
            } else if (bits == 0x00000000U) {
                cnt_bin128++;
            } else {
                atomicAdd(&histogram[top_k_order_bits(bits) >> 24], 1);
            }
        };
        for (int64_t col4 = col4_begin + tid; col4 < col4_end; col4 += BLOCK_SIZE) {
            const float4 v = row_src4[col4];
            accum(v.x);
            accum(v.y);
            accum(v.z);
            accum(v.w);
        }
        constexpr int warp_size = ggml_cuda_get_physical_warp_size();
        const int lane = tid % warp_size;
        cnt_bin0   = warp_reduce_sum<warp_size>(cnt_bin0);
        cnt_bin128 = warp_reduce_sum<warp_size>(cnt_bin128);
        if (lane == 0) {
            if (cnt_bin0)   { atomicAdd(&histogram[0],   cnt_bin0);   }
            if (cnt_bin128) { atomicAdd(&histogram[128], cnt_bin128); }
        }
    } else {
        const top_k_radix_state state = states[row];
        const uint32_t prefix      = state.prefix;
        const uint32_t prefix_mask = state.prefix_mask;
        for (int64_t col4 = col4_begin + tid; col4 < col4_end; col4 += BLOCK_SIZE) {
            const float4   v  = row_src4[col4];
            const uint32_t k0 = top_k_float_to_ordered<LIVE_ONLY>(v.x);
            const uint32_t k1 = top_k_float_to_ordered<LIVE_ONLY>(v.y);
            const uint32_t k2 = top_k_float_to_ordered<LIVE_ONLY>(v.z);
            const uint32_t k3 = top_k_float_to_ordered<LIVE_ONLY>(v.w);
            if ((k0 & prefix_mask) == prefix) {
                atomicAdd(&histogram[(k0 >> shift) & (NBINS - 1)], 1);
            }
            if ((k1 & prefix_mask) == prefix) {
                atomicAdd(&histogram[(k1 >> shift) & (NBINS - 1)], 1);
            }
            if ((k2 & prefix_mask) == prefix) {
                atomicAdd(&histogram[(k2 >> shift) & (NBINS - 1)], 1);
            }
            if ((k3 & prefix_mask) == prefix) {
                atomicAdd(&histogram[(k3 >> shift) & (NBINS - 1)], 1);
            }
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

// Parallel 8-warp suffix sum across 256 radix bins (replaces 256-iter tid==0 serial loop).
// Returns the winning bin in [0..255] via s_bin and updates states[row] with 100% bit-exact rank/prefix.
template<int BLOCK_SIZE, int RADIX_BITS>
static __device__ __forceinline__ int top_k_radix_select_bin_parallel(
        const int * __restrict__ histogram,
        top_k_radix_state * __restrict__ states,
        const int row,
        const int shift,
        int & s_bin) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    static_assert(BLOCK_SIZE == NBINS, "BLOCK_SIZE must equal NBINS");

    __shared__ int warp_sums[nwarps];
    __shared__ top_k_radix_state s_state;

    const int tid  = threadIdx.x;
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;

    if (tid == 0) {
        s_state = states[row];
    }

    // Reverse order: tid 0 -> bin 255 (largest), tid 255 -> bin 0 (smallest).
    const int rev  = (NBINS - 1) - tid;
    const int val  = histogram[rev];
    const int incl = warp_prefix_inclusive_sum<int, warp_size>(val);
    if (lane == warp_size - 1) {
        warp_sums[warp] = incl;
    }
    __syncthreads();

    int warp_off = 0;
#pragma unroll
    for (int w = 0; w < nwarps; ++w) {
        if (w < warp) {
            warp_off += warp_sums[w];
        }
    }

    const int suffix_incl = warp_off + incl;
    const int suffix_excl = suffix_incl - val;
    const int orig_rank   = s_state.rank;

    if (suffix_excl < orig_rank && (suffix_incl >= orig_rank || rev == 0)) {
        top_k_radix_state next = s_state;
        next.rank         = orig_rank - suffix_excl;
        next.prefix      |= (uint32_t) rev << shift;
        next.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row]       = next;
        s_bin             = rev;
    }
    __syncthreads();
    return s_bin;
}

template<int BLOCK_SIZE, int RADIX_BITS, bool PARALLEL_SELECT = true>
static __global__ void top_k_radix_select_skip(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        uint8_t * __restrict__ block_flags,
        int * __restrict__ block_ties,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const bool first_pass = (shift == 32 - RADIX_BITS);
    uint8_t * row_flags = block_flags + (size_t) row * blocks_per_row;
    int     * row_ties  = block_ties  + (size_t) row * blocks_per_row;
    __shared__ int histogram[NBINS];
    __shared__ int s_bin;

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        if (first_pass || (row_flags[row_block] & 1u)) {
            const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
            count += block_histograms[offset + tid];
        }
    }
    histogram[tid] = count;
    __syncthreads();

    int bin;
    if constexpr (PARALLEL_SELECT) {
        bin = top_k_radix_select_bin_parallel<BLOCK_SIZE, RADIX_BITS>(histogram, states, row, shift, s_bin);
    } else {
        if (tid == 0) {
            top_k_radix_state state = states[row];
            int b = NBINS - 1;
            while (b > 0 && histogram[b] < state.rank) {
                state.rank -= histogram[b--];
            }
            state.prefix |= (uint32_t) b << shift;
            state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
            states[row] = state;
            s_bin = b;
        }
        __syncthreads();
        bin = s_bin;
    }

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int warp   = tid / warp_size;
    const int lane   = tid % warp_size;
    const int nwarps = BLOCK_SIZE / warp_size;

    for (int row_block = warp; row_block < blocks_per_row; row_block += nwarps) {
        const uint8_t prev_flag = first_pass ? 1u : row_flags[row_block];
        if (prev_flag & 1u) {
            const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
            bool local_gt = false;
#pragma unroll
            for (int b = lane; b < NBINS; b += warp_size) {
                if (b > bin && block_histograms[offset + b] > 0) {
                    local_gt = true;
                }
            }
            const bool any_gt = ggml_cuda_any(local_gt);
            if (lane == 0) {
                const int c_bin = block_histograms[offset + bin];
                const uint8_t keep_gt = first_pass ? 0u : (prev_flag & 2u);
                row_flags[row_block] = keep_gt | (any_gt ? 2u : 0u) | (c_bin > 0 ? 1u : 0u);
                if (shift == 0) {
                    row_ties[row_block] = c_bin;
                }
            }
        } else if (shift == 0 && lane == 0) {
            row_ties[row_block] = 0;
        }
    }
}

template<int BLOCK_SIZE, int RADIX_BITS, bool PARALLEL_SELECT = true>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];
    __shared__ int s_bin;

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if constexpr (PARALLEL_SELECT) {
        (void) top_k_radix_select_bin_parallel<BLOCK_SIZE, RADIX_BITS>(histogram, states, row, shift, s_bin);
    } else {
        if (tid == 0) {
            top_k_radix_state state = states[row];
            int bin = NBINS - 1;
            while (bin > 0 && histogram[bin] < state.rank) {
                state.rank -= histogram[bin--];
            }
            state.prefix |= (uint32_t) bin << shift;
            state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
            states[row] = state;
        }
    }
}

template<int BLOCK_SIZE, int RADIX_BITS, bool LIVE_ONLY = false>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const float val = row_src[col];
        const uint32_t key = top_k_float_to_ordered<LIVE_ONLY>(val);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = (int) col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const float   val    = col < warp_end ? row_src[col] : -INFINITY;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered<LIVE_ONLY>(val) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = LIVE_ONLY && threshold == TOP_K_NEG_INF_KEY ? -1 : (int) col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

template<int BLOCK_SIZE, int RADIX_BITS, bool ALIGNED_VEC4, bool BLOCK_SKIP = false, bool LIVE_ONLY = false>
static __global__ void top_k_radix_gather_opt(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        const uint8_t * __restrict__ block_flags,
        const int * __restrict__ block_ties_compact,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    bool has_gt = true;
    int pos = 0;
    int cur_block_ties = 0;
    if constexpr (BLOCK_SKIP) {
        const uint8_t bf = block_flags[blockIdx.x];
        if (bf == 0u) {
            return;
        }
        has_gt = (bf & 2u) != 0u;
        const int * row_ties = block_ties_compact + (size_t) row * blocks_per_row;
        cur_block_ties = row_ties[row_block];
        if (!has_gt) {
            if (cur_block_ties == 0) {
                return;
            }
            for (int b = lane; b < row_block; b += warp_size) {
                pos += row_ties[b];
            }
            pos = warp_reduce_sum<warp_size>(pos);
            if (pos >= rank) {
                return;
            }
        }
    }

    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    if (!has_gt) {
        if constexpr (ALIGNED_VEC4) {
            const float4 * row_src4 = reinterpret_cast<const float4 *>(row_src);
            for (int64_t tile = warp_begin; tile < warp_end; tile += (int64_t) warp_size * 4) {
                const int64_t c0 = tile + (int64_t) lane * 4;
                if (c0 < warp_end) {
                    const float4 v = row_src4[c0 >> 2];
                    nties += (int) (top_k_float_to_ordered<LIVE_ONLY>(v.x) == threshold)
                           + (int) (top_k_float_to_ordered<LIVE_ONLY>(v.y) == threshold)
                           + (int) (top_k_float_to_ordered<LIVE_ONLY>(v.z) == threshold)
                           + (int) (top_k_float_to_ordered<LIVE_ONLY>(v.w) == threshold);
                }
            }
        } else {
            for (int64_t tile = warp_begin; tile < warp_end; tile += warp_size) {
                const int64_t col = tile + lane;
                if (col < warp_end && top_k_float_to_ordered<LIVE_ONLY>(row_src[col]) == threshold) {
                    nties++;
                }
            }
        }
    } else if constexpr (ALIGNED_VEC4) {
        const float4 * row_src4 = reinterpret_cast<const float4 *>(row_src);
        for (int64_t tile = warp_begin; tile < warp_end; tile += (int64_t) warp_size * 4) {
            const int64_t c0 = tile + (int64_t) lane * 4;
            bool gt0 = false, gt1 = false, gt2 = false, gt3 = false;
            float4 v = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            if (c0 < warp_end) {
                v = row_src4[c0 >> 2];
                const uint32_t k0 = top_k_float_to_ordered<LIVE_ONLY>(v.x);
                const uint32_t k1 = top_k_float_to_ordered<LIVE_ONLY>(v.y);
                const uint32_t k2 = top_k_float_to_ordered<LIVE_ONLY>(v.z);
                const uint32_t k3 = top_k_float_to_ordered<LIVE_ONLY>(v.w);
                gt0 = k0 > threshold;
                gt1 = k1 > threshold;
                gt2 = k2 > threshold;
                gt3 = k3 > threshold;
                nties += (int) (k0 == threshold) + (int) (k1 == threshold) + (int) (k2 == threshold) + (int) (k3 == threshold);
            }
            const int lane_gt = (int) gt0 + (int) gt1 + (int) gt2 + (int) gt3;
            if (ggml_cuda_any(lane_gt != 0)) {
                const int prefix = warp_prefix_inclusive_sum<int, warp_size>(lane_gt);
                int warp_base = 0;
                if (lane == warp_size - 1) {
                    warp_base = atomicAdd(&state->greater_count, prefix);
                }
                warp_base = ggml_cuda_shfl(warp_base, warp_size - 1, warp_size);
                int out_pos = warp_base + prefix - lane_gt;
                if (gt0) { row_dst[out_pos++] = (int) (c0 + 0); }
                if (gt1) { row_dst[out_pos++] = (int) (c0 + 1); }
                if (gt2) { row_dst[out_pos++] = (int) (c0 + 2); }
                if (gt3) { row_dst[out_pos++] = (int) (c0 + 3); }
            }
        }
    } else {
        for (int64_t tile = warp_begin; tile < warp_end; tile += warp_size) {
            const int64_t col = tile + lane;
            bool gt = false;
            float val = -INFINITY;
            if (col < warp_end) {
                val = row_src[col];
                const uint32_t key = top_k_float_to_ordered<LIVE_ONLY>(val);
                gt = key > threshold;
                if (key == threshold) {
                    nties++;
                }
            }
            const ggml_cuda_thread_mask_t gt_mask = ggml_cuda_ballot(gt);
            if (gt_mask != 0) {
                const int warp_gt = ggml_cuda_popc(gt_mask);
                int warp_base = 0;
                if (lane == 0) {
                    warp_base = atomicAdd(&state->greater_count, warp_gt);
                }
                warp_base = ggml_cuda_shfl(warp_base, 0, warp_size);
                if (gt) {
                    const int offset = ggml_cuda_popc(gt_mask & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
                    row_dst[warp_base + offset] = (int) col;
                }
            }
        }
    }

    if constexpr (BLOCK_SKIP) {
        if (has_gt) {
            if (cur_block_ties == 0) {
                return;
            }
            const int * row_ties = block_ties_compact + (size_t) row * blocks_per_row;
            for (int b = lane; b < row_block; b += warp_size) {
                pos += row_ties[b];
            }
            pos = warp_reduce_sum<warp_size>(pos);
            if (pos >= rank) {
                return;
            }
        }
    } else {
        const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
        for (int b = lane; b < row_block; b += warp_size) {
            pos += block_ties[b * NBINS];
        }
        pos = warp_reduce_sum<warp_size>(pos);
        if (pos >= rank || block_ties[row_block * NBINS] == 0) {
            return;
        }
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const float   val    = col < warp_end ? row_src[col] : -INFINITY;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered<LIVE_ONLY>(val) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = LIVE_ONLY && threshold == TOP_K_NEG_INF_KEY ? -1 : (int) col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

template <bool LIVE_ONLY = false>
static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    static const bool top_k_opt = []() {
        const char * env = std::getenv("GGML_CUDA_TOP_K_OPT");
        return !env || std::atoi(env) != 0;
    }();
    static const bool top_k_block_skip = []() {
        const char * env = std::getenv("GGML_CUDA_TOP_K_BLOCK_SKIP");
        return !env || std::atoi(env) != 0;
    }();
    static const bool top_k_parallel_select = []() {
        const char * env = std::getenv("GGML_CUDA_TOP_K_PARALLEL_SELECT");
        return !env || std::atoi(env) != 0;
    }();
    static const int top_k_max_blocks = []() {
        const char * env = std::getenv("GGML_CUDA_TOP_K_MAX_BLOCKS");
        return env ? std::max(64, std::atoi(env)) : 64;
    }();
    const bool use_block_skip = top_k_opt && top_k_block_skip &&
        (ncols >= (top_k_parallel_select ? 32768 : 131072) || (int64_t) ncols * nrows >= (top_k_parallel_select ? 524288 : 1048576));
    const int max_bpr = use_block_skip
        ? (ncols >= 262144 ? top_k_max_blocks : (ncols >= 65536 ? std::min(top_k_max_blocks, 256) : 64))
        : 64;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, max_bpr);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    ggml_cuda_pool_alloc<uint8_t> block_flags_alloc(pool, use_block_skip ? (size_t) chunk_nrows * blocks_per_row : 0);
    ggml_cuda_pool_alloc<int> block_ties_alloc(pool, use_block_skip ? (size_t) chunk_nrows * blocks_per_row : 0);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();
    uint8_t * block_flags = use_block_skip ? block_flags_alloc.get() : nullptr;
    int * block_ties = use_block_skip ? block_ties_alloc.get() : nullptr;

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const bool aligned_vec4 = top_k_opt && ((uintptr_t) src % 16 == 0) && (ncols % 4 == 0);
        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            if (use_block_skip) {
                if (aligned_vec4) {
                    if (shift == 32 - RADIX_BITS) {
                        top_k_radix_histogram_vec4<BLOCK_SIZE, RADIX_BITS, true, true, LIVE_ONLY>
                            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                                src, states, histograms, block_flags, ncols, block_cols, blocks_per_row, shift);
                    } else {
                        top_k_radix_histogram_vec4<BLOCK_SIZE, RADIX_BITS, false, true, LIVE_ONLY>
                            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                                src, states, histograms, block_flags, ncols, block_cols, blocks_per_row, shift);
                    }
                } else {
                    top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS, true, LIVE_ONLY>
                        <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                            src, states, histograms, block_flags, ncols, block_cols, blocks_per_row, shift);
                }
                if (top_k_parallel_select) {
                    top_k_radix_select_skip<BLOCK_SIZE, RADIX_BITS, true>
                        <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(
                            histograms, states, block_flags, block_ties, blocks_per_row, shift);
                } else {
                    top_k_radix_select_skip<BLOCK_SIZE, RADIX_BITS, false>
                        <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(
                            histograms, states, block_flags, block_ties, blocks_per_row, shift);
                }
            } else {
                if (aligned_vec4) {
                    if (shift == 32 - RADIX_BITS) {
                        top_k_radix_histogram_vec4<BLOCK_SIZE, RADIX_BITS, true, false, LIVE_ONLY>
                            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                                src, states, histograms, nullptr, ncols, block_cols, blocks_per_row, shift);
                    } else {
                        top_k_radix_histogram_vec4<BLOCK_SIZE, RADIX_BITS, false, false, LIVE_ONLY>
                            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                                src, states, histograms, nullptr, ncols, block_cols, blocks_per_row, shift);
                    }
                } else {
                    top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS, false, LIVE_ONLY>
                        <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                            src, states, histograms, nullptr, ncols, block_cols, blocks_per_row, shift);
                }
                if (top_k_parallel_select) {
                    top_k_radix_select<BLOCK_SIZE, RADIX_BITS, true>
                        <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
                } else {
                    top_k_radix_select<BLOCK_SIZE, RADIX_BITS, false>
                        <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
                }
            }
        }

        if (use_block_skip) {
            if (aligned_vec4) {
                top_k_radix_gather_opt<BLOCK_SIZE, RADIX_BITS, true, true, LIVE_ONLY>
                    <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                        src, dst, histograms, block_flags, block_ties, states, ncols, block_cols, k, blocks_per_row);
            } else {
                top_k_radix_gather_opt<BLOCK_SIZE, RADIX_BITS, false, true, LIVE_ONLY>
                    <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                        src, dst, histograms, block_flags, block_ties, states, ncols, block_cols, k, blocks_per_row);
            }
        } else if (top_k_opt) {
            if (aligned_vec4) {
                top_k_radix_gather_opt<BLOCK_SIZE, RADIX_BITS, true, false, LIVE_ONLY>
                    <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                        src, dst, histograms, nullptr, nullptr, states, ncols, block_cols, k, blocks_per_row);
            } else {
                top_k_radix_gather_opt<BLOCK_SIZE, RADIX_BITS, false, false, LIVE_ONLY>
                    <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                        src, dst, histograms, nullptr, nullptr, states, ncols, block_cols, k, blocks_per_row);
            }
        } else {
            top_k_radix_gather<BLOCK_SIZE, RADIX_BITS, LIVE_ONLY>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);
        }

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k_live(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    // Normalize masked scores before radix selection so NaNs cannot displace live picks.
    top_k_radix_cuda<true>(pool, src0_d, dst_d, ncols, nrows, k, stream);
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
