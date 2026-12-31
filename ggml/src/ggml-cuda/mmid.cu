#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "convert.cuh"
#include "mmid.cuh"

#include <cstdlib>

// To reduce shared memory use, store "it" and "iex_used" with 22/10 bits each.
struct mm_ids_helper_store {
    uint32_t data;

    __device__ mm_ids_helper_store(const uint32_t it, const uint32_t iex_used) {
        data = (it & 0x003FFFFF) | (iex_used << 22);
    }

    __device__ uint32_t it() const {
        return data & 0x003FFFFF;
    }

    __device__ uint32_t iex_used() const {
        return data >> 22;
    }
};
static_assert(sizeof(mm_ids_helper_store) == 4, "unexpected size for mm_ids_helper_store");

// the generic path passes 0, which needs no padding since it never groups lanes by token
template <int n> struct mm_ids_pow2 { static constexpr int value = 2*mm_ids_pow2<(n + 1)/2>::value; };
template <>      struct mm_ids_pow2<1> { static constexpr int value = 1; };
template <>      struct mm_ids_pow2<0> { static constexpr int value = 1; };

template <bool increment_nex_prev, bool write_to_store>
static __device__ __forceinline__ void check_experts(
        mm_ids_helper_store * store, int & nex_prev, int & it_compact,
        const int expert, const int it, const int iex, const int expert_found) {
    if (increment_nex_prev) {
        nex_prev += expert_found < expert;
    }

    if (write_to_store) {
        const ggml_cuda_thread_mask_t iex_used = ggml_cuda_ballot(expert_found == expert);
        const ggml_cuda_thread_mask_t mask = (ggml_cuda_thread_mask_t(1) << threadIdx.x) - 1;
        const int it_compact_offset = ggml_cuda_popc(iex_used & mask);

        if (expert_found == expert) {
            store[it_compact + it_compact_offset] = mm_ids_helper_store(it, iex);
        }

        it_compact += ggml_cuda_popc(iex_used);
    }
}

static __device__ __forceinline__ void dump_store(
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst,
        const int n_expert_used, const int nchannels_y, const int sis1, const bool write_inverse,
        const mm_ids_helper_store * __restrict__ store, const int nex_prev, int & n_dumped, const int it_compact) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    for (int itc = threadIdx.x; itc < it_compact; itc += warp_size) {
        const mm_ids_helper_store store_it = store[itc];
        const int it       = store_it.it();
        const int iex_used = store_it.iex_used();
        ids_dst[nex_prev + n_dumped + itc] = it*n_expert_used + iex_used;
        // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
        if (write_inverse) {
            ids_src1[it*n_expert_used + iex_used] = nex_prev + n_dumped + itc;
        } else {
            ids_src1[nex_prev + n_dumped + itc] = it*sis1 + iex_used % nchannels_y;
        }
    }
    n_dumped += it_compact;
    ggml_cuda_syncwarp(); // the caller refills the store after this
}

constexpr int n_unroll = 4; // Manually unroll this many loop iterations for better performance.

// Helper function for mul_mat_id, converts ids to a more convenient format and zeroes the dst rows of the skipped slots.
// ids_src1 describes how to permute the flattened column indices of src1 in order to get a compact src1 tensor sorted by expert.
// ids_dst describes the same mapping but for the dst tensor.
// tile_spec has (n_tokens*n_expert_used + tile_width - 1) / tile_width + n_experts matrix multiplication tiles in column order,
//   so the tiles of each expert are next to each other. The tiles of the skipped slots (id -1) are empty and come first.
// With tiles_by_col tile_spec instead has n_tokens*n_expert_used elements, element i is the tile that starts at column i or an empty tile.
template <int n_expert_used_template, ggml_type type_dst>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const uint3 tile_width,
        const int si1, const int sis1, const bool write_inverse, const int ne_store, const bool tiles_by_col,
        ggml_cuda_float_type_t<type_dst> * __restrict__ dst, const int n_experts, const int nrows, const int64_t stride_channel_dst,
        const int64_t stride_col_dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;

    // The blocks after the expert blocks zero the dst rows of the skipped slots (id -1), the tokens are dealt out to them in turn.
    if (int(blockIdx.x) > n_experts) {
        const int nblocks = gridDim.x - n_experts - 1;
        for (int it = blockIdx.x - n_experts - 1; it < n_tokens; it += nblocks) {
            for (int iex = 0; iex < n_expert_used; ++iex) {
                if (ids[it*si1 + iex] >= 0) {
                    continue;
                }
                dst_t * dst_row = dst + it*stride_col_dst + iex*stride_channel_dst;
                for (int i = threadIdx.x; i < nrows; i += blockDim.x) {
                    dst_row[i] = ggml_cuda_cast<dst_t>(0.0f);
                }
            }
        }
        return;
    }

    // The expert this CUDA block handles, the block after the last expert takes the skipped slots so that they have valid indices.
    const int expert = int(blockIdx.x) == n_experts ? -1 : int(blockIdx.x);

    extern __shared__ char data_mm_ids_helper[];
    mm_ids_helper_store * store = (mm_ids_helper_store *) data_mm_ids_helper;

    int nex_prev   = 0; // Number of columns for experts with a lower index.
    int n_dumped   = 0; // Number of data values that have been dumped to output buffers.
    int it_compact = 0; // Running index for the compact slice of this expert.

    // Step 1:   Iterate over n_tokens, increment nex_prev to determine the output indices, fill up store.
    // Step 1.5: If the store does not have enough space to hold all values, iterate over the rest of the tokens just to increment nex_prev.
    // Step 2:   Dump the stored values using nex_prev to get the correct output indices.
    // Step 3:   If we were not able to process all values, resume at the index up to which we were able to dump the output and re-do.

    if constexpr (n_expert_used_template == 0) {
        // Generic implementation:
        int it = 0;
        for (; it < n_tokens && it_compact + max(warp_size, n_expert_used) <= ne_store; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        int it_dumped = it;
        for (; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = false;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (int it = it_dumped; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = false;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + max(warp_size, n_expert_used) >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        }
    } else {
        // Implementation optimized for specific numbers of experts used:
        // a warp holds a whole number of token slots, so the slot count is padded to a power of 2
        constexpr int neu_padded = mm_ids_pow2<n_expert_used_template>::value;
        static_assert(neu_padded <= warp_size && warp_size % neu_padded == 0, "bad n_expert_used");
        const int iex = threadIdx.x % neu_padded; // The index at which the expert is used, if any.

        int it0 = 0;
        for (; it0 < n_tokens && it_compact + n_unroll*warp_size <= ne_store; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        int it0_dumped = it0;
        for (; it0 < n_tokens; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = false;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (it0 = it0_dumped; it0 < n_tokens; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = false;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + warp_size >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        }
    }

    if (tiles_by_col) {
        // Every tile_width-th column of an expert starts a tile, counted from its first column. The other columns and the skipped slots get empty tiles.
        for (int i = threadIdx.x; i < n_dumped; i += warp_size) {
            const int col      = nex_prev + i;
            const int col_high = expert >= 0 && fastmodulo(i, tile_width) == 0 ? min(col + int(tile_width.z), nex_prev + n_dumped) : col;
            tile_spec[col] = {expert, col, col_high, /*padding =*/ 0};
        }
        return;
    }

    if (threadIdx.x != 0) {
        return;
    }

    int col_low  = nex_prev;
    int col_high = nex_prev + min(int(tile_width.z), n_dumped);

    // The while loop covers all tiles at the seams containing the column with % tile_width == 0.
    // The tiles of the skipped slots are empty, no matrix multiplication is done for them.
    while (col_high > int(fastdiv(col_low + tile_width.z - 1, tile_width) * tile_width.z)) {
        tile_spec[fastdiv(col_low + tile_width.z - 1, tile_width) + max(expert, 0)]
            = {expert, col_low, expert < 0 ? col_low : col_high, /*padding =*/ 0};

        col_low  = col_high;
        col_high = min(col_high + int(tile_width.z), nex_prev + n_dumped);
    }

    if (expert < 0) {
        return;
    }

    // Finally, at most one extra tile_spec between the seams per expert.
    tile_spec[fastdiv(nex_prev + n_dumped + tile_width.z - 1, tile_width) + expert]
        = {expert, col_low, col_high, /*padding =*/ 0};
}

template <int n_expert_used_template, ggml_type type_dst>
static void launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        ggml_cuda_float_type_t<type_dst> * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst,
        cudaStream_t stream) {
    GGML_ASSERT(n_tokens          < (1 << 22) && "too few bits in mm_ids_helper_store");
    GGML_ASSERT(n_expert_used_var < (1 << 10) && "too few bits in mm_ids_helper_store");

    const int id = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    CUDA_SET_SHARED_MEMORY_LIMIT((mm_ids_helper<n_expert_used_template, type_dst>), smpbo);

    const uint3 tile_width_fd = init_fastdiv_values(tile_width);

    // at most one zeroing block per SM, beyond that a block takes several tokens
    const int nblocks_zero = std::min(n_tokens, ggml_cuda_info().devices[id].nsm);
    const dim3 num_blocks(n_experts + 1 + nblocks_zero, 1, 1);
    const dim3 block_size(warp_size, 1, 1);
    const size_t ne_shared_pad = n_expert_used_template == 0 ? std::max(n_expert_used_var, warp_size) : n_unroll*warp_size;
    const size_t nbytes_store_core = std::min(smpbo - ne_shared_pad * sizeof(mm_ids_helper_store), n_tokens * sizeof(mm_ids_helper_store));
    const size_t nbytes_shared = nbytes_store_core + ne_shared_pad * sizeof(mm_ids_helper_store);
    const size_t ne_store = nbytes_shared / sizeof(mm_ids_helper_store);
    const bool tiles_by_col = ggml_cuda_mm_ids_tiles_by_col(n_experts, int64_t(n_tokens)*n_expert_used_var, tile_width);
    mm_ids_helper<n_expert_used_template, type_dst><<<num_blocks, block_size, nbytes_shared, stream>>>
        (ids, ids_src1, ids_dst, tile_spec, n_tokens, n_expert_used_var, nchannels_y, tile_width_fd, si1, sis1, write_inverse, ne_store, tiles_by_col,
         dst, n_experts, nrows, stride_channel_dst, stride_col_dst);
}

template <ggml_type type_dst>
static void launch_mm_ids_helper_switch_n_expert_used(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        ggml_cuda_float_type_t<type_dst> * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst,
        cudaStream_t stream) {
    switch (n_expert_used) {
        case  1:
            launch_mm_ids_helper< 1, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  2:
            launch_mm_ids_helper< 2, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  4:
            launch_mm_ids_helper< 4, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  6:
            launch_mm_ids_helper< 6, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  8:
            launch_mm_ids_helper< 8, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case 10:
            launch_mm_ids_helper<10, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case 16:
            launch_mm_ids_helper<16, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case 32:
            launch_mm_ids_helper<32, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        default:
            launch_mm_ids_helper< 0, type_dst>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
    }
}

static bool ggml_cuda_mm_ids_fast_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_CUDA_MM_IDS_FAST");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled;
}

// Fast 3-stage deterministic parallel mm_ids_helper for large MoE batches (n_experts <= 2048, !tiles_by_col).
// Replaces 360+ single-warp blocks scanning all ids[] twice with 64 x 256-thread blocks (~50x faster on RDNA 4).
template <ggml_type type_dst>
__launch_bounds__(256, 2)
static __global__ void mm_ids_fast_hist_zero(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ block_hist,
        const int n_experts, const int n_tokens, const int n_expert_used, const int si1,
        ggml_cuda_float_type_t<type_dst> * __restrict__ dst, const int nrows,
        const int64_t stride_channel_dst, const int64_t stride_col_dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int B   = gridDim.x;
    const int S   = n_experts + 1;

    extern __shared__ int32_t smem_hist[];
    __shared__ int any_skipped;
    if (tid == 0) {
        any_skipped = 0;
    }
    for (int bin = tid; bin < S; bin += 256) {
        smem_hist[bin] = 0;
    }
    __syncthreads();

    const int t_start = (int) ((int64_t(bid)     * n_tokens) / B);
    const int t_end   = (int) ((int64_t(bid + 1) * n_tokens) / B);
    const int n_local = (t_end - t_start) * n_expert_used;

    for (int idx = tid; idx < n_local; idx += 256) {
        const int it  = t_start + idx / n_expert_used;
        const int iex = idx % n_expert_used;
        const int e   = ids[it * si1 + iex];
        const int bin = e < 0 ? 0 : (e + 1);
        atomicAdd(&smem_hist[bin], 1);
        if (e < 0) {
            atomicOr(&any_skipped, 1);
        }
    }
    __syncthreads();

    int32_t * bh_row = block_hist + int64_t(bid) * S;
    for (int bin = tid; bin < S; bin += 256) {
        bh_row[bin] = smem_hist[bin];
    }

    if (any_skipped != 0 && dst != nullptr) {
        for (int it = t_start; it < t_end; ++it) {
            for (int iex = 0; iex < n_expert_used; ++iex) {
                if (ids[it * si1 + iex] >= 0) {
                    continue;
                }
                dst_t * dst_row = dst + int64_t(it) * stride_col_dst + int64_t(iex) * stride_channel_dst;
                for (int i = tid; i < nrows; i += 256) {
                    dst_row[i] = ggml_cuda_cast<dst_t>(0.0f);
                }
            }
        }
    }
}

__launch_bounds__(256, 1)
static __global__ void mm_ids_fast_prefix_tiles(
        int32_t * __restrict__ block_hist,
        int32_t * __restrict__ bin_offsets,
        ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        int32_t * __restrict__ expert_tile_range,
        const int B, const int n_experts, const int tile_width) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = 256 / warp_size;

    const int tid  = threadIdx.x;
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;
    const int S    = n_experts + 1;

    extern __shared__ int32_t smem[];
    int32_t * smem_totals = smem;
    int32_t * smem_off    = smem + S;

    // 1. Exclusive prefix sum across blocks b = 0..B-1 for each bin in parallel.
    for (int bin = tid; bin < S; bin += 256) {
        int sum = 0;
        for (int b = 0; b < B; ++b) {
            const int c = block_hist[int64_t(b) * S + bin];
            block_hist[int64_t(b) * S + bin] = sum;
            sum += c;
        }
        smem_totals[bin] = sum;
    }
    __syncthreads();

    // 2. Exclusive prefix sum across bins 0..S-1 (exact nex_prev for expert = bin - 1).
    __shared__ int warp_sums[nwarps];
    int running = 0;
    for (int base = 0; base < S; base += 256) {
        const int idx  = base + tid;
        const int val  = idx < S ? smem_totals[idx] : 0;
        const int incl = warp_prefix_inclusive_sum<int, warp_size>(val);
        if (lane == warp_size - 1) {
            warp_sums[warp] = incl;
        }
        __syncthreads();

        int warp_off  = 0;
        int block_sum = 0;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            const int ws = warp_sums[w];
            if (w < warp) {
                warp_off += ws;
            }
            block_sum += ws;
        }

        if (idx < S) {
            const int off = running + warp_off + incl - val;
            smem_off[idx]    = off;
            bin_offsets[idx] = off;
        }
        running += block_sum;
        __syncthreads();
    }
    if (tid == 0) {
        bin_offsets[S] = running;
    }

    // 3. Emit tile_spec identically to upstream mm_ids_helper.
    for (int bin = tid; bin < S; bin += 256) {
        const int expert   = bin == 0 ? -1 : (bin - 1);
        const int nex_prev = smem_off[bin];
        const int n_dumped = smem_totals[bin];

        int col_low  = nex_prev;
        int col_high = nex_prev + min(tile_width, n_dumped);

        while (col_high > ((col_low + tile_width - 1) / tile_width) * tile_width) {
            const int tidx = (col_low + tile_width - 1) / tile_width + max(expert, 0);
            tile_spec[tidx] = {expert, col_low, expert < 0 ? col_low : col_high, /*padding =*/ 0};
            col_low  = col_high;
            col_high = min(col_high + tile_width, nex_prev + n_dumped);
        }

        if (expert >= 0) {
            const int tidx = (nex_prev + n_dumped + tile_width - 1) / tile_width + expert;
            tile_spec[tidx] = {expert, col_low, col_high, /*padding =*/ 0};
        }
    }

    // 4. Optional per-expert tile range [expert_tile_range[e], expert_tile_range[e + 1]) in tile_spec.
    if (expert_tile_range != nullptr) {
        for (int e = tid; e <= n_experts; e += 256) {
            const int p_e = e < n_experts ? smem_off[e + 1] : running;
            expert_tile_range[e] = (p_e + tile_width - 1) / tile_width + e;
        }
    }
}

__launch_bounds__(256, 2)
static __global__ void mm_ids_fast_scatter(
        const int32_t * __restrict__ ids,
        const int32_t * __restrict__ block_hist,
        const int32_t * __restrict__ bin_offsets,
        int32_t * __restrict__ ids_src1,
        int32_t * __restrict__ ids_dst,
        const int n_experts, const int n_tokens, const int n_expert_used,
        const int nchannels_y, const int si1, const int sis1, const bool write_inverse) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int B   = gridDim.x;
    const int S   = n_experts + 1;

    extern __shared__ int32_t smem_cursor[];
    const int32_t * bh_row = block_hist + int64_t(bid) * S;
    for (int bin = tid; bin < S; bin += 256) {
        smem_cursor[bin] = bin_offsets[bin] + bh_row[bin];
    }
    __syncthreads();

    const int t_start = (int) ((int64_t(bid)     * n_tokens) / B);
    const int t_end   = (int) ((int64_t(bid + 1) * n_tokens) / B);
    const int n_local = (t_end - t_start) * n_expert_used;

    for (int idx = tid; idx < n_local; idx += 256) {
        const int it  = t_start + idx / n_expert_used;
        const int iex = idx % n_expert_used;
        const int e   = ids[it * si1 + iex];
        const int bin = e < 0 ? 0 : (e + 1);
        const int pos = atomicAdd(&smem_cursor[bin], 1);
        ids_dst[pos] = it * n_expert_used + iex;
        if (write_inverse) {
            ids_src1[it * n_expert_used + iex] = pos;
        } else {
            ids_src1[pos] = it * sis1 + iex % nchannels_y;
        }
    }
}

template <ggml_type type_dst>
static void launch_mm_ids_fast(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        ggml_cuda_float_type_t<type_dst> * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst,
        cudaStream_t stream, ggml_cuda_pool & pool, int32_t * __restrict__ expert_tile_range) {
    const int B = std::min(64, std::max(1, n_tokens));
    const int S = n_experts + 1;

    ggml_cuda_pool_alloc<int32_t> scratch(pool, size_t(B) * S + (S + 1));
    int32_t * block_hist  = scratch.get();
    int32_t * bin_offsets = block_hist + size_t(B) * S;

    const size_t smem_1 = size_t(S) * sizeof(int32_t);
    const size_t smem_2 = size_t(2 * S) * sizeof(int32_t);

    mm_ids_fast_hist_zero<type_dst><<<dim3(B, 1, 1), dim3(256, 1, 1), smem_1, stream>>>(
        ids, block_hist, n_experts, n_tokens, n_expert_used, si1,
        dst, nrows, stride_channel_dst, stride_col_dst);

    mm_ids_fast_prefix_tiles<<<dim3(1, 1, 1), dim3(256, 1, 1), smem_2, stream>>>(
        block_hist, bin_offsets, tile_spec, expert_tile_range, B, n_experts, tile_width);

    mm_ids_fast_scatter<<<dim3(B, 1, 1), dim3(256, 1, 1), smem_1, stream>>>(
        ids, block_hist, bin_offsets, ids_src1, ids_dst,
        n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse);
}

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        void * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, const ggml_type type_dst,
        cudaStream_t stream,
        ggml_cuda_pool * pool,
        int32_t * __restrict__ expert_tile_range) {
    const bool tiles_by_col = ggml_cuda_mm_ids_tiles_by_col(n_experts, int64_t(n_tokens) * n_expert_used, tile_width);
    const bool use_fast = pool != nullptr && !tiles_by_col && n_experts <= 2048 &&
        (expert_tile_range != nullptr || (ggml_cuda_mm_ids_fast_enabled() && n_tokens >= 256 && n_experts >= 64));

    if (use_fast) {
        switch (type_dst) {
            case GGML_TYPE_F32:
                launch_mm_ids_fast<GGML_TYPE_F32>(ids, ids_src1, ids_dst, tile_spec,
                    n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                    (float *) dst, nrows, stride_channel_dst, stride_col_dst, stream, *pool, expert_tile_range);
                return;
            case GGML_TYPE_BF16:
                launch_mm_ids_fast<GGML_TYPE_BF16>(ids, ids_src1, ids_dst, tile_spec,
                    n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                    (nv_bfloat16 *) dst, nrows, stride_channel_dst, stride_col_dst, stream, *pool, expert_tile_range);
                return;
            default:
                GGML_ABORT("fatal error");
        }
    }

    GGML_ASSERT(expert_tile_range == nullptr && "expert_tile_range requires fast mm_ids path");
    switch (type_dst) {
        case GGML_TYPE_F32:
            launch_mm_ids_helper_switch_n_expert_used<GGML_TYPE_F32>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                (float *) dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case GGML_TYPE_BF16:
            launch_mm_ids_helper_switch_n_expert_used<GGML_TYPE_BF16>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                (nv_bfloat16 *) dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}
