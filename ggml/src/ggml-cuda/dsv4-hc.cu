#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "unary.cuh"
#include <cstdint>
#include <cstring>


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// affine: weights = w_scale_out*sigmoid(weights*w_scale_in + w_base) + w_bias_out, the fused MUL -> ADD -> SIGMOID -> SCALE chain
template <bool gated, bool affine, typename T>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else if constexpr (affine) {
            const float v = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]) * w_scale_in[0] + w_base[ih];
            wv = w_scale_out / (1.0f + expf(-v)) + w_bias_out;
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(scale * sum);
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    const ggml_tensor * x = dst->src[0];

    // when fused, read the raw weights from before the MUL -> ADD -> SIGMOID -> SCALE chain
    const bool          affine  = weights_scale != nullptr;
    const ggml_tensor * add     = affine ? weights_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * mul     = affine ? add->src[0] : nullptr;
    const ggml_tensor * weights = affine ? mul->src[0] : dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    GGML_ASSERT(!(gated && affine));

    auto kernel = gated ? dsv4_hc_pre<true, false, T> : (affine ? dsv4_hc_pre<false, true, T> : dsv4_hc_pre<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale,
            affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
            affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    // the fused weights chain is F32 only
    GGML_ASSERT(weights_scale == nullptr || dst->type == GGML_TYPE_F32);
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, weights_scale);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst, nullptr);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <int block_size, int vpt, bool do_convert>
static __global__ void __launch_bounds__(block_size, 1) hc3_read_rms_norm_f32_kernel(
        const float * __restrict__ weights,
        const float * __restrict__ streams,
        const float * __restrict__ norm_w,
        float * __restrict__ dst,
        block_q8_1 * __restrict__ q8_dst,
        const int ncols,
        const int64_t q8_stride_row,
        const float eps) {
    ggml_cuda_pdl_lc();

    const int row    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int ncols4 = ncols / 4;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    const float w0 = weights[0];
    const float w1 = weights[1];
    const float w2 = weights[2];

    const float4 * streams4 = (const float4 *) streams + (int64_t) row * ncols4 * 3;
    const float4 * norm4    = (const float4 *) norm_w;
    float4 *       dst4     = (float4 *) dst + (int64_t) row * ncols4;

    float4 xs[vpt];
    float  tmp = 0.0f;

#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int i = tid + k * block_size;
        if (i < ncols4) {
            const float4 v0 = streams4[3 * i + 0];
            const float4 v1 = streams4[3 * i + 1];
            const float4 v2 = streams4[3 * i + 2];
            float4 x;
            x.x = w0 * v0.x + w1 * v0.y + w2 * v0.z;
            x.y = w0 * v0.w + w1 * v1.x + w2 * v1.y;
            x.z = w0 * v1.z + w1 * v1.w + w2 * v2.x;
            x.w = w0 * v2.y + w1 * v2.z + w2 * v2.w;
            xs[k] = x;
            tmp += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
        }
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int i = tid + k * block_size;
        if (i < ncols4) {
            const float4 m = norm4[i];
            const float4 r = make_float4(
                scale * xs[k].x * m.x,
                scale * xs[k].y * m.y,
                scale * xs[k].z * m.z,
                scale * xs[k].w * m.w);
            dst4[i] = r;
            if constexpr (do_convert) {
                xs[k] = r;
            }
        }
    }

    if constexpr (do_convert) {
        block_q8_1 * q8c = q8_dst + (int64_t) row * q8_stride_row;

#pragma unroll
        for (int k = 0; k < vpt; ++k) {
            const int  i     = tid + k * block_size;
            const bool valid = i < ncols4;

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (valid) {
                v = xs[k];
            }

            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = warp_reduce_max<8>(amax);

            const float  d  = amax / 127.0f;
            const int8_t q0 = amax == 0.0f ? 0 : roundf(v.x / d);
            const int8_t q1 = amax == 0.0f ? 0 : roundf(v.y / d);
            const int8_t q2 = amax == 0.0f ? 0 : roundf(v.z / d);
            const int8_t q3 = amax == 0.0f ? 0 : roundf(v.w / d);

            const int sum = warp_reduce_sum<8>((int) q0 + q1 + q2 + q3);

            if (valid) {
                block_q8_1 * b = q8c + i / 8;
                char4 qv;
                qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
                ((char4 *) b->qs)[i % 8] = qv;
                if (i % 8 == 0) {
                    b->ds = make_half2(d, d * sum);
                }
            }
        }

        for (int ib = ncols / QK8_1 + tid; ib < GGML_PAD(ncols, MATRIX_ROW_PADDING) / QK8_1; ib += block_size) {
            block_q8_1 * b = q8c + ib;
#pragma unroll
            for (int j = 0; j < QK8_1 / 4; ++j) {
                ((int *) b->qs)[j] = 0;
            }
            b->ds = make_half2(0.0f, 0.0f);
        }
    }
}

template <bool do_convert>
static void hc3_read_rms_norm_f32_launch(
        const float * weights, const float * streams, const float * norm_w,
        float * dst, block_q8_1 * q8_dst,
        const int ncols, const int nrows, const int64_t q8_stride_row, const float eps,
        cudaStream_t stream) {
    const int  n4 = ncols / 4;
    const dim3 grid_dims(nrows, 1, 1);

#define HC3_READ_LAUNCH(BLOCK_SIZE, VPT)                                                                  \
    do {                                                                                                  \
        const dim3 block_dims(BLOCK_SIZE, 1, 1);                                                          \
        const ggml_cuda_kernel_launch_params lp{ grid_dims, block_dims, 32 * sizeof(float), stream };     \
        ggml_cuda_kernel_launch(hc3_read_rms_norm_f32_kernel<BLOCK_SIZE, VPT, do_convert>, lp,            \
            weights, streams, norm_w, dst, q8_dst, ncols, q8_stride_row, eps);                            \
    } while (0)

    if (n4 <= 256) {
        HC3_READ_LAUNCH(256, 1);
    } else if (n4 <= 512) {
        HC3_READ_LAUNCH(256, 2);
    } else if (n4 <= 768) {
        HC3_READ_LAUNCH(256, 3);
    } else if (n4 <= 1024) {
        HC3_READ_LAUNCH(256, 4);
    } else {
        HC3_READ_LAUNCH(1024, 4);
    }
#undef HC3_READ_LAUNCH
}

void ggml_cuda_op_hc3_read_rms_norm_f32(ggml_backend_cuda_context & ctx,
        const ggml_tensor * weights, const ggml_tensor * streams,
        const ggml_tensor * rms_node, const ggml_tensor * norm_w, ggml_tensor * dst) {
    float eps = 0.0f;
    memcpy(&eps, rms_node->op_params, sizeof(float));

    const int ncols = (int) dst->ne[0];
    const int nrows = (int) dst->ne[1];
    GGML_ASSERT(ncols % 4 == 0 && ncols > 0 && ncols <= 4 * 4096);
    GGML_ASSERT(eps >= 0.0f);

    cudaStream_t stream = ctx.stream();

    ggml_tensor * scratch = ggml_cuda_convert_scratch(dst);
    if (scratch != nullptr && ctx.curr_stream_no == 0 && ncols % QK8_1 == 0) {
        const int64_t stride_row = GGML_PAD(ncols, MATRIX_ROW_PADDING) / QK8_1;
        if ((int64_t) nrows * stride_row * (int64_t) sizeof(block_q8_1) <= (int64_t) ggml_nbytes(scratch)) {
            hc3_read_rms_norm_f32_launch<true>(
                (const float *) weights->data, (const float *) streams->data, (const float *) norm_w->data,
                (float *) dst->data, (block_q8_1 *) scratch->data,
                ncols, nrows, stride_row, eps, stream);
            ctx.convert_scratch_set(scratch, nrows, GGML_TYPE_Q8_1);
            return;
        }
    }

    hc3_read_rms_norm_f32_launch<false>(
        (const float *) weights->data, (const float *) streams->data, (const float *) norm_w->data,
        (float *) dst->data, nullptr,
        ncols, nrows, 0, eps, stream);
}

static __global__ void hc3_write_f32_vec4_kernel(
        const float * GGML_CUDA_RESTRICT mix,
        const float * streams,
        const float * GGML_CUDA_RESTRICT w,
        const float * GGML_CUDA_RESTRICT u,
        float * dst,
        const int64_t n_vec4) {
    ggml_cuda_pdl_lc();

    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec4) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float m0 = mix[0], m1 = mix[1], m2 = mix[2];
    const float m3 = mix[3], m4 = mix[4], m5 = mix[5];
    const float m6 = mix[6], m7 = mix[7], m8 = mix[8];
    const float w0 = w[0],   w1 = w[1],   w2 = w[2];

    const float4 u4 = ((const float4 *) u)[idx];
    const float4 * s4 = (const float4 *) streams + 3 * idx;
    const float4 v0 = s4[0];
    const float4 v1 = s4[1];
    const float4 v2 = s4[2];

    const float e0_s0 = m0 * v0.x + m1 * v0.y + m2 * v0.z + w0 * u4.x;
    const float e0_s1 = m3 * v0.x + m4 * v0.y + m5 * v0.z + w1 * u4.x;
    const float e0_s2 = m6 * v0.x + m7 * v0.y + m8 * v0.z + w2 * u4.x;

    const float e1_s0 = m0 * v0.w + m1 * v1.x + m2 * v1.y + w0 * u4.y;
    const float e1_s1 = m3 * v0.w + m4 * v1.x + m5 * v1.y + w1 * u4.y;
    const float e1_s2 = m6 * v0.w + m7 * v1.x + m8 * v1.y + w2 * u4.y;

    const float e2_s0 = m0 * v1.z + m1 * v1.w + m2 * v2.x + w0 * u4.z;
    const float e2_s1 = m3 * v1.z + m4 * v1.w + m5 * v2.x + w1 * u4.z;
    const float e2_s2 = m6 * v1.z + m7 * v1.w + m8 * v2.x + w2 * u4.z;

    const float e3_s0 = m0 * v2.y + m1 * v2.z + m2 * v2.w + w0 * u4.w;
    const float e3_s1 = m3 * v2.y + m4 * v2.z + m5 * v2.w + w1 * u4.w;
    const float e3_s2 = m6 * v2.y + m7 * v2.z + m8 * v2.w + w2 * u4.w;

    float4 * d4 = (float4 *) dst + 3 * idx;
    d4[0] = make_float4(e0_s0, e0_s1, e0_s2, e1_s0);
    d4[1] = make_float4(e1_s1, e1_s2, e2_s0, e2_s1);
    d4[2] = make_float4(e2_s2, e3_s0, e3_s1, e3_s2);
}

static __global__ void hc3_write_f32_scalar_kernel(
        const float * GGML_CUDA_RESTRICT mix,
        const float * streams,
        const float * GGML_CUDA_RESTRICT w,
        const float * GGML_CUDA_RESTRICT u,
        float * dst,
        const int64_t n) {
    ggml_cuda_pdl_lc();

    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float s0 = streams[3 * idx + 0];
    const float s1 = streams[3 * idx + 1];
    const float s2 = streams[3 * idx + 2];
    const float uv = u[idx];

    dst[3 * idx + 0] = mix[0] * s0 + mix[1] * s1 + mix[2] * s2 + w[0] * uv;
    dst[3 * idx + 1] = mix[3] * s0 + mix[4] * s1 + mix[5] * s2 + w[1] * uv;
    dst[3 * idx + 2] = mix[6] * s0 + mix[7] * s1 + mix[8] * s2 + w[2] * uv;
}

void ggml_cuda_op_hc3_write_f32(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mix, const ggml_tensor * streams,
        const ggml_tensor * w, const ggml_tensor * u, ggml_tensor * dst) {
    const int64_t n = streams->ne[1];
    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);

    const bool aligned = (n % 4 == 0) &&
        ((uintptr_t) streams->data % 16 == 0) &&
        ((uintptr_t) u->data       % 16 == 0) &&
        ((uintptr_t) dst->data     % 16 == 0);

    if (aligned) {
        const int64_t n_vec4 = n / 4;
        const dim3 grid_dims((n_vec4 + block_size - 1) / block_size, 1, 1);
        const ggml_cuda_kernel_launch_params lp{ grid_dims, block_dims, 0, ctx.stream() };
        ggml_cuda_kernel_launch(hc3_write_f32_vec4_kernel, lp,
            (const float *) mix->data, (const float *) streams->data,
            (const float *) w->data, (const float *) u->data,
            (float *) dst->data, n_vec4);
    } else {
        const dim3 grid_dims((n + block_size - 1) / block_size, 1, 1);
        const ggml_cuda_kernel_launch_params lp{ grid_dims, block_dims, 0, ctx.stream() };
        ggml_cuda_kernel_launch(hc3_write_f32_scalar_kernel, lp,
            (const float *) mix->data, (const float *) streams->data,
            (const float *) w->data, (const float *) u->data,
            (float *) dst->data, n);
    }
}

static __global__ void gdn_gate_f32_kernel(
        const float * alpha,
        const float * GGML_CUDA_RESTRICT dt_b,
        const float * GGML_CUDA_RESTRICT ssm_a,
        float * dst,
        const int64_t H,
        const int64_t total,
        const float min_val,
        const float max_val) {
    ggml_cuda_pdl_lc();

    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t h = idx % H;
    const float v   = alpha[idx] + dt_b[h];
    const float sp  = (v > 20.0f) ? v : log1pf(expf(v));
    const float m   = sp * ssm_a[h];
    dst[idx] = fminf(fmaxf(m, min_val), max_val);
}

void ggml_cuda_op_gdn_gate_f32(ggml_backend_cuda_context & ctx,
        const ggml_tensor * alpha, const ggml_tensor * dt_b,
        const ggml_tensor * ssm_a, const ggml_tensor * clamp_node, ggml_tensor * dst) {
    const int64_t H     = alpha->ne[0];
    const int64_t total = ggml_nelements(alpha);
    if (total == 0) {
        return;
    }
    float min_val = 0.0f;
    float max_val = 0.0f;
    memcpy(&min_val, (const float *) clamp_node->op_params + 0, sizeof(float));
    memcpy(&max_val, (const float *) clamp_node->op_params + 1, sizeof(float));

    const int block_size = 256;
    const dim3 grid_dims((total + block_size - 1) / block_size, 1, 1);
    const dim3 block_dims(block_size, 1, 1);
    const ggml_cuda_kernel_launch_params lp{ grid_dims, block_dims, 0, ctx.stream() };
    ggml_cuda_kernel_launch(gdn_gate_f32_kernel, lp,
        (const float *) alpha->data, (const float *) dt_b->data,
        (const float *) ssm_a->data, (float *) dst->data,
        H, total, min_val, max_val);
}

template <int VPT>
static __global__ void gdn_out_norm_f32_kernel(
        const float * __restrict__ src_view,
        const float * __restrict__ gate,
        const float * __restrict__ norm_w,
        float * __restrict__ dst,
        const int64_t H,
        const int64_t n_tokens,
        const int64_t s1,
        const int64_t s2,
        const float eps) {
    constexpr int V = 32 * VPT;
    ggml_cuda_pdl_lc();

    const int64_t row = (int64_t) blockIdx.x * blockDim.y + threadIdx.y; // head + tok * H
    if (row >= H * n_tokens) {
        return;
    }
    const int64_t tok  = row / H;
    const int64_t head = row - tok * H;
    const int     lane = threadIdx.x;

    ggml_cuda_pdl_sync();

    const float * src_row  = src_view + tok * s2 + head * s1;
    const float * gate_row = gate     + (tok * H + head) * V;
    const float * w_row    = norm_w   + head * V;
    float       * dst_row  = dst      + (tok * H + head) * V;

    float y[VPT];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < VPT; ++j) {
        const int c = j * 32 + lane;
        const float v = src_row[c] * ggml_cuda_op_silu_single(gate_row[c]);
        y[j] = v;
        sum += v * v;
    }

    sum = warp_reduce_sum<32>(sum);
    const float inv_rms = rsqrtf(sum / float(V) + eps);

#pragma unroll
    for (int j = 0; j < VPT; ++j) {
        const int c = j * 32 + lane;
        dst_row[c] = (y[j] * inv_rms) * w_row[c];
    }
}

void ggml_cuda_op_gdn_out_norm_f32(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src_view, const ggml_tensor * gate,
        const ggml_tensor * rms_node, const ggml_tensor * norm_w, ggml_tensor * dst) {
    const int64_t V        = src_view->ne[0];
    const int64_t H        = src_view->ne[1];
    const int64_t n_tokens = src_view->ne[2];
    const int64_t nrows    = H * n_tokens;
    if (nrows == 0) {
        return;
    }
    const int64_t s1 = src_view->nb[1] / sizeof(float);
    const int64_t s2 = src_view->nb[2] / sizeof(float);
    float eps = 0.0f;
    memcpy(&eps, rms_node->op_params, sizeof(float));

    constexpr int warps_per_block = 4;
    const dim3 block_dims(32, warps_per_block, 1);
    const dim3 grid_dims((nrows + warps_per_block - 1) / warps_per_block, 1, 1);
    const ggml_cuda_kernel_launch_params lp{ grid_dims, block_dims, 0, ctx.stream() };

    if (V == 64) {
        ggml_cuda_kernel_launch(gdn_out_norm_f32_kernel<2>, lp,
            (const float *) src_view->data, (const float *) gate->data,
            (const float *) norm_w->data, (float *) dst->data,
            H, n_tokens, s1, s2, eps);
    } else if (V == 128) {
        ggml_cuda_kernel_launch(gdn_out_norm_f32_kernel<4>, lp,
            (const float *) src_view->data, (const float *) gate->data,
            (const float *) norm_w->data, (float *) dst->data,
            H, n_tokens, s1, s2, eps);
    } else {
        GGML_ABORT("gdn_out_norm_f32: unsupported V=%lld", (long long) V);
    }
}
