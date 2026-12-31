#include "common-context.cuh"
#include "common-launch.cuh"
#include "softcap.cuh"

static __global__ void softcap_f32(const float * x, float * dst, const float scale, const float softcap, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    dst[i] = tanhf(scale * x[i]) * softcap;
}

static void softcap_f32_cuda(const float * x, float * dst, const float scale, const float softcap, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(softcap_f32, launch_params, x, dst, scale, softcap, k);
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE
void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src) {
    const ggml_tensor * src0 = src->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale;
    float softcap;
    memcpy(&scale,   (float *) src->op_params + 0, sizeof(float));
    memcpy(&softcap, (float *) dst->op_params + 0, sizeof(float));

    softcap_f32_cuda(src0_d, dst_d, scale, softcap, ggml_nelements(src0), stream);
}

static __device__ __forceinline__ float softcap_relu_sqr_val(const float xi, const float scale, const float softcap, const bool pos_scales) {
    if (pos_scales) {
        if (!(xi > 0.0f)) {
            return 0.0f;
        }
        const float y = tanhf(scale * xi) * softcap;
        return y * y;
    }
    const float y = fmaxf(tanhf(scale * xi) * softcap, 0.0f);
    return y * y;
}

static __global__ void softcap_relu_sqr_f32(const float * x, float * dst, const float scale, const float softcap, const bool pos_scales, const int64_t k) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    dst[i] = softcap_relu_sqr_val(x[i], scale, softcap, pos_scales);
}

static __global__ void softcap_relu_sqr_f32_vec4(const float4 * x, float4 * dst, const float scale, const float softcap, const bool pos_scales, const int64_t k4) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= k4) {
        return;
    }

    ggml_cuda_pdl_sync();
    const float4 v = x[i];
    float4 o;
    o.x = softcap_relu_sqr_val(v.x, scale, softcap, pos_scales);
    o.y = softcap_relu_sqr_val(v.y, scale, softcap, pos_scales);
    o.z = softcap_relu_sqr_val(v.z, scale, softcap, pos_scales);
    o.w = softcap_relu_sqr_val(v.w, scale, softcap, pos_scales);
    dst[i] = o;
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE + GGML_UNARY_OP_RELU + GGML_OP_SQR
void ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_in, ggml_tensor * scale_out) {
    const ggml_tensor * src0 = scale_in->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    float scale;
    float softcap;
    memcpy(&scale,   (const float *) scale_in->op_params  + 0, sizeof(float));
    memcpy(&softcap, (const float *) scale_out->op_params + 0, sizeof(float));

    const int64_t k = ggml_nelements(src0);
    if (k == 0) {
        return;
    }

    const bool pos_scales = scale > 0.0f && softcap > 0.0f;
    if ((k % 4) == 0 && (reinterpret_cast<uintptr_t>(src0_d) % 16) == 0 && (reinterpret_cast<uintptr_t>(dst_d) % 16) == 0) {
        const int64_t k4 = k / 4;
        const int64_t num_blocks = (k4 + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3) num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
        ggml_cuda_kernel_launch(softcap_relu_sqr_f32_vec4, launch_params, (const float4 *) src0_d, (float4 *) dst_d, scale, softcap, pos_scales, k4);
    } else {
        const int64_t num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3) num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
        ggml_cuda_kernel_launch(softcap_relu_sqr_f32, launch_params, src0_d, dst_d, scale, softcap, pos_scales, k);
    }
}
