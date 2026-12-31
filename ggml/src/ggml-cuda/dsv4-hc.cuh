#include "common-context.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// weights_scale: the SCALE node of a fused MUL -> ADD -> SIGMOID -> SCALE chain feeding src[1]
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale = nullptr);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);

// NemoChonk 3-stream hyper-connection fused ops (100% FP32 exact)
// Fused MUL_MAT(weights[3], streams[3, ncols*nrows]) -> RESHAPE -> RMS_NORM -> MUL(norm_w[ncols])
// Also writes attached Q8_1 convert scratch when eligible (matching norm.cu).
void ggml_cuda_op_hc3_read_rms_norm_f32(ggml_backend_cuda_context & ctx,
        const ggml_tensor * weights, const ggml_tensor * streams,
        const ggml_tensor * rms_node, const ggml_tensor * norm_w, ggml_tensor * dst);

// Fused ADD(MUL_MAT(mix[3,3], streams[3, N]), MUL_MAT(w[1,3], u[1, N]))
void ggml_cuda_op_hc3_write_f32(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mix, const ggml_tensor * streams,
        const ggml_tensor * w, const ggml_tensor * u, ggml_tensor * dst);

// NemoChonk GDN fused decay gate (100% FP32 exact):
// Fused ADD(alpha[H, N], dt_b[H]) -> SOFTPLUS -> MUL(ssm_a[H]) -> CLAMP(min_val, max_val)
void ggml_cuda_op_gdn_gate_f32(ggml_backend_cuda_context & ctx,
        const ggml_tensor * alpha, const ggml_tensor * dt_b,
        const ggml_tensor * ssm_a, const ggml_tensor * clamp_node, ggml_tensor * dst);

// NemoChonk GDN fused strided output + SiLU gate + per-head RMSNorm + norm scale (100% FP32 exact):
// Fused CONT(strided_view[V, H, T]) * SILU(gate[V*H, T]) -> RMS_NORM(V, eps) * norm_w[V*H]
void ggml_cuda_op_gdn_out_norm_f32(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src_view, const ggml_tensor * gate,
        const ggml_tensor * rms_node, const ggml_tensor * norm_w, ggml_tensor * dst);
