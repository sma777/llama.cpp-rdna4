// Direct Q8_0 WMMA FlashAttention (RDNA 4 DKQ=DV=128, ncols1=8, ncols2=2)

#include "../fattn-mma-f16.cuh"

DECL_FATTN_MMA_F16_CASE(128, 128, 8, 2, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
