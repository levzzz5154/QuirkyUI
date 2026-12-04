#pragma once

#include <cstdint>
#include <cuda_runtime.h>

// Dtype codes matching quirky_torch.cpp:
// 0 = FP32, 1 = FP16, 2 = BF16
extern "C" {

// Fused online ConvRot Regular Hadamard (H_256) + per-row dynamic INT8 quantization.
// x: [M, K] contiguous (fp32/fp16/bf16), K % 256 == 0, K <= 24576
// xQ: [M, K] contiguous int8
// xScale: [M] contiguous fp32
// inputAct: 0 = none, 1 = exact GELU, 2 = SiLU
void quirky_convrot256_quant_int8_act(
    const void* x,
    int8_t* xQ,
    float* xScale,
    int64_t M,
    int64_t K,
    int xDtype,
    int inputAct,
    cudaStream_t stream
);

// Fused SiTU(hidden, gate) + ConvRot256 + per-row dynamic INT8 quantization!
// x: [M, 2*K] contiguous where row = [hidden(K), gate(K)], K % 256 == 0, K <= 24576
// xQ: [M, K] contiguous int8, xScale: [M] contiguous fp32
void quirky_convrot256_quant_int8_situ(
    const void* x,
    int8_t* xQ,
    float* xScale,
    int64_t M,
    int64_t K,
    int xDtype,
    cudaStream_t stream
);

// Fused SiTU(hidden, gate) + per-row INT8 quantization (without ConvRot)
void quirky_quant_int8_rowwise_situ(
    const void* x,
    int8_t* xQ,
    float* xScale,
    int64_t M,
    int64_t K,
    int xDtype,
    cudaStream_t stream
);

// Standalone single-kernel SiTU: out[m, c] = (4*tanh(gate/4)*sigmoid(gate)) * (25*tanh(hidden/25))
// Supports arbitrary row strides (e.g. chunk(2, dim=-1) slices with zero copy!).
void quirky_situ(
    const void* hidden,
    int64_t hiddenRowStride,
    const void* gate,
    int64_t gateRowStride,
    void* out,
    int64_t M,
    int64_t K,
    int dtype,
    cudaStream_t stream
);

void quirky_convrot256_quant_int8(
    const void* x,
    int8_t* xQ,
    float* xScale,
    int64_t M,
    int64_t K,
    int xDtype,
    cudaStream_t stream
);

// Fused per-row dynamic INT8 quantization (without ConvRot), with optional inputAct (0=none, 1=gelu, 2=silu).
void quirky_quant_int8_rowwise_act(
    const void* x,
    int8_t* xQ,
    float* xScale,
    int64_t M,
    int64_t K,
    int xDtype,
    int inputAct,
    cudaStream_t stream
);

void quirky_quant_int8_rowwise(
    const void* x,
    int8_t* xQ,
    float* xScale,
    int64_t M,
    int64_t K,
    int xDtype,
    cudaStream_t stream
);

// Fast __dp4a INT8 GEMV with fused scale + bias + cast epilogue for small M (1..8).
// xQ: [M, K] int8, qW: [N, K] int8 row-major, xScale: [M] fp32,
// wScale: [N] or [1] (wScaleDtype), bias: optional [N] (biasDtype), out: [M, N] (outDtype)
void quirky_int8_gemv(
    const int8_t* xQ,
    const int8_t* qW,
    const float* xScale,
    const void* wScale,
    int64_t wScaleNumel,
    int wScaleDtype,
    const void* bias,
    int biasDtype,
    void* out,
    int64_t M,
    int64_t N,
    int64_t K,
    int outDtype,
    cudaStream_t stream
);

// Fused vectorized INT32 GEMM epilogue: out[m, n] = cast(acc[m, n] * xScale[m] * wScale[n] + bias[n])
// acc: [M, accStride] int32 (supports sliced padded acc without copying!)
void quirky_int32_epilogue(
    const int32_t* acc,
    int64_t accRowStride,
    const float* xScale,
    const void* wScale,
    int64_t wScaleNumel,
    int wScaleDtype,
    const void* bias,
    int biasDtype,
    void* out,
    int64_t M,
    int64_t N,
    int outDtype,
    cudaStream_t stream
);

// Fused RMSNorm (optional) + Split-Half RoPE for Q (and optionally K in the same launch!).
// q, k: [B, L, H, D] with stride(3) == 1, stride(2) == D, and arbitrary (batchStride, tokenStride)
//       (supports zero-copy slices directly out of packed [B, L, 3*H*D] qkv buffers!).
// qWeight, kWeight: optional [D] (wDtype); nullptr skips RMSNorm for that tensor.
// ropeEmb: [ropeB, L, 1, D/2, 2, 2] contiguous fp32 (each pair = [cos, -sin, sin, cos]).
// outQ, outK: [B, L, H, D] contiguous (xDtype).
void quirky_rms_rope_split_half(
    const void* q,
    int64_t qBatchStride,
    int64_t qTokenStride,
    const void* k,
    int64_t kBatchStride,
    int64_t kTokenStride,
    const void* qWeight,
    const void* kWeight,
    const float* ropeEmb,
    void* outQ,
    void* outK,
    int64_t B,
    int64_t L,
    int64_t H,
    int64_t D,
    int64_t ropeB,
    int xDtype,
    int wDtype,
    float eps,
    cudaStream_t stream
);

// Fused LayerNorm(x, elementwise_affine=False, eps) * (1 + scale) + shift
// x, out: [BT, S, D] contiguous (xDtype)
// scale, shift: [BT, D] contiguous (modDtype)
void quirky_adaln(
    const void* x,
    const void* scale,
    const void* shift,
    void* out,
    int64_t BT,
    int64_t S,
    int64_t D,
    int xDtype,
    int modDtype,
    float eps,
    cudaStream_t stream
);

// Fused RMSNorm(x, weight, eps) * (1 + scale) + shift (used by MOSS-Image modulatedRmsNorm!)
// x, out: [BT, S, D] contiguous (xDtype)
// weight: optional [D] (wDtype); scale, shift: [BT, D] contiguous (modDtype)
void quirky_rms_adaln(
    const void* x,
    const void* weight,
    const void* scale,
    const void* shift,
    void* out,
    int64_t BT,
    int64_t S,
    int64_t D,
    int xDtype,
    int wDtype,
    int modDtype,
    float eps,
    cudaStream_t stream
);

} // extern "C"
