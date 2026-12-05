#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

/**
 * On-the-fly CUDA GGUF block dequantization kernels.
 * Supports GGML types: Q4_0(2), Q4_1(3), Q5_0(6), Q5_1(7), Q8_0(8),
 * Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14).
 *
 * out_dtype: 0 = FP32, 1 = FP16, 2 = BF16.
 * Returns true if dispatched on CUDA, false if ggml_type is unsupported.
 */
bool quirky_gguf_dequant_cuda(
    const uint8_t* src,
    void* dst,
    int64_t numel,
    int ggml_type,
    int out_dtype,
    cudaStream_t stream
);
