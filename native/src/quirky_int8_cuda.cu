#include "quirky_int8_cuda.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float loadAsFloat(const void* ptr, int64_t idx, int dtype) {
    if (dtype == 2) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    } else if (dtype == 1) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    } else {
        return reinterpret_cast<const float*>(ptr)[idx];
    }
}

__device__ __forceinline__ void storeFromFloat(void* ptr, int64_t idx, float v, int dtype) {
    if (dtype == 2) {
        reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16(v);
    } else if (dtype == 1) {
        reinterpret_cast<__half*>(ptr)[idx] = __float2half(v);
    } else {
        reinterpret_cast<float*>(ptr)[idx] = v;
    }
}

__device__ __forceinline__ int8_t quantizeClamped(float v) {
    float r = rintf(v);
    r = fminf(fmaxf(r, -128.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(r));
}

template <int InputAct>
__device__ __forceinline__ float applyInputAct(float v) {
    if constexpr (InputAct == 1) {
        // Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        return 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
    } else if constexpr (InputAct == 2) {
        // SiLU: x / (1 + exp(-x))
        return v / (1.0f + __expf(-v));
    } else {
        return v;
    }
}

__device__ __forceinline__ float evalSitu(float h, float g) {
    float gg = (4.0f * tanhf(g * 0.25f)) * (1.0f / (1.0f + __expf(-g)));
    float hh = 25.0f * tanhf(h * 0.04f);
    return gg * hh;
}

__device__ __forceinline__ float4 load4AsFloat(const void* ptr, int64_t idx4, int dtype) {
    if (dtype == 2) {
        const uint2 raw = reinterpret_cast<const uint2*>(ptr)[idx4];
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        return make_float4(__bfloat162float(lo.x), __bfloat162float(lo.y), __bfloat162float(hi.x), __bfloat162float(hi.y));
    } else if (dtype == 1) {
        const uint2 raw = reinterpret_cast<const uint2*>(ptr)[idx4];
        const __half2 lo = *reinterpret_cast<const __half2*>(&raw.x);
        const __half2 hi = *reinterpret_cast<const __half2*>(&raw.y);
        return make_float4(__half2float(lo.x), __half2float(lo.y), __half2float(hi.x), __half2float(hi.y));
    } else {
        return reinterpret_cast<const float4*>(ptr)[idx4];
    }
}

__device__ __forceinline__ void store4FromFloat(void* ptr, int64_t idx4, float v0, float v1, float v2, float v3, int dtype) {
    if (dtype == 2) {
        __nv_bfloat162 lo = __floats2bfloat162_rn(v0, v1);
        __nv_bfloat162 hi = __floats2bfloat162_rn(v2, v3);
        uint2 packed;
        packed.x = *reinterpret_cast<const unsigned int*>(&lo);
        packed.y = *reinterpret_cast<const unsigned int*>(&hi);
        reinterpret_cast<uint2*>(ptr)[idx4] = packed;
    } else if (dtype == 1) {
        __half2 lo = __floats2half2_rn(v0, v1);
        __half2 hi = __floats2half2_rn(v2, v3);
        uint2 packed;
        packed.x = *reinterpret_cast<const unsigned int*>(&lo);
        packed.y = *reinterpret_cast<const unsigned int*>(&hi);
        reinterpret_cast<uint2*>(ptr)[idx4] = packed;
    } else {
        reinterpret_cast<float4*>(ptr)[idx4] = make_float4(v0, v1, v2, v3);
    }
}

__device__ __forceinline__ float blockSumReduce(float val, float* warpSums) {
    unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(mask, val, offset);
    }
    int lane = threadIdx.x & 31;
    int warpId = threadIdx.x >> 5;
    if (lane == 0) {
        warpSums[warpId] = val;
    }
    __syncthreads();
    int numWarps = blockDim.x >> 5;
    if (warpId == 0) {
        float wv = (lane < numWarps) ? warpSums[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            wv += __shfl_xor_sync(mask, wv, offset);
        }
        if (lane == 0) {
            warpSums[0] = wv;
        }
    }
    __syncthreads();
    float result = warpSums[0];
    __syncthreads();
    return result;
}

// 4-point Regular Hadamard H_4 butterfly across 4 warp lanes separated by `stride` (1 or 4)
__device__ __forceinline__ float h4WarpButterfly(float r, int stride) {
    float p1 = __shfl_xor_sync(0xffffffffu, r, stride);
    float p2 = __shfl_xor_sync(0xffffffffu, r, stride * 2);
    float p3 = __shfl_xor_sync(0xffffffffu, r, stride * 3);
    return r + p1 + p2 - p3;
}

__device__ __forceinline__ float blockMaxReduce(float val, float* warpMaxes) {
    unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, offset));
    }
    int lane = threadIdx.x & 31;
    int warpId = threadIdx.x >> 5;
    if (lane == 0) {
        warpMaxes[warpId] = val;
    }
    __syncthreads();
    int numWarps = blockDim.x >> 5;
    if (warpId == 0) {
        float wv = (lane < numWarps) ? warpMaxes[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            wv = fmaxf(wv, __shfl_xor_sync(mask, wv, offset));
        }
        if (lane == 0) {
            warpMaxes[0] = wv;
        }
    }
    __syncthreads();
    float result = warpMaxes[0];
    __syncthreads();
    return result;
}

// One block of 256 threads (= 4 sub-groups of 64 threads) per row m.
// Dynamic shared memory holds K floats for the rotated row + 8 floats for block max reduction.
template <int InputAct>
__global__ void convrot256QuantInt8Kernel(
    const void* __restrict__ x,
    int8_t* __restrict__ xQ,
    float* __restrict__ xScale,
    int64_t M,
    int64_t K,
    int xDtype
) {
    extern __shared__ float smem[];
    float* rowBuf = smem; // K floats
    __shared__ float warpMaxes[8];

    const int64_t row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;       // 0..255
    const int subGroup = tid >> 6;     // 0..3 (which of the 4 parallel 256-elem groups)
    const int localTid = tid & 63;     // 0..63 (each handles 4 contiguous elements)
    const int numGroups = static_cast<int>(K >> 8); // K / 256
    const int64_t rowOffset = row * K;

    float localMax = 0.0f;

    // Process 4 groups of 256 (= 1024 elements) per iteration
    for (int gBase = 0; gBase < numGroups; gBase += 4) {
        const int g = gBase + subGroup;
        const bool active = (g < numGroups);

        int64_t groupColBase = static_cast<int64_t>(g) << 8;
        int localPos = localTid << 2; // 0, 4, 8, ..., 252

        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active) {
            int64_t baseIdx = rowOffset + groupColBase + localPos;
            if (xDtype == 2) {
                const uint2 raw = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const __nv_bfloat16*>(x) + baseIdx
                );
                const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
                const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
                v0 = __bfloat162float(lo.x);
                v1 = __bfloat162float(lo.y);
                v2 = __bfloat162float(hi.x);
                v3 = __bfloat162float(hi.y);
            } else if (xDtype == 1) {
                const uint2 raw = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const __half*>(x) + baseIdx
                );
                const __half2 lo = *reinterpret_cast<const __half2*>(&raw.x);
                const __half2 hi = *reinterpret_cast<const __half2*>(&raw.y);
                v0 = __half2float(lo.x);
                v1 = __half2float(lo.y);
                v2 = __half2float(hi.x);
                v3 = __half2float(hi.y);
            } else {
                const float4 f4 = *reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(x) + baseIdx
                );
                v0 = f4.x; v1 = f4.y; v2 = f4.z; v3 = f4.w;
            }

            if constexpr (InputAct != 0) {
                v0 = applyInputAct<InputAct>(v0);
                v1 = applyInputAct<InputAct>(v1);
                v2 = applyInputAct<InputAct>(v2);
                v3 = applyInputAct<InputAct>(v3);
            }

            // Stage 1 (stride 1): in-register H_4 butterfly
            {
                float s = v0 + v1 + v2 + v3;
                float t0 = s - 2.0f * v3;
                float t1 = s - 2.0f * v2;
                float t2 = s - 2.0f * v1;
                float t3 = s - 2.0f * v0;
                v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            }
        }

        // Stage 2 (stride 4) & Stage 3 (stride 16): pure warp shuffles (all 32 threads participate)
        v0 = h4WarpButterfly(v0, 1);
        v1 = h4WarpButterfly(v1, 1);
        v2 = h4WarpButterfly(v2, 1);
        v3 = h4WarpButterfly(v3, 1);

        v0 = h4WarpButterfly(v0, 4);
        v1 = h4WarpButterfly(v1, 4);
        v2 = h4WarpButterfly(v2, 4);
        v3 = h4WarpButterfly(v3, 4);

        // Write intermediate to shared memory for Stage 4 (stride 64 across 2 warps)
        if (active) {
            float* gBuf = rowBuf + groupColBase;
            gBuf[localPos + 0] = v0;
            gBuf[localPos + 1] = v1;
            gBuf[localPos + 2] = v2;
            gBuf[localPos + 3] = v3;
        }
        __syncthreads();

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        if (active) {
            const float* gBuf = rowBuf + groupColBase;
            const int p0 = localPos + 0;
            const int p1 = localPos + 1;
            const int p2 = localPos + 2;
            const int p3 = localPos + 3;

            o0 = (gBuf[p0] + gBuf[p0 ^ 64] + gBuf[p0 ^ 128] - gBuf[p0 ^ 192]) * 0.0625f;
            o1 = (gBuf[p1] + gBuf[p1 ^ 64] + gBuf[p1 ^ 128] - gBuf[p1 ^ 192]) * 0.0625f;
            o2 = (gBuf[p2] + gBuf[p2 ^ 64] + gBuf[p2 ^ 128] - gBuf[p2 ^ 192]) * 0.0625f;
            o3 = (gBuf[p3] + gBuf[p3 ^ 64] + gBuf[p3 ^ 128] - gBuf[p3 ^ 192]) * 0.0625f;

            localMax = fmaxf(localMax, fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));
        }
        __syncthreads();

        if (active) {
            float* gBuf = rowBuf + groupColBase;
            gBuf[localPos + 0] = o0;
            gBuf[localPos + 1] = o1;
            gBuf[localPos + 2] = o2;
            gBuf[localPos + 3] = o3;
        }
    }

    // Block-wide absmax reduction -> per-row scale
    float rowAbsMax = blockMaxReduce(localMax, warpMaxes);
    float scale = fmaxf(rowAbsMax / 127.0f, 1e-30f);
    float invScale = 1.0f / scale;
    if (tid == 0) {
        xScale[row] = scale;
    }

    // Quantize directly from shared memory and write vectorized char4 to xQ
    int8_t* outRow = xQ + rowOffset;
    const int k4 = static_cast<int>(K >> 2);
    for (int i = tid; i < k4; i += blockDim.x) {
        const float4 f4 = reinterpret_cast<const float4*>(rowBuf)[i];
        char4 q4;
        q4.x = quantizeClamped(f4.x * invScale);
        q4.y = quantizeClamped(f4.y * invScale);
        q4.z = quantizeClamped(f4.z * invScale);
        q4.w = quantizeClamped(f4.w * invScale);
        reinterpret_cast<char4*>(outRow)[i] = q4;
    }
}

// Fused SiTU([hidden(K) | gate(K)]) + ConvRot256 Regular Hadamard + per-row dynamic INT8 quantization!
// Eliminates all 9 SiTU kernels + [M, K] BF16 round-trip in MOSS-Image's ffn_up_gate -> ffn_down!
__global__ void convrot256QuantInt8SituKernel(
    const void* __restrict__ x,
    int8_t* __restrict__ xQ,
    float* __restrict__ xScale,
    int64_t M,
    int64_t K,
    int xDtype
) {
    extern __shared__ float smem[];
    float* rowBuf = smem; // K floats
    __shared__ float warpMaxes[8];

    const int64_t row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int subGroup = tid >> 6;
    const int localTid = tid & 63;
    const int numGroups = static_cast<int>(K >> 8);
    const int64_t k4 = K >> 2;
    const int64_t inRowBase4 = row * (k4 << 1); // width = 2*K -> 2*k4 float4s
    const int64_t outRowOffset = row * K;

    float localMax = 0.0f;

    for (int gBase = 0; gBase < numGroups; gBase += 4) {
        const int g = gBase + subGroup;
        const bool active = (g < numGroups);

        int64_t groupColBase = static_cast<int64_t>(g) << 8;
        int localPos = localTid << 2;

        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active) {
            int64_t col4 = (groupColBase + localPos) >> 2;
            float4 h4 = load4AsFloat(x, inRowBase4 + col4, xDtype);
            float4 g4 = load4AsFloat(x, inRowBase4 + k4 + col4, xDtype);
            v0 = evalSitu(h4.x, g4.x);
            v1 = evalSitu(h4.y, g4.y);
            v2 = evalSitu(h4.z, g4.z);
            v3 = evalSitu(h4.w, g4.w);

            // Stage 1 (stride 1): in-register H_4 butterfly
            {
                float s = v0 + v1 + v2 + v3;
                float t0 = s - 2.0f * v3;
                float t1 = s - 2.0f * v2;
                float t2 = s - 2.0f * v1;
                float t3 = s - 2.0f * v0;
                v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            }
        }

        // Stage 2 (stride 4) & Stage 3 (stride 16): pure warp shuffles
        v0 = h4WarpButterfly(v0, 1);
        v1 = h4WarpButterfly(v1, 1);
        v2 = h4WarpButterfly(v2, 1);
        v3 = h4WarpButterfly(v3, 1);

        v0 = h4WarpButterfly(v0, 4);
        v1 = h4WarpButterfly(v1, 4);
        v2 = h4WarpButterfly(v2, 4);
        v3 = h4WarpButterfly(v3, 4);

        if (active) {
            float* gBuf = rowBuf + groupColBase;
            gBuf[localPos + 0] = v0;
            gBuf[localPos + 1] = v1;
            gBuf[localPos + 2] = v2;
            gBuf[localPos + 3] = v3;
        }
        __syncthreads();

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        if (active) {
            const float* gBuf = rowBuf + groupColBase;
            const int p0 = localPos + 0;
            const int p1 = localPos + 1;
            const int p2 = localPos + 2;
            const int p3 = localPos + 3;

            o0 = (gBuf[p0] + gBuf[p0 ^ 64] + gBuf[p0 ^ 128] - gBuf[p0 ^ 192]) * 0.0625f;
            o1 = (gBuf[p1] + gBuf[p1 ^ 64] + gBuf[p1 ^ 128] - gBuf[p1 ^ 192]) * 0.0625f;
            o2 = (gBuf[p2] + gBuf[p2 ^ 64] + gBuf[p2 ^ 128] - gBuf[p2 ^ 192]) * 0.0625f;
            o3 = (gBuf[p3] + gBuf[p3 ^ 64] + gBuf[p3 ^ 128] - gBuf[p3 ^ 192]) * 0.0625f;

            localMax = fmaxf(localMax, fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));
        }
        __syncthreads();

        if (active) {
            float* gBuf = rowBuf + groupColBase;
            gBuf[localPos + 0] = o0;
            gBuf[localPos + 1] = o1;
            gBuf[localPos + 2] = o2;
            gBuf[localPos + 3] = o3;
        }
    }

    float rowAbsMax = blockMaxReduce(localMax, warpMaxes);
    float scale = fmaxf(rowAbsMax / 127.0f, 1e-30f);
    float invScale = 1.0f / scale;
    if (tid == 0) {
        xScale[row] = scale;
    }

    int8_t* outRow = xQ + outRowOffset;
    const int k4Int = static_cast<int>(k4);
    for (int i = tid; i < k4Int; i += blockDim.x) {
        const float4 f4 = reinterpret_cast<const float4*>(rowBuf)[i];
        char4 q4;
        q4.x = quantizeClamped(f4.x * invScale);
        q4.y = quantizeClamped(f4.y * invScale);
        q4.z = quantizeClamped(f4.z * invScale);
        q4.w = quantizeClamped(f4.w * invScale);
        reinterpret_cast<char4*>(outRow)[i] = q4;
    }
}

__global__ void quantInt8RowwiseSituKernel(
    const void* __restrict__ x,
    int8_t* __restrict__ xQ,
    float* __restrict__ xScale,
    int64_t M,
    int64_t K,
    int xDtype
) {
    __shared__ float warpMaxes[8];
    const int64_t row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int64_t inRowOffset = row * (K << 1);
    float localMax = 0.0f;

    for (int64_t c = tid; c < K; c += blockDim.x) {
        float v = evalSitu(loadAsFloat(x, inRowOffset + c, xDtype), loadAsFloat(x, inRowOffset + K + c, xDtype));
        localMax = fmaxf(localMax, fabsf(v));
    }

    float rowAbsMax = blockMaxReduce(localMax, warpMaxes);
    float scale = fmaxf(rowAbsMax / 127.0f, 1e-30f);
    float invScale = 1.0f / scale;
    if (tid == 0) {
        xScale[row] = scale;
    }

    int8_t* outRow = xQ + row * K;
    for (int64_t c = tid; c < K; c += blockDim.x) {
        float v = evalSitu(loadAsFloat(x, inRowOffset + c, xDtype), loadAsFloat(x, inRowOffset + K + c, xDtype));
        outRow[c] = quantizeClamped(v * invScale);
    }
}

// Standalone single-kernel SiTU supporting strided rows (e.g. upGate.chunk(2, dim=-1))
__global__ void situKernel(
    const void* __restrict__ hidden,
    int64_t hiddenRowStride,
    const void* __restrict__ gate,
    int64_t gateRowStride,
    void* __restrict__ out,
    int64_t M,
    int64_t K,
    int dtype
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    if ((K & 3) == 0 && (hiddenRowStride & 3) == 0 && (gateRowStride & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(hidden) & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(gate) & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(out) & 7) == 0)) {
        const int64_t k4 = K >> 2;
        const int64_t hStride4 = hiddenRowStride >> 2;
        const int64_t gStride4 = gateRowStride >> 2;
        const int64_t total4 = M * k4;
        for (int64_t i = idx; i < total4; i += stride) {
            const int64_t m = i / k4;
            const int64_t c4 = i - m * k4;
            float4 h4 = load4AsFloat(hidden, m * hStride4 + c4, dtype);
            float4 g4 = load4AsFloat(gate, m * gStride4 + c4, dtype);
            store4FromFloat(
                out, i,
                evalSitu(h4.x, g4.x),
                evalSitu(h4.y, g4.y),
                evalSitu(h4.z, g4.z),
                evalSitu(h4.w, g4.w),
                dtype
            );
        }
        return;
    }
    const int64_t total = M * K;
    for (int64_t i = idx; i < total; i += stride) {
        const int64_t m = i / K;
        const int64_t c = i - m * K;
        float h = loadAsFloat(hidden, m * hiddenRowStride + c, dtype);
        float g = loadAsFloat(gate, m * gateRowStride + c, dtype);
        storeFromFloat(out, i, evalSitu(h, g), dtype);
    }
}

// Fused per-row dynamic INT8 quantization (without ConvRot), with optional fused activation.
template <int InputAct>
__global__ void quantInt8RowwiseKernel(
    const void* __restrict__ x,
    int8_t* __restrict__ xQ,
    float* __restrict__ xScale,
    int64_t M,
    int64_t K,
    int xDtype
) {
    __shared__ float warpMaxes[8];
    const int64_t row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int64_t rowOffset = row * K;
    float localMax = 0.0f;

    for (int64_t c = tid; c < K; c += blockDim.x) {
        float v = applyInputAct<InputAct>(loadAsFloat(x, rowOffset + c, xDtype));
        localMax = fmaxf(localMax, fabsf(v));
    }

    float rowAbsMax = blockMaxReduce(localMax, warpMaxes);
    float scale = fmaxf(rowAbsMax / 127.0f, 1e-30f);
    float invScale = 1.0f / scale;
    if (tid == 0) {
        xScale[row] = scale;
    }

    int8_t* outRow = xQ + rowOffset;
    for (int64_t c = tid; c < K; c += blockDim.x) {
        float v = applyInputAct<InputAct>(loadAsFloat(x, rowOffset + c, xDtype));
        outRow[c] = quantizeClamped(v * invScale);
    }
}

// Fast __dp4a INT8 GEMV for small M (1..8): 1 warp computes 1 output channel n across all m in [0..M)
__global__ void int8GemvKernel(
    const int8_t* __restrict__ xQ,
    const int8_t* __restrict__ qW,
    const float* __restrict__ xScale,
    const void* __restrict__ wScale,
    int64_t wScaleNumel,
    int wScaleDtype,
    const void* __restrict__ bias,
    int biasDtype,
    void* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t K,
    int outDtype
) {
    const int warpInBlock = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warpsPerBlock = blockDim.x >> 5;
    const int64_t n = static_cast<int64_t>(blockIdx.x) * warpsPerBlock + warpInBlock;
    if (n >= N) return;

    const int8_t* wRow = qW + n * K;
    const float ws = loadAsFloat(wScale, (wScaleNumel > 1) ? n : 0, wScaleDtype);
    const float bVal = (bias != nullptr) ? loadAsFloat(bias, n, biasDtype) : 0.0f;

    const int64_t k4 = K >> 2;
    const int64_t k16 = K >> 4;
    const bool aligned16 = ((K & 15) == 0) &&
                           ((reinterpret_cast<uintptr_t>(wRow) & 15) == 0) &&
                           ((reinterpret_cast<uintptr_t>(xQ) & 15) == 0);

    for (int64_t m = 0; m < M; ++m) {
        const int8_t* xRow = xQ + m * K;
        int32_t acc = 0;
        if (aligned16 && ((reinterpret_cast<uintptr_t>(xRow) & 15) == 0)) {
            const int4* xVec = reinterpret_cast<const int4*>(xRow);
            const int4* wVec = reinterpret_cast<const int4*>(wRow);
            for (int64_t i = lane; i < k16; i += 32) {
                int4 xv = xVec[i];
                int4 wv = wVec[i];
                acc = __dp4a(xv.x, wv.x, acc);
                acc = __dp4a(xv.y, wv.y, acc);
                acc = __dp4a(xv.z, wv.z, acc);
                acc = __dp4a(xv.w, wv.w, acc);
            }
        } else if ((K & 3) == 0) {
            const int32_t* xVec = reinterpret_cast<const int32_t*>(xRow);
            const int32_t* wVec = reinterpret_cast<const int32_t*>(wRow);
            for (int64_t i = lane; i < k4; i += 32) {
                acc = __dp4a(xVec[i], wVec[i], acc);
            }
        } else {
            for (int64_t k = lane; k < K; k += 32) {
                acc += static_cast<int32_t>(xRow[k]) * static_cast<int32_t>(wRow[k]);
            }
        }

        // Warp sum reduction
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, offset);
        }

        if (lane == 0) {
            float val = static_cast<float>(acc) * xScale[m] * ws + bVal;
            storeFromFloat(out, m * N + n, val, outDtype);
        }
    }
}

// Fused vectorized INT32 GEMM epilogue: out[m, n] = cast(acc[m, n] * xScale[m] * wScale[n] + bias[n])
__global__ void int32EpilogueKernel(
    const int32_t* __restrict__ acc,
    int64_t accRowStride,
    const float* __restrict__ xScale,
    const void* __restrict__ wScale,
    int64_t wScaleNumel,
    int wScaleDtype,
    const void* __restrict__ bias,
    int biasDtype,
    void* __restrict__ out,
    int64_t M,
    int64_t N,
    int outDtype
) {
    const int64_t total = M * N;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    // Fast 4-wide vectorized path when N and accRowStride are multiples of 4
    if ((N & 3) == 0 && (accRowStride & 3) == 0) {
        const int64_t n4 = N >> 2;
        const int64_t total4 = M * n4;
        for (int64_t i = idx; i < total4; i += stride) {
            const int64_t m = i / n4;
            const int64_t c4 = (i % n4) << 2;
            const float xs = xScale[m];
            const int4 a4 = *reinterpret_cast<const int4*>(acc + m * accRowStride + c4);

            float ws0 = loadAsFloat(wScale, (wScaleNumel > 1) ? (c4 + 0) : 0, wScaleDtype);
            float ws1 = loadAsFloat(wScale, (wScaleNumel > 1) ? (c4 + 1) : 0, wScaleDtype);
            float ws2 = loadAsFloat(wScale, (wScaleNumel > 1) ? (c4 + 2) : 0, wScaleDtype);
            float ws3 = loadAsFloat(wScale, (wScaleNumel > 1) ? (c4 + 3) : 0, wScaleDtype);

            float v0 = static_cast<float>(a4.x) * xs * ws0;
            float v1 = static_cast<float>(a4.y) * xs * ws1;
            float v2 = static_cast<float>(a4.z) * xs * ws2;
            float v3 = static_cast<float>(a4.w) * xs * ws3;

            if (bias != nullptr) {
                v0 += loadAsFloat(bias, c4 + 0, biasDtype);
                v1 += loadAsFloat(bias, c4 + 1, biasDtype);
                v2 += loadAsFloat(bias, c4 + 2, biasDtype);
                v3 += loadAsFloat(bias, c4 + 3, biasDtype);
            }

            const int64_t outBase = m * N + c4;
            if (outDtype == 2) {
                __nv_bfloat162 lo = __floats2bfloat162_rn(v0, v1);
                __nv_bfloat162 hi = __floats2bfloat162_rn(v2, v3);
                uint2 packed;
                packed.x = *reinterpret_cast<const unsigned int*>(&lo);
                packed.y = *reinterpret_cast<const unsigned int*>(&hi);
                *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + outBase) = packed;
            } else if (outDtype == 1) {
                __half2 lo = __floats2half2_rn(v0, v1);
                __half2 hi = __floats2half2_rn(v2, v3);
                uint2 packed;
                packed.x = *reinterpret_cast<const unsigned int*>(&lo);
                packed.y = *reinterpret_cast<const unsigned int*>(&hi);
                *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(out) + outBase) = packed;
            } else {
                *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + outBase) = make_float4(v0, v1, v2, v3);
            }
        }
        return;
    }

    for (int64_t i = idx; i < total; i += stride) {
        const int64_t m = i / N;
        const int64_t n = i % N;
        const float xs = xScale[m];
        const float ws = loadAsFloat(wScale, (wScaleNumel > 1) ? n : 0, wScaleDtype);
        float v = static_cast<float>(acc[m * accRowStride + n]) * xs * ws;
        if (bias != nullptr) {
            v += loadAsFloat(bias, n, biasDtype);
        }
        storeFromFloat(out, i, v, outDtype);
    }
}

// Fused RMSNorm (optional) + Split-Half RoPE for Q and optionally K (grid.y = 1 or 2).
// One warp (32 lanes) handles one head vector [D], supporting any even D <= 256 in pure registers
// AND zero-copy strided reads directly from packed [B, L, 3*H*D] QKV projections!
__global__ void rmsRopeSplitHalfKernel(
    const void* __restrict__ q,
    int64_t qBatchStride,
    int64_t qTokenStride,
    const void* __restrict__ k,
    int64_t kBatchStride,
    int64_t kTokenStride,
    const void* __restrict__ qWeight,
    const void* __restrict__ kWeight,
    const float* __restrict__ ropeEmb,
    void* __restrict__ outQ,
    void* __restrict__ outK,
    int64_t B,
    int64_t L,
    int64_t H,
    int64_t D,
    int64_t ropeB,
    int xDtype,
    int wDtype,
    float eps
) {
    const int warpInBlock = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warpsPerBlock = blockDim.x >> 5;
    const int64_t headIdx = static_cast<int64_t>(blockIdx.x) * warpsPerBlock + warpInBlock;
    const int64_t totalHeads = B * L * H;
    if (headIdx >= totalHeads) return;

    const bool isK = (blockIdx.y == 1);
    const void* srcBase = isK ? k : q;
    const int64_t srcBatchStride = isK ? kBatchStride : qBatchStride;
    const int64_t srcTokenStride = isK ? kTokenStride : qTokenStride;
    void* dstBase = isK ? outK : outQ;
    const void* wPtr = isK ? kWeight : qWeight;
    const bool hasNorm = (wPtr != nullptr);

    const int64_t bl = headIdx / H;
    const int64_t h = headIdx - bl * H;
    const int64_t b = bl / L;
    const int64_t l = bl - b * L;
    const int64_t srcElemOffset = b * srcBatchStride + l * srcTokenStride + h * D;
    const int64_t dstElemOffset = headIdx * D;
    const int64_t rb = (ropeB == 1) ? 0 : b;
    const int half = static_cast<int>(D >> 1);
    const float4* ropeRow = reinterpret_cast<const float4*>(ropeEmb) + (rb * L + l) * half;

    float a[4];
    float bVal[4];
    float sq = 0.0f;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = lane + (i << 5);
        if (p < half) {
            const float v0 = loadAsFloat(srcBase, srcElemOffset + p, xDtype);
            const float v1 = loadAsFloat(srcBase, srcElemOffset + p + half, xDtype);
            a[i] = v0;
            bVal[i] = v1;
            if (hasNorm) {
                sq += v0 * v0 + v1 * v1;
            }
        }
    }

    float invRms = 1.0f;
    if (hasNorm) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, offset);
        }
        invRms = rsqrtf(sq / static_cast<float>(D) + eps);
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = lane + (i << 5);
        if (p < half) {
            float x0 = a[i];
            float x1 = bVal[i];
            if (hasNorm) {
                x0 *= invRms * loadAsFloat(wPtr, p, wDtype);
                x1 *= invRms * loadAsFloat(wPtr, p + half, wDtype);
            }
            const float4 f = ropeRow[p];
            const float o0 = x0 * f.x + x1 * f.y;
            const float o1 = x0 * f.z + x1 * f.w;
            storeFromFloat(dstBase, dstElemOffset + p, o0, xDtype);
            storeFromFloat(dstBase, dstElemOffset + p + half, o1, xDtype);
        }
    }
}

// Fast register-cached fused LayerNorm(x, eps) * (1 + scale) + shift for D <= 4096 && D % 4 == 0.
// Single HBM read of x + single HBM write of out, 100% vectorized 4-wide loads/stores!
__global__ void adalnFastKernel(
    const void* __restrict__ x,
    const void* __restrict__ scale,
    const void* __restrict__ shift,
    void* __restrict__ out,
    int64_t S,
    int64_t D,
    int xDtype,
    int modDtype,
    float eps
) {
    __shared__ float warpSums[8];
    const int64_t row = blockIdx.x;
    const int64_t bt = row / S;
    const int tid = threadIdx.x;
    const int d4 = static_cast<int>(D >> 2);
    const int64_t rowBase4 = row * d4;
    const int64_t modBase4 = bt * d4;

    float4 cache[4];
    int count = 0;
    float sum = 0.0f;

    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int c4 = tid + iter * 256;
        if (c4 < d4) {
            float4 v = load4AsFloat(x, rowBase4 + c4, xDtype);
            cache[iter] = v;
            sum += (v.x + v.y) + (v.z + v.w);
            count = iter + 1;
        }
    }

    const float mean = blockSumReduce(sum, warpSums) / static_cast<float>(D);

    float varSum = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        if (iter < count) {
            float d0 = cache[iter].x - mean;
            float d1 = cache[iter].y - mean;
            float d2 = cache[iter].z - mean;
            float d3 = cache[iter].w - mean;
            cache[iter] = make_float4(d0, d1, d2, d3);
            varSum += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
    }

    const float invStd = rsqrtf(blockSumReduce(varSum, warpSums) / static_cast<float>(D) + eps);

    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        if (iter < count) {
            const int c4 = tid + iter * 256;
            const float4 sc = load4AsFloat(scale, modBase4 + c4, modDtype);
            const float4 sh = load4AsFloat(shift, modBase4 + c4, modDtype);
            const float4 d = cache[iter];
            const float o0 = d.x * invStd * (1.0f + sc.x) + sh.x;
            const float o1 = d.y * invStd * (1.0f + sc.y) + sh.y;
            const float o2 = d.z * invStd * (1.0f + sc.z) + sh.z;
            const float o3 = d.w * invStd * (1.0f + sc.w) + sh.w;
            store4FromFloat(out, rowBase4 + c4, o0, o1, o2, o3, xDtype);
        }
    }
}

// Generic fused AdaLN kernel for any D (including D > 4096 or non-multiple of 4)
__global__ void adalnGenericKernel(
    const void* __restrict__ x,
    const void* __restrict__ scale,
    const void* __restrict__ shift,
    void* __restrict__ out,
    int64_t S,
    int64_t D,
    int xDtype,
    int modDtype,
    float eps
) {
    __shared__ float warpSums[8];
    const int64_t row = blockIdx.x;
    const int64_t bt = row / S;
    const int tid = threadIdx.x;
    const int64_t rowOff = row * D;
    const int64_t modOff = bt * D;

    float sum = 0.0f;
    for (int64_t c = tid; c < D; c += blockDim.x) {
        sum += loadAsFloat(x, rowOff + c, xDtype);
    }
    const float mean = blockSumReduce(sum, warpSums) / static_cast<float>(D);

    float varSum = 0.0f;
    for (int64_t c = tid; c < D; c += blockDim.x) {
        float diff = loadAsFloat(x, rowOff + c, xDtype) - mean;
        varSum += diff * diff;
    }
    const float invStd = rsqrtf(blockSumReduce(varSum, warpSums) / static_cast<float>(D) + eps);

    for (int64_t c = tid; c < D; c += blockDim.x) {
        float diff = loadAsFloat(x, rowOff + c, xDtype) - mean;
        float sc = loadAsFloat(scale, modOff + c, modDtype);
        float sh = loadAsFloat(shift, modOff + c, modDtype);
        storeFromFloat(out, rowOff + c, diff * invStd * (1.0f + sc) + sh, xDtype);
    }
}

// Fast register-cached fused RMSNorm(x, weight, eps) * (1 + scale) + shift for D <= 4096 && D % 4 == 0.
// Single HBM read of x + single HBM write of out (100% vectorized, ideal for MOSS-Image D=3072!).
__global__ void rmsAdalnFastKernel(
    const void* __restrict__ x,
    const void* __restrict__ weight,
    const void* __restrict__ scale,
    const void* __restrict__ shift,
    void* __restrict__ out,
    int64_t S,
    int64_t D,
    int xDtype,
    int wDtype,
    int modDtype,
    float eps
) {
    __shared__ float warpSums[8];
    const int64_t row = blockIdx.x;
    const int64_t bt = row / S;
    const int tid = threadIdx.x;
    const int d4 = static_cast<int>(D >> 2);
    const int64_t rowBase4 = row * d4;
    const int64_t modBase4 = bt * d4;

    float4 cache[4];
    int count = 0;
    float sqSum = 0.0f;

    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int c4 = tid + iter * 256;
        if (c4 < d4) {
            float4 v = load4AsFloat(x, rowBase4 + c4, xDtype);
            cache[iter] = v;
            sqSum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            count = iter + 1;
        }
    }

    const float invRms = rsqrtf(blockSumReduce(sqSum, warpSums) / static_cast<float>(D) + eps);
    const bool hasW = (weight != nullptr);

    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        if (iter < count) {
            const int c4 = tid + iter * 256;
            const float4 sc = load4AsFloat(scale, modBase4 + c4, modDtype);
            const float4 sh = load4AsFloat(shift, modBase4 + c4, modDtype);
            const float4 w = hasW ? load4AsFloat(weight, c4, wDtype) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 v = cache[iter];
            const float o0 = v.x * invRms * w.x * (1.0f + sc.x) + sh.x;
            const float o1 = v.y * invRms * w.y * (1.0f + sc.y) + sh.y;
            const float o2 = v.z * invRms * w.z * (1.0f + sc.z) + sh.z;
            const float o3 = v.w * invRms * w.w * (1.0f + sc.w) + sh.w;
            store4FromFloat(out, rowBase4 + c4, o0, o1, o2, o3, xDtype);
        }
    }
}

__global__ void rmsAdalnGenericKernel(
    const void* __restrict__ x,
    const void* __restrict__ weight,
    const void* __restrict__ scale,
    const void* __restrict__ shift,
    void* __restrict__ out,
    int64_t S,
    int64_t D,
    int xDtype,
    int wDtype,
    int modDtype,
    float eps
) {
    __shared__ float warpSums[8];
    const int64_t row = blockIdx.x;
    const int64_t bt = row / S;
    const int tid = threadIdx.x;
    const int64_t rowOff = row * D;
    const int64_t modOff = bt * D;

    float sqSum = 0.0f;
    for (int64_t c = tid; c < D; c += blockDim.x) {
        float v = loadAsFloat(x, rowOff + c, xDtype);
        sqSum += v * v;
    }
    const float invRms = rsqrtf(blockSumReduce(sqSum, warpSums) / static_cast<float>(D) + eps);
    const bool hasW = (weight != nullptr);

    for (int64_t c = tid; c < D; c += blockDim.x) {
        float v = loadAsFloat(x, rowOff + c, xDtype);
        float w = hasW ? loadAsFloat(weight, c, wDtype) : 1.0f;
        float sc = loadAsFloat(scale, modOff + c, modDtype);
        float sh = loadAsFloat(shift, modOff + c, modDtype);
        storeFromFloat(out, rowOff + c, v * invRms * w * (1.0f + sc) + sh, xDtype);
    }
}

} // namespace

extern "C" {

void quirky_convrot256_quant_int8_act(
    const void* x,
    int8_t* xQ,
    float* xScale,
    int64_t M,
    int64_t K,
    int xDtype,
    int inputAct,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return;
    size_t smemBytes = static_cast<size_t>(K) * sizeof(float);
    auto launch = [&](auto kernel) {
        if (smemBytes > 40 * 1024) {
            cudaFuncSetAttribute(
                kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smemBytes)
            );
        }
        kernel<<<static_cast<unsigned int>(M), 256, smemBytes, stream>>>(
            x, xQ, xScale, M, K, xDtype
        );
    };
    if (inputAct == 1) {
        launch(convrot256QuantInt8Kernel<1>);
    } else if (inputAct == 2) {
        launch(convrot256QuantInt8Kernel<2>);
    } else {
        launch(convrot256QuantInt8Kernel<0>);
    }
}

void quirky_convrot256_quant_int8(
    const void* x,
    int8_t* xQ,
    float* xScale,
    int64_t M,
    int64_t K,
    int xDtype,
    cudaStream_t stream
) {
    quirky_convrot256_quant_int8_act(x, xQ, xScale, M, K, xDtype, 0, stream);
}

void quirky_convrot256_quant_int8_situ(
    const void* x,
    int8_t* xQ,
    float* xScale,
    int64_t M,
    int64_t K,
    int xDtype,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return;
    size_t smemBytes = static_cast<size_t>(K) * sizeof(float);
    if (smemBytes > 40 * 1024) {
        cudaFuncSetAttribute(
            convrot256QuantInt8SituKernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smemBytes)
        );
    }
    convrot256QuantInt8SituKernel<<<static_cast<unsigned int>(M), 256, smemBytes, stream>>>(
        x, xQ, xScale, M, K, xDtype
    );
}

void quirky_quant_int8_rowwise_situ(
    const void* x,
    int8_t* xQ,
    float* xScale,
    int64_t M,
    int64_t K,
    int xDtype,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return;
    quantInt8RowwiseSituKernel<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        x, xQ, xScale, M, K, xDtype
    );
}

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
) {
    if (M <= 0 || K <= 0) return;
    const bool vec4 = ((K & 3) == 0) && ((hiddenRowStride & 3) == 0) && ((gateRowStride & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(hidden) & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(gate) & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(out) & 7) == 0);
    const int64_t workItems = vec4 ? (M * (K >> 2)) : (M * K);
    constexpr int kThreads = 256;
    unsigned int blocks = static_cast<unsigned int>(std::min<int64_t>(65535, (workItems + kThreads - 1) / kThreads));
    situKernel<<<blocks, kThreads, 0, stream>>>(
        hidden, hiddenRowStride, gate, gateRowStride, out, M, K, dtype
    );
}

void quirky_quant_int8_rowwise_act(
    const void* x,
    int8_t* xQ,
    float* xScale,
    int64_t M,
    int64_t K,
    int xDtype,
    int inputAct,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return;
    if (inputAct == 1) {
        quantInt8RowwiseKernel<1><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
            x, xQ, xScale, M, K, xDtype
        );
    } else if (inputAct == 2) {
        quantInt8RowwiseKernel<2><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
            x, xQ, xScale, M, K, xDtype
        );
    } else {
        quantInt8RowwiseKernel<0><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
            x, xQ, xScale, M, K, xDtype
        );
    }
}

void quirky_quant_int8_rowwise(
    const void* x,
    int8_t* xQ,
    float* xScale,
    int64_t M,
    int64_t K,
    int xDtype,
    cudaStream_t stream
) {
    quirky_quant_int8_rowwise_act(x, xQ, xScale, M, K, xDtype, 0, stream);
}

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
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    constexpr int kWarpsPerBlock = 8;
    constexpr int kThreads = kWarpsPerBlock * 32;
    unsigned int blocks = static_cast<unsigned int>((N + kWarpsPerBlock - 1) / kWarpsPerBlock);
    int8GemvKernel<<<blocks, kThreads, 0, stream>>>(
        xQ, qW, xScale, wScale, wScaleNumel, wScaleDtype, bias, biasDtype, out, M, N, K, outDtype
    );
}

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
) {
    if (M <= 0 || N <= 0) return;
    int64_t workItems = ((N & 3) == 0 && (accRowStride & 3) == 0) ? (M * (N >> 2)) : (M * N);
    constexpr int kThreads = 256;
    unsigned int blocks = static_cast<unsigned int>(
        std::min<int64_t>(65535, (workItems + kThreads - 1) / kThreads)
    );
    int32EpilogueKernel<<<blocks, kThreads, 0, stream>>>(
        acc, accRowStride, xScale, wScale, wScaleNumel, wScaleDtype, bias, biasDtype, out, M, N, outDtype
    );
}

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
) {
    const int64_t totalHeads = B * L * H;
    if (totalHeads <= 0 || D <= 0) return;
    constexpr int kWarpsPerBlock = 8;
    constexpr int kThreads = kWarpsPerBlock * 32;
    unsigned int blocksX = static_cast<unsigned int>((totalHeads + kWarpsPerBlock - 1) / kWarpsPerBlock);
    unsigned int blocksY = (k != nullptr && outK != nullptr) ? 2u : 1u;
    dim3 grid(blocksX, blocksY, 1);
    rmsRopeSplitHalfKernel<<<grid, kThreads, 0, stream>>>(
        q, qBatchStride, qTokenStride,
        k, kBatchStride, kTokenStride,
        qWeight, kWeight, ropeEmb, outQ, outK,
        B, L, H, D, ropeB, xDtype, wDtype, eps
    );
}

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
) {
    const int64_t totalRows = BT * S;
    if (totalRows <= 0 || D <= 0) return;
    const bool aligned = ((D & 3) == 0) && (D <= 4096) &&
        ((reinterpret_cast<uintptr_t>(x) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(scale) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(shift) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(out) & 15) == 0);
    if (aligned) {
        adalnFastKernel<<<static_cast<unsigned int>(totalRows), 256, 0, stream>>>(
            x, scale, shift, out, S, D, xDtype, modDtype, eps
        );
    } else {
        adalnGenericKernel<<<static_cast<unsigned int>(totalRows), 256, 0, stream>>>(
            x, scale, shift, out, S, D, xDtype, modDtype, eps
        );
    }
}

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
) {
    const int64_t totalRows = BT * S;
    if (totalRows <= 0 || D <= 0) return;
    const bool aligned = ((D & 3) == 0) && (D <= 4096) &&
        ((reinterpret_cast<uintptr_t>(x) & 15) == 0) &&
        (weight == nullptr || ((reinterpret_cast<uintptr_t>(weight) & 15) == 0)) &&
        ((reinterpret_cast<uintptr_t>(scale) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(shift) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(out) & 15) == 0);
    if (aligned) {
        rmsAdalnFastKernel<<<static_cast<unsigned int>(totalRows), 256, 0, stream>>>(
            x, weight, scale, shift, out, S, D, xDtype, wDtype, modDtype, eps
        );
    } else {
        rmsAdalnGenericKernel<<<static_cast<unsigned int>(totalRows), 256, 0, stream>>>(
            x, weight, scale, shift, out, S, D, xDtype, wDtype, modDtype, eps
        );
    }
}

} // extern "C"
