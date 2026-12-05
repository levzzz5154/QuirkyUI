#include "quirky_gguf_cuda.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float load_f16_le(const uint8_t* p) {
    uint16_t bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    __half h = *reinterpret_cast<const __half*>(&bits);
    return __half2float(h);
}

__device__ __forceinline__ void store_out(void* dst, int64_t idx, float v, int out_dtype) {
    if (out_dtype == 2) {
        reinterpret_cast<__nv_bfloat16*>(dst)[idx] = __float2bfloat16(v);
    } else if (out_dtype == 1) {
        reinterpret_cast<__half*>(dst)[idx] = __float2half(v);
    } else {
        reinterpret_cast<float*>(dst)[idx] = v;
    }
}

// Q4_0: block_size=32, 18 bytes = 2B f16 scale + 16B nibbles
__global__ void dequant_q4_0_kernel(const uint8_t* __restrict__ src, void* __restrict__ dst, int64_t nblocks, int out_dtype) {
    int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t* bp = src + b * 18;
    const float d = load_f16_le(bp);
    const int64_t out_base = b * 32;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        uint8_t byte = bp[2 + j];
        store_out(dst, out_base + j, (static_cast<int>(byte & 0x0F) - 8) * d, out_dtype);
        store_out(dst, out_base + j + 16, (static_cast<int>(byte >> 4) - 8) * d, out_dtype);
    }
}

// Q4_1: block_size=32, 20 bytes = 2B f16 d + 2B f16 m + 16B nibbles
__global__ void dequant_q4_1_kernel(const uint8_t* __restrict__ src, void* __restrict__ dst, int64_t nblocks, int out_dtype) {
    int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t* bp = src + b * 20;
    const float d = load_f16_le(bp);
    const float m = load_f16_le(bp + 2);
    const int64_t out_base = b * 32;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        uint8_t byte = bp[4 + j];
        store_out(dst, out_base + j, static_cast<float>(byte & 0x0F) * d + m, out_dtype);
        store_out(dst, out_base + j + 16, static_cast<float>(byte >> 4) * d + m, out_dtype);
    }
}

// Q5_0: block_size=32, 22 bytes = 2B f16 d + 4B qh + 16B qs
__global__ void dequant_q5_0_kernel(const uint8_t* __restrict__ src, void* __restrict__ dst, int64_t nblocks, int out_dtype) {
    int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t* bp = src + b * 22;
    const float d = load_f16_le(bp);
    uint32_t qh = static_cast<uint32_t>(bp[2]) | (static_cast<uint32_t>(bp[3]) << 8) |
                  (static_cast<uint32_t>(bp[4]) << 16) | (static_cast<uint32_t>(bp[5]) << 24);
    const int64_t out_base = b * 32;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        uint8_t byte = bp[6 + j];
        int xh0 = ((qh >> j) & 1u) << 4;
        int xh1 = ((qh >> (j + 16)) & 1u) << 4;
        store_out(dst, out_base + j, (static_cast<int>((byte & 0x0F) | xh0) - 16) * d, out_dtype);
        store_out(dst, out_base + j + 16, (static_cast<int>((byte >> 4) | xh1) - 16) * d, out_dtype);
    }
}

// Q5_1: block_size=32, 24 bytes = 2B f16 d + 2B f16 m + 4B qh + 16B qs
__global__ void dequant_q5_1_kernel(const uint8_t* __restrict__ src, void* __restrict__ dst, int64_t nblocks, int out_dtype) {
    int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t* bp = src + b * 24;
    const float d = load_f16_le(bp);
    const float m = load_f16_le(bp + 2);
    uint32_t qh = static_cast<uint32_t>(bp[4]) | (static_cast<uint32_t>(bp[5]) << 8) |
                  (static_cast<uint32_t>(bp[6]) << 16) | (static_cast<uint32_t>(bp[7]) << 24);
    const int64_t out_base = b * 32;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        uint8_t byte = bp[8 + j];
        int xh0 = ((qh >> j) & 1u) << 4;
        int xh1 = ((qh >> (j + 16)) & 1u) << 4;
        store_out(dst, out_base + j, static_cast<float>((byte & 0x0F) | xh0) * d + m, out_dtype);
        store_out(dst, out_base + j + 16, static_cast<float>((byte >> 4) | xh1) * d + m, out_dtype);
    }
}

// Q8_0: block_size=32, 34 bytes = 2B f16 d + 32B int8
__global__ void dequant_q8_0_kernel(const uint8_t* __restrict__ src, void* __restrict__ dst, int64_t nblocks, int out_dtype) {
    int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t* bp = src + b * 34;
    const float d = load_f16_le(bp);
    const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
    const int64_t out_base = b * 32;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        store_out(dst, out_base + j, static_cast<float>(qs[j]) * d, out_dtype);
    }
}

// Q2_K: block_size=256, 84 bytes = 16B scales + 64B qs + 2B f16 d + 2B f16 dmin
__global__ void dequant_q2_k_kernel(const uint8_t* __restrict__ src, void* __restrict__ dst, int64_t nblocks, int out_dtype) {
    int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t* bp = src + b * 84;
    const uint8_t* scales = bp;
    const uint8_t* qs = bp + 16;
    const float d = load_f16_le(bp + 80);
    const float dmin = load_f16_le(bp + 82);
    int64_t out_idx = b * 256;
    int is = 0;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        const uint8_t* q = qs + (n / 4);
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = scales[is++];
            float dl = d * static_cast<float>(sc & 0x0F);
            float ml = dmin * static_cast<float>(sc >> 4);
            for (int l = 0; l < 16; ++l) {
                store_out(dst, out_idx++, dl * static_cast<float>((q[l] >> shift) & 3) - ml, out_dtype);
            }
            sc = scales[is++];
            dl = d * static_cast<float>(sc & 0x0F);
            ml = dmin * static_cast<float>(sc >> 4);
            for (int l = 0; l < 16; ++l) {
                store_out(dst, out_idx++, dl * static_cast<float>((q[16 + l] >> shift) & 3) - ml, out_dtype);
            }
            shift += 2;
        }
    }
}

// Q3_K: block_size=256, 110 bytes = 32B hmask + 64B qs + 12B scales + 2B f16 d
__global__ void dequant_q3_k_kernel(const uint8_t* __restrict__ src, void* __restrict__ dst, int64_t nblocks, int out_dtype) {
    int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t* bp = src + b * 110;
    const uint8_t* hm = bp;
    const uint8_t* qs = bp + 32;
    const uint8_t* sc_raw = bp + 96;
    const float d_all = load_f16_le(bp + 108);

    uint32_t aux0 = static_cast<uint32_t>(sc_raw[0]) | (static_cast<uint32_t>(sc_raw[1]) << 8) |
                    (static_cast<uint32_t>(sc_raw[2]) << 16) | (static_cast<uint32_t>(sc_raw[3]) << 24);
    uint32_t aux1 = static_cast<uint32_t>(sc_raw[4]) | (static_cast<uint32_t>(sc_raw[5]) << 8) |
                    (static_cast<uint32_t>(sc_raw[6]) << 16) | (static_cast<uint32_t>(sc_raw[7]) << 24);
    uint32_t aux2 = static_cast<uint32_t>(sc_raw[8]) | (static_cast<uint32_t>(sc_raw[9]) << 8) |
                    (static_cast<uint32_t>(sc_raw[10]) << 16) | (static_cast<uint32_t>(sc_raw[11]) << 24);
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    uint32_t s0 = (aux0 & kmask2) | (((aux2 >> 0) & kmask1) << 4);
    uint32_t s1 = (aux1 & kmask2) | (((aux2 >> 2) & kmask1) << 4);
    uint32_t s2 = ((aux0 >> 4) & kmask2) | (((aux2 >> 4) & kmask1) << 4);
    uint32_t s3 = ((aux1 >> 4) & kmask2) | (((aux2 >> 6) & kmask1) << 4);
    int8_t scales[16];
    for (int i = 0; i < 4; ++i) {
        scales[i]      = static_cast<int8_t>((s0 >> (i * 8)) & 0xFF);
        scales[i + 4]  = static_cast<int8_t>((s1 >> (i * 8)) & 0xFF);
        scales[i + 8]  = static_cast<int8_t>((s2 >> (i * 8)) & 0xFF);
        scales[i + 12] = static_cast<int8_t>((s3 >> (i * 8)) & 0xFF);
    }

    int64_t out_idx = b * 256;
    int is = 0;
    uint8_t m = 1;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        const uint8_t* q = qs + (n / 4);
        for (int j = 0; j < 4; ++j) {
            float dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
            for (int l = 0; l < 16; ++l) {
                int qval = static_cast<int>((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
                store_out(dst, out_idx++, dl * static_cast<float>(qval), out_dtype);
            }
            dl = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
            for (int l = 0; l < 16; ++l) {
                int qval = static_cast<int>((q[16 + l] >> shift) & 3) - ((hm[16 + l] & m) ? 0 : 4);
                store_out(dst, out_idx++, dl * static_cast<float>(qval), out_dtype);
            }
            shift += 2;
            m <<= 1;
        }
    }
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Q4_K: block_size=256, 144 bytes = 2B f16 d + 2B f16 dmin + 12B scales + 128B qs
__global__ void dequant_q4_k_kernel(const uint8_t* __restrict__ src, void* __restrict__ dst, int64_t nblocks, int out_dtype) {
    int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t* bp = src + b * 144;
    const float d = load_f16_le(bp);
    const float dmin = load_f16_le(bp + 2);
    const uint8_t* scales = bp + 4;
    const uint8_t* qs = bp + 16;
    int64_t out_idx = b * 256;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, mn;
        get_scale_min_k4(is, scales, sc, mn);
        float d1 = d * static_cast<float>(sc);
        float m1 = dmin * static_cast<float>(mn);
        get_scale_min_k4(is + 1, scales, sc, mn);
        float d2 = d * static_cast<float>(sc);
        float m2 = dmin * static_cast<float>(mn);
        const uint8_t* q = qs + (j / 2);
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            store_out(dst, out_idx + l, d1 * static_cast<float>(q[l] & 0x0F) - m1, out_dtype);
            store_out(dst, out_idx + 32 + l, d2 * static_cast<float>(q[l] >> 4) - m2, out_dtype);
        }
        out_idx += 64;
        is += 2;
    }
}

// Q5_K: block_size=256, 176 bytes = 2B f16 d + 2B f16 dmin + 12B scales + 32B qh + 128B qs
__global__ void dequant_q5_k_kernel(const uint8_t* __restrict__ src, void* __restrict__ dst, int64_t nblocks, int out_dtype) {
    int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t* bp = src + b * 176;
    const float d = load_f16_le(bp);
    const float dmin = load_f16_le(bp + 2);
    const uint8_t* scales = bp + 4;
    const uint8_t* qh = bp + 16;
    const uint8_t* qs = bp + 48;
    int64_t out_idx = b * 256;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, mn;
        get_scale_min_k4(is, scales, sc, mn);
        float d1 = d * static_cast<float>(sc);
        float m1 = dmin * static_cast<float>(mn);
        get_scale_min_k4(is + 1, scales, sc, mn);
        float d2 = d * static_cast<float>(sc);
        float m2 = dmin * static_cast<float>(mn);
        const uint8_t* q = qs + (j / 2);
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            int q1 = (q[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
            int q2 = (q[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
            store_out(dst, out_idx + l, d1 * static_cast<float>(q1) - m1, out_dtype);
            store_out(dst, out_idx + 32 + l, d2 * static_cast<float>(q2) - m2, out_dtype);
        }
        out_idx += 64;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

// Q6_K: block_size=256, 210 bytes = 128B ql + 64B qh + 16B scales + 2B f16 d
__global__ void dequant_q6_k_kernel(const uint8_t* __restrict__ src, void* __restrict__ dst, int64_t nblocks, int out_dtype) {
    int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t* bp = src + b * 210;
    const uint8_t* ql = bp;
    const uint8_t* qh = bp + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192);
    const float d = load_f16_le(bp + 208);
    int64_t out_base = b * 256;
    for (int n = 0; n < 256; n += 128) {
        const uint8_t* qlp = ql + (n / 2);
        const uint8_t* qhp = qh + (n / 4);
        const int8_t* scp = sc + (n / 16);
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            int q1 = static_cast<int>((qlp[l] & 0x0F) | (((qhp[l] >> 0) & 3) << 4)) - 32;
            int q2 = static_cast<int>((qlp[l + 32] & 0x0F) | (((qhp[l] >> 2) & 3) << 4)) - 32;
            int q3 = static_cast<int>((qlp[l] >> 4) | (((qhp[l] >> 4) & 3) << 4)) - 32;
            int q4 = static_cast<int>((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3) << 4)) - 32;
            store_out(dst, out_base + n + l,      d * static_cast<float>(scp[is + 0]) * static_cast<float>(q1), out_dtype);
            store_out(dst, out_base + n + l + 32, d * static_cast<float>(scp[is + 2]) * static_cast<float>(q2), out_dtype);
            store_out(dst, out_base + n + l + 64, d * static_cast<float>(scp[is + 4]) * static_cast<float>(q3), out_dtype);
            store_out(dst, out_base + n + l + 96, d * static_cast<float>(scp[is + 6]) * static_cast<float>(q4), out_dtype);
        }
    }
}

} // namespace

bool quirky_gguf_dequant_cuda(
    const uint8_t* src,
    void* dst,
    int64_t numel,
    int ggml_type,
    int out_dtype,
    cudaStream_t stream
) {
    constexpr int kThreads = 256;
    auto launch32 = [&](auto kernel) {
        int64_t nblocks = numel / 32;
        int grid = static_cast<int>((nblocks + kThreads - 1) / kThreads);
        if (grid > 0) kernel<<<grid, kThreads, 0, stream>>>(src, dst, nblocks, out_dtype);
    };
    auto launch256 = [&](auto kernel) {
        int64_t nblocks = numel / 256;
        int grid = static_cast<int>((nblocks + kThreads - 1) / kThreads);
        if (grid > 0) kernel<<<grid, kThreads, 0, stream>>>(src, dst, nblocks, out_dtype);
    };

    switch (ggml_type) {
        case 2:  launch32(dequant_q4_0_kernel); return true;
        case 3:  launch32(dequant_q4_1_kernel); return true;
        case 6:  launch32(dequant_q5_0_kernel); return true;
        case 7:  launch32(dequant_q5_1_kernel); return true;
        case 8:  launch32(dequant_q8_0_kernel); return true;
        case 10: launch256(dequant_q2_k_kernel); return true;
        case 11: launch256(dequant_q3_k_kernel); return true;
        case 12: launch256(dequant_q4_k_kernel); return true;
        case 13: launch256(dequant_q5_k_kernel); return true;
        case 14: launch256(dequant_q6_k_kernel); return true;
        default: return false;
    }
}
