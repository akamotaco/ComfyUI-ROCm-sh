"""
Unified AMD ROCm / HIP Runtime Kernel Suite for ComfyUI (RDNA3 / RDNA3.5 / RDNA4 wave32).

Compiles vectorized FP16 & BF16 HIP kernels once at runtime via bundled hiprtc (no external
hipcc required) for both the 100% model-agnostic universal layer and optional architecture
boosters (SDXL/ILXL, Anima/Cosmos).
"""
from __future__ import annotations

import os
import time
import ctypes
import logging
import contextlib
import weakref
import torch
import torch.nn.functional as F

_HIP_MOD = None
_HIP_FNS: dict[str, ctypes.c_void_p] = {}
_HIP_DLL = None
_HIP_INIT_ATTEMPTED = False
_HIP_ARCH = ""

HIP_KERNEL_SOURCE = r'''
typedef _Float16 f16;
typedef f16 f16x8 __attribute__((ext_vector_type(8)));
typedef unsigned short u16;
typedef u16 u16x2 __attribute__((ext_vector_type(2)));
typedef u16 u16x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf16_to_f32(u16 x) {
    unsigned int u = ((unsigned int)x) << 16;
    return __int_as_float((int)u);
}

__device__ __forceinline__ u16 f32_to_bf16(float x) {
    unsigned int u = (unsigned int)__float_as_int(x);
    unsigned int lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (u16)(u >> 16);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset, 32);
    }
    return v;
}

// ============================================================================
// 1. UNIVERSAL ATTENTION TRANSPOSE (FP16 & BF16 bitwise 16-bit)
// ============================================================================

// Input-coalesced BLHD -> BHLD: avoids power-of-2 (4096B) L2/DRAM set conflicts (~7.9x faster)
extern "C" __global__ void transpose_blhd_to_bhld_16(
    const u16* __restrict__ inp, // [B, L, H, D]
    u16* __restrict__ out,       // [B, H, L, D]
    int B, int L, int H, int D)
{
    int vec_D = D >> 3;
    int total_vec = B * L * H * vec_D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    int d_vec = idx % vec_D;
    int rem = idx / vec_D;
    int h = rem % H;
    rem /= H;
    int l = rem % L;
    int b = rem / L;
    size_t out_off = (((size_t)b * H + h) * L + l) * vec_D + d_vec;
    reinterpret_cast<u16x8*>(out)[out_off] = reinterpret_cast<const u16x8*>(inp)[idx];
}

// Output-coalesced BHLD -> BLHD (fast for non-power-of-2 H*D such as SDXL H=20, D=64)
extern "C" __global__ void transpose_bhld_to_blhd_16(
    const u16* __restrict__ inp, // [B, H, L, D]
    u16* __restrict__ out,       // [B, L, H*D]
    int B, int H, int L, int D)
{
    int vec_D = D >> 3;
    int total_vec = B * H * L * vec_D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    int d_vec = idx % vec_D;
    int rem = idx / vec_D;
    int l = rem % L;
    rem /= L;
    int h = rem % H;
    int b = rem / H;
    size_t in_off  = (((size_t)b * H + h) * L + l) * vec_D + d_vec;
    size_t out_off = (((size_t)b * L + l) * H + h) * vec_D + d_vec;
    reinterpret_cast<u16x8*>(out)[out_off] = reinterpret_cast<const u16x8*>(inp)[in_off];
}

// Fused 3-way QKV split + BLHD -> BHLD transpose (1 launch instead of 3 for SDXL Self-Attention)
extern "C" __global__ void transpose_qkv_bl3hd_to_3x_bhld_16(
    const u16* __restrict__ qkv, // [B, L, 3, H, D]
    u16* __restrict__ q_out,     // [B, H, L, D]
    u16* __restrict__ k_out,     // [B, H, L, D]
    u16* __restrict__ v_out,     // [B, H, L, D]
    int B, int L, int H, int D)
{
    int vec_D = D >> 3;
    int total_vec = B * L * H * vec_D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    int d_vec = idx % vec_D;
    int rem = idx / vec_D;
    int h = rem % H;
    rem /= H;
    int l = rem % L;
    int b = rem / L;
    size_t hd_vec = (size_t)H * vec_D;
    size_t in_base = ((size_t)b * L + l) * (3 * hd_vec) + (size_t)h * vec_D + d_vec;
    size_t out_off = (((size_t)b * H + h) * L + l) * vec_D + d_vec;
    const u16x8* src = reinterpret_cast<const u16x8*>(qkv);
    reinterpret_cast<u16x8*>(q_out)[out_off] = src[in_base];
    reinterpret_cast<u16x8*>(k_out)[out_off] = src[in_base + hd_vec];
    reinterpret_cast<u16x8*>(v_out)[out_off] = src[in_base + 2 * hd_vec];
}

// ============================================================================
// 2. UNIVERSAL NORM & ACTIVATION KERNELS (FP16 & BF16)
// ============================================================================

extern "C" __global__ void fast_layernorm_fp16(
    const f16* __restrict__ x,
    const f16* __restrict__ gamma, // may be nullptr
    const f16* __restrict__ beta,  // may be nullptr
    f16* __restrict__ norm_out,
    int M, int D, float eps)
{
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int vec_D = D >> 3;

    // Supports up to D <= 4096 (blockDim.x <= 512, 16 warps max)
    float vals[8];
    float local_sum = 0.0f;
    float local_sq = 0.0f;

    if (tid < vec_D) {
        size_t off = (size_t)row * vec_D + tid;
        f16x8 xv = reinterpret_cast<const f16x8*>(x)[off];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float xf = (float)xv[i];
            vals[i] = xf;
            local_sum += xf;
            local_sq  += xf * xf;
        }
    }

    local_sum = warp_reduce_sum(local_sum);
    local_sq  = warp_reduce_sum(local_sq);

    __shared__ float smem_sum[16];
    __shared__ float smem_sq[16];
    int lane = tid & 31;
    int wid  = tid >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) { smem_sum[wid] = local_sum; smem_sq[wid] = local_sq; }
    __syncthreads();

    if (tid == 0) {
        float s = 0.0f, q = 0.0f;
        for (int w = 0; w < nwarps; ++w) { s += smem_sum[w]; q += smem_sq[w]; }
        float m = s / (float)D;
        float var = fmaxf(q / (float)D - m * m, 0.0f);
        smem_sum[0] = m;
        smem_sq[0]  = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = smem_sum[0];
    float inv_std = smem_sq[0];

    if (tid < vec_D) {
        f16x8 ov;
        if (gamma != nullptr && beta != nullptr) {
            f16x8 gv = reinterpret_cast<const f16x8*>(gamma)[tid];
            f16x8 bv = reinterpret_cast<const f16x8*>(beta)[tid];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ov[i] = (f16)((vals[i] - mean) * inv_std * (float)gv[i] + (float)bv[i]);
            }
        } else if (gamma != nullptr) {
            f16x8 gv = reinterpret_cast<const f16x8*>(gamma)[tid];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ov[i] = (f16)((vals[i] - mean) * inv_std * (float)gv[i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ov[i] = (f16)((vals[i] - mean) * inv_std);
            }
        }
        size_t off = (size_t)row * vec_D + tid;
        reinterpret_cast<f16x8*>(norm_out)[off] = ov;
    }
}

extern "C" __global__ void fast_layernorm_bf16(
    const u16* __restrict__ x,
    const u16* __restrict__ gamma, // may be nullptr
    const u16* __restrict__ beta,  // may be nullptr
    u16* __restrict__ norm_out,
    int M, int D, float eps)
{
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int vec_D = D >> 3;

    float vals[8];
    float local_sum = 0.0f;
    float local_sq = 0.0f;

    if (tid < vec_D) {
        size_t off = (size_t)row * vec_D + tid;
        u16x8 xv = reinterpret_cast<const u16x8*>(x)[off];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float xf = bf16_to_f32(xv[i]);
            vals[i] = xf;
            local_sum += xf;
            local_sq  += xf * xf;
        }
    }

    local_sum = warp_reduce_sum(local_sum);
    local_sq  = warp_reduce_sum(local_sq);

    __shared__ float smem_sum[16];
    __shared__ float smem_sq[16];
    int lane = tid & 31;
    int wid  = tid >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) { smem_sum[wid] = local_sum; smem_sq[wid] = local_sq; }
    __syncthreads();

    if (tid == 0) {
        float s = 0.0f, q = 0.0f;
        for (int w = 0; w < nwarps; ++w) { s += smem_sum[w]; q += smem_sq[w]; }
        float m = s / (float)D;
        float var = fmaxf(q / (float)D - m * m, 0.0f);
        smem_sum[0] = m;
        smem_sq[0]  = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = smem_sum[0];
    float inv_std = smem_sq[0];

    if (tid < vec_D) {
        u16x8 ov;
        if (gamma != nullptr && beta != nullptr) {
            u16x8 gv = reinterpret_cast<const u16x8*>(gamma)[tid];
            u16x8 bv = reinterpret_cast<const u16x8*>(beta)[tid];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ov[i] = f32_to_bf16((vals[i] - mean) * inv_std * bf16_to_f32(gv[i]) + bf16_to_f32(bv[i]));
            }
        } else if (gamma != nullptr) {
            u16x8 gv = reinterpret_cast<const u16x8*>(gamma)[tid];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ov[i] = f32_to_bf16((vals[i] - mean) * inv_std * bf16_to_f32(gv[i]));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ov[i] = f32_to_bf16((vals[i] - mean) * inv_std);
            }
        }
        size_t off = (size_t)row * vec_D + tid;
        reinterpret_cast<u16x8*>(norm_out)[off] = ov;
    }
}

// Fast RMSNorm for head_dim=64 or 128 (1 warp = 32 threads per row, 8 warps/block)
extern "C" __global__ void fast_rmsnorm_small_bf16(
    const u16* __restrict__ x,
    const u16* __restrict__ w, // may be nullptr
    u16* __restrict__ out,
    int M, int D, float eps)
{
    int warp_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_id >= M) return;
    int lane = threadIdx.x & 31;
    const u16* src = x + (size_t)warp_id * D;
    u16* dst = out + (size_t)warp_id * D;

    if (D == 128) {
        int i0 = lane, i1 = lane + 32, i2 = lane + 64, i3 = lane + 96;
        float v0 = bf16_to_f32(src[i0]), v1 = bf16_to_f32(src[i1]);
        float v2 = bf16_to_f32(src[i2]), v3 = bf16_to_f32(src[i3]);
        float sq = warp_reduce_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3);
        float inv = rsqrtf(__shfl(sq, 0, 32) * (1.0f / 128.0f) + eps);
        if (w != nullptr) {
            dst[i0] = f32_to_bf16(v0 * inv * bf16_to_f32(w[i0]));
            dst[i1] = f32_to_bf16(v1 * inv * bf16_to_f32(w[i1]));
            dst[i2] = f32_to_bf16(v2 * inv * bf16_to_f32(w[i2]));
            dst[i3] = f32_to_bf16(v3 * inv * bf16_to_f32(w[i3]));
        } else {
            dst[i0] = f32_to_bf16(v0 * inv);
            dst[i1] = f32_to_bf16(v1 * inv);
            dst[i2] = f32_to_bf16(v2 * inv);
            dst[i3] = f32_to_bf16(v3 * inv);
        }
    } else if (D == 64) {
        int i0 = lane, i1 = lane + 32;
        float v0 = bf16_to_f32(src[i0]), v1 = bf16_to_f32(src[i1]);
        float sq = warp_reduce_sum(v0*v0 + v1*v1);
        float inv = rsqrtf(__shfl(sq, 0, 32) * (1.0f / 64.0f) + eps);
        if (w != nullptr) {
            dst[i0] = f32_to_bf16(v0 * inv * bf16_to_f32(w[i0]));
            dst[i1] = f32_to_bf16(v1 * inv * bf16_to_f32(w[i1]));
        } else {
            dst[i0] = f32_to_bf16(v0 * inv);
            dst[i1] = f32_to_bf16(v1 * inv);
        }
    }
}

extern "C" __global__ void fast_rmsnorm_small_fp16(
    const f16* __restrict__ x,
    const f16* __restrict__ w,
    f16* __restrict__ out,
    int M, int D, float eps)
{
    int warp_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_id >= M) return;
    int lane = threadIdx.x & 31;
    const f16* src = x + (size_t)warp_id * D;
    f16* dst = out + (size_t)warp_id * D;

    if (D == 128) {
        int i0 = lane, i1 = lane + 32, i2 = lane + 64, i3 = lane + 96;
        float v0 = (float)src[i0], v1 = (float)src[i1];
        float v2 = (float)src[i2], v3 = (float)src[i3];
        float sq = warp_reduce_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3);
        float inv = rsqrtf(__shfl(sq, 0, 32) * (1.0f / 128.0f) + eps);
        if (w != nullptr) {
            dst[i0] = (f16)(v0 * inv * (float)w[i0]);
            dst[i1] = (f16)(v1 * inv * (float)w[i1]);
            dst[i2] = (f16)(v2 * inv * (float)w[i2]);
            dst[i3] = (f16)(v3 * inv * (float)w[i3]);
        } else {
            dst[i0] = (f16)(v0 * inv);
            dst[i1] = (f16)(v1 * inv);
            dst[i2] = (f16)(v2 * inv);
            dst[i3] = (f16)(v3 * inv);
        }
    } else if (D == 64) {
        int i0 = lane, i1 = lane + 32;
        float v0 = (float)src[i0], v1 = (float)src[i1];
        float sq = warp_reduce_sum(v0*v0 + v1*v1);
        float inv = rsqrtf(__shfl(sq, 0, 32) * (1.0f / 64.0f) + eps);
        if (w != nullptr) {
            dst[i0] = (f16)(v0 * inv * (float)w[i0]);
            dst[i1] = (f16)(v1 * inv * (float)w[i1]);
        } else {
            dst[i0] = (f16)(v0 * inv);
            dst[i1] = (f16)(v1 * inv);
        }
    }
}

extern "C" __global__ void fused_geglu_fp16_exact(
    const f16* __restrict__ inp,
    f16* __restrict__ out,
    int M, int D)
{
    int vec_D = D >> 3;
    int total_vec = M * vec_D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    int row = idx / vec_D;
    int col_vec = idx - row * vec_D;
    f16x8 xv = reinterpret_cast<const f16x8*>(inp + (size_t)row * (2 * D))[col_vec];
    f16x8 gv = reinterpret_cast<const f16x8*>(inp + (size_t)row * (2 * D) + D)[col_vec];
    f16x8 ov;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float x = (float)xv[i];
        float g = (float)gv[i];
        float act = 0.5f * g * (1.0f + erff(g * 0.7071067811865475f));
        ov[i] = (f16)(x * act);
    }
    reinterpret_cast<f16x8*>(out + (size_t)row * D)[col_vec] = ov;
}

extern "C" __global__ void fused_geglu_bf16_exact(
    const u16* __restrict__ inp,
    u16* __restrict__ out,
    int M, int D)
{
    int vec_D = D >> 3;
    int total_vec = M * vec_D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    int row = idx / vec_D;
    int col_vec = idx - row * vec_D;
    u16x8 xv = reinterpret_cast<const u16x8*>(inp + (size_t)row * (2 * D))[col_vec];
    u16x8 gv = reinterpret_cast<const u16x8*>(inp + (size_t)row * (2 * D) + D)[col_vec];
    u16x8 ov;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float x = bf16_to_f32(xv[i]);
        float g = bf16_to_f32(gv[i]);
        float act = 0.5f * g * (1.0f + erff(g * 0.7071067811865475f));
        ov[i] = f32_to_bf16(x * act);
    }
    reinterpret_cast<u16x8*>(out + (size_t)row * D)[col_vec] = ov;
}

// ============================================================================
// 3. UNIVERSAL VAE & UNET GROUPNORM / WAN RMS_NORM + SILU KERNELS
// ============================================================================

extern "C" __global__ void fused_emb_groupnorm_silu_fp16(
    const f16* __restrict__ x,
    const f16* __restrict__ emb,
    const f16* __restrict__ gamma,
    const f16* __restrict__ beta,
    f16* __restrict__ out,
    int B, int C, int HW, int G, float eps, int do_silu)
{
    int bg = blockIdx.x;
    int b = bg / G;
    int g = bg - b * G;
    int cpg = C / G;
    int c_start = g * cpg;
    int group_elems = cpg * HW;
    int vec_HW = HW >> 3;
    int group_vecs = cpg * vec_HW;
    size_t base_vec = ((size_t)b * C + c_start) * vec_HW;

    const f16x8* x_vec = reinterpret_cast<const f16x8*>(x) + base_vec;
    f16x8* o_vec = reinterpret_cast<f16x8*>(out) + base_vec;

    float local_sum = 0.0f;
    float local_sq  = 0.0f;
    if (emb != nullptr) {
        const f16* emb_b = emb + (size_t)b * C + c_start;
        for (int i = threadIdx.x; i < group_vecs; i += blockDim.x) {
            int c_local = i / vec_HW;
            float e = (float)emb_b[c_local];
            f16x8 v = x_vec[i];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float f = (float)((f16)((float)v[k] + e));
                local_sum += f;
                local_sq  += f * f;
            }
        }
    } else {
        for (int i = threadIdx.x; i < group_vecs; i += blockDim.x) {
            f16x8 v = x_vec[i];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float f = (float)v[k];
                local_sum += f;
                local_sq  += f * f;
            }
        }
    }

    local_sum = warp_reduce_sum(local_sum);
    local_sq  = warp_reduce_sum(local_sq);

    __shared__ float smem_sum[8];
    __shared__ float smem_sq[8];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    if (lane == 0) { smem_sum[wid] = local_sum; smem_sq[wid] = local_sq; }
    __syncthreads();

    if (threadIdx.x == 0) {
        float s = 0.0f, q = 0.0f;
        for (int w = 0; w < nwarps; ++w) { s += smem_sum[w]; q += smem_sq[w]; }
        float m = s / (float)group_elems;
        float var = fmaxf(q / (float)group_elems - m * m, 0.0f);
        smem_sum[0] = m;
        smem_sq[0]  = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = smem_sum[0];
    float inv_std = smem_sq[0];

    const f16* emb_b = (emb != nullptr) ? (emb + (size_t)b * C + c_start) : nullptr;
    for (int i = threadIdx.x; i < group_vecs; i += blockDim.x) {
        int c_local = i / vec_HW;
        int c_abs = c_start + c_local;
        float sc = (float)gamma[c_abs] * inv_std;
        float sh = (float)beta[c_abs] - mean * sc;
        float e = (emb_b != nullptr) ? (float)emb_b[c_local] : 0.0f;

        f16x8 v = x_vec[i];
        f16x8 ov;
        if (do_silu) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float val = (emb_b != nullptr) ? (float)((f16)((float)v[k] + e)) : (float)v[k];
                float y = val * sc + sh;
                ov[k] = (f16)(y / (1.0f + expf(-y)));
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float val = (emb_b != nullptr) ? (float)((f16)((float)v[k] + e)) : (float)v[k];
                ov[k] = (f16)(val * sc + sh);
            }
        }
        o_vec[i] = ov;
    }
}

extern "C" __global__ void fused_groupnorm_silu_bf16(
    const u16* __restrict__ x,
    const u16* __restrict__ gamma,
    const u16* __restrict__ beta,
    u16* __restrict__ out,
    int B, int C, int HW, int G, float eps, int do_silu)
{
    int bg = blockIdx.x;
    int b = bg / G;
    int g = bg - b * G;
    int cpg = C / G;
    int c_start = g * cpg;
    int group_elems = cpg * HW;
    int vec_HW = HW >> 3;
    int group_vecs = cpg * vec_HW;
    size_t base_vec = ((size_t)b * C + c_start) * vec_HW;

    const u16x8* x_vec = reinterpret_cast<const u16x8*>(x) + base_vec;
    u16x8* o_vec = reinterpret_cast<u16x8*>(out) + base_vec;

    float local_sum = 0.0f;
    float local_sq  = 0.0f;
    for (int i = threadIdx.x; i < group_vecs; i += blockDim.x) {
        u16x8 v = x_vec[i];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float f = bf16_to_f32(v[k]);
            local_sum += f;
            local_sq  += f * f;
        }
    }

    local_sum = warp_reduce_sum(local_sum);
    local_sq  = warp_reduce_sum(local_sq);

    __shared__ float smem_sum[8];
    __shared__ float smem_sq[8];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    if (lane == 0) { smem_sum[wid] = local_sum; smem_sq[wid] = local_sq; }
    __syncthreads();

    if (threadIdx.x == 0) {
        float s = 0.0f, q = 0.0f;
        for (int w = 0; w < nwarps; ++w) { s += smem_sum[w]; q += smem_sq[w]; }
        float m = s / (float)group_elems;
        float var = fmaxf(q / (float)group_elems - m * m, 0.0f);
        smem_sum[0] = m;
        smem_sq[0]  = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = smem_sum[0];
    float inv_std = smem_sq[0];

    for (int i = threadIdx.x; i < group_vecs; i += blockDim.x) {
        int c_local = i / vec_HW;
        int c_abs = c_start + c_local;
        float sc = bf16_to_f32(gamma[c_abs]) * inv_std;
        float sh = bf16_to_f32(beta[c_abs]) - mean * sc;

        u16x8 v = x_vec[i];
        u16x8 ov;
        if (do_silu) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float y = bf16_to_f32(v[k]) * sc + sh;
                ov[k] = f32_to_bf16(y / (1.0f + expf(-y)));
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                ov[k] = f32_to_bf16(bf16_to_f32(v[k]) * sc + sh);
            }
        }
        o_vec[i] = ov;
    }
}

// Wan / Qwen / Anima 3D VAE Channel-First RMS_norm (+ optional bias) + optional SiLU
extern "C" __global__ void wan_vae_rmsnorm_silu_bf16(
    const u16* __restrict__ x,      // [N, C, S]
    const u16* __restrict__ gamma,  // [C]
    const u16* __restrict__ bias,   // [C] or nullptr
    u16* __restrict__ out,          // [N, C, S]
    int N, int C, int S, float scale, int do_silu)
{
    int vec_S = S >> 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_vec = N * vec_S;
    if (idx >= total_vec) return;
    int n = idx / vec_S;
    int sv = idx - n * vec_S;
    const u16x8* x_base = reinterpret_cast<const u16x8*>(x) + (size_t)n * C * vec_S + sv;
    u16x8* o_base = reinterpret_cast<u16x8*>(out) + (size_t)n * C * vec_S + sv;

    float sq[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int c = 0; c < C; ++c) {
        u16x8 v = x_base[(size_t)c * vec_S];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float f = bf16_to_f32(v[k]);
            sq[k] += f * f;
        }
    }
    float inv[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        inv[k] = scale / fmaxf(sqrtf(sq[k]), 1e-12f);
    }

    for (int c = 0; c < C; ++c) {
        u16x8 v = x_base[(size_t)c * vec_S];
        float g = bf16_to_f32(gamma[c]);
        float b = (bias != nullptr) ? bf16_to_f32(bias[c]) : 0.0f;
        u16x8 ov;
        if (do_silu) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float y = bf16_to_f32(v[k]) * inv[k] * g + b;
                ov[k] = f32_to_bf16(y / (1.0f + expf(-y)));
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                ov[k] = f32_to_bf16(bf16_to_f32(v[k]) * inv[k] * g + b);
            }
        }
        o_base[(size_t)c * vec_S] = ov;
    }
}

extern "C" __global__ void wan_vae_rmsnorm_silu_fp16(
    const f16* __restrict__ x,
    const f16* __restrict__ gamma,
    const f16* __restrict__ bias,
    f16* __restrict__ out,
    int N, int C, int S, float scale, int do_silu)
{
    int vec_S = S >> 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_vec = N * vec_S;
    if (idx >= total_vec) return;
    int n = idx / vec_S;
    int sv = idx - n * vec_S;
    const f16x8* x_base = reinterpret_cast<const f16x8*>(x) + (size_t)n * C * vec_S + sv;
    f16x8* o_base = reinterpret_cast<f16x8*>(out) + (size_t)n * C * vec_S + sv;

    float sq[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int c = 0; c < C; ++c) {
        f16x8 v = x_base[(size_t)c * vec_S];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float f = (float)v[k];
            sq[k] += f * f;
        }
    }
    float inv[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        inv[k] = scale / fmaxf(sqrtf(sq[k]), 1e-12f);
    }

    for (int c = 0; c < C; ++c) {
        f16x8 v = x_base[(size_t)c * vec_S];
        float g = (float)gamma[c];
        float b = (bias != nullptr) ? (float)bias[c] : 0.0f;
        f16x8 ov;
        if (do_silu) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float y = (float)v[k] * inv[k] * g + b;
                ov[k] = (f16)(y / (1.0f + expf(-y)));
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                ov[k] = (f16)((float)v[k] * inv[k] * g + b);
            }
        }
        o_base[(size_t)c * vec_S] = ov;
    }
}

// ============================================================================
// 4. ARCHITECTURE BOOSTER KERNELS (SDXL/ILXL & ANIMA/COSMOS)
// ============================================================================

extern "C" __global__ void fused_add_layernorm_fp16(
    const f16* __restrict__ x,
    const f16* __restrict__ res,
    const f16* __restrict__ gamma,
    const f16* __restrict__ beta,
    f16* __restrict__ x_out,
    f16* __restrict__ norm_out,
    int M, int D, float eps)
{
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int vec_D = D >> 3;

    float vals[8];
    float local_sum = 0.0f;
    float local_sq = 0.0f;

    if (tid < vec_D) {
        size_t off = (size_t)row * vec_D + tid;
        f16x8 xv = reinterpret_cast<const f16x8*>(x)[off];
        f16x8 rv = reinterpret_cast<const f16x8*>(res)[off];
        f16x8 sumv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            f16 s = (f16)((float)xv[i] + (float)rv[i]);
            sumv[i] = s;
            float sf = (float)s;
            vals[i] = sf;
            local_sum += sf;
            local_sq  += sf * sf;
        }
        reinterpret_cast<f16x8*>(x_out)[off] = sumv;
    }

    local_sum = warp_reduce_sum(local_sum);
    local_sq  = warp_reduce_sum(local_sq);

    __shared__ float smem_sum[8];
    __shared__ float smem_sq[8];
    int lane = tid & 31;
    int wid  = tid >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) { smem_sum[wid] = local_sum; smem_sq[wid] = local_sq; }
    __syncthreads();

    if (tid == 0) {
        float s = 0.0f, q = 0.0f;
        for (int w = 0; w < nwarps; ++w) { s += smem_sum[w]; q += smem_sq[w]; }
        float m = s / (float)D;
        float var = fmaxf(q / (float)D - m * m, 0.0f);
        smem_sum[0] = m;
        smem_sq[0]  = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = smem_sum[0];
    float inv_std = smem_sq[0];

    if (tid < vec_D) {
        f16x8 gv = reinterpret_cast<const f16x8*>(gamma)[tid];
        f16x8 bv = reinterpret_cast<const f16x8*>(beta)[tid];
        f16x8 ov;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            ov[i] = (f16)((vals[i] - mean) * inv_std * (float)gv[i] + (float)bv[i]);
        }
        size_t off = (size_t)row * vec_D + tid;
        reinterpret_cast<f16x8*>(norm_out)[off] = ov;
    }
}

// Single-pass BF16 AdaLN: norm(x, eps) * (1 + scale) + shift
// Supports arbitrary BT = B*T groups each of HW tokens, D <= 4096 divisible by 8.
// Consumes packed mod [BT, mod_stride, D] directly (slot 0 = shift, slot 1 = scale) to avoid .contiguous() copies.
extern "C" __global__ void fused_adaln_bf16(
    const u16* __restrict__ x,       // [BT, HW, D]
    const u16* __restrict__ mod,     // [BT, mod_stride, D]
    u16* __restrict__ out,           // [BT, HW, D]
    int BT, int HW, int D, int mod_stride, float eps)
{
    int row = blockIdx.x;
    int bt = row / HW;
    int tid = threadIdx.x;
    int vec_D = D >> 3;

    float vals[8];
    float local_sum = 0.0f;
    float local_sq = 0.0f;
    if (tid < vec_D) {
        size_t off = (size_t)row * vec_D + tid;
        u16x8 xv = reinterpret_cast<const u16x8*>(x)[off];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float xf = bf16_to_f32(xv[i]);
            vals[i] = xf;
            local_sum += xf;
            local_sq  += xf * xf;
        }
    }
    local_sum = warp_reduce_sum(local_sum);
    local_sq  = warp_reduce_sum(local_sq);

    __shared__ float smem_sum[16];
    __shared__ float smem_sq[16];
    int lane = tid & 31;
    int wid  = tid >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) { smem_sum[wid] = local_sum; smem_sq[wid] = local_sq; }
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f, q = 0.0f;
        for (int w = 0; w < nwarps; ++w) { s += smem_sum[w]; q += smem_sq[w]; }
        float m = s / (float)D;
        float var = fmaxf(q / (float)D - m * m, 0.0f);
        smem_sum[0] = m;
        smem_sq[0]  = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = smem_sum[0];
    float inv_std = smem_sq[0];

    if (tid < vec_D) {
        size_t mbase = (size_t)bt * mod_stride * vec_D + tid;
        u16x8 shv = reinterpret_cast<const u16x8*>(mod)[mbase];
        u16x8 scv = reinterpret_cast<const u16x8*>(mod)[mbase + vec_D];
        u16x8 ov;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float y = (vals[i] - mean) * inv_std * (1.0f + bf16_to_f32(scv[i])) + bf16_to_f32(shv[i]);
            ov[i] = f32_to_bf16(y);
        }
        reinterpret_cast<u16x8*>(out)[(size_t)row * vec_D + tid] = ov;
    }
}

// Single-pass BF16 Fused Gated Residual + AdaLN (packed mod tensors):
//   prev_mod [BT, 3, D]: slot 2 = gate
//   next_mod [BT, next_stride, D]: slot 0 = shift, slot 1 = scale
//   x_out = bf16(x + gate * res)
//   norm_out = norm(x_out, eps) * (1 + scale) + shift
extern "C" __global__ void fused_gated_res_adaln_bf16(
    const u16* __restrict__ x,
    const u16* __restrict__ res,
    const u16* __restrict__ prev_mod,
    const u16* __restrict__ next_mod,
    u16* __restrict__ x_out,
    u16* __restrict__ norm_out,
    int BT, int HW, int D, int next_stride, float eps)
{
    int row = blockIdx.x;
    int bt = row / HW;
    int tid = threadIdx.x;
    int vec_D = D >> 3;

    float vals[8];
    float local_sum = 0.0f;
    float local_sq = 0.0f;
    if (tid < vec_D) {
        size_t off = (size_t)row * vec_D + tid;
        size_t goff = ((size_t)bt * 3 + 2) * vec_D + tid;
        u16x8 xv = reinterpret_cast<const u16x8*>(x)[off];
        u16x8 rv = reinterpret_cast<const u16x8*>(res)[off];
        u16x8 gv = reinterpret_cast<const u16x8*>(prev_mod)[goff];
        u16x8 sumv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float s = bf16_to_f32(xv[i]) + bf16_to_f32(gv[i]) * bf16_to_f32(rv[i]);
            u16 sb = f32_to_bf16(s);
            sumv[i] = sb;
            float sf = bf16_to_f32(sb);
            vals[i] = sf;
            local_sum += sf;
            local_sq  += sf * sf;
        }
        reinterpret_cast<u16x8*>(x_out)[off] = sumv;
    }
    local_sum = warp_reduce_sum(local_sum);
    local_sq  = warp_reduce_sum(local_sq);

    __shared__ float smem_sum[16];
    __shared__ float smem_sq[16];
    int lane = tid & 31;
    int wid  = tid >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) { smem_sum[wid] = local_sum; smem_sq[wid] = local_sq; }
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f, q = 0.0f;
        for (int w = 0; w < nwarps; ++w) { s += smem_sum[w]; q += smem_sq[w]; }
        float m = s / (float)D;
        float var = fmaxf(q / (float)D - m * m, 0.0f);
        smem_sum[0] = m;
        smem_sq[0]  = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = smem_sum[0];
    float inv_std = smem_sq[0];

    if (tid < vec_D) {
        size_t mbase = (size_t)bt * next_stride * vec_D + tid;
        u16x8 shv = reinterpret_cast<const u16x8*>(next_mod)[mbase];
        u16x8 scv = reinterpret_cast<const u16x8*>(next_mod)[mbase + vec_D];
        u16x8 ov;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float y = (vals[i] - mean) * inv_std * (1.0f + bf16_to_f32(scv[i])) + bf16_to_f32(shv[i]);
            ov[i] = f32_to_bf16(y);
        }
        reinterpret_cast<u16x8*>(norm_out)[(size_t)row * vec_D + tid] = ov;
    }
}

// Fused packed QKV split + Q/K RMSNorm + Split-Half 3D RoPE + direct contiguous [B, H, L, 128]
extern "C" __global__ void fused_qkv_rms_rope_transpose_bf16(
    const u16* __restrict__ qkv,       // [B, L, 3 * H * 128]
    const float* __restrict__ cos_tab, // [L, 64]
    const float* __restrict__ sin_tab, // [L, 64]
    const u16* __restrict__ q_w,       // [128]
    const u16* __restrict__ k_w,       // [128]
    u16* __restrict__ q_out,           // [B, H, L, 128]
    u16* __restrict__ k_out,           // [B, H, L, 128]
    u16* __restrict__ v_out,           // [B, H, L, 128]
    int B, int L, int H, float eps)
{
    int warp_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_id >= B * L * H) return;

    int lane = threadIdx.x & 31;
    int h = warp_id % H;
    int rem = warp_id / H;
    int l = rem % L;
    int b = rem / L;

    size_t HD = (size_t)H * 128;
    size_t row_base = ((size_t)b * L + l) * (3 * HD);
    const u16* q_src = qkv + row_base + (size_t)h * 128;
    const u16* k_src = qkv + row_base + HD + (size_t)h * 128;
    const u16* v_src = qkv + row_base + 2 * HD + (size_t)h * 128;

    size_t dst_base = (((size_t)b * H + h) * L + l) * 128;
    u16* q_dst = q_out + dst_base;
    u16* k_dst = k_out + dst_base;
    u16* v_dst = v_out + dst_base;

    int i0 = lane, i1 = lane + 32, j0 = lane + 64, j1 = lane + 96;

    float q0 = bf16_to_f32(q_src[i0]), q1 = bf16_to_f32(q_src[i1]);
    float q2 = bf16_to_f32(q_src[j0]), q3 = bf16_to_f32(q_src[j1]);
    float q_sq = warp_reduce_sum(q0*q0 + q1*q1 + q2*q2 + q3*q3);
    float q_inv = rsqrtf(__shfl(q_sq, 0, 32) * (1.0f / 128.0f) + eps);

    float k0 = bf16_to_f32(k_src[i0]), k1 = bf16_to_f32(k_src[i1]);
    float k2 = bf16_to_f32(k_src[j0]), k3 = bf16_to_f32(k_src[j1]);
    float k_sq = warp_reduce_sum(k0*k0 + k1*k1 + k2*k2 + k3*k3);
    float k_inv = rsqrtf(__shfl(k_sq, 0, 32) * (1.0f / 128.0f) + eps);

    q0 *= bf16_to_f32(q_w[i0]) * q_inv; q1 *= bf16_to_f32(q_w[i1]) * q_inv;
    q2 *= bf16_to_f32(q_w[j0]) * q_inv; q3 *= bf16_to_f32(q_w[j1]) * q_inv;
    k0 *= bf16_to_f32(k_w[i0]) * k_inv; k1 *= bf16_to_f32(k_w[i1]) * k_inv;
    k2 *= bf16_to_f32(k_w[j0]) * k_inv; k3 *= bf16_to_f32(k_w[j1]) * k_inv;

    const float* c_ptr = cos_tab + (size_t)l * 64;
    const float* s_ptr = sin_tab + (size_t)l * 64;
    float c0 = c_ptr[i0], s0 = s_ptr[i0];
    float c1 = c_ptr[i1], s1 = s_ptr[i1];

    q_dst[i0] = f32_to_bf16(q0 * c0 - q2 * s0);
    q_dst[i1] = f32_to_bf16(q1 * c1 - q3 * s1);
    q_dst[j0] = f32_to_bf16(q2 * c0 + q0 * s0);
    q_dst[j1] = f32_to_bf16(q3 * c1 + q1 * s1);

    k_dst[i0] = f32_to_bf16(k0 * c0 - k2 * s0);
    k_dst[i1] = f32_to_bf16(k1 * c1 - k3 * s1);
    k_dst[j0] = f32_to_bf16(k2 * c0 + k0 * s0);
    k_dst[j1] = f32_to_bf16(k3 * c1 + k1 * s1);

    v_dst[i0] = v_src[i0]; v_dst[i1] = v_src[i1];
    v_dst[j0] = v_src[j0]; v_dst[j1] = v_src[j1];
}

// Separate Q, K, V variant (used when LoRA / forward hook / fuse_qkv=False is active)
extern "C" __global__ void fused_qkv_sep_rms_rope_transpose_bf16(
    const u16* __restrict__ q_in,      // [B, L, H * 128]
    const u16* __restrict__ k_in,      // [B, L, H * 128]
    const u16* __restrict__ v_in,      // [B, L, H * 128]
    const float* __restrict__ cos_tab, // [L, 64]
    const float* __restrict__ sin_tab, // [L, 64]
    const u16* __restrict__ q_w,       // [128]
    const u16* __restrict__ k_w,       // [128]
    u16* __restrict__ q_out,           // [B, H, L, 128]
    u16* __restrict__ k_out,           // [B, H, L, 128]
    u16* __restrict__ v_out,           // [B, H, L, 128]
    int B, int L, int H, float eps)
{
    int warp_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_id >= B * L * H) return;

    int lane = threadIdx.x & 31;
    int h = warp_id % H;
    int rem = warp_id / H;
    int l = rem % L;
    int b = rem / L;

    size_t src_base = (((size_t)b * L + l) * H + h) * 128;
    const u16* q_src = q_in + src_base;
    const u16* k_src = k_in + src_base;
    const u16* v_src = v_in + src_base;

    size_t dst_base = (((size_t)b * H + h) * L + l) * 128;
    u16* q_dst = q_out + dst_base;
    u16* k_dst = k_out + dst_base;
    u16* v_dst = v_out + dst_base;

    int i0 = lane, i1 = lane + 32, j0 = lane + 64, j1 = lane + 96;

    float q0 = bf16_to_f32(q_src[i0]), q1 = bf16_to_f32(q_src[i1]);
    float q2 = bf16_to_f32(q_src[j0]), q3 = bf16_to_f32(q_src[j1]);
    float q_sq = warp_reduce_sum(q0*q0 + q1*q1 + q2*q2 + q3*q3);
    float q_inv = rsqrtf(__shfl(q_sq, 0, 32) * (1.0f / 128.0f) + eps);

    float k0 = bf16_to_f32(k_src[i0]), k1 = bf16_to_f32(k_src[i1]);
    float k2 = bf16_to_f32(k_src[j0]), k3 = bf16_to_f32(k_src[j1]);
    float k_sq = warp_reduce_sum(k0*k0 + k1*k1 + k2*k2 + k3*k3);
    float k_inv = rsqrtf(__shfl(k_sq, 0, 32) * (1.0f / 128.0f) + eps);

    q0 *= bf16_to_f32(q_w[i0]) * q_inv; q1 *= bf16_to_f32(q_w[i1]) * q_inv;
    q2 *= bf16_to_f32(q_w[j0]) * q_inv; q3 *= bf16_to_f32(q_w[j1]) * q_inv;
    k0 *= bf16_to_f32(k_w[i0]) * k_inv; k1 *= bf16_to_f32(k_w[i1]) * k_inv;
    k2 *= bf16_to_f32(k_w[j0]) * k_inv; k3 *= bf16_to_f32(k_w[j1]) * k_inv;

    const float* c_ptr = cos_tab + (size_t)l * 64;
    const float* s_ptr = sin_tab + (size_t)l * 64;
    float c0 = c_ptr[i0], s0 = s_ptr[i0];
    float c1 = c_ptr[i1], s1 = s_ptr[i1];

    q_dst[i0] = f32_to_bf16(q0 * c0 - q2 * s0);
    q_dst[i1] = f32_to_bf16(q1 * c1 - q3 * s1);
    q_dst[j0] = f32_to_bf16(q2 * c0 + q0 * s0);
    q_dst[j1] = f32_to_bf16(q3 * c1 + q1 * s1);

    k_dst[i0] = f32_to_bf16(k0 * c0 - k2 * s0);
    k_dst[i1] = f32_to_bf16(k1 * c1 - k3 * s1);
    k_dst[j0] = f32_to_bf16(k2 * c0 + k0 * s0);
    k_dst[j1] = f32_to_bf16(k3 * c1 + k1 * s1);

    v_dst[i0] = v_src[i0]; v_dst[i1] = v_src[i1];
    v_dst[j0] = v_src[j0]; v_dst[j1] = v_src[j1];
}

// Fused Cross-Attention Q RMSNorm + Transpose [B, L, H, 128] -> [B, H, L, 128]
extern "C" __global__ void fused_qnorm_transpose_bf16(
    const u16* __restrict__ q_in,
    const u16* __restrict__ q_w,
    u16* __restrict__ q_out,
    int B, int L, int H, float eps)
{
    int warp_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_id >= B * L * H) return;
    int lane = threadIdx.x & 31;
    int h = warp_id % H;
    int rem = warp_id / H;
    int l = rem % L;
    int b = rem / L;

    const u16* src = q_in + (((size_t)b * L + l) * H + h) * 128;
    u16* dst = q_out + (((size_t)b * H + h) * L + l) * 128;

    int i0 = lane, i1 = lane + 32, j0 = lane + 64, j1 = lane + 96;
    float q0 = bf16_to_f32(src[i0]), q1 = bf16_to_f32(src[i1]);
    float q2 = bf16_to_f32(src[j0]), q3 = bf16_to_f32(src[j1]);
    float sq = warp_reduce_sum(q0*q0 + q1*q1 + q2*q2 + q3*q3);
    float inv = rsqrtf(__shfl(sq, 0, 32) * (1.0f / 128.0f) + eps);

    dst[i0] = f32_to_bf16(q0 * inv * bf16_to_f32(q_w[i0]));
    dst[i1] = f32_to_bf16(q1 * inv * bf16_to_f32(q_w[i1]));
    dst[j0] = f32_to_bf16(q2 * inv * bf16_to_f32(q_w[j0]));
    dst[j1] = f32_to_bf16(q3 * inv * bf16_to_f32(q_w[j1]));
}
'''

_KERNEL_NAMES = [
    "transpose_blhd_to_bhld_16",
    "transpose_bhld_to_blhd_16",
    "transpose_qkv_bl3hd_to_3x_bhld_16",
    "fast_layernorm_fp16",
    "fast_layernorm_bf16",
    "fast_rmsnorm_small_bf16",
    "fast_rmsnorm_small_fp16",
    "fused_geglu_fp16_exact",
    "fused_geglu_bf16_exact",
    "fused_emb_groupnorm_silu_fp16",
    "fused_groupnorm_silu_bf16",
    "wan_vae_rmsnorm_silu_bf16",
    "wan_vae_rmsnorm_silu_fp16",
    "fused_add_layernorm_fp16",
    "fused_adaln_bf16",
    "fused_gated_res_adaln_bf16",
    "fused_qkv_rms_rope_transpose_bf16",
    "fused_qkv_sep_rms_rope_transpose_bf16",
    "fused_qnorm_transpose_bf16",
]


def init_hip_kernels() -> bool:
    global _HIP_MOD, _HIP_FNS, _HIP_DLL, _HIP_INIT_ATTEMPTED, _HIP_ARCH
    if _HIP_MOD is not None:
        return True
    if _HIP_INIT_ATTEMPTED:
        return False
    _HIP_INIT_ATTEMPTED = True

    if not (torch.version.hip and torch.cuda.is_available()):
        return False

    try:
        import rocm_sdk
        rocm_bin = os.path.abspath(os.path.join(os.path.dirname(rocm_sdk.__file__), "..", "_rocm_sdk_core", "bin"))
        if not os.path.isdir(rocm_bin):
            return False

        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(rocm_bin)

        hiprtc_dll = amdhip_dll = None
        for fn in os.listdir(rocm_bin):
            fl = fn.lower()
            if fl.startswith("hiprtc") and not fl.startswith("hiprtc-builtins") and fl.endswith(".dll"):
                hiprtc_dll = os.path.join(rocm_bin, fn)
            elif fl.startswith("amdhip64") and fl.endswith(".dll"):
                amdhip_dll = os.path.join(rocm_bin, fn)
        if not hiprtc_dll or not amdhip_dll:
            return False

        hiprtc = ctypes.CDLL(hiprtc_dll)
        hip = ctypes.CDLL(amdhip_dll)
        _HIP_DLL = hip

        hiprtc.hiprtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p)]
        hiprtc.hiprtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        hiprtc.hiprtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        hiprtc.hiprtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        hiprtc.hiprtcGetCodeSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        hiprtc.hiprtcGetCode.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        hiprtc.hiprtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

        hip.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        hip.hipModuleLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]

        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        _HIP_ARCH = arch
        if not arch.startswith(("gfx10", "gfx11", "gfx12")):
            logging.info("[ROCm-Opt] Skipping wave32 HIP kernels on non-RDNA arch %s", arch)
            return False

        t0 = time.perf_counter()
        prog = ctypes.c_void_p()
        if hiprtc.hiprtcCreateProgram(ctypes.byref(prog), HIP_KERNEL_SOURCE.encode(), b"rocm_opt.hip", 0, None, None) != 0:
            return False
        opts = (ctypes.c_char_p * 2)(f"--offload-arch={arch}".encode(), b"-O3")
        res = hiprtc.hiprtcCompileProgram(prog, 2, opts)
        if res != 0:
            log_sz = ctypes.c_size_t()
            hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            buf = ctypes.create_string_buffer(max(1, log_sz.value))
            hiprtc.hiprtcGetProgramLog(prog, buf)
            logging.warning("[ROCm-Opt] HIPRTC compile failed: %s", buf.value.decode(errors="replace"))
            hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
            return False

        code_sz = ctypes.c_size_t()
        hiprtc.hiprtcGetCodeSize(prog, ctypes.byref(code_sz))
        code_buf = ctypes.create_string_buffer(code_sz.value)
        hiprtc.hiprtcGetCode(prog, code_buf)
        hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))

        _ = torch.empty(1, device="cuda")
        mod = ctypes.c_void_p()
        if hip.hipModuleLoadData(ctypes.byref(mod), code_buf.raw) != 0:
            return False
        _HIP_MOD = mod
        for name in _KERNEL_NAMES:
            fn = ctypes.c_void_p()
            if hip.hipModuleGetFunction(ctypes.byref(fn), mod, name.encode()) != 0:
                logging.warning("[ROCm-Opt] Missing kernel symbol: %s", name)
                return False
            _HIP_FNS[name] = fn
        logging.info("[ROCm-Opt] Compiled %d native %s HIP kernels in %.0f ms", len(_KERNEL_NAMES), arch, (time.perf_counter() - t0) * 1000)
        return True
    except Exception as e:
        logging.warning("[ROCm-Opt] HIPRTC init skipped: %s", e)
        return False


def launch(fn_name: str, grid_x: int, block_x: int, args_list: list):
    ptrs = (ctypes.c_void_p * len(args_list))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args_list])
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    err = _HIP_DLL.hipModuleLaunchKernel(
        _HIP_FNS[fn_name], grid_x, 1, 1, block_x, 1, 1, 0, stream, ptrs, None
    )
    if err != 0:
        raise RuntimeError(f"HIP kernel {fn_name} launch failed: err={err}")


# ============================================================================
# Python Kernel Launchers
# ============================================================================

def is_transposed_blhd(t: torch.Tensor) -> bool:
    """Returns True if 4D tensor [B, H, L, D] is a non-contiguous transpose(1,2) view of contiguous [B, L, H, D]."""
    if t.ndim != 4 or t.is_contiguous():
        return False
    B, H, L, D = t.shape
    s0, s1, s2, s3 = t.stride()
    return (
        s3 == 1
        and (D == 1 or s1 == D)
        and (H == 1 or s2 == H * D)
        and (B == 1 or s0 == L * H * D)
    )


def hip_ensure_bhld_contiguous(t: torch.Tensor) -> torch.Tensor:
    """Fast BLHD->BHLD contiguous transpose for 16-bit CUDA tensors (~7.9x faster on power-of-2 H*D)."""
    if t.is_contiguous():
        return t
    if (t.dtype in (torch.float16, torch.bfloat16) and t.is_cuda
            and is_transposed_blhd(t) and (t.shape[3] & 7) == 0 and (t.data_ptr() & 15) == 0
            and _HIP_MOD is not None):
        B, H, L, D = t.shape
        out = torch.empty((B, H, L, D), dtype=t.dtype, device=t.device)
        total_vec = B * L * H * (D >> 3)
        launch("transpose_blhd_to_bhld_16", (total_vec + 255) // 256, 256, [
            ctypes.c_void_p(t.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int(B), ctypes.c_int(L), ctypes.c_int(H), ctypes.c_int(D),
        ])
        return out
    return t.contiguous()


def hip_transpose_bhld_to_blhd_sdxl(t: torch.Tensor) -> torch.Tensor:
    B, H, L, D = t.shape
    # Fast when H*D is not a large power-of-2 stride (e.g. SDXL D=64)
    if (t.dtype == torch.float16 and t.is_cuda and t.is_contiguous()
            and D == 64 and (t.data_ptr() & 15) == 0 and _HIP_MOD is not None):
        out = torch.empty((B, L, H * D), dtype=t.dtype, device=t.device)
        total_vec = B * H * L * (D >> 3)
        launch("transpose_bhld_to_blhd_16", (total_vec + 255) // 256, 256, [
            ctypes.c_void_p(t.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int(B), ctypes.c_int(H), ctypes.c_int(L), ctypes.c_int(D),
        ])
        return out
    return t.transpose(1, 2).reshape(B, L, H * D)


def hip_transpose_qkv_bl3hd_to_3x_bhld(
    qkv: torch.Tensor,
    B: int,
    L: int,
    H: int,
    D: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (_HIP_MOD is not None and qkv.is_cuda and qkv.is_contiguous()
            and qkv.dtype in (torch.float16, torch.bfloat16)
            and (D & 7) == 0 and (qkv.data_ptr() & 15) == 0):
        q_out = torch.empty((B, H, L, D), dtype=qkv.dtype, device=qkv.device)
        k_out = torch.empty((B, H, L, D), dtype=qkv.dtype, device=qkv.device)
        v_out = torch.empty((B, H, L, D), dtype=qkv.dtype, device=qkv.device)
        total_vec = B * L * H * (D >> 3)
        launch("transpose_qkv_bl3hd_to_3x_bhld_16", (total_vec + 255) // 256, 256, [
            ctypes.c_void_p(qkv.data_ptr()),
            ctypes.c_void_p(q_out.data_ptr()),
            ctypes.c_void_p(k_out.data_ptr()),
            ctypes.c_void_p(v_out.data_ptr()),
            ctypes.c_int(B), ctypes.c_int(L), ctypes.c_int(H), ctypes.c_int(D),
        ])
        return q_out, k_out, v_out
    q, k, v = qkv.chunk(3, dim=-1)
    return (
        q.reshape(B, L, H, D).transpose(1, 2).contiguous(),
        k.reshape(B, L, H, D).transpose(1, 2).contiguous(),
        v.reshape(B, L, H, D).transpose(1, 2).contiguous(),
    )


def hip_geglu(x_proj: torch.Tensor) -> torch.Tensor:
    D = x_proj.shape[-1] // 2
    if (_HIP_MOD is not None and x_proj.dtype in (torch.float16, torch.bfloat16)
            and x_proj.is_cuda and x_proj.is_contiguous()
            and (D & 7) == 0 and (x_proj.data_ptr() & 15) == 0):
        out = torch.empty(x_proj.shape[:-1] + (D,), dtype=x_proj.dtype, device=x_proj.device)
        M = x_proj.numel() // (2 * D)
        total_vec = M * (D >> 3)
        fn = "fused_geglu_fp16_exact" if x_proj.dtype == torch.float16 else "fused_geglu_bf16_exact"
        launch(fn, (total_vec + 255) // 256, 256, [
            ctypes.c_void_p(x_proj.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int(M), ctypes.c_int(D),
        ])
        return out
    a, gate = x_proj.chunk(2, dim=-1)
    return a * F.gelu(gate)


def hip_layernorm_raw(x: torch.Tensor, w: torch.Tensor | None, b: torch.Tensor | None, eps: float) -> torch.Tensor | None:
    if _HIP_MOD is None or not x.is_cuda or not x.is_contiguous() or x.dtype not in (torch.float16, torch.bfloat16):
        return None
    D = x.shape[-1]
    if D > 2048 or (D & 7) != 0 or (x.data_ptr() & 15) != 0:
        return None
    if w is not None and (not w.is_cuda or w.dtype != x.dtype or not w.is_contiguous() or (w.data_ptr() & 15) != 0):
        return None
    if b is not None and (not b.is_cuda or b.dtype != x.dtype or not b.is_contiguous() or (b.data_ptr() & 15) != 0):
        return None
    M = x.numel() // D
    if M < 1024:
        return None
    out = torch.empty_like(x)
    blk = ((D >> 3) + 31) // 32 * 32
    fn = "fast_layernorm_fp16" if x.dtype == torch.float16 else "fast_layernorm_bf16"
    launch(fn, M, blk, [
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(w.data_ptr() if w is not None else 0),
        ctypes.c_void_p(b.data_ptr() if b is not None else 0),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int(M), ctypes.c_int(D), ctypes.c_float(eps),
    ])
    return out


@contextlib.contextmanager
def weight_bias_ctx(mod, x: torch.Tensor):
    """Resolves module (weight, bias) on x's device/dtype cleanly under both aimdo DynamicVRAM and plain CUDA."""
    if (getattr(mod, "comfy_cast_weights", False)
            or getattr(mod, "weight_function", [])
            or getattr(mod, "bias_function", [])):
        import comfy.ops as comfy_ops
        target = mod if getattr(mod, "weight", None) is not None else None
        with comfy_ops.CastBiasWeightContext(target, x, offloadable=True) as (w, b):
            yield w, b
    else:
        yield getattr(mod, "weight", None), getattr(mod, "bias", None)


def hip_layernorm(x: torch.Tensor, ln: torch.nn.LayerNorm) -> torch.Tensor:
    if _HIP_MOD is not None and x.is_cuda and x.is_contiguous() and x.dtype in (torch.float16, torch.bfloat16):
        with weight_bias_ctx(ln, x) as (w, b):
            res = hip_layernorm_raw(x, w, b, ln.eps)
            if res is not None:
                return res
    return ln(x)


def hip_rmsnorm_raw(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor | None:
    if _HIP_MOD is None or not x.is_cuda or not x.is_contiguous() or x.dtype not in (torch.float16, torch.bfloat16):
        return None
    D = x.shape[-1]
    if D not in (64, 128):
        return None
    if w is not None and (not w.is_cuda or w.dtype != x.dtype or not w.is_contiguous()):
        return None
    M = x.numel() // D
    if M == 0:
        return None
    out = torch.empty_like(x)
    fn = "fast_rmsnorm_small_fp16" if x.dtype == torch.float16 else "fast_rmsnorm_small_bf16"
    launch(fn, (M + 7) // 8, 256, [
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(w.data_ptr() if w is not None else 0),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int(M), ctypes.c_int(D), ctypes.c_float(eps),
    ])
    return out


def hip_add_layernorm_fp16(x: torch.Tensor, res: torch.Tensor, ln: torch.nn.LayerNorm):
    D = x.shape[-1]
    if (_HIP_MOD is not None and x.dtype == torch.float16 and res.dtype == torch.float16
            and x.is_cuda and x.is_contiguous() and res.is_contiguous()
            and D <= 2048 and (D & 7) == 0
            and (x.data_ptr() & 15) == 0 and (res.data_ptr() & 15) == 0):
        with weight_bias_ctx(ln, x) as (w, b):
            if (w is not None and b is not None
                    and w.is_cuda and b.is_cuda and w.dtype == torch.float16 and b.dtype == torch.float16
                    and w.is_contiguous() and b.is_contiguous()
                    and (w.data_ptr() & 15) == 0 and (b.data_ptr() & 15) == 0):
                M = x.numel() // D
                x_out = torch.empty_like(x)
                n_out = torch.empty_like(x)
                blk = ((D >> 3) + 31) // 32 * 32
                launch("fused_add_layernorm_fp16", M, blk, [
                    ctypes.c_void_p(x.data_ptr()),
                    ctypes.c_void_p(res.data_ptr()),
                    ctypes.c_void_p(w.data_ptr()),
                    ctypes.c_void_p(b.data_ptr()),
                    ctypes.c_void_p(x_out.data_ptr()),
                    ctypes.c_void_p(n_out.data_ptr()),
                    ctypes.c_int(M), ctypes.c_int(D), ctypes.c_float(ln.eps),
                ])
                return x_out, n_out
    x_out = x + res
    return x_out, ln(x_out)


def hip_groupnorm_raw(
    x: torch.Tensor,
    w: torch.Tensor | None,
    b: torch.Tensor | None,
    num_groups: int,
    eps: float,
    do_silu: bool = False,
) -> torch.Tensor | None:
    if _HIP_MOD is None or x.ndim != 4 or not x.is_cuda or not x.is_contiguous():
        return None
    if x.dtype not in (torch.float16, torch.bfloat16) or w is None or b is None:
        return None
    B, C, H, W = x.shape
    HW = H * W
    if ((HW & 7) != 0 or (x.data_ptr() & 15) != 0
            or not w.is_cuda or not b.is_cuda
            or w.dtype != x.dtype or b.dtype != x.dtype
            or not w.is_contiguous() or not b.is_contiguous()):
        return None
    out = torch.empty_like(x)
    if x.dtype == torch.float16:
        launch("fused_emb_groupnorm_silu_fp16", B * num_groups, 256, [
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(0),
            ctypes.c_void_p(w.data_ptr()),
            ctypes.c_void_p(b.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int(B), ctypes.c_int(C), ctypes.c_int(HW),
            ctypes.c_int(num_groups), ctypes.c_float(eps),
            ctypes.c_int(1 if do_silu else 0),
        ])
    else:
        launch("fused_groupnorm_silu_bf16", B * num_groups, 256, [
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(w.data_ptr()),
            ctypes.c_void_p(b.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int(B), ctypes.c_int(C), ctypes.c_int(HW),
            ctypes.c_int(num_groups), ctypes.c_float(eps),
            ctypes.c_int(1 if do_silu else 0),
        ])
    return out


def hip_emb_groupnorm_silu_fp16(x: torch.Tensor, emb: torch.Tensor | None, gn: torch.nn.GroupNorm, do_silu: bool = True):
    if emb is not None and emb.ndim == 2 and x.ndim == 4:
        emb = emb.view(emb.shape[0], emb.shape[1], 1, 1)
    if (_HIP_MOD is not None and x.ndim == 4 and x.dtype == torch.float16
            and x.is_cuda and x.is_contiguous()
            and ((x.shape[2] * x.shape[3]) & 7) == 0 and (x.data_ptr() & 15) == 0):
        B, C, H, W = x.shape
        HW = H * W
        with weight_bias_ctx(gn, x) as (w, b):
            if (w is not None and b is not None
                    and w.is_cuda and b.is_cuda and w.dtype == torch.float16 and b.dtype == torch.float16
                    and w.is_contiguous() and b.is_contiguous()):
                emb_ptr = 0
                emb_flat = None
                if emb is not None:
                    emb_flat = emb.reshape(B, C).contiguous()
                    if emb_flat.dtype == torch.float16 and emb_flat.is_cuda:
                        emb_ptr = emb_flat.data_ptr()
                    else:
                        x = x + emb
                        emb_ptr = 0
                out = torch.empty_like(x)
                launch("fused_emb_groupnorm_silu_fp16", B * gn.num_groups, 256, [
                    ctypes.c_void_p(x.data_ptr()),
                    ctypes.c_void_p(emb_ptr),
                    ctypes.c_void_p(w.data_ptr()),
                    ctypes.c_void_p(b.data_ptr()),
                    ctypes.c_void_p(out.data_ptr()),
                    ctypes.c_int(B), ctypes.c_int(C), ctypes.c_int(HW),
                    ctypes.c_int(gn.num_groups), ctypes.c_float(gn.eps),
                    ctypes.c_int(1 if do_silu else 0),
                ])
                return out
    if emb is not None:
        x = x + emb
    y = gn(x)
    return F.silu(y) if do_silu else y


def hip_groupnorm_silu_bf16(x: torch.Tensor, gn: torch.nn.GroupNorm, do_silu: bool = True):
    if _HIP_MOD is not None and x.ndim == 4 and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous():
        with weight_bias_ctx(gn, x) as (w, b):
            out = hip_groupnorm_raw(x, w, b, gn.num_groups, gn.eps, do_silu=do_silu)
            if out is not None:
                return out
    y = gn(x)
    return F.silu(y) if do_silu else y


def hip_wan_vae_rmsnorm_silu(x: torch.Tensor, gamma: torch.Tensor, bias: torch.Tensor | None, scale: float, do_silu: bool = True) -> torch.Tensor | None:
    if _HIP_MOD is None or not x.is_cuda or not x.is_contiguous() or x.dtype not in (torch.bfloat16, torch.float16):
        return None
    if x.ndim not in (4, 5):
        return None
    N = x.shape[0]
    C = x.shape[1]
    S = x.numel() // (N * C)
    if (S & 7) != 0 or (x.data_ptr() & 15) != 0:
        return None
    g = gamma.reshape(C)
    if g.device != x.device or g.dtype != x.dtype:
        g = g.to(device=x.device, dtype=x.dtype)
    g = g.contiguous()
    b_ptr = 0
    if bias is not None:
        b = bias.reshape(C)
        if b.device != x.device or b.dtype != x.dtype:
            b = b.to(device=x.device, dtype=x.dtype)
        b = b.contiguous()
        b_ptr = b.data_ptr()
    out = torch.empty_like(x)
    tot_vec = N * (S >> 3)
    fn = "wan_vae_rmsnorm_silu_bf16" if x.dtype == torch.bfloat16 else "wan_vae_rmsnorm_silu_fp16"
    launch(fn, (tot_vec + 255) // 256, 256, [
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(g.data_ptr()),
        ctypes.c_void_p(b_ptr),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int(N), ctypes.c_int(C), ctypes.c_int(S),
        ctypes.c_float(scale), ctypes.c_int(1 if do_silu else 0),
    ])
    return out


def hip_adaln_bf16(x: torch.Tensor, mod: torch.Tensor, BT: int, HW: int, mod_stride: int = 3, eps: float = 1e-6) -> torch.Tensor:
    D = x.shape[-1]
    out = torch.empty_like(x)
    blk = ((D >> 3) + 31) // 32 * 32
    launch("fused_adaln_bf16", BT * HW, blk, [
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(mod.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int(BT), ctypes.c_int(HW), ctypes.c_int(D), ctypes.c_int(mod_stride), ctypes.c_float(eps),
    ])
    return out


def hip_gated_res_adaln_bf16(
    x: torch.Tensor,
    res: torch.Tensor,
    prev_mod: torch.Tensor,
    next_mod: torch.Tensor,
    BT: int,
    HW: int,
    next_stride: int = 3,
    eps: float = 1e-6,
    inplace_x: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    D = x.shape[-1]
    x_out = x if inplace_x else torch.empty_like(x)
    n_out = torch.empty_like(x)
    blk = ((D >> 3) + 31) // 32 * 32
    launch("fused_gated_res_adaln_bf16", BT * HW, blk, [
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(res.data_ptr()),
        ctypes.c_void_p(prev_mod.data_ptr()),
        ctypes.c_void_p(next_mod.data_ptr()),
        ctypes.c_void_p(x_out.data_ptr()),
        ctypes.c_void_p(n_out.data_ptr()),
        ctypes.c_int(BT), ctypes.c_int(HW), ctypes.c_int(D), ctypes.c_int(next_stride), ctypes.c_float(eps),
    ])
    return x_out, n_out


def hip_qkv_rms_rope_transpose_bf16(
    qkv: torch.Tensor,
    cos_tab: torch.Tensor,
    sin_tab: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    B: int,
    L: int,
    H: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_out = torch.empty((B, H, L, 128), dtype=torch.bfloat16, device=qkv.device)
    k_out = torch.empty((B, H, L, 128), dtype=torch.bfloat16, device=qkv.device)
    v_out = torch.empty((B, H, L, 128), dtype=torch.bfloat16, device=qkv.device)
    n_warps = B * L * H
    launch("fused_qkv_rms_rope_transpose_bf16", (n_warps + 7) // 8, 256, [
        ctypes.c_void_p(qkv.data_ptr()),
        ctypes.c_void_p(cos_tab.data_ptr()),
        ctypes.c_void_p(sin_tab.data_ptr()),
        ctypes.c_void_p(q_w.data_ptr()),
        ctypes.c_void_p(k_w.data_ptr()),
        ctypes.c_void_p(q_out.data_ptr()),
        ctypes.c_void_p(k_out.data_ptr()),
        ctypes.c_void_p(v_out.data_ptr()),
        ctypes.c_int(B), ctypes.c_int(L), ctypes.c_int(H), ctypes.c_float(eps),
    ])
    return q_out, k_out, v_out


def hip_qkv_sep_rms_rope_transpose_bf16(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    cos_tab: torch.Tensor,
    sin_tab: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    B: int,
    L: int,
    H: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_out = torch.empty((B, H, L, 128), dtype=torch.bfloat16, device=q_in.device)
    k_out = torch.empty((B, H, L, 128), dtype=torch.bfloat16, device=q_in.device)
    v_out = torch.empty((B, H, L, 128), dtype=torch.bfloat16, device=q_in.device)
    n_warps = B * L * H
    launch("fused_qkv_sep_rms_rope_transpose_bf16", (n_warps + 7) // 8, 256, [
        ctypes.c_void_p(q_in.data_ptr()),
        ctypes.c_void_p(k_in.data_ptr()),
        ctypes.c_void_p(v_in.data_ptr()),
        ctypes.c_void_p(cos_tab.data_ptr()),
        ctypes.c_void_p(sin_tab.data_ptr()),
        ctypes.c_void_p(q_w.data_ptr()),
        ctypes.c_void_p(k_w.data_ptr()),
        ctypes.c_void_p(q_out.data_ptr()),
        ctypes.c_void_p(k_out.data_ptr()),
        ctypes.c_void_p(v_out.data_ptr()),
        ctypes.c_int(B), ctypes.c_int(L), ctypes.c_int(H), ctypes.c_float(eps),
    ])
    return q_out, k_out, v_out


def hip_qnorm_transpose_bf16(
    q_in: torch.Tensor,
    q_w: torch.Tensor,
    B: int,
    L: int,
    H: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    q_out = torch.empty((B, H, L, 128), dtype=torch.bfloat16, device=q_in.device)
    n_warps = B * L * H
    launch("fused_qnorm_transpose_bf16", (n_warps + 7) // 8, 256, [
        ctypes.c_void_p(q_in.data_ptr()),
        ctypes.c_void_p(q_w.data_ptr()),
        ctypes.c_void_p(q_out.data_ptr()),
        ctypes.c_int(B), ctypes.c_int(L), ctypes.c_int(H), ctypes.c_float(eps),
    ])
    return q_out


# ============================================================================
# Shared aimdo / ComfyUI Unload Cleanup Hook
# ============================================================================

_UNLOAD_CALLBACKS: list = []
_UNLOAD_HOOKED = False


def register_unload_cleanup(owner, clear_fn) -> None:
    """Clears model-scoped GPU caches when ComfyUI unloads models (including aimdo /free)."""
    global _UNLOAD_HOOKED
    ref = weakref.ref(owner)
    _UNLOAD_CALLBACKS.append((ref, clear_fn))

    if _UNLOAD_HOOKED:
        return
    try:
        import comfy.model_management as mm
    except Exception:
        return

    def _run_cleanups():
        alive = []
        for r, fn in _UNLOAD_CALLBACKS:
            if r() is not None:
                try:
                    fn()
                except Exception:
                    pass
                alive.append((r, fn))
        _UNLOAD_CALLBACKS[:] = alive

    for name in ("unload_all_models", "soft_empty_cache"):
        orig = getattr(mm, name, None)
        if orig is None or getattr(orig, "_rocm_opt_unload_hooked", False):
            continue
        def _make_wrap(_orig, _name):
            def _wrapped(*args, **kwargs):
                if _name == "unload_all_models" or kwargs.get("force") or (args and args[0]):
                    _run_cleanups()
                return _orig(*args, **kwargs)
            _wrapped._rocm_opt_unload_hooked = True
            return _wrapped
        setattr(mm, name, _make_wrap(orig, name))
    _UNLOAD_HOOKED = True
