"""eka_moe_opt.py -- #3 Attack NB=2..4 MoE verify & spill bottlenecks on EKA-1 (H100):
  UNIDOT    : 1 unified dot_w_var for experts + direct dot_core<NB> for dense (kills 4x code bloat & spills)
  FUSED_GU  : 1=1-warp gate+up no __syncthreads(); 2=fused gate+up sharing xs SMEM loads (GRP=2)
  LPT_SORT  : sort unique experts uid[] descending by token multiplicity (nt=4,3,2,1)
  WSTEAL_MOE: dynamic atomicAdd work-stealing ONLY on MoE expGU/expD (not lm_head)
  LM_SPLIT  : move head_argmax to a separate cooperative eka_lm kernel (0 spill, LMG=8)
Run from this folder:   modal run eka_moe_opt.py
"""
import os

import modal

PROMPT_LEN = 1024
GEN_LEN = 1024
MAXPOS = 2112
VOL = modal.Volume.from_name("eka1", create_if_missing=True)
REPO_DIR = "/vol/repo"
OUT_DIR = "/vol/out"
mk_image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
            .pip_install("torch", index_url="https://download.pytorch.org/whl/cu129")
            .pip_install("ninja", "numpy", "safetensors")
            .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "9.0"}))
app = modal.App("eka1-opt-retry")

CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <vector>
#include <string>
namespace cg = cooperative_groups;

#define HID MK_HID
#define DIN MK_DIN
#define NH MK_NH
#define HP MK_HP
#define NS MK_NS
#define NG MK_NG
#define LAT MK_LAT
#define FF MK_FF
#define SFF MK_SFF
#define NE MK_NE
#define TOPK MK_TOPK
#define AH MK_AH
#define QLR MK_QLR
#define KVR MK_KVR
#define NOPE MK_NOPE
#define ROPE MK_ROPE
#define VD MK_VD
#define VOCAB MK_VOCAB
#define NLAYER MK_NLAYER
#define MAXPOS MK_MAXPOS
#define NB MK_NB
#define MLAFIX MK_MLAFIX
#define LAYERFN_EN MK_LAYERFN
#define WSTEAL MK_WSTEAL
#define MR2 MK_MR2
#define UNIDOT MK_UNIDOT
#define FUSED_GU MK_FUSED_GU
#define LPT_SORT MK_LPT_SORT
#define WSTEAL_MOE MK_WSTEAL_MOE
#define LM_SPLIT MK_LM_SPLIT
#define NTH 512
#define NWARP (NTH / 32)
#define NCONV (DIN + 2 * NG * NS)
#define NIN (DIN + NCONV + NH)
#define GS (DIN / NG)
#define CW 4
#define QHD (NOPE + ROPE)
#define CST (KVR + 2)
#define KST (ROPE + 1)
#define ACH 32
#define UMAX (NB * TOPK)
#define NIT ((MAXPOS + ACH - 1) / ACH)
#define NEG_INF __int_as_float(0xff800000)
#define SMF_ATT (AH * KVR + AH * ROPE + ACH * KST + (ACH * CST) / 2 + 64)
#define SMF_GEMV (NB * (DIN > TOPK * FF ? DIN : TOPK * FF) + 64)
#define SMF (SMF_ATT > SMF_GEMV ? SMF_ATT : SMF_GEMV)
#define SMF_MOE2 (NB * (LAT + SFF) + 64)
#define SMFT (SMF > SMF_MOE2 ? SMF : SMF_MOE2)
#define SMB (SMFT * 4)
typedef __nv_bfloat16 bf16;
typedef int8_t wq;
#define WPAD 16
#if MK_LAYERFN
#define LAYERFN __device__ __noinline__
#else
#define LAYERFN __device__ __forceinline__
#endif
static_assert(NS == 128 && GS == NTH && NH % NG == 0 && NE == 128 && TOPK <= 32 && NB >= 1 && NB <= 4, "layout");
static_assert(AH % NWARP == 0 && ROPE == 64 && KVR % 64 == 0 && NTH == 2 * KVR, "attention mapping");
static_assert(MK_HID % 16 == 0 && (MK_NH * MK_HP) % 16 == 0 && MK_LAT % 16 == 0 && MK_FF % 16 == 0 && MK_SFF % 16 == 0 &&
              MK_QLR % 16 == 0 && MK_KVR % 16 == 0 && (MK_AH * MK_VD) % 16 == 0 && MK_NH * MK_HP <= 4096 &&
              MK_AH * MK_VD <= 4096, "W8 rows: whole 16-byte chunks, at most 4,096 weights");

__device__ __forceinline__ const wq* wrow(const void* base, size_t r, int K) {
  return reinterpret_cast<const wq*>(reinterpret_cast<const char*>(base) + r * ((size_t)K + WPAD));
}
__device__ __forceinline__ float b2f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 f2b(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ float rndb(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float ldb(const bf16* p) {
  return __bfloat162float(__ushort_as_bfloat16(__ldcg(reinterpret_cast<const unsigned short*>(p))));
}
__device__ __forceinline__ float2 u2f2(unsigned int w) {
  return make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ float block_sum(float v, float* red) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) red[w] = v;
  __syncthreads();
  if (w == 0) {
    float t = (lane < NWARP) ? red[lane] : 0.f;
    t = warp_sum(t);
    if (lane == 0) red[NWARP] = t;
  }
  __syncthreads();
  return red[NWARP];
}
__device__ __forceinline__ void unpack8(const uint4& u, float* f) {
  const float2 a = u2f2(u.x), b = u2f2(u.y), c = u2f2(u.z), d = u2f2(u.w);
  f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y; f[4] = c.x; f[5] = c.y; f[6] = d.x; f[7] = d.y;
}
template <int N>
__device__ __forceinline__ void rmsN(const bf16* src, const bf16* w, float* dst, float eps, float* red) {
  static_assert(N % 8 == 0, "rmsN");
  constexpr int C = N / 8, IT = (C + NTH - 1) / NTH;
  const uint4* s4 = reinterpret_cast<const uint4*>(src);
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  uint4 u[IT], wv[IT];
  #pragma unroll
  for (int j = 0; j < IT; ++j) {
    const int c = threadIdx.x + j * NTH;
    if (c < C) { u[j] = __ldcg(s4 + c); wv[j] = __ldg(w4 + c); }
  }
  float ss = 0.f;
  #pragma unroll
  for (int j = 0; j < IT; ++j) {
    const int c = threadIdx.x + j * NTH;
    if (c < C) {
      float f[8];
      unpack8(u[j], f);
      #pragma unroll
      for (int k = 0; k < 8; ++k) ss += f[k] * f[k];
    }
  }
  ss = block_sum(ss, red);
  const float r = rsqrtf(ss / (float)N + eps);
  #pragma unroll
  for (int j = 0; j < IT; ++j) {
    const int c = threadIdx.x + j * NTH;
    if (c < C) {
      float f[8], g[8];
      unpack8(u[j], f);
      unpack8(wv[j], g);
      #pragma unroll
      for (int k = 0; k < 8; ++k) dst[c * 8 + k] = rndb(f[k] * r * g[k]);
    }
  }
  __syncthreads();
}
template <int N>
__device__ __forceinline__ void stageN(const bf16* src, float* dst) {
  static_assert(N % 8 == 0, "stageN");
  constexpr int C = N / 8, IT = (C + NTH - 1) / NTH;
  const uint4* s4 = reinterpret_cast<const uint4*>(src);
  uint4 u[IT];
  #pragma unroll
  for (int j = 0; j < IT; ++j) {
    const int c = threadIdx.x + j * NTH;
    if (c < C) u[j] = __ldcg(s4 + c);
  }
  #pragma unroll
  for (int j = 0; j < IT; ++j) {
    const int c = threadIdx.x + j * NTH;
    if (c < C) {
      float f[8];
      unpack8(u[j], f);
      *reinterpret_cast<float4*>(dst + c * 8) = make_float4(f[0], f[1], f[2], f[3]);
      *reinterpret_cast<float4*>(dst + c * 8 + 4) = make_float4(f[4], f[5], f[6], f[7]);
    }
  }
}
__device__ __forceinline__ uint4 ldw(const uint4* p) {
  uint4 r;
  unsigned long long pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
  return r;
}
template <int NT>
__device__ __forceinline__ void fma16s(const uint4& u, const float* x0, const float* x1, const float* x2,
                                       const float* x3, int off, int r,
                                       float& a0, float& a1, float& b0, float& b1,
                                       float& c0, float& c1, float& d0, float& d1) {
  uint4 v = u;
  if (r & 1) v = make_uint4(v.y, v.z, v.w, v.x);
  if (r & 2) v = make_uint4(v.z, v.w, v.x, v.y);
  const unsigned ws[4] = {v.x, v.y, v.z, v.w};
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const unsigned w = ws[q] ^ 0x80808080u;
    const float f0 = __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7540)) - 8388736.f;
    const float f1 = __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7541)) - 8388736.f;
    const float f2 = __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7542)) - 8388736.f;
    const float f3 = __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7543)) - 8388736.f;
    const int idx = (r + q) & 3;
    const float4 y0 = reinterpret_cast<const float4*>(x0 + off)[idx];
    a0 = fmaf(f0, y0.x, a0); a1 = fmaf(f1, y0.y, a1);
    a0 = fmaf(f2, y0.z, a0); a1 = fmaf(f3, y0.w, a1);
    if constexpr (NT >= 2) {
      const float4 y1 = reinterpret_cast<const float4*>(x1 + off)[idx];
      b0 = fmaf(f0, y1.x, b0); b1 = fmaf(f1, y1.y, b1);
      b0 = fmaf(f2, y1.z, b0); b1 = fmaf(f3, y1.w, b1);
    }
    if constexpr (NT >= 3) {
      const float4 y2 = reinterpret_cast<const float4*>(x2 + off)[idx];
      c0 = fmaf(f0, y2.x, c0); c1 = fmaf(f1, y2.y, c1);
      c0 = fmaf(f2, y2.z, c0); c1 = fmaf(f3, y2.w, c1);
    }
    if constexpr (NT >= 4) {
      const float4 y3 = reinterpret_cast<const float4*>(x3 + off)[idx];
      d0 = fmaf(f0, y3.x, d0); d1 = fmaf(f1, y3.y, d1);
      d0 = fmaf(f2, y3.z, d0); d1 = fmaf(f3, y3.w, d1);
    }
  }
}
template <int NT, int GRP>
__device__ __forceinline__ void dot_core(const wq* __restrict__ w, const float* x0, const float* x1,
                                         const float* x2, const float* x3, int k0, int k1, int lane,
                                         int K, float& r0, float& r1, float& r2, float& r3) {
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f, c0 = 0.f, c1 = 0.f, d0 = 0.f, d1 = 0.f;
  const int r = (((k0 >> 4) + lane) >> 1) & 3;
  constexpr int MAXI = 12;
  const int c0_ = (k0 >> 4) + lane, ce = k1 >> 4;
  if (ce - (k0 >> 4) > 32 * MAXI) __trap();
  #pragma unroll
  for (int g0 = 0; g0 < MAXI; g0 += GRP) {
    uint4 u[GRP];
    #pragma unroll
    for (int i = 0; i < GRP; ++i) if (c0_ + 32 * (g0 + i) < ce) u[i] = ldw(w4 + c0_ + 32 * (g0 + i));
    #pragma unroll
    for (int i = 0; i < GRP; ++i) {
      const int c = c0_ + 32 * (g0 + i);
      if (c < ce) fma16s<NT>(u[i], x0, x1, x2, x3, c * 16, r, a0, a1, b0, b1, c0, c1, d0, d1);
    }
  }
  const float s = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(w) + K));
  r0 = warp_sum(a0 + a1) * s;
  if constexpr (NT >= 2) r1 = warp_sum(b0 + b1) * s;
  if constexpr (NT >= 3) r2 = warp_sum(c0 + c1) * s;
  if constexpr (NT >= 4) r3 = warp_sum(d0 + d1) * s;
}
template <int GRP = MK_DGRP>
__device__ __forceinline__ void dot_wn(const wq* __restrict__ w, const float* const* xb, const bool* use, int k0, int k1,
                                       int lane, int K, float* res) {
  if constexpr (NB == 1) {
    float t1, t2, t3;
    if (use[0]) dot_core<1, GRP>(w, xb[0], xb[0], xb[0], xb[0], k0, k1, lane, K, res[0], t1, t2, t3);
  } else {
    const float* x0 = nullptr;
    const float* x1 = nullptr;
    const float* x2 = nullptr;
    const float* x3 = nullptr;
    int nt = 0;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      if (use[b]) {
        if (nt == 0) x0 = xb[b];
        else if (nt == 1) x1 = xb[b];
        else if (nt == 2) x2 = xb[b];
        else x3 = xb[b];
        ++nt;
      }
    }
    if (nt == 0) return;
    float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
    if (nt == 1) dot_core<1, GRP>(w, x0, x0, x0, x0, k0, k1, lane, K, r0, r1, r2, r3);
    else if (nt == 2) dot_core<2, GRP>(w, x0, x1, x0, x0, k0, k1, lane, K, r0, r1, r2, r3);
    else if constexpr (NB >= 3) {
      if (nt == 3) dot_core<3, GRP>(w, x0, x1, x2, x0, k0, k1, lane, K, r0, r1, r2, r3);
      else if constexpr (NB >= 4) { if (nt == 4) dot_core<4, GRP>(w, x0, x1, x2, x3, k0, k1, lane, K, r0, r1, r2, r3); }
    }
    int p = 0;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      if (use[b]) {
        res[b] = (p == 0) ? r0 : (p == 1) ? r1 : (p == 2) ? r2 : r3;
        ++p;
      }
    }
  }
}
#if UNIDOT
template <int GRP = MK_DGRP>
__device__ __forceinline__ void dot_w_var(const wq* __restrict__ w, const float* const* xb, const bool* use, int k0, int k1,
                                          int lane, int K, float* res) {
  if constexpr (NB == 1) {
    float t1, t2, t3;
    if (use[0]) dot_core<1, GRP>(w, xb[0], xb[0], xb[0], xb[0], k0, k1, lane, K, res[0], t1, t2, t3);
  } else {
    const float* x0 = nullptr; const float* x1 = nullptr; const float* x2 = nullptr; const float* x3 = nullptr;
    int nt = 0;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      if (use[b]) {
        if (nt == 0) x0 = xb[b]; else if (nt == 1) x1 = xb[b]; else if (nt == 2) x2 = xb[b]; else x3 = xb[b];
        ++nt;
      }
    }
    if (nt == 0) return;
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f, c0 = 0.f, c1 = 0.f, d0 = 0.f, d1 = 0.f;
    const int r = (((k0 >> 4) + lane) >> 1) & 3;
    constexpr int MAXI = 12;
    const int c0_ = (k0 >> 4) + lane, ce = k1 >> 4;
    #pragma unroll
    for (int g0 = 0; g0 < MAXI; g0 += GRP) {
      uint4 u[GRP];
      #pragma unroll
      for (int i = 0; i < GRP; ++i) if (c0_ + 32 * (g0 + i) < ce) u[i] = ldw(w4 + c0_ + 32 * (g0 + i));
      #pragma unroll
      for (int i = 0; i < GRP; ++i) {
        const int c = c0_ + 32 * (g0 + i);
        if (c < ce) {
          uint4 v = u[i];
          if (r & 1) v = make_uint4(v.y, v.z, v.w, v.x);
          if (r & 2) v = make_uint4(v.z, v.w, v.x, v.y);
          const unsigned ws[4] = {v.x, v.y, v.z, v.w};
          const int off = c * 16;
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            const unsigned wq_ = ws[q] ^ 0x80808080u;
            const float f0 = __uint_as_float(__byte_perm(wq_, 0x4B000000u, 0x7540)) - 8388736.f;
            const float f1 = __uint_as_float(__byte_perm(wq_, 0x4B000000u, 0x7541)) - 8388736.f;
            const float f2 = __uint_as_float(__byte_perm(wq_, 0x4B000000u, 0x7542)) - 8388736.f;
            const float f3 = __uint_as_float(__byte_perm(wq_, 0x4B000000u, 0x7543)) - 8388736.f;
            const int idx = (r + q) & 3;
            const float4 y0 = reinterpret_cast<const float4*>(x0 + off)[idx];
            a0 = fmaf(f0, y0.x, a0); a1 = fmaf(f1, y0.y, a1);
            a0 = fmaf(f2, y0.z, a0); a1 = fmaf(f3, y0.w, a1);
            if (nt >= 2) {
              const float4 y1 = reinterpret_cast<const float4*>(x1 + off)[idx];
              b0 = fmaf(f0, y1.x, b0); b1 = fmaf(f1, y1.y, b1);
              b0 = fmaf(f2, y1.z, b0); b1 = fmaf(f3, y1.w, b1);
            }
            if constexpr (NB >= 3) if (nt >= 3) {
              const float4 y2 = reinterpret_cast<const float4*>(x2 + off)[idx];
              c0 = fmaf(f0, y2.x, c0); c1 = fmaf(f1, y2.y, c1);
              c0 = fmaf(f2, y2.z, c0); c1 = fmaf(f3, y2.w, c1);
            }
            if constexpr (NB >= 4) if (nt >= 4) {
              const float4 y3 = reinterpret_cast<const float4*>(x3 + off)[idx];
              d0 = fmaf(f0, y3.x, d0); d1 = fmaf(f1, y3.y, d1);
              d0 = fmaf(f2, y3.z, d0); d1 = fmaf(f3, y3.w, d1);
            }
          }
        }
      }
    }
    const float s = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(w) + K));
    const float r0 = warp_sum(a0 + a1) * s;
    const float r1 = (nt >= 2) ? warp_sum(b0 + b1) * s : 0.f;
    const float r2 = (NB >= 3 && nt >= 3) ? warp_sum(c0 + c1) * s : 0.f;
    const float r3 = (NB >= 4 && nt >= 4) ? warp_sum(d0 + d1) * s : 0.f;
    int p = 0;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      if (use[b]) { res[b] = (p == 0) ? r0 : (p == 1) ? r1 : (p == 2) ? r2 : r3; ++p; }
    }
  }
}
#endif
#if FUSED_GU == 2
template <bool VAR, int GRP2 = 2>
__device__ __forceinline__ void dot_gu_var(const wq* __restrict__ wg, const wq* __restrict__ wu,
                                           const float* const* xb, const bool* use, int k0, int k1,
                                           int lane, int K, float* rg, float* ru) {
  const float* x0 = xb[0]; const float* x1 = nullptr; const float* x2 = nullptr; const float* x3 = nullptr;
  int nt = 0;
  if constexpr (!VAR) {
    nt = NB;
    if constexpr (NB >= 2) x1 = xb[1];
    if constexpr (NB >= 3) x2 = xb[2];
    if constexpr (NB >= 4) x3 = xb[3];
  } else {
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      if (use[b]) {
        if (nt == 0) x0 = xb[b]; else if (nt == 1) x1 = xb[b]; else if (nt == 2) x2 = xb[b]; else x3 = xb[b];
        ++nt;
      }
    }
    if (nt == 0) return;
  }
  const uint4* w4g = reinterpret_cast<const uint4*>(wg);
  const uint4* w4u = reinterpret_cast<const uint4*>(wu);
  float ga0 = 0.f, ga1 = 0.f, gb0 = 0.f, gb1 = 0.f, gc0 = 0.f, gc1 = 0.f, gd0 = 0.f, gd1 = 0.f;
  float ua0 = 0.f, ua1 = 0.f, ub0 = 0.f, ub1 = 0.f, uc0 = 0.f, uc1 = 0.f, ud0 = 0.f, ud1 = 0.f;
  const int r = (((k0 >> 4) + lane) >> 1) & 3;
  constexpr int MAXI = 12;
  const int c0_ = (k0 >> 4) + lane, ce = k1 >> 4;
  #pragma unroll
  for (int g0 = 0; g0 < MAXI; g0 += GRP2) {
    uint4 ug[GRP2], uu[GRP2];
    #pragma unroll
    for (int i = 0; i < GRP2; ++i) if (c0_ + 32 * (g0 + i) < ce) {
      ug[i] = ldw(w4g + c0_ + 32 * (g0 + i));
      uu[i] = ldw(w4u + c0_ + 32 * (g0 + i));
    }
    #pragma unroll
    for (int i = 0; i < GRP2; ++i) {
      const int c = c0_ + 32 * (g0 + i);
      if (c < ce) {
        uint4 vg = ug[i], vu = uu[i];
        if (r & 1) { vg = make_uint4(vg.y, vg.z, vg.w, vg.x); vu = make_uint4(vu.y, vu.z, vu.w, vu.x); }
        if (r & 2) { vg = make_uint4(vg.z, vg.w, vg.x, vg.y); vu = make_uint4(vu.z, vu.w, vu.x, vu.y); }
        const unsigned wsg[4] = {vg.x, vg.y, vg.z, vg.w}, wsu[4] = {vu.x, vu.y, vu.z, vu.w};
        const int off = c * 16;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int idx = (r + q) & 3;
          const unsigned mg = wsg[q] ^ 0x80808080u, mu = wsu[q] ^ 0x80808080u;
          const float gf0 = __uint_as_float(__byte_perm(mg, 0x4B000000u, 0x7540)) - 8388736.f;
          const float gf1 = __uint_as_float(__byte_perm(mg, 0x4B000000u, 0x7541)) - 8388736.f;
          const float gf2 = __uint_as_float(__byte_perm(mg, 0x4B000000u, 0x7542)) - 8388736.f;
          const float gf3 = __uint_as_float(__byte_perm(mg, 0x4B000000u, 0x7543)) - 8388736.f;
          const float uf0 = __uint_as_float(__byte_perm(mu, 0x4B000000u, 0x7540)) - 8388736.f;
          const float uf1 = __uint_as_float(__byte_perm(mu, 0x4B000000u, 0x7541)) - 8388736.f;
          const float uf2 = __uint_as_float(__byte_perm(mu, 0x4B000000u, 0x7542)) - 8388736.f;
          const float uf3 = __uint_as_float(__byte_perm(mu, 0x4B000000u, 0x7543)) - 8388736.f;
          const float4 y0 = reinterpret_cast<const float4*>(x0 + off)[idx];
          ga0 = fmaf(gf0, y0.x, ga0); ga1 = fmaf(gf1, y0.y, ga1); ga0 = fmaf(gf2, y0.z, ga0); ga1 = fmaf(gf3, y0.w, ga1);
          ua0 = fmaf(uf0, y0.x, ua0); ua1 = fmaf(uf1, y0.y, ua1); ua0 = fmaf(uf2, y0.z, ua0); ua1 = fmaf(uf3, y0.w, ua1);
          if (nt >= 2) {
            const float4 y1 = reinterpret_cast<const float4*>(x1 + off)[idx];
            gb0 = fmaf(gf0, y1.x, gb0); gb1 = fmaf(gf1, y1.y, gb1); gb0 = fmaf(gf2, y1.z, gb0); gb1 = fmaf(gf3, y1.w, gb1);
            ub0 = fmaf(uf0, y1.x, ub0); ub1 = fmaf(uf1, y1.y, ub1); ub0 = fmaf(uf2, y1.z, ub0); ub1 = fmaf(uf3, y1.w, ub1);
          }
          if constexpr (NB >= 3) if (nt >= 3) {
            const float4 y2 = reinterpret_cast<const float4*>(x2 + off)[idx];
            gc0 = fmaf(gf0, y2.x, gc0); gc1 = fmaf(gf1, y2.y, gc1); gc0 = fmaf(gf2, y2.z, gc0); gc1 = fmaf(gf3, y2.w, gc1);
            uc0 = fmaf(uf0, y2.x, uc0); uc1 = fmaf(uf1, y2.y, uc1); uc0 = fmaf(uf2, y2.z, uc0); uc1 = fmaf(uf3, y2.w, uc1);
          }
          if constexpr (NB >= 4) if (nt >= 4) {
            const float4 y3 = reinterpret_cast<const float4*>(x3 + off)[idx];
            gd0 = fmaf(gf0, y3.x, gd0); gd1 = fmaf(gf1, y3.y, gd1); gd0 = fmaf(gf2, y3.z, gd0); gd1 = fmaf(gf3, y3.w, gd1);
            ud0 = fmaf(uf0, y3.x, ud0); ud1 = fmaf(uf1, y3.y, ud1); ud0 = fmaf(uf2, y3.z, ud0); ud1 = fmaf(uf3, y3.w, ud1);
          }
        }
      }
    }
  }
  const float sg = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(wg) + K));
  const float su = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(wu) + K));
  const float g0_ = warp_sum(ga0 + ga1) * sg, u0_ = warp_sum(ua0 + ua1) * su;
  const float g1_ = (nt >= 2) ? warp_sum(gb0 + gb1) * sg : 0.f, u1_ = (nt >= 2) ? warp_sum(ub0 + ub1) * su : 0.f;
  const float g2_ = (NB >= 3 && nt >= 3) ? warp_sum(gc0 + gc1) * sg : 0.f, u2_ = (NB >= 3 && nt >= 3) ? warp_sum(uc0 + uc1) * su : 0.f;
  const float g3_ = (NB >= 4 && nt >= 4) ? warp_sum(gd0 + gd1) * sg : 0.f, u3_ = (NB >= 4 && nt >= 4) ? warp_sum(ud0 + ud1) * su : 0.f;
  if constexpr (!VAR) {
    rg[0] = g0_; ru[0] = u0_;
    if constexpr (NB >= 2) { rg[1] = g1_; ru[1] = u1_; }
    if constexpr (NB >= 3) { rg[2] = g2_; ru[2] = u2_; }
    if constexpr (NB >= 4) { rg[3] = g3_; ru[3] = u3_; }
  } else {
    int p = 0;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      if (use[b]) {
        rg[b] = (p == 0) ? g0_ : (p == 1) ? g1_ : (p == 2) ? g2_ : g3_;
        ru[b] = (p == 0) ? u0_ : (p == 1) ? u1_ : (p == 2) ? u2_ : u3_;
        ++p;
      }
    }
  }
}
#endif
#if MR2
// Spill-free 2-row-per-warp W8 dot for short-K NR=1 GEMVs (K <= 2048 -> <= 4 chunks/lane):
// loads both rows' chunks into u0[MC], u1[MC] before math so 2 rows' DRAM latency overlaps.
template <int MC, int NT>
__device__ __forceinline__ void dot2_core(const wq* __restrict__ w0, const wq* __restrict__ w1, bool v1,
                                          const float* xa0, const float* xa1, const float* xb0, const float* xb1,
                                          int lane, int K, float& ra0, float& ra1, float& rb0, float& rb1) {
  const uint4* p0 = reinterpret_cast<const uint4*>(w0);
  const uint4* p1 = reinterpret_cast<const uint4*>(w1);
  const int ce = K >> 4, r = (lane >> 1) & 3;
  uint4 u0[MC], u1[MC];
  #pragma unroll
  for (int i = 0; i < MC; ++i) {
    const int c = lane + 32 * i;
    if (c < ce) {
      u0[i] = ldw(p0 + c);
      if (v1) u1[i] = ldw(p1 + c);
    }
  }
  float aa0 = 0.f, aa1 = 0.f, ab0 = 0.f, ab1 = 0.f;
  float ba0 = 0.f, ba1 = 0.f, bb0 = 0.f, bb1 = 0.f;
  #pragma unroll
  for (int i = 0; i < MC; ++i) {
    const int c = lane + 32 * i;
    if (c < ce) {
      float z0 = 0.f, z1 = 0.f;
      fma16s<NT>(u0[i], xa0, xa1, xa0, xa0, c * 16, r, aa0, aa1, ab0, ab1, z0, z1, z0, z1);
      if (v1) fma16s<NT>(u1[i], xb0, xb1, xb0, xb0, c * 16, r, ba0, ba1, bb0, bb1, z0, z1, z0, z1);
    }
  }
  const float s0 = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(w0) + K));
  ra0 = warp_sum(aa0 + aa1) * s0;
  if constexpr (NT >= 2) ra1 = warp_sum(ab0 + ab1) * s0;
  if (v1) {
    const float s1 = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(w1) + K));
    rb0 = warp_sum(ba0 + ba1) * s1;
    if constexpr (NT >= 2) rb1 = warp_sum(bb0 + bb1) * s1;
  }
}
template <int MC, class RP, class EP>
__device__ __forceinline__ void gemv_mr2_body(int r0, int r1, int K, const float* xs, int xstr, const RP& rp,
                                              const EP& ep, int* wq_ptr) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int GW = gridDim.x * NWARP;
  const int T = r1 - r0;
  __shared__ int sbase;
  for (int iter = 0; ; ++iter) {
    int base;
    if (WSTEAL && wq_ptr != nullptr) {
      if (threadIdx.x == 0) sbase = atomicAdd(wq_ptr, 2 * NWARP);
      __syncthreads();
      base = sbase;
      if (base >= T) break;
    } else {
      base = blockIdx.x * 2 * NWARP + iter * 2 * GW;
      if (base >= T) break;
    }
    const int task = base + 2 * warp;
    if (task < T) {
      const int row0 = r0 + task, row1 = r0 + task + 1;
      const bool v1 = (task + 1) < T;
      if constexpr (NB == 1) {
        const int o0 = rp.xo(row0, 0), o1 = v1 ? rp.xo(row1, 0) : -1;
        const bool u0_ok = o0 >= 0, u1_ok = v1 && o1 >= 0;
        if (u0_ok || u1_ok) {
          float ra0 = 0.f, ra1 = 0.f, rb0 = 0.f, rb1 = 0.f;
          const wq* w0 = reinterpret_cast<const wq*>(rp.w(u0_ok ? row0 : row1, 0));
          const wq* w1 = reinterpret_cast<const wq*>(rp.w(u1_ok ? row1 : row0, 0));
          const float* xa = xs + (u0_ok ? o0 : o1);
          const float* xb = xs + (u1_ok ? o1 : o0);
          dot2_core<MC, 1>(w0, w1, u0_ok && u1_ok, xa, xa, xb, xb, lane, K, ra0, ra1, rb0, rb1);
          if (lane == 0) {
            if (u0_ok) ep(row0, &ra0, 0);
            if (u1_ok) { const float v = u0_ok ? rb0 : ra0; ep(row1, &v, 0); }
          }
        }
      } else if constexpr (NB == 2) {
        const int o0a = rp.xo(row0, 0), o0b = rp.xo(row0, 1);
        const int o1a = v1 ? rp.xo(row1, 0) : -1, o1b = v1 ? rp.xo(row1, 1) : -1;
        if (o0a >= 0 && o0b >= 0 && v1 && o1a >= 0 && o1b >= 0) {
          float ra0 = 0.f, ra1 = 0.f, rb0 = 0.f, rb1 = 0.f;
          dot2_core<MC, 2>(reinterpret_cast<const wq*>(rp.w(row0, 0)), reinterpret_cast<const wq*>(rp.w(row1, 0)),
                           true, xs + o0a, xs + xstr + o0b, xs + o1a, xs + xstr + o1b, lane, K, ra0, ra1, rb0, rb1);
          if (lane == 0) { ep(row0, &ra0, 0); ep(row0, &ra1, 1); ep(row1, &rb0, 0); ep(row1, &rb1, 1); }
        } else {
          const int rows[2] = {row0, row1};
          for (int m = 0; m < (v1 ? 2 : 1); ++m) {
            const int rw = rows[m];
            const int oa = rp.xo(rw, 0), ob = rp.xo(rw, 1);
            const bool use[2] = {oa >= 0, ob >= 0};
            const float* xb[2] = {xs + (oa < 0 ? 0 : oa), xs + xstr + (ob < 0 ? 0 : ob)};
            float acc[2] = {0.f, 0.f};
            dot_wn(reinterpret_cast<const wq*>(rp.w(rw, 0)), xb, use, 0, K, lane, K, acc);
            if (lane == 0) { if (use[0]) ep(rw, &acc[0], 0); if (use[1]) ep(rw, &acc[1], 1); }
          }
        }
      }
    }
  }
}
#endif
__device__ __forceinline__ float dot_f32(const float* __restrict__ w, const float* __restrict__ xs,
                                        int k0, int k1, int lane) {
  const float4* w4 = reinterpret_cast<const float4*>(w);
  float a0 = 0.f;
  for (int c = (k0 >> 2) + lane; c < (k1 >> 2); c += 32) {
    const float4 u = __ldg(w4 + c);
    const float4 x = *reinterpret_cast<const float4*>(xs + c * 4);
    a0 = fmaf(u.x, x.x, a0); a0 = fmaf(u.y, x.y, a0); a0 = fmaf(u.z, x.z, a0); a0 = fmaf(u.w, x.w, a0);
  }
  return warp_sum(a0);
}
__device__ __forceinline__ int pick_split(int R, int K, int GW) {
  int best = 1;
  for (int s = 2; s <= NWARP; s <<= 1) {
    if (R * s > GW || K % (16 * s) != 0 || K / s < 256) break;
    best = s;
  }
  return best;
}
template <bool VAR, class RP, class EP>
__device__ __forceinline__ void gemv_pair(int r0, int r1, int K, const float* xs, int xstr, const RP& rp,
                                          const EP& ep, float* part, int* wq_ptr) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int GW = gridDim.x * NWARP;
  if constexpr (FUSED_GU > 0) {
    const int T = r1 - r0;
    __shared__ int sbase;
    for (int iter = 0; ; ++iter) {
      int base;
      if ((WSTEAL || WSTEAL_MOE) && wq_ptr != nullptr) {
        if (threadIdx.x == 0) sbase = atomicAdd(wq_ptr, NWARP);
        __syncthreads();
        base = sbase;
        if (base >= T) break;
      } else {
        base = blockIdx.x * NWARP + iter * GW;
        if (base >= T) break;
      }
      const int task = base + warp;
      const bool ok = task < T;
      const int row = r0 + (ok ? task : 0);
      float g[NB], u[NB];
      bool use[NB];
      const float* xb[NB];
      #pragma unroll
      for (int b = 0; b < NB; ++b) {
        const int o = ok ? rp.xo(row, b) : -1;
        use[b] = !VAR || (o >= 0);
        xb[b] = xs + b * xstr + (o < 0 ? 0 : o);
        g[b] = 0.f; u[b] = 0.f;
      }
      if (ok) {
#if FUSED_GU == 2
        dot_gu_var<VAR>(reinterpret_cast<const wq*>(rp.w(row, 0)), reinterpret_cast<const wq*>(rp.w(row, 1)),
                        xb, use, 0, K, lane, K, g, u);
#else
#if UNIDOT
        if constexpr (VAR) {
          dot_w_var(reinterpret_cast<const wq*>(rp.w(row, 0)), xb, use, 0, K, lane, K, g);
          dot_w_var(reinterpret_cast<const wq*>(rp.w(row, 1)), xb, use, 0, K, lane, K, u);
        } else {
          dot_wn(reinterpret_cast<const wq*>(rp.w(row, 0)), xb, use, 0, K, lane, K, g);
          dot_wn(reinterpret_cast<const wq*>(rp.w(row, 1)), xb, use, 0, K, lane, K, u);
        }
#else
        dot_wn(reinterpret_cast<const wq*>(rp.w(row, 0)), xb, use, 0, K, lane, K, g);
        dot_wn(reinterpret_cast<const wq*>(rp.w(row, 1)), xb, use, 0, K, lane, K, u);
#endif
#endif
      }
      if (ok && lane == 0) {
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
          if (!use[b]) continue;
          const float a[2] = {g[b], u[b]};
          ep(row, a, b);
        }
      }
    }
    return;
  }
  const int T = (r1 - r0) * 2;
  __shared__ int sbase;
  for (int iter = 0; ; ++iter) {
    int base;
    if ((WSTEAL || WSTEAL_MOE) && wq_ptr != nullptr) {
      if (threadIdx.x == 0) sbase = atomicAdd(wq_ptr, NWARP);
      __syncthreads();
      base = sbase;
      if (base >= T) break;
    } else {
      base = blockIdx.x * NWARP + iter * GW;
      if (base >= T) break;
    }
    const int task = base + warp;
    const bool ok = task < T;
    const int row = r0 + (ok ? task / 2 : 0), j = task & 1;
    float acc[NB];
    bool use[NB];
    const float* xb[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int o = ok ? rp.xo(row, b) : -1;
      use[b] = !VAR || (o >= 0);
      xb[b] = xs + b * xstr + (o < 0 ? 0 : o);
      acc[b] = 0.f;
    }
    if (ok) {
#if UNIDOT
      if constexpr (VAR) dot_w_var(reinterpret_cast<const wq*>(rp.w(row, j)), xb, use, 0, K, lane, K, acc);
      else dot_wn(reinterpret_cast<const wq*>(rp.w(row, j)), xb, use, 0, K, lane, K, acc);
#else
      dot_wn(reinterpret_cast<const wq*>(rp.w(row, j)), xb, use, 0, K, lane, K, acc);
#endif
    }
    if (lane == 0) {
      #pragma unroll
      for (int b = 0; b < NB; ++b) part[warp * NB + b] = acc[b];
    }
    __syncthreads();
    if (ok && j == 0 && lane == 0) {
      #pragma unroll
      for (int b = 0; b < NB; ++b) {
        if (!use[b]) continue;
        const float a[2] = {part[warp * NB + b], part[(warp + 1) * NB + b]};
        ep(row, a, b);
      }
    }
    __syncthreads();
  }
}
__device__ __forceinline__ int full_rows(int R, int GW) { return (R >= GW) ? (R / GW) * GW : 0; }

template <int NR, bool WF32, bool VAR = false, class RP, class EP>
__device__ __forceinline__ void gemv_range(int r0, int r1, int S, int K, const float* xs, int xstr, const RP& rp,
                                           const EP& ep, float* part, int* wq_ptr) {
#if MK_PSPLIT
  if constexpr (NR == 2 && !WF32) {
    if (S == 1) { gemv_pair<VAR>(r0, r1, K, xs, xstr, rp, ep, part, wq_ptr); return; }
  }
#endif
#if MR2
  if constexpr (NR == 1 && !WF32 && NB <= 2) {
    if (S == 1 && K <= 2048) {
      const int ch = ((K >> 4) + 31) >> 5;
      if (ch <= 2) gemv_mr2_body<2>(r0, r1, K, xs, xstr, rp, ep, wq_ptr);
      else gemv_mr2_body<4>(r0, r1, K, xs, xstr, rp, ep, wq_ptr);
      return;
    }
  }
#endif
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int GW = gridDim.x * NWARP;
  const int T = (r1 - r0) * S, kl = K / S;
  __shared__ int sbase;
  for (int iter = 0; ; ++iter) {
    int base;
    if ((WSTEAL || WSTEAL_MOE) && wq_ptr != nullptr && S == 1) {
      if (threadIdx.x == 0) sbase = atomicAdd(wq_ptr, NWARP);
      __syncthreads();
      base = sbase;
      if (base >= T) break;
    } else {
      base = blockIdx.x * NWARP + iter * GW;
      if (base >= T) break;
    }
    const int task = base + warp;
    const bool ok = task < T;
    const int row = r0 + (ok ? task / S : 0), k0 = (task % S) * kl;
    float acc[NR][NB];
    bool use[NB];
    const float* xb[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int o = ok ? rp.xo(row, b) : -1;
      use[b] = !VAR || (o >= 0);
      xb[b] = xs + b * xstr + (o < 0 ? 0 : o);
      #pragma unroll
      for (int j = 0; j < NR; ++j) acc[j][b] = 0.f;
    }
    if (ok) {
      #pragma unroll
      for (int j = 0; j < NR; ++j) {
        if constexpr (WF32) {
          #pragma unroll
          for (int b = 0; b < NB; ++b)
            if (use[b]) acc[j][b] = dot_f32(reinterpret_cast<const float*>(rp.w(row, j)), xb[b], k0, k0 + kl, lane);
        } else {
#if UNIDOT
          if constexpr (VAR) dot_w_var(reinterpret_cast<const wq*>(rp.w(row, j)), xb, use, k0, k0 + kl, lane, K, acc[j]);
          else dot_wn(reinterpret_cast<const wq*>(rp.w(row, j)), xb, use, k0, k0 + kl, lane, K, acc[j]);
#else
          dot_wn(reinterpret_cast<const wq*>(rp.w(row, j)), xb, use, k0, k0 + kl, lane, K, acc[j]);
#endif
        }
      }
    }
    if (S > 1) {
      if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < NR; ++j)
          #pragma unroll
          for (int b = 0; b < NB; ++b) part[(warp * NR + j) * NB + b] = acc[j][b];
      }
      __syncthreads();
      if (ok && (warp % S) == 0 && lane == 0) {
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
          if (!use[b]) continue;
          float a[NR];
          #pragma unroll
          for (int j = 0; j < NR; ++j) {
            float s = 0.f;
            for (int q = 0; q < S; ++q) s += part[((warp + q) * NR + j) * NB + b];
            a[j] = s;
          }
          ep(row, a, b);
        }
      }
      __syncthreads();
    } else if (ok && lane == 0) {
      #pragma unroll
      for (int b = 0; b < NB; ++b) {
        if (!use[b]) continue;
        float a[NR];
        #pragma unroll
        for (int j = 0; j < NR; ++j) a[j] = acc[j][b];
        ep(row, a, b);
      }
    }
  }
}
template <int NR, bool WF32, bool VAR = false, class RP, class EP>
__device__ __forceinline__ void gemv(int R, int K, const float* xs, int xstr, const RP& rp, const EP& ep, float* part,
                                     int* wq_ptr = nullptr) {
  const int GW = gridDim.x * NWARP;
  if ((WSTEAL || WSTEAL_MOE) && wq_ptr != nullptr && R >= 2 * GW) {
    const int Rf = (R / NWARP) * NWARP;
    if (Rf > 0) gemv_range<NR, WF32, VAR>(0, Rf, 1, K, xs, xstr, rp, ep, part, wq_ptr);
    if (R > Rf) gemv_range<NR, WF32, VAR>(Rf, R, pick_split(R - Rf, K, GW), K, xs, xstr, rp, ep, part, nullptr);
  } else {
    const int Rf = full_rows(R, GW);
    if (Rf > 0) gemv_range<NR, WF32, VAR>(0, Rf, 1, K, xs, xstr, rp, ep, part, nullptr);
    if (R > Rf) gemv_range<NR, WF32, VAR>(Rf, R, pick_split(R - Rf, K, GW), K, xs, xstr, rp, ep, part, nullptr);
  }
}

// ------------------------------------------------------------------ row functors & epilogues
struct PlainRows { const void* base; int K; int esz;
  __device__ __forceinline__ const void* w(int row, int) const {
    if (esz == 4) return reinterpret_cast<const char*>(base) + (size_t)row * K * 4;
    return wrow(base, row, K); }
  __device__ __forceinline__ int xo(int, int) const { return 0; } };
struct PairRows { const void* g; const void* u; int K;
  __device__ __forceinline__ const void* w(int row, int j) const { return wrow(j ? u : g, row, K); }
  __device__ __forceinline__ int xo(int, int) const { return 0; } };
struct ExpertPairRows { const void* g; const void* u; const int* uid; const int* urank;
  __device__ __forceinline__ const void* w(int row, int j) const {
    return wrow(j ? u : g, (size_t)uid[row / FF] * FF + row % FF, LAT); }
  __device__ __forceinline__ int xo(int row, int b) const { return urank[b * UMAX + row / FF] >= 0 ? 0 : -1; } };
struct ExpertDownRows { const void* d; const int* uid; const int* urank;
  __device__ __forceinline__ const void* w(int row, int) const {
    return wrow(d, (size_t)uid[row / LAT] * LAT + row % LAT, FF); }
  __device__ __forceinline__ int xo(int row, int b) const {
    const int k = urank[b * UMAX + row / LAT];
    return k >= 0 ? k * FF : -1; } };

struct StoreEpi { bf16* y; int ys;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const { y[b * ys + row] = f2b(a[0]); } };
struct F32Epi { float* y; int ys;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const { y[b * ys + row] = a[0]; } };
struct ResidEpi { bf16* x;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const {
    bf16* xb = x + b * HID;
    xb[row] = f2b(ldb(xb + row) + rndb(a[0])); } };
struct MambaInEpi { bf16* z; bf16* cst; bf16* cst2; const bf16* cw; const bf16* cb; bf16* xbc; const float* dtbias; float* dtb;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const {
    const float v = rndb(a[0]);
    if (row < DIN) { z[b * DIN + row] = f2b(v); return; }
    if (row < DIN + NCONV) {
      const int c = row - DIN;
      const bf16* si = (NB <= 2) ? (((b == 0) ? cst : cst2) + (size_t)c * CW) : (cst + (size_t)c * CW);
      bf16* so = (NB <= 2) ? (((b == NB - 1) ? cst : cst2) + (size_t)c * CW) : (cst + (size_t)c * CW);
      const float s1 = b2f(si[1]), s2 = b2f(si[2]), s3 = b2f(si[3]);
      so[0] = f2b(s1); so[1] = f2b(s2); so[2] = f2b(s3); so[3] = f2b(v);
      const bf16* w = cw + (size_t)c * CW;
      float acc = b2f(cb[c]);
      acc = fmaf(b2f(w[0]), s1, acc); acc = fmaf(b2f(w[1]), s2, acc);
      acc = fmaf(b2f(w[2]), s3, acc); acc = fmaf(b2f(w[3]), v, acc);
      xbc[b * NCONV + c] = f2b(acc / (1.f + __expf(-acc)));
      return;
    }
    const int h = row - DIN - NCONV;
    const float t = v + dtbias[h];
    dtb[b * NH + h] = (t <= 20.f) ? log1pf(expf(t)) : t;
  } };
struct SwiGLUEpi { bf16* y;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const {
    y[b * SFF + row] = f2b(silu(rndb(a[0])) * rndb(a[1])); } };
struct ExpertActEpi { bf16* y; const float* wts; const int* urank;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const {
    const int k = urank[b * UMAX + row / FF];
    y[(size_t)b * TOPK * FF + k * FF + row % FF] = f2b(silu(rndb(a[0])) * rndb(a[1]) * wts[b * TOPK + k]); } };
struct PartEpi { float* part;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const {
    part[(size_t)b * UMAX * LAT + row] = rndb(a[0]); } };
struct MoEOutEpi { bf16* x; const bf16* sh;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const {
    const float y = rndb(rndb(a[0]) + ldb(sh + b * HID + row));
    bf16* xb = x + b * HID;
    xb[row] = f2b(ldb(xb + row) + y); } };
struct MqEpi { bf16* ql; bf16* qp;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const {
    if (row < AH * KVR) ql[b * AH * KVR + row] = f2b(a[0]); else qp[b * AH * ROPE + row - AH * KVR] = f2b(a[0]); } };

struct KP {
  const long long* L;
  const bf16* embed; const bf16* fnorm; const void* lmhead;
  const bf16* cosT; const bf16* sinT;
  bf16* x;
  bf16* zbuf; bf16* xbc; float* dtb; bf16* ybuf;
  float* vbuf; float* gss;
  float* logits; bf16* lat_raw; bf16* act_sh; bf16* sh_out; bf16* act_e; float* part_e;
  bf16* qkva; bf16* qlat; bf16* qpe;
  float* apm; float* apl; float* apo; bf16* vout;
  float* bval; int* bidx;
  const int* forced; int* out; int* tok;
  unsigned* bar; long long* ts; long long* tss;
  int nforced; int nsteps; int pos0; int ts_step;
  float eps; float gn_eps; float scale; float att_scale;
  int* wq;
  int* ctrl;
  bf16* xm; bf16* hfin;
  const long long* Lm;
  const void* ehw; const bf16* enw; const bf16* hnw; const bf16* mfn;
  int* gen; int nprompt; int target; int maxpass;
};
#define LP(f, T) reinterpret_cast<T>(L[(f)])
#define F_TYPE 0
#define F_LN 1
#define F_M_IN 2
#define F_M_CW 3
#define F_M_CB 4
#define F_M_A 5
#define F_M_D 6
#define F_M_DTB 7
#define F_M_GN 8
#define F_M_OUT 9
#define F_M_CST 10
#define F_M_SST 11
#define F_E_RT 12
#define F_E_BIAS 13
#define F_E_L1 14
#define F_E_N1 15
#define F_E_N2 16
#define F_E_L2 17
#define F_E_SG 18
#define F_E_SU 19
#define F_E_SD 20
#define F_E_EG 21
#define F_E_EU 22
#define F_E_ED 23
#define F_A_QKVA 24
#define F_A_QN 25
#define F_A_KVN 26
#define F_A_KVB 27
#define F_A_O 28
#define F_A_CKV 29
#define F_A_KPE 30
#define F_A_MQ 31
#define F_M_CST2 32
#define F_M_SST2 33
#define NF 34

__shared__ unsigned* g_barp;
__shared__ long long* g_tssp;
__shared__ int g_tsn;
__shared__ unsigned g_epoch;
__device__ __forceinline__ unsigned ld_acq(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return (long long)t;
}
__device__ __forceinline__ void gsync() {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    atomicAdd(g_barp, 1u);
    g_epoch += gridDim.x;
    while (ld_acq(g_barp) < g_epoch) { }
    __threadfence();
    if (g_tsn >= 0) g_tssp[g_tsn++] = gtime();
  }
  __syncthreads();
}

// ------------------------------------------------------------------ Mamba-2 layer
LAYERFN void mamba_layer(const KP& P, const long long* L, bf16* X, float* xs, float* red, float* part,
                         int mamc, int csel) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gw = blockIdx.x * NWARP + warp, GW = gridDim.x * NWARP;
  #pragma unroll 1
  for (int b = 0; b < NB; ++b) rmsN<HID>(X + b * HID, LP(F_LN, const bf16*), xs + b * HID, P.eps, red);
  gemv<1, false>(NIN, HID, xs, HID, PlainRows{LP(F_M_IN, const void*), HID, 1},
                 MambaInEpi{P.zbuf, csel ? LP(F_M_CST2, bf16*) : LP(F_M_CST, bf16*),
                            csel ? LP(F_M_CST, bf16*) : LP(F_M_CST2, bf16*), LP(F_M_CW, const bf16*), LP(F_M_CB, const bf16*),
                            P.xbc, LP(F_M_DTB, const float*), P.dtb}, part);
  gsync();
  const float* A = LP(F_M_A, const float*);
  const float* Dp = LP(F_M_D, const float*);
  bf16* sst = csel ? LP(F_M_SST2, bf16*) : LP(F_M_SST, bf16*);
  bf16* sst2 = csel ? LP(F_M_SST, bf16*) : LP(F_M_SST2, bf16*);
  __shared__ float bgs[NB][NG];
  if (tid < NB * NG) bgs[tid / NG][tid % NG] = 0.f;
  if (blockIdx.x == 0 && tid < NB * NG) P.gss[((mamc + 1) & 1) * NB * NG + tid] = 0.f;
  __syncthreads();
  for (int hp = gw; hp < NH * HP; hp += GW) {
    const int h = hp / HP, p = hp % HP, g = h / (NH / NG);
    bf16* srow = sst + (size_t)hp * NS;
    float st[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) st[j] = b2f(srow[lane * 4 + j]);
    if constexpr (NB <= 2) {
      float xvs[NB], dts[NB], Bv[NB][4], Cv[NB][4], zs[NB];
      #pragma unroll
      for (int b = 0; b < NB; ++b) {
        const bf16* xbc = P.xbc + b * NCONV;
        xvs[b] = ldb(xbc + h * HP + p);
        dts[b] = __ldcg(P.dtb + b * NH + h);
        zs[b] = ldb(P.zbuf + b * DIN + hp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int n = lane * 4 + j;
          Bv[b][j] = ldb(xbc + DIN + g * NS + n);
          Cv[b][j] = ldb(xbc + DIN + NG * NS + g * NS + n);
        }
      }
      #pragma unroll
      for (int b = 0; b < NB; ++b) {
        const float xv = xvs[b], dt = dts[b];
        const float dA = expf(dt * A[h]);
        float y = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float s = st[j] * dA + (Bv[b][j] * dt) * xv;
          st[j] = rndb(s);
          if (b == NB - 1) srow[lane * 4 + j] = f2b(s);
          else if (NB == 2 && b == 0) sst2[(size_t)hp * NS + lane * 4 + j] = f2b(s);
          y = fmaf(s, Cv[b][j], y);
        }
        y = warp_sum(y);
        if (lane == 0) {
          const bf16 yb = f2b(y + xv * Dp[h]);
          P.ybuf[b * DIN + hp] = yb;
          const float z = zs[b];
          const float v = b2f(yb) * (z / (1.f + expf(-z)));
          P.vbuf[b * DIN + hp] = v;
          atomicAdd(&bgs[b][hp / GS], v * v);
        }
        __syncwarp();
      }
    } else {
      #pragma unroll 1
      for (int b = 0; b < NB; ++b) {
        const bf16* xbc = P.xbc + b * NCONV;
        const float xv = ldb(xbc + h * HP + p);
        const float dt = __ldcg(P.dtb + b * NH + h);
        const float z = ldb(P.zbuf + b * DIN + hp);
        const float dA = expf(dt * A[h]);
        float y = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int n = lane * 4 + j;
          const float bv = ldb(xbc + DIN + g * NS + n);
          const float cv = ldb(xbc + DIN + NG * NS + g * NS + n);
          const float s = st[j] * dA + (bv * dt) * xv;
          st[j] = rndb(s);
          if (b == NB - 1) srow[n] = f2b(s);
          y = fmaf(s, cv, y);
        }
        y = warp_sum(y);
        if (lane == 0) {
          const bf16 yb = f2b(y + xv * Dp[h]);
          P.ybuf[b * DIN + hp] = yb;
          const float v = b2f(yb) * (z / (1.f + expf(-z)));
          P.vbuf[b * DIN + hp] = v;
          atomicAdd(&bgs[b][hp / GS], v * v);
        }
        __syncwarp();
      }
    }
  }
  __syncthreads();
  if (tid < NB * NG && bgs[tid / NG][tid % NG] != 0.f)
    atomicAdd(P.gss + (mamc & 1) * NB * NG + tid, bgs[tid / NG][tid % NG]);
  gsync();
  const bf16* gn = LP(F_M_GN, const bf16*);
  #pragma unroll
  for (int b = 0; b < NB; ++b) {
    const float* gs = P.gss + ((mamc & 1) * NB + b) * NG;
    float vv[NG], ss[NG];
    #pragma unroll
    for (int g = 0; g < NG; ++g) { vv[g] = __ldcg(P.vbuf + b * DIN + g * GS + tid); ss[g] = __ldcg(gs + g); }
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
      const int i = g * GS + tid;
      xs[b * DIN + i] = rndb(vv[g] * rsqrtf(ss[g] / (float)GS + P.gn_eps) * b2f(gn[i]));
    }
  }
  __syncthreads();
  gemv<1, false>(HID, DIN, xs, DIN, PlainRows{LP(F_M_OUT, const void*), DIN, 1}, ResidEpi{X}, part);
}

// ------------------------------------------------------------------ latent MoE layer
__device__ __forceinline__ void moe_route(const KP& P, const long long* L, int lane, const float* logits, int* ids,
                                          float* wts) {
  const float* bias = LP(F_E_BIAS, const float*);
  float sc[4], ch[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int e = lane * 4 + j;
    sc[j] = 1.f / (1.f + expf(-__ldcg(logits + e)));
    ch[j] = sc[j] + bias[e];
  }
  float wsum = 0.f;
  for (int k = 0; k < TOPK; ++k) {
    float bv = NEG_INF; int bi = 0x7fffffff;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int e = lane * 4 + j;
      if (ch[j] > bv || (ch[j] == bv && e < bi)) { bv = ch[j]; bi = e; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    float s = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) if (lane * 4 + j == bi) { s = sc[j]; ch[j] = NEG_INF; }
    s = warp_sum(s);
    if (lane == 0) { ids[k] = bi; wts[k] = s; }
    wsum += s;
  }
  if (lane == 0) {
    const float inv = 1.f / (wsum + 1e-20f);
    for (int k = 0; k < TOPK; ++k) wts[k] = wts[k] * inv * P.scale;
  }
}
LAYERFN void moe_layer(const KP& P, const long long* L, bf16* X, float* sm, float* red, float* part, int wq_off) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ int ids[NB * TOPK];
  __shared__ float wts[NB * TOPK];
  __shared__ int uid[UMAX];
  __shared__ int urank[NB * UMAX];
  __shared__ int kslot[NB * TOPK];
  __shared__ int nU;
  #pragma unroll 1
  for (int b = 0; b < NB; ++b) rmsN<HID>(X + b * HID, LP(F_LN, const bf16*), sm + b * HID, P.eps, red);
  gemv<2, false>(SFF, HID, sm, HID, PairRows{LP(F_E_SG, const void*), LP(F_E_SU, const void*), HID},
                 SwiGLUEpi{P.act_sh}, part, WSTEAL ? (P.wq + wq_off) : nullptr);
  gemv<1, true>(NE, HID, sm, HID, PlainRows{LP(F_E_RT, const void*), HID, 4}, F32Epi{P.logits, NE}, part);
  gemv<1, false>(LAT, HID, sm, HID, PlainRows{LP(F_E_L1, const void*), HID, 1}, StoreEpi{P.lat_raw, LAT}, part);
  gsync();
  #pragma unroll 1
  for (int b = 0; b < NB; ++b) rmsN<LAT>(P.lat_raw + b * LAT, LP(F_E_N1, const bf16*), sm + b * LAT, P.eps, red);
  #pragma unroll 1
  for (int b = 0; b < NB; ++b) stageN<SFF>(P.act_sh + b * SFF, sm + NB * LAT + b * SFF);
  __syncthreads();
  if (warp < NB) moe_route(P, L, lane, P.logits + warp * NE, ids + warp * TOPK, wts + warp * TOPK);
  gemv<1, false>(HID, SFF, sm + NB * LAT, SFF, PlainRows{LP(F_E_SD, const void*), SFF, 1}, StoreEpi{P.sh_out, HID},
                 part);
  __syncthreads();
  if (tid == 0) {
    int n = 0;
    int cnt[UMAX];
    for (int i = 0; i < UMAX; ++i) cnt[i] = 0;
    for (int i = 0; i < NB * UMAX; ++i) urank[i] = -1;
    for (int b = 0; b < NB; ++b)
      for (int k = 0; k < TOPK; ++k) {
        const int e = ids[b * TOPK + k];
        int s = 0;
        while (s < n && uid[s] != e) ++s;
        if (s == n) uid[n++] = e;
        urank[b * UMAX + s] = k;
        kslot[b * TOPK + k] = s;
        cnt[s] += 1;
      }
#if LPT_SORT
    // Sort unique experts descending by multiplicity cnt[s] so nt=4,3,2 heavy experts run together first
    for (int i = 0; i < n; ++i) {
      int bi = i;
      for (int j = i + 1; j < n; ++j) if (cnt[j] > cnt[bi]) bi = j;
      if (bi != i) {
        const int tu = uid[i]; uid[i] = uid[bi]; uid[bi] = tu;
        const int tc = cnt[i]; cnt[i] = cnt[bi]; cnt[bi] = tc;
        for (int b = 0; b < NB; ++b) {
          const int tr = urank[b * UMAX + i]; urank[b * UMAX + i] = urank[b * UMAX + bi]; urank[b * UMAX + bi] = tr;
        }
        for (int b = 0; b < NB; ++b)
          for (int k = 0; k < TOPK; ++k) {
            int ks = kslot[b * TOPK + k];
            if (ks == i) kslot[b * TOPK + k] = bi;
            else if (ks == bi) kslot[b * TOPK + k] = i;
          }
      }
    }
#endif
    nU = n;
  }
  __syncthreads();
  gemv<2, false, true>(nU * FF, LAT, sm, LAT, ExpertPairRows{LP(F_E_EG, const void*), LP(F_E_EU, const void*), uid, urank},
                       ExpertActEpi{P.act_e, wts, urank}, part, (WSTEAL || WSTEAL_MOE) ? (P.wq + wq_off + 1) : nullptr);
  gsync();
  #pragma unroll 1
  for (int b = 0; b < NB; ++b) stageN<TOPK * FF>(P.act_e + (size_t)b * TOPK * FF, sm + b * TOPK * FF);
  __syncthreads();
  gemv<1, false, true>(nU * LAT, FF, sm, TOPK * FF, ExpertDownRows{LP(F_E_ED, const void*), uid, urank}, PartEpi{P.part_e},
                       part, (WSTEAL || WSTEAL_MOE) ? (P.wq + wq_off + 2) : nullptr);
  gsync();
  const bf16* n2 = LP(F_E_N2, const bf16*);
  #pragma unroll
  for (int b = 0; b < NB; ++b) {
    float ss = 0.f;
    for (int r = tid; r < LAT; r += NTH) {
      float s = 0.f;
      for (int k = 0; k < TOPK; ++k) s += __ldcg(P.part_e + ((size_t)b * UMAX + kslot[b * TOPK + k]) * LAT + r);
      const float vv = rndb(s);
      sm[b * LAT + r] = vv;
      ss += vv * vv;
    }
    ss = block_sum(ss, red);
    const float rr = rsqrtf(ss / (float)LAT + P.eps);
    for (int r = tid; r < LAT; r += NTH) sm[b * LAT + r] = rndb(sm[b * LAT + r] * rr * b2f(n2[r]));
  }
  __syncthreads();
  gemv<1, false>(HID, LAT, sm, LAT, PlainRows{LP(F_E_L2, const void*), LAT, 1}, MoEOutEpi{X, P.sh_out}, part);
}

// ------------------------------------------------------------------ MLA layer
LAYERFN void mla_layer(const KP& P, const long long* L, bf16* X, int pos, float* sm, float* red,
                       float* part, int wq_off) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  bf16* ckv = LP(F_A_CKV, bf16*);
  bf16* kpe = LP(F_A_KPE, bf16*);
  constexpr int QA = QLR + KVR + ROPE;
  #pragma unroll 1
  for (int b = 0; b < NB; ++b) rmsN<HID>(X + b * HID, LP(F_LN, const bf16*), sm + b * HID, P.eps, red);
  gemv<1, false>(QA, HID, sm, HID, PlainRows{LP(F_A_QKVA, const void*), HID, 1}, StoreEpi{P.qkva, QA}, part);
  gsync();
  #pragma unroll 1
  for (int b = 0; b < NB; ++b) rmsN<QLR>(P.qkva + b * QA, LP(F_A_QN, const bf16*), sm + b * QLR, 1e-6f, red);
  if (blockIdx.x == 0) {
    float* cn = sm + NB * QLR;
    for (int b = 0; b < NB; ++b) {
      const int pb = pos + b;
      rmsN<KVR>(P.qkva + b * QA + QLR, LP(F_A_KVN, const bf16*), cn, 1e-6f, red);
      for (int c = tid; c < KVR; c += NTH) ckv[(size_t)pb * KVR + c] = f2b(cn[c]);
      if (tid < ROPE / 2) {
        const bf16* kr = P.qkva + b * QA + QLR + KVR;
        const float x0 = ldb(kr + 2 * tid), x1 = ldb(kr + 2 * tid + 1);
        const float c = b2f(P.cosT[(size_t)pb * (ROPE / 2) + tid]), s = b2f(P.sinT[(size_t)pb * (ROPE / 2) + tid]);
        kpe[(size_t)pb * ROPE + 2 * tid] = f2b(x0 * c - x1 * s);
        kpe[(size_t)pb * ROPE + 2 * tid + 1] = f2b(x1 * c + x0 * s);
      }
      __syncthreads();
    }
  }
  gemv<1, false>(AH * KVR + AH * ROPE, QLR, sm, QLR, PlainRows{LP(F_A_MQ, const void*), QLR, 1}, MqEpi{P.qlat, P.qpe},
                 part);
  gsync();
  {
    const int Tm = pos + NB, nitem = (Tm + ACH - 1) / ACH, G = gridDim.x;
    constexpr int BC = (MLAFIX && NB > 2) ? 2 : NB;
    int HPI = NWARP;
    while (HPI * BC > AH) HPI >>= 1;
    while (HPI > 1 && nitem * (AH / (HPI / 2)) <= G) HPI >>= 1;
    const int NGR = AH / HPI, nwork = nitem * NGR;
    float* Ql = sm;
    float* Qp = Ql + AH * KVR;
    float* Ks = Qp + AH * ROPE;
    bf16* Cs = reinterpret_cast<bf16*>(Ks + ACH * KST);
    __shared__ int swk;
    for (int iter = 0; ; ++iter) {
      int wk;
      if (WSTEAL) {
        if (tid == 0) swk = atomicAdd(P.wq + wq_off, 1);
        __syncthreads();
        wk = swk;
        if (wk >= nwork) break;
      } else {
        wk = blockIdx.x + iter * G;
        if (wk >= nwork) break;
      }
      const int item = wk / NGR, h0 = (wk % NGR) * HPI;
      const int t0 = item * ACH, n = min(ACH, Tm - t0);
      __syncthreads();
      {
        constexpr int CC = ACH * KVR / 8, CI = (CC + NTH - 1) / NTH;
        constexpr int KC = ACH * ROPE / 8, KI = (KC + NTH - 1) / NTH;
        uint4 cu[CI], ku[KI];
        #pragma unroll
        for (int j = 0; j < CI; ++j) {
          const int i = tid + j * NTH, t = i / (KVR / 8), c8 = i % (KVR / 8);
          cu[j] = make_uint4(0u, 0u, 0u, 0u);
          if (i < CC && t < n) cu[j] = __ldcg(reinterpret_cast<const uint4*>(ckv + (size_t)(t0 + t) * KVR) + c8);
        }
        #pragma unroll
        for (int j = 0; j < KI; ++j) {
          const int i = tid + j * NTH, t = i / (ROPE / 8), c8 = i % (ROPE / 8);
          ku[j] = make_uint4(0u, 0u, 0u, 0u);
          if (i < KC && t < n) ku[j] = __ldcg(reinterpret_cast<const uint4*>(kpe + (size_t)(t0 + t) * ROPE) + c8);
        }
        #pragma unroll
        for (int j = 0; j < CI; ++j) {
          const int i = tid + j * NTH, t = i / (KVR / 8), c8 = i % (KVR / 8);
          if (i < CC) {
            unsigned* d = reinterpret_cast<unsigned*>(Cs + t * CST) + c8 * 4;
            d[0] = cu[j].x; d[1] = cu[j].y; d[2] = cu[j].z; d[3] = cu[j].w;
          }
        }
        #pragma unroll
        for (int j = 0; j < KI; ++j) {
          const int i = tid + j * NTH, t = i / (ROPE / 8), c8 = i % (ROPE / 8);
          if (i < KC) {
            float f[8];
            unpack8(ku[j], f);
            #pragma unroll
            for (int k = 0; k < 8; ++k) Ks[t * KST + c8 * 8 + k] = f[k];
          }
        }
      }
      for (int b0 = 0; b0 < NB; b0 += BC) {
        const int bl = (b0 + BC <= NB) ? BC : (NB - b0);
        __syncthreads();
        for (int bi = 0; bi < bl; ++bi) {
          const int b = b0 + bi, pb = pos + b;
          for (int i = tid; i < HPI * KVR / 8; i += NTH) {
            float f[8];
            unpack8(__ldcg(reinterpret_cast<const uint4*>(P.qlat + (size_t)b * AH * KVR + (size_t)h0 * KVR) + i), f);
            #pragma unroll
            for (int k = 0; k < 8; ++k) Ql[bi * HPI * KVR + i * 8 + k] = f[k];
          }
          for (int e = tid; e < HPI * ROPE / 2; e += NTH) {
            const int h = e / (ROPE / 2), i = e % (ROPE / 2), hg = h0 + h;
            const bf16* qp = P.qpe + (size_t)b * AH * ROPE;
            const float x0 = ldb(qp + hg * ROPE + 2 * i), x1 = ldb(qp + hg * ROPE + 2 * i + 1);
            const float c = b2f(P.cosT[(size_t)pb * (ROPE / 2) + i]), sn = b2f(P.sinT[(size_t)pb * (ROPE / 2) + i]);
            Qp[bi * HPI * ROPE + h * ROPE + 2 * i] = rndb(x0 * c - x1 * sn);
            Qp[bi * HPI * ROPE + h * ROPE + 2 * i + 1] = rndb(x1 * c + x0 * sn);
          }
        }
        __syncthreads();
        if (warp < HPI) {
          const int hh = h0 + warp, t = lane;
          const unsigned* crow = reinterpret_cast<const unsigned*>(Cs + t * CST);
          for (int bi = 0; bi < bl; ++bi) {
            const int b = b0 + bi;
            const int nb = min(ACH, pos + b + 1 - t0);
            if (nb <= 0) continue;
            const float* q = Ql + bi * HPI * KVR + warp * KVR;
            const float* qr = Qp + bi * HPI * ROPE + warp * ROPE;
            float s = 0.f;
            #pragma unroll 8
            for (int c2 = 0; c2 < KVR / 2; ++c2) {
              const float2 cv = u2f2(crow[c2]);
              s = fmaf(q[2 * c2], cv.x, s);
              s = fmaf(q[2 * c2 + 1], cv.y, s);
            }
            #pragma unroll 8
            for (int c = 0; c < ROPE; ++c) s = fmaf(qr[c], Ks[t * KST + c], s);
            s = (t < nb) ? s * P.att_scale : NEG_INF;
            const float m = warp_max(s);
            const float pp = (t < nb) ? expf(s - m) : 0.f;
            const float l = warp_sum(pp);
            float o[KVR / 32];
            #pragma unroll
            for (int j = 0; j < KVR / 32; ++j) o[j] = 0.f;
            for (int tt = 0; tt < nb; ++tt) {
              const float pt = __shfl_sync(0xffffffffu, pp, tt);
              #pragma unroll
              for (int j = 0; j < KVR / 32; ++j) o[j] = fmaf(pt, b2f(Cs[tt * CST + lane + 32 * j]), o[j]);
            }
            const size_t slot = (size_t)item * AH + hh;
            float* apm = P.apm + (size_t)b * NIT * AH;
            float* apl = P.apl + (size_t)b * NIT * AH;
            float* apo = P.apo + (size_t)b * NIT * AH * KVR;
            if (lane == 0) { apm[slot] = m; apl[slot] = l; }
            #pragma unroll
            for (int j = 0; j < KVR / 32; ++j) apo[slot * KVR + lane + 32 * j] = o[j];
          }
        }
      }
    }
  }
  gsync();
  {
    const int G = gridDim.x;
    const int hh = blockIdx.x % AH, sub = blockIdx.x / AH, nsub = G / AH + (hh < G % AH ? 1 : 0);
    const int c = tid % KVR, half = tid / KVR;
    const bf16* kvb = LP(F_A_KVB, const bf16*);
    if constexpr (MLAFIX) {
      float* mm = sm;
      float* ol = sm + 3 * KVR;
      #pragma unroll 1
      for (int b = 0; b < NB; ++b) {
        const int T = pos + b + 1, nitem = (T + ACH - 1) / ACH;
        const float* apm = P.apm + (size_t)b * NIT * AH;
        const float* apl = P.apl + (size_t)b * NIT * AH;
        const float* apo = P.apo + (size_t)b * NIT * AH * KVR;
        float M = NEG_INF, Ls = 0.f, acc = 0.f;
        #pragma unroll 4
        for (int it = half; it < nitem; it += 2) {
          const size_t sl = (size_t)it * AH + hh;
          const float mi = __ldcg(apm + sl), li = __ldcg(apl + sl), oi = __ldcg(apo + sl * KVR + c);
          const float nm = fmaxf(M, mi);
          const float a = expf(M - nm), bb = expf(mi - nm);
          Ls = Ls * a + li * bb;
          acc = acc * a + oi * bb;
          M = nm;
        }
        __syncthreads();
        if (half == 1) { mm[c] = M; mm[KVR + c] = Ls; mm[2 * KVR + c] = acc; }
        __syncthreads();
        if (half == 0) {
          const float M1 = mm[c], L1 = mm[KVR + c], A1 = mm[2 * KVR + c];
          const float nm = fmaxf(M, M1);
          const float a = (M == NEG_INF) ? 0.f : expf(M - nm), bb = (M1 == NEG_INF) ? 0.f : expf(M1 - nm);
          ol[b * KVR + c] = rndb((acc * a + A1 * bb) / (Ls * a + L1 * bb));
        }
      }
      __syncthreads();
      const float* xb[NB];
      bool use[NB];
      #pragma unroll
      for (int q = 0; q < NB; ++q) { xb[q] = ol + q * KVR; use[q] = true; }
      for (int j = sub + warp * nsub; j < VD; j += NWARP * nsub) {
        float d[NB];
        dot_wn(wrow(kvb, (size_t)hh * (NOPE + VD) + NOPE + j, KVR), xb, use, 0, KVR, lane, KVR, d);
        if (lane == 0) {
          #pragma unroll
          for (int b = 0; b < NB; ++b) P.vout[(size_t)b * AH * VD + hh * VD + j] = f2b(d[b]);
        }
      }
    } else {
      #pragma unroll 1
      for (int b = 0; b < NB; ++b) {
        const int T = pos + b + 1, nitem = (T + ACH - 1) / ACH;
        const float* apm = P.apm + (size_t)b * NIT * AH;
        const float* apl = P.apl + (size_t)b * NIT * AH;
        const float* apo = P.apo + (size_t)b * NIT * AH * KVR;
        float M = NEG_INF, Ls = 0.f, acc = 0.f;
        #pragma unroll 4
        for (int it = half; it < nitem; it += 2) {
          const size_t sl = (size_t)it * AH + hh;
          const float mi = __ldcg(apm + sl), li = __ldcg(apl + sl), oi = __ldcg(apo + sl * KVR + c);
          const float nm = fmaxf(M, mi);
          const float a = expf(M - nm), bb = expf(mi - nm);
          Ls = Ls * a + li * bb;
          acc = acc * a + oi * bb;
          M = nm;
        }
        float* mm = sm;
        float* ol = sm + 3 * KVR;
        __syncthreads();
        if (half == 1) { mm[c] = M; mm[KVR + c] = Ls; mm[2 * KVR + c] = acc; }
        __syncthreads();
        if (half == 0) {
          const float M1 = mm[c], L1 = mm[KVR + c], A1 = mm[2 * KVR + c];
          const float nm = fmaxf(M, M1);
          const float a = (M == NEG_INF) ? 0.f : expf(M - nm), bb = (M1 == NEG_INF) ? 0.f : expf(M1 - nm);
          ol[c] = rndb((acc * a + A1 * bb) / (Ls * a + L1 * bb));
        }
        __syncthreads();
        const float* xb[NB];
        bool use[NB];
        #pragma unroll
        for (int q = 0; q < NB; ++q) { xb[q] = ol; use[q] = (q == 0); }
        for (int j = sub + warp * nsub; j < VD; j += NWARP * nsub) {
          float d[NB];
          dot_wn(wrow(kvb, (size_t)hh * (NOPE + VD) + NOPE + j, KVR), xb, use, 0, KVR, lane, KVR, d);
          if (lane == 0) P.vout[(size_t)b * AH * VD + hh * VD + j] = f2b(d[0]);
        }
      }
    }
  }
  gsync();
  #pragma unroll 1
  for (int b = 0; b < NB; ++b) stageN<AH * VD>(P.vout + (size_t)b * AH * VD, sm + b * AH * VD);
  __syncthreads();
  gemv<1, false>(HID, AH * VD, sm, AH * VD, PlainRows{LP(F_A_O, const void*), AH * VD, 1}, ResidEpi{X}, part);
}

LAYERFN void head_argmax(const KP& P, const float* const* xb, const bool* use, int* dst,
                         float (*wv)[NWARP], int (*wi)[NWARP], int* wq_ptr) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int GW = gridDim.x * NWARP;
  float bv[NB]; int bi[NB];
  #pragma unroll
  for (int b = 0; b < NB; ++b) { bv[b] = NEG_INF; bi[b] = 0x7fffffff; }
  __shared__ int sbase;
  for (int iter = 0; ; ++iter) {
    int base;
    if (WSTEAL && wq_ptr != nullptr) {
      if (tid == 0) sbase = atomicAdd(wq_ptr, NWARP);
      __syncthreads();
      base = sbase;
      if (base >= VOCAB) break;
    } else {
      base = blockIdx.x * NWARP + iter * GW;
      if (base >= VOCAB) break;
    }
    const int r = base + warp;
    if (r < VOCAB) {
      float d[NB];
      #pragma unroll
      for (int b = 0; b < NB; ++b) d[b] = 0.f;
      dot_wn<MK_LMG>(wrow(P.lmhead, r, HID), xb, use, 0, HID, lane, HID, d);
      #pragma unroll
      for (int b = 0; b < NB; ++b) {
        if (!use[b]) continue;
        const float v = rndb(d[b]);
        if (v > bv[b] || (v == bv[b] && r < bi[b])) { bv[b] = v; bi[b] = r; }
      }
    }
  }
  if (lane == 0) {
    #pragma unroll
    for (int b = 0; b < NB; ++b) { wv[b][warp] = bv[b]; wi[b][warp] = bi[b]; }
  }
  __syncthreads();
  if (tid < NB) {
    float bb = wv[tid][0]; int ii = wi[tid][0];
    for (int w = 1; w < NWARP; ++w) if (wv[tid][w] > bb || (wv[tid][w] == bb && wi[tid][w] < ii)) { bb = wv[tid][w]; ii = wi[tid][w]; }
    P.bval[tid * gridDim.x + blockIdx.x] = bb; P.bidx[tid * gridDim.x + blockIdx.x] = ii;
  }
  gsync();
  if (blockIdx.x == 0 && warp < NB && use[warp]) {
    const int b = warp;
    float bb = NEG_INF; int ii = 0x7fffffff;
    for (int k = lane; k < (int)gridDim.x; k += 32) {
      const float v = __ldcg(P.bval + b * gridDim.x + k); const int id = __ldcg(P.bidx + b * gridDim.x + k);
      if (v > bb || (v == bb && id < ii)) { bb = v; ii = id; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bb, o);
      const int oi = __shfl_xor_sync(0xffffffffu, ii, o);
      if (ov > bb || (ov == bb && oi < ii)) { bb = ov; ii = oi; }
    }
    if (lane == 0) dst[b] = ii;
  }
  gsync();
}

// ------------------------------------------------------------------ eka_mk & eka_spec
__global__ void __launch_bounds__(NTH, 1) eka_mk(KP P) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float red[NWARP + 1];
  __shared__ float part[NWARP * 2 * NB];
  __shared__ float wv[NB][NWARP];
  __shared__ int wi[NB][NWARP];
  const int tid = threadIdx.x;
  const int gt = blockIdx.x * NTH + tid, GT = gridDim.x * NTH;
  if (tid == 0) { g_barp = P.bar; g_epoch = 0u; g_tssp = P.tss; g_tsn = -1; }
  __syncthreads();
#if LM_SPLIT
  const int step = P.nsteps;
  int mamc = step * 23;
  {
#else
  int mamc = 0;
  for (int step = 0; step < P.nsteps; ++step) {
#endif
    const int pos = P.pos0 + step * NB;
    const bool pr = P.ts != nullptr && step == P.ts_step && blockIdx.x == 0 && tid == 0;
    if (tid == 0) g_tsn = (pr) ? 0 : -1;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int i = step * NB + b;
      const int tk = (i < P.nforced) ? P.forced[i] : __ldcg(P.tok + b);
      for (int e = gt; e < HID; e += GT) P.x[b * HID + e] = P.embed[(size_t)tk * HID + e];
    }
    if (WSTEAL || WSTEAL_MOE) for (int e = gt; e < 128; e += GT) P.wq[e] = 0;
    gsync();
    if (pr) P.ts[0] = gtime();
    int wqi = 0;
    for (int l = 0; l < NLAYER; ++l) {
      const long long* L = P.L + (size_t)l * NF;
      const int ty = (int)L[F_TYPE];
      if (ty == 0) mamba_layer(P, L, P.x, sm, red, part, mamc++, 0);
      else if (ty == 1) { moe_layer(P, L, P.x, sm, red, part, wqi); wqi += 3; }
      else { mla_layer(P, L, P.x, pos, sm, red, part, wqi); wqi += 1; }
      gsync();
      if (pr) P.ts[1 + l] = gtime();
    }
    #pragma unroll 1
    for (int b = 0; b < NB; ++b) rmsN<HID>(P.x + b * HID, P.fnorm, sm + b * HID, P.eps, red);
#if LM_SPLIT
    for (int b = 0; b < NB; ++b)
      for (int i = gt; i < HID; i += GT) P.x[b * HID + i] = f2b(sm[b * HID + i]);
    if (tid == 0 && blockIdx.x == 0) *P.bar = 0u;
    return;
  }
}
__global__ void __launch_bounds__(NTH, 1) eka_lm_dots(KP P, int step, int nsm_grid) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float wv[NB][NWARP];
  __shared__ int wi[NB][NWARP];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int GW = gridDim.x * NWARP;
  for (int b = 0; b < NB; ++b) stageN<HID>(P.x + b * HID, sm + b * HID);
  __syncthreads();
  const float* x0 = sm;
  const float* x1 = (NB >= 2) ? (sm + HID) : sm;
  const float* x2 = (NB >= 3) ? (sm + 2 * HID) : sm;
  const float* x3 = (NB >= 4) ? (sm + 3 * HID) : sm;
  float bv[NB]; int bi[NB];
  #pragma unroll
  for (int b = 0; b < NB; ++b) { bv[b] = NEG_INF; bi[b] = 0x7fffffff; }
  for (int base = blockIdx.x * NWARP; base < VOCAB; base += GW) {
    const int r = base + warp;
    if (r < VOCAB) {
      float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
      dot_core<NB, 8>(wrow(P.lmhead, r, HID), x0, x1, x2, x3, 0, HID, lane, HID, r0, r1, r2, r3);
      const float ds[4] = {r0, r1, r2, r3};
      #pragma unroll
      for (int b = 0; b < NB; ++b) {
        const float v = rndb(ds[b]);
        if (v > bv[b] || (v == bv[b] && r < bi[b])) { bv[b] = v; bi[b] = r; }
      }
    }
  }
  if (lane == 0) {
    #pragma unroll
    for (int b = 0; b < NB; ++b) { wv[b][warp] = bv[b]; wi[b][warp] = bi[b]; }
  }
  __syncthreads();
  if (tid < NB) {
    float bb = wv[tid][0]; int ii = wi[tid][0];
    for (int w = 1; w < NWARP; ++w) if (wv[tid][w] > bb || (wv[tid][w] == bb && wi[tid][w] < ii)) { bb = wv[tid][w]; ii = wi[tid][w]; }
    P.bval[tid * nsm_grid + blockIdx.x] = bb; P.bidx[tid * nsm_grid + blockIdx.x] = ii;
  }
}
__global__ void eka_lm_red(KP P, int step, int nsm_grid) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (warp < NB) {
    const int b = warp;
    float bb = NEG_INF; int ii = 0x7fffffff;
    for (int k = lane; k < nsm_grid; k += 32) {
      const float v = __ldcg(P.bval + b * nsm_grid + k); const int id = __ldcg(P.bidx + b * nsm_grid + k);
      if (v > bb || (v == bb && id < ii)) { bb = v; ii = id; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bb, o);
      const int oi = __shfl_xor_sync(0xffffffffu, ii, o);
      if (ov > bb || (ov == bb && oi < ii)) { bb = ov; ii = oi; }
    }
    if (lane == 0) { P.tok[b] = ii; P.out[step * NB + b] = ii; }
  }
  if (tid == 0 && P.ts != nullptr && step == P.ts_step) P.ts[1 + NLAYER] = gtime();
}
#else
    const float* xb[NB];
    bool use[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) { xb[b] = sm + b * HID; use[b] = true; }
    head_argmax(P, xb, use, P.tok, wv, wi, WSTEAL ? (P.wq + wqi) : nullptr);
    if (blockIdx.x == 0 && tid < NB) P.out[step * NB + tid] = P.tok[tid];
    gsync();
    if (pr) P.ts[1 + NLAYER] = gtime();
  }
}
#endif

#if NB == 2
__global__ void __launch_bounds__(NTH, 1) eka_spec(KP P) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float red[NWARP + 1];
  __shared__ float part[NWARP * 2 * NB];
  __shared__ float wv[NB][NWARP];
  __shared__ int wi[NB][NWARP];
  const int tid = threadIdx.x;
  const int gt = blockIdx.x * NTH + tid, GT = gridDim.x * NTH;
  if (tid == 0) { g_barp = P.bar; g_epoch = 0u; g_tssp = P.tss; g_tsn = -1; }
  __syncthreads();
  int mamc = 0;
  for (int pass = 0; pass < P.maxpass; ++pass) {
    const int pos = __ldcg(P.ctrl + 0), tA = __ldcg(P.ctrl + 1), tB = __ldcg(P.ctrl + 2);
    const int csel = __ldcg(P.ctrl + 3), ngen = __ldcg(P.ctrl + 4);
    if (ngen >= P.target) break;
    for (int e = gt; e < HID; e += GT) {
      P.x[e] = P.embed[(size_t)tA * HID + e];
      P.x[HID + e] = P.embed[(size_t)tB * HID + e];
    }
    if (WSTEAL || WSTEAL_MOE) for (int e = gt; e < 128; e += GT) P.wq[e] = 0;
    gsync();
    int wqi = 0;
    for (int l = 0; l < NLAYER; ++l) {
      const long long* L = P.L + (size_t)l * NF;
      const int ty = (int)L[F_TYPE];
      if (ty == 0) mamba_layer(P, L, P.x, sm, red, part, mamc++, csel);
      else if (ty == 1) { moe_layer(P, L, P.x, sm, red, part, wqi); wqi += 3; }
      else { mla_layer(P, L, P.x, pos, sm, red, part, wqi); wqi += 1; }
      gsync();
    }
    #pragma unroll 1
    for (int b = 0; b < NB; ++b) rmsN<HID>(P.x + b * HID, P.fnorm, sm + b * HID, P.eps, red);
    if (blockIdx.x == 0)
      for (int i = tid; i < NB * HID; i += NTH) P.hfin[i] = f2b(sm[i]);
    {
      const float* xb[NB] = {sm, sm + HID};
      const bool use[NB] = {true, true};
      head_argmax(P, xb, use, P.tok, wv, wi, WSTEAL ? (P.wq + wqi++) : nullptr);
    }
    if (blockIdx.x == 0 && tid == 0) {
      const int y1 = P.tok[0], y2 = P.tok[1];
      const bool forced = pos + 1 < P.nprompt;
      const int acc = forced ? 1 : (y1 == tB);
      const int n1 = acc ? tB : y1;
      const int n2 = (pos + 2 < P.nprompt) ? P.forced[pos + 2] : y2;
      P.ctrl[8] = acc; P.ctrl[9] = n1; P.ctrl[10] = n2;
    }
    gsync();
    const int acc = __ldcg(P.ctrl + 8), n1 = __ldcg(P.ctrl + 9), n2 = __ldcg(P.ctrl + 10);
    rmsN<HID>(P.embed + (size_t)n1 * HID, P.enw, sm, P.eps, red);
    rmsN<HID>(P.hfin, P.hnw, sm + HID, P.eps, red);
    rmsN<HID>(P.embed + (size_t)n2 * HID, P.enw, sm + 2 * HID, P.eps, red);
    rmsN<HID>(P.hfin + HID, P.hnw, sm + 3 * HID, P.eps, red);
    gemv<1, false>(HID, 2 * HID, sm, 2 * HID, PlainRows{P.ehw, 2 * HID, 1}, StoreEpi{P.xm, HID}, part);
    gsync();
    mla_layer(P, P.Lm, P.xm, pos, sm, red, part, wqi++);
    gsync();
    moe_layer(P, P.Lm + NF, P.xm, sm, red, part, wqi);
    wqi += 3;
    gsync();
    const int bs = acc ? 1 : 0;
    rmsN<HID>(P.xm + bs * HID, P.mfn, sm, P.eps, red);
    {
      const float* xb[NB] = {sm, sm};
      const bool use[NB] = {true, false};
      head_argmax(P, xb, use, P.tok + 2, wv, wi, WSTEAL ? (P.wq + wqi++) : nullptr);
    }
    if (blockIdx.x == 0 && tid == 0) {
      const int y1 = P.tok[0], y2 = P.tok[1], draft = P.tok[2];
      const bool forced = pos + 1 < P.nprompt;
      int g = ngen;
      if (!forced) {
        if (acc) { P.gen[g++] = tB; P.gen[g++] = y2; } else { P.gen[g++] = y1; }
        P.ctrl[5] += 1; P.ctrl[6] += acc;
      } else if (pos + 2 == P.nprompt) {
        P.gen[g++] = y2;
      }
      const int np = acc ? pos + 2 : pos + 1;
      P.ctrl[0] = np;
      P.ctrl[1] = acc ? n2 : n1;
      P.ctrl[2] = (np + 1 < P.nprompt) ? P.forced[np + 1] : draft;
      P.ctrl[3] = acc ? csel : 1 - csel;
      P.ctrl[4] = g;
    }
    gsync();
  }
}
#endif

int64_t launch(std::vector<int64_t> pt, std::vector<int64_t> iv, std::vector<double> fv, int64_t grid) {
  KP p = {};
  int i = 0;
  p.L = (const long long*)pt[i++]; p.embed = (const bf16*)pt[i++]; p.fnorm = (const bf16*)pt[i++];
  p.lmhead = (const void*)pt[i++]; p.cosT = (const bf16*)pt[i++]; p.sinT = (const bf16*)pt[i++];
  p.x = (bf16*)pt[i++]; p.zbuf = (bf16*)pt[i++]; p.xbc = (bf16*)pt[i++]; p.dtb = (float*)pt[i++];
  p.ybuf = (bf16*)pt[i++]; p.vbuf = (float*)pt[i++]; p.gss = (float*)pt[i++];
  p.logits = (float*)pt[i++]; p.lat_raw = (bf16*)pt[i++]; p.act_sh = (bf16*)pt[i++]; p.sh_out = (bf16*)pt[i++];
  p.act_e = (bf16*)pt[i++]; p.part_e = (float*)pt[i++];
  p.qkva = (bf16*)pt[i++]; p.qlat = (bf16*)pt[i++]; p.qpe = (bf16*)pt[i++];
  p.apm = (float*)pt[i++]; p.apl = (float*)pt[i++]; p.apo = (float*)pt[i++]; p.vout = (bf16*)pt[i++];
  p.bval = (float*)pt[i++]; p.bidx = (int*)pt[i++];
  p.forced = (const int*)pt[i++]; p.out = (int*)pt[i++]; p.tok = (int*)pt[i++];
  p.bar = (unsigned*)pt[i++]; p.ts = (long long*)pt[i++]; p.tss = (long long*)pt[i++];
  p.wq = (int*)pt[i++];
  p.nforced = (int)iv[0]; p.nsteps = (int)iv[1]; p.pos0 = (int)iv[2]; p.ts_step = (int)iv[3];
  p.eps = (float)fv[0]; p.gn_eps = (float)fv[1]; p.scale = (float)fv[2]; p.att_scale = (float)fv[3];
  cudaFuncSetAttribute(eka_mk, cudaFuncAttributeMaxDynamicSharedMemorySize, SMB);
#if LM_SPLIT
  int nsteps = p.nsteps;
  constexpr int LMSM = NB * HID * 4;
  cudaFuncSetAttribute(eka_lm_dots, cudaFuncAttributeMaxDynamicSharedMemorySize, LMSM);
  for (int s = 0; s < nsteps; ++s) {
    p.nsteps = s;
    void* args[] = {(void*)&p};
    cudaError_t e = cudaLaunchCooperativeKernel((const void*)eka_mk, dim3((unsigned)grid), dim3(NTH), args, SMB, 0);
    if (e != cudaSuccess) return (int64_t)e;
    int g_int = (int)grid;
    eka_lm_dots<<<dim3((unsigned)grid), dim3(NTH), LMSM, 0>>>(p, s, g_int);
    eka_lm_red<<<1, 128, 0, 0>>>(p, s, g_int);
  }
  return (int64_t)cudaGetLastError();
#else
  void* args[] = {(void*)&p};
  return (int64_t)cudaLaunchCooperativeKernel((const void*)eka_mk, dim3((unsigned)grid), dim3(NTH), args, SMB, 0);
#endif
}
#if NB == 2
int64_t launch_spec(std::vector<int64_t> pt, std::vector<int64_t> iv, std::vector<double> fv, int64_t grid) {
  KP p = {};
  int i = 0;
  p.L = (const long long*)pt[i++]; p.embed = (const bf16*)pt[i++]; p.fnorm = (const bf16*)pt[i++];
  p.lmhead = (const void*)pt[i++]; p.cosT = (const bf16*)pt[i++]; p.sinT = (const bf16*)pt[i++];
  p.x = (bf16*)pt[i++]; p.zbuf = (bf16*)pt[i++]; p.xbc = (bf16*)pt[i++]; p.dtb = (float*)pt[i++];
  p.ybuf = (bf16*)pt[i++]; p.vbuf = (float*)pt[i++]; p.gss = (float*)pt[i++];
  p.logits = (float*)pt[i++]; p.lat_raw = (bf16*)pt[i++]; p.act_sh = (bf16*)pt[i++]; p.sh_out = (bf16*)pt[i++];
  p.act_e = (bf16*)pt[i++]; p.part_e = (float*)pt[i++];
  p.qkva = (bf16*)pt[i++]; p.qlat = (bf16*)pt[i++]; p.qpe = (bf16*)pt[i++];
  p.apm = (float*)pt[i++]; p.apl = (float*)pt[i++]; p.apo = (float*)pt[i++]; p.vout = (bf16*)pt[i++];
  p.bval = (float*)pt[i++]; p.bidx = (int*)pt[i++];
  p.forced = (const int*)pt[i++]; p.out = (int*)pt[i++]; p.tok = (int*)pt[i++];
  p.bar = (unsigned*)pt[i++]; p.ts = (long long*)pt[i++]; p.tss = (long long*)pt[i++];
  p.wq = (int*)pt[i++];
  p.ctrl = (int*)pt[i++]; p.xm = (bf16*)pt[i++]; p.hfin = (bf16*)pt[i++]; p.Lm = (const long long*)pt[i++];
  p.ehw = (const void*)pt[i++]; p.enw = (const bf16*)pt[i++]; p.hnw = (const bf16*)pt[i++]; p.mfn = (const bf16*)pt[i++];
  p.gen = (int*)pt[i++];
  p.nprompt = (int)iv[0]; p.target = (int)iv[1]; p.maxpass = (int)iv[2];
  p.eps = (float)fv[0]; p.gn_eps = (float)fv[1]; p.scale = (float)fv[2]; p.att_scale = (float)fv[3];
  void* args[] = {(void*)&p};
  cudaFuncSetAttribute(eka_spec, cudaFuncAttributeMaxDynamicSharedMemorySize, SMB);
  return (int64_t)cudaLaunchCooperativeKernel((const void*)eka_spec, dim3((unsigned)grid), dim3(NTH), args, SMB, 0);
}
#else
int64_t launch_spec(std::vector<int64_t>, std::vector<int64_t>, std::vector<double>, int64_t) { return -1; }
#endif
std::vector<int64_t> info() {
  int d = 0, n = 0, occ = 0;
  cudaGetDevice(&d);
  cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
  cudaFuncSetAttribute(eka_mk, cudaFuncAttributeMaxDynamicSharedMemorySize, SMB);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, eka_mk, NTH, SMB);
  cudaFuncAttributes a;
  cudaFuncGetAttributes(&a, eka_mk);
  return {(int64_t)n, (int64_t)occ, (int64_t)a.numRegs, (int64_t)a.localSizeBytes};
}
std::string err(int64_t e) { return std::string(cudaGetErrorString((cudaError_t)e)); }
"""

CPP_SRC = r"""
#include <vector>
#include <string>
#include <cstdint>
int64_t launch(std::vector<int64_t> pt, std::vector<int64_t> iv, std::vector<double> fv, int64_t grid);
int64_t launch_spec(std::vector<int64_t> pt, std::vector<int64_t> iv, std::vector<double> fv, int64_t grid);
std::vector<int64_t> info();
std::string err(int64_t e);
"""

F_IDX = dict(TYPE=0, LN=1, M_IN=2, M_CW=3, M_CB=4, M_A=5, M_D=6, M_DTB=7, M_GN=8, M_OUT=9, M_CST=10, M_SST=11,
             E_RT=12, E_BIAS=13, E_L1=14, E_N1=15, E_N2=16, E_L2=17, E_SG=18, E_SU=19, E_SD=20, E_EG=21, E_EU=22,
             E_ED=23, A_QKVA=24, A_QN=25, A_KVN=26, A_KVB=27, A_O=28, A_CKV=29, A_KPE=30, A_MQ=31, M_CST2=32, M_SST2=33)
NF = 34


def _body(variants, refs, n_agree, n_speed, n_spec=8):
    import glob
    import hashlib
    import json
    import math
    import time

    import torch
    from safetensors import safe_open
    from torch.utils import cpp_extension

    dev, bf = "cuda", torch.bfloat16
    VOL.reload()
    ref = json.load(open(refs))
    cfg = json.load(open(os.path.join(REPO_DIR, "config.json")))
    HID = cfg["hidden_size"]
    NH, HP, NS, NG = cfg["mamba_num_heads"], cfg["mamba_head_dim"], cfg["mamba_state_dim"], cfg["mamba_num_groups"]
    DIN = NH * HP
    NCONV = DIN + 2 * NG * NS
    LAT, FF = cfg["moe_latent_size"], cfg["moe_intermediate_size"]
    SFF = FF * cfg["n_shared_experts"]
    NE, TOPK = cfg["n_routed_experts"], cfg["num_experts_per_tok"]
    AH, QLR, KVR = cfg["num_attention_heads"], cfg["q_lora_rank"], cfg["kv_lora_rank"]
    NOPE, ROPE, VD = cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"]
    VOCAB = cfg["vocab_size"]
    pat = cfg["hybrid_override_pattern"]
    NLAYER = len(pat)
    EPS = float(cfg["rms_norm_eps"])
    SCALE = float(cfg["routed_scaling_factor"])
    rs = cfg["rope_scaling"]

    def ymscale(scale, m):
        return 1.0 if scale <= 1 else 0.1 * m * math.log(scale) + 1.0
    ATT_SCALE = (NOPE + ROPE) ** -0.5
    if rs.get("mscale_all_dim"):
        m = ymscale(rs["factor"], float(rs["mscale_all_dim"]))
        ATT_SCALE *= m * m
    dim, base, fac, orig = ROPE, float(cfg["rope_theta"]), float(rs["factor"]), int(rs["original_max_position_embeddings"])
    hf_ms = ymscale(fac, rs.get("mscale", 1)) / ymscale(fac, rs.get("mscale_all_dim", 0))
    fe = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=dev) / dim))
    fi = 1.0 / (fac * base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=dev) / dim))

    def corr_dim(nr):
        return (dim * math.log(orig / (nr * 2 * math.pi))) / (2 * math.log(base))
    lo = max(math.floor(corr_dim(rs.get("beta_fast", 32))), 0)
    hi = min(math.ceil(corr_dim(rs.get("beta_slow", 1))), dim - 1)
    if lo == hi:
        hi += 0.001
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - lo) / (hi - lo), 0, 1)
    mask = (1.0 - ramp).to(dev)
    inv = fi * (1 - mask) + fe * mask
    fr = torch.outer(torch.arange(MAXPOS, device=dev, dtype=torch.float32), inv)
    COS = (fr.cos() * hf_ms).to(bf).contiguous()
    SIN = (fr.sin() * hf_ms).to(bf).contiguous()

    idx = {}
    for sh in sorted(glob.glob(os.path.join(REPO_DIR, "*.safetensors"))):
        with safe_open(sh, "pt", device="cpu") as f:
            for k in f.keys():
                idx[k] = sh
    opened = {}

    def get(name):
        if idx[name] not in opened:
            opened[idx[name]] = safe_open(idx[name], "pt", device="cpu")
        return opened[idx[name]].get_tensor(name)

    def gb(name):
        return get(name).to(dev, bf).contiguous()

    def q8(t):
        K = t.shape[-1]
        out = torch.zeros(t.numel() // K, K + 16, dtype=torch.uint8, device=dev)
        w = t.reshape(-1, K)
        for i in range(0, w.shape[0], 65536):
            wf = w[i:i + 65536].to(dev).float()
            s = (wf.abs().amax(1) / 127.0).clamp_min(1e-12)
            out[i:i + 65536, :K] = torch.round(wf / s[:, None]).clamp_(-127, 127).to(torch.int8).view(torch.uint8)
            out[i:i + 65536, K:K + 4] = s.contiguous().view(torch.uint8).view(-1, 4)
        return out

    keep = []
    table = torch.zeros(NLAYER, NF, dtype=torch.int64)
    STATES, CACHES = [], []
    t0 = time.time()

    def load_layer(row, pre, ty):
        def put(key, t):
            keep.append(t)
            row[F_IDX[key]] = t.data_ptr()
        if ty == "M":
            m = pre + "mixer."
            row[0] = 0
            put("LN", gb(m + "in_proj.layer_norm_weight"))
            put("M_IN", q8(torch.cat([get(m + "in_proj.weight." + s) for s in "z x B C dt".split()], 0)))
            put("M_CW", torch.cat([get(m + "conv1d.weight." + s).reshape(-1, 4) for s in "x B C".split()], 0).to(dev, bf).contiguous())
            put("M_CB", torch.cat([get(m + "conv1d.bias." + s) for s in "x B C".split()], 0).to(dev, bf).contiguous())
            put("M_A", (-torch.exp(get(m + "A_log").float())).to(dev).contiguous())
            put("M_D", get(m + "D").float().to(dev).contiguous())
            put("M_DTB", get(m + "dt_bias").float().to(dev).contiguous())
            put("M_GN", gb(m + "norm.weight"))
            put("M_OUT", q8(get(m + "out_proj.weight")))
            cst = torch.zeros(NCONV, 4, dtype=bf, device=dev)
            sst = torch.zeros(NH, HP, NS, dtype=bf, device=dev)
            STATES.extend([cst, sst])
            put("M_CST", cst)
            put("M_SST", sst)
            cst2 = torch.zeros(NCONV, 4, dtype=bf, device=dev)
            sst2 = torch.zeros(NH, HP, NS, dtype=bf, device=dev)
            STATES.extend([cst2, sst2])
            put("M_CST2", cst2)
            put("M_SST2", sst2)
        elif ty == "E":
            m = pre + "mlp."
            row[0] = 1
            put("LN", gb(pre + "pre_mlp_layernorm.weight"))
            put("E_RT", get(m + "router.weight").float().to(dev).contiguous())
            put("E_BIAS", get(m + "router.e_score_correction_bias").float().to(dev).contiguous())
            put("E_L1", q8(get(m + "fc1_latent_proj.weight")))
            put("E_N1", gb(m + "fc1_latent_norm.weight"))
            put("E_N2", gb(m + "fc2_latent_norm.weight"))
            put("E_L2", q8(get(m + "fc2_latent_proj.weight")))
            put("E_SG", q8(get(m + "shared_experts.linear_fc1.gate_proj.weight")))
            put("E_SU", q8(get(m + "shared_experts.linear_fc1.up_proj.weight")))
            put("E_SD", q8(get(m + "shared_experts.linear_fc2.weight")))
            for key, nm in (("E_EG", "linear_fc1.gate_proj"), ("E_EU", "linear_fc1.up_proj"), ("E_ED", "linear_fc2")):
                put(key, q8(torch.stack([get(m + "experts.%d.%s.weight" % (e, nm)) for e in range(NE)], 0)))
        else:
            a = pre + "self_attention."
            row[0] = 2
            put("LN", gb(pre + "input_layernorm.weight"))
            put("A_QKVA", q8(torch.cat([get(a + "linear_q_down_proj.weight"), get(a + "linear_kv_down_proj.weight")], 0)))
            put("A_QN", gb(a + "q_layernorm.weight"))
            put("A_KVN", gb(a + "kv_layernorm.weight"))
            qb = get(a + "linear_q_up_proj.weight").to(dev, bf)
            kvb = get(a + "linear_kv_up_proj.weight").to(dev, bf)
            wuk = kvb.view(AH, NOPE + VD, KVR)[:, :NOPE, :]
            qbv = qb.view(AH, NOPE + ROPE, QLR)
            mlat = torch.bmm(wuk.float().transpose(1, 2), qbv[:, :NOPE, :].float())
            put("A_MQ", q8(torch.cat([mlat.reshape(AH * KVR, QLR), qbv[:, NOPE:, :].reshape(AH * ROPE, QLR).float()],
                                     0).to(bf)))
            put("A_KVB", q8(kvb))
            put("A_O", q8(get(a + "linear_proj.weight")))
            del qb, kvb, wuk, qbv, mlat
            ckv = torch.zeros(MAXPOS, KVR, dtype=bf, device=dev)
            kpe = torch.zeros(MAXPOS, ROPE, dtype=bf, device=dev)
            CACHES.extend([ckv, kpe])
            put("A_CKV", ckv)
            put("A_KPE", kpe)

    for l, ty in enumerate(pat):
        load_layer(table[l], "model.decoder.layers.%d." % l, ty)
    tableM = torch.zeros(2, NF, dtype=torch.int64)
    load_layer(tableM[0], "mtp.layers.0.transformer_layer.", "*")
    load_layer(tableM[1], "mtp.layers.0.transformer_layer.", "E")
    MEH = q8(get("mtp.layers.0.eh_proj.weight"))
    MEN = gb("mtp.layers.0.enorm.weight")
    MHN = gb("mtp.layers.0.hnorm.weight")
    MFN = gb("mtp.layers.0.final_layernorm.weight")
    TABLEM = tableM.to(dev)
    EMB = gb("model.embedding.word_embeddings.weight")
    FNORM = gb("model.decoder.final_norm.weight")
    LMH = q8(get("output_layer.weight"))
    TABLE = table.to(dev)
    torch.cuda.empty_cache()
    print("weights loaded (W8) in %.0f s | %.1f GB on the GPU" % (
        time.time() - t0, torch.cuda.memory_allocated() / 1e9), flush=True)

    QA = QLR + KVR + ROPE
    NIT = (MAXPOS + 31) // 32
    RESULTS = {}
    for name, NB, DG, MLAFIX, WSTEAL, UNIDOT, FUSED_GU, LPT_SORT, WSTEAL_MOE, LM_SPLIT in variants:
        LMG = 4 if (NB >= 3 and LM_SPLIT == 0) else 8
        def z(n, dt=bf):
            return torch.zeros(n, dtype=dt, device=dev)
        UM = NB * TOPK
        S = dict(x=z(NB * HID), zbuf=z(NB * DIN), xbc=z(NB * NCONV), dtb=z(NB * NH, torch.float32), ybuf=z(NB * DIN),
                 vbuf=z(NB * DIN, torch.float32), gss=z(2 * NB * NG, torch.float32),
                 logits=z(NB * NE, torch.float32), lat_raw=z(NB * LAT), act_sh=z(NB * SFF), sh_out=z(NB * HID),
                 act_e=z(NB * TOPK * FF), part_e=z(NB * UM * LAT, torch.float32), qkva=z(NB * QA),
                 qlat=z(NB * AH * KVR), qpe=z(NB * AH * ROPE), apm=z(NB * NIT * AH, torch.float32),
                 apl=z(NB * NIT * AH, torch.float32), apo=z(NB * NIT * AH * KVR, torch.float32), vout=z(NB * AH * VD),
                 bval=z(NB * 512, torch.float32), bidx=z(NB * 512, torch.int32),
                 forced=z(MAXPOS + 16, torch.int32), out=z(MAXPOS + 16, torch.int32), tok=z(max(8, NB * 2), torch.int32))
        ORDER = ["x", "zbuf", "xbc", "dtb", "ybuf", "vbuf", "gss", "logits", "lat_raw", "act_sh", "sh_out", "act_e",
                 "part_e", "qkva", "qlat", "qpe", "apm", "apl", "apo", "vout", "bval", "bidx", "forced", "out", "tok"]
        BAR = torch.zeros(2, dtype=torch.int32, device=dev)
        TS = torch.zeros(NLAYER + 4, dtype=torch.int64, device=dev)
        TSS = torch.zeros(1024, dtype=torch.int64, device=dev)
        WQ = torch.zeros(256, dtype=torch.int32, device=dev)
        PT = [TABLE.data_ptr(), EMB.data_ptr(), FNORM.data_ptr(), LMH.data_ptr(), COS.data_ptr(), SIN.data_ptr()] + \
             [S[k].data_ptr() for k in ORDER] + [BAR.data_ptr(), TS.data_ptr(), TSS.data_ptr(), WQ.data_ptr()]
        defs = dict(HID=HID, DIN=DIN, NH=NH, HP=HP, NS=NS, NG=NG, LAT=LAT, FF=FF, SFF=SFF, NE=NE, TOPK=TOPK, AH=AH,
                    QLR=QLR, KVR=KVR, NOPE=NOPE, ROPE=ROPE, VD=VD, VOCAB=VOCAB, NLAYER=NLAYER, MAXPOS=MAXPOS, NB=NB,
                    DGRP=DG, PSPLIT=1, LMG=LMG, MLAFIX=MLAFIX, LAYERFN=0, WSTEAL=WSTEAL, MR2=0,
                    UNIDOT=UNIDOT, FUSED_GU=FUSED_GU, LPT_SORT=LPT_SORT, WSTEAL_MOE=WSTEAL_MOE, LM_SPLIT=LM_SPLIT)
        cc = torch.cuda.get_device_capability(0)
        arch = "%d%d" % cc
        flags = ["-O3", "-gencode=arch=compute_%s,code=sm_%s" % (arch, arch), "-lineinfo", "-std=c++17"]
        flags += ["-DMK_%s=%d" % (k, v) for k, v in defs.items()]
        nm = "eka_r_" + hashlib.sha1((CUDA_SRC + repr(sorted(defs.items()))).encode()).hexdigest()[:10]
        tb = time.time()
        ext = cpp_extension.load_inline(name=nm, cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                                        functions=["launch", "launch_spec", "info", "err"], extra_cuda_cflags=flags,
                                        extra_cflags=["-O3"])
        nsm, occ, regs, spill = ext.info()
        grid = nsm
        print("=" * 78)
        print("%s | built in %.0f s | grid %d (%d/SM) | %d regs | %d B spill"
              % (name, time.time() - tb, grid, occ, regs, spill), flush=True)
        if occ < 1:
            print("  !! does not fit; skipped")
            continue

        def reset():
            for t in STATES + CACHES:
                t.zero_()
            S["gss"].zero_()

        def run(forced, npass, pos0, start=None, ts_step=-1):
            n = len(forced)
            if n:
                S["forced"][:n].copy_(torch.tensor(forced, dtype=torch.int32))
            if start is not None:
                S["tok"][:len(start)].copy_(torch.tensor(start, dtype=torch.int32))
            BAR.zero_()
            e = ext.launch(PT, [n, int(npass), int(pos0), int(ts_step)], [EPS, 1e-5, SCALE, ATT_SCALE], grid)
            if e != 0:
                raise RuntimeError("launch failed: " + ext.err(e))

        agree, ntot = 0, 0
        for r in ref["ref"][:n_agree]:
            p, g = r["prompt"], r["gen"]
            reset()
            seq = p + g[:-1]
            npass = (len(seq) + NB - 1) // NB
            run(seq + [0] * (npass * NB - len(seq)), npass, 0)
            torch.cuda.synchronize()
            pred = S["out"][len(p) - 1:len(p) - 1 + len(g)].tolist()
            agree += sum(int(x == y) for x, y in zip(pred, g))
            ntot += len(g)

        times = []
        for r in ref["ref"][:n_speed]:
            p, g = r["prompt"], r["gen"]
            reset()
            npre = (len(p) + NB - 1) // NB
            run(p + [0] * (npre * NB - len(p)), npre, 0)
            torch.cuda.synchronize()
            seq = g[:GEN_LEN]
            npass = len(seq) // NB
            t1 = time.time()
            run(seq[:npass * NB], npass, npre * NB, ts_step=npass // 2)
            torch.cuda.synchronize()
            times.append(1000.0 * (time.time() - t1) / npass)
        ts = TS.tolist()
        per = {"M": [], "E": [], "*": []}
        for l, ty in enumerate(pat):
            per[ty].append((ts[1 + l] - ts[l]) / 1e3)
        lm_us = (ts[1 + NLAYER] - ts[NLAYER]) / 1e3
        tss = TSS.tolist()
        names = {"M": ["in_proj", "scan", "out_proj"], "E": ["shGU+rt+L1", "shD+expGU", "expD", "L2"],
                 "*": ["qkv_down", "q_fused", "attn", "merge+v_up", "o_proj"]}
        seq_st = [(ty, n_) for ty in pat for n_ in names[ty]] + [("lm", "lm_head"), ("lm", "argmax")]
        stg, prev = {}, tss[0]
        for (ty, n_), t in zip(seq_st, tss[1:1 + len(seq_st)]):
            stg.setdefault((ty, n_), []).append((t - prev) / 1e3)
            prev = t
        for ty, lab in (("M", "Mamba"), ("E", "MoE"), ("*", "MLA"), ("lm", "lm")):
            print("  stages %-5s: %s" % (lab, " | ".join("%s %.1f" % (n_, sum(v) / len(v)) for (t2, n_), v in stg.items() if t2 == ty)), flush=True)
        ms_pass = sum(times) / max(len(times), 1)
        print("%s | %.3f ms/pass (%.3f ms/tok) | agree %.2f%% | Mamba %.1f MoE %.1f MLA %.1f lm %.0f"
              % (name, ms_pass, ms_pass / NB, 100 * agree / max(ntot, 1),
                 sum(per["M"]) / 23, sum(per["E"]) / 23, sum(per["*"]) / 6, lm_us), flush=True)

        row = dict(ms_pass=ms_pass, ms_token=ms_pass / NB, agree=agree / max(ntot, 1), regs=regs, spill=spill)
        if NB == 2 and n_spec > 0:
            XM, HFIN = z(NB * HID), z(NB * HID)
            CTRL = torch.zeros(16, dtype=torch.int32, device=dev)
            GEN = torch.zeros(MAXPOS + 16, dtype=torch.int32, device=dev)
            PTS = PT + [CTRL.data_ptr(), XM.data_ptr(), HFIN.data_ptr(), TABLEM.data_ptr(), MEH.data_ptr(),
                        MEN.data_ptr(), MHN.data_ptr(), MFN.data_ptr(), GEN.data_ptr()]
            def spec(nprompt, target, maxpass):
                BAR.zero_()
                e = ext.launch_spec(PTS, [nprompt, target, maxpass], [EPS, 1e-5, SCALE, ATT_SCALE], grid)
                if e != 0:
                    raise RuntimeError("spec launch failed: " + ext.err(e))
            dts, tpp, accs = [], [], []
            for r in ref["ref"][:n_spec]:
                p = r["prompt"]
                reset()
                S["forced"][:len(p)].copy_(torch.tensor(p, dtype=torch.int32))
                CTRL.zero_()
                CTRL[1], CTRL[2] = p[0], p[1]
                spec(len(p), 1, len(p))
                torch.cuda.synchronize()
                g0 = int(CTRL[4])
                t1 = time.time()
                spec(len(p), GEN_LEN, 2 * GEN_LEN)
                torch.cuda.synchronize()
                dt = time.time() - t1
                c = CTRL.tolist()
                ngen, npass, nacc = c[4], c[5], c[6]
                dts.append(1000.0 * dt / (ngen - g0))
                tpp.append((npass + nacc) / max(npass, 1))
                accs.append(nacc / max(npass, 1))
            msd = sum(dts) / len(dts)
            row.update(spec_ms=msd, spec_tok_s=1000.0 / msd, tok_per_pass=sum(tpp) / len(tpp), accept=sum(accs) / len(accs))
            print("%s | SPEC: %.3f ms/tok (%.0f tok/s) | %.2f tok/pass (acc %.1f%%)"
                  % (name, msd, 1000.0 / msd, sum(tpp) / len(tpp), 100 * sum(accs) / len(accs)), flush=True)
        RESULTS[name] = row
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(RESULTS, open(os.path.join(OUT_DIR, "eka_moe_opt.json"), "w"), indent=1)
    VOL.commit()


# Variants: (name, NB, DG, MLAFIX, WSTEAL, UNIDOT, FUSED_GU, LPT_SORT, WSTEAL_MOE, LM_SPLIT)
DEFAULT_VARS = [
    ("NB2_ref",        2, 4, 1, 0, 0, 0, 0, 0, 0),
    ("NB2_unidot_lpt", 2, 4, 1, 0, 1, 0, 1, 0, 0),
    ("NB2_fus2",       2, 4, 1, 0, 1, 2, 1, 0, 0),
    ("NB4_ref",        4, 4, 1, 0, 0, 0, 0, 0, 0),
    ("NB4_unidot_lpt", 4, 4, 1, 0, 1, 0, 1, 0, 0),
    ("NB4_fus2",       4, 4, 1, 0, 1, 2, 1, 0, 0),
    ("NB4_wmoe",       4, 4, 1, 0, 1, 0, 1, 1, 0),
    ("NB4_lmsplit",    4, 4, 1, 0, 1, 0, 1, 0, 1),
]


@app.function(image=mk_image, gpu="H100", volumes={"/vol": VOL}, timeout=2 * 3600, memory=131072)
def mk_side(variants, refs, n_agree, n_speed, n_spec=8):
    return _body(variants, refs, n_agree, n_speed, n_spec)


@app.local_entrypoint()
def main(only: str = "", n_agree: int = 2, n_speed: int = 4, n_spec: int = 8):
    vars_use = [v for v in DEFAULT_VARS if not only or v[0] in only.split(",")]
    mk_side.remote(vars_use, "/vol/out/eka_sb_refs16.json", n_agree, n_speed, n_spec)
