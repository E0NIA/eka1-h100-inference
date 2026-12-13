"""eka_stage1.py -- Stage 1 for Fusion 1 on EKA-1 (H100):
  1. Centroid draft head (M4: K=4096, 5% rows) inside eka_spec (NB=2) vs full draft head in the same container.
  2. Trunk verify pass times (ms/pass) for NB=1, 2, 3, 4 on SPEED-Bench to lock down the NB=3/4 verify curve.
Run from this folder:   modal run eka_stage1.py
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
app = modal.App("eka1-stage1")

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
#define CENT MK_CENT
#define CENT_K 4096
#define CENT_TARGET 12800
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
#define SMF_CENT (HID + 3 * CENT_K + 16)
#define SMFT0 (SMF > SMF_MOE2 ? SMF : SMF_MOE2)
#define SMFT (SMFT0 > SMF_CENT ? SMFT0 : SMF_CENT)
#define SMB (SMFT * 4)
typedef __nv_bfloat16 bf16;
typedef int8_t wq;
#define WPAD 16
#if MK_NOINL
#define LAYERFN __device__ __noinline__
#define HOTFN __device__ __forceinline__
#else
#define LAYERFN __device__ __forceinline__
#define HOTFN __device__ __forceinline__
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
__device__ __forceinline__ int warp_sum_int(int v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float warp_min(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, o));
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
__device__ __forceinline__ int block_sum_int(int v, int* red) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  v = warp_sum_int(v);
  __syncthreads();
  if (lane == 0) red[w] = v;
  __syncthreads();
  if (w == 0) {
    int t = (lane < NWARP) ? red[lane] : 0;
    t = warp_sum_int(t);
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
HOTFN void rmsN(const bf16* src, const bf16* w, float* dst, float eps, float* red) {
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
template <class RP, class EP>
__device__ __forceinline__ void gemv_pair(int r0, int r1, int K, const float* xs, int xstr, const RP& rp,
                                          const EP& ep, float* part) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int GW = gridDim.x * NWARP;
  const int T = (r1 - r0) * 2;
  for (int base = blockIdx.x * NWARP; base < T; base += GW) {
    const int task = base + warp;
    const bool ok = task < T;
    const int row = r0 + (ok ? task / 2 : 0), j = task & 1;
    float acc[NB];
    bool use[NB];
    const float* xb[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int o = ok ? rp.xo(row, b) : -1;
      use[b] = o >= 0;
      xb[b] = xs + b * xstr + (o < 0 ? 0 : o);
      acc[b] = 0.f;
    }
    if (ok) dot_wn(reinterpret_cast<const wq*>(rp.w(row, j)), xb, use, 0, K, lane, K, acc);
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

template <int NR, bool WF32, class RP, class EP>
HOTFN void gemv_range(int r0, int r1, int S, int K, const float* xs, int xstr, const RP& rp,
                      const EP& ep, float* part) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int GW = gridDim.x * NWARP;
#if MK_PSPLIT
  if constexpr (NR == 2 && !WF32) {
    if (S == 1) { gemv_pair(r0, r1, K, xs, xstr, rp, ep, part); return; }
  }
#endif
  const int T = (r1 - r0) * S, kl = K / S;
  for (int base = blockIdx.x * NWARP; base < T; base += GW) {
    const int task = base + warp;
    const bool ok = task < T;
    const int row = r0 + (ok ? task / S : 0), k0 = (task % S) * kl;
    float acc[NR][NB];
    bool use[NB];
    const float* xb[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int o = ok ? rp.xo(row, b) : -1;
      use[b] = o >= 0;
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
          dot_wn(reinterpret_cast<const wq*>(rp.w(row, j)), xb, use, k0, k0 + kl, lane, K, acc[j]);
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
template <int NR, bool WF32, class RP, class EP>
__device__ __forceinline__ void gemv(int R, int K, const float* xs, int xstr, const RP& rp, const EP& ep, float* part) {
  const int GW = gridDim.x * NWARP;
  const int Rf = full_rows(R, GW);
  if (Rf > 0) gemv_range<NR, WF32>(0, Rf, 1, K, xs, xstr, rp, ep, part);
  if (R > Rf) gemv_range<NR, WF32>(Rf, R, pick_split(R - Rf, K, GW), K, xs, xstr, rp, ep, part);
}

// ------------------------------------------------------------------ row functors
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

// ------------------------------------------------------------------ epilogues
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

// ------------------------------------------------------------------ params, barrier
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
  // speculative decoding (NB = 2) + Centroid M4
  int* ctrl;
  bf16* xm; bf16* hfin;
  const long long* Lm;
  const void* ehw; const bf16* enw; const bf16* hnw; const bf16* mfn;
  int* gen; int nprompt; int target; int maxpass;
  const void* cent; const int* perm; const int* cstart; const int* csize;
  float* cscore; int* sel_start; int* sel_cum; int* sel_cnt;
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

// ------------------------------------------------------------------ Mamba-2 layer (3 stages)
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

// ------------------------------------------------------------------ latent MoE layer (4 stages)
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
LAYERFN void moe_layer(const KP& P, const long long* L, bf16* X, float* sm, float* red, float* part) {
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
                 SwiGLUEpi{P.act_sh}, part);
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
    for (int i = 0; i < NB * UMAX; ++i) urank[i] = -1;
    for (int b = 0; b < NB; ++b)
      for (int k = 0; k < TOPK; ++k) {
        const int e = ids[b * TOPK + k];
        int s = 0;
        while (s < n && uid[s] != e) ++s;
        if (s == n) uid[n++] = e;
        urank[b * UMAX + s] = k;
        kslot[b * TOPK + k] = s;
      }
    nU = n;
  }
  __syncthreads();
  gemv<2, false>(nU * FF, LAT, sm, LAT, ExpertPairRows{LP(F_E_EG, const void*), LP(F_E_EU, const void*), uid, urank},
                 ExpertActEpi{P.act_e, wts, urank}, part);
  gsync();
  #pragma unroll 1
  for (int b = 0; b < NB; ++b) stageN<TOPK * FF>(P.act_e + (size_t)b * TOPK * FF, sm + b * TOPK * FF);
  __syncthreads();
  gemv<1, false>(nU * LAT, FF, sm, TOPK * FF, ExpertDownRows{LP(F_E_ED, const void*), uid, urank}, PartEpi{P.part_e},
                 part);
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
                       float* part) {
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
    int HPI = NWARP;
    while (HPI * NB > AH) HPI >>= 1;
    while (HPI > 1 && nitem * (AH / (HPI / 2)) <= G) HPI >>= 1;
    const int NGR = AH / HPI, nwork = nitem * NGR;
    float* Ql = sm;
    float* Qp = Ql + AH * KVR;
    float* Ks = Qp + AH * ROPE;
    bf16* Cs = reinterpret_cast<bf16*>(Ks + ACH * KST);
    for (int wk = blockIdx.x; wk < nwork; wk += G) {
      const int item = wk / NGR, h0 = (wk % NGR) * HPI;
      const int t0 = item * ACH, n = min(ACH, Tm - t0);
      __syncthreads();
      #pragma unroll
      for (int b = 0; b < NB; ++b) {
        const int pb = pos + b;
        for (int i = tid; i < HPI * KVR / 8; i += NTH) {
          float f[8];
          unpack8(__ldcg(reinterpret_cast<const uint4*>(P.qlat + (size_t)b * AH * KVR + (size_t)h0 * KVR) + i), f);
          #pragma unroll
          for (int k = 0; k < 8; ++k) Ql[b * HPI * KVR + i * 8 + k] = f[k];
        }
        for (int e = tid; e < HPI * ROPE / 2; e += NTH) {
          const int h = e / (ROPE / 2), i = e % (ROPE / 2), hg = h0 + h;
          const bf16* qp = P.qpe + (size_t)b * AH * ROPE;
          const float x0 = ldb(qp + hg * ROPE + 2 * i), x1 = ldb(qp + hg * ROPE + 2 * i + 1);
          const float c = b2f(P.cosT[(size_t)pb * (ROPE / 2) + i]), sn = b2f(P.sinT[(size_t)pb * (ROPE / 2) + i]);
          Qp[b * HPI * ROPE + h * ROPE + 2 * i] = rndb(x0 * c - x1 * sn);
          Qp[b * HPI * ROPE + h * ROPE + 2 * i + 1] = rndb(x1 * c + x0 * sn);
        }
      }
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
      __syncthreads();
      if (warp < HPI) {
        const int hh = h0 + warp, t = lane;
        const unsigned* crow = reinterpret_cast<const unsigned*>(Cs + t * CST);
        #pragma unroll 1
        for (int b = 0; b < NB; ++b) {
          const int nb = min(ACH, pos + b + 1 - t0);
          if (nb <= 0) continue;
          const float* q = Ql + b * HPI * KVR + warp * KVR;
          const float* qr = Qp + b * HPI * ROPE + warp * ROPE;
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
  gsync();
  {
    const int G = gridDim.x;
    const int hh = blockIdx.x % AH, sub = blockIdx.x / AH, nsub = G / AH + (hh < G % AH ? 1 : 0);
    const int c = tid % KVR, half = tid / KVR;
    const bf16* kvb = LP(F_A_KVB, const bf16*);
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
  gsync();
  #pragma unroll 1
  for (int b = 0; b < NB; ++b) stageN<AH * VD>(P.vout + (size_t)b * AH * VD, sm + b * AH * VD);
  __syncthreads();
  gemv<1, false>(HID, AH * VD, sm, AH * VD, PlainRows{LP(F_A_O, const void*), AH * VD, 1}, ResidEpi{X}, part);
}

// ------------------------------------------------------------------ the kernel: nsteps passes of NB tokens
__global__ void __launch_bounds__(NTH, 1) eka_mk(KP P) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float red[NWARP + 1];
  __shared__ float part[NWARP * 2 * NB];
  __shared__ float wv[NB][NWARP];
  __shared__ int wi[NB][NWARP];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gt = blockIdx.x * NTH + tid, GT = gridDim.x * NTH;
  const int gw = blockIdx.x * NWARP + warp, GW = gridDim.x * NWARP;
  if (tid == 0) { g_barp = P.bar; g_epoch = 0u; g_tssp = P.tss; g_tsn = -1; }
  __syncthreads();
  int mamc = 0;
  for (int step = 0; step < P.nsteps; ++step) {
    const int pos = P.pos0 + step * NB;
    const bool pr = P.ts != nullptr && step == P.ts_step && blockIdx.x == 0 && tid == 0;
    if (tid == 0) g_tsn = (pr) ? 0 : -1;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int i = step * NB + b;
      const int tk = (i < P.nforced) ? P.forced[i] : __ldcg(P.tok + b);
      for (int e = gt; e < HID; e += GT) P.x[b * HID + e] = P.embed[(size_t)tk * HID + e];
    }
    gsync();
    if (pr) P.ts[0] = gtime();
    for (int l = 0; l < NLAYER; ++l) {
      const long long* L = P.L + (size_t)l * NF;
      const int ty = (int)L[F_TYPE];
      if (ty == 0) mamba_layer(P, L, P.x, sm, red, part, mamc++, 0);
      else if (ty == 1) moe_layer(P, L, P.x, sm, red, part);
      else mla_layer(P, L, P.x, pos, sm, red, part);
      gsync();
      if (pr) P.ts[1 + l] = gtime();
    }
    #pragma unroll 1
    for (int b = 0; b < NB; ++b) rmsN<HID>(P.x + b * HID, P.fnorm, sm + b * HID, P.eps, red);
    float bv[NB]; int bi[NB];
    const float* xb[NB];
    bool use[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) { bv[b] = NEG_INF; bi[b] = 0x7fffffff; xb[b] = sm + b * HID; use[b] = true; }
    for (int r = gw; r < VOCAB; r += GW) {
      float d[NB];
      dot_wn<MK_LMG>(wrow(P.lmhead, r, HID), xb, use, 0, HID, lane, HID, d);
      #pragma unroll
      for (int b = 0; b < NB; ++b) {
        const float v = rndb(d[b]);
        if (v > bv[b] || (v == bv[b] && r < bi[b])) { bv[b] = v; bi[b] = r; }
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
    if (blockIdx.x == 0 && warp < NB) {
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
      if (lane == 0) {
        const int tok_id = CENT ? P.perm[ii] : ii;
        P.out[step * NB + b] = tok_id; P.tok[b] = tok_id;
      }
    }
    gsync();
    if (pr) P.ts[1 + NLAYER] = gtime();
  }
}

#if NB == 2
__device__ __forceinline__ void head_argmax(const KP& P, const float* const* xb, const bool* use, int* dst,
                                            float (*wv)[NWARP], int (*wi)[NWARP]) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gw = blockIdx.x * NWARP + warp, GW = gridDim.x * NWARP;
  float bv[NB]; int bi[NB];
  #pragma unroll
  for (int b = 0; b < NB; ++b) { bv[b] = NEG_INF; bi[b] = 0x7fffffff; }
  for (int r = gw; r < VOCAB; r += GW) {
    float d[NB] = {0.f, 0.f};
    dot_wn<MK_LMG>(wrow(P.lmhead, r, HID), xb, use, 0, HID, lane, HID, d);
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      if (!use[b]) continue;
      const float v = rndb(d[b]);
      if (v > bv[b] || (v == bv[b] && r < bi[b])) { bv[b] = v; bi[b] = r; }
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
    if (lane == 0) dst[b] = CENT ? P.perm[ii] : ii;
  }
  gsync();
}

__device__ __forceinline__ void head_argmax_cent(const KP& P, float* sm, int* dst, float* red,
                                                 float (*wv)[NWARP], int (*wi)[NWARP]) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gw = blockIdx.x * NWARP + warp, GW = gridDim.x * NWARP;
  const float* xb[NB] = {sm, sm};
  const bool use[NB] = {true, false};
  for (int c = gw; c < CENT_K; c += GW) {
    float d[NB] = {0.f, 0.f};
    dot_wn<4>(wrow(P.cent, c, HID), xb, use, 0, HID, lane, HID, d);
    if (lane == 0) P.cscore[c] = d[0];
  }
  gsync();
  if (blockIdx.x == 0) {
    float* sc_sm = sm + HID;
    int* sz_sm = reinterpret_cast<int*>(sc_sm + CENT_K);
    int* red_i = reinterpret_cast<int*>(red);
    float mn = 1e30f, mx = -1e30f;
    for (int c = tid; c < CENT_K; c += NTH) {
      const float v = __ldcg(P.cscore + c);
      sc_sm[c] = v;
      sz_sm[c] = __ldg(P.csize + c);
      mn = fminf(mn, v);
      mx = fmaxf(mx, v);
    }
    mn = warp_min(mn); mx = warp_max(mx);
    __syncthreads();
    if (lane == 0) red[warp] = mn;
    __syncthreads();
    if (warp == 0) {
      float t = (lane < NWARP) ? red[lane] : 1e30f;
      t = warp_min(t);
      if (lane == 0) red[NWARP] = t;
    }
    __syncthreads();
    float lo = red[NWARP];
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (warp == 0) {
      float t = (lane < NWARP) ? red[lane] : -1e30f;
      t = warp_max(t);
      if (lane == 0) red[NWARP] = t;
    }
    __syncthreads();
    float hi = red[NWARP];
    for (int it = 0; it < 24; ++it) {
      const float mid = 0.5f * (lo + hi);
      int lc = 0;
      for (int c = tid; c < CENT_K; c += NTH) if (sc_sm[c] >= mid) lc += sz_sm[c];
      const int cnt = block_sum_int(lc, red_i);
      if (cnt >= CENT_TARGET) lo = mid; else hi = mid;
    }
    if (tid == 0) {
      const float T = lo;
      int nsel = 0, tot = 0;
      for (int c = 0; c < CENT_K; ++c) {
        if (sc_sm[c] > T) {
          P.sel_start[nsel] = P.cstart[c];
          P.sel_cum[nsel] = tot;
          tot += sz_sm[c];
          ++nsel;
        }
      }
      if (tot < CENT_TARGET) {
        for (int c = 0; c < CENT_K && tot < CENT_TARGET; ++c) {
          if (sc_sm[c] == T) {
            P.sel_start[nsel] = P.cstart[c];
            P.sel_cum[nsel] = tot;
            tot += sz_sm[c];
            ++nsel;
          }
        }
      }
      P.sel_cum[nsel] = tot;
      P.sel_cnt[0] = nsel;
      P.sel_cnt[1] = tot;
    }
  }
  gsync();
  const int nsel = __ldcg(P.sel_cnt + 0), total_rows = __ldcg(P.sel_cnt + 1);
  int* sm_start = reinterpret_cast<int*>(sm + HID);
  int* sm_cum = sm_start + CENT_K;
  for (int i = tid; i < nsel; i += NTH) sm_start[i] = __ldcg(P.sel_start + i);
  for (int i = tid; i <= nsel; i += NTH) sm_cum[i] = __ldcg(P.sel_cum + i);
  __syncthreads();
  float bv = NEG_INF; int bi = 0x7fffffff;
  for (int idx = gw; idx < total_rows; idx += GW) {
    int lo = 0, hi = nsel - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (sm_cum[mid] <= idx) lo = mid; else hi = mid - 1;
    }
    const int r = sm_start[lo] + (idx - sm_cum[lo]);
    float d[NB] = {0.f, 0.f};
    dot_wn<MK_LMG>(wrow(P.lmhead, r, HID), xb, use, 0, HID, lane, HID, d);
    const float v = rndb(d[0]);
    if (v > bv || (v == bv && r < bi)) { bv = v; bi = r; }
  }
  if (lane == 0) { wv[0][warp] = bv; wi[0][warp] = bi; }
  __syncthreads();
  if (tid == 0) {
    float bb = wv[0][0]; int ii = wi[0][0];
    for (int w = 1; w < NWARP; ++w) if (wv[0][w] > bb || (wv[0][w] == bb && wi[0][w] < ii)) { bb = wv[0][w]; ii = wi[0][w]; }
    P.bval[blockIdx.x] = bb; P.bidx[blockIdx.x] = ii;
  }
  gsync();
  if (blockIdx.x == 0 && warp == 0) {
    float bb = NEG_INF; int ii = 0x7fffffff;
    for (int k = lane; k < (int)gridDim.x; k += 32) {
      const float v = __ldcg(P.bval + k); const int id = __ldcg(P.bidx + k);
      if (v > bb || (v == bb && id < ii)) { bb = v; ii = id; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bb, o);
      const int oi = __shfl_xor_sync(0xffffffffu, ii, o);
      if (ov > bb || (ov == bb && oi < ii)) { bb = ov; ii = oi; }
    }
    if (lane == 0) dst[0] = P.perm[ii];
  }
  gsync();
}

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
    gsync();
    for (int l = 0; l < NLAYER; ++l) {
      const long long* L = P.L + (size_t)l * NF;
      const int ty = (int)L[F_TYPE];
      if (ty == 0) mamba_layer(P, L, P.x, sm, red, part, mamc++, csel);
      else if (ty == 1) moe_layer(P, L, P.x, sm, red, part);
      else mla_layer(P, L, P.x, pos, sm, red, part);
      gsync();
    }
    #pragma unroll 1
    for (int b = 0; b < NB; ++b) rmsN<HID>(P.x + b * HID, P.fnorm, sm + b * HID, P.eps, red);
    if (blockIdx.x == 0)
      for (int i = tid; i < NB * HID; i += NTH) P.hfin[i] = f2b(sm[i]);
    {
      const float* xb[NB] = {sm, sm + HID};
      const bool use[NB] = {true, true};
      head_argmax(P, xb, use, P.tok, wv, wi);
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
    mla_layer(P, P.Lm, P.xm, pos, sm, red, part);
    gsync();
    moe_layer(P, P.Lm + NF, P.xm, sm, red, part);
    gsync();
    const int bs = acc ? 1 : 0;
    rmsN<HID>(P.xm + bs * HID, P.mfn, sm, P.eps, red);
    if constexpr (CENT == 1) {
      head_argmax_cent(P, sm, P.tok + 2, red, wv, wi);
    } else {
      const float* xb[NB] = {sm, sm};
      const bool use[NB] = {true, false};
      head_argmax(P, xb, use, P.tok + 2, wv, wi);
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
  p.perm = (const int*)pt[i++];
  p.nforced = (int)iv[0]; p.nsteps = (int)iv[1]; p.pos0 = (int)iv[2]; p.ts_step = (int)iv[3];
  p.eps = (float)fv[0]; p.gn_eps = (float)fv[1]; p.scale = (float)fv[2]; p.att_scale = (float)fv[3];
  void* args[] = {(void*)&p};
  cudaFuncSetAttribute(eka_mk, cudaFuncAttributeMaxDynamicSharedMemorySize, SMB);
  return (int64_t)cudaLaunchCooperativeKernel((const void*)eka_mk, dim3((unsigned)grid), dim3(NTH), args, SMB, 0);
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
  p.perm = (const int*)pt[i++];
  p.ctrl = (int*)pt[i++]; p.xm = (bf16*)pt[i++]; p.hfin = (bf16*)pt[i++]; p.Lm = (const long long*)pt[i++];
  p.ehw = (const void*)pt[i++]; p.enw = (const bf16*)pt[i++]; p.hnw = (const bf16*)pt[i++]; p.mfn = (const bf16*)pt[i++];
  p.gen = (int*)pt[i++];
  p.cent = (const void*)pt[i++]; p.cstart = (const int*)pt[i++]; p.csize = (const int*)pt[i++];
  p.cscore = (float*)pt[i++]; p.sel_start = (int*)pt[i++]; p.sel_cum = (int*)pt[i++]; p.sel_cnt = (int*)pt[i++];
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


def _body(nbs, refs, n_agree, n_speed, n_spec=16):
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
    W_lm_raw = get("output_layer.weight")
    LMH_FULL = q8(W_lm_raw)

    # K=4096 centroids for M4 draft head
    K_CENT = 4096
    Wf = W_lm_raw.to(dev).float()
    g_k = torch.Generator(device=dev).manual_seed(0)
    C = Wf[torch.randperm(VOCAB, generator=g_k, device=dev)[:K_CENT]].clone()
    for _ in range(12):
        a = torch.cat([(Wf[i:i + 32768] @ C.T - 0.5 * (C * C).sum(-1)).argmax(-1) for i in range(0, VOCAB, 32768)])
        cnt = torch.bincount(a, minlength=K_CENT).float()
        S_acc = torch.zeros_like(C).index_add_(0, a, Wf)
        ok = cnt > 0
        C[ok] = S_acc[ok] / cnt[ok, None]
    a = torch.cat([(Wf[i:i + 32768] @ C.T - 0.5 * (C * C).sum(-1)).argmax(-1) for i in range(0, VOCAB, 32768)])
    perm = torch.argsort(a, stable=True).to(torch.int32).contiguous()
    csize = torch.bincount(a, minlength=K_CENT).to(torch.int32).contiguous()
    cstart = (torch.cumsum(csize, 0) - csize).to(torch.int32).contiguous()
    LMH_PERM = q8(Wf[perm])
    CENTW = q8(C)
    del Wf, C, a, W_lm_raw, S_acc
    TABLE = table.to(dev)
    torch.cuda.empty_cache()
    print("weights loaded (W8 + K=4096 centroids) in %.0f s | %.1f GB on the GPU" % (
        time.time() - t0, torch.cuda.memory_allocated() / 1e9), flush=True)

    QA = QLR + KVR + ROPE
    NIT = (MAXPOS + 31) // 32
    RESULTS = {}
    GREEDY = {}
    for NB, DG, NI, PS, CENT in nbs:
        LMG = 4 if NB >= 3 else 8
        key = "NB%d_G%d%s%s%s" % (NB, DG, "_noinl" if NI else "", "_psplit" if PS else "", "_cent" if CENT else "")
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
        LMH_USE = LMH_PERM if CENT else LMH_FULL
        PT = [TABLE.data_ptr(), EMB.data_ptr(), FNORM.data_ptr(), LMH_USE.data_ptr(), COS.data_ptr(), SIN.data_ptr()] + \
             [S[k].data_ptr() for k in ORDER] + [BAR.data_ptr(), TS.data_ptr(), TSS.data_ptr(), perm.data_ptr()]
        defs = dict(HID=HID, DIN=DIN, NH=NH, HP=HP, NS=NS, NG=NG, LAT=LAT, FF=FF, SFF=SFF, NE=NE, TOPK=TOPK, AH=AH,
                    QLR=QLR, KVR=KVR, NOPE=NOPE, ROPE=ROPE, VD=VD, VOCAB=VOCAB, NLAYER=NLAYER, MAXPOS=MAXPOS, NB=NB,
                    DGRP=DG, NOINL=NI, PSPLIT=PS, LMG=LMG, CENT=CENT)
        cc = torch.cuda.get_device_capability(0)
        arch = "%d%d" % cc
        flags = ["-O3", "-gencode=arch=compute_%s,code=sm_%s" % (arch, arch), "-lineinfo", "-std=c++17"]
        flags += ["-DMK_%s=%d" % (k, v) for k, v in defs.items()]
        nm = "eka_s1_" + hashlib.sha1((CUDA_SRC + repr(sorted(defs.items()))).encode()).hexdigest()[:10]
        tb = time.time()
        ext = cpp_extension.load_inline(name=nm, cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                                        functions=["launch", "launch_spec", "info", "err"], extra_cuda_cflags=flags,
                                        extra_cflags=["-O3"])
        nsm, occ, regs, spill = ext.info()
        grid = nsm
        print("=" * 78)
        print("%s | built in %.0f s | grid %d (%d/SM possible) | %d regs | %d B spill"
              % (key, time.time() - tb, grid, occ, regs, spill), flush=True)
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

        # Agreement check (only on NB=1,2,4; NB=3 pads sequence cleanly too)
        agree, ntot, acat = 0, 0, {}
        cats = ref.get("ref_cats", ["all"] * len(ref["ref"]))
        for r, c in list(zip(ref["ref"], cats))[:n_agree]:
            p, g = r["prompt"], r["gen"]
            reset()
            seq = p + g[:-1]
            npass = (len(seq) + NB - 1) // NB
            run(seq + [0] * (npass * NB - len(seq)), npass, 0)
            torch.cuda.synchronize()
            pred = S["out"][len(p) - 1:len(p) - 1 + len(g)].tolist()
            ag = sum(int(x == y) for x, y in zip(pred, g))
            agree += ag
            ntot += len(g)
            v = acat.setdefault(c, [0, 0])
            v[0] += ag
            v[1] += len(g)
        print("  agreement with vLLM bf16 over %d refs: %.2f%% | %s" % (
            n_agree, 100 * agree / max(ntot, 1), " ".join("%s %.2f%%" % (k, 100 * v[0] / v[1]) for k, v in acat.items())),
            flush=True)

        # Timing: forced passes over reference continuation after forced prefill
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
        print("  per pass: Mamba %.1f us x23 | MoE %.1f x23 | MLA %.1f x6 | lm_head+argmax %.0f" % (
            sum(per["M"]) / 23, sum(per["E"]) / 23, sum(per["*"]) / 6, lm_us), flush=True)
        ms_pass = sum(times) / max(len(times), 1)
        RESULTS[key] = dict(ms_pass=ms_pass, ms_token=ms_pass / NB, agree=agree / max(ntot, 1), regs=regs, spill=spill)
        print("%s | %.3f ms per trunk pass of %d tokens (%.3f ms/tok) | agreement %.2f%%"
              % (key, ms_pass, NB, ms_pass / NB, 100 * agree / max(ntot, 1)), flush=True)

        n_dec = min(n_spec, len(ref["ref"]))
        if NB == 1 and n_dec > 0:
            dts, seqs = [], []
            for r in ref["ref"][:n_dec]:
                p = r["prompt"]
                reset()
                run(p, len(p), 0)
                torch.cuda.synchronize()
                last = int(S["out"][len(p) - 1])
                t1 = time.time()
                run([], GEN_LEN - 1, len(p), start=[last])
                torch.cuda.synchronize()
                dts.append(1000.0 * (time.time() - t1) / (GEN_LEN - 1))
                seqs.append([last] + S["out"][:GEN_LEN - 1].tolist())
            GREEDY["seqs"] = seqs
            print("%s | SPEED-Bench greedy decode: %.3f ms/token | %.0f tok/s | %d prompts x %d tokens"
                  % (key, sum(dts) / len(dts), 1000.0 * len(dts) / sum(dts), n_dec, GEN_LEN), flush=True)
        elif NB == 2 and n_dec > 0:
            XM, HFIN = z(NB * HID), z(NB * HID)
            CTRL = torch.zeros(16, dtype=torch.int32, device=dev)
            GEN = torch.zeros(MAXPOS + 16, dtype=torch.int32, device=dev)
            CSCORE = torch.zeros(K_CENT, dtype=torch.float32, device=dev)
            SEL_START = torch.zeros(K_CENT, dtype=torch.int32, device=dev)
            SEL_CUM = torch.zeros(K_CENT + 1, dtype=torch.int32, device=dev)
            SEL_CNT = torch.zeros(4, dtype=torch.int32, device=dev)
            PTS = PT + [CTRL.data_ptr(), XM.data_ptr(), HFIN.data_ptr(), TABLEM.data_ptr(), MEH.data_ptr(),
                        MEN.data_ptr(), MHN.data_ptr(), MFN.data_ptr(), GEN.data_ptr(),
                        CENTW.data_ptr(), cstart.data_ptr(), csize.data_ptr(),
                        CSCORE.data_ptr(), SEL_START.data_ptr(), SEL_CUM.data_ptr(), SEL_CNT.data_ptr()]

            def spec(nprompt, target, maxpass):
                BAR.zero_()
                e = ext.launch_spec(PTS, [nprompt, target, maxpass], [EPS, 1e-5, SCALE, ATT_SCALE], grid)
                if e != 0:
                    raise RuntimeError("spec launch failed: " + ext.err(e))

            dts, tpp, accs, same, pref, tot = [], [], [], 0, [], 0
            for i, r in enumerate(ref["ref"][:n_dec]):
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
                gen = GEN[:GEN_LEN].tolist()
                if GREEDY.get("seqs"):
                    gr = GREEDY["seqs"][i]
                    same += sum(int(a_ == b_) for a_, b_ in zip(gen, gr))
                    tot += min(len(gen), len(gr))
                    pref.append(next((k for k in range(min(len(gen), len(gr))) if gen[k] != gr[k]), min(len(gen), len(gr))))
            msd = sum(dts) / len(dts)
            RESULTS[key].update(spec_ms_token=msd, spec_tok_s=1000.0 / msd, tok_per_pass=sum(tpp) / len(tpp),
                                accept=sum(accs) / len(accs))
            print("%s | SPEC (MTP, %s draft) on SPEED-Bench: %.3f ms/token | %.0f tok/s | %.2f tok/pass | "
                  "acceptance %.1f%% | %d prompts x %d tokens" % (
                      key, "centroid K=4096 5%" if CENT else "full 256k", msd, 1000.0 / msd,
                      sum(tpp) / len(tpp), 100 * sum(accs) / len(accs), n_dec, GEN_LEN), flush=True)
            if tot:
                print("  spec output vs NB=1 greedy: %.2f%% equal | first div median %d"
                      % (100 * same / tot, sorted(pref)[len(pref) // 2]), flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(RESULTS, open(os.path.join(OUT_DIR, "eka_stage1.json"), "w"), indent=1)
    VOL.commit()


@app.function(image=mk_image, gpu="H100", volumes={"/vol": VOL}, timeout=2 * 3600, memory=131072)
def mk_side(nbs, refs, n_agree, n_speed, n_spec=16):
    return _body(nbs, refs, n_agree, n_speed, n_spec)


@app.local_entrypoint()
def main(nbs: str = "1:8:0:1:0,2:4:0:1:0,2:4:0:1:1,3:4:1:1:0,4:4:1:1:0",
         n_agree: int = 4, n_speed: int = 4, n_spec: int = 16):
    """--nbs NB:GROUP:NOINL:PSPLIT:CENT,..."""
    mk_side.remote([tuple(int(y) for y in x.split(":")) for x in nbs.split(",")],
                   "/vol/out/eka_sb_refs16.json", n_agree, n_speed, n_spec)
