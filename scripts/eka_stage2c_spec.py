"""eka_stage2c_spec.py -- Step 2C (#2): Full End-to-End EKA-1 Speculative Decoding on H100.

Combines:
  - #3 Winning CUDA Graph trunk verify (NB=1..4, 0B-spill high-occupancy GEMVs, 4 CTAs/SM lm_dots, 8-slot rolling Mamba state)
  - MoE union ablation: FUSED_GU=0 (separate gate/up) vs FUSED_GU=2 (dot_gu_core<1..4>)
  - Step 2B 97.98M DenseEagle3Drafter (fc_fusion(h14,h35,hfin) -> enorm/hnorm/eh_proj -> MLA -> DenseSwiGLU(5376)) in W8
  - K=4096 Centroid 5% sorted shortlist draft head with exact online softmax probability
  - #1 Bayes optimal joint-probability stopping (NB in {1,2,3,4}) vs Fixed NB=4 ablation vs NB=1 No-Spec baseline
"""
import modal, os

REPO_DIR = "/vol/repo"
REF_JSON = "/vol/out/eka_sb_refs16.json"
DR_PT = "/vol/out/eka_stage2b_drafter.pt"
BUNDLE_PT = "/vol/out/stage2b_shards/eval_bundle.pt"
OUT_JSON = "/vol/out/eka_stage2c_spec.json"
MAXPOS = 2112
GEN_LEN = 1024

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
IMG = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
       .pip_install("torch", index_url="https://download.pytorch.org/whl/cu129")
       .pip_install("ninja", "numpy", "safetensors")
       .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "9.0"}))
app = modal.App("eka1-stage2c-spec")

CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <vector>
#include <string>
#include <cstring>

#define HID MK_HID
#define DIN MK_DIN
#define NH MK_NH
#define HP MK_HP
#define NS MK_NS
#define NG MK_NG
#define LAT MK_LAT
#define FF MK_FF
#define SFF MK_SFF
#define DFF MK_DFF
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
#define KCEN 4096

#define NTH_BIG 512
#define NWARP_BIG 16
#define NTH_G 256
#define NWARP_G 8

#define NCONV (DIN + 2 * NG * NS)
#define NIN (DIN + NCONV + NH)
#define GS (DIN / NG)
#define CW 4
#define QHD (NOPE + ROPE)
#define CST (KVR + 2)
#define KST (ROPE + 1)
#define ACH 32
#define NIT ((MAXPOS + ACH - 1) / ACH)
#define NEG_INF __int_as_float(0xff800000)
#define SMF_ATT (AH * KVR + AH * ROPE + ACH * KST + (ACH * CST) / 2 + 64)

typedef __nv_bfloat16 bf16;
typedef int8_t wq;
#define WPAD 16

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
template <int NWARP_T>
__device__ __forceinline__ float block_sum(float v, float* red) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) red[w] = v;
  __syncthreads();
  if (w == 0) {
    float t = (lane < NWARP_T) ? red[lane] : 0.f;
    t = warp_sum(t);
    if (lane == 0) red[NWARP_T] = t;
  }
  __syncthreads();
  return red[NWARP_T];
}
__device__ __forceinline__ void unpack8(const uint4& u, float* f) {
  const float2 a = u2f2(u.x), b = u2f2(u.y), c = u2f2(u.z), d = u2f2(u.w);
  f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y; f[4] = c.x; f[5] = c.y; f[6] = d.x; f[7] = d.y;
}
template <int N, int NTH_T = NTH_G>
__device__ __forceinline__ void rmsN(const bf16* src, const bf16* w, float* dst, float eps, float* red) {
  constexpr int NWARP_T = NTH_T >> 5;
  constexpr int C = N / 8, IT = (C + NTH_T - 1) / NTH_T;
  const uint4* s4 = reinterpret_cast<const uint4*>(src);
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  uint4 u[IT], wv[IT];
  #pragma unroll
  for (int j = 0; j < IT; ++j) {
    const int c = threadIdx.x + j * NTH_T;
    if (c < C) { u[j] = __ldcg(s4 + c); wv[j] = __ldg(w4 + c); }
  }
  float ss = 0.f;
  #pragma unroll
  for (int j = 0; j < IT; ++j) {
    const int c = threadIdx.x + j * NTH_T;
    if (c < C) {
      float f[8]; unpack8(u[j], f);
      #pragma unroll
      for (int k = 0; k < 8; ++k) ss += f[k] * f[k];
    }
  }
  ss = block_sum<NWARP_T>(ss, red);
  const float r = rsqrtf(ss / (float)N + eps);
  #pragma unroll
  for (int j = 0; j < IT; ++j) {
    const int c = threadIdx.x + j * NTH_T;
    if (c < C) {
      float f[8], g[8]; unpack8(u[j], f); unpack8(wv[j], g);
      #pragma unroll
      for (int k = 0; k < 8; ++k) dst[c * 8 + k] = rndb(f[k] * r * g[k]);
    }
  }
  __syncthreads();
}
template <int N, int NTH_T = NTH_G>
__device__ __forceinline__ void stageN(const bf16* src, float* dst) {
  constexpr int C = N / 8, IT = (C + NTH_T - 1) / NTH_T;
  const uint4* s4 = reinterpret_cast<const uint4*>(src);
  uint4 u[IT];
  #pragma unroll
  for (int j = 0; j < IT; ++j) {
    const int c = threadIdx.x + j * NTH_T;
    if (c < C) u[j] = __ldcg(s4 + c);
  }
  #pragma unroll
  for (int j = 0; j < IT; ++j) {
    const int c = threadIdx.x + j * NTH_T;
    if (c < C) {
      float f[8]; unpack8(u[j], f);
      *reinterpret_cast<float4*>(dst + c * 8) = make_float4(f[0], f[1], f[2], f[3]);
      *reinterpret_cast<float4*>(dst + c * 8 + 4) = make_float4(f[4], f[5], f[6], f[7]);
    }
  }
}
template <int N, int NTH_T = NTH_G>
__device__ __forceinline__ void stageF(const float* src, float* dst) {
  constexpr int C = N / 4, IT = (C + NTH_T - 1) / NTH_T;
  const float4* s4 = reinterpret_cast<const float4*>(src);
  float4* d4 = reinterpret_cast<float4*>(dst);
  #pragma unroll
  for (int j = 0; j < IT; ++j) {
    const int c = threadIdx.x + j * NTH_T;
    if (c < C) d4[c] = s4[c];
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

template <int NT, int GRP, int MAXI = 12>
__device__ __forceinline__ void dot_core(const wq* __restrict__ w, const float* x0, const float* x1,
                                         const float* x2, const float* x3, int k0, int k1, int lane,
                                         int K, float& r0, float& r1, float& r2, float& r3) {
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f, c0 = 0.f, c1 = 0.f, d0 = 0.f, d1 = 0.f;
  const int r = (((k0 >> 4) + lane) >> 1) & 3;
  const int c0_ = (k0 >> 4) + lane, ce = k1 >> 4;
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

template <int NB, int GRP = MK_DGRP, int MAXI = 12>
__device__ __forceinline__ void dot_wn(const wq* __restrict__ w, const float* const* xb, const bool* use, int k0, int k1,
                                       int lane, int K, float* res) {
  if constexpr (NB == 1) {
    float t1, t2, t3;
    if (use[0]) dot_core<1, GRP, MAXI>(w, xb[0], xb[0], xb[0], xb[0], k0, k1, lane, K, res[0], t1, t2, t3);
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
    float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
    if (nt == 1) dot_core<1, GRP, MAXI>(w, x0, x0, x0, x0, k0, k1, lane, K, r0, r1, r2, r3);
    else if (nt == 2) dot_core<2, GRP, MAXI>(w, x0, x1, x0, x0, k0, k1, lane, K, r0, r1, r2, r3);
    else if constexpr (NB >= 3) {
      if (nt == 3) dot_core<3, GRP, MAXI>(w, x0, x1, x2, x0, k0, k1, lane, K, r0, r1, r2, r3);
      else if constexpr (NB >= 4) { if (nt == 4) dot_core<4, GRP, MAXI>(w, x0, x1, x2, x3, k0, k1, lane, K, r0, r1, r2, r3); }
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

template <int NT>
__device__ __forceinline__ void dot_gu_core(const wq* __restrict__ wg, const wq* __restrict__ wu,
                                            const float* x0, const float* x1, const float* x2, const float* x3,
                                            int lane, int K,
                                            float& rg0, float& rg1, float& rg2, float& rg3,
                                            float& ru0, float& ru1, float& ru2, float& ru3) {
  const uint4* w4g = reinterpret_cast<const uint4*>(wg);
  const uint4* w4u = reinterpret_cast<const uint4*>(wu);
  float ga0 = 0.f, ga1 = 0.f, gb0 = 0.f, gb1 = 0.f, gc0 = 0.f, gc1 = 0.f, gd0 = 0.f, gd1 = 0.f;
  float ua0 = 0.f, ua1 = 0.f, ub0 = 0.f, ub1 = 0.f, uc0 = 0.f, uc1 = 0.f, ud0 = 0.f, ud1 = 0.f;
  const int r = (lane >> 1) & 3;
  const int ce = K >> 4;
  constexpr int GRP2 = 3;
  uint4 ug[GRP2], uu[GRP2];
  #pragma unroll
  for (int i = 0; i < GRP2; ++i) {
    const int c = lane + 32 * i;
    if (c < ce) { ug[i] = ldw(w4g + c); uu[i] = ldw(w4u + c); }
  }
  #pragma unroll
  for (int i = 0; i < GRP2; ++i) {
    const int c = lane + 32 * i;
    if (c < ce) {
      fma16s<NT>(ug[i], x0, x1, x2, x3, c * 16, r, ga0, ga1, gb0, gb1, gc0, gc1, gd0, gd1);
      fma16s<NT>(uu[i], x0, x1, x2, x3, c * 16, r, ua0, ua1, ub0, ub1, uc0, uc1, ud0, ud1);
    }
  }
  const float sg = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(wg) + K));
  const float su = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(wu) + K));
  rg0 = warp_sum(ga0 + ga1) * sg; ru0 = warp_sum(ua0 + ua1) * su;
  if constexpr (NT >= 2) { rg1 = warp_sum(gb0 + gb1) * sg; ru1 = warp_sum(ub0 + ub1) * su; }
  if constexpr (NT >= 3) { rg2 = warp_sum(gc0 + gc1) * sg; ru2 = warp_sum(uc0 + uc1) * su; }
  if constexpr (NT >= 4) { rg3 = warp_sum(gd0 + gd1) * sg; ru3 = warp_sum(ud0 + ud1) * su; }
}

template <int NB, bool VAR>
__device__ __forceinline__ void dot_gu_dispatch(const wq* __restrict__ wg, const wq* __restrict__ wu,
                                                const float* const* xb, const bool* use, int lane, int K,
                                                float* rg, float* ru) {
  if constexpr (NB == 1) {
    float t1, t2, t3, u1, u2, u3;
    if (!VAR || use[0]) dot_gu_core<1>(wg, wu, xb[0], xb[0], xb[0], xb[0], lane, K, rg[0], t1, t2, t3, ru[0], u1, u2, u3);
  } else {
    const float* x0 = nullptr; const float* x1 = nullptr; const float* x2 = nullptr; const float* x3 = nullptr;
    int nt = 0;
    if constexpr (!VAR) {
      nt = NB; x0 = xb[0]; x1 = xb[1];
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
    float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f, u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
    if (nt == 1) dot_gu_core<1>(wg, wu, x0, x0, x0, x0, lane, K, g0, g1, g2, g3, u0, u1, u2, u3);
    else if (nt == 2) dot_gu_core<2>(wg, wu, x0, x1, x0, x0, lane, K, g0, g1, g2, g3, u0, u1, u2, u3);
    else if constexpr (NB >= 3) {
      if (nt == 3) dot_gu_core<3>(wg, wu, x0, x1, x2, x0, lane, K, g0, g1, g2, g3, u0, u1, u2, u3);
      else if constexpr (NB >= 4) { if (nt == 4) dot_gu_core<4>(wg, wu, x0, x1, x2, x3, lane, K, g0, g1, g2, g3, u0, u1, u2, u3); }
    }
    int p = 0;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      if (!VAR || use[b]) {
        rg[b] = (p == 0) ? g0 : (p == 1) ? g1 : (p == 2) ? g2 : g3;
        ru[b] = (p == 0) ? u0 : (p == 1) ? u1 : (p == 2) ? u2 : u3;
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
template <int NWARP_T>
__device__ __forceinline__ int pick_split(int R, int K, int GW) {
  int best = 1;
  for (int s = 2; s <= NWARP_T; s <<= 1) {
    if (R * s > GW || K % (16 * s) != 0 || K / s < 256) break;
    best = s;
  }
  return best;
}

template <int NB, int NTH_T, bool VAR, int MAXI, class RP, class EP>
__device__ __forceinline__ void gemv_pair(int r0, int r1, int K, const float* xs, int xstr, const RP& rp,
                                          const EP& ep, float* part, bool fused_gu) {
  constexpr int NWARP_T = NTH_T >> 5;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int GW = gridDim.x * NWARP_T;
  if (fused_gu) {
    const int T = r1 - r0;
    for (int task = blockIdx.x * NWARP_T + warp; task < T; task += GW) {
      const int row = r0 + task;
      float g[NB], u[NB];
      bool use[NB];
      const float* xb[NB];
      #pragma unroll
      for (int b = 0; b < NB; ++b) {
        const int o = rp.xo(row, b);
        use[b] = !VAR || (o >= 0);
        xb[b] = xs + b * xstr + (o < 0 ? 0 : o);
        g[b] = 0.f; u[b] = 0.f;
      }
      dot_gu_dispatch<NB, VAR>(reinterpret_cast<const wq*>(rp.w(row, 0)),
                               reinterpret_cast<const wq*>(rp.w(row, 1)), xb, use, lane, K, g, u);
      if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < NB; ++b) if (use[b]) { const float a[2] = {g[b], u[b]}; ep(row, a, b); }
      }
    }
    return;
  }
  const int T = (r1 - r0) * 2;
  for (int base = blockIdx.x * NWARP_T; base < T; base += GW) {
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
    if (ok) dot_wn<NB, MK_DGRP, MAXI>(reinterpret_cast<const wq*>(rp.w(row, j)), xb, use, 0, K, lane, K, acc);
    if (lane == 0) {
      #pragma unroll
      for (int b = 0; b < NB; ++b) part[warp * NB + b] = acc[b];
    }
    __syncthreads();
    if (ok && j == 0 && lane == 0) {
      #pragma unroll
      for (int b = 0; b < NB; ++b) if (use[b]) {
        const float a[2] = {part[warp * NB + b], part[(warp + 1) * NB + b]};
        ep(row, a, b);
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ int full_rows(int R, int GW) { return (R >= GW) ? (R / GW) * GW : 0; }

template <int NB, int NTH_T, int NR, bool WF32, bool VAR = false, int MAXI = 12, class RP, class EP>
__device__ __forceinline__ void gemv_range(int r0, int r1, int S, int K, const float* xs, int xstr, const RP& rp,
                                           const EP& ep, float* part, bool fused_gu = false) {
  constexpr int NWARP_T = NTH_T >> 5;
  if constexpr (NR == 2 && !WF32) {
    if (S == 1) { gemv_pair<NB, NTH_T, VAR, MAXI>(r0, r1, K, xs, xstr, rp, ep, part, fused_gu); return; }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int GW = gridDim.x * NWARP_T;
  const int T = (r1 - r0) * S, kl = K / S;
  for (int base = blockIdx.x * NWARP_T; base < T; base += GW) {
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
          dot_wn<NB, MK_DGRP, MAXI>(reinterpret_cast<const wq*>(rp.w(row, j)), xb, use, k0, k0 + kl, lane, K, acc[j]);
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

template <int NB, int NTH_T, int NR, bool WF32, bool VAR = false, int MAXI = 12, class RP, class EP>
__device__ __forceinline__ void gemv(int R, int K, const float* xs, int xstr, const RP& rp, const EP& ep, float* part,
                                     bool fused_gu = false) {
  constexpr int NWARP_T = NTH_T >> 5;
  const int GW = gridDim.x * NWARP_T;
  const int Rf = full_rows(R, GW);
  if (Rf > 0) gemv_range<NB, NTH_T, NR, WF32, VAR, MAXI>(0, Rf, 1, K, xs, xstr, rp, ep, part, fused_gu);
  if (R > Rf) gemv_range<NB, NTH_T, NR, WF32, VAR, MAXI>(Rf, R, pick_split<NWARP_T>(R - Rf, K, GW), K, xs, xstr, rp, ep, part, false);
}

struct PlainRows { const void* base; int K; int esz;
  __device__ __forceinline__ const void* w(int row, int) const {
    if (esz == 4) return reinterpret_cast<const char*>(base) + (size_t)row * K * 4;
    return wrow(base, row, K); }
  __device__ __forceinline__ int xo(int, int) const { return 0; } };
struct PairRows { const void* g; const void* u; int K;
  __device__ __forceinline__ const void* w(int row, int j) const { return wrow(j ? u : g, row, K); }
  __device__ __forceinline__ int xo(int, int) const { return 0; } };
template <int UMAX_T>
struct ExpertPairRows { const void* g; const void* u; const int* uid; const int* urank;
  __device__ __forceinline__ const void* w(int row, int j) const {
    return wrow(j ? u : g, (size_t)uid[row / FF] * FF + row % FF, LAT); }
  __device__ __forceinline__ int xo(int row, int b) const { return urank[b * UMAX_T + row / FF] >= 0 ? 0 : -1; } };
template <int UMAX_T>
struct ExpertDownRows { const void* d; const int* uid; const int* urank;
  __device__ __forceinline__ const void* w(int row, int) const {
    return wrow(d, (size_t)uid[row / LAT] * LAT + row % LAT, FF); }
  __device__ __forceinline__ int xo(int row, int b) const {
    const int k = urank[b * UMAX_T + row / LAT];
    return k >= 0 ? k * FF : -1; } };

struct StoreEpi { bf16* y; int ys;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const { y[b * ys + row] = f2b(a[0]); } };
struct F32Epi { float* y; int ys;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const { y[b * ys + row] = a[0]; } };
struct ResidEpi { bf16* x;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const {
    bf16* xb = x + b * HID;
    xb[row] = f2b(ldb(xb + row) + rndb(a[0])); } };
template <int NB>
struct MambaInEpi5 {
  bf16* z; bf16* cst5; const bf16* cw; const bf16* cb; bf16* xbc; const float* dtbias; float* dtb; int csel;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const {
    const float v = rndb(a[0]);
    if (row < DIN) { z[b * DIN + row] = f2b(v); return; }
    if (row < DIN + NCONV) {
      const int c = row - DIN;
      const int si_idx = (NB == 1) ? csel : (NB == 2) ? ((b == 0) ? csel : (1 - csel)) : ((b == 0) ? csel : (1 + b));
      const int so_idx = (NB == 1) ? csel : (NB == 2) ? ((b == 0) ? (1 - csel) : csel) : ((b == NB - 1) ? csel : (2 + b));
      const size_t str = (size_t)NCONV * CW;
      const bf16* si = cst5 + (size_t)si_idx * str + (size_t)c * CW;
      bf16* so = cst5 + (size_t)so_idx * str + (size_t)c * CW;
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
struct SwiGLUEpi { bf16* y; int st;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const {
    y[b * st + row] = f2b(silu(rndb(a[0])) * rndb(a[1])); } };
template <int UMAX_T>
struct ExpertActEpi { bf16* y; const float* wts; const int* urank;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const {
    const int k = urank[b * UMAX_T + row / FF];
    y[(size_t)b * TOPK * FF + k * FF + row % FF] = f2b(silu(rndb(a[0])) * rndb(a[1]) * wts[b * TOPK + k]); } };
template <int UMAX_T>
struct PartEpi { float* part;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const {
    part[(size_t)b * UMAX_T * LAT + row] = rndb(a[0]); } };
struct MoEOutEpi { bf16* x; const bf16* sh;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const {
    const float y = rndb(rndb(a[0]) + ldb(sh + b * HID + row));
    bf16* xb = x + b * HID;
    xb[row] = f2b(ldb(xb + row) + y); } };
struct MqEpi { bf16* ql; bf16* qp;
  __device__ __forceinline__ void operator()(int row, const float* a, int b) const {
    if (row < AH * KVR) ql[b * AH * KVR + row] = f2b(a[0]); else qp[b * AH * ROPE + row - AH * KVR] = f2b(a[0]); } };

#define LP(idx, ty) reinterpret_cast<ty>(L[idx])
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
#define NF 34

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
  float* xs_g; int* moe_i; float* moe_w;
  int* ctrl; int* feed; int* tok; int* gen;
  const int* forced; int nforced;
  bf16* h14; bf16* h35; bf16* hfin;
  const void* d_fc; const bf16* d_enw; const bf16* d_hnw; const void* d_ehw;
  const bf16* d_pmlp; const void* d_mg; const void* d_mu; const void* d_md; const bf16* d_fnw;
  bf16* d_h0; bf16* d_curh; bf16* d_x; bf16* d_act;
  int* d_tok_in; int* d_out_tok; float* d_out_prob;
  const void* cen_w; const float* cen_sz; const int* cen_off; const void* lm_sort; const int* lm_orig;
  float* cen_s; int* kept_start; int* kept_cum; int* kept_meta;
  float* d_bmax; float* d_bl; int* d_bid;
  float eps; float gn_eps; float scale; float att_scale; float cen_bud;
  int* h_ctrl; int* h_dtok; float* h_dprob;
};

// ------------------------------------------------------------------ Trunk verify kernels
template <int NB>
__global__ void k_v_init(KP P) {
  const int tid = threadIdx.x, gt = blockIdx.x * blockDim.x + tid, GT = gridDim.x * blockDim.x;
  #pragma unroll
  for (int b = 0; b < NB; ++b) {
    const int tk = P.feed[b];
    for (int e = gt; e < HID; e += GT) P.x[b * HID + e] = P.embed[(size_t)tk * HID + e];
  }
}

template <int NB>
__global__ void k_rms_hid(KP P, int l, int cap_slot) {
  __shared__ float red[NWARP_G + 1];
  const int b = blockIdx.x;
  if (b >= NB) return;
  const bf16* w = (cap_slot == 3) ? P.fnorm : reinterpret_cast<const bf16*>((P.L + (size_t)l * NF)[F_LN]);
  rmsN<HID, NTH_G>(P.x + b * HID, w, P.xs_g + b * HID, P.eps, red);
  if (cap_slot > 0) {
    bf16* dst = (cap_slot == 1 ? P.h14 : cap_slot == 2 ? P.h35 : P.hfin) + b * HID;
    const float* src = P.xs_g + b * HID;
    for (int i = threadIdx.x; i < HID; i += NTH_G) dst[i] = f2b(src[i]);
  }
}

template <int NB>
__global__ void k_mamba_in(KP P, int l) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2 * NB];
  const long long* L = P.L + (size_t)l * NF;
  const int csel = P.ctrl[1];
  stageF<NB * HID, NTH_G>(P.xs_g, sm);
  __syncthreads();
  gemv<NB, NTH_G, 1, false>(NIN, HID, sm, HID, PlainRows{LP(F_M_IN, const void*), HID, 1},
                            MambaInEpi5<NB>{P.zbuf, LP(F_M_CST, bf16*), LP(F_M_CW, const bf16*),
                                            LP(F_M_CB, const bf16*), P.xbc, LP(F_M_DTB, const float*), P.dtb, csel},
                            part);
}

template <int NB>
__global__ void __launch_bounds__(NTH_BIG, 1) k_mamba_scan(KP P, int l, int mamc) {
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gw = blockIdx.x * NWARP_BIG + warp, GW = gridDim.x * NWARP_BIG;
  const int csel = P.ctrl[1];
  const float* A = LP(F_M_A, const float*);
  const float* Dp = LP(F_M_D, const float*);
  bf16* sst5 = LP(F_M_SST, bf16*);
  const size_t sstr = (size_t)NH * HP * NS;
  for (int hp = gw; hp < NH * HP; hp += GW) {
    const int h = hp / HP, p = hp % HP, g = h / (NH / NG);
    const bf16* s_in = sst5 + (size_t)csel * sstr + (size_t)hp * NS;
    float st[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) st[j] = b2f(s_in[lane * 4 + j]);
    #pragma unroll 1
    for (int b = 0; b < NB; ++b) {
      const bf16* xbc = P.xbc + b * NCONV;
      const float xv = ldb(xbc + h * HP + p);
      const float dt = __ldcg(P.dtb + b * NH + h);
      const float z = ldb(P.zbuf + b * DIN + hp);
      const float dA = expf(dt * A[h]);
      const int so_idx = (NB == 1) ? csel : (NB == 2) ? ((b == 0) ? (1 - csel) : csel) : ((b == NB - 1) ? csel : (2 + b));
      bf16* s_out = sst5 + (size_t)so_idx * sstr + (size_t)hp * NS;
      float y = 0.f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int n = lane * 4 + j;
        const float bv = ldb(xbc + DIN + g * NS + n);
        const float cv = ldb(xbc + DIN + NG * NS + g * NS + n);
        const float s = st[j] * dA + (bv * dt) * xv;
        st[j] = rndb(s);
        s_out[n] = f2b(s);
        y = fmaf(s, cv, y);
      }
      y = warp_sum(y);
      if (lane == 0) {
        const bf16 yb = f2b(y + xv * Dp[h]);
        P.ybuf[b * DIN + hp] = yb;
        const float v = b2f(yb) * (z / (1.f + expf(-z)));
        P.vbuf[b * DIN + hp] = v;
      }
      __syncwarp();
    }
  }
}

template <int NB>
__global__ void k_mamba_out(KP P, int l, int mamc) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2 * NB];
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5; // 8 warps == NG
  const bf16* gn = LP(F_M_GN, const bf16*);
  const uint2* gn2 = reinterpret_cast<const uint2*>(gn);
  #pragma unroll
  for (int b = 0; b < NB; ++b) {
    const float4* vf4 = reinterpret_cast<const float4*>(P.vbuf + b * DIN);
    float4* ds4 = reinterpret_cast<float4*>(sm + b * DIN);
    const int base4 = warp * 128 + lane;
    const float4 v0 = __ldcg(vf4 + base4), v1 = __ldcg(vf4 + base4 + 32), v2 = __ldcg(vf4 + base4 + 64), v3 = __ldcg(vf4 + base4 + 96);
    float ss = v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
             + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w
             + v2.x*v2.x + v2.y*v2.y + v2.z*v2.z + v2.w*v2.w
             + v3.x*v3.x + v3.y*v3.y + v3.z*v3.z + v3.w*v3.w;
    ss = warp_sum(ss);
    const float r = rsqrtf(ss / (float)GS + P.gn_eps);
    auto wr = [&](int c4, const float4& vf) {
      const uint2 gu = __ldg(gn2 + c4);
      const float2 g0 = u2f2(gu.x), g1 = u2f2(gu.y);
      ds4[c4] = make_float4(rndb(vf.x * r * g0.x), rndb(vf.y * r * g0.y),
                            rndb(vf.z * r * g1.x), rndb(vf.w * r * g1.y));
    };
    wr(base4, v0); wr(base4 + 32, v1); wr(base4 + 64, v2); wr(base4 + 96, v3);
  }
  __syncthreads();
  gemv<NB, NTH_G, 1, false>(HID, DIN, sm, DIN, PlainRows{LP(F_M_OUT, const void*), DIN, 1}, ResidEpi{P.x}, part);
}

__global__ void k_mamba_restore(KP P, int src_slot, int dst_slot) {
  const int tid = threadIdx.x, b = blockIdx.x;
  const int layer = b / 2, is_s = b & 1;
  // Find layer-th Mamba layer cleanly by scanning or passing offset: wait, loop layers 0..51 in blkIdx!
  int m = 0;
  for (int l = 0; l < NLAYER; ++l) {
    const long long* L = P.L + (size_t)l * NF;
    if ((int)L[F_TYPE] == 0) {
      if (m == layer) {
        if (!is_s) {
          const size_t cnt = (size_t)NCONV * CW / 8;
          const uint4* s4 = reinterpret_cast<const uint4*>(LP(F_M_CST, const bf16*) + (size_t)src_slot * NCONV * CW);
          uint4* d4 = reinterpret_cast<uint4*>(LP(F_M_CST, bf16*) + (size_t)dst_slot * NCONV * CW);
          for (size_t i = tid; i < cnt; i += NTH_G) d4[i] = s4[i];
        } else {
          const size_t cnt = (size_t)NH * HP * NS / 8;
          const uint4* s4 = reinterpret_cast<const uint4*>(LP(F_M_SST, const bf16*) + (size_t)src_slot * NH * HP * NS);
          uint4* d4 = reinterpret_cast<uint4*>(LP(F_M_SST, bf16*) + (size_t)dst_slot * NH * HP * NS);
          for (size_t i = tid; i < cnt; i += NTH_G) d4[i] = s4[i];
        }
        return;
      }
      ++m;
    }
  }
}

__device__ __forceinline__ void moe_route(const KP& P, const long long* L, int lane, const float* logits, int* ids, float* wts) {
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

template <int NB>
__global__ void k_moe_s1(KP P, int l) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2 * NB];
  const long long* L = P.L + (size_t)l * NF;
  stageF<NB * HID, NTH_G>(P.xs_g, sm);
  __syncthreads();
  gemv<NB, NTH_G, 2, false>(SFF, HID, sm, HID, PairRows{LP(F_E_SG, const void*), LP(F_E_SU, const void*), HID},
                            SwiGLUEpi{P.act_sh, SFF}, part);
  gemv<NB, NTH_G, 1, true>(NE, HID, sm, HID, PlainRows{LP(F_E_RT, const void*), HID, 4}, F32Epi{P.logits, NE}, part);
  gemv<NB, NTH_G, 1, false>(LAT, HID, sm, HID, PlainRows{LP(F_E_L1, const void*), HID, 1}, StoreEpi{P.lat_raw, LAT}, part);
}

template <int NB>
__global__ void k_moe_prep(KP P, int l) {
  constexpr int UMAX_T = NB * TOPK;
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ int ids[NB * TOPK];
  __shared__ float wts[NB * TOPK];
  __shared__ int uid[UMAX_T];
  __shared__ int urank[NB * UMAX_T];
  __shared__ int kslot[NB * TOPK];
  if (warp < NB) {
    const int b = warp;
    const uint4* s4 = reinterpret_cast<const uint4*>(P.lat_raw + b * LAT);
    const uint4* w4 = reinterpret_cast<const uint4*>(LP(F_E_N1, const bf16*));
    constexpr int C = LAT / 8;
    uint4 u[6], wv[6];
    float ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
      const int c = lane + 32 * j;
      if (c < C) {
        u[j] = __ldcg(s4 + c); wv[j] = __ldg(w4 + c);
        float f[8]; unpack8(u[j], f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ss += f[k] * f[k];
      }
    }
    ss = warp_sum(ss);
    const float r = rsqrtf(ss / (float)LAT + P.eps);
    float* dst = P.xs_g + b * LAT;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
      const int c = lane + 32 * j;
      if (c < C) {
        float f[8], g[8]; unpack8(u[j], f); unpack8(wv[j], g);
        *reinterpret_cast<float4*>(dst + c * 8) = make_float4(rndb(f[0]*r*g[0]), rndb(f[1]*r*g[1]), rndb(f[2]*r*g[2]), rndb(f[3]*r*g[3]));
        *reinterpret_cast<float4*>(dst + c * 8 + 4) = make_float4(rndb(f[4]*r*g[4]), rndb(f[5]*r*g[5]), rndb(f[6]*r*g[6]), rndb(f[7]*r*g[7]));
      }
    }
  } else if (warp >= 4 && warp < 4 + NB) {
    const int b = warp - 4;
    moe_route(P, L, lane, P.logits + b * NE, ids + b * TOPK, wts + b * TOPK);
  }
  __syncthreads();
  if (tid == 0) {
    int n = 0;
    for (int i = 0; i < NB * UMAX_T; ++i) urank[i] = -1;
    for (int b = 0; b < NB; ++b)
      for (int k = 0; k < TOPK; ++k) {
        const int e = ids[b * TOPK + k];
        int s = 0;
        while (s < n && uid[s] != e) ++s;
        if (s == n) uid[n++] = e;
        urank[b * UMAX_T + s] = k;
        kslot[b * TOPK + k] = s;
      }
    for (int i = 0; i < n; ++i) P.moe_i[i] = uid[i];
    for (int i = 0; i < NB * UMAX_T; ++i) P.moe_i[UMAX_T + i] = urank[i];
    for (int i = 0; i < NB * TOPK; ++i) { P.moe_i[UMAX_T + NB * UMAX_T + i] = kslot[i]; P.moe_w[i] = wts[i]; }
    P.moe_i[UMAX_T + NB * UMAX_T + NB * TOPK] = n;
  }
}

template <int NB>
__global__ void k_moe_shd(KP P, int l) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2 * NB];
  const long long* L = P.L + (size_t)l * NF;
  for (int b = 0; b < NB; ++b) stageN<SFF, NTH_G>(P.act_sh + b * SFF, sm + b * SFF);
  __syncthreads();
  gemv<NB, NTH_G, 1, false>(HID, SFF, sm, SFF, PlainRows{LP(F_E_SD, const void*), SFF, 1}, StoreEpi{P.sh_out, HID}, part);
}

template <int NB, int FGU>
__global__ void __launch_bounds__(NTH_G, 2) k_moe_expgu(KP P, int l) {
  constexpr int UMAX_T = NB * TOPK;
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2 * NB];
  __shared__ int uid[UMAX_T];
  __shared__ int urank[NB * UMAX_T];
  __shared__ float wts[NB * TOPK];
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x;
  const int nU = P.moe_i[UMAX_T + NB * UMAX_T + NB * TOPK];
  if (tid < nU) uid[tid] = P.moe_i[tid];
  for (int i = tid; i < NB * UMAX_T; i += NTH_G) urank[i] = P.moe_i[UMAX_T + i];
  if (tid < NB * TOPK) wts[tid] = P.moe_w[tid];
  stageF<NB * LAT, NTH_G>(P.xs_g, sm);
  __syncthreads();
  gemv<NB, NTH_G, 2, false, true>(nU * FF, LAT, sm, LAT,
                                  ExpertPairRows<UMAX_T>{LP(F_E_EG, const void*), LP(F_E_EU, const void*), uid, urank},
                                  ExpertActEpi<UMAX_T>{P.act_e, wts, urank}, part, FGU == 2);
}

template <int NB>
__global__ void __launch_bounds__(NTH_BIG, 1) k_moe_expd(KP P, int l) {
  constexpr int UMAX_T = NB * TOPK;
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_BIG * 2 * NB];
  __shared__ int uid[UMAX_T];
  __shared__ int urank[NB * UMAX_T];
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x;
  const int nU = P.moe_i[UMAX_T + NB * UMAX_T + NB * TOPK];
  if (tid < nU) uid[tid] = P.moe_i[tid];
  for (int i = tid; i < NB * UMAX_T; i += NTH_BIG) urank[i] = P.moe_i[UMAX_T + i];
  for (int b = 0; b < NB; ++b) stageN<TOPK * FF, NTH_BIG>(P.act_e + (size_t)b * TOPK * FF, sm + b * TOPK * FF);
  __syncthreads();
  gemv<NB, NTH_BIG, 1, false, true>(nU * LAT, FF, sm, TOPK * FF,
                                    ExpertDownRows<UMAX_T>{LP(F_E_ED, const void*), uid, urank},
                                    PartEpi<UMAX_T>{P.part_e}, part, false);
}

template <int NB>
__global__ void k_moe_l2_prep(KP P, int l) {
  constexpr int UMAX_T = NB * TOPK;
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x, b = blockIdx.x;
  if (b >= NB) return;
  __shared__ float red[NWARP_G + 1];
  const int* kslot = P.moe_i + UMAX_T + NB * UMAX_T;
  const bf16* n2 = LP(F_E_N2, const bf16*);
  float ss = 0.f;
  float* dst = P.xs_g + b * LAT;
  for (int r = tid; r < LAT; r += NTH_G) {
    float s = 0.f;
    for (int k = 0; k < TOPK; ++k) s += __ldcg(P.part_e + ((size_t)b * UMAX_T + kslot[b * TOPK + k]) * LAT + r);
    const float vv = rndb(s);
    dst[r] = vv; ss += vv * vv;
  }
  ss = block_sum<NWARP_G>(ss, red);
  const float rr = rsqrtf(ss / (float)LAT + P.eps);
  for (int r = tid; r < LAT; r += NTH_G) dst[r] = rndb(dst[r] * rr * b2f(n2[r]));
}

template <int NB>
__global__ void k_moe_l2(KP P, int l) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2 * NB];
  const long long* L = P.L + (size_t)l * NF;
  stageF<NB * LAT, NTH_G>(P.xs_g, sm);
  __syncthreads();
  gemv<NB, NTH_G, 1, false>(HID, LAT, sm, LAT, PlainRows{LP(F_E_L2, const void*), LAT, 1}, MoEOutEpi{P.x, P.sh_out}, part);
}

// ------------------------------------------------------------------ Shared MLA kernels
template <int NB>
__global__ void k_mla_1(KP P, int l, bool is_draft) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2 * NB];
  const long long* L = P.L + (size_t)l * NF;
  constexpr int QA = QLR + KVR + ROPE;
  if (is_draft) {
    __shared__ float red[NWARP_G + 1];
    for (int b = 0; b < NB; ++b) rmsN<HID, NTH_G>(P.d_x + b * HID, LP(F_LN, const bf16*), sm + b * HID, P.eps, red);
  } else {
    stageF<NB * HID, NTH_G>(P.xs_g, sm);
    __syncthreads();
  }
  gemv<NB, NTH_G, 1, false>(QA, HID, sm, HID, PlainRows{LP(F_A_QKVA, const void*), HID, 1}, StoreEpi{P.qkva, QA}, part);
}

template <int NB>
__global__ void k_mla_prep(KP P, int l, int pos_idx) {
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x, pos = P.ctrl[pos_idx];
  constexpr int QA = QLR + KVR + ROPE;
  __shared__ float red[NWARP_BIG + 1];
  __shared__ float cn[KVR];
  bf16* ckv = LP(F_A_CKV, bf16*);
  bf16* kpe = LP(F_A_KPE, bf16*);
  #pragma unroll 1
  for (int b = 0; b < NB; ++b) {
    rmsN<QLR, NTH_BIG>(P.qkva + b * QA, LP(F_A_QN, const bf16*), P.xs_g + b * QLR, 1e-6f, red);
    const int pb = pos + b;
    rmsN<KVR, NTH_BIG>(P.qkva + b * QA + QLR, LP(F_A_KVN, const bf16*), cn, 1e-6f, red);
    for (int c = tid; c < KVR; c += NTH_BIG) ckv[(size_t)pb * KVR + c] = f2b(cn[c]);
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

template <int NB>
__global__ void k_mla_2(KP P, int l) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2 * NB];
  const long long* L = P.L + (size_t)l * NF;
  stageF<NB * QLR, NTH_G>(P.xs_g, sm);
  __syncthreads();
  gemv<NB, NTH_G, 1, false>(AH * KVR + AH * ROPE, QLR, sm, QLR, PlainRows{LP(F_A_MQ, const void*), QLR, 1},
                            MqEpi{P.qlat, P.qpe}, part);
}

template <int NB>
__global__ void __launch_bounds__(NTH_BIG, 1) k_mla_attn(KP P, int l, int pos_idx) {
  extern __shared__ __align__(16) float sm[];
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, pos = P.ctrl[pos_idx];
  const bf16* ckv = LP(F_A_CKV, const bf16*);
  const bf16* kpe = LP(F_A_KPE, const bf16*);
  const int Tm = pos + NB, nitem = (Tm + ACH - 1) / ACH, G = gridDim.x;
  constexpr int BC = (NB > 2) ? 2 : NB;
  int HPI = NWARP_BIG;
  while (HPI * BC > AH) HPI >>= 1;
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
    {
      constexpr int CC = ACH * KVR / 8, CI = (CC + NTH_BIG - 1) / NTH_BIG;
      constexpr int KC = ACH * ROPE / 8, KI = (KC + NTH_BIG - 1) / NTH_BIG;
      uint4 cu[CI], ku[KI];
      #pragma unroll
      for (int j = 0; j < CI; ++j) {
        const int i = tid + j * NTH_BIG, t = i / (KVR / 8), c8 = i % (KVR / 8);
        cu[j] = make_uint4(0u, 0u, 0u, 0u);
        if (i < CC && t < n) cu[j] = __ldcg(reinterpret_cast<const uint4*>(ckv + (size_t)(t0 + t) * KVR) + c8);
      }
      #pragma unroll
      for (int j = 0; j < KI; ++j) {
        const int i = tid + j * NTH_BIG, t = i / (ROPE / 8), c8 = i % (ROPE / 8);
        ku[j] = make_uint4(0u, 0u, 0u, 0u);
        if (i < KC && t < n) ku[j] = __ldcg(reinterpret_cast<const uint4*>(kpe + (size_t)(t0 + t) * ROPE) + c8);
      }
      #pragma unroll
      for (int j = 0; j < CI; ++j) {
        const int i = tid + j * NTH_BIG, t = i / (KVR / 8), c8 = i % (KVR / 8);
        if (i < CC) {
          unsigned* d = reinterpret_cast<unsigned*>(Cs + t * CST) + c8 * 4;
          d[0] = cu[j].x; d[1] = cu[j].y; d[2] = cu[j].z; d[3] = cu[j].w;
        }
      }
      #pragma unroll
      for (int j = 0; j < KI; ++j) {
        const int i = tid + j * NTH_BIG, t = i / (ROPE / 8), c8 = i % (ROPE / 8);
        if (i < KC) {
          float f[8]; unpack8(ku[j], f);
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
        for (int i = tid; i < HPI * KVR / 8; i += NTH_BIG) {
          float f[8];
          unpack8(__ldcg(reinterpret_cast<const uint4*>(P.qlat + (size_t)b * AH * KVR + (size_t)h0 * KVR) + i), f);
          #pragma unroll
          for (int k = 0; k < 8; ++k) Ql[bi * HPI * KVR + i * 8 + k] = f[k];
        }
        for (int e = tid; e < HPI * ROPE / 2; e += NTH_BIG) {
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
            s = fmaf(q[2 * c2], cv.x, s); s = fmaf(q[2 * c2 + 1], cv.y, s);
          }
          #pragma unroll 8
          for (int c = 0; c < ROPE; ++c) s = fmaf(qr[c], Ks[t * KST + c], s);
          s = (t < nb) ? s * P.att_scale : NEG_INF;
          const float m = warp_max(s);
          const float pp = (t < nb) ? expf(s - m) : 0.f;
          const float l_ = warp_sum(pp);
          float o[KVR / 32];
          #pragma unroll
          for (int j = 0; j < KVR / 32; ++j) o[j] = 0.f;
          for (int tt = 0; tt < nb; ++tt) {
            const float pt = __shfl_sync(0xffffffffu, pp, tt);
            #pragma unroll
            for (int j = 0; j < KVR / 32; ++j) o[j] = fmaf(pt, b2f(Cs[tt * CST + lane + 32 * j]), o[j]);
          }
          const size_t slot = (size_t)item * AH + hh;
          if (lane == 0) { P.apm[(size_t)b * NIT * AH + slot] = m; P.apl[(size_t)b * NIT * AH + slot] = l_; }
          #pragma unroll
          for (int j = 0; j < KVR / 32; ++j) P.apo[((size_t)b * NIT * AH + slot) * KVR + lane + 32 * j] = o[j];
        }
      }
    }
  }
}

template <int NB>
__global__ void __launch_bounds__(NTH_BIG, 1) k_mla_merge(KP P, int l, int pos_idx) {
  extern __shared__ __align__(16) float sm[];
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, pos = P.ctrl[pos_idx];
  const int G = gridDim.x;
  const int hh = blockIdx.x % AH, sub = blockIdx.x / AH, nsub = G / AH + (hh < G % AH ? 1 : 0);
  const int c = tid % KVR, half = tid / KVR;
  const bf16* kvb = LP(F_A_KVB, const bf16*);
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
      Ls = Ls * a + li * bb; acc = acc * a + oi * bb; M = nm;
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
  const float* xb[NB]; bool use[NB];
  #pragma unroll
  for (int q = 0; q < NB; ++q) { xb[q] = ol + q * KVR; use[q] = true; }
  for (int j = sub + warp * nsub; j < VD; j += NWARP_BIG * nsub) {
    float d[NB];
    dot_wn<NB>(wrow(kvb, (size_t)hh * (NOPE + VD) + NOPE + j, KVR), xb, use, 0, KVR, lane, KVR, d);
    if (lane == 0) {
      #pragma unroll
      for (int b = 0; b < NB; ++b) P.vout[(size_t)b * AH * VD + hh * VD + j] = f2b(d[b]);
    }
  }
}

template <int NB>
__global__ void k_mla_o(KP P, int l, bf16* dst_x) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2 * NB];
  const long long* L = P.L + (size_t)l * NF;
  #pragma unroll 1
  for (int b = 0; b < NB; ++b) stageN<AH * VD, NTH_G>(P.vout + (size_t)b * AH * VD, sm + b * AH * VD);
  __syncthreads();
  gemv<NB, NTH_G, 1, false>(HID, AH * VD, sm, AH * VD, PlainRows{LP(F_A_O, const void*), AH * VD, 1}, ResidEpi{dst_x}, part);
}

// ------------------------------------------------------------------ Trunk LM head + Verify Accept
template <int NB>
__global__ void k_lm_dots(KP P, int g_lm) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float wv[NB][NWARP_G];
  __shared__ int wi[NB][NWARP_G];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int GW = gridDim.x * NWARP_G;
  stageF<NB * HID, NTH_G>(P.xs_g, sm);
  __syncthreads();
  const float* x0 = sm;
  const float* x1 = (NB >= 2) ? (sm + HID) : sm;
  const float* x2 = (NB >= 3) ? (sm + 2 * HID) : sm;
  const float* x3 = (NB >= 4) ? (sm + 3 * HID) : sm;
  float bv[NB]; int bi[NB];
  #pragma unroll
  for (int b = 0; b < NB; ++b) { bv[b] = NEG_INF; bi[b] = 0x7fffffff; }
  for (int base = blockIdx.x * NWARP_G; base < VOCAB; base += GW) {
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
    for (int w = 1; w < NWARP_G; ++w)
      if (wv[tid][w] > bb || (wv[tid][w] == bb && wi[tid][w] < ii)) { bb = wv[tid][w]; ii = wi[tid][w]; }
    P.bval[tid * g_lm + blockIdx.x] = bb;
    P.bidx[tid * g_lm + blockIdx.x] = ii;
  }
}

template <int NB>
__global__ void k_lm_red_verify(KP P, int g_lm) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (warp < NB) {
    const int b = warp;
    float bb = NEG_INF; int ii = 0x7fffffff;
    for (int k = lane; k < g_lm; k += 32) {
      const float v = __ldcg(P.bval + b * g_lm + k);
      const int id = __ldcg(P.bidx + b * g_lm + k);
      if (v > bb || (v == bb && id < ii)) { bb = v; ii = id; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bb, o);
      const int oi = __shfl_xor_sync(0xffffffffu, ii, o);
      if (ov > bb || (ov == bb && oi < ii)) { bb = ov; ii = oi; }
    }
    if (lane == 0) P.tok[b] = ii;
  }
  __syncthreads();
  if (tid == 0) {
    const int pos = P.ctrl[0], csel = P.ctrl[1], ngen = P.ctrl[4];
    const int nprompt = P.ctrl[6], target = P.ctrl[7], is_pre = P.ctrl[8];
    int k_acc = NB;
    int restore_src = 0, new_csel = csel;
    if (!is_pre) {
      k_acc = 1;
      for (int b = 0; b < NB - 1; ++b) {
        if (P.tok[b] == P.feed[b + 1]) ++k_acc;
        else break;
      }
      int g = ngen;
      for (int b = 1; b < k_acc && g < target; ++b) P.gen[g++] = P.feed[b];
      if (g < target) P.gen[g++] = P.tok[k_acc - 1];
      P.ctrl[4] = g;
      for (int b = 0; b < k_acc; ++b) P.d_tok_in[b] = P.tok[b];
      P.feed[0] = P.tok[k_acc - 1];
      P.ctrl[5] = pos;
      P.ctrl[0] = pos + k_acc;
      P.ctrl[3] = k_acc;
      if constexpr (NB == 2) { if (k_acc == 1) new_csel = 1 - csel; }
      else if constexpr (NB >= 3) {
        if (k_acc < NB) { restore_src = 1 + k_acc; new_csel = 1 - csel; }
      }
    } else {
      for (int b = 0; b < NB; ++b) {
        P.d_tok_in[b] = (pos + b + 1 < nprompt) ? P.forced[pos + b + 1] : P.tok[b];
      }
      if (pos + NB >= nprompt) {
        P.gen[0] = P.tok[NB - 1];
        P.feed[0] = P.tok[NB - 1];
        P.ctrl[4] = 1;
        P.ctrl[8] = 0;
      }
      P.ctrl[5] = pos;
      P.ctrl[0] = pos + NB;
      P.ctrl[3] = NB;
    }
    P.ctrl[1] = new_csel;
    P.ctrl[9] = restore_src;
    for (int i = 0; i < 10; ++i) P.h_ctrl[i] = P.ctrl[i];
  }
}

// ------------------------------------------------------------------ EAGLE-3 Drafter kernels
template <int NB>
__global__ void k_draft_fc_fusion(KP P) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2 * NB];
  #pragma unroll 1
  for (int b = 0; b < NB; ++b) {
    stageN<HID, NTH_G>(P.h14 + b * HID, sm + b * 3 * HID);
    stageN<HID, NTH_G>(P.h35 + b * HID, sm + b * 3 * HID + HID);
    stageN<HID, NTH_G>(P.hfin + b * HID, sm + b * 3 * HID + 2 * HID);
  }
  __syncthreads();
  gemv<NB, NTH_G, 1, false, false, 16>(HID, 3 * HID, sm, 3 * HID, PlainRows{P.d_fc, 3 * HID, 1},
                                        StoreEpi{P.d_h0, HID}, part);
}

template <int NB, bool IS_D0>
__global__ void k_draft_eh(KP P) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float red[NWARP_G + 1];
  __shared__ float part[NWARP_G * 2 * NB];
  const bf16* hsrc = IS_D0 ? P.d_h0 : P.d_curh;
  #pragma unroll 1
  for (int b = 0; b < NB; ++b) {
    const int tk = P.d_tok_in[b];
    rmsN<HID, NTH_G>(P.embed + (size_t)tk * HID, P.d_enw, sm + b * 2 * HID, P.eps, red);
    rmsN<HID, NTH_G>(hsrc + b * HID, P.d_hnw, sm + b * 2 * HID + HID, P.eps, red);
  }
  gemv<NB, NTH_G, 1, false>(HID, 2 * HID, sm, 2 * HID, PlainRows{P.d_ehw, 2 * HID, 1}, StoreEpi{P.d_x, HID}, part);
}

template <int NB>
__global__ void k_draft_mlp_gu(KP P) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float red[NWARP_G + 1];
  __shared__ float part[NWARP_G * 2 * NB];
  #pragma unroll 1
  for (int b = 0; b < NB; ++b) rmsN<HID, NTH_G>(P.d_x + b * HID, P.d_pmlp, sm + b * HID, P.eps, red);
  gemv<NB, NTH_G, 2, false>(DFF, HID, sm, HID, PairRows{P.d_mg, P.d_mu, HID}, SwiGLUEpi{P.d_act, DFF}, part);
}

template <int NB>
__global__ void k_draft_mlp_down(KP P) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2 * NB];
  #pragma unroll 1
  for (int b = 0; b < NB; ++b) stageN<DFF, NTH_G>(P.d_act + b * DFF, sm + b * DFF);
  __syncthreads();
  gemv<NB, NTH_G, 1, false>(HID, DFF, sm, DFF, PlainRows{P.d_md, DFF, 1}, ResidEpi{P.d_x}, part);
}

template <int NB>
__global__ void k_draft_fnorm(KP P) {
  __shared__ float red[NWARP_G + 1];
  const int b_last = NB - 1;
  rmsN<HID, NTH_G>(P.d_x + b_last * HID, P.d_fnw, P.xs_g, P.eps, red);
  for (int i = threadIdx.x; i < HID; i += NTH_G) P.d_curh[i] = f2b(P.xs_g[i]);
}

// ------------------------------------------------------------------ K=4096 Centroid 5% Head
__global__ void k_cen_dots(KP P) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2];
  stageF<HID, NTH_G>(P.xs_g, sm);
  __syncthreads();
  gemv<1, NTH_G, 1, false>(KCEN, HID, sm, HID, PlainRows{P.cen_w, HID, 1}, F32Epi{P.cen_s, KCEN}, part);
}

__global__ void k_cen_select(KP P) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float sc[KCEN];
  __shared__ int sz[KCEN];
  __shared__ float redf[16];
  __shared__ int redi[16];
  __shared__ int wcnt[16], woff[16], ksz_s[1024];
  __shared__ int chunk_tot, s_nk;
  float lmax = NEG_INF, lmin = 1e30f;
  for (int c = tid; c < KCEN; c += NTH_BIG) {
    const float v = P.cen_s[c];
    sc[c] = v; sz[c] = (int)P.cen_sz[c];
    lmax = fmaxf(lmax, v); lmin = fminf(lmin, v);
  }
  lmax = warp_max(lmax); lmin = -warp_max(-lmin);
  if (lane == 0) redf[warp] = lmax;
  __syncthreads();
  if (warp == 0) {
    float t = warp_max((lane < 16) ? redf[lane] : NEG_INF);
    if (lane == 0) redf[0] = t;
  }
  __syncthreads();
  const float mx = redf[0];
  if (lane == 0) redf[warp] = lmin;
  __syncthreads();
  if (warp == 0) {
    float t = -warp_max(-((lane < 16) ? redf[lane] : 1e30f));
    if (lane == 0) redf[0] = t;
  }
  __syncthreads();
  const float mn = redf[0];

  const int bud_rows = (int)(P.cen_bud * (float)VOCAB);
  float lo = mn, hi = mx;
  for (int it = 0; it < 14; ++it) {
    const float mid = 0.5f * (lo + hi);
    int csum = 0;
    for (int c = tid; c < KCEN; c += NTH_BIG) if (sc[c] >= mid) csum += sz[c];
    int ws = (int)warp_sum((float)csum);
    if (lane == 0) redi[warp] = ws;
    __syncthreads();
    if (warp == 0) {
      int t = (int)warp_sum((float)((lane < 16) ? redi[lane] : 0));
      if (lane == 0) redi[0] = t;
    }
    __syncthreads();
    if (redi[0] >= bud_rows) lo = mid; else hi = mid;
  }
  const float thr = lo;
  if (tid == 0) s_nk = 0;
  __syncthreads();
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int c = tid + j * NTH_BIG;
    const int szi = sz[c];
    const bool keep = (sc[c] > thr) && (szi > 0);
    const unsigned mask = __ballot_sync(0xffffffffu, keep);
    if (lane == 0) wcnt[warp] = __popc(mask);
    __syncthreads();
    if (warp == 0) {
      const int orig = (lane < 16) ? wcnt[lane] : 0;
      int x = orig;
      #pragma unroll
      for (int d = 1; d < 16; d <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= d) x += u;
      }
      if (lane < 16) woff[lane] = x - orig;
      if (lane == 15) chunk_tot = x;
    }
    __syncthreads();
    if (keep) {
      const int dst = s_nk + woff[warp] + __popc(mask & ((1u << lane) - 1));
      if (dst < 1024) { P.kept_start[dst] = P.cen_off[c]; ksz_s[dst] = szi; }
    }
    __syncthreads();
    if (tid == 0) s_nk = min(1024, s_nk + chunk_tot);
    __syncthreads();
  }
  if (tid == 0) {
    int nk = s_nk, rsum = 0;
    for (int i = 0; i < nk; ++i) { rsum += ksz_s[i]; P.kept_cum[i] = rsum; }
    if (rsum < bud_rows) {
      for (int c = 0; c < KCEN && rsum < bud_rows && nk < 1024; ++c) {
        if (sc[c] == thr && sz[c] > 0) {
          rsum += sz[c];
          P.kept_start[nk] = P.cen_off[c];
          P.kept_cum[nk] = rsum;
          ++nk;
        }
      }
    }
    P.kept_meta[0] = rsum;
    P.kept_meta[1] = nk;
  }
}

__global__ void k_cen_lm_dots(KP P, int g_lm) {
  extern __shared__ __align__(16) float sm[];
  __shared__ int kstart[1024];
  __shared__ int kcum[1024];
  __shared__ float wmax[NWARP_G];
  __shared__ float wl[NWARP_G];
  __shared__ int wid[NWARP_G];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int GW = gridDim.x * NWARP_G;
  const int tot_rows = P.kept_meta[0], nk = P.kept_meta[1];
  stageF<HID, NTH_G>(P.xs_g, sm);
  for (int i = tid; i < nk && i < 1024; i += NTH_G) { kstart[i] = P.kept_start[i]; kcum[i] = P.kept_cum[i]; }
  __syncthreads();
  float mv = NEG_INF, lv = 0.f; int bid = 0x7fffffff;
  for (int base = blockIdx.x * NWARP_G; base < tot_rows; base += GW) {
    const int task = base + warp;
    if (task < tot_rows) {
      int l = 0, r = (nk < 1024 ? nk : 1024) - 1;
      while (l < r) {
        const int m = (l + r) >> 1;
        if (kcum[m] <= task) l = m + 1; else r = m;
      }
      const int prev = (l > 0) ? kcum[l - 1] : 0;
      const int rs = kstart[l] + (task - prev);
      float r0 = 0.f, r1, r2, r3;
      dot_core<1, 8>(wrow(P.lm_sort, rs, HID), sm, sm, sm, sm, 0, HID, lane, HID, r0, r1, r2, r3);
      if (lane == 0) {
        const float v = rndb(r0);
        const int oid = P.lm_orig[rs];
        if (v > mv) { lv = lv * expf(mv - v) + 1.f; mv = v; bid = oid; }
        else { lv += expf(v - mv); if (v == mv && oid < bid) bid = oid; }
      }
    }
  }
  if (lane == 0) { wmax[warp] = mv; wl[warp] = lv; wid[warp] = bid; }
  __syncthreads();
  if (tid == 0) {
    float bm = NEG_INF, bl = 0.f; int bi = 0x7fffffff;
    for (int w = 0; w < NWARP_G; ++w) {
      const float m = wmax[w], l = wl[w]; const int id = wid[w];
      if (l == 0.f) continue;
      if (m > bm) { bl = bl * expf(bm - m) + l; bm = m; bi = id; }
      else if (m == bm) { bl += l; if (id < bi) bi = id; }
      else { bl += l * expf(m - bm); }
    }
    P.d_bmax[blockIdx.x] = bm; P.d_bl[blockIdx.x] = bl; P.d_bid[blockIdx.x] = bi;
  }
}

__global__ void k_cen_lm_red(KP P, int g_lm, int step_d) {
  const int tid = threadIdx.x;
  __shared__ float sm_m[600];
  __shared__ float sm_l[600];
  __shared__ int sm_id[600];
  for (int i = tid; i < g_lm; i += NTH_BIG) { sm_m[i] = P.d_bmax[i]; sm_l[i] = P.d_bl[i]; sm_id[i] = P.d_bid[i]; }
  __syncthreads();
  if (tid == 0) {
    float bm = NEG_INF, bl = 0.f; int bi = 0x7fffffff;
    for (int i = 0; i < g_lm; ++i) {
      const float m = sm_m[i], l = sm_l[i]; const int id = sm_id[i];
      if (l == 0.f) continue;
      if (m > bm) { bl = bl * expf(bm - m) + l; bm = m; bi = id; }
      else if (m == bm) { bl += l; if (id < bi) bi = id; }
      else { bl += l * expf(m - bm); }
    }
    const float pr = (bl > 0.f) ? (1.f / bl) : 0.f;
    P.d_out_tok[0] = bi; P.d_out_prob[0] = pr;
    *P.h_dtok = bi; *P.h_dprob = pr;
    P.d_tok_in[0] = bi;
    P.feed[step_d + 1] = bi;
    if (step_d == 0) P.ctrl[5] += P.ctrl[3];
    else if (step_d == 1) P.ctrl[5] += 1;
  }
}

// ------------------------------------------------------------------ Graph Builders & Spec Runner
template <int NB, int FGU>
static void set_ver_attrs() {
  cudaFuncSetAttribute(k_mamba_in<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * HID * 4);
  cudaFuncSetAttribute(k_mamba_out<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * DIN * 4);
  cudaFuncSetAttribute(k_moe_s1<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * HID * 4);
  cudaFuncSetAttribute(k_moe_shd<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * SFF * 4);
  cudaFuncSetAttribute(k_moe_expgu<NB, FGU>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * LAT * 4);
  cudaFuncSetAttribute(k_moe_expd<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * TOPK * FF * 4);
  cudaFuncSetAttribute(k_moe_l2<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * LAT * 4);
  cudaFuncSetAttribute(k_mla_1<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * HID * 4);
  cudaFuncSetAttribute(k_mla_2<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * QLR * 4);
  cudaFuncSetAttribute(k_mla_attn<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMF_ATT * 4);
  cudaFuncSetAttribute(k_mla_merge<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (3 + NB) * KVR * 4);
  cudaFuncSetAttribute(k_mla_o<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * AH * VD * 4);
  cudaFuncSetAttribute(k_lm_dots<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * HID * 4);
}

template <int NB, int FGU>
static cudaGraphExec_t cap_ver(const KP& P, const std::vector<int>& ltypes) {
  set_ver_attrs<NB, FGU>();
  constexpr int G_EXP_GU = (NB == 1 && FGU == 0) ? 396 : 264;
  constexpr int G_EXP_L2 = (NB <= 2) ? 528 : 396;
  constexpr int G_MLA2 = (NB <= 2) ? 528 : 528;
  constexpr int G_LM = (NB <= 2) ? 528 : 396;
  cudaStream_t st; cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
  cudaGraph_t gr; cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
  k_v_init<NB><<<NB * 2, NTH_G, 0, st>>>(P);
  int mamc = 0;
  for (int l = 0; l < NLAYER; ++l) {
    int ty = ltypes[l];
    int cap = (l == 14) ? 1 : (l == 35) ? 2 : 0;
    k_rms_hid<NB><<<NB, NTH_G, 0, st>>>(P, l, cap);
    if (ty == 0) {
      k_mamba_in<NB><<<396, NTH_G, NB * HID * 4, st>>>(P, l);
      k_mamba_scan<NB><<<132, NTH_BIG, 0, st>>>(P, l, mamc);
      k_mamba_out<NB><<<396, NTH_G, NB * DIN * 4, st>>>(P, l, mamc);
      mamc++;
    } else if (ty == 1) {
      k_moe_s1<NB><<<396, NTH_G, NB * HID * 4, st>>>(P, l);
      k_moe_prep<NB><<<1, NTH_G, 0, st>>>(P, l);
      k_moe_shd<NB><<<396, NTH_G, NB * SFF * 4, st>>>(P, l);
      k_moe_expgu<NB, FGU><<<G_EXP_GU, NTH_G, NB * LAT * 4, st>>>(P, l);
      k_moe_expd<NB><<<132, NTH_BIG, NB * TOPK * FF * 4, st>>>(P, l);
      k_moe_l2_prep<NB><<<NB, NTH_G, 0, st>>>(P, l);
      k_moe_l2<NB><<<G_EXP_L2, NTH_G, NB * LAT * 4, st>>>(P, l);
    } else {
      k_mla_1<NB><<<132, NTH_G, NB * HID * 4, st>>>(P, l, false);
      k_mla_prep<NB><<<1, NTH_BIG, 0, st>>>(P, l, 0);
      k_mla_2<NB><<<G_MLA2, NTH_G, NB * QLR * 4, st>>>(P, l);
      k_mla_attn<NB><<<132, NTH_BIG, SMF_ATT * 4, st>>>(P, l, 0);
      k_mla_merge<NB><<<132, NTH_BIG, (3 + NB) * KVR * 4, st>>>(P, l, 0);
      k_mla_o<NB><<<396, NTH_G, NB * AH * VD * 4, st>>>(P, l, P.x);
    }
  }
  k_rms_hid<NB><<<NB, NTH_G, 0, st>>>(P, 0, 3);
  k_lm_dots<NB><<<G_LM, NTH_G, NB * HID * 4, st>>>(P, G_LM);
  k_lm_red_verify<NB><<<1, 128, 0, st>>>(P, G_LM);
  cudaStreamEndCapture(st, &gr);
  cudaGraphExec_t ex; cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0);
  cudaGraphDestroy(gr); cudaStreamDestroy(st);
  return ex;
}

template <int NB>
static cudaGraphExec_t cap_draft(const KP& P, bool is_d0, bool with_head, int step_d) {
  cudaFuncSetAttribute(k_draft_fc_fusion<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * 3 * HID * 4);
  cudaFuncSetAttribute(k_draft_eh<NB, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * 2 * HID * 4);
  cudaFuncSetAttribute(k_draft_eh<NB, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * 2 * HID * 4);
  cudaFuncSetAttribute(k_mla_1<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * HID * 4);
  cudaFuncSetAttribute(k_mla_2<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * QLR * 4);
  cudaFuncSetAttribute(k_mla_attn<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMF_ATT * 4);
  cudaFuncSetAttribute(k_mla_merge<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (3 + NB) * KVR * 4);
  cudaFuncSetAttribute(k_mla_o<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * AH * VD * 4);
  cudaFuncSetAttribute(k_draft_mlp_gu<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * HID * 4);
  cudaFuncSetAttribute(k_draft_mlp_down<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, NB * DFF * 4);
  cudaFuncSetAttribute(k_cen_dots, cudaFuncAttributeMaxDynamicSharedMemorySize, HID * 4);
  cudaFuncSetAttribute(k_cen_lm_dots, cudaFuncAttributeMaxDynamicSharedMemorySize, HID * 4);
  constexpr int G_EH = (NB <= 2) ? 396 : 264;
  constexpr int G_MD = (NB <= 2) ? 396 : 264;
  constexpr int G_FC = (NB <= 2) ? 264 : 132;
  cudaStream_t st; cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
  cudaGraph_t gr; cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
  if (is_d0) {
    k_draft_fc_fusion<NB><<<G_FC, NTH_G, NB * 3 * HID * 4, st>>>(P);
    k_draft_eh<NB, true><<<G_EH, NTH_G, NB * 2 * HID * 4, st>>>(P);
  } else {
    k_draft_eh<NB, false><<<G_EH, NTH_G, NB * 2 * HID * 4, st>>>(P);
  }
  k_mla_1<NB><<<132, NTH_G, NB * HID * 4, st>>>(P, NLAYER, true);
  k_mla_prep<NB><<<1, NTH_BIG, 0, st>>>(P, NLAYER, 5);
  k_mla_2<NB><<<528, NTH_G, NB * QLR * 4, st>>>(P, NLAYER);
  k_mla_attn<NB><<<132, NTH_BIG, SMF_ATT * 4, st>>>(P, NLAYER, 5);
  k_mla_merge<NB><<<132, NTH_BIG, (3 + NB) * KVR * 4, st>>>(P, NLAYER, 5);
  k_mla_o<NB><<<396, NTH_G, NB * AH * VD * 4, st>>>(P, NLAYER, P.d_x);
  k_draft_mlp_gu<NB><<<396, NTH_G, NB * HID * 4, st>>>(P);
  k_draft_mlp_down<NB><<<G_MD, NTH_G, NB * DFF * 4, st>>>(P);
  if (with_head) {
    k_draft_fnorm<NB><<<1, NTH_G, 0, st>>>(P);
    k_cen_dots<<<264, NTH_G, HID * 4, st>>>(P);
    k_cen_select<<<1, NTH_BIG, 0, st>>>(P);
    k_cen_lm_dots<<<528, NTH_G, HID * 4, st>>>(P, 528);
    k_cen_lm_red<<<1, NTH_BIG, 0, st>>>(P, 528, step_d);
  }
  cudaStreamEndCapture(st, &gr);
  cudaGraphExec_t ex; cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0);
  cudaGraphDestroy(gr); cudaStreamDestroy(st);
  return ex;
}

static KP make_kp(std::vector<int64_t> pt, std::vector<int64_t> iv, std::vector<double> fv) {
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
  p.xs_g = (float*)pt[i++]; p.moe_i = (int*)pt[i++]; p.moe_w = (float*)pt[i++];
  p.ctrl = (int*)pt[i++]; p.feed = (int*)pt[i++]; p.tok = (int*)pt[i++]; p.gen = (int*)pt[i++];
  p.forced = (const int*)pt[i++];
  p.h14 = (bf16*)pt[i++]; p.h35 = (bf16*)pt[i++]; p.hfin = (bf16*)pt[i++];
  p.d_fc = (const void*)pt[i++]; p.d_enw = (const bf16*)pt[i++]; p.d_hnw = (const bf16*)pt[i++];
  p.d_ehw = (const void*)pt[i++]; p.d_pmlp = (const bf16*)pt[i++]; p.d_mg = (const void*)pt[i++];
  p.d_mu = (const void*)pt[i++]; p.d_md = (const void*)pt[i++]; p.d_fnw = (const bf16*)pt[i++];
  p.d_h0 = (bf16*)pt[i++]; p.d_curh = (bf16*)pt[i++]; p.d_x = (bf16*)pt[i++]; p.d_act = (bf16*)pt[i++];
  p.d_tok_in = (int*)pt[i++]; p.d_out_tok = (int*)pt[i++]; p.d_out_prob = (float*)pt[i++];
  p.cen_w = (const void*)pt[i++]; p.cen_sz = (const float*)pt[i++]; p.cen_off = (const int*)pt[i++];
  p.lm_sort = (const void*)pt[i++]; p.lm_orig = (const int*)pt[i++];
  p.cen_s = (float*)pt[i++]; p.kept_start = (int*)pt[i++]; p.kept_cum = (int*)pt[i++]; p.kept_meta = (int*)pt[i++];
  p.d_bmax = (float*)pt[i++]; p.d_bl = (float*)pt[i++]; p.d_bid = (int*)pt[i++];
  p.nforced = (int)iv[0];
  p.eps = (float)fv[0]; p.gn_eps = (float)fv[1]; p.scale = (float)fv[2]; p.att_scale = (float)fv[3];
  p.cen_bud = (float)fv[4];
  return p;
}

struct GraphCache {
  bool ready = false;
  int fused_gu = -1;
  cudaGraphExec_t ver[5] = {};
  cudaGraphExec_t d0_kv[5] = {};
  cudaGraphExec_t d0_head[5] = {};
  cudaGraphExec_t d1 = nullptr;
  cudaGraphExec_t d2 = nullptr;
  int* h_ctrl = nullptr;
  int* h_dtok = nullptr;
  float* h_dprob = nullptr;
};
static GraphCache GC;

void ensure_cache(KP& p, const std::vector<int>& lt, int fgu) {
  if (!GC.h_ctrl) {
    cudaHostAlloc(&GC.h_ctrl, 64, cudaHostAllocMapped);
    cudaHostAlloc(&GC.h_dtok, 16, cudaHostAllocMapped);
    cudaHostAlloc(&GC.h_dprob, 16, cudaHostAllocMapped);
  }
  p.h_ctrl = GC.h_ctrl; p.h_dtok = GC.h_dtok; p.h_dprob = GC.h_dprob;
  if (GC.ready && GC.fused_gu == fgu) return;
  if (GC.ready) {
    for (int i = 1; i <= 4; ++i) {
      if (GC.ver[i]) cudaGraphExecDestroy(GC.ver[i]);
      if (GC.d0_kv[i]) cudaGraphExecDestroy(GC.d0_kv[i]);
      if (GC.d0_head[i]) cudaGraphExecDestroy(GC.d0_head[i]);
    }
    if (GC.d1) cudaGraphExecDestroy(GC.d1);
    if (GC.d2) cudaGraphExecDestroy(GC.d2);
  }
  if (fgu == 2) {
    GC.ver[1] = cap_ver<1, 0>(p, lt); GC.ver[2] = cap_ver<2, 2>(p, lt);
    GC.ver[3] = cap_ver<3, 2>(p, lt); GC.ver[4] = cap_ver<4, 2>(p, lt);
  } else {
    GC.ver[1] = cap_ver<1, 0>(p, lt); GC.ver[2] = cap_ver<2, 0>(p, lt);
    GC.ver[3] = cap_ver<3, 0>(p, lt); GC.ver[4] = cap_ver<4, 0>(p, lt);
  }
  GC.d0_kv[1] = cap_draft<1>(p, true, false, 0); GC.d0_kv[2] = cap_draft<2>(p, true, false, 0);
  GC.d0_kv[3] = cap_draft<3>(p, true, false, 0); GC.d0_kv[4] = cap_draft<4>(p, true, false, 0);
  GC.d0_head[1] = cap_draft<1>(p, true, true, 0); GC.d0_head[2] = cap_draft<2>(p, true, true, 0);
  GC.d0_head[3] = cap_draft<3>(p, true, true, 0); GC.d0_head[4] = cap_draft<4>(p, true, true, 0);
  GC.d1 = cap_draft<1>(p, false, true, 1);
  GC.d2 = cap_draft<1>(p, false, true, 2);
  GC.fused_gu = fgu;
  GC.ready = true;
}

// Parity helper for 1-step drafter unit test on Python eval tensors
std::vector<double> test_draft_step(std::vector<int64_t> pt, std::vector<int64_t> iv, std::vector<double> fv,
                                    std::vector<int64_t> lt64, int64_t pos, int64_t tok0) {
  KP p = make_kp(pt, iv, fv);
  std::vector<int> lt(lt64.begin(), lt64.end());
  ensure_cache(p, lt, 2);
  int cinit[16] = {(int)pos, 0, 1, 1, 0, (int)pos, (int)pos + 1, 10, 0};
  cudaMemcpy(p.ctrl, cinit, sizeof(cinit), cudaMemcpyHostToDevice);
  int tk = (int)tok0;
  cudaMemcpy(p.d_tok_in, &tk, sizeof(int), cudaMemcpyHostToDevice);
  cudaGraphLaunch(GC.d0_head[1], 0); cudaStreamSynchronize(0);
  double t1 = (double)(*GC.h_dtok), p1 = (double)(*GC.h_dprob);
  cudaGraphLaunch(GC.d1, 0); cudaStreamSynchronize(0);
  double t2 = (double)(*GC.h_dtok), p2 = (double)(*GC.h_dprob);
  cudaGraphLaunch(GC.d2, 0); cudaStreamSynchronize(0);
  double t3 = (double)(*GC.h_dtok), p3 = (double)(*GC.h_dprob);
  return {t1, p1, t2, p2, t3, p3};
}

// Full prefill + decode loop in C++. Returns [decode_ms, npasses, ngen, acc1, acc2, acc3, acc4, cnt1, cnt2, cnt3, cnt4, n_accepted_drafts, n_drafted]
std::vector<double> run_spec_prompt(std::vector<int64_t> pt, std::vector<int64_t> iv, std::vector<double> fv,
                                    std::vector<int64_t> lt64, std::vector<int64_t> prompt_v,
                                    int64_t target, int64_t fgu, int64_t use_spec,
                                    double t1, double t2_j, double t3_j) {
  KP p = make_kp(pt, iv, fv);
  std::vector<int> lt(lt64.begin(), lt64.end());
  ensure_cache(p, lt, (int)fgu);
  int nprompt = (int)prompt_v.size();
  std::vector<int> p32(prompt_v.begin(), prompt_v.end());
  cudaMemcpy((void*)p.forced, p32.data(), nprompt * sizeof(int), cudaMemcpyHostToDevice);

  int cinit[16] = {0, 0, 4, 0, 0, 0, nprompt, (int)target, 1};
  cudaMemcpy(p.ctrl, cinit, sizeof(cinit), cudaMemcpyHostToDevice);

  int pos = 0;
  while (pos < nprompt) {
    int nb = nprompt - pos; if (nb > 4) nb = 4;
    cudaMemcpy(p.feed, p32.data() + pos, nb * sizeof(int), cudaMemcpyHostToDevice);
    cudaGraphLaunch(GC.ver[nb], 0);
    bool is_last_pre = (pos + nb >= nprompt);
    if (use_spec) {
      if (!is_last_pre) {
        cudaGraphLaunch(GC.d0_kv[nb], 0);
      } else {
        cudaGraphLaunch(GC.d0_head[nb], 0);
      }
    }
    cudaStreamSynchronize(0);
    pos = GC.h_ctrl[0];
  }

  int next_nb = 1;
  if (use_spec) {
    float p1 = *GC.h_dprob;
    if (p1 >= (float)t1) {
      next_nb = 2;
      cudaGraphLaunch(GC.d1, 0); cudaStreamSynchronize(0);
      float p2 = *GC.h_dprob;
      if (p1 * p2 >= (float)t2_j) {
        next_nb = 3;
        cudaGraphLaunch(GC.d2, 0); cudaStreamSynchronize(0);
        float p3 = *GC.h_dprob;
        if (p1 * p2 * p3 >= (float)t3_j) next_nb = 4;
      }
    }
  }

  cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
  cudaEventRecord(ev0, 0);

  int ngen = GC.h_ctrl[4];
  int npasses = 0;
  int cnt[5] = {0, 0, 0, 0, 0};
  int acc_d = 0, dr_d = 0;

  while (ngen < (int)target) {
    int nb = next_nb;
    cnt[nb]++;
    dr_d += (nb - 1);
    cudaGraphLaunch(GC.ver[nb], 0);
    cudaStreamSynchronize(0);

    int k_acc = GC.h_ctrl[3];
    ngen = GC.h_ctrl[4];
    acc_d += (k_acc - 1);
    npasses++;
    if (ngen >= (int)target) break;

    if (GC.h_ctrl[9] > 0) k_mamba_restore<<<46, NTH_G>>>(p, GC.h_ctrl[9], GC.h_ctrl[1]);
    next_nb = 1;
    if (use_spec) {
      cudaGraphLaunch(GC.d0_head[k_acc], 0); cudaStreamSynchronize(0);
      float p1 = *GC.h_dprob;
      if (p1 >= (float)t1) {
        next_nb = 2;
        cudaGraphLaunch(GC.d1, 0); cudaStreamSynchronize(0);
        float p2 = *GC.h_dprob;
        if (p1 * p2 >= (float)t2_j) {
          next_nb = 3;
          cudaGraphLaunch(GC.d2, 0); cudaStreamSynchronize(0);
          float p3 = *GC.h_dprob;
          if (p1 * p2 * p3 >= (float)t3_j) next_nb = 4;
        }
      }
    }
  }

  cudaEventRecord(ev1, 0); cudaEventSynchronize(ev1);
  float ms = 0.f; cudaEventElapsedTime(&ms, ev0, ev1);
  cudaEventDestroy(ev0); cudaEventDestroy(ev1);
  return {(double)ms, (double)npasses, (double)ngen, (double)cnt[1], (double)cnt[2],
          (double)cnt[3], (double)cnt[4], (double)acc_d, (double)dr_d};
}

std::vector<double> diag_timings(std::vector<int64_t> pt, std::vector<int64_t> iv, std::vector<double> fv,
                                 std::vector<int64_t> lt64) {
  KP p = make_kp(pt, iv, fv);
  std::vector<int> lt(lt64.begin(), lt64.end());
  ensure_cache(p, lt, 2);
  int cinit[16] = {1024, 0, 1, 1, 0, 1024, 1024, 1050, 0};
  cudaMemcpy(p.ctrl, cinit, sizeof(cinit), cudaMemcpyHostToDevice);
  int f4[4] = {10, 20, 30, 40};
  cudaMemcpy(p.feed, f4, sizeof(f4), cudaMemcpyHostToDevice);
  cudaMemcpy(p.d_tok_in, f4, sizeof(f4), cudaMemcpyHostToDevice);
  auto tgraph = [&](cudaGraphExec_t ex, int iters = 32) -> double {
    cudaGraphLaunch(ex, 0); cudaStreamSynchronize(0);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a, 0);
    for (int i = 0; i < iters; ++i) { cudaGraphLaunch(ex, 0); cudaStreamSynchronize(0); }
    cudaEventRecord(b, 0); cudaEventSynchronize(b);
    float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return (double)(ms / iters);
  };
  std::vector<double> out;
  for (int i = 1; i <= 4; ++i) {
    cudaMemcpy(p.ctrl, cinit, sizeof(cinit), cudaMemcpyHostToDevice);
    out.push_back(tgraph(GC.ver[i], 16));
  }
  for (int i = 1; i <= 4; ++i) {
    cudaMemcpy(p.ctrl, cinit, sizeof(cinit), cudaMemcpyHostToDevice);
    out.push_back(tgraph(GC.d0_head[i], 32));
  }
  out.push_back(tgraph(GC.d0_kv[4], 32));
  out.push_back(tgraph(GC.d1, 32));
  out.push_back(tgraph(GC.d2, 32));
  // Break down individual kernels of d1
  auto tk = [&](auto fn) -> double {
    cudaStreamSynchronize(0);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a, 0);
    for (int i = 0; i < 32; ++i) fn();
    cudaEventRecord(b, 0); cudaEventSynchronize(b);
    float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return (double)(ms / 32.0);
  };
  out.push_back(tk([&]{ k_draft_fc_fusion<1><<<264, NTH_G, 3*HID*4>>>(p); }));
  out.push_back(tk([&]{ k_draft_eh<1, false><<<396, NTH_G, 2*HID*4>>>(p); }));
  out.push_back(tk([&]{ k_mla_1<1><<<132, NTH_G, HID*4>>>(p, NLAYER, true); k_mla_prep<1><<<1, NTH_BIG>>>(p, NLAYER, 5);
                         k_mla_2<1><<<528, NTH_G, QLR*4>>>(p, NLAYER); k_mla_attn<1><<<132, NTH_BIG, SMF_ATT*4>>>(p, NLAYER, 5);
                         k_mla_merge<1><<<132, NTH_BIG, 4*KVR*4>>>(p, NLAYER, 5); k_mla_o<1><<<396, NTH_G, AH*VD*4>>>(p, NLAYER, p.d_x); }));
  out.push_back(tk([&]{ k_draft_mlp_gu<1><<<396, NTH_G, HID*4>>>(p); k_draft_mlp_down<1><<<396, NTH_G, DFF*4>>>(p); k_draft_fnorm<1><<<1, NTH_G>>>(p); }));
  out.push_back(tk([&]{ k_cen_dots<<<264, NTH_G, HID*4>>>(p); }));
  out.push_back(tk([&]{ k_cen_select<<<1, NTH_BIG>>>(p); }));
  out.push_back(tk([&]{ k_cen_lm_dots<<<528, NTH_G, HID*4>>>(p, 528); k_cen_lm_red<<<1, NTH_BIG>>>(p, 528, 1); }));
  int km[2] = {0, 0};
  cudaMemcpy(km, p.kept_meta, sizeof(km), cudaMemcpyDeviceToHost);
  out.push_back((double)km[0]);
  out.push_back((double)km[1]);
  return out;
}

std::string err(int64_t e) { return std::string(cudaGetErrorString((cudaError_t)e)); }
"""

CPP_SRC = r"""
#include <vector>
#include <string>
#include <cstdint>
std::vector<double> test_draft_step(std::vector<int64_t> pt, std::vector<int64_t> iv, std::vector<double> fv,
                                    std::vector<int64_t> lt64, int64_t pos, int64_t tok0);
std::vector<double> run_spec_prompt(std::vector<int64_t> pt, std::vector<int64_t> iv, std::vector<double> fv,
                                    std::vector<int64_t> lt64, std::vector<int64_t> prompt_v,
                                    int64_t target, int64_t fgu, int64_t use_spec,
                                    double t1, double t2_j, double t3_j);
std::vector<double> diag_timings(std::vector<int64_t> pt, std::vector<int64_t> iv, std::vector<double> fv,
                                 std::vector<int64_t> lt64);
std::string err(int64_t e);
"""

F_IDX = dict(TYPE=0, LN=1, M_IN=2, M_CW=3, M_CB=4, M_A=5, M_D=6, M_DTB=7, M_GN=8, M_OUT=9, M_CST=10, M_SST=11,
             E_RT=12, E_BIAS=13, E_L1=14, E_N1=15, E_N2=16, E_L2=17, E_SG=18, E_SU=19, E_SD=20, E_EG=21, E_EU=22,
             E_ED=23, A_QKVA=24, A_QN=25, A_KVN=26, A_KVB=27, A_O=28, A_CKV=29, A_KPE=30, A_MQ=31, M_CST2=32, M_SST2=33)
NF = 34


@app.function(image=IMG, gpu="H100", timeout=2400, volumes={"/vol": VOL})
def run_stage2c(n_sb=16, gen_len=1024, diag_only=False):
    import glob, hashlib, json, math, time
    import torch
    from safetensors import safe_open
    from torch.utils import cpp_extension

    dev, bf = "cuda", torch.bfloat16
    VOL.reload()
    ref = json.load(open(REF_JSON))
    cfg = json.load(open(os.path.join(REPO_DIR, "config.json")))
    HID = cfg["hidden_size"]
    NH, HP, NS, NG = cfg["mamba_num_heads"], cfg["mamba_head_dim"], cfg["mamba_state_dim"], cfg["mamba_num_groups"]
    DIN = NH * HP
    NCONV = DIN + 2 * NG * NS
    LAT, FF = cfg["moe_latent_size"], cfg["moe_intermediate_size"]
    SFF = FF * cfg["n_shared_experts"]
    DFF = 5376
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
    if lo == hi: hi += 0.001
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - lo) / (hi - lo), 0, 1)
    mask = (1.0 - ramp).to(dev)
    inv = fi * (1 - mask) + fe * mask
    fr = torch.outer(torch.arange(MAXPOS, device=dev, dtype=torch.float32), inv)
    COS = (fr.cos() * hf_ms).to(bf).contiguous()
    SIN = (fr.sin() * hf_ms).to(bf).contiguous()

    idx = {}
    for sh in sorted(glob.glob(os.path.join(REPO_DIR, "*.safetensors"))):
        with safe_open(sh, "pt", device="cpu") as f:
            for k in f.keys(): idx[k] = sh
    opened = {}
    def get(name):
        if idx[name] not in opened: opened[idx[name]] = safe_open(idx[name], "pt", device="cpu")
        return opened[idx[name]].get_tensor(name)
    def gb(name): return get(name).to(dev, bf).contiguous()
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
    table = torch.zeros(NLAYER + 1, NF, dtype=torch.int64)
    STATES, CACHES, LTYPES = [], [], []
    t0 = time.time()
    for l, ch in enumerate(pat):
        pre = f"model.decoder.layers.{l}."
        row = table[l]
        def put(key, t):
            keep.append(t); row[F_IDX[key]] = t.data_ptr()
        if ch == "M":
            LTYPES.append(0); row[0] = 0
            m = pre + "mixer."
            put("LN", gb(m + "in_proj.layer_norm_weight"))
            put("M_IN", q8(torch.cat([get(m + "in_proj.weight." + s) for s in "z x B C dt".split()], 0)))
            put("M_CW", torch.cat([get(m + "conv1d.weight." + s).reshape(-1, 4) for s in "x B C".split()], 0).to(dev, bf).contiguous())
            put("M_CB", torch.cat([get(m + "conv1d.bias." + s) for s in "x B C".split()], 0).to(dev, bf).contiguous())
            put("M_A", (-torch.exp(get(m + "A_log").float())).to(dev).contiguous())
            put("M_D", get(m + "D").float().to(dev).contiguous())
            put("M_DTB", get(m + "dt_bias").float().to(dev).contiguous())
            put("M_GN", gb(m + "norm.weight"))
            put("M_OUT", q8(get(m + "out_proj.weight")))
            # 5-slot (2 L2-hot + 3 temp) rolling Mamba buffers
            cst5 = torch.zeros(5, NCONV, 4, dtype=bf, device=dev)
            sst5 = torch.zeros(5, NH, HP, NS, dtype=bf, device=dev)
            STATES.extend([cst5, sst5])
            put("M_CST", cst5); put("M_SST", sst5)
        elif ch == "E":
            LTYPES.append(1); row[0] = 1
            m = pre + "mlp."
            put("LN", gb(pre + "pre_mlp_layernorm.weight"))
            put("E_RT", get(m + "router.weight").float().to(dev).contiguous())
            put("E_BIAS", get(m + "router.e_score_correction_bias").float().to(dev).contiguous())
            put("E_L1", q8(get(p := m + "fc1_latent_proj.weight")))
            put("E_N1", gb(m + "fc1_latent_norm.weight"))
            put("E_N2", gb(m + "fc2_latent_norm.weight"))
            put("E_L2", q8(get(m + "fc2_latent_proj.weight")))
            put("E_SG", q8(get(m + "shared_experts.linear_fc1.gate_proj.weight")))
            put("E_SU", q8(get(m + "shared_experts.linear_fc1.up_proj.weight")))
            put("E_SD", q8(get(m + "shared_experts.linear_fc2.weight")))
            for key, nm_ in (("E_EG", "linear_fc1.gate_proj"), ("E_EU", "linear_fc1.up_proj"), ("E_ED", "linear_fc2")):
                put(key, q8(torch.stack([get(m + "experts.%d.%s.weight" % (e, nm_)) for e in range(NE)], 0)))
        else:
            LTYPES.append(2); row[0] = 2
            a = pre + "self_attention."
            put("LN", gb(pre + "input_layernorm.weight"))
            put("A_QKVA", q8(torch.cat([get(a + "linear_q_down_proj.weight"), get(a + "linear_kv_down_proj.weight")], 0)))
            put("A_QN", gb(a + "q_layernorm.weight"))
            put("A_KVN", gb(a + "kv_layernorm.weight"))
            qb = get(a + "linear_q_up_proj.weight").to(dev, bf)
            kvb = get(a + "linear_kv_up_proj.weight").to(dev, bf)
            wuk = kvb.view(AH, NOPE + VD, KVR)[:, :NOPE, :]
            qbv = qb.view(AH, NOPE + ROPE, QLR)
            mlat = torch.bmm(wuk.float().transpose(1, 2), qbv[:, :NOPE, :].float())
            put("A_MQ", q8(torch.cat([mlat.reshape(AH * KVR, QLR), qbv[:, NOPE:, :].reshape(AH * ROPE, QLR).float()], 0).to(bf)))
            put("A_KVB", q8(kvb))
            put("A_O", q8(get(a + "linear_proj.weight")))
            del qb, kvb, wuk, qbv, mlat
            ckv = torch.zeros(MAXPOS, KVR, dtype=bf, device=dev)
            kpe = torch.zeros(MAXPOS, ROPE, dtype=bf, device=dev)
            CACHES.extend([ckv, kpe])
            put("A_CKV", ckv); put("A_KPE", kpe)

    EMBED = gb("model.embedding.word_embeddings.weight")
    FNORM = gb("model.decoder.final_norm.weight")
    lm_bf = get("output_layer.weight").to(dev, bf)
    LMHEAD = q8(lm_bf)
    opened.clear()

    # Load Step 2B DenseEagle3Drafter into table[NLAYER] + W8 buffers
    dr_sd = torch.load(DR_PT, map_location="cpu", weights_only=True)
    drow = table[NLAYER]
    def dput(key, t):
        keep.append(t); drow[F_IDX[key]] = t.data_ptr()
    drow[0] = 2
    dput("LN", dr_sd["input_layernorm.weight"].to(dev, bf).contiguous())
    dput("A_QKVA", q8(torch.cat([dr_sd["self_attn.linear_q_down_proj.weight"],
                                 dr_sd["self_attn.linear_kv_down_proj.weight"]], 0)))
    dput("A_QN", dr_sd["self_attn.q_layernorm.weight"].to(dev, bf).contiguous())
    dput("A_KVN", dr_sd["self_attn.kv_layernorm.weight"].to(dev, bf).contiguous())
    qb = dr_sd["self_attn.linear_q_up_proj.weight"].to(dev, bf)
    kvb = dr_sd["self_attn.linear_kv_up_proj.weight"].to(dev, bf)
    wuk = kvb.view(AH, NOPE + VD, KVR)[:, :NOPE, :]
    qbv = qb.view(AH, NOPE + ROPE, QLR)
    mlat = torch.bmm(wuk.float().transpose(1, 2), qbv[:, :NOPE, :].float())
    dput("A_MQ", q8(torch.cat([mlat.reshape(AH * KVR, QLR), qbv[:, NOPE:, :].reshape(AH * ROPE, QLR).float()], 0).to(bf)))
    dput("A_KVB", q8(kvb))
    dput("A_O", q8(dr_sd["self_attn.linear_proj.weight"]))
    del qb, kvb, wuk, qbv, mlat
    d_ckv = torch.zeros(MAXPOS, KVR, dtype=bf, device=dev)
    d_kpe = torch.zeros(MAXPOS, ROPE, dtype=bf, device=dev)
    CACHES.extend([d_ckv, d_kpe])
    dput("A_CKV", d_ckv); dput("A_KPE", d_kpe)

    D_FC = q8(dr_sd["fc_fusion.weight"])
    D_ENW = dr_sd["enorm.weight"].to(dev, bf).contiguous()
    D_HNW = dr_sd["hnorm.weight"].to(dev, bf).contiguous()
    D_EHW = q8(dr_sd["eh_proj.weight"])
    D_PMLP = dr_sd["pre_mlp_layernorm.weight"].to(dev, bf).contiguous()
    D_MG = q8(dr_sd["mlp.gate_proj.weight"])
    D_MU = q8(dr_sd["mlp.up_proj.weight"])
    D_MD = q8(dr_sd["mlp.down_proj.weight"])
    D_FNW = dr_sd["final_layernorm.weight"].to(dev, bf).contiguous()
    del dr_sd

    # Build K=4096 Centroids + Contiguous Cluster-Sorted LMHEAD
    Wf = lm_bf.float()
    g_k = torch.Generator(device=dev).manual_seed(0)
    C_cen = Wf[torch.randperm(VOCAB, generator=g_k, device=dev)[:4096]].clone()
    for _ in range(12):
        a_cen = torch.cat([(Wf[i:i + 32768] @ C_cen.T - 0.5 * (C_cen * C_cen).sum(-1)).argmax(-1) for i in range(0, VOCAB, 32768)])
        cnt = torch.bincount(a_cen, minlength=4096).float()
        S_cen = torch.zeros_like(C_cen).index_add_(0, a_cen, Wf)
        ok = cnt > 0
        C_cen[ok] = S_cen[ok] / cnt[ok, None]
    a_cen = torch.cat([(Wf[i:i + 32768] @ C_cen.T - 0.5 * (C_cen * C_cen).sum(-1)).argmax(-1) for i in range(0, VOCAB, 32768)])
    cen_cnt = torch.bincount(a_cen, minlength=4096)
    CEN_SZ = cen_cnt.float().contiguous()
    CEN_OFF = torch.cat([torch.zeros(1, dtype=torch.int32, device=dev), cen_cnt.cumsum(0)[:-1].to(torch.int32)]).contiguous()
    perm = torch.argsort(a_cen, stable=True)
    LM_SORT = LMHEAD[perm].contiguous()
    LM_ORIG = perm.to(torch.int32).contiguous()
    CEN_W = q8(C_cen.to(bf))
    del Wf, lm_bf, C_cen, perm

    TD = table.to(dev).contiguous()
    torch.cuda.empty_cache()
    print(f"All W8 weights + EAGLE-3 + Centroid sorted LM loaded in {time.time() - t0:.1f}s | {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Compile unified CUDA extension (all NB=1..4, FUSED_GU=0 & 2, EAGLE-3, Centroid head)
    NB = 4
    UMAX = NB * TOPK
    NIT = (MAXPOS + 31) // 32
    def z(n, dt=bf): return torch.zeros(n, dtype=dt, device=dev)
    B = dict(
        x=z(NB * HID), zbuf=z(NB * DIN), xbc=z(NB * NCONV), dtb=z(NB * NH, torch.float32),
        ybuf=z(NB * DIN), vbuf=z(NB * DIN, torch.float32), gss=z(2 * NB * NG, torch.float32),
        logits=z(NB * NE, torch.float32), lat_raw=z(NB * LAT), act_sh=z(NB * SFF), sh_out=z(NB * HID),
        act_e=z(NB * TOPK * FF), part_e=z(NB * UMAX * LAT, torch.float32),
        qkva=z(NB * (QLR + KVR + ROPE)), qlat=z(NB * AH * KVR), qpe=z(NB * AH * ROPE),
        apm=z(NB * NIT * AH, torch.float32), apl=z(NB * NIT * AH, torch.float32),
        apo=z(NB * NIT * AH * KVR, torch.float32), vout=z(NB * AH * VD),
        bval=z(NB * 528, torch.float32), bidx=z(NB * 528, torch.int32),
        xs_g=z(NB * 8192, torch.float32), moe_i=z(512, torch.int32), moe_w=z(NB * TOPK, torch.float32),
        ctrl=z(16, torch.int32), feed=z(8, torch.int32), tok=z(8, torch.int32), gen=z(MAXPOS, torch.int32),
        forced=z(MAXPOS, torch.int32),
        h14=z(NB * HID), h35=z(NB * HID), hfin=z(NB * HID),
        d_h0=z(NB * HID), d_curh=z(HID), d_x=z(NB * HID), d_act=z(NB * DFF),
        d_tok_in=z(8, torch.int32), d_out_tok=z(4, torch.int32), d_out_prob=z(4, torch.float32),
        cen_s=z(4096, torch.float32), kept_start=z(4096, torch.int32), kept_cum=z(4096, torch.int32), kept_meta=z(8, torch.int32),
        d_bmax=z(528, torch.float32), d_bl=z(528, torch.float32), d_bid=z(528, torch.int32),
    )
    PT = [t.data_ptr() for t in (TD, EMBED, FNORM, LMHEAD, COS, SIN)] + [
        B[k].data_ptr() for k in ("x zbuf xbc dtb ybuf vbuf gss logits lat_raw act_sh sh_out act_e part_e "
                                  "qkva qlat qpe apm apl apo vout bval bidx xs_g moe_i moe_w ctrl feed tok gen forced "
                                  "h14 h35 hfin").split()
    ] + [t.data_ptr() for t in (D_FC, D_ENW, D_HNW, D_EHW, D_PMLP, D_MG, D_MU, D_MD, D_FNW)] + [
        B[k].data_ptr() for k in ("d_h0 d_curh d_x d_act d_tok_in d_out_tok d_out_prob").split()
    ] + [t.data_ptr() for t in (CEN_W, CEN_SZ, CEN_OFF, LM_SORT, LM_ORIG)] + [
        B[k].data_ptr() for k in ("cen_s kept_start kept_cum kept_meta d_bmax d_bl d_bid").split()
    ]

    defs = dict(HID=HID, DIN=DIN, NH=NH, HP=HP, NS=NS, NG=NG, LAT=LAT, FF=FF, SFF=SFF, DFF=DFF,
                NE=NE, TOPK=TOPK, AH=AH, QLR=QLR, KVR=KVR, NOPE=NOPE, ROPE=ROPE, VD=VD,
                VOCAB=VOCAB, NLAYER=NLAYER, MAXPOS=MAXPOS, DGRP=4)
    key = hashlib.sha1((CUDA_SRC + json.dumps(defs, sort_keys=True)).encode()).hexdigest()[:10]
    tb = time.time()
    ext = cpp_extension.load_inline(name=f"eka_s2c_{key}", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                                    functions=["test_draft_step", "run_spec_prompt", "diag_timings", "err"],
                                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90,code=sm_90", "-lineinfo",
                                                       "-std=c++17"] + [f"-DMK_{k}={v}" for k, v in defs.items()],
                                    with_cuda=True)
    print(f"CUDA extension built in {time.time() - tb:.1f}s", flush=True)

    def clear_all():
        for t in STATES + CACHES: t.zero_()
    fv = [EPS, 1e-5, SCALE, ATT_SCALE, 0.05]

    # Gate 0: Unit check CUDA W8 drafter + Centroid head against eval_bundle
    if os.path.exists(BUNDLE_PT):
        bun = torch.load(BUNDLE_PT, map_location="cpu", weights_only=False)
        ids_all, qhf_all, shf_all, q14_all, s14_all, q35_all, s35_all, lens_all = bun["val_res"][:8]
        def dq_i8(q, s): return (q.float() * s.float().unsqueeze(-1)).to(bf)
        # Take seq 0 position 0 (after prefill pos=0)
        B["h14"][:HID].copy_(dq_i8(q14_all[0, 0].to(dev), s14_all[0, 0].to(dev)))
        B["h35"][:HID].copy_(dq_i8(q35_all[0, 0].to(dev), s35_all[0, 0].to(dev)))
        B["hfin"][:HID].copy_(dq_i8(qhf_all[0, 0].to(dev), shf_all[0, 0].to(dev)))
        clear_all()
        t_out = ext.test_draft_step(PT, [1], fv, LTYPES, 0, int(ids_all[0, 1].item()))
        print(f"Unit draft test (pos=0): d1={int(t_out[0])} (p={t_out[1]:.3f}), d2={int(t_out[2])} (p={t_out[3]:.3f}), d3={int(t_out[4])} (p={t_out[5]:.3f})", flush=True)

    # Gate 1: Exact parity between NB=1 NoSpec vs Step 2C Bayes (first 2 prompts)
    sb_prompts = [r["prompt"] for r in ref["ref"][:n_sb]]
    par_ok, par_tot = 0, 0
    for idx_p in range(2):
        clear_all()
        ext.run_spec_prompt(PT, [MAXPOS], fv, LTYPES, sb_prompts[idx_p], 256, 2, 0, 2.0, 2.0, 2.0)
        g_nospec = B["gen"][:256].cpu().tolist()
        clear_all()
        ext.run_spec_prompt(PT, [MAXPOS], fv, LTYPES, sb_prompts[idx_p], 256, 2, 0, 2.0, 2.0, 2.0)
        g_nospec2 = B["gen"][:256].cpu().tolist()
        clear_all()
        ext.run_spec_prompt(PT, [MAXPOS], fv, LTYPES, sb_prompts[idx_p], 256, 2, 1, 0.45, 0.62, 0.60)
        g_spec = B["gen"][:256].cpu().tolist()
        clear_all()
        ext.run_spec_prompt(PT, [MAXPOS], fv, LTYPES, sb_prompts[idx_p], 256, 2, 1, 0.00, 0.00, 0.00)
        g_spec_nb4 = B["gen"][:256].cpu().tolist()
        fd_11 = next((i for i,(a,b) in enumerate(zip(g_nospec, g_nospec2)) if a!=b), 256)
        fd_1s = next((i for i,(a,b) in enumerate(zip(g_nospec, g_spec)) if a!=b), 256)
        fd_14 = next((i for i,(a,b) in enumerate(zip(g_nospec, g_spec_nb4)) if a!=b), 256)
        fd_s4 = next((i for i,(a,b) in enumerate(zip(g_spec, g_spec_nb4)) if a!=b), 256)
        m = sum(int(a == b) for a, b in zip(g_nospec, g_spec))
        par_ok += m; par_tot += len(g_nospec)
        print(f"Parity p{idx_p}: first_diff NB1_r1/r2={fd_11}, NB1/Bayes={fd_1s}, NB1/FixNB4={fd_14}, Bayes/FixNB4={fd_s4} | match={m}/256", flush=True)
    print(f"Greedy sequence parity (S2C Bayes vs NB=1 NoSpec, 2x256): {par_ok}/{par_tot} ({100*par_ok/par_tot:.2f}%)", flush=True)

    clear_all()
    dt = ext.diag_timings(PT, [MAXPOS], fv, LTYPES)
    print("DIAG ms | ver[1..4]=%s | d0_head[1..4]=%s | d0_kv4=%.3f d1=%.3f d2=%.3f" % (
        [round(x, 3) for x in dt[0:4]], [round(x, 3) for x in dt[4:8]], dt[8], dt[9], dt[10]), flush=True)
    print("DIAG d1 us | fc_fus=%.1f eh=%.1f d_mla=%.1f d_mlp=%.1f cen_dots=%.1f cen_sel=%.1f cen_lm=%.1f | tot_rows=%d nk=%d" % (
        *([x * 1e3 for x in dt[11:18]]), int(dt[18]), int(dt[19])), flush=True)
    if diag_only:
        return {"diag": dt}

    # Ablation Benchmark Suite on SPEED-Bench (16 prompts, 1024 in / 1024 out)
    # (label, fused_gu, use_spec, t1, t2_j, t3_j)
    ABLATIONS = [
        ("NB1_Graph_NoSpec",        2, 0, 2.00, 2.00, 2.00),
        ("S2C_Bayes_FusedGU0",      0, 1, 0.32, 0.48, 0.50),
        ("S2C_FixedNB4_FusedGU2",   2, 1, 0.00, 0.00, 0.00),
        ("S2C_Bayes_34_52_55",      2, 1, 0.34, 0.52, 0.55),
        ("S2C_Bayes_FusedGU2",      2, 1, 0.32, 0.48, 0.50),
    ]

    RESULTS = {}
    for label, fgu, usp, t1, t2, t3 in ABLATIONS:
        # Warmup 1 prompt
        clear_all()
        ext.run_spec_prompt(PT, [MAXPOS], fv, LTYPES, sb_prompts[0], 128, fgu, usp, t1, t2, t3)
        tot_ms, tot_gen, tot_passes = 0.0, 0, 0
        cnts = [0, 0, 0, 0]
        acc_tot, dr_tot = 0, 0
        # For slow baselines use 8 prompts; for main S2C_Bayes_FusedGU2 use all n_sb (16)
        np_eval = n_sb if (label == "S2C_Bayes_FusedGU2") else min(8, n_sb)
        for p_ids in sb_prompts[:np_eval]:
            clear_all()
            res = ext.run_spec_prompt(PT, [MAXPOS], fv, LTYPES, p_ids, gen_len, fgu, usp, t1, t2, t3)
            tot_ms += res[0]; tot_passes += int(res[1]); tot_gen += int(res[2])
            for j in range(4): cnts[j] += int(res[3 + j])
            acc_tot += int(res[7]); dr_tot += int(res[8])
        toks = 1000.0 * tot_gen / tot_ms
        tpp = tot_gen / max(tot_passes, 1)
        msp = tot_ms / max(tot_passes, 1)
        acc_rate = 100.0 * acc_tot / max(dr_tot, 1)
        nb_mix = [round(c / max(tot_passes, 1), 3) for c in cnts]
        print(f"SPEED-Bench ({np_eval}p) | {label:23s} | {toks:6.1f} tok/s ({tot_ms/tot_gen:.3f} ms/tok) | "
              f"{tpp:.3f} tok/pass @ {msp:.3f} ms/pass | acc {acc_rate:.1f}% | NB_mix={nb_mix}", flush=True)
        RESULTS[label] = dict(tok_s=toks, ms_tok=tot_ms/tot_gen, tok_pass=tpp, ms_pass=msp,
                              acc=acc_rate, nb_mix=nb_mix, n_prompts=np_eval)

    # MultiDomain Benchmark (Code, General, Math) on S2C_Bayes_FusedGU2
    if os.path.exists(BUNDLE_PT):
        bun = torch.load(BUNDLE_PT, map_location="cpu", weights_only=False)
        val_recs = bun["val_records"]
        md_res = {}
        # Pick up to 8 prompts per category (Code, General, Math)
        for cat in ("code", "general", "math"):
            sub_recs = [(p_ids, g_ids) for c, p_ids, g_ids in val_recs if c.lower() == cat][:8]
            t_ms, t_gen, t_pass, c4, ac, dr = 0.0, 0, 0, [0, 0, 0, 0], 0, 0
            for p_ids, _ in sub_recs:
                max_g = min(512, MAXPOS - len(p_ids) - 16)
                clear_all()
                r = ext.run_spec_prompt(PT, [MAXPOS], fv, LTYPES, p_ids, max_g, 2, 1, 0.38, 0.70, 0.70)
                t_ms += r[0]; t_pass += int(r[1]); t_gen += int(r[2])
                for k in range(4): c4[k] += int(r[3 + k])
                ac += int(r[7]); dr += int(r[8])
            toks_c = 1000.0 * t_gen / max(t_ms, 1e-6)
            print(f"MultiDomain ({cat:7s}, {len(sub_recs)}p) | S2C_Bayes_FusedGU2 | {toks_c:6.1f} tok/s | "
                  f"{t_gen/max(t_pass,1):.3f} tok/pass @ {t_ms/max(t_pass,1):.3f} ms/pass | acc {100*ac/max(dr,1):.1f}% | "
                  f"mix={[round(x/max(t_pass,1), 2) for x in c4]}", flush=True)
            md_res[cat] = dict(tok_s=toks_c, tok_pass=t_gen/max(t_pass, 1), ms_pass=t_ms/max(t_pass, 1))
        RESULTS["MultiDomain"] = md_res

    with open(OUT_JSON, "w") as f: json.dump(RESULTS, f, indent=2)
    VOL.commit()
    return RESULTS


@app.local_entrypoint()
def main(diag: bool = False):
    res = run_stage2c.remote(diag_only=diag)
    print("\nFINAL SUMMARY:", res)
