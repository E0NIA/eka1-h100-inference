"""eka_nospec_stage25_pdl.py -- Stage 2.5 (S25_FuseShdL2) + Programmatic Dependent Launch A/B (MK_PDL 0/1/2), one container.

eka_nospec_stage25.py -- Batch-1 No-Spec CUDA Graph Stage 2.5 on EKA-1 (H100).

Tests remaining pure-W8 optimizations at 0B spills inside CUDA Graph:
  1. S25_GridTune    : S2 winner + mamba_out@396, mla_o@396, expd@132 + in-kernel atomic lm_red [-1 launch]
  2. S25_FuseShdL2   : S25_GridTune + fused k_moe_shd_l2 (eliminates 23 kernel launches + sh_out HBM R/W)
  3. S25_DP4A_NoLM   : S25_GridTune + per-512 __dp4a on Mamba/MoE/MLA (keeps lm_head FP32xINT8 exact)
  4. S25_DP4A_ShdL2  : S25_FuseShdL2 + per-512 __dp4a on Mamba/MoE/MLA
  5. S25_DP4A_All    : S25_DP4A_ShdL2 + per-512 __dp4a on lm_head
"""
import modal, os

REPO_DIR = "/vol/repo"
REF_JSON = "/vol/out/eka_sb_refs16.json"
OUT_JSON = "/vol/out/eka_nospec_stage25_pdl.json"
MAXPOS = 2112

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
IMG = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
       .pip_install("torch", index_url="https://download.pytorch.org/whl/cu129")
       .pip_install("ninja", "numpy", "safetensors")
       .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "9.0"}))
app = modal.App("pdl-eka1-nospec-stage25")

CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <vector>
#include <string>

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
#define NB 1

#define FUSE_SHDL2 MK_FUSE_SHDL2
#define DP4A_GEMV MK_DP4A_GEMV
#define DP4A_LM MK_DP4A_LM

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

static_assert(NS == 128 && GS == NTH_BIG && NH % NG == 0 && NE == 128 && TOPK <= 32, "layout");
static_assert(AH % NWARP_BIG == 0 && ROPE == 64 && KVR % 64 == 0 && NTH_BIG == 2 * KVR, "attention");

__device__ __forceinline__ long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return (long long)t;
}
__device__ __forceinline__ const wq* wrow(const void* base, size_t r, int K) {
  return reinterpret_cast<const wq*>(reinterpret_cast<const char*>(base) + r * ((size_t)K + WPAD));
}
__device__ __forceinline__ float b2f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 f2b(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ float rndb(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float ldb(const bf16* p) {
  return __bfloat162float(__ushort_as_bfloat16(__ldcg(reinterpret_cast<const unsigned short*>(p))));
}
__device__ __forceinline__ float ldb_ca(const bf16* p) {
  return __bfloat162float(__ushort_as_bfloat16(__ldg(reinterpret_cast<const unsigned short*>(p))));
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
template <int N, int NTH_T, bool USE_LDG = false>
__device__ __forceinline__ void rmsN(const bf16* src, const bf16* w, float* dst, float eps, float* red) {
  static_assert(N % 8 == 0, "rmsN");
  constexpr int NWARP_T = NTH_T >> 5;
  constexpr int C = N / 8, IT = (C + NTH_T - 1) / NTH_T;
  const uint4* s4 = reinterpret_cast<const uint4*>(src);
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  uint4 u[IT], wv[IT];
  #pragma unroll
  for (int j = 0; j < IT; ++j) {
    const int c = threadIdx.x + j * NTH_T;
    if (c < C) {
      u[j] = USE_LDG ? __ldg(s4 + c) : __ldcg(s4 + c);
      wv[j] = __ldg(w4 + c);
    }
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
  static_assert(N % 8 == 0, "stageN");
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
  static_assert(N % 4 == 0, "stageF");
  constexpr int C = N / 4, IT = (C + NTH_T - 1) / NTH_T;
  const float4* s4 = reinterpret_cast<const float4*>(src);
  float4* d4 = reinterpret_cast<float4*>(dst);
  #pragma unroll
  for (int j = 0; j < IT; ++j) {
    const int c = threadIdx.x + j * NTH_T;
    if (c < C) d4[c] = s4[c];
  }
}

__device__ __forceinline__ int q1(float v, float inv) {
  int q = __float2int_rn(v * inv);
  return q < -127 ? -127 : (q > 127 ? 127 : q);
}
__device__ __forceinline__ unsigned pack4(const float4& v, float inv) {
  return ((unsigned)(q1(v.x, inv) & 0xff))
       | (((unsigned)(q1(v.y, inv) & 0xff)) << 8)
       | (((unsigned)(q1(v.z, inv) & 0xff)) << 16)
       | (((unsigned)(q1(v.w, inv) & 0xff)) << 24);
}
__device__ __forceinline__ unsigned pack4_2x(const float* f, float inv) {
  return pack4(make_float4(f[0], f[1], f[2], f[3]), inv);
}

// Quantize N floats in sm_f into per-512 int8 (uint4* xq4) + scale float xsc[MI]. Requires NWARP >= MI.
template <int N>
__device__ __forceinline__ void quant_512_from_f(const float* sm_f, uint4* xq4, float* xsc) {
  constexpr int ce = N >> 4, MI = (ce + 31) / 32;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (warp < MI) {
    const int c = warp * 32 + lane;
    float4 v0 = {}, v1 = {}, v2 = {}, v3 = {};
    float mx = 0.f;
    if (c < ce) {
      const float4* f4 = reinterpret_cast<const float4*>(sm_f + c * 16);
      v0 = f4[0]; v1 = f4[1]; v2 = f4[2]; v3 = f4[3];
      mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
      mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
      mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
      mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
    }
    mx = warp_max(mx);
    const float sc = fmaxf(mx, 1e-12f) / 127.f;
    const float inv = 1.f / sc;
    if (lane == 0) xsc[warp] = sc;
    if (c < ce) {
      xq4[c] = make_uint4(pack4(v0, inv), pack4(v1, inv), pack4(v2, inv), pack4(v3, inv));
    }
  }
  __syncthreads();
}

// Quantize N bf16 elements from global memory directly into per-512 int8 (uint4* xq4) + float xsc[MI].
template <int N>
__device__ __forceinline__ void stageN_q512(const bf16* src, uint4* xq4, float* xsc) {
  constexpr int ce = N >> 4, MI = (ce + 31) / 32;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (warp < MI) {
    const int c = warp * 32 + lane;
    float f0[8] = {}, f1[8] = {};
    float mx = 0.f;
    if (c < ce) {
      const uint4* s4 = reinterpret_cast<const uint4*>(src + c * 16);
      unpack8(__ldcg(s4 + 0), f0);
      unpack8(__ldcg(s4 + 1), f1);
      #pragma unroll
      for (int k = 0; k < 8; ++k) mx = fmaxf(mx, fmaxf(fabsf(f0[k]), fabsf(f1[k])));
    }
    mx = warp_max(mx);
    const float sc = fmaxf(mx, 1e-12f) / 127.f;
    const float inv = 1.f / sc;
    if (lane == 0) xsc[warp] = sc;
    if (c < ce) {
      xq4[c] = make_uint4(pack4_2x(f0, inv), pack4_2x(f0 + 4, inv), pack4_2x(f1, inv), pack4_2x(f1 + 4, inv));
    }
  }
  __syncthreads();
}

__device__ __forceinline__ uint4 ldw(const uint4* p) {
  uint4 r;
  unsigned long long pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
  return r;
}

__device__ __forceinline__ void fma16_1(const uint4& u, const float* x0, int off, int r, float& a0, float& a1) {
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
    const float4 y0 = reinterpret_cast<const float4*>(x0 + off)[(r + q) & 3];
    a0 = fmaf(f0, y0.x, a0); a1 = fmaf(f1, y0.y, a1);
    a0 = fmaf(f2, y0.z, a0); a1 = fmaf(f3, y0.w, a1);
  }
}

template <int K_FIXED>
__device__ __forceinline__ float dot_w8_burst(const wq* __restrict__ w, const float* x0, int lane) {
  constexpr int ce = K_FIXED >> 4;
  constexpr int MI = (ce + 31) / 32;
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  uint4 u[MI];
  #pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int c = lane + 32 * i;
    if (c < ce) u[i] = ldw(w4 + c);
  }
  const int r = (lane >> 1) & 3;
  float a0 = 0.f, a1 = 0.f;
  #pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int c = lane + 32 * i;
    if (c < ce) fma16_1(u[i], x0, c * 16, r, a0, a1);
  }
  const float s = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(w) + K_FIXED));
  return warp_sum(a0 + a1) * s;
}

template <int K_FIXED>
__device__ __forceinline__ float dot_w8_dp4a(const wq* __restrict__ w, const uint4* xq4, const float* xsc, int lane) {
  constexpr int ce = K_FIXED >> 4;
  constexpr int MI = (ce + 31) / 32;
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  uint4 u[MI];
  #pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int c = lane + 32 * i;
    if (c < ce) u[i] = ldw(w4 + c);
  }
  float sum = 0.f;
  #pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int c = lane + 32 * i;
    if (c < ce) {
      const uint4 xv = xq4[c];
      int acc = 0;
      acc = __dp4a((int)u[i].x, (int)xv.x, acc);
      acc = __dp4a((int)u[i].y, (int)xv.y, acc);
      acc = __dp4a((int)u[i].z, (int)xv.z, acc);
      acc = __dp4a((int)u[i].w, (int)xv.w, acc);
      sum = fmaf((float)acc, xsc[i], sum);
    }
  }
  const float s = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(w) + K_FIXED));
  return warp_sum(sum) * s;
}

template <int K_FIXED>
__device__ __forceinline__ float dot_w8_dp4a_range(const wq* __restrict__ w, const uint4* xq4, const float* xsc,
                                                   int k0, int k1, int lane) {
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  const int ce = k1 >> 4;
  float sum = 0.f;
  for (int c = (k0 >> 4) + lane; c < ce; c += 32) {
    const uint4 wv = ldw(w4 + c);
    const uint4 xv = xq4[c];
    int acc = 0;
    acc = __dp4a((int)wv.x, (int)xv.x, acc);
    acc = __dp4a((int)wv.y, (int)xv.y, acc);
    acc = __dp4a((int)wv.z, (int)xv.z, acc);
    acc = __dp4a((int)wv.w, (int)xv.w, acc);
    sum = fmaf((float)acc, xsc[c >> 5], sum);
  }
  const float s = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(w) + K_FIXED));
  return warp_sum(sum) * s;
}

template <int GRP = 4>
__device__ __forceinline__ float dot_w8(const wq* __restrict__ w, const float* x0, int k0, int k1, int lane, int K) {
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  float a0 = 0.f, a1 = 0.f;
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
      if (c < ce) fma16_1(u[i], x0, c * 16, r, a0, a1);
    }
  }
  const float s = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(w) + K));
  return warp_sum(a0 + a1) * s;
}

template <int K_FIXED>
__device__ __forceinline__ void dot_gu_burst(const wq* __restrict__ wg, const wq* __restrict__ wu, const float* x0,
                                             int lane, float& rg, float& ru) {
  constexpr int ce = K_FIXED >> 4;
  constexpr int MI = (ce + 31) / 32;
  const uint4* w4g = reinterpret_cast<const uint4*>(wg);
  const uint4* w4u = reinterpret_cast<const uint4*>(wu);
  uint4 ug[MI], uu[MI];
  #pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int c = lane + 32 * i;
    if (c < ce) { ug[i] = ldw(w4g + c); uu[i] = ldw(w4u + c); }
  }
  const int r = (lane >> 1) & 3;
  float ga0 = 0.f, ga1 = 0.f, ua0 = 0.f, ua1 = 0.f;
  #pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int c = lane + 32 * i;
    if (c < ce) {
      fma16_1(ug[i], x0, c * 16, r, ga0, ga1);
      fma16_1(uu[i], x0, c * 16, r, ua0, ua1);
    }
  }
  const float sg = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(wg) + K_FIXED));
  const float su = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(wu) + K_FIXED));
  rg = warp_sum(ga0 + ga1) * sg;
  ru = warp_sum(ua0 + ua1) * su;
}

template <int K_FIXED>
__device__ __forceinline__ void dot_gu_dp4a(const wq* __restrict__ wg, const wq* __restrict__ wu,
                                            const uint4* xq4, const float* xsc, int lane, float& rg, float& ru) {
  constexpr int ce = K_FIXED >> 4;
  constexpr int MI = (ce + 31) / 32;
  const uint4* w4g = reinterpret_cast<const uint4*>(wg);
  const uint4* w4u = reinterpret_cast<const uint4*>(wu);
  uint4 ug[MI], uu[MI];
  #pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int c = lane + 32 * i;
    if (c < ce) { ug[i] = ldw(w4g + c); uu[i] = ldw(w4u + c); }
  }
  float sg_sum = 0.f, su_sum = 0.f;
  #pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int c = lane + 32 * i;
    if (c < ce) {
      const uint4 xv = xq4[c];
      int ag = 0, au = 0;
      ag = __dp4a((int)ug[i].x, (int)xv.x, ag); au = __dp4a((int)uu[i].x, (int)xv.x, au);
      ag = __dp4a((int)ug[i].y, (int)xv.y, ag); au = __dp4a((int)uu[i].y, (int)xv.y, au);
      ag = __dp4a((int)ug[i].z, (int)xv.z, ag); au = __dp4a((int)uu[i].z, (int)xv.z, au);
      ag = __dp4a((int)ug[i].w, (int)xv.w, ag); au = __dp4a((int)uu[i].w, (int)xv.w, au);
      const float sc = xsc[i];
      sg_sum = fmaf((float)ag, sc, sg_sum);
      su_sum = fmaf((float)au, sc, su_sum);
    }
  }
  const float sg = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(wg) + K_FIXED));
  const float su = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(wu) + K_FIXED));
  rg = warp_sum(sg_sum) * sg;
  ru = warp_sum(su_sum) * su;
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

template <int NTH_T, int K_FIXED, bool USE_DP4A, class RP, class EP>
__device__ __forceinline__ void gemv_pair(int r0, int r1, const float* xs, const uint4* xq4, const float* xsc,
                                          const RP& rp, const EP& ep) {
  constexpr int NWARP_T = NTH_T >> 5;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int GW = gridDim.x * NWARP_T;
  const int T = r1 - r0;
  for (int base = blockIdx.x * NWARP_T; base < T; base += GW) {
    const int row = r0 + base + warp;
    if (row < r1) {
      float g = 0.f, u = 0.f;
      if constexpr (USE_DP4A) {
        dot_gu_dp4a<K_FIXED>(reinterpret_cast<const wq*>(rp.w(row, 0)),
                             reinterpret_cast<const wq*>(rp.w(row, 1)),
                             xq4 + (rp.xo(row) >> 4), xsc + rp.so(row), lane, g, u);
      } else {
        dot_gu_burst<K_FIXED>(reinterpret_cast<const wq*>(rp.w(row, 0)),
                              reinterpret_cast<const wq*>(rp.w(row, 1)),
                              xs + rp.xo(row), lane, g, u);
      }
      if (lane == 0) { const float a[2] = {g, u}; ep(row, a); }
    }
  }
}

__device__ __forceinline__ int full_rows(int R, int GW) { return (R >= GW) ? (R / GW) * GW : 0; }

template <int NTH_T, int NR, int K_FIXED, bool WF32 = false, bool USE_DP4A = false, class RP, class EP>
__device__ __forceinline__ void gemv_range(int r0, int r1, int S, const float* xs, const uint4* xq4, const float* xsc,
                                           const RP& rp, const EP& ep, float* part) {
  constexpr int NWARP_T = NTH_T >> 5;
  if constexpr (NR == 2 && !WF32) {
    if (S == 1) { gemv_pair<NTH_T, K_FIXED, USE_DP4A>(r0, r1, xs, xq4, xsc, rp, ep); return; }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int GW = gridDim.x * NWARP_T;
  const int T = (r1 - r0) * S, kl = K_FIXED / S;
  for (int base = blockIdx.x * NWARP_T; base < T; base += GW) {
    const int task = base + warp;
    const bool ok = task < T;
    const int row = r0 + (ok ? task / S : 0), k0 = (task % S) * kl;
    float acc[NR];
    #pragma unroll
    for (int j = 0; j < NR; ++j) acc[j] = 0.f;
    if (ok) {
      #pragma unroll
      for (int j = 0; j < NR; ++j) {
        if constexpr (WF32) acc[j] = dot_f32(reinterpret_cast<const float*>(rp.w(row, j)), xs + rp.xo(row), k0, k0 + kl, lane);
        else if (S == 1) {
          if constexpr (USE_DP4A) acc[j] = dot_w8_dp4a<K_FIXED>(reinterpret_cast<const wq*>(rp.w(row, j)),
                                                                xq4 + (rp.xo(row) >> 4), xsc + rp.so(row), lane);
          else acc[j] = dot_w8_burst<K_FIXED>(reinterpret_cast<const wq*>(rp.w(row, j)), xs + rp.xo(row), lane);
        } else {
          if constexpr (USE_DP4A) acc[j] = dot_w8_dp4a_range<K_FIXED>(reinterpret_cast<const wq*>(rp.w(row, j)),
                                                                      xq4 + (rp.xo(row) >> 4), xsc + rp.so(row), k0, k0 + kl, lane);
          else acc[j] = dot_w8(reinterpret_cast<const wq*>(rp.w(row, j)), xs + rp.xo(row), k0, k0 + kl, lane, K_FIXED);
        }
      }
    }
    if (S > 1) {
      if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < NR; ++j) part[warp * NR + j] = acc[j];
      }
      __syncthreads();
      if (ok && (warp % S) == 0 && lane == 0) {
        float a[NR];
        #pragma unroll
        for (int j = 0; j < NR; ++j) {
          float s = 0.f;
          for (int q = 0; q < S; ++q) s += part[(warp + q) * NR + j];
          a[j] = s;
        }
        ep(row, a);
      }
      __syncthreads();
    } else if (ok && lane == 0) {
      ep(row, acc);
    }
  }
}

template <int NTH_T, int NR, int K_FIXED, bool WF32 = false, bool USE_DP4A = false, class RP, class EP>
__device__ __forceinline__ void gemv(int R, const float* xs, const uint4* xq4, const float* xsc,
                                     const RP& rp, const EP& ep, float* part) {
  constexpr int NWARP_T = NTH_T >> 5;
  const int GW = gridDim.x * NWARP_T;
  const int Rf = full_rows(R, GW);
  if (Rf > 0) gemv_range<NTH_T, NR, K_FIXED, WF32, USE_DP4A>(0, Rf, 1, xs, xq4, xsc, rp, ep, part);
  if (R > Rf) gemv_range<NTH_T, NR, K_FIXED, WF32, USE_DP4A>(Rf, R, pick_split<NWARP_T>(R - Rf, K_FIXED, GW), xs, xq4, xsc, rp, ep, part);
}

struct PlainRows { const void* base; int K; int esz;
  __device__ __forceinline__ const void* w(int row, int) const {
    if (esz == 4) return reinterpret_cast<const char*>(base) + (size_t)row * K * 4;
    return wrow(base, row, K); }
  __device__ __forceinline__ int xo(int) const { return 0; }
  __device__ __forceinline__ int so(int) const { return 0; } };
struct PairRows { const void* g; const void* u; int K;
  __device__ __forceinline__ const void* w(int row, int j) const { return wrow(j ? u : g, row, K); }
  __device__ __forceinline__ int xo(int) const { return 0; }
  __device__ __forceinline__ int so(int) const { return 0; } };
struct ExpertPairRows { const void* g; const void* u; const int* uid;
  __device__ __forceinline__ const void* w(int row, int j) const {
    return wrow(j ? u : g, (size_t)uid[row / FF] * FF + row % FF, LAT); }
  __device__ __forceinline__ int xo(int) const { return 0; }
  __device__ __forceinline__ int so(int) const { return 0; } };
struct ExpertDownRows { const void* d; const int* uid;
  __device__ __forceinline__ const void* w(int row, int) const {
    return wrow(d, (size_t)uid[row / LAT] * LAT + row % LAT, FF); }
  __device__ __forceinline__ int xo(int row) const { return (row / LAT) * FF; }
  __device__ __forceinline__ int so(int row) const { return (row / LAT) * 4; } };

struct StoreEpi { bf16* y;
  __device__ __forceinline__ void operator()(int row, const float* a) const { y[row] = f2b(a[0]); } };
struct F32Epi { float* y;
  __device__ __forceinline__ void operator()(int row, const float* a) const { y[row] = a[0]; } };
struct ResidEpi { bf16* x;
  __device__ __forceinline__ void operator()(int row, const float* a) const {
    x[row] = f2b(ldb(x + row) + rndb(a[0])); } };
struct MambaInEpi { bf16* z; bf16* cst; const bf16* cw; const bf16* cb; bf16* xbc; const float* dtbias; float* dtb;
  __device__ __forceinline__ void operator()(int row, const float* a) const {
    const float v = rndb(a[0]);
    if (row < DIN) { z[row] = f2b(v); return; }
    if (row < DIN + NCONV) {
      const int c = row - DIN;
      bf16* s = cst + (size_t)c * CW;
      const float s1 = b2f(s[1]), s2 = b2f(s[2]), s3 = b2f(s[3]);
      s[0] = f2b(s1); s[1] = f2b(s2); s[2] = f2b(s3); s[3] = f2b(v);
      const bf16* w = cw + (size_t)c * CW;
      float acc = b2f(cb[c]);
      acc = fmaf(b2f(w[0]), s1, acc); acc = fmaf(b2f(w[1]), s2, acc);
      acc = fmaf(b2f(w[2]), s3, acc); acc = fmaf(b2f(w[3]), v, acc);
      xbc[c] = f2b(acc / (1.f + __expf(-acc)));
      return;
    }
    const int h = row - DIN - NCONV;
    const float t = v + dtbias[h];
    dtb[h] = (t <= 20.f) ? log1pf(expf(t)) : t;
  } };
struct SwiGLUEpi { bf16* y;
  __device__ __forceinline__ void operator()(int row, const float* a) const {
    y[row] = f2b(silu(rndb(a[0])) * rndb(a[1])); } };
struct ExpertActEpi { bf16* y; const float* wts;
  __device__ __forceinline__ void operator()(int row, const float* a) const {
    y[row] = f2b(silu(rndb(a[0])) * rndb(a[1]) * wts[row / FF]); } };
struct PartEpi { float* part;
  __device__ __forceinline__ void operator()(int row, const float* a) const { part[row] = rndb(a[0]); } };
struct MoEOutEpi { bf16* x; const bf16* sh;
  __device__ __forceinline__ void operator()(int row, const float* a) const {
    const float y = rndb(rndb(a[0]) + ldb(sh + row));
    x[row] = f2b(ldb(x + row) + y); } };
struct MqEpi { bf16* ql; bf16* qp;
  __device__ __forceinline__ void operator()(int row, const float* a) const {
    if (row < AH * KVR) ql[row] = f2b(a[0]); else qp[row - AH * KVR] = f2b(a[0]); } };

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
#define NF 32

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
  float* xs_g; int* moe_i; float* moe_w; int* ctrl; int* wq;
  long long* ts;
  int nforced;
  float eps; float gn_eps; float scale; float att_scale;
};

#define STAMP(slot) do { if constexpr (PROF) if (blockIdx.x == 0 && threadIdx.x == 0 && P.ts != nullptr) P.ts[slot] = gtime(); } while(0)


#ifndef MK_PDL
#define MK_PDL 0
#endif
// Programmatic Dependent Launch: let the next graph node launch during this grid's tail. Every kernel triggers its
// dependents first, optionally prefetches its own fixed weights into L2 (MK_PDL >= 2), then waits for the previous
// grid to finish before touching anything it produced. The wait is transitive, so all earlier kernels are complete too.
__device__ __forceinline__ void pdl_trigger() {
  if constexpr (MK_PDL > 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void pdl_wait() {
  if constexpr (MK_PDL > 0) asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_pf(const void* p, size_t nbytes) {
  if constexpr (MK_PDL >= 2) {
    const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 128;
    if (p != nullptr && i < nbytes) asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(p) + i));
  }
}
#define LPF(l, idx) reinterpret_cast<const void*>(P.L[(size_t)(l) * NF + (idx)])
template <bool PROF>
__global__ void k_step_init(KP P) {
  pdl_trigger();  pdl_wait();
  const int tid = threadIdx.x;
  const int gt = blockIdx.x * blockDim.x + tid, GT = gridDim.x * blockDim.x;
  const int step = P.ctrl[1];
  const int tk = (step < P.nforced) ? P.forced[step] : __ldcg(P.tok);
  for (int e = gt; e < HID; e += GT) P.x[e] = P.embed[(size_t)tk * HID + e];
  if (blockIdx.x == 0 && tid < 2 * NG) P.gss[tid] = 0.f;
  if (blockIdx.x == 0 && tid == 0) P.wq[0] = 0;
  STAMP(0);
}

// ------------------------------------------------------------------ Mamba
template <bool PROF>
__global__ void k_mamba_in(KP P, int l, int ts_slot) {
  pdl_trigger(); pdl_pf(LPF(l, F_M_IN), (size_t)NIN * (HID + 16)); pdl_wait();
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2];
  __shared__ float red[NWARP_G + 1];
  __shared__ float xsc[8];
  const long long* L = P.L + (size_t)l * NF;
  rmsN<HID, NTH_G, true>(P.x, LP(F_LN, const bf16*), sm, P.eps, red);
  uint4* xq4 = reinterpret_cast<uint4*>(sm + HID);
  if constexpr (DP4A_GEMV) quant_512_from_f<HID>(sm, xq4, xsc);
  gemv<NTH_G, 1, HID, false, (DP4A_GEMV != 0)>(
      NIN, sm, xq4, xsc, PlainRows{LP(F_M_IN, const void*), HID, 1},
      MambaInEpi{P.zbuf, LP(F_M_CST, bf16*), LP(F_M_CW, const bf16*),
                 LP(F_M_CB, const bf16*), P.xbc, LP(F_M_DTB, const float*), P.dtb},
      part);
  STAMP(ts_slot);
}

template <bool PROF>
__global__ void __launch_bounds__(NTH_BIG, 2) k_mamba_scan(KP P, int l, int mamc, int ts_slot) {
  pdl_trigger();  pdl_wait();
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gw = blockIdx.x * NWARP_BIG + warp, GW = gridDim.x * NWARP_BIG;
  const float* A = LP(F_M_A, const float*);
  const float* Dp = LP(F_M_D, const float*);
  bf16* sst = LP(F_M_SST, bf16*);
  __shared__ float bgs[NG];
  if (tid < NG) bgs[tid] = 0.f;
  if (blockIdx.x == 0 && tid < NG) P.gss[((mamc + 1) & 1) * NG + tid] = 0.f;
  __syncthreads();
  for (int hp = gw; hp < NH * HP; hp += GW) {
    const int h = hp / HP, p = hp % HP, g = h / (NH / NG);
    bf16* srow = sst + (size_t)hp * NS;
    const float xv = ldb_ca(P.xbc + h * HP + p);
    const float dt = __ldg(P.dtb + h);
    const float z = ldb(P.zbuf + hp);
    const float dA = expf(dt * A[h]);
    float y = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int n = lane * 4 + j;
      const float st = b2f(srow[n]);
      const float bv = ldb_ca(P.xbc + DIN + g * NS + n);
      const float cv = ldb_ca(P.xbc + DIN + NG * NS + g * NS + n);
      const float s = st * dA + (bv * dt) * xv;
      srow[n] = f2b(s);
      y = fmaf(s, cv, y);
    }
    y = warp_sum(y);
    if (lane == 0) {
      const bf16 yb = f2b(y + xv * Dp[h]);
      P.ybuf[hp] = yb;
      const float v = b2f(yb) * (z / (1.f + expf(-z)));
      P.vbuf[hp] = v;
      atomicAdd(&bgs[hp / GS], v * v);
    }
    __syncwarp();
  }
  __syncthreads();
  if (tid < NG && bgs[tid] != 0.f) atomicAdd(P.gss + (mamc & 1) * NG + tid, bgs[tid]);
  STAMP(ts_slot);
}

template <bool PROF>
__global__ void k_mamba_out(KP P, int l, int mamc, int ts_slot) {
  pdl_trigger(); pdl_pf(LPF(l, F_M_OUT), (size_t)HID * (DIN + 16)); pdl_wait();
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2];
  __shared__ float r_grp[NG];
  __shared__ float xsc[8];
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x;
  if (tid < NG) {
    const float* gs = P.gss + (mamc & 1) * NG;
    r_grp[tid] = rsqrtf(__ldg(gs + tid) / (float)GS + P.gn_eps);
  }
  __syncthreads();
  const uint2* gn2 = reinterpret_cast<const uint2*>(LP(F_M_GN, const bf16*));
  const float4* vf4 = reinterpret_cast<const float4*>(P.vbuf);
  float4* ds4 = reinterpret_cast<float4*>(sm);
  for (int c4 = tid; c4 < DIN / 4; c4 += NTH_G) {
    const float r = r_grp[c4 >> 7];
    const float4 vf = __ldcg(vf4 + c4);
    const uint2 gu = __ldg(gn2 + c4);
    const float2 g0 = u2f2(gu.x), g1 = u2f2(gu.y);
    ds4[c4] = make_float4(rndb(vf.x * r * g0.x), rndb(vf.y * r * g0.y),
                          rndb(vf.z * r * g1.x), rndb(vf.w * r * g1.y));
  }
  __syncthreads();
  uint4* xq4 = reinterpret_cast<uint4*>(sm + DIN);
  if constexpr (DP4A_GEMV) quant_512_from_f<DIN>(sm, xq4, xsc);
  gemv<NTH_G, 1, DIN, false, (DP4A_GEMV != 0)>(
      HID, sm, xq4, xsc, PlainRows{LP(F_M_OUT, const void*), DIN, 1}, ResidEpi{P.x}, part);
  STAMP(ts_slot);
}

// ------------------------------------------------------------------ MoE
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

template <bool PROF>
__global__ void k_moe_s1(KP P, int l, int ts_slot) {
  pdl_trigger(); pdl_pf(LPF(l, F_E_SG), (size_t)SFF * (HID + 16)); pdl_wait();
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2];
  __shared__ float red[NWARP_G + 1];
  __shared__ float xsc[8];
  const long long* L = P.L + (size_t)l * NF;
  rmsN<HID, NTH_G, true>(P.x, LP(F_LN, const bf16*), sm, P.eps, red);
  uint4* xq4 = reinterpret_cast<uint4*>(sm + HID);
  if constexpr (DP4A_GEMV) quant_512_from_f<HID>(sm, xq4, xsc);
  gemv<NTH_G, 2, HID, false, (DP4A_GEMV != 0)>(
      SFF, sm, xq4, xsc, PairRows{LP(F_E_SG, const void*), LP(F_E_SU, const void*), HID},
      SwiGLUEpi{P.act_sh}, part);
  gemv<NTH_G, 1, HID, true, false>(NE, sm, nullptr, nullptr, PlainRows{LP(F_E_RT, const void*), HID, 4}, F32Epi{P.logits}, part);
  gemv<NTH_G, 1, HID, false, (DP4A_GEMV != 0)>(
      LAT, sm, xq4, xsc, PlainRows{LP(F_E_L1, const void*), HID, 1}, StoreEpi{P.lat_raw}, part);
  STAMP(ts_slot);
}

template <bool PROF>
__global__ void k_moe_prep(KP P, int l, int ts_slot) {
  pdl_trigger();  pdl_wait();
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (warp == 0) {
    const uint4* s4 = reinterpret_cast<const uint4*>(P.lat_raw);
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
    float* dst = P.xs_g;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
      const int c = lane + 32 * j;
      if (c < C) {
        float f[8], g[8]; unpack8(u[j], f); unpack8(wv[j], g);
        *reinterpret_cast<float4*>(dst + c * 8) = make_float4(rndb(f[0]*r*g[0]), rndb(f[1]*r*g[1]), rndb(f[2]*r*g[2]), rndb(f[3]*r*g[3]));
        *reinterpret_cast<float4*>(dst + c * 8 + 4) = make_float4(rndb(f[4]*r*g[4]), rndb(f[5]*r*g[5]), rndb(f[6]*r*g[6]), rndb(f[7]*r*g[7]));
      }
    }
  } else if (warp == 1) {
    moe_route(P, L, lane, P.logits, P.moe_i, P.moe_w);
  }
  STAMP(ts_slot);
}

template <bool PROF>
__global__ void k_moe_shd(KP P, int l, int ts_slot) {
  pdl_trigger();  pdl_wait();
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2];
  __shared__ float xsc[8];
  const long long* L = P.L + (size_t)l * NF;
  if constexpr (DP4A_GEMV) {
    uint4* xq4 = reinterpret_cast<uint4*>(sm);
    stageN_q512<SFF>(P.act_sh, xq4, xsc);
    gemv<NTH_G, 1, SFF, false, true>(HID, nullptr, xq4, xsc, PlainRows{LP(F_E_SD, const void*), SFF, 1}, StoreEpi{P.sh_out}, part);
  } else {
    stageN<SFF, NTH_G>(P.act_sh, sm);
    __syncthreads();
    gemv<NTH_G, 1, SFF, false, false>(HID, sm, nullptr, nullptr, PlainRows{LP(F_E_SD, const void*), SFF, 1}, StoreEpi{P.sh_out}, part);
  }
  STAMP(ts_slot);
}

template <bool PROF>
__global__ void k_moe_expgu(KP P, int l, int ts_slot) {
  pdl_trigger();  pdl_wait();
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2];
  __shared__ int uid[TOPK];
  __shared__ float wts[TOPK];
  __shared__ float xsc[8];
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x;
  if (tid < TOPK) { uid[tid] = P.moe_i[tid]; wts[tid] = P.moe_w[tid]; }
  stageF<LAT, NTH_G>(P.xs_g, sm);
  __syncthreads();
  uint4* xq4 = reinterpret_cast<uint4*>(sm + LAT);
  if constexpr (DP4A_GEMV) quant_512_from_f<LAT>(sm, xq4, xsc);
  gemv<NTH_G, 2, LAT, false, (DP4A_GEMV != 0)>(
      TOPK * FF, sm, xq4, xsc,
      ExpertPairRows{LP(F_E_EG, const void*), LP(F_E_EU, const void*), uid},
      ExpertActEpi{P.act_e, wts}, part);
  STAMP(ts_slot);
}

template <bool PROF>
__global__ void k_moe_expd(KP P, int l, int ts_slot) {
  pdl_trigger();  pdl_wait();
  extern __shared__ __align__(16) float sm[];
  constexpr int NTH_E = DP4A_GEMV ? NTH_G : NTH_BIG;
  constexpr int NW_E = NTH_E >> 5;
  __shared__ float part[NW_E * 2];
  __shared__ int uid[TOPK];
  __shared__ float xsc[TOPK * 4];
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x;
  if (tid < TOPK) uid[tid] = P.moe_i[tid];
  if constexpr (DP4A_GEMV) {
    uint4* xq4 = reinterpret_cast<uint4*>(sm);
    for (int k = 0; k < TOPK; ++k) stageN_q512<FF>(P.act_e + k * FF, xq4 + k * (FF >> 4), xsc + k * 4);
    gemv<NTH_G, 1, FF, false, true>(TOPK * LAT, nullptr, xq4, xsc, ExpertDownRows{LP(F_E_ED, const void*), uid}, PartEpi{P.part_e}, part);
  } else {
    stageN<TOPK * FF, NTH_BIG>(P.act_e, sm);
    __syncthreads();
    gemv<NTH_BIG, 1, FF, false, false>(TOPK * LAT, sm, nullptr, nullptr, ExpertDownRows{LP(F_E_ED, const void*), uid}, PartEpi{P.part_e}, part);
  }
  STAMP(ts_slot);
}

template <bool PROF>
__global__ void k_moe_l2(KP P, int l, int ts_slot) {
  pdl_trigger(); pdl_pf(LPF(l, F_E_SD), (size_t)HID * (SFF + 16)); pdl_wait();
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2];
  __shared__ float red[NWARP_G + 1];
  __shared__ float xsc_l2[8];
  __shared__ float xsc_sh[8];
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x;
  const uint2* n2 = reinterpret_cast<const uint2*>(LP(F_E_N2, const bf16*));
  const float4* pe4 = reinterpret_cast<const float4*>(P.part_e);
  float4* sm4 = reinterpret_cast<float4*>(sm);
  constexpr int C4 = LAT / 4;
  float ss = 0.f;
  for (int c4 = tid; c4 < C4; c4 += NTH_G) {
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const float4 p = __ldg(pe4 + k * C4 + c4);
      s.x += p.x; s.y += p.y; s.z += p.z; s.w += p.w;
    }
    const float4 vv = make_float4(rndb(s.x), rndb(s.y), rndb(s.z), rndb(s.w));
    sm4[c4] = vv;
    ss += vv.x*vv.x + vv.y*vv.y + vv.z*vv.z + vv.w*vv.w;
  }
  ss = block_sum<NWARP_G>(ss, red);
  const float rr = rsqrtf(ss / (float)LAT + P.eps);
  for (int c4 = tid; c4 < C4; c4 += NTH_G) {
    const float4 vv = sm4[c4];
    const uint2 nu = __ldg(n2 + c4);
    const float2 g0 = u2f2(nu.x), g1 = u2f2(nu.y);
    sm4[c4] = make_float4(rndb(vv.x * rr * g0.x), rndb(vv.y * rr * g0.y),
                          rndb(vv.z * rr * g1.x), rndb(vv.w * rr * g1.y));
  }
  __syncthreads();
  uint4* xq_l2 = reinterpret_cast<uint4*>(sm + LAT + (FUSE_SHDL2 ? SFF : 0));
  if constexpr (DP4A_GEMV) quant_512_from_f<LAT>(sm, xq_l2, xsc_l2);

  if constexpr (FUSE_SHDL2) {
    float* sm_sh = sm + LAT;
    uint4* xq_sh = reinterpret_cast<uint4*>(sm + LAT + SFF + (LAT >> 2));
    if constexpr (DP4A_GEMV) {
      stageN_q512<SFF>(P.act_sh, xq_sh, xsc_sh);
    } else {
      stageN<SFF, NTH_G>(P.act_sh, sm_sh);
      __syncthreads();
    }
    const int lane = tid & 31, warp = tid >> 5, GW = gridDim.x * NWARP_G;
    const void* e_sd = LP(F_E_SD, const void*);
    const void* e_l2 = LP(F_E_L2, const void*);
    for (int base = blockIdx.x * NWARP_G; base < HID; base += GW) {
      const int row = base + warp;
      if (row < HID) {
        float d_sh, d_l2;
        if constexpr (DP4A_GEMV) {
          d_sh = dot_w8_dp4a<SFF>(wrow(e_sd, row, SFF), xq_sh, xsc_sh, lane);
          d_l2 = dot_w8_dp4a<LAT>(wrow(e_l2, row, LAT), xq_l2, xsc_l2, lane);
        } else {
          d_sh = dot_w8_burst<SFF>(wrow(e_sd, row, SFF), sm_sh, lane);
          d_l2 = dot_w8_burst<LAT>(wrow(e_l2, row, LAT), sm, lane);
        }
        if (lane == 0) {
          const float y = rndb(rndb(d_l2) + rndb(d_sh));
          P.x[row] = f2b(ldb(P.x + row) + y);
        }
      }
    }
  } else {
    gemv<NTH_G, 1, LAT, false, (DP4A_GEMV != 0)>(
        HID, sm, xq_l2, xsc_l2, PlainRows{LP(F_E_L2, const void*), LAT, 1}, MoEOutEpi{P.x, P.sh_out}, part);
  }
  STAMP(ts_slot);
}

// ------------------------------------------------------------------ MLA
template <bool PROF>
__global__ void k_mla_1(KP P, int l, int ts_slot) {
  pdl_trigger(); pdl_pf(LPF(l, F_A_QKVA), (size_t)(QLR + KVR + ROPE) * (HID + 16)); pdl_wait();
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2];
  __shared__ float red[NWARP_G + 1];
  __shared__ float xsc[8];
  const long long* L = P.L + (size_t)l * NF;
  constexpr int QA = QLR + KVR + ROPE;
  rmsN<HID, NTH_G, true>(P.x, LP(F_LN, const bf16*), sm, P.eps, red);
  uint4* xq4 = reinterpret_cast<uint4*>(sm + HID);
  if constexpr (DP4A_GEMV) quant_512_from_f<HID>(sm, xq4, xsc);
  gemv<NTH_G, 1, HID, false, (DP4A_GEMV != 0)>(QA, sm, xq4, xsc, PlainRows{LP(F_A_QKVA, const void*), HID, 1}, StoreEpi{P.qkva}, part);
  STAMP(ts_slot);
}

template <bool PROF>
__global__ void k_mla_2(KP P, int l, int ts_slot) {
  pdl_trigger(); pdl_pf(LPF(l, F_A_MQ), (size_t)(AH * KVR + AH * ROPE) * (QLR + 16)); pdl_wait();
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2];
  __shared__ float red[NWARP_G + 1];
  __shared__ float cn[KVR];
  const long long* L = P.L + (size_t)l * NF;
  rmsN<QLR, NTH_G, true>(P.qkva, LP(F_A_QN, const bf16*), sm, 1e-6f, red);
  if (blockIdx.x == 0) {
    const int tid = threadIdx.x, pb = P.ctrl[0];
    bf16* ckv = LP(F_A_CKV, bf16*);
    bf16* kpe = LP(F_A_KPE, bf16*);
    rmsN<KVR, NTH_G, true>(P.qkva + QLR, LP(F_A_KVN, const bf16*), cn, 1e-6f, red);
    for (int c = tid; c < KVR; c += NTH_G) ckv[(size_t)pb * KVR + c] = f2b(cn[c]);
    if (tid < ROPE / 2) {
      const bf16* kr = P.qkva + QLR + KVR;
      const float x0 = ldb_ca(kr + 2 * tid), x1 = ldb_ca(kr + 2 * tid + 1);
      const float c = b2f(P.cosT[(size_t)pb * (ROPE / 2) + tid]), s = b2f(P.sinT[(size_t)pb * (ROPE / 2) + tid]);
      kpe[(size_t)pb * ROPE + 2 * tid] = f2b(x0 * c - x1 * s);
      kpe[(size_t)pb * ROPE + 2 * tid + 1] = f2b(x1 * c + x0 * s);
    }
  }
  gemv<NTH_G, 1, QLR>(AH * KVR + AH * ROPE, sm, nullptr, nullptr, PlainRows{LP(F_A_MQ, const void*), QLR, 1},
                      MqEpi{P.qlat, P.qpe}, part);
  STAMP(ts_slot);
}

template <bool PROF>
__global__ void __launch_bounds__(NTH_BIG, 1) k_mla_attn(KP P, int l, int ts_slot) {
  pdl_trigger();  pdl_wait();
  extern __shared__ __align__(16) float sm[];
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, pos = P.ctrl[0];
  const bf16* ckv = LP(F_A_CKV, const bf16*);
  const bf16* kpe = LP(F_A_KPE, const bf16*);
  const int Tm = pos + 1, nitem = (Tm + ACH - 1) / ACH, G = gridDim.x;
  int HPI = NWARP_BIG;
  while (HPI > AH) HPI >>= 1;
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
    __syncthreads();
    for (int i = tid; i < HPI * KVR / 8; i += NTH_BIG) {
      float f[8];
      unpack8(__ldcg(reinterpret_cast<const uint4*>(P.qlat + (size_t)h0 * KVR) + i), f);
      #pragma unroll
      for (int k = 0; k < 8; ++k) Ql[i * 8 + k] = f[k];
    }
    for (int e = tid; e < HPI * ROPE / 2; e += NTH_BIG) {
      const int h = e / (ROPE / 2), i = e % (ROPE / 2), hg = h0 + h;
      const float x0 = ldb(P.qpe + hg * ROPE + 2 * i), x1 = ldb(P.qpe + hg * ROPE + 2 * i + 1);
      const float c = b2f(P.cosT[(size_t)pos * (ROPE / 2) + i]), sn = b2f(P.sinT[(size_t)pos * (ROPE / 2) + i]);
      Qp[h * ROPE + 2 * i] = rndb(x0 * c - x1 * sn);
      Qp[h * ROPE + 2 * i + 1] = rndb(x1 * c + x0 * sn);
    }
    __syncthreads();
    if (warp < HPI) {
      const int hh = h0 + warp, t = lane, nb = min(ACH, pos + 1 - t0);
      if (nb > 0) {
        const unsigned* crow = reinterpret_cast<const unsigned*>(Cs + t * CST);
        const float* q = Ql + warp * KVR;
        const float* qr = Qp + warp * ROPE;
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
        if (lane == 0) { P.apm[slot] = m; P.apl[slot] = l_; }
        #pragma unroll
        for (int j = 0; j < KVR / 32; ++j) P.apo[slot * KVR + lane + 32 * j] = o[j];
      }
    }
  }
  STAMP(ts_slot);
}

template <bool PROF>
__global__ void __launch_bounds__(NTH_BIG, 1) k_mla_merge(KP P, int l, int ts_slot) {
  pdl_trigger();  pdl_wait();
  extern __shared__ __align__(16) float sm[];
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, pos = P.ctrl[0];
  const int G = gridDim.x;
  const int hh = blockIdx.x % AH, sub = blockIdx.x / AH, nsub = G / AH + (hh < G % AH ? 1 : 0);
  const int c = tid % KVR, half = tid / KVR;
  const bf16* kvb = LP(F_A_KVB, const bf16*);
  float* mm = sm;
  float* ol = sm + 3 * KVR;
  const int T = pos + 1, nitem = (T + ACH - 1) / ACH;
  float M = NEG_INF, Ls = 0.f, acc = 0.f;
  #pragma unroll 4
  for (int it = half; it < nitem; it += 2) {
    const size_t sl = (size_t)it * AH + hh;
    const float mi = __ldcg(P.apm + sl), li = __ldcg(P.apl + sl), oi = __ldcg(P.apo + sl * KVR + c);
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
    ol[c] = rndb((acc * a + A1 * bb) / (Ls * a + L1 * bb));
  }
  __syncthreads();
  for (int j = sub + warp * nsub; j < VD; j += NWARP_BIG * nsub) {
    const float d = dot_w8_burst<KVR>(wrow(kvb, (size_t)hh * (NOPE + VD) + NOPE + j, KVR), ol, lane);
    if (lane == 0) P.vout[hh * VD + j] = f2b(d);
  }
  STAMP(ts_slot);
}

template <bool PROF>
__global__ void k_mla_o(KP P, int l, int ts_slot) {
  pdl_trigger(); pdl_pf(LPF(l, F_A_O), (size_t)HID * (AH * VD + 16)); pdl_wait();
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2];
  __shared__ float xsc[8];
  const long long* L = P.L + (size_t)l * NF;
  if constexpr (DP4A_GEMV) {
    uint4* xq4 = reinterpret_cast<uint4*>(sm);
    stageN_q512<AH * VD>(P.vout, xq4, xsc);
    gemv<NTH_G, 1, AH * VD, false, true>(HID, nullptr, xq4, xsc, PlainRows{LP(F_A_O, const void*), AH * VD, 1}, ResidEpi{P.x}, part);
  } else {
    stageN<AH * VD, NTH_G>(P.vout, sm);
    __syncthreads();
    gemv<NTH_G, 1, AH * VD, false, false>(HID, sm, nullptr, nullptr, PlainRows{LP(F_A_O, const void*), AH * VD, 1}, ResidEpi{P.x}, part);
  }
  STAMP(ts_slot);
}

// ------------------------------------------------------------------ LM head (atomic in-kernel reduction)
template <bool PROF>
__global__ void k_lm_dots(KP P, int g_lm, int ts_slot) {
  pdl_trigger(); pdl_pf(P.lmhead, (size_t)VOCAB * (HID + 16)); pdl_wait();
  extern __shared__ __align__(16) float sm[];
  __shared__ float wv[NWARP_G];
  __shared__ int wi[NWARP_G];
  __shared__ float red[NWARP_G + 1];
  __shared__ float xsc[8];
  __shared__ bool is_last;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int GW = gridDim.x * NWARP_G;
  rmsN<HID, NTH_G, true>(P.x, P.fnorm, sm, P.eps, red);
  uint4* xq4 = reinterpret_cast<uint4*>(sm + HID);
  if constexpr (DP4A_LM) quant_512_from_f<HID>(sm, xq4, xsc);
  float bv = NEG_INF; int bi = 0x7fffffff;
  for (int base = blockIdx.x * NWARP_G; base < VOCAB; base += GW) {
    const int r = base + warp;
    if (r < VOCAB) {
      const float v = rndb(DP4A_LM ? dot_w8_dp4a<HID>(wrow(P.lmhead, r, HID), xq4, xsc, lane)
                                   : dot_w8_burst<HID>(wrow(P.lmhead, r, HID), sm, lane));
      if (v > bv || (v == bv && r < bi)) { bv = v; bi = r; }
    }
  }
  if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
  __syncthreads();
  if (warp == 0) {
    float bb = (lane < NWARP_G) ? wv[lane] : NEG_INF;
    int ii = (lane < NWARP_G) ? wi[lane] : 0x7fffffff;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bb, o);
      const int oi = __shfl_xor_sync(0xffffffffu, ii, o);
      if (ov > bb || (ov == bb && oi < ii)) { bb = ov; ii = oi; }
    }
    if (lane == 0) { P.bval[blockIdx.x] = bb; P.bidx[blockIdx.x] = ii; }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) is_last = (atomicAdd(P.wq, 1) == g_lm - 1);
  __syncthreads();
  if (is_last) {
    if (tid < 32) {
      float bb2 = NEG_INF; int ii2 = 0x7fffffff;
      for (int k = tid; k < g_lm; k += 32) {
        const float v = __ldcg(P.bval + k);
        const int id = __ldcg(P.bidx + k);
        if (v > bb2 || (v == bb2 && id < ii2)) { bb2 = v; ii2 = id; }
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bb2, o);
        const int oi = __shfl_xor_sync(0xffffffffu, ii2, o);
        if (ov > bb2 || (ov == bb2 && oi < ii2)) { bb2 = ov; ii2 = oi; }
      }
      if (tid == 0) {
        const int step = P.ctrl[1];
        P.tok[0] = ii2; P.out[step] = ii2;
        P.ctrl[0] += 1; P.ctrl[1] = step + 1;
        P.wq[0] = 0;
        if constexpr (PROF) if (P.ts != nullptr) P.ts[ts_slot] = gtime();
      }
    }
  }
}

constexpr int SM_HID = HID * 4 + (DP4A_GEMV ? HID + 64 : 0);
constexpr int SM_DIN = DIN * 4 + (DP4A_GEMV ? DIN + 64 : 0);
constexpr int SM_LAT = LAT * 4 + (DP4A_GEMV ? LAT + 64 : 0);
constexpr int SM_EXPD = DP4A_GEMV ? (TOPK * FF + 64) : (TOPK * FF * 4);
constexpr int SM_SHD = DP4A_GEMV ? (SFF + 64) : (SFF * 4);
constexpr int SM_L2 = FUSE_SHDL2
  ? (DP4A_GEMV ? (LAT * 4 + SFF * 4 + LAT + SFF + 128) : ((LAT + SFF) * 4))
  : SM_LAT;
constexpr int SM_LM = HID * 4 + (DP4A_LM ? HID + 64 : 0);
constexpr int G_EXP_D = DP4A_GEMV ? 528 : 132;
constexpr int NTH_EXP_D = DP4A_GEMV ? NTH_G : NTH_BIG;

template <bool PROF>
void set_smem_attrs() {
  cudaFuncSetAttribute(k_mamba_in<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_HID);
  cudaFuncSetAttribute(k_mamba_out<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_DIN);
  cudaFuncSetAttribute(k_moe_s1<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_HID);
  cudaFuncSetAttribute(k_moe_shd<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_SHD);
  cudaFuncSetAttribute(k_moe_expgu<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_LAT);
  cudaFuncSetAttribute(k_moe_expd<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_EXPD);
  cudaFuncSetAttribute(k_moe_l2<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_L2);
  cudaFuncSetAttribute(k_mla_1<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_HID);
  cudaFuncSetAttribute(k_mla_2<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, QLR * 4);
  cudaFuncSetAttribute(k_mla_attn<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMF_ATT * 4);
  cudaFuncSetAttribute(k_mla_merge<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * KVR * 4);
  cudaFuncSetAttribute(k_mla_o<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, AH * VD * 4);
  cudaFuncSetAttribute(k_lm_dots<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_LM);
}

template <typename... KArgs, typename... Args>
static void lk(void (*k)(KArgs...), int g, int b, size_t smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(g); cfg.blockDim = dim3(b); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = (MK_PDL > 0) ? 1 : 0;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, k, static_cast<KArgs>(args)...);
}

template <bool PROF>
cudaGraphExec_t build_graph(const KP& P, const std::vector<int>& ltypes) {
  set_smem_attrs<PROF>();
  cudaStream_t st, st2 = nullptr;
  cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
  cudaEvent_t ev1 = nullptr, ev2 = nullptr;
  if constexpr (!PROF && !FUSE_SHDL2) {
    cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking);
    cudaEventCreateWithFlags(&ev1, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&ev2, cudaEventDisableTiming);
  }
  cudaGraph_t gr;
  cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
  k_step_init<PROF><<<2, NTH_G, 0, st>>>(P);
  int mamc = 0, slot = 1;
  for (int l = 0; l < NLAYER; ++l) {
    int ty = ltypes[l];
    if (ty == 0) {
      lk(k_mamba_in<PROF>, DP4A_GEMV ? 396 : 264, NTH_G, SM_HID, st, P, l, slot++);
      lk(k_mamba_scan<PROF>, 256, NTH_BIG, 0, st, P, l, mamc, slot++);
      lk(k_mamba_out<PROF>, 396, NTH_G, SM_DIN, st, P, l, mamc, slot++);
      mamc++;
    } else if (ty == 1) {
      lk(k_moe_s1<PROF>, DP4A_GEMV ? 396 : 264, NTH_G, SM_HID, st, P, l, slot++);
      if constexpr (FUSE_SHDL2) {
        lk(k_moe_prep<PROF>, 1, NTH_G, 0, st, P, l, slot++);
        slot++; // shd slot unused cleanly
      } else if constexpr (!PROF) {
        cudaEventRecord(ev1, st);
        cudaStreamWaitEvent(st2, ev1, 0);
        lk(k_moe_prep<PROF>, 1, NTH_G, 0, st2, P, l, slot++);
        lk(k_moe_shd<PROF>, 396, NTH_G, SM_SHD, st, P, l, slot++);
        cudaEventRecord(ev2, st2);
        cudaStreamWaitEvent(st, ev2, 0);
      } else {
        lk(k_moe_prep<PROF>, 1, NTH_G, 0, st, P, l, slot++);
        lk(k_moe_shd<PROF>, 396, NTH_G, SM_SHD, st, P, l, slot++);
      }
      lk(k_moe_expgu<PROF>, 528, NTH_G, SM_LAT, st, P, l, slot++);
      lk(k_moe_expd<PROF>, G_EXP_D, NTH_EXP_D, SM_EXPD, st, P, l, slot++);
      lk(k_moe_l2<PROF>, FUSE_SHDL2 ? 396 : 528, NTH_G, SM_L2, st, P, l, slot++);
    } else {
      lk(k_mla_1<PROF>, 264, NTH_G, SM_HID, st, P, l, slot++);
      lk(k_mla_2<PROF>, 528, NTH_G, QLR * 4, st, P, l, slot++);
      lk(k_mla_attn<PROF>, 132, NTH_BIG, SMF_ATT * 4, st, P, l, slot++);
      lk(k_mla_merge<PROF>, 132, NTH_BIG, 4 * KVR * 4, st, P, l, slot++);
      lk(k_mla_o<PROF>, 396, NTH_G, AH * VD * 4, st, P, l, slot++);
    }
  }
  lk(k_lm_dots<PROF>, 528, NTH_G, SM_LM, st, P, 528, slot++);
  cudaStreamEndCapture(st, &gr);
  cudaGraphExec_t exec;
  cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0);
  cudaGraphDestroy(gr);
  if constexpr (!PROF && !FUSE_SHDL2) {
    cudaEventDestroy(ev1); cudaEventDestroy(ev2); cudaStreamDestroy(st2);
  }
  cudaStreamDestroy(st);
  return exec;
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
  p.forced = (const int*)pt[i++]; p.out = (int*)pt[i++]; p.tok = (int*)pt[i++];
  p.xs_g = (float*)pt[i++]; p.moe_i = (int*)pt[i++]; p.moe_w = (float*)pt[i++];
  p.ctrl = (int*)pt[i++]; p.wq = (int*)pt[i++]; p.ts = (long long*)pt[i++];
  p.nforced = (int)iv[0];
  p.eps = (float)fv[0]; p.gn_eps = (float)fv[1]; p.scale = (float)fv[2]; p.att_scale = (float)fv[3];
  return p;
}

float bench_steps(std::vector<int64_t> pt, std::vector<int64_t> iv, std::vector<double> fv,
                  std::vector<int64_t> lt64, int64_t nsteps, int64_t pos0, int64_t prof) {
  KP p = make_kp(pt, iv, fv);
  std::vector<int> lt(lt64.begin(), lt64.end());
  int cinit[4] = {(int)pos0, 0, 0, 0};
  cudaMemcpy(p.ctrl, cinit, sizeof(cinit), cudaMemcpyHostToDevice);
  cudaMemset(p.wq, 0, 16);
  if (prof) {
    cudaGraphExec_t ex = build_graph<true>(p, lt);
    cudaGraphLaunch(ex, 0);
    cudaDeviceSynchronize();
    cudaGraphExecDestroy(ex);
    return 0.f;
  }
  cudaGraphExec_t ex = build_graph<false>(p, lt);
  cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
  cudaDeviceSynchronize();
  cudaEventRecord(ev0, 0);
  for (int s = 0; s < (int)nsteps; ++s) cudaGraphLaunch(ex, 0);
  cudaEventRecord(ev1, 0);
  cudaEventSynchronize(ev1);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, ev0, ev1);
  cudaEventDestroy(ev0); cudaEventDestroy(ev1);
  cudaGraphExecDestroy(ex);
  return ms;
}

std::vector<int64_t> kattrs() {
  set_smem_attrs<false>();
  std::vector<int64_t> out;
  auto rec = [&](const void* fn, int nth, int sm) {
    cudaFuncAttributes a; cudaFuncGetAttributes(&a, fn);
    int occ = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, nth, sm);
    out.push_back((int64_t)a.numRegs); out.push_back((int64_t)a.localSizeBytes); out.push_back((int64_t)occ);
  };
  rec((const void*)k_mamba_in<false>, NTH_G, SM_HID);
  rec((const void*)k_mamba_scan<false>, NTH_BIG, 0);
  rec((const void*)k_mamba_out<false>, NTH_G, SM_DIN);
  rec((const void*)k_moe_s1<false>, NTH_G, SM_HID);
  rec((const void*)k_moe_prep<false>, NTH_G, 0);
  rec((const void*)k_moe_shd<false>, NTH_G, SM_SHD);
  rec((const void*)k_moe_expgu<false>, NTH_G, SM_LAT);
  rec((const void*)k_moe_expd<false>, NTH_EXP_D, SM_EXPD);
  rec((const void*)k_moe_l2<false>, NTH_G, SM_L2);
  rec((const void*)k_mla_1<false>, NTH_G, SM_HID);
  rec((const void*)k_mla_2<false>, NTH_G, QLR * 4);
  rec((const void*)k_mla_attn<false>, NTH_BIG, SMF_ATT * 4);
  rec((const void*)k_mla_merge<false>, NTH_BIG, 4 * KVR * 4);
  rec((const void*)k_mla_o<false>, NTH_G, AH * VD * 4);
  rec((const void*)k_lm_dots<false>, NTH_G, SM_LM);
  return out;
}
"""

CPP_SRC = r"""
#include <vector>
#include <cstdint>
float bench_steps(std::vector<int64_t> pt, std::vector<int64_t> iv, std::vector<double> fv,
                  std::vector<int64_t> lt64, int64_t nsteps, int64_t pos0, int64_t prof);
std::vector<int64_t> kattrs();
"""

F_IDX = dict(TYPE=0, LN=1, M_IN=2, M_CW=3, M_CB=4, M_A=5, M_D=6, M_DTB=7, M_GN=8, M_OUT=9, M_CST=10, M_SST=11,
             E_RT=12, E_BIAS=13, E_L1=14, E_N1=15, E_N2=16, E_L2=17, E_SG=18, E_SU=19, E_SD=20, E_EG=21, E_EU=22,
             E_ED=23, A_QKVA=24, A_QN=25, A_KVN=26, A_KVB=27, A_O=28, A_CKV=29, A_KPE=30, A_MQ=31)
NF = 32


@app.function(image=IMG, gpu="H100", timeout=2400, volumes={"/vol": VOL})
def run_stage25(variants, gen_len=1024):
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
    NE, TOPK = cfg["n_routed_experts"], cfg["num_experts_per_tok"]
    AH, QLR, KVR = cfg["num_attention_heads"], cfg["q_lora_rank"], cfg["kv_lora_rank"]
    NOPE, ROPE, VD = cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"]
    VOCAB = cfg["vocab_size"]
    pat = cfg["hybrid_override_pattern"]
    NLAYER = len(pat)
    EPS = float(cfg["rms_norm_eps"])
    SCALE = float(cfg["routed_scaling_factor"])
    rs = cfg["rope_scaling"]

    def ymscale(scale, m): return 1.0 if scale <= 1 else 0.1 * m * math.log(scale) + 1.0
    ATT_SCALE = (NOPE + ROPE) ** -0.5
    if rs.get("mscale_all_dim"):
        m = ymscale(rs["factor"], float(rs["mscale_all_dim"]))
        ATT_SCALE *= m * m
    dim, base, fac, orig = ROPE, float(cfg["rope_theta"]), float(rs["factor"]), int(rs["original_max_position_embeddings"])
    hf_ms = ymscale(fac, rs.get("mscale", 1)) / ymscale(fac, rs.get("mscale_all_dim", 0))
    fe = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=dev) / dim))
    fi = 1.0 / (fac * base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=dev) / dim))
    def corr_dim(nr): return (dim * math.log(orig / (nr * 2 * math.pi))) / (2 * math.log(base))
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
    table = torch.zeros(NLAYER, NF, dtype=torch.int64)
    STATES, CACHES, LTYPES = [], [], []
    t0 = time.time()
    for l, ch in enumerate(pat):
        pre = f"model.decoder.layers.{l}."
        row = table[l]
        def put(key, t):
            keep.append(t)
            row[F_IDX[key]] = t.data_ptr()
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
            cst = torch.zeros(NCONV, 4, dtype=bf, device=dev)
            sst = torch.zeros(NH, HP, NS, dtype=bf, device=dev)
            STATES.extend([cst, sst])
            put("M_CST", cst); put("M_SST", sst)
        elif ch == "E":
            LTYPES.append(1); row[0] = 1
            m = pre + "mlp."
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
    LMHEAD = q8(get("output_layer.weight"))
    TD = table.to(dev).contiguous()
    opened.clear()
    torch.cuda.empty_cache()
    print(f"W8 weights loaded in {time.time() - t0:.1f}s | {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    FORCED = torch.zeros(MAXPOS, dtype=torch.int32, device=dev)
    def z(n, dt=bf): return torch.zeros(n, dtype=dt, device=dev)
    NIT = (MAXPOS + 31) // 32
    B = dict(
        x=z(HID), zbuf=z(DIN), xbc=z(NCONV), dtb=z(NH, torch.float32),
        ybuf=z(DIN), vbuf=z(DIN, torch.float32), gss=z(2 * NG, torch.float32),
        logits=z(NE, torch.float32), lat_raw=z(LAT), act_sh=z(SFF), sh_out=z(HID),
        act_e=z(TOPK * FF), part_e=z(TOPK * LAT, torch.float32),
        qkva=z(QLR + KVR + ROPE), qlat=z(AH * KVR), qpe=z(AH * ROPE),
        apm=z(NIT * AH, torch.float32), apl=z(NIT * AH, torch.float32),
        apo=z(NIT * AH * KVR, torch.float32), vout=z(AH * VD),
        bval=z(528, torch.float32), bidx=z(528, torch.int32),
        out=z(4096, torch.int32), tok=z(1, torch.int32),
        xs_g=z(4096, torch.float32), moe_i=z(64, torch.int32), moe_w=z(TOPK, torch.float32),
        ctrl=z(16, torch.int32), wq=z(64, torch.int32), ts=z(512, torch.int64),
    )
    PT = [t.data_ptr() for t in (TD, EMBED, FNORM, LMHEAD, COS, SIN)] + [
        B[k].data_ptr() for k in ("x zbuf xbc dtb ybuf vbuf gss logits lat_raw act_sh sh_out act_e part_e "
                                  "qkva qlat qpe apm apl apo vout bval bidx").split()
    ] + [FORCED.data_ptr(), B["out"].data_ptr(), B["tok"].data_ptr(),
         B["xs_g"].data_ptr(), B["moe_i"].data_ptr(), B["moe_w"].data_ptr(),
         B["ctrl"].data_ptr(), B["wq"].data_ptr(), B["ts"].data_ptr()]

    KNAMES = ["mamba_in", "mamba_scan", "mamba_out", "moe_s1", "moe_prep", "moe_shd", "moe_expgu",
              "moe_expd", "moe_l2", "mla_1", "mla_2", "mla_attn", "mla_merge", "mla_o", "lm_dots"]
    RESULTS = {}

    for vv in variants:
        name, FUSE_SHDL2, DP4A_GEMV, DP4A_LM, n_ag, n_sp = vv[:6]
        PDL = vv[6] if len(vv) > 6 else 0
        defs = dict(HID=HID, DIN=DIN, NH=NH, HP=HP, NS=NS, NG=NG, LAT=LAT, FF=FF, SFF=SFF, NE=NE, TOPK=TOPK, AH=AH,
                    QLR=QLR, KVR=KVR, NOPE=NOPE, ROPE=ROPE, VD=VD, VOCAB=VOCAB, NLAYER=NLAYER, MAXPOS=MAXPOS,
                    FUSE_SHDL2=FUSE_SHDL2, DP4A_GEMV=DP4A_GEMV, DP4A_LM=DP4A_LM, PDL=PDL)
        key = hashlib.sha1((CUDA_SRC + json.dumps(defs, sort_keys=True)).encode()).hexdigest()[:10]
        t_b = time.time()
        ext = cpp_extension.load_inline(name=f"eka_ns25_{key}", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                                        functions=["bench_steps", "kattrs"],
                                        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90,code=sm_90", "-lineinfo",
                                                           "-std=c++17"] + [f"-DMK_{k}={v}" for k, v in defs.items()],
                                        with_cuda=True)
        bt = time.time() - t_b
        at = ext.kattrs()
        max_spill = max(at[3*i+1] for i in range(len(KNAMES)))
        sp_info = ", ".join(f"{KNAMES[i]}({at[3*i]}r/{at[3*i+1]}B/{at[3*i+2]}cta)" for i in range(len(KNAMES)))

        def clear_s():
            for t in STATES + CACHES: t.zero_()

        def run_steps(seq_toks, n_steps, pos0, prof=0):
            if seq_toks:
                FORCED[:len(seq_toks)].copy_(torch.tensor(seq_toks, dtype=torch.int32))
            fv = [EPS, 1e-5, SCALE, ATT_SCALE]
            return ext.bench_steps(PT, [len(seq_toks)], fv, LTYPES, n_steps, pos0, prof)

        agree, ntot = 0, 0
        for r in ref["ref"][:n_ag]:
            p, g = r["prompt"], r["gen"]
            clear_s()
            seq = p + g[:-1]
            run_steps(seq, len(seq), 0, prof=0)
            pred = B["out"][len(p) - 1:len(p) - 1 + len(g)].cpu().tolist()
            agree += sum(int(x == y) for x, y in zip(pred, g))
            ntot += len(g)
        ag = agree / max(ntot, 1)

        r0 = ref["ref"][0]
        p0, g0 = r0["prompt"], r0["gen"]
        clear_s()
        run_steps(p0, len(p0), 0, prof=0)
        B["ts"].zero_()
        run_steps(g0[:1], 1, len(p0), prof=1)
        ts = B["ts"].cpu().tolist()
        st = dict(m_in=0., m_sc=0., m_out=0., e_s1=0., e_pr=0., e_sd=0., e_gu=0., e_d=0., e_l2=0.,
                  a_1=0., a_2=0., a_at=0., a_mg=0., a_o=0., lm_d=0.)
        sl = 1; prev = ts[0]
        for ty in LTYPES:
            if ty == 0:
                st["m_in"] += (ts[sl]-prev)/1e3; st["m_sc"] += (ts[sl+1]-ts[sl])/1e3; st["m_out"] += (ts[sl+2]-ts[sl+1])/1e3
                prev = ts[sl+2]; sl += 3
            elif ty == 1:
                st["e_s1"] += (ts[sl]-prev)/1e3; st["e_pr"] += (ts[sl+1]-ts[sl])/1e3
                if FUSE_SHDL2:
                    st["e_gu"] += (ts[sl+3]-ts[sl+1])/1e3
                else:
                    st["e_sd"] += (ts[sl+2]-ts[sl+1])/1e3; st["e_gu"] += (ts[sl+3]-ts[sl+2])/1e3
                st["e_d"] += (ts[sl+4]-ts[sl+3])/1e3; st["e_l2"] += (ts[sl+5]-ts[sl+4])/1e3
                prev = ts[sl+5]; sl += 6
            else:
                st["a_1"] += (ts[sl]-prev)/1e3; st["a_2"] += (ts[sl+1]-ts[sl])/1e3
                st["a_at"] += (ts[sl+2]-ts[sl+1])/1e3; st["a_mg"] += (ts[sl+3]-ts[sl+2])/1e3
                st["a_o"] += (ts[sl+4]-ts[sl+3])/1e3; prev = ts[sl+4]; sl += 5
        st["lm_d"] = (ts[sl]-prev)/1e3

        clear_s()
        run_steps(p0, len(p0), 0, prof=0)
        run_steps([], 8, len(p0), prof=0)
        tot_ms, tot_gen = 0.0, 0
        for r in ref["ref"][:n_sp]:
            clear_s()
            run_steps(r["prompt"], len(r["prompt"]), 0, prof=0)
            ms = run_steps([], gen_len, len(r["prompt"]), prof=0)
            tot_ms += ms
            tot_gen += gen_len
        ms_tok = tot_ms / tot_gen
        tok_s = 1000.0 * tot_gen / tot_ms
        nm_l, na_l = 23.0, 6.0
        print("=" * 88, flush=True)
        print(f"{name:18s} ({n_sp:2d}p) | {tok_s:6.1f} tok/s ({ms_tok:.3f} ms/tok) | max_spill {max_spill}B | agree {ag*100:.2f}% | built {bt:.0f}s", flush=True)
        print(f"  attrs : {sp_info}", flush=True)
        print(f"  Mamba : in {st['m_in']/nm_l:.1f} | scan {st['m_sc']/nm_l:.1f} | out {st['m_out']/nm_l:.1f} (sum {(st['m_in']+st['m_sc']+st['m_out'])/nm_l:.1f} us/L)", flush=True)
        print(f"  MoE   : s1 {st['e_s1']/nm_l:.1f} | prep {st['e_pr']/nm_l:.1f} | shd {st['e_sd']/nm_l:.1f} | expGU {st['e_gu']/nm_l:.1f} | expD {st['e_d']/nm_l:.1f} | L2 {st['e_l2']/nm_l:.1f} (sum {(st['e_s1']+st['e_pr']+st['e_sd']+st['e_gu']+st['e_d']+st['e_l2'])/nm_l:.1f} us/L)", flush=True)
        print(f"  MLA   : m1 {st['a_1']/na_l:.1f} | m2 {st['a_2']/na_l:.1f} | attn {st['a_at']/na_l:.1f} | mg {st['a_mg']/na_l:.1f} | o {st['a_o']/na_l:.1f} (sum {(st['a_1']+st['a_2']+st['a_at']+st['a_mg']+st['a_o'])/na_l:.1f} us/L)", flush=True)
        print(f"  LM    : dots+red {st['lm_d']:.1f} us", flush=True)

        RESULTS[name] = dict(tok_s=tok_s, ms_tok=ms_tok, max_spill=max_spill, agree=ag, stages=st, n_prompts=n_sp)
    with open(OUT_JSON, "w") as f: json.dump(RESULTS, f, indent=2)
    VOL.commit()
    return RESULTS


# Variants: (name, FUSE_SHDL2, DP4A_GEMV, DP4A_LM, n_agree, n_speed)
DEFAULT_VARS = [
    ("S25_PDL0",        1, 0, 0,  2,  8, 0),
    ("S25_PDL1",        1, 0, 0,  2,  8, 1),
    ("S25_PDL2",        1, 0, 0,  2,  8, 2),
    ("S25_PDL0_again",  1, 0, 0,  2,  8, 0),
]


@app.local_entrypoint()
def main():
    res = run_stage25.remote(DEFAULT_VARS)
    print("\nSTAGE 2.5 SUMMARY:")
    for k, v in res.items():
        print(f"  {k:18s} ({v['n_prompts']:2d}p): {v['tok_s']:6.1f} tok/s ({v['ms_tok']:.3f} ms/tok) | max_spill {v['max_spill']}B | agree {v['agree']*100:.2f}%")
