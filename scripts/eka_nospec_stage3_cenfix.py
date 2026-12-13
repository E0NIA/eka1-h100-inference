"""eka_nospec_stage3.py -- Batch-1 No-Spec CUDA Graph Stage 3 on EKA-1 (H100).

Built on S25_FuseShdL2 (402.5 tok/s pure W8 exact, 0B spills) and evaluates:
  1. S3_W8_Base         : exact W8 + FUSE_SHDL2 baseline
  2. S3a_Cen5           : W8 trunk + isolated K=4096 Centroid 5% lm_head
  3. S3a_Cen10          : W8 trunk + isolated K=4096 Centroid 10% lm_head
  4. S3b_W4E_G64_FullLM : isolated W4 (G=64) routed experts + exact W8 lm_head
  5. S3c_W4E_G32_Cen5   : isolated W4 (G=32) routed experts + K=4096 Centroid 5% lm_head
  6. S3c_W4E_G64_Cen5   : isolated W4 (G=64) routed experts + K=4096 Centroid 5% lm_head
"""
import modal, os

REPO_DIR = "/vol/repo"
REF_JSON = "/vol/out/eka_sb_refs16.json"
OUT_JSON = "/vol/out/eka_nospec_stage3_cenfix.json"
MAXPOS = 2112

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
IMG = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
       .pip_install("torch", index_url="https://download.pytorch.org/whl/cu129")
       .pip_install("ninja", "numpy", "safetensors")
       .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "9.0"}))
app = modal.App("eka1-nospec-stage3-cenfix")

CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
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
#define KCEN 4096

#define CEN_LM MK_CEN_LM
#define CEN_BIAS MK_CEN_BIAS
#define W4E MK_W4E
#define W4G MK_W4G
#define W4_GSH ((W4G == 64) ? 1 : 0)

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
__device__ __forceinline__ const char* wrow4(const void* base, size_t r, int K) {
  constexpr int sb = ((((LAT > FF ? LAT : FF) / 1) * 0)); // unused
  const int gbytes = (((K / W4G) * 2 + 15) / 16) * 16;
  return reinterpret_cast<const char*>(base) + r * ((size_t)(K >> 1) + gbytes);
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

__device__ __forceinline__ void fma32_1(const uint4& u, const float* x0, int off, int r, float& a0, float& a1) {
  uint4 v = u;
  if (r & 1) v = make_uint4(v.y, v.z, v.w, v.x);
  if (r & 2) v = make_uint4(v.z, v.w, v.x, v.y);
  const unsigned ws[4] = {v.x, v.y, v.z, v.w};
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int idx2 = ((r + q) & 3) * 2;
    const unsigned w = ws[q];
    {
      const unsigned lo = w & 0x0F0F0F0Fu;
      const float f0 = __uint_as_float(__byte_perm(lo, 0x4B000000u, 0x7540)) - 8388616.f;
      const float f1 = __uint_as_float(__byte_perm(lo, 0x4B000000u, 0x7541)) - 8388616.f;
      const float f2 = __uint_as_float(__byte_perm(lo, 0x4B000000u, 0x7542)) - 8388616.f;
      const float f3 = __uint_as_float(__byte_perm(lo, 0x4B000000u, 0x7543)) - 8388616.f;
      const float4 y0 = reinterpret_cast<const float4*>(x0 + off)[idx2];
      a0 = fmaf(f0, y0.x, a0); a1 = fmaf(f1, y0.y, a1);
      a0 = fmaf(f2, y0.z, a0); a1 = fmaf(f3, y0.w, a1);
    }
    {
      const unsigned hi = (w >> 4) & 0x0F0F0F0Fu;
      const float f0 = __uint_as_float(__byte_perm(hi, 0x4B000000u, 0x7540)) - 8388616.f;
      const float f1 = __uint_as_float(__byte_perm(hi, 0x4B000000u, 0x7541)) - 8388616.f;
      const float f2 = __uint_as_float(__byte_perm(hi, 0x4B000000u, 0x7542)) - 8388616.f;
      const float f3 = __uint_as_float(__byte_perm(hi, 0x4B000000u, 0x7543)) - 8388616.f;
      const float4 y0 = reinterpret_cast<const float4*>(x0 + off)[idx2 + 1];
      a0 = fmaf(f0, y0.x, a0); a1 = fmaf(f1, y0.y, a1);
      a0 = fmaf(f2, y0.z, a0); a1 = fmaf(f3, y0.w, a1);
    }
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
__device__ __forceinline__ float dot_w4_burst(const char* __restrict__ w, const float* x0, int lane) {
  constexpr int ce = K_FIXED >> 5;
  constexpr int MI = (ce + 31) / 32; // 2 for LAT=1344 and FF=1856
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  const __half* sc = reinterpret_cast<const __half*>(w + (K_FIXED >> 1));
  uint4 u[MI];
  #pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int c = lane + 32 * i;
    if (c < ce) u[i] = ldw(w4 + c);
  }
  const int r = lane & 3;
  float a0 = 0.f;
  #pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int c = lane + 32 * i;
    if (c < ce) {
      const float s = __half2float(__ldg(sc + (c >> W4_GSH)));
      float t0 = 0.f, t1 = 0.f;
      fma32_1(u[i], x0, c * 32, r, t0, t1);
      a0 = fmaf(t0 + t1, s, a0);
    }
  }
  return warp_sum(a0);
}

template <int K_FIXED>
__device__ __forceinline__ float dot_w4_range(const char* __restrict__ w, const float* x0, int k0, int k1, int lane) {
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  const __half* sc = reinterpret_cast<const __half*>(w + (K_FIXED >> 1));
  const int r = lane & 3;
  float a0 = 0.f;
  for (int c = (k0 >> 5) + lane; c < (k1 >> 5); c += 32) {
    const float s = __half2float(__ldg(sc + (c >> W4_GSH)));
    float t0 = 0.f, t1 = 0.f;
    fma32_1(ldw(w4 + c), x0, c * 32, r, t0, t1);
    a0 = fmaf(t0 + t1, s, a0);
  }
  return warp_sum(a0);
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
__device__ __forceinline__ void dot_gu_w4_burst(const char* __restrict__ wg, const char* __restrict__ wu, const float* x0,
                                                int lane, float& rg, float& ru) {
  constexpr int ce = K_FIXED >> 5;
  constexpr int MI = (ce + 31) / 32;
  const uint4* w4g = reinterpret_cast<const uint4*>(wg);
  const uint4* w4u = reinterpret_cast<const uint4*>(wu);
  const __half* scg = reinterpret_cast<const __half*>(wg + (K_FIXED >> 1));
  const __half* scu = reinterpret_cast<const __half*>(wu + (K_FIXED >> 1));
  uint4 ug[MI], uu[MI];
  #pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int c = lane + 32 * i;
    if (c < ce) { ug[i] = ldw(w4g + c); uu[i] = ldw(w4u + c); }
  }
  const int r = lane & 3;
  float ga = 0.f, ua = 0.f;
  #pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int c = lane + 32 * i;
    if (c < ce) {
      const float sg = __half2float(__ldg(scg + (c >> W4_GSH)));
      const float su = __half2float(__ldg(scu + (c >> W4_GSH)));
      float gt0 = 0.f, gt1 = 0.f, ut0 = 0.f, ut1 = 0.f;
      fma32_1(ug[i], x0, c * 32, r, gt0, gt1);
      fma32_1(uu[i], x0, c * 32, r, ut0, ut1);
      ga = fmaf(gt0 + gt1, sg, ga);
      ua = fmaf(ut0 + ut1, su, ua);
    }
  }
  rg = warp_sum(ga);
  ru = warp_sum(ua);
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
template <int NWARP_T, bool IS_W4 = false>
__device__ __forceinline__ int pick_split(int R, int K, int GW) {
  int best = 1;
  const int unit = IS_W4 ? 32 : 16;
  for (int s = 2; s <= NWARP_T; s <<= 1) {
    if (R * s > GW || K % (unit * s) != 0 || K / s < 256) break;
    best = s;
  }
  return best;
}

template <int NTH_T, int K_FIXED, bool USE_W4 = false, class RP, class EP>
__device__ __forceinline__ void gemv_pair(int r0, int r1, const float* xs, const RP& rp, const EP& ep) {
  constexpr int NWARP_T = NTH_T >> 5;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int GW = gridDim.x * NWARP_T;
  const int T = r1 - r0;
  for (int base = blockIdx.x * NWARP_T; base < T; base += GW) {
    const int row = r0 + base + warp;
    if (row < r1) {
      float g = 0.f, u = 0.f;
      if constexpr (USE_W4) {
        dot_gu_w4_burst<K_FIXED>(reinterpret_cast<const char*>(rp.w(row, 0)),
                                 reinterpret_cast<const char*>(rp.w(row, 1)), xs + rp.xo(row), lane, g, u);
      } else {
        dot_gu_burst<K_FIXED>(reinterpret_cast<const wq*>(rp.w(row, 0)),
                              reinterpret_cast<const wq*>(rp.w(row, 1)), xs + rp.xo(row), lane, g, u);
      }
      if (lane == 0) { const float a[2] = {g, u}; ep(row, a); }
    }
  }
}

__device__ __forceinline__ int full_rows(int R, int GW) { return (R >= GW) ? (R / GW) * GW : 0; }

template <int NTH_T, int NR, int K_FIXED, bool WF32 = false, bool USE_W4 = false, class RP, class EP>
__device__ __forceinline__ void gemv_range(int r0, int r1, int S, const float* xs, const RP& rp,
                                           const EP& ep, float* part) {
  constexpr int NWARP_T = NTH_T >> 5;
  if constexpr (NR == 2 && !WF32) {
    if (S == 1) { gemv_pair<NTH_T, K_FIXED, USE_W4>(r0, r1, xs, rp, ep); return; }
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
      const float* xb = xs + rp.xo(row);
      #pragma unroll
      for (int j = 0; j < NR; ++j) {
        if constexpr (WF32) acc[j] = dot_f32(reinterpret_cast<const float*>(rp.w(row, j)), xb, k0, k0 + kl, lane);
        else if constexpr (USE_W4) {
          if (S == 1) acc[j] = dot_w4_burst<K_FIXED>(reinterpret_cast<const char*>(rp.w(row, j)), xb, lane);
          else acc[j] = dot_w4_range<K_FIXED>(reinterpret_cast<const char*>(rp.w(row, j)), xb, k0, k0 + kl, lane);
        } else {
          if (S == 1) acc[j] = dot_w8_burst<K_FIXED>(reinterpret_cast<const wq*>(rp.w(row, j)), xb, lane);
          else acc[j] = dot_w8(reinterpret_cast<const wq*>(rp.w(row, j)), xb, k0, k0 + kl, lane, K_FIXED);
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

template <int NTH_T, int NR, int K_FIXED, bool WF32 = false, bool USE_W4 = false, class RP, class EP>
__device__ __forceinline__ void gemv(int R, const float* xs, const RP& rp, const EP& ep, float* part) {
  constexpr int NWARP_T = NTH_T >> 5;
  const int GW = gridDim.x * NWARP_T;
  const int Rf = full_rows(R, GW);
  if (Rf > 0) gemv_range<NTH_T, NR, K_FIXED, WF32, USE_W4>(0, Rf, 1, xs, rp, ep, part);
  if (R > Rf) gemv_range<NTH_T, NR, K_FIXED, WF32, USE_W4>(Rf, R, pick_split<NWARP_T, USE_W4>(R - Rf, K_FIXED, GW), xs, rp, ep, part);
}

struct PlainRows { const void* base; int K; int esz;
  __device__ __forceinline__ const void* w(int row, int) const {
    if (esz == 4) return reinterpret_cast<const char*>(base) + (size_t)row * K * 4;
    return wrow(base, row, K); }
  __device__ __forceinline__ int xo(int) const { return 0; } };
struct PairRows { const void* g; const void* u; int K;
  __device__ __forceinline__ const void* w(int row, int j) const { return wrow(j ? u : g, row, K); }
  __device__ __forceinline__ int xo(int) const { return 0; } };
struct ExpertPairRows { const void* g; const void* u; const int* uid;
  __device__ __forceinline__ const void* w(int row, int j) const {
    if constexpr (W4E) return wrow4(j ? u : g, (size_t)uid[row / FF] * FF + row % FF, LAT);
    else return wrow(j ? u : g, (size_t)uid[row / FF] * FF + row % FF, LAT); }
  __device__ __forceinline__ int xo(int) const { return 0; } };
struct ExpertDownRows { const void* d; const int* uid;
  __device__ __forceinline__ const void* w(int row, int) const {
    if constexpr (W4E) return wrow4(d, (size_t)uid[row / LAT] * LAT + row % LAT, FF);
    else return wrow(d, (size_t)uid[row / LAT] * LAT + row % LAT, FF); }
  __device__ __forceinline__ int xo(int row) const { return (row / LAT) * FF; } };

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
  float* logits; bf16* lat_raw; bf16* act_sh; bf16* act_e; float* part_e;
  bf16* qkva; bf16* qlat; bf16* qpe;
  float* apm; float* apl; float* apo; bf16* vout;
  float* bval; int* bidx;
  const int* forced; int* out; int* tok;
  float* xs_g; int* moe_i; float* moe_w; int* ctrl; int* wq;
  const void* cen_w; const float* cen_sz; const float* cen_b; const int* cen_off; const void* lm_sort; const int* lm_orig;
  float* cen_s; int* kept_start; int* kept_cum; int* kept_meta;
  long long* ts;
  int nforced;
  float eps; float gn_eps; float scale; float att_scale; float cen_bud;
};

#define STAMP(slot) do { if constexpr (PROF) if (blockIdx.x == 0 && threadIdx.x == 0 && P.ts != nullptr) P.ts[slot] = gtime(); } while(0)

template <bool PROF>
__global__ void k_step_init(KP P) {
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
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2];
  __shared__ float red[NWARP_G + 1];
  const long long* L = P.L + (size_t)l * NF;
  rmsN<HID, NTH_G, true>(P.x, LP(F_LN, const bf16*), sm, P.eps, red);
  gemv<NTH_G, 1, HID>(NIN, sm, PlainRows{LP(F_M_IN, const void*), HID, 1},
                      MambaInEpi{P.zbuf, LP(F_M_CST, bf16*), LP(F_M_CW, const bf16*),
                                 LP(F_M_CB, const bf16*), P.xbc, LP(F_M_DTB, const float*), P.dtb},
                      part);
  STAMP(ts_slot);
}

template <bool PROF>
__global__ void __launch_bounds__(NTH_BIG, 2) k_mamba_scan(KP P, int l, int mamc, int ts_slot) {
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
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2];
  __shared__ float r_grp[NG];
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
  gemv<NTH_G, 1, DIN>(HID, sm, PlainRows{LP(F_M_OUT, const void*), DIN, 1}, ResidEpi{P.x}, part);
  STAMP(ts_slot);
}

// ------------------------------------------------------------------ MoE (S25_FuseShdL2 + W4 experts option)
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
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2];
  __shared__ float red[NWARP_G + 1];
  const long long* L = P.L + (size_t)l * NF;
  rmsN<HID, NTH_G, true>(P.x, LP(F_LN, const bf16*), sm, P.eps, red);
  gemv<NTH_G, 2, HID>(SFF, sm, PairRows{LP(F_E_SG, const void*), LP(F_E_SU, const void*), HID},
                      SwiGLUEpi{P.act_sh}, part);
  gemv<NTH_G, 1, HID, true>(NE, sm, PlainRows{LP(F_E_RT, const void*), HID, 4}, F32Epi{P.logits}, part);
  gemv<NTH_G, 1, HID>(LAT, sm, PlainRows{LP(F_E_L1, const void*), HID, 1}, StoreEpi{P.lat_raw}, part);
  STAMP(ts_slot);
}

template <bool PROF>
__global__ void k_moe_prep(KP P, int l, int ts_slot) {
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
__global__ void k_moe_expgu(KP P, int l, int ts_slot) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2];
  __shared__ int uid[TOPK];
  __shared__ float wts[TOPK];
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x;
  if (tid < TOPK) { uid[tid] = P.moe_i[tid]; wts[tid] = P.moe_w[tid]; }
  stageF<LAT, NTH_G>(P.xs_g, sm);
  __syncthreads();
  gemv<NTH_G, 2, LAT, false, (W4E != 0)>(
      TOPK * FF, sm, ExpertPairRows{LP(F_E_EG, const void*), LP(F_E_EU, const void*), uid},
      ExpertActEpi{P.act_e, wts}, part);
  STAMP(ts_slot);
}

template <bool PROF>
__global__ void k_moe_expd(KP P, int l, int ts_slot) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_BIG * 2];
  __shared__ int uid[TOPK];
  const long long* L = P.L + (size_t)l * NF;
  const int tid = threadIdx.x;
  if (tid < TOPK) uid[tid] = P.moe_i[tid];
  stageN<TOPK * FF, NTH_BIG>(P.act_e, sm);
  __syncthreads();
  gemv<NTH_BIG, 1, FF, false, (W4E != 0)>(
      TOPK * LAT, sm, ExpertDownRows{LP(F_E_ED, const void*), uid}, PartEpi{P.part_e}, part);
  STAMP(ts_slot);
}

template <bool PROF>
__global__ void k_moe_shd_l2(KP P, int l, int ts_slot) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float red[NWARP_G + 1];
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
  float* sm_sh = sm + LAT;
  stageN<SFF, NTH_G>(P.act_sh, sm_sh);
  __syncthreads();
  const int lane = tid & 31, warp = tid >> 5, GW = gridDim.x * NWARP_G;
  const void* e_sd = LP(F_E_SD, const void*);
  const void* e_l2 = LP(F_E_L2, const void*);
  for (int base = blockIdx.x * NWARP_G; base < HID; base += GW) {
    const int row = base + warp;
    if (row < HID) {
      const float d_sh = dot_w8_burst<SFF>(wrow(e_sd, row, SFF), sm_sh, lane);
      const float d_l2 = dot_w8_burst<LAT>(wrow(e_l2, row, LAT), sm, lane);
      if (lane == 0) {
        const float y = rndb(rndb(d_l2) + rndb(d_sh));
        P.x[row] = f2b(ldb(P.x + row) + y);
      }
    }
  }
  STAMP(ts_slot);
}

// ------------------------------------------------------------------ MLA
template <bool PROF>
__global__ void k_mla_1(KP P, int l, int ts_slot) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2];
  __shared__ float red[NWARP_G + 1];
  const long long* L = P.L + (size_t)l * NF;
  constexpr int QA = QLR + KVR + ROPE;
  rmsN<HID, NTH_G, true>(P.x, LP(F_LN, const bf16*), sm, P.eps, red);
  gemv<NTH_G, 1, HID>(QA, sm, PlainRows{LP(F_A_QKVA, const void*), HID, 1}, StoreEpi{P.qkva}, part);
  STAMP(ts_slot);
}

template <bool PROF>
__global__ void k_mla_2(KP P, int l, int ts_slot) {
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
  gemv<NTH_G, 1, QLR>(AH * KVR + AH * ROPE, sm, PlainRows{LP(F_A_MQ, const void*), QLR, 1},
                      MqEpi{P.qlat, P.qpe}, part);
  STAMP(ts_slot);
}

template <bool PROF>
__global__ void __launch_bounds__(NTH_BIG, 1) k_mla_attn(KP P, int l, int ts_slot) {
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
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2];
  const long long* L = P.L + (size_t)l * NF;
  stageN<AH * VD, NTH_G>(P.vout, sm);
  __syncthreads();
  gemv<NTH_G, 1, AH * VD>(HID, sm, PlainRows{LP(F_A_O, const void*), AH * VD, 1}, ResidEpi{P.x}, part);
  STAMP(ts_slot);
}

// ------------------------------------------------------------------ Full W8 LM Head
template <bool PROF>
__global__ void k_lm_dots(KP P, int g_lm, int ts_slot) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float wv[NWARP_G];
  __shared__ int wi[NWARP_G];
  __shared__ float red[NWARP_G + 1];
  __shared__ bool is_last;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int GW = gridDim.x * NWARP_G;
  rmsN<HID, NTH_G, true>(P.x, P.fnorm, sm, P.eps, red);
  float bv = NEG_INF; int bi = 0x7fffffff;
  for (int base = blockIdx.x * NWARP_G; base < VOCAB; base += GW) {
    const int r = base + warp;
    if (r < VOCAB) {
      const float v = rndb(dot_w8_burst<HID>(wrow(P.lmhead, r, HID), sm, lane));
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

// ------------------------------------------------------------------ Stage 3a: K=4096 Centroid LM Head
__global__ void k_cen_dots(KP P) {
  extern __shared__ __align__(16) float sm[];
  __shared__ float part[NWARP_G * 2];
  __shared__ float red[NWARP_G + 1];
  rmsN<HID, NTH_G, true>(P.x, P.fnorm, sm, P.eps, red);
  if (blockIdx.x == 0) {
    const float4* s4 = reinterpret_cast<const float4*>(sm);
    float4* g4 = reinterpret_cast<float4*>(P.xs_g);
    for (int c = threadIdx.x; c < HID / 4; c += NTH_G) g4[c] = s4[c];
  }
  gemv<NTH_G, 1, HID>(KCEN, sm, PlainRows{P.cen_w, HID, 1}, F32Epi{P.cen_s}, part);
}

__global__ void k_cen_select(KP P) {
  extern __shared__ int cen_sm[];
  float* sc = reinterpret_cast<float*>(cen_sm);
  int* sz = reinterpret_cast<int*>(sc + KCEN);
  int* ksz_s = sz + KCEN;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float redf[16];
  __shared__ int redi[16];
  __shared__ int wcnt[16], woff[16];
  __shared__ int chunk_tot, s_nk;
  float lmax = NEG_INF, lmin = 1e30f;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int c = tid + j * NTH_BIG;
    const int szi = (int)P.cen_sz[c];
    sz[c] = szi;
    if (szi > 0) {
      float v = P.cen_s[c];
      if constexpr (CEN_BIAS) v += P.cen_b[c];
      sc[c] = v;
      lmax = fmaxf(lmax, v);
      lmin = fminf(lmin, v);
    } else {
      sc[c] = NEG_INF;
    }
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
  for (int it = 0; it < 16; ++it) {
    const float mid = 0.5f * (lo + hi);
    int csum = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c = tid + j * NTH_BIG;
      if (sz[c] > 0 && sc[c] >= mid) csum += sz[c];
    }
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
  if (tid == 0) s_nk = 0;
  __syncthreads();
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int c = tid + j * NTH_BIG;
    const int szi = sz[c];
    const bool keep = (szi > 0) && (sc[c] > lo);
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
      P.kept_start[dst] = P.cen_off[c];
      ksz_s[dst] = szi;
    }
    __syncthreads();
    if (tid == 0) s_nk += chunk_tot;
    __syncthreads();
  }
  int vals[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int local_sum = 0;
  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    const int idx = tid * 8 + q;
    if (idx < s_nk) { vals[q] = ksz_s[idx]; local_sum += vals[q]; }
  }
  int w_inc = local_sum;
  #pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int u = __shfl_up_sync(0xffffffffu, w_inc, d);
    if (lane >= d) w_inc += u;
  }
  if (lane == 31) wcnt[warp] = w_inc;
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
  int base_sum = woff[warp] + (w_inc - local_sum);
  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    const int idx = tid * 8 + q;
    if (idx < s_nk) { base_sum += vals[q]; P.kept_cum[idx] = base_sum; }
  }
  __syncthreads();
  if (tid == 0) {
    int nk = s_nk, rsum = chunk_tot;
    if (rsum < bud_rows) {
      for (int c = 0; c < KCEN && rsum < bud_rows; ++c) {
        if (sz[c] > 0 && sc[c] >= lo && sc[c] <= hi) {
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

template <bool PROF>
__global__ void k_cen_lm_dots(KP P, int g_lm, int ts_slot) {
  extern __shared__ __align__(16) float sm[];
  __shared__ int kstart[2048];
  __shared__ int kcum[2048];
  __shared__ float wv[NWARP_G];
  __shared__ int wi[NWARP_G];
  __shared__ bool is_last;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int GW = gridDim.x * NWARP_G;
  const int tot_rows = P.kept_meta[0], nk = P.kept_meta[1];
  const int n_sm = (nk < 2048) ? nk : 2048;
  stageF<HID, NTH_G>(P.xs_g, sm);
  for (int i = tid; i < n_sm; i += NTH_G) { kstart[i] = P.kept_start[i]; kcum[i] = P.kept_cum[i]; }
  __syncthreads();
  float bv = NEG_INF; int bi = 0x7fffffff;
  for (int base = blockIdx.x * NWARP_G; base < tot_rows; base += GW) {
    const int task = base + warp;
    if (task < tot_rows) {
      int l = 0, r = nk - 1;
      while (l < r) {
        const int m = (l + r) >> 1;
        const int cm = (m < 2048) ? kcum[m] : __ldg(P.kept_cum + m);
        if (cm <= task) l = m + 1; else r = m;
      }
      const int prev = (l > 0) ? ((l - 1 < 2048) ? kcum[l - 1] : __ldg(P.kept_cum + l - 1)) : 0;
      const int ks = (l < 2048) ? kstart[l] : __ldg(P.kept_start + l);
      const int rs = ks + (task - prev);
      const float v = rndb(dot_w8_burst<HID>(wrow(P.lm_sort, rs, HID), sm, lane));
      const int oid = __ldg(P.lm_orig + rs);
      if (v > bv || (v == bv && oid < bi)) { bv = v; bi = oid; }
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

template <bool PROF>
void set_smem_attrs() {
  cudaFuncSetAttribute(k_mamba_in<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, HID * 4);
  cudaFuncSetAttribute(k_mamba_out<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, DIN * 4);
  cudaFuncSetAttribute(k_moe_s1<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, HID * 4);
  cudaFuncSetAttribute(k_moe_expgu<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, LAT * 4);
  cudaFuncSetAttribute(k_moe_expd<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, TOPK * FF * 4);
  cudaFuncSetAttribute(k_moe_shd_l2<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, (LAT + SFF) * 4);
  cudaFuncSetAttribute(k_mla_1<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, HID * 4);
  cudaFuncSetAttribute(k_mla_2<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, QLR * 4);
  cudaFuncSetAttribute(k_mla_attn<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMF_ATT * 4);
  cudaFuncSetAttribute(k_mla_merge<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * KVR * 4);
  cudaFuncSetAttribute(k_mla_o<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, AH * VD * 4);
  cudaFuncSetAttribute(k_lm_dots<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, HID * 4);
  cudaFuncSetAttribute(k_cen_dots, cudaFuncAttributeMaxDynamicSharedMemorySize, HID * 4);
  cudaFuncSetAttribute(k_cen_select, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * KCEN * 4);
  cudaFuncSetAttribute(k_cen_lm_dots<PROF>, cudaFuncAttributeMaxDynamicSharedMemorySize, HID * 4);
}

template <bool PROF>
cudaGraphExec_t build_graph(const KP& P, const std::vector<int>& ltypes) {
  set_smem_attrs<PROF>();
  cudaStream_t st;
  cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
  cudaGraph_t gr;
  cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
  k_step_init<PROF><<<2, NTH_G, 0, st>>>(P);
  int mamc = 0, slot = 1;
  for (int l = 0; l < NLAYER; ++l) {
    int ty = ltypes[l];
    if (ty == 0) {
      k_mamba_in<PROF><<<264, NTH_G, HID * 4, st>>>(P, l, slot++);
      k_mamba_scan<PROF><<<256, NTH_BIG, 0, st>>>(P, l, mamc, slot++);
      k_mamba_out<PROF><<<396, NTH_G, DIN * 4, st>>>(P, l, mamc, slot++);
      mamc++;
    } else if (ty == 1) {
      k_moe_s1<PROF><<<264, NTH_G, HID * 4, st>>>(P, l, slot++);
      k_moe_prep<PROF><<<1, NTH_G, 0, st>>>(P, l, slot++);
      k_moe_expgu<PROF><<<528, NTH_G, LAT * 4, st>>>(P, l, slot++);
      k_moe_expd<PROF><<<132, NTH_BIG, TOPK * FF * 4, st>>>(P, l, slot++);
      k_moe_shd_l2<PROF><<<396, NTH_G, (LAT + SFF) * 4, st>>>(P, l, slot++);
    } else {
      k_mla_1<PROF><<<264, NTH_G, HID * 4, st>>>(P, l, slot++);
      k_mla_2<PROF><<<528, NTH_G, QLR * 4, st>>>(P, l, slot++);
      k_mla_attn<PROF><<<132, NTH_BIG, SMF_ATT * 4, st>>>(P, l, slot++);
      k_mla_merge<PROF><<<132, NTH_BIG, 4 * KVR * 4, st>>>(P, l, slot++);
      k_mla_o<PROF><<<396, NTH_G, AH * VD * 4, st>>>(P, l, slot++);
    }
  }
  if constexpr (CEN_LM) {
    k_cen_dots<<<264, NTH_G, HID * 4, st>>>(P);
    k_cen_select<<<1, NTH_BIG, 3 * KCEN * 4, st>>>(P);
    k_cen_lm_dots<PROF><<<264, NTH_G, HID * 4, st>>>(P, 264, slot++);
  } else {
    k_lm_dots<PROF><<<528, NTH_G, HID * 4, st>>>(P, 528, slot++);
  }
  cudaStreamEndCapture(st, &gr);
  cudaGraphExec_t exec;
  cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0);
  cudaGraphDestroy(gr);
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
  p.logits = (float*)pt[i++]; p.lat_raw = (bf16*)pt[i++]; p.act_sh = (bf16*)pt[i++];
  p.act_e = (bf16*)pt[i++]; p.part_e = (float*)pt[i++];
  p.qkva = (bf16*)pt[i++]; p.qlat = (bf16*)pt[i++]; p.qpe = (bf16*)pt[i++];
  p.apm = (float*)pt[i++]; p.apl = (float*)pt[i++]; p.apo = (float*)pt[i++]; p.vout = (bf16*)pt[i++];
  p.bval = (float*)pt[i++]; p.bidx = (int*)pt[i++];
  p.forced = (const int*)pt[i++]; p.out = (int*)pt[i++]; p.tok = (int*)pt[i++];
  p.xs_g = (float*)pt[i++]; p.moe_i = (int*)pt[i++]; p.moe_w = (float*)pt[i++];
  p.ctrl = (int*)pt[i++]; p.wq = (int*)pt[i++];
  p.cen_w = (const void*)pt[i++]; p.cen_sz = (const float*)pt[i++]; p.cen_b = (const float*)pt[i++]; p.cen_off = (const int*)pt[i++];
  p.lm_sort = (const void*)pt[i++]; p.lm_orig = (const int*)pt[i++];
  p.cen_s = (float*)pt[i++]; p.kept_start = (int*)pt[i++]; p.kept_cum = (int*)pt[i++]; p.kept_meta = (int*)pt[i++];
  p.ts = (long long*)pt[i++];
  p.nforced = (int)iv[0];
  p.eps = (float)fv[0]; p.gn_eps = (float)fv[1]; p.scale = (float)fv[2];
  p.att_scale = (float)fv[3]; p.cen_bud = (float)fv[4];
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
  rec((const void*)k_mamba_in<false>, NTH_G, HID * 4);
  rec((const void*)k_mamba_scan<false>, NTH_BIG, 0);
  rec((const void*)k_mamba_out<false>, NTH_G, DIN * 4);
  rec((const void*)k_moe_s1<false>, NTH_G, HID * 4);
  rec((const void*)k_moe_prep<false>, NTH_G, 0);
  rec((const void*)k_moe_expgu<false>, NTH_G, LAT * 4);
  rec((const void*)k_moe_expd<false>, NTH_BIG, TOPK * FF * 4);
  rec((const void*)k_moe_shd_l2<false>, NTH_G, (LAT + SFF) * 4);
  rec((const void*)k_mla_1<false>, NTH_G, HID * 4);
  rec((const void*)k_mla_2<false>, NTH_G, QLR * 4);
  rec((const void*)k_mla_attn<false>, NTH_BIG, SMF_ATT * 4);
  rec((const void*)k_mla_merge<false>, NTH_BIG, 4 * KVR * 4);
  rec((const void*)k_mla_o<false>, NTH_G, AH * VD * 4);
  if constexpr (CEN_LM) rec((const void*)k_cen_lm_dots<false>, NTH_G, HID * 4);
  else rec((const void*)k_lm_dots<false>, NTH_G, HID * 4);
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
def run_stage3(variants, gen_len=1024):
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
    def q4(t, G):
        K = t.shape[-1]
        assert K % G == 0 and K % 32 == 0
        w = t.reshape(-1, K)
        M = w.shape[0]
        sb = (((K // G) * 2 + 15) // 16) * 16
        out = torch.zeros(M, K // 2 + sb, dtype=torch.uint8, device=dev)
        for i in range(0, M, 65536):
            wf = w[i:i + 65536].to(dev).float()
            wg = wf.view(-1, K // G, G)
            s = (wg.abs().amax(-1) / 7.0).clamp_min(1e-12)
            q = (torch.round(wg / s[..., None]).clamp_(-7, 7).to(torch.int32) + 8).view(-1, K // 8, 8)
            out[i:i + 65536, :K // 2] = (q[..., :4] | (q[..., 4:] << 4)).to(torch.uint8).reshape(-1, K // 2)
            out[i:i + 65536, K // 2:K // 2 + (K // G) * 2] = s.to(torch.float16).contiguous().view(torch.uint8).view(-1, (K // G) * 2)
        return out

    keep = []
    keep_exp = []
    exp_slots = []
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
            exp_slots.append((row, m))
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

    # K=4096 Centroids + Contiguous Cluster-Sorted LMHEAD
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
    C_norm = C_cen / C_cen.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    CEN_WN = q8(C_norm.to(bf))
    CEN_B = (-0.5 * (C_cen * C_cen).sum(-1)).float().contiguous()
    n_nonempty = int((cen_cnt > 0).sum())
    print(f"Centroids: {n_nonempty}/4096 non-empty | max sz {int(cen_cnt.max())} | median sz {int(cen_cnt[cen_cnt>0].median())}", flush=True)
    del Wf, lm_bf, C_cen, C_norm, perm

    TD = table.to(dev).contiguous()
    print(f"Base W8 + Centroid LM loaded in {time.time() - t0:.1f}s | {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    cur_exp = None
    def set_experts(w4e, w4g):
        nonlocal cur_exp
        if cur_exp == (w4e, w4g):
            return
        keep_exp.clear()
        torch.cuda.empty_cache()
        te = time.time()
        for row, m in exp_slots:
            for key, nm_ in (("E_EG", "linear_fc1.gate_proj"), ("E_EU", "linear_fc1.up_proj"), ("E_ED", "linear_fc2")):
                w = torch.stack([get(m + "experts.%d.%s.weight" % (e, nm_)) for e in range(NE)], 0)
                t = q4(w, w4g) if w4e else q8(w)
                keep_exp.append(t)
                row[F_IDX[key]] = t.data_ptr()
        TD.copy_(table)
        cur_exp = (w4e, w4g)
        print(f"Experts packed ({'W4 G=%d' % w4g if w4e else 'W8'}) in {time.time() - te:.1f}s | {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    FORCED = torch.zeros(MAXPOS, dtype=torch.int32, device=dev)
    def z(n, dt=bf): return torch.zeros(n, dtype=dt, device=dev)
    NIT = (MAXPOS + 31) // 32
    B = dict(
        x=z(HID), zbuf=z(DIN), xbc=z(NCONV), dtb=z(NH, torch.float32),
        ybuf=z(DIN), vbuf=z(DIN, torch.float32), gss=z(2 * NG, torch.float32),
        logits=z(NE, torch.float32), lat_raw=z(LAT), act_sh=z(SFF),
        act_e=z(TOPK * FF), part_e=z(TOPK * LAT, torch.float32),
        qkva=z(QLR + KVR + ROPE), qlat=z(AH * KVR), qpe=z(AH * ROPE),
        apm=z(NIT * AH, torch.float32), apl=z(NIT * AH, torch.float32),
        apo=z(NIT * AH * KVR, torch.float32), vout=z(AH * VD),
        bval=z(528, torch.float32), bidx=z(528, torch.int32),
        out=z(4096, torch.int32), tok=z(1, torch.int32),
        xs_g=z(4096, torch.float32), moe_i=z(64, torch.int32), moe_w=z(TOPK, torch.float32),
        ctrl=z(16, torch.int32), wq=z(64, torch.int32),
        cen_s=z(4096, torch.float32), kept_start=z(4096, torch.int32), kept_cum=z(4096, torch.int32), kept_meta=z(8, torch.int32),
        ts=z(512, torch.int64),
    )
    PT_CEN_W_IDX = 6 + 21 + 8
    PT = [t.data_ptr() for t in (TD, EMBED, FNORM, LMHEAD, COS, SIN)] + [
        B[k].data_ptr() for k in ("x zbuf xbc dtb ybuf vbuf gss logits lat_raw act_sh act_e part_e "
                                  "qkva qlat qpe apm apl apo vout bval bidx").split()
    ] + [FORCED.data_ptr(), B["out"].data_ptr(), B["tok"].data_ptr(),
         B["xs_g"].data_ptr(), B["moe_i"].data_ptr(), B["moe_w"].data_ptr(),
         B["ctrl"].data_ptr(), B["wq"].data_ptr()] + [
        t.data_ptr() for t in (CEN_W, CEN_SZ, CEN_B, CEN_OFF, LM_SORT, LM_ORIG)
    ] + [B[k].data_ptr() for k in ("cen_s kept_start kept_cum kept_meta ts").split()]

    KNAMES = ["mamba_in", "mamba_scan", "mamba_out", "moe_s1", "moe_prep", "moe_expgu",
              "moe_expd", "moe_shd_l2", "mla_1", "mla_2", "mla_attn", "mla_merge", "mla_o", "lm_dots"]
    RESULTS = {}

    for name, CEN_LM, CEN_BUD, CEN_MODE, W4E, W4G, n_ag, n_sp in variants:
        set_experts(W4E, W4G)
        PT[PT_CEN_W_IDX] = (CEN_WN if CEN_MODE == "norm" else CEN_W).data_ptr()
        CEN_BIAS = 1 if CEN_MODE == "bias" else 0
        defs = dict(HID=HID, DIN=DIN, NH=NH, HP=HP, NS=NS, NG=NG, LAT=LAT, FF=FF, SFF=SFF, NE=NE, TOPK=TOPK, AH=AH,
                    QLR=QLR, KVR=KVR, NOPE=NOPE, ROPE=ROPE, VD=VD, VOCAB=VOCAB, NLAYER=NLAYER, MAXPOS=MAXPOS,
                    CEN_LM=CEN_LM, CEN_BIAS=CEN_BIAS, W4E=W4E, W4G=W4G)
        key = hashlib.sha1((CUDA_SRC + json.dumps(defs, sort_keys=True)).encode()).hexdigest()[:10]
        t_b = time.time()
        ext = cpp_extension.load_inline(name=f"eka_ns3_{key}", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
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
            fv = [EPS, 1e-5, SCALE, ATT_SCALE, float(CEN_BUD)]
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
        km = B["kept_meta"].cpu().tolist()
        ts = B["ts"].cpu().tolist()
        st = dict(m_in=0., m_sc=0., m_out=0., e_s1=0., e_pr=0., e_gu=0., e_d=0., e_l2=0.,
                  a_1=0., a_2=0., a_at=0., a_mg=0., a_o=0., lm_d=0.)
        sl = 1; prev = ts[0]
        for ty in LTYPES:
            if ty == 0:
                st["m_in"] += (ts[sl]-prev)/1e3; st["m_sc"] += (ts[sl+1]-ts[sl])/1e3; st["m_out"] += (ts[sl+2]-ts[sl+1])/1e3
                prev = ts[sl+2]; sl += 3
            elif ty == 1:
                st["e_s1"] += (ts[sl]-prev)/1e3; st["e_pr"] += (ts[sl+1]-ts[sl])/1e3
                st["e_gu"] += (ts[sl+2]-ts[sl+1])/1e3; st["e_d"] += (ts[sl+3]-ts[sl+2])/1e3; st["e_l2"] += (ts[sl+4]-ts[sl+3])/1e3
                prev = ts[sl+4]; sl += 5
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
        print(f"{name:20s} ({n_sp:2d}p) | {tok_s:6.1f} tok/s ({ms_tok:.3f} ms/tok) | max_spill {max_spill}B | agree {ag*100:.2f}% | built {bt:.0f}s", flush=True)
        print(f"  attrs : {sp_info}", flush=True)
        print(f"  Mamba : in {st['m_in']/nm_l:.1f} | scan {st['m_sc']/nm_l:.1f} | out {st['m_out']/nm_l:.1f} (sum {(st['m_in']+st['m_sc']+st['m_out'])/nm_l:.1f} us/L)", flush=True)
        print(f"  MoE   : s1 {st['e_s1']/nm_l:.1f} | prep {st['e_pr']/nm_l:.1f} | expGU {st['e_gu']/nm_l:.1f} | expD {st['e_d']/nm_l:.1f} | shd+L2 {st['e_l2']/nm_l:.1f} (sum {(st['e_s1']+st['e_pr']+st['e_gu']+st['e_d']+st['e_l2'])/nm_l:.1f} us/L)", flush=True)
        print(f"  MLA   : m1 {st['a_1']/na_l:.1f} | m2 {st['a_2']/na_l:.1f} | attn {st['a_at']/na_l:.1f} | mg {st['a_mg']/na_l:.1f} | o {st['a_o']/na_l:.1f} (sum {(st['a_1']+st['a_2']+st['a_at']+st['a_mg']+st['a_o'])/na_l:.1f} us/L)", flush=True)
        print(f"  LM    : total {st['lm_d']:.1f} us | kept {km[0]} rows across {km[1]} clusters", flush=True)

        RESULTS[name] = dict(tok_s=tok_s, ms_tok=ms_tok, max_spill=max_spill, agree=ag, stages=st, n_prompts=n_sp)
    with open(OUT_JSON, "w") as f: json.dump(RESULTS, f, indent=2)
    VOL.commit()
    return RESULTS


# Variants: (name, CEN_LM, CEN_BUD, CEN_MODE, W4E, W4G, n_agree, n_speed)
DEFAULT_VARS = [
    ("S3a_Cen5_DotFix",   1, 0.05, "dot",  0, 64, 16, 16),
    ("S3a_Cen10_DotFix",  1, 0.10, "dot",  0, 64, 16, 16),
]


@app.local_entrypoint()
def main():
    res = run_stage3.remote(DEFAULT_VARS)
    print("\nSTAGE 3 SUMMARY:")
    for k, v in res.items():
        print(f"  {k:20s} ({v['n_prompts']:2d}p): {v['tok_s']:6.1f} tok/s ({v['ms_tok']:.3f} ms/tok) | max_spill {v['max_spill']}B | agree {v['agree']*100:.2f}%")
