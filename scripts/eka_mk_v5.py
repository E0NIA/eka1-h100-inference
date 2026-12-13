"""eka_mk_v5.py -- EKA-1 batch-1 megakernel: keep 2 blocks/SM, add the two v4 pieces that helped.

eka_mk_v4.py (run 1) found: one block per SM is slower (half the warps in flight), register
pre-issue spills and is much slower, but the atomic sense barrier cut MLA 88 -> 73 us even at
half the warps, and the fused MLA q path saved ~6 us/layer. This run:

  v3   control (264 blocks of 512, cooperative-groups grid.sync)
  v5a  v3 + the atomic sense barrier
  v5b  v5a + fused MLA q path (one stage fewer per MLA layer)
  v5c  v5b + TAIL (the last partial round of a big GEMV split across warps)

and, per variant, a barrier-only microbenchmark (us per barrier) and a per-STAGE profile
(a globaltimer stamp after every barrier of one decode step, averaged per stage of each layer
type) so the next change targets measured time.

Run from this folder:   modal run eka_mk_v5.py
                        modal run eka_mk_v5.py --variants v3,v5b
"""
import os

import modal

PROMPT_LEN = 1024
GEN_LEN = 1024
MAXPOS = 2112
VARIANTS = {
    "v3": dict(MINB=2, CBAR=0, PRE=0, TAIL=0, MLAF=0),
    "v5a": dict(MINB=2, CBAR=1, PRE=0, TAIL=0, MLAF=0),
    "v5b": dict(MINB=2, CBAR=1, PRE=0, TAIL=0, MLAF=1),
    "v5c": dict(MINB=2, CBAR=1, PRE=0, TAIL=1, MLAF=1),
    "v4a": dict(MINB=1, CBAR=1, PRE=0, TAIL=0, MLAF=0),
    "v4b": dict(MINB=1, CBAR=1, PRE=1, TAIL=1, MLAF=0),
    "v4c": dict(MINB=1, CBAR=1, PRE=1, TAIL=1, MLAF=1),
}
STAGES = {"M": ["in_proj", "scan", "out_proj"],
          "E": ["shGU+router+L1", "shD+expGU", "expD", "L2"],
          "*": ["qkv_down", "q_up", "absorb", "attn", "merge", "v_up", "o_proj"],
          "*f": ["qkv_down", "q_fused", "attn", "merge", "v_up", "o_proj"]}

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
REPO_DIR = "/vol/repo"
OUT_DIR = "/vol/out"
mk_image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
            .pip_install("torch", index_url="https://download.pytorch.org/whl/cu129")
            .pip_install("ninja", "numpy", "safetensors")
            .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "9.0"}))
app = modal.App("eka1-mk-v5")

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
#define PRE_N 4
#define NEG_INF __int_as_float(0xff800000)
#define SMF (AH * KVR + AH * ROPE + ACH * KST + (ACH * CST) / 2 + 64)
typedef __nv_bfloat16 bf16;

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
#define F_A_QB 27
#define F_A_UKT 28
#define F_A_KVB 29
#define F_A_O 30
#define F_A_CKV 31
#define F_A_KPE 32
#define F_A_MQ 33
#define NF 34

static_assert(NS == 128 && GS == NTH && NH % NG == 0 && NE == 128 && TOPK <= 32, "layout");
static_assert(SMF >= TOPK * FF + 64 && SMF >= DIN && SMF >= AH * VD && SMF >= AH * KVR, "smem");
static_assert(AH % NWARP == 0 && ROPE == 64 && KVR % 64 == 0, "attention mapping");

__device__ __forceinline__ float b2f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 f2b(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ float rndb(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float ldb(const bf16* p) {
  return __bfloat162float(__ushort_as_bfloat16(__ldcg(reinterpret_cast<const unsigned short*>(p))));
}
__device__ __forceinline__ float2 u2f2(unsigned int w) {
  __nv_bfloat162 h = *reinterpret_cast<__nv_bfloat162*>(&w);
  return __bfloat1622float2(h);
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
__device__ void rms_to_smem(const bf16* src, const bf16* w, float* dst, int n, float eps, float* red) {
  float ss = 0.f;
  for (int i = threadIdx.x; i < n; i += NTH) { const float v = ldb(src + i); ss += v * v; }
  ss = block_sum(ss, red);
  const float r = rsqrtf(ss / (float)n + eps);
  for (int i = threadIdx.x; i < n; i += NTH) dst[i] = rndb(ldb(src + i) * r * b2f(w[i]));
  __syncthreads();
}

__device__ __forceinline__ void fma8(const uint4& u, const float* x, float& a0, float& a1) {
  const float4 xa = *reinterpret_cast<const float4*>(x);
  const float4 xb = *reinterpret_cast<const float4*>(x + 4);
  const float2 f0 = u2f2(u.x), f1 = u2f2(u.y), f2 = u2f2(u.z), f3 = u2f2(u.w);
  a0 = fmaf(f0.x, xa.x, a0); a1 = fmaf(f0.y, xa.y, a1);
  a0 = fmaf(f1.x, xa.z, a0); a1 = fmaf(f1.y, xa.w, a1);
  a0 = fmaf(f2.x, xb.x, a0); a1 = fmaf(f2.y, xb.y, a1);
  a0 = fmaf(f3.x, xb.z, a0); a1 = fmaf(f3.y, xb.w, a1);
}
__device__ __forceinline__ float dot_bf(const bf16* __restrict__ w, const float* __restrict__ xs,
                                       int k0, int k1, int lane) {
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  float a0 = 0.f, a1 = 0.f;
  #pragma unroll 8
  for (int c = (k0 >> 3) + lane; c < (k1 >> 3); c += 32) fma8(__ldg(w4 + c), xs + c * 8, a0, a1);
  return warp_sum(a0 + a1);
}
// the same, with the first PRE_N chunks already in registers (loaded before the barrier)
__device__ __forceinline__ float dot_bf_pre(const bf16* __restrict__ w, const float* __restrict__ xs,
                                           int k0, int k1, int lane, const uint4 (&pv)[PRE_N]) {
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  float a0 = 0.f, a1 = 0.f;
  const int cend = k1 >> 3;
  int c = (k0 >> 3) + lane;
  #pragma unroll
  for (int i = 0; i < PRE_N; ++i)
    if (c + 32 * i < cend) fma8(pv[i], xs + (c + 32 * i) * 8, a0, a1);
  c += 32 * PRE_N;
  #pragma unroll 8
  for (; c < cend; c += 32) fma8(__ldg(w4 + c), xs + c * 8, a0, a1);
  return warp_sum(a0 + a1);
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
    if (R * s > GW || K % (8 * s) != 0 || K / s < 256) break;
    best = s;
  }
  return best;
}
// rows [0, Rf) run one warp per row; the remainder (all of it when R < GW) may be split
__device__ __forceinline__ int full_rows(int R, int GW) {
#if MK_TAIL
  return (R >= GW) ? (R / GW) * GW : 0;
#else
  return (R >= GW) ? R : 0;
#endif
}

struct Pre { uint4 v[2][PRE_N]; const void* tag; };

// the first task this warp will run in gemv(R, K, ...), or false if it has none
__device__ __forceinline__ bool first_task(int R, int K, int GW, int gw, int& row, int& k0, int& k1) {
  const int Rf = full_rows(R, GW);
  if (Rf > 0) { row = gw; k0 = 0; k1 = K; return true; }
  const int S = pick_split(R, K, GW);
  if (gw >= R * S) return false;
  const int kl = K / S;
  row = gw / S; k0 = (gw % S) * kl; k1 = k0 + kl;
  return true;
}
template <int NR, class RP>
__device__ __forceinline__ void prime(Pre& p, const RP& rp, int R, int K) {
#if MK_PRE
  const int lane = threadIdx.x & 31;
  const int GW = gridDim.x * NWARP, gw = blockIdx.x * NWARP + (threadIdx.x >> 5);
  int row, k0, k1;
  if (!first_task(R, K, GW, gw, row, k0, k1)) { p.tag = nullptr; return; }
  #pragma unroll
  for (int j = 0; j < NR; ++j) {
    const uint4* w4 = reinterpret_cast<const uint4*>(rp.w(row, j));
    #pragma unroll
    for (int i = 0; i < PRE_N; ++i) {
      const int c = (k0 >> 3) + lane + 32 * i;
      p.v[j][i] = (c < (k1 >> 3)) ? __ldg(w4 + c) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  p.tag = rp.w(row, 0);
#endif
}

template <int NR, bool WF32, class RP, class EP>
__device__ __forceinline__ void gemv_range(int r0, int r1, int S, int K, const float* xs, const RP& rp,
                                           const EP& ep, float* part, Pre* pre) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int GW = gridDim.x * NWARP;
  const int T = (r1 - r0) * S, kl = K / S;
  bool first = true;
  for (int base = blockIdx.x * NWARP; base < T; base += GW) {
    const int task = base + warp;
    const int row = r0 + task / S, k0 = (task % S) * kl;
    bool usep = false;
#if MK_PRE
    if constexpr (!WF32) usep = first && pre && task < T && pre->tag == rp.w(row, 0);
#endif
    float acc[NR];
    #pragma unroll
    for (int j = 0; j < NR; ++j) {
      acc[j] = 0.f;
      if (task < T) {
        if constexpr (WF32) {
          acc[j] = dot_f32(reinterpret_cast<const float*>(rp.w(row, j)), xs + rp.xo(row), k0, k0 + kl, lane);
        } else {
#if MK_PRE
          if (usep) acc[j] = dot_bf_pre(reinterpret_cast<const bf16*>(rp.w(row, j)), xs + rp.xo(row), k0, k0 + kl, lane, pre->v[j]);
          else
#endif
          acc[j] = dot_bf(reinterpret_cast<const bf16*>(rp.w(row, j)), xs + rp.xo(row), k0, k0 + kl, lane);
        }
      }
    }
    first = false;
    if (S > 1) {
      if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < NR; ++j) part[warp * NR + j] = acc[j];
      }
      __syncthreads();
      if (task < T && (warp % S) == 0 && lane == 0) {
        #pragma unroll
        for (int j = 0; j < NR; ++j) {
          float s = 0.f;
          for (int q = 0; q < S; ++q) s += part[(warp + q) * NR + j];
          acc[j] = s;
        }
        ep(row, acc);
      }
      __syncthreads();
    } else if (task < T && lane == 0) {
      ep(row, acc);
    }
  }
#if MK_PRE
  if (pre) pre->tag = nullptr;
#endif
}
template <int NR, bool WF32, class RP, class EP>
__device__ __forceinline__ void gemv(int R, int K, const float* xs, const RP& rp, const EP& ep, float* part,
                                     Pre* pre) {
  const int GW = gridDim.x * NWARP;
  const int Rf = full_rows(R, GW);
  if (Rf > 0) gemv_range<NR, WF32>(0, Rf, 1, K, xs, rp, ep, part, pre);
  if (R > Rf) gemv_range<NR, WF32>(Rf, R, pick_split(R - Rf, K, GW), K, xs, rp, ep, part,
                                   Rf > 0 ? nullptr : pre);
}

// ------------------------------------------------------------------ functors
struct PlainRows { const void* base; int K; int esz;
  __device__ __forceinline__ const void* w(int row, int) const {
    return reinterpret_cast<const char*>(base) + (size_t)row * K * esz; }
  __device__ __forceinline__ int xo(int) const { return 0; } };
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
      bf16* st = cst + (size_t)c * CW;
      const float s1 = b2f(st[1]), s2 = b2f(st[2]), s3 = b2f(st[3]);
      st[0] = f2b(s1); st[1] = f2b(s2); st[2] = f2b(s3); st[3] = f2b(v);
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
struct PairRows { const bf16* g; const bf16* u; int K;
  __device__ __forceinline__ const void* w(int row, int j) const { return (j ? u : g) + (size_t)row * K; }
  __device__ __forceinline__ int xo(int) const { return 0; } };
struct SwiGLUEpi { bf16* y;
  __device__ __forceinline__ void operator()(int row, const float* a) const {
    y[row] = f2b(silu(rndb(a[0])) * rndb(a[1])); } };
struct ExpertPairRows { const bf16* g; const bf16* u; const int* ids;
  __device__ __forceinline__ const void* w(int row, int j) const {
    return (j ? u : g) + ((size_t)ids[row / FF] * FF + row % FF) * LAT; }
  __device__ __forceinline__ int xo(int) const { return 0; } };
struct ExpertActEpi { bf16* y; const float* wts;
  __device__ __forceinline__ void operator()(int row, const float* a) const {
    y[row] = f2b(silu(rndb(a[0])) * rndb(a[1]) * wts[row / FF]); } };
struct ExpertDownRows { const bf16* d; const int* ids;
  __device__ __forceinline__ const void* w(int row, int) const {
    return d + ((size_t)ids[row / LAT] * LAT + row % LAT) * FF; }
  __device__ __forceinline__ int xo(int row) const { return (row / LAT) * FF; } };
struct PartEpi { float* part;
  __device__ __forceinline__ void operator()(int row, const float* a) const { part[row] = rndb(a[0]); } };
struct MoEOutEpi { bf16* x; const bf16* sh;
  __device__ __forceinline__ void operator()(int row, const float* a) const {
    const float y = rndb(rndb(a[0]) + ldb(sh + row));
    x[row] = f2b(ldb(x + row) + y); } };
struct QbEpi { bf16* qn; bf16* qp;
  __device__ __forceinline__ void operator()(int row, const float* a) const {
    const int h = row / QHD, j = row % QHD;
    if (j < NOPE) qn[h * NOPE + j] = f2b(a[0]); else qp[h * ROPE + j - NOPE] = f2b(a[0]); } };
struct MqEpi { bf16* ql; bf16* qp;
  __device__ __forceinline__ void operator()(int row, const float* a) const {
    if (row < AH * KVR) ql[row] = f2b(a[0]); else qp[row - AH * KVR] = f2b(a[0]); } };
struct HeadRows { const bf16* base; int K; int per;
  __device__ __forceinline__ const void* w(int row, int) const { return base + (size_t)row * K; }
  __device__ __forceinline__ int xo(int row) const { return (row / per) * K; } };
struct VupRows { const bf16* kvb;
  __device__ __forceinline__ const void* w(int row, int) const {
    return kvb + ((size_t)(row / VD) * (NOPE + VD) + NOPE + row % VD) * KVR; }
  __device__ __forceinline__ int xo(int row) const { return (row / VD) * KVR; } };

// ------------------------------------------------------------------ params, barrier
struct KP {
  const long long* L;
  const bf16* embed; const bf16* fnorm; const bf16* lmhead;
  const bf16* cosT; const bf16* sinT;
  bf16* x;
  bf16* zbuf; bf16* xbc; float* dtb; bf16* ybuf;
  float* logits; bf16* lat_raw; bf16* act_sh; bf16* sh_out; bf16* act_e; float* part_e;
  bf16* qkva; bf16* qnope; bf16* qpe; bf16* qlat; float* qper;
  float* apm; float* apl; float* apo; bf16* outlat; bf16* vout;
  float* bval; int* bidx;
  const int* forced; int* out; int* tok;
  long long* ts; long long* tss; unsigned* bar;
  int nforced; int nsteps; int pos0; int ts_step;
  float eps; float gn_eps; float scale; float att_scale;
};

__device__ __forceinline__ long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return (long long)t;
}
// sense barrier: arrive on a counter, the last block resets it and bumps the generation
__device__ __forceinline__ void gbar(unsigned* cnt, unsigned* gen) {
  __syncthreads();
  if (threadIdx.x == 0) {
    volatile unsigned* vg = gen;
    const unsigned g = *vg;
    __threadfence();
    if (atomicAdd(cnt, 1u) == gridDim.x - 1) {
      atomicExch(cnt, 0u);
      __threadfence();
      atomicAdd(gen, 1u);
    } else {
      while (*vg == g) { }
    }
    __threadfence();
  }
  __syncthreads();
}
__shared__ int g_tsn;   // >= 0 only in block 0 on the profiled step: stamp every barrier
__device__ __forceinline__ void gsync(const KP& P, cg::grid_group& grid) {
#if MK_CBAR
  gbar(P.bar, P.bar + 1);
#else
  grid.sync();
#endif
  if (threadIdx.x == 0 && g_tsn >= 0) P.tss[g_tsn++] = gtime();
}

#define LP(f, T) reinterpret_cast<T>(L[(f)])
#define PREP (MK_PRE ? &pre : (Pre*)nullptr)

// prime the first GEMV of layer Ln (called before the barrier that ends the previous one)
__device__ __forceinline__ void prime_layer(Pre& pre, const long long* L) {
#if MK_PRE
  const int ty = (int)L[F_TYPE];
  if (ty == 0) prime<1>(pre, PlainRows{LP(F_M_IN, const void*), HID, 2}, NIN, HID);
  else if (ty == 1) prime<2>(pre, PairRows{LP(F_E_SG, const bf16*), LP(F_E_SU, const bf16*), HID}, SFF, HID);
  else prime<1>(pre, PlainRows{LP(F_A_QKVA, const void*), HID, 2}, QLR + KVR + ROPE, HID);
#endif
}

__device__ __forceinline__ void mamba_layer(const KP& P, const long long* L, float* xs, float* red,
                                            float* part, Pre& pre, cg::grid_group& grid) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gw = blockIdx.x * NWARP + warp, GW = gridDim.x * NWARP;
  __shared__ float gred[NG][NWARP];
  __shared__ float grs[NG];
  rms_to_smem(P.x, LP(F_LN, const bf16*), xs, HID, P.eps, red);
  gemv<1, false>(NIN, HID, xs, PlainRows{LP(F_M_IN, const void*), HID, 2},
                 MambaInEpi{P.zbuf, LP(F_M_CST, bf16*), LP(F_M_CW, const bf16*), LP(F_M_CB, const bf16*),
                            P.xbc, LP(F_M_DTB, const float*), P.dtb}, part, PREP);
  gsync(P, grid);
  const float* A = LP(F_M_A, const float*);
  const float* Dp = LP(F_M_D, const float*);
  bf16* sst = LP(F_M_SST, bf16*);
  for (int hp = gw; hp < NH * HP; hp += GW) {
    const int h = hp / HP, p = hp % HP, g = h / (NH / NG);
    const float xv = ldb(P.xbc + h * HP + p);
    const float dt = __ldcg(P.dtb + h);
    const float dA = expf(dt * A[h]);
    bf16* srow = sst + (size_t)hp * NS;
    float y = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int n = lane * 4 + j;
      const float s = b2f(srow[n]) * dA + (ldb(P.xbc + DIN + g * NS + n) * dt) * xv;
      srow[n] = f2b(s);
      y = fmaf(s, ldb(P.xbc + DIN + NG * NS + g * NS + n), y);
    }
    y = warp_sum(y);
    if (lane == 0) P.ybuf[hp] = f2b(y + xv * Dp[h]);
  }
  prime<1>(pre, PlainRows{LP(F_M_OUT, const void*), DIN, 2}, HID, DIN);
  gsync(P, grid);
  const bf16* gn = LP(F_M_GN, const bf16*);
  float v[NG];
  #pragma unroll
  for (int g = 0; g < NG; ++g) {
    const int i = g * GS + tid;
    const float z = ldb(P.zbuf + i);
    v[g] = ldb(P.ybuf + i) * (z / (1.f + expf(-z)));
    const float s = warp_sum(v[g] * v[g]);
    if (lane == 0) gred[g][warp] = s;
  }
  __syncthreads();
  if (tid < NG) {
    float s = 0.f;
    for (int w = 0; w < NWARP; ++w) s += gred[tid][w];
    grs[tid] = rsqrtf(s / (float)GS + P.gn_eps);
  }
  __syncthreads();
  #pragma unroll
  for (int g = 0; g < NG; ++g) { const int i = g * GS + tid; xs[i] = rndb(v[g] * grs[g] * b2f(gn[i])); }
  __syncthreads();
  gemv<1, false>(HID, DIN, xs, PlainRows{LP(F_M_OUT, const void*), DIN, 2}, ResidEpi{P.x}, part, PREP);
}

__device__ __forceinline__ void moe_layer(const KP& P, const long long* L, float* sm, float* red,
                                          float* part, Pre& pre, cg::grid_group& grid) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ int ids[TOPK];
  __shared__ float wts[TOPK];
  rms_to_smem(P.x, LP(F_LN, const bf16*), sm, HID, P.eps, red);
  gemv<2, false>(SFF, HID, sm, PairRows{LP(F_E_SG, const bf16*), LP(F_E_SU, const bf16*), HID},
                 SwiGLUEpi{P.act_sh}, part, PREP);
  gemv<1, true>(NE, HID, sm, PlainRows{LP(F_E_RT, const void*), HID, 4}, F32Epi{P.logits}, part, nullptr);
  gemv<1, false>(LAT, HID, sm, PlainRows{LP(F_E_L1, const void*), HID, 2}, StoreEpi{P.lat_raw}, part, nullptr);
  prime<1>(pre, PlainRows{LP(F_E_SD, const void*), SFF, 2}, HID, SFF);
  gsync(P, grid);
  if (warp == 0) {
    const float* bias = LP(F_E_BIAS, const float*);
    float sc[4], ch[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int e = lane * 4 + j;
      sc[j] = 1.f / (1.f + expf(-__ldcg(P.logits + e)));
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
  rms_to_smem(P.lat_raw, LP(F_E_N1, const bf16*), sm, LAT, P.eps, red);
  for (int i = tid; i < SFF; i += NTH) sm[LAT + i] = ldb(P.act_sh + i);
  __syncthreads();
  gemv<1, false>(HID, SFF, sm + LAT, PlainRows{LP(F_E_SD, const void*), SFF, 2}, StoreEpi{P.sh_out}, part, PREP);
  gemv<2, false>(TOPK * FF, LAT, sm, ExpertPairRows{LP(F_E_EG, const bf16*), LP(F_E_EU, const bf16*), ids},
                 ExpertActEpi{P.act_e, wts}, part, nullptr);
  prime<1>(pre, ExpertDownRows{LP(F_E_ED, const bf16*), ids}, TOPK * LAT, FF);
  gsync(P, grid);
  for (int i = tid; i < TOPK * FF; i += NTH) sm[i] = ldb(P.act_e + i);
  __syncthreads();
  gemv<1, false>(TOPK * LAT, FF, sm, ExpertDownRows{LP(F_E_ED, const bf16*), ids}, PartEpi{P.part_e}, part, PREP);
  prime<1>(pre, PlainRows{LP(F_E_L2, const void*), LAT, 2}, HID, LAT);
  gsync(P, grid);
  {
    float ss = 0.f;
    for (int r = tid; r < LAT; r += NTH) {
      float s = 0.f;
      for (int k = 0; k < TOPK; ++k) s += __ldcg(P.part_e + k * LAT + r);
      const float vv = rndb(s);
      sm[r] = vv;
      ss += vv * vv;
    }
    ss = block_sum(ss, red);
    const float rr = rsqrtf(ss / (float)LAT + P.eps);
    const bf16* n2 = LP(F_E_N2, const bf16*);
    for (int r = tid; r < LAT; r += NTH) sm[r] = rndb(sm[r] * rr * b2f(n2[r]));
    __syncthreads();
  }
  gemv<1, false>(HID, LAT, sm, PlainRows{LP(F_E_L2, const void*), LAT, 2}, MoEOutEpi{P.x, P.sh_out}, part, PREP);
}

__device__ __forceinline__ void mla_layer(const KP& P, const long long* L, int pos, float* sm, float* red,
                                          float* part, Pre& pre, cg::grid_group& grid) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  bf16* ckv = LP(F_A_CKV, bf16*);
  bf16* kpe = LP(F_A_KPE, bf16*);
  // A: [q_down | kv_down]
  rms_to_smem(P.x, LP(F_LN, const bf16*), sm, HID, P.eps, red);
  gemv<1, false>(QLR + KVR + ROPE, HID, sm, PlainRows{LP(F_A_QKVA, const void*), HID, 2},
                 StoreEpi{P.qkva}, part, PREP);
#if MK_MLAF
  prime<1>(pre, PlainRows{LP(F_A_MQ, const void*), QLR, 2}, AH * KVR + AH * ROPE, QLR);
#else
  prime<1>(pre, PlainRows{LP(F_A_QB, const void*), QLR, 2}, AH * QHD, QLR);
#endif
  gsync(P, grid);
  // B: q_layernorm then q (fused: straight to q_lat), block 0 writes this position's cache
  rms_to_smem(P.qkva, LP(F_A_QN, const bf16*), sm, QLR, 1e-6f, red);
  if (blockIdx.x == 0) {
    float* cn = sm + QLR;
    rms_to_smem(P.qkva + QLR, LP(F_A_KVN, const bf16*), cn, KVR, 1e-6f, red);
    for (int c = tid; c < KVR; c += NTH) ckv[(size_t)pos * KVR + c] = f2b(cn[c]);
    if (tid < ROPE / 2) {
      const float x0 = ldb(P.qkva + QLR + KVR + 2 * tid), x1 = ldb(P.qkva + QLR + KVR + 2 * tid + 1);
      const float c = b2f(P.cosT[(size_t)pos * (ROPE / 2) + tid]), s = b2f(P.sinT[(size_t)pos * (ROPE / 2) + tid]);
      kpe[(size_t)pos * ROPE + 2 * tid] = f2b(x0 * c - x1 * s);
      kpe[(size_t)pos * ROPE + 2 * tid + 1] = f2b(x1 * c + x0 * s);
    }
    __syncthreads();
  }
#if MK_MLAF
  gemv<1, false>(AH * KVR + AH * ROPE, QLR, sm, PlainRows{LP(F_A_MQ, const void*), QLR, 2},
                 MqEpi{P.qlat, P.qpe}, part, PREP);
  gsync(P, grid);
#else
  gemv<1, false>(AH * QHD, QLR, sm, PlainRows{LP(F_A_QB, const void*), QLR, 2}, QbEpi{P.qnope, P.qpe}, part, PREP);
  prime<1>(pre, HeadRows{LP(F_A_UKT, const bf16*), NOPE, KVR}, AH * KVR, NOPE);
  gsync(P, grid);
  // C: absorb W_UK into q; rope(q_pe)
  for (int i = tid; i < AH * NOPE; i += NTH) sm[i] = ldb(P.qnope + i);
  __syncthreads();
  gemv<1, false>(AH * KVR, NOPE, sm, HeadRows{LP(F_A_UKT, const bf16*), NOPE, KVR}, StoreEpi{P.qlat}, part, PREP);
  if (blockIdx.x == 0)
    for (int e = tid; e < AH * ROPE / 2; e += NTH) {
      const int h = e / (ROPE / 2), i = e % (ROPE / 2);
      const float x0 = ldb(P.qpe + h * ROPE + 2 * i), x1 = ldb(P.qpe + h * ROPE + 2 * i + 1);
      const float c = b2f(P.cosT[(size_t)pos * (ROPE / 2) + i]), s = b2f(P.sinT[(size_t)pos * (ROPE / 2) + i]);
      P.qper[h * ROPE + 2 * i] = rndb(x0 * c - x1 * s);
      P.qper[h * ROPE + 2 * i + 1] = rndb(x1 * c + x0 * s);
    }
  gsync(P, grid);
#endif
  // D: attention over the latent cache in 32-position chunks
  {
    const int T = pos + 1, nitem = (T + ACH - 1) / ACH;
    float* Ql = sm;
    float* Qp = Ql + AH * KVR;
    float* Ks = Qp + AH * ROPE;
    bf16* Cs = reinterpret_cast<bf16*>(Ks + ACH * KST);
    for (int item = blockIdx.x; item < nitem; item += gridDim.x) {
      const int t0 = item * ACH, n = min(ACH, T - t0);
      __syncthreads();
      for (int i = tid; i < AH * KVR; i += NTH) Ql[i] = ldb(P.qlat + i);
#if MK_MLAF
      for (int e = tid; e < AH * ROPE / 2; e += NTH) {
        const int h = e / (ROPE / 2), i = e % (ROPE / 2);
        const float x0 = ldb(P.qpe + h * ROPE + 2 * i), x1 = ldb(P.qpe + h * ROPE + 2 * i + 1);
        const float c = b2f(P.cosT[(size_t)pos * (ROPE / 2) + i]), s = b2f(P.sinT[(size_t)pos * (ROPE / 2) + i]);
        Qp[h * ROPE + 2 * i] = rndb(x0 * c - x1 * s);
        Qp[h * ROPE + 2 * i + 1] = rndb(x1 * c + x0 * s);
      }
#else
      for (int i = tid; i < AH * ROPE; i += NTH) Qp[i] = __ldcg(P.qper + i);
#endif
      for (int i = tid; i < ACH * (KVR / 2); i += NTH) {
        const int t = i / (KVR / 2), c2 = i % (KVR / 2);
        unsigned w = 0u;
        if (t < n) w = __ldcg(reinterpret_cast<const unsigned*>(ckv + (size_t)(t0 + t) * KVR) + c2);
        reinterpret_cast<unsigned*>(Cs + t * CST)[c2] = w;
      }
      for (int i = tid; i < ACH * ROPE; i += NTH) {
        const int t = i / ROPE, c = i % ROPE;
        Ks[t * KST + c] = (t < n) ? ldb(kpe + (size_t)(t0 + t) * ROPE + c) : 0.f;
      }
      __syncthreads();
      for (int hh = warp; hh < AH; hh += NWARP) {
        const int t = lane;
        const unsigned* crow = reinterpret_cast<const unsigned*>(Cs + t * CST);
        const float* q = Ql + hh * KVR;
        float s = 0.f;
        #pragma unroll 8
        for (int c2 = 0; c2 < KVR / 2; ++c2) {
          const float2 cv = u2f2(crow[c2]);
          s = fmaf(q[2 * c2], cv.x, s);
          s = fmaf(q[2 * c2 + 1], cv.y, s);
        }
        #pragma unroll 8
        for (int c = 0; c < ROPE; ++c) s = fmaf(Qp[hh * ROPE + c], Ks[t * KST + c], s);
        s = (t < n) ? s * P.att_scale : NEG_INF;
        const float m = warp_max(s);
        const float p = (t < n) ? expf(s - m) : 0.f;
        const float l = warp_sum(p);
        float o[KVR / 32];
        #pragma unroll
        for (int j = 0; j < KVR / 32; ++j) o[j] = 0.f;
        for (int tt = 0; tt < n; ++tt) {
          const float pt = __shfl_sync(0xffffffffu, p, tt);
          #pragma unroll
          for (int j = 0; j < KVR / 32; ++j) o[j] = fmaf(pt, b2f(Cs[tt * CST + lane + 32 * j]), o[j]);
        }
        const size_t slot = (size_t)item * AH + hh;
        if (lane == 0) { P.apm[slot] = m; P.apl[slot] = l; }
        #pragma unroll
        for (int j = 0; j < KVR / 32; ++j) P.apo[slot * KVR + lane + 32 * j] = o[j];
      }
    }
  }
  gsync(P, grid);
  // D2: merge the chunks over the whole grid
  {
    const int T = pos + 1, nitem = (T + ACH - 1) / ACH;
    const int gt = blockIdx.x * NTH + tid, GT = gridDim.x * NTH;
    for (int e = gt; e < AH * KVR; e += GT) {
      const int hh = e / KVR, c = e % KVR;
      float M = NEG_INF, Ls = 0.f, acc = 0.f;
      #pragma unroll 4
      for (int it = 0; it < nitem; ++it) {
        const size_t sl = (size_t)it * AH + hh;
        const float mi = __ldcg(P.apm + sl);
        const float nm = fmaxf(M, mi);
        const float a = expf(M - nm), b = expf(mi - nm);
        Ls = Ls * a + __ldcg(P.apl + sl) * b;
        acc = acc * a + __ldcg(P.apo + sl * KVR + c) * b;
        M = nm;
      }
      P.outlat[e] = f2b(acc / Ls);
    }
  }
  prime<1>(pre, VupRows{LP(F_A_KVB, const bf16*)}, AH * VD, KVR);
  gsync(P, grid);
  // E: W_UV per head
  for (int i = tid; i < AH * KVR; i += NTH) sm[i] = ldb(P.outlat + i);
  __syncthreads();
  gemv<1, false>(AH * VD, KVR, sm, VupRows{LP(F_A_KVB, const bf16*)}, StoreEpi{P.vout}, part, PREP);
  prime<1>(pre, PlainRows{LP(F_A_O, const void*), AH * VD, 2}, HID, AH * VD);
  gsync(P, grid);
  // F: o_proj + residual
  for (int i = tid; i < AH * VD; i += NTH) sm[i] = ldb(P.vout + i);
  __syncthreads();
  gemv<1, false>(HID, AH * VD, sm, PlainRows{LP(F_A_O, const void*), AH * VD, 2}, ResidEpi{P.x}, part, PREP);
}

__global__ void __launch_bounds__(NTH, MK_MINB) eka_mk(KP P) {
  cg::grid_group grid = cg::this_grid();
  extern __shared__ __align__(16) float sm[];
  __shared__ float red[NWARP + 1];
  __shared__ float part[NWARP * 2];
  __shared__ float wv[NWARP];
  __shared__ int wi[NWARP];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gt = blockIdx.x * NTH + tid, GT = gridDim.x * NTH;
  const int gw = blockIdx.x * NWARP + warp, GW = gridDim.x * NWARP;
  Pre pre;
  pre.tag = nullptr;
  for (int step = 0; step < P.nsteps; ++step) {
    const int pos = P.pos0 + step;
    const bool pr = (P.ts != nullptr) && (step == P.ts_step) && blockIdx.x == 0 && tid == 0;
    int sk = 0;
    if (tid == 0) g_tsn = (P.tss != nullptr && step == P.ts_step && blockIdx.x == 0) ? 0 : -1;
    if (pr) P.ts[sk++] = gtime();
    const int tk = (step < P.nforced) ? P.forced[step] : __ldcg(P.tok);
    for (int i = gt; i < HID; i += GT) P.x[i] = P.embed[(size_t)tk * HID + i];
    prime_layer(pre, P.L);
    gsync(P, grid);
    if (pr) P.ts[sk++] = gtime();
    for (int l = 0; l < NLAYER; ++l) {
      const long long* L = P.L + (size_t)l * NF;
      const int ty = (int)L[F_TYPE];
      if (ty == 0) mamba_layer(P, L, sm, red, part, pre, grid);
      else if (ty == 1) moe_layer(P, L, sm, red, part, pre, grid);
      else mla_layer(P, L, pos, sm, red, part, pre, grid);
      if (l + 1 < NLAYER) prime_layer(pre, P.L + (size_t)(l + 1) * NF);
      gsync(P, grid);
      if (pr) P.ts[sk++] = gtime();
    }
    rms_to_smem(P.x, P.fnorm, sm, HID, P.eps, red);
    float bv = NEG_INF; int bi = 0x7fffffff;
    for (int r = gw; r < VOCAB; r += GW) {
      const float d = rndb(dot_bf(P.lmhead + (size_t)r * HID, sm, 0, HID, lane));
      if (d > bv || (d == bv && r < bi)) { bv = d; bi = r; }
    }
    if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
      float b = wv[0]; int ii = wi[0];
      for (int w = 1; w < NWARP; ++w) if (wv[w] > b || (wv[w] == b && wi[w] < ii)) { b = wv[w]; ii = wi[w]; }
      P.bval[blockIdx.x] = b; P.bidx[blockIdx.x] = ii;
    }
    gsync(P, grid);
    if (blockIdx.x == 0 && warp == 0) {
      float b = NEG_INF; int ii = 0x7fffffff;
      for (int k = lane; k < (int)gridDim.x; k += 32) {
        const float v = __ldcg(P.bval + k); const int id = __ldcg(P.bidx + k);
        if (v > b || (v == b && id < ii)) { b = v; ii = id; }
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, b, o);
        const int oi = __shfl_xor_sync(0xffffffffu, ii, o);
        if (ov > b || (ov == b && oi < ii)) { b = ov; ii = oi; }
      }
      if (lane == 0) { P.out[step] = ii; *P.tok = ii; }
    }
    gsync(P, grid);
    if (pr) P.ts[sk++] = gtime();
  }
}

int64_t launch(std::vector<int64_t> pt, std::vector<int64_t> iv, std::vector<double> fv, int64_t grid) {
  KP p;
  int i = 0;
  p.L = (const long long*)pt[i++]; p.embed = (const bf16*)pt[i++]; p.fnorm = (const bf16*)pt[i++];
  p.lmhead = (const bf16*)pt[i++]; p.cosT = (const bf16*)pt[i++]; p.sinT = (const bf16*)pt[i++];
  p.x = (bf16*)pt[i++]; p.zbuf = (bf16*)pt[i++]; p.xbc = (bf16*)pt[i++]; p.dtb = (float*)pt[i++];
  p.ybuf = (bf16*)pt[i++]; p.logits = (float*)pt[i++]; p.lat_raw = (bf16*)pt[i++];
  p.act_sh = (bf16*)pt[i++]; p.sh_out = (bf16*)pt[i++]; p.act_e = (bf16*)pt[i++];
  p.part_e = (float*)pt[i++]; p.qkva = (bf16*)pt[i++]; p.qnope = (bf16*)pt[i++];
  p.qpe = (bf16*)pt[i++]; p.qlat = (bf16*)pt[i++]; p.qper = (float*)pt[i++];
  p.apm = (float*)pt[i++]; p.apl = (float*)pt[i++]; p.apo = (float*)pt[i++];
  p.outlat = (bf16*)pt[i++]; p.vout = (bf16*)pt[i++]; p.bval = (float*)pt[i++]; p.bidx = (int*)pt[i++];
  p.forced = (const int*)pt[i++]; p.out = (int*)pt[i++]; p.tok = (int*)pt[i++];
  p.ts = (long long*)pt[i++]; p.tss = (long long*)pt[i++]; p.bar = (unsigned*)pt[i++];
  p.nforced = (int)iv[0]; p.nsteps = (int)iv[1]; p.pos0 = (int)iv[2]; p.ts_step = (int)iv[3];
  p.eps = (float)fv[0]; p.gn_eps = (float)fv[1]; p.scale = (float)fv[2]; p.att_scale = (float)fv[3];
  void* args[] = {(void*)&p};
  return (int64_t)cudaLaunchCooperativeKernel((const void*)eka_mk, dim3((unsigned)grid), dim3(NTH),
                                              args, SMF * sizeof(float), 0);
}

__global__ void __launch_bounds__(NTH, MK_MINB) bar_bench(unsigned* bar, int n) {
  cg::grid_group grid = cg::this_grid();
  for (int i = 0; i < n; ++i) {
#if MK_CBAR
    gbar(bar, bar + 1);
#else
    grid.sync();
#endif
  }
}
int64_t barbench(int64_t bar, int64_t n, int64_t grid) {
  unsigned* b = (unsigned*)bar;
  int nn = (int)n;
  void* args[] = {(void*)&b, (void*)&nn};
  return (int64_t)cudaLaunchCooperativeKernel((const void*)bar_bench, dim3((unsigned)grid), dim3(NTH),
                                              args, SMF * sizeof(float), 0);
}

std::vector<int64_t> info() {
  int d = 0, n = 0, occ = 0;
  cudaGetDevice(&d);
  cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
  cudaFuncSetAttribute(eka_mk, cudaFuncAttributeMaxDynamicSharedMemorySize, SMF * sizeof(float));
  cudaFuncSetAttribute(bar_bench, cudaFuncAttributeMaxDynamicSharedMemorySize, SMF * sizeof(float));
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, eka_mk, NTH, SMF * sizeof(float));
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
std::vector<int64_t> info();
int64_t barbench(int64_t bar, int64_t n, int64_t grid);
std::string err(int64_t e);
"""

F_IDX = dict(TYPE=0, LN=1, M_IN=2, M_CW=3, M_CB=4, M_A=5, M_D=6, M_DTB=7, M_GN=8, M_OUT=9,
             M_CST=10, M_SST=11, E_RT=12, E_BIAS=13, E_L1=14, E_N1=15, E_N2=16, E_L2=17,
             E_SG=18, E_SU=19, E_SD=20, E_EG=21, E_EU=22, E_ED=23, A_QKVA=24, A_QN=25, A_KVN=26,
             A_QB=27, A_UKT=28, A_KVB=29, A_O=30, A_CKV=31, A_KPE=32, A_MQ=33)
NF = 34


@app.function(image=mk_image, gpu="H100", volumes={"/vol": VOL}, timeout=2 * 3600, memory=131072)
def mk_side(variants):
    import glob
    import hashlib
    import json
    import math
    import random
    import time

    import torch
    from safetensors import safe_open
    from torch.utils import cpp_extension

    dev, bf = "cuda", torch.bfloat16
    VOL.reload()
    ref = json.load(open(os.path.join(OUT_DIR, "eka_full_vllm.json")))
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

    # ---- weights, once
    idx = {}
    for sh in sorted(glob.glob(os.path.join(REPO_DIR, "*.safetensors"))):
        with safe_open(sh, "pt", device="cpu") as f:
            for k in f.keys():
                idx[k] = sh
    opened = {}

    def get(name):
        assert name in idx, "missing weight %s" % name
        if idx[name] not in opened:
            opened[idx[name]] = safe_open(idx[name], "pt", device="cpu")
        return opened[idx[name]].get_tensor(name)

    def gb(name):
        return get(name).to(dev, bf).contiguous()

    keep = []
    table = torch.zeros(NLAYER, NF, dtype=torch.int64)
    STATES, CACHES = [], []
    t0 = time.time()
    for l, ty in enumerate(pat):
        pre = "model.decoder.layers.%d." % l
        row = table[l]

        def put(key, t):
            keep.append(t)
            row[F_IDX[key]] = t.data_ptr()
        if ty == "M":
            m = pre + "mixer."
            row[0] = 0
            put("LN", gb(m + "in_proj.layer_norm_weight"))
            put("M_IN", torch.cat([get(m + "in_proj.weight." + s) for s in "z x B C dt".split()], 0).to(dev, bf).contiguous())
            put("M_CW", torch.cat([get(m + "conv1d.weight." + s).reshape(-1, 4) for s in "x B C".split()], 0).to(dev, bf).contiguous())
            put("M_CB", torch.cat([get(m + "conv1d.bias." + s) for s in "x B C".split()], 0).to(dev, bf).contiguous())
            put("M_A", (-torch.exp(get(m + "A_log").float())).to(dev).contiguous())
            put("M_D", get(m + "D").float().to(dev).contiguous())
            put("M_DTB", get(m + "dt_bias").float().to(dev).contiguous())
            put("M_GN", gb(m + "norm.weight"))
            put("M_OUT", gb(m + "out_proj.weight"))
            cst = torch.zeros(NCONV, 4, dtype=bf, device=dev)
            sst = torch.zeros(NH, HP, NS, dtype=bf, device=dev)
            STATES += [cst, sst]
            put("M_CST", cst)
            put("M_SST", sst)
        elif ty == "E":
            m = pre + "mlp."
            row[0] = 1
            put("LN", gb(pre + "pre_mlp_layernorm.weight"))
            put("E_RT", get(m + "router.weight").float().to(dev).contiguous())
            put("E_BIAS", get(m + "router.e_score_correction_bias").float().to(dev).contiguous())
            put("E_L1", gb(m + "fc1_latent_proj.weight"))
            put("E_N1", gb(m + "fc1_latent_norm.weight"))
            put("E_N2", gb(m + "fc2_latent_norm.weight"))
            put("E_L2", gb(m + "fc2_latent_proj.weight"))
            put("E_SG", gb(m + "shared_experts.linear_fc1.gate_proj.weight"))
            put("E_SU", gb(m + "shared_experts.linear_fc1.up_proj.weight"))
            put("E_SD", gb(m + "shared_experts.linear_fc2.weight"))
            for key, nm, shp in (("E_EG", "linear_fc1.gate_proj", (FF, LAT)),
                                 ("E_EU", "linear_fc1.up_proj", (FF, LAT)),
                                 ("E_ED", "linear_fc2", (LAT, FF))):
                t = torch.empty((NE,) + shp, dtype=bf, device=dev)
                for e in range(NE):
                    t[e].copy_(get(m + "experts.%d.%s.weight" % (e, nm)))
                put(key, t)
        else:
            a = pre + "self_attention."
            row[0] = 2
            put("LN", gb(pre + "input_layernorm.weight"))
            put("A_QKVA", torch.cat([get(a + "linear_q_down_proj.weight"),
                                     get(a + "linear_kv_down_proj.weight")], 0).to(dev, bf).contiguous())
            put("A_QN", gb(a + "q_layernorm.weight"))
            put("A_KVN", gb(a + "kv_layernorm.weight"))
            qb = gb(a + "linear_q_up_proj.weight")                    # [AH*QHD, QLR]
            put("A_QB", qb)
            kvb = gb(a + "linear_kv_up_proj.weight")                  # [AH*(NOPE+VD), KVR]
            assert kvb.shape == (AH * (NOPE + VD), KVR) and qb.shape == (AH * (NOPE + ROPE), QLR)
            wuk = kvb.view(AH, NOPE + VD, KVR)[:, :NOPE, :]            # [AH, NOPE, KVR]
            put("A_UKT", wuk.transpose(1, 2).contiguous())            # [AH, KVR, NOPE]
            qbv = qb.view(AH, NOPE + ROPE, QLR)
            mlat = torch.bmm(wuk.float().transpose(1, 2), qbv[:, :NOPE, :].float())   # [AH, KVR, QLR]
            put("A_MQ", torch.cat([mlat.reshape(AH * KVR, QLR),
                                   qbv[:, NOPE:, :].reshape(AH * ROPE, QLR).float()], 0).to(bf).contiguous())
            put("A_KVB", kvb)
            put("A_O", gb(a + "linear_proj.weight"))
            ckv = torch.zeros(MAXPOS, KVR, dtype=bf, device=dev)
            kpe = torch.zeros(MAXPOS, ROPE, dtype=bf, device=dev)
            CACHES += [ckv, kpe]
            put("A_CKV", ckv)
            put("A_KPE", kpe)
    EMB = gb("model.embedding.word_embeddings.weight")
    FNORM = gb("model.decoder.final_norm.weight")
    LMH = gb("output_layer.weight")
    TABLE = table.to(dev)
    print("weights loaded in %.0f s | %.1f GB on the GPU" % (time.time() - t0, torch.cuda.memory_allocated() / 1e9),
          flush=True)

    def z(n, dt=bf):
        return torch.zeros(n, dtype=dt, device=dev)
    NIT = (MAXPOS + 31) // 32
    S = dict(x=z(HID), zbuf=z(DIN), xbc=z(NCONV), dtb=z(NH, torch.float32), ybuf=z(DIN),
             logits=z(NE, torch.float32), lat_raw=z(LAT), act_sh=z(SFF), sh_out=z(HID),
             act_e=z(TOPK * FF), part_e=z(TOPK * LAT, torch.float32), qkva=z(QLR + KVR + ROPE),
             qnope=z(AH * NOPE), qpe=z(AH * ROPE), qlat=z(AH * KVR), qper=z(AH * ROPE, torch.float32),
             apm=z(NIT * AH, torch.float32), apl=z(NIT * AH, torch.float32),
             apo=z(NIT * AH * KVR, torch.float32), outlat=z(AH * KVR), vout=z(AH * VD),
             bval=z(512, torch.float32), bidx=z(512, torch.int32),
             forced=z(MAXPOS, torch.int32), out=z(MAXPOS, torch.int32), tok=z(1, torch.int32))
    ORDER = ["x", "zbuf", "xbc", "dtb", "ybuf", "logits", "lat_raw", "act_sh", "sh_out", "act_e",
             "part_e", "qkva", "qnope", "qpe", "qlat", "qper", "apm", "apl", "apo", "outlat",
             "vout", "bval", "bidx", "forced", "out", "tok"]
    TS = torch.zeros(NLAYER + 4, dtype=torch.int64, device=dev)
    TSS = torch.zeros(1024, dtype=torch.int64, device=dev)
    BAR = torch.zeros(2, dtype=torch.int32, device=dev)
    PT = [TABLE.data_ptr(), EMB.data_ptr(), FNORM.data_ptr(), LMH.data_ptr(), COS.data_ptr(),
          SIN.data_ptr()] + [S[k].data_ptr() for k in ORDER]

    a_ = torch.ones(512 * 1024 ** 2, dtype=bf, device=dev)
    b_ = torch.empty_like(a_)
    for _ in range(3):
        b_.copy_(a_)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    e0.record()
    for _ in range(20):
        b_.copy_(a_)
    e1.record()
    torch.cuda.synchronize()
    BW = 2.0 * a_.numel() * 2 * 20 / (e0.elapsed_time(e1) / 1000.0) / 1e9
    del a_, b_
    QHD = NOPE + ROPE
    CTX = PROMPT_LEN + 64
    byts = {"M": (((DIN + NCONV + NH) * HID + HID * DIN) * 2 + NH * HP * NS * 2 * 2),
            "E": (NE * HID * 4 + (2 * LAT * HID + 3 * SFF * HID + TOPK * 3 * FF * LAT) * 2),
            "*": (((QLR + KVR + ROPE) * HID + AH * QHD * QLR + AH * KVR * NOPE + AH * VD * KVR
                   + HID * AH * VD) * 2 + CTX * (KVR + ROPE) * 2)}
    floor = {k: 1e6 * v / (BW * 1e9) for k, v in byts.items()}
    floor["lm"] = 1e6 * VOCAB * HID * 2 / (BW * 1e9)
    print("copy bandwidth %.0f GB/s | whole-model floor %.2f ms" % (
        BW, (23 * floor["M"] + 23 * floor["E"] + 6 * floor["*"] + floor["lm"]) / 1000), flush=True)

    rng = random.Random(123)
    sp = [rng.randrange(1000, VOCAB - 1000) for _ in range(PROMPT_LEN)]
    RESULTS = {}
    for vn in variants:
        flagset = VARIANTS[vn]
        defs = dict(HID=HID, DIN=DIN, NH=NH, HP=HP, NS=NS, NG=NG, LAT=LAT, FF=FF, SFF=SFF, NE=NE,
                    TOPK=TOPK, AH=AH, QLR=QLR, KVR=KVR, NOPE=NOPE, ROPE=ROPE, VD=VD, VOCAB=VOCAB,
                    NLAYER=NLAYER, MAXPOS=MAXPOS, **flagset)
        flags = ["-O3", "-gencode=arch=compute_90,code=sm_90", "-lineinfo", "-std=c++17"]
        flags += ["-DMK_%s=%d" % (k, v) for k, v in defs.items()]
        nm = "eka_v5_" + hashlib.sha1((CUDA_SRC + repr(sorted(defs.items()))).encode()).hexdigest()[:10]
        t0 = time.time()
        ext = cpp_extension.load_inline(name=nm, cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                                        functions=["launch", "info", "barbench", "err"], extra_cuda_cflags=flags,
                                        extra_cflags=["-O3"])
        nsm, occ, regs, spill = ext.info()
        grid = nsm * min(occ, flagset["MINB"])
        print("=" * 78)
        print("%s %s | built in %.0f s | grid %d (%d/SM possible) | %d regs | %d B spill"
              % (vn, flagset, time.time() - t0, grid, occ, regs, spill), flush=True)
        if occ < 1:
            print("  !! does not fit; skipped")
            continue

        def reset():
            for t in STATES + CACHES:
                t.zero_()
            BAR.zero_()

        def run(forced, nsteps, pos0, start_tok=None, prof_step=-1):
            if forced:
                S["forced"][:len(forced)].copy_(torch.tensor(forced, dtype=torch.int32))
            if start_tok is not None:
                S["tok"].fill_(int(start_tok))
            BAR.zero_()
            pt = PT + [TS.data_ptr() if prof_step >= 0 else 0, TSS.data_ptr() if prof_step >= 0 else 0,
                       BAR.data_ptr()]
            e = ext.launch(pt, [len(forced), int(nsteps), int(pos0), int(max(prof_step, 0))],
                           [EPS, 1e-5, SCALE, ATT_SCALE], grid)
            if e != 0:
                raise RuntimeError("launch failed: " + ext.err(e))

        agree, ntot = 0, 0
        for r in ref["ref"][:2]:
            p, g = r["prompt"], r["gen"]
            reset()
            seq = p + g[:-1]
            run(seq, len(seq), 0)
            torch.cuda.synchronize()
            pred = S["out"][len(p) - 1:len(p) - 1 + len(g)].tolist()
            agree += sum(int(x == y) for x, y in zip(pred, g))
            ntot += len(g)
        reset()
        run(sp, len(sp), 0)
        torch.cuda.synchronize()
        last = int(S["out"][len(sp) - 1])
        snap = [t.clone() for t in STATES + CACHES]
        times = []
        for _ in range(3):
            for t, s0 in zip(STATES + CACHES, snap):
                t.copy_(s0)
            torch.cuda.synchronize()
            t1 = time.time()
            run([], GEN_LEN, len(sp), start_tok=last)
            torch.cuda.synchronize()
            times.append(1000.0 * (time.time() - t1) / GEN_LEN)
        ms = sorted(times)[1]
        for t, s0 in zip(STATES + CACHES, snap):
            t.copy_(s0)
        TSS.zero_()
        run([], 64, len(sp), start_tok=last, prof_step=63)
        torch.cuda.synchronize()
        ts = TS.tolist()
        tss = TSS.tolist()
        nst = sum(1 for v in tss if v != 0)
        akey = "*f" if flagset["MLAF"] else "*"
        seq = [("embed", "embed")]
        for ty in pat:
            k = akey if ty == "*" else ty
            seq += [(ty, nm_) for nm_ in STAGES[k]]
        seq += [("lm", "lm_head"), ("lm", "argmax")]
        stage = {}
        if nst != len(seq):
            print("  !! %d barrier stamps, expected %d; stage profile skipped" % (nst, len(seq)))
        else:
            prev = ts[0]
            for (ty, nm_), t in zip(seq, tss[:nst]):
                stage.setdefault((ty, nm_), []).append((t - prev) / 1e3)
                prev = t
            for ty, lab in (("M", "Mamba"), ("E", "MoE"), ("*", "MLA"), ("lm", "lm")):
                parts = ["%s %.1f" % (nm_, sum(v) / len(v)) for (t2, nm_), v in stage.items() if t2 == ty]
                print("  stages %-5s (us, mean per layer): %s" % (lab, " | ".join(parts)), flush=True)
        BAR.zero_()
        nb = 20000
        ext.barbench(BAR.data_ptr(), 200, grid)
        torch.cuda.synchronize()
        BAR.zero_()
        e0.record()
        e = ext.barbench(BAR.data_ptr(), nb, grid)
        e1.record()
        torch.cuda.synchronize()
        bar_us = 1000.0 * e0.elapsed_time(e1) / nb
        print("  empty barrier: %.2f us each (launch err %d) -> x%d barriers = %.2f ms/step"
              % (bar_us, e, len(seq), bar_us * len(seq) / 1000), flush=True)
        per = {"M": [], "E": [], "*": []}
        for l, ty in enumerate(pat):
            per[ty].append((ts[2 + l] - ts[1 + l]) / 1e3)
        lm_us = (ts[NLAYER + 2] - ts[NLAYER + 1]) / 1e3
        RESULTS[vn] = dict(ms=ms, agree=agree / max(ntot, 1), M=sum(per["M"]) / 23, E=sum(per["E"]) / 23,
                           A=sum(per["*"]) / 6, lm=lm_us, reps=times, bar_us=bar_us,
                           stages={"%s/%s" % k: sum(v) / len(v) for k, v in stage.items()})
        rr = RESULTS[vn]
        print("%s | %.3f ms/step (%.0f tok/s) | teacher-forced agreement %.2f%% | per layer: Mamba %.1f us"
              " (floor %.1f), MoE %.1f (%.1f), MLA %.1f (%.1f), lm_head %.0f (%.0f)"
              % (vn, ms, 1000.0 / ms, 100 * rr["agree"], rr["M"], floor["M"], rr["E"], floor["E"],
                 rr["A"], floor["*"], lm_us, floor["lm"]), flush=True)

    vl = {r["batch"]: r["ms_step"] for r in ref["rows"]}
    print("=" * 78)
    print("%-5s %9s %8s %9s %9s %9s %9s %10s %12s" % ("var", "ms/step", "tok/s", "Mamba us", "MoE us",
                                                       "MLA us", "lm us", "agree", "x vLLM(%.2f)" % vl.get(1, 0)))
    for vn, rr in RESULTS.items():
        print("%-5s %9.3f %8.0f %9.1f %9.1f %9.1f %9.0f %9.2f%% %11.2fx"
              % (vn, rr["ms"], 1000.0 / rr["ms"], rr["M"], rr["E"], rr["A"], rr["lm"], 100 * rr["agree"],
                 vl.get(1, float("nan")) / rr["ms"]))
    print("floors: Mamba %.1f | MoE %.1f | MLA %.1f | lm_head %.0f us | first vLLM bench: 4.54 ms/step"
          % (floor["M"], floor["E"], floor["*"], floor["lm"]))
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(dict(results=RESULTS, floor=floor, bw=BW), open(os.path.join(OUT_DIR, "eka_mk_v5.json"), "w"),
              indent=1)
    VOL.commit()


@app.local_entrypoint()
def main(variants: str = "v3,v5a,v5b,v5c"):
    vs = [v.strip() for v in variants.split(",") if v.strip()]
    for v in vs:
        assert v in VARIANTS, "unknown variant %r" % v
    mk_side.remote(vs)
