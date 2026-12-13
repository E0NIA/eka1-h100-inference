"""eka_mk_layers.py -- EKA-1 batch-1 megakernel, pieces 1 and 2: Mamba-2 (v2) and latent MoE.

Each kernel is ONE cooperative launch per token per layer, checked against a PyTorch reference
written from modeling_eka.py / eka_v1.py, then timed against its bytes floor, with and without
L2 weight prefetch.

SHARED MACHINERY (the "fixes" from eka_mk_mamba.py's 1.69x-floor run)
  * every GEMV goes through one routine that SPLITS EACH ROW'S K ACROSS S WARPS of the same
    block when there are fewer rows than warps (S picked per GEMV to minimise rounds/S, so
    every one of the 4,224 warps streams weights); the S partial sums meet in smem;
  * before each grid barrier, the blocks prefetch the NEXT stage's weights into the H100's
    50 MB L2 (prefetch.global.L2, each block an equal slice), so the DRAM round trip
    overlaps the barrier. A runtime flag; the run reports both.

MAMBA-2 v2 (layers 0, 2): the E-mamba kernel's maths unchanged (cos 0.999995 there), with
  the split GEMVs (in_proj 10,304 rows, out_proj 2,688 rows) and out_proj prefetched.

LATENT MoE (layers 1, 3), 4 grid barriers:
  A  pre-RMSNorm; router logits in fp32 (fp32 weights, as HF); fc1_latent_proj (2688->1344);
     shared experts gate/up as row PAIRS so SwiGLU happens in the epilogue (2 x 3712 rows).
  B  every block: top-6 of sigmoid(logits)+bias, weights = scores/(sum+1e-20) x 2.5; latent
     RMSNorm. Then the 6 experts' gate/up pairs (6 x 1856, K = 1344) with the router weight
     on the activation before fc2 (fp32, one rounding: the Eka vLLM kernel patch), and the
     shared down projection (2688 rows, K = 3712).
  C  the 6 experts' down projections (6 x 1344 rows, K = 1856), each output rounded to bf16.
  D  every block: fp32 sum of the 6 in router order, fc2_latent_norm; fc2_latent_proj; then
     y = bf16(routed + shared) in fp32 and the bf16 residual add.

Run from this folder:   modal run eka_mk_layers.py
Needs the checkpoint in the Volume (eka_vllm_bench.py put it there). ~8 min of H100.
"""
import os

import modal

MAMBA_LAYERS = (0, 2)
MOE_LAYERS = (1, 3)
STEPS = 64
TIME_STEPS = 200
CANARY_MIN_COS = 0.999

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
REPO_DIR = "/vol/repo"
image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .pip_install("torch", index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("ninja", "numpy", "safetensors")
         .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "9.0"}))
app = modal.App("eka1-mk-layers")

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
#define NTH 512
#define NWARP (NTH / 32)
#define NCONV (DIN + 2 * NG * NS)
#define NIN (DIN + NCONV + NH)
#define GS (DIN / NG)
#define CW 4
#define MAX2(a, b) ((a) > (b) ? (a) : (b))
#define NEG_INF __int_as_float(0xff800000)
#define MOE_SMF (TOPK * FF + 64)
typedef __nv_bfloat16 bf16;

static_assert(HID % 8 == 0 && DIN % 8 == 0 && LAT % 8 == 0 && FF % 8 == 0 && SFF % 8 == 0, "rows");
static_assert(NS == 128 && GS == NTH && NH % NG == 0, "mamba layout");
static_assert(NE == 128 && TOPK <= 32, "router: 4 experts per lane");
static_assert(MOE_SMF >= LAT + SFF && MOE_SMF >= HID, "moe smem");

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

// rms-normalise n bf16 values from global into smem floats: rnd(x * r * w), fp32 stats
__device__ void rms_to_smem(const bf16* src, const bf16* w, float* dst, int n, float eps,
                            float* red) {
  float ss = 0.f;
  for (int i = threadIdx.x; i < n; i += NTH) { const float v = ldb(src + i); ss += v * v; }
  ss = block_sum(ss, red);
  const float r = rsqrtf(ss / (float)n + eps);
  for (int i = threadIdx.x; i < n; i += NTH) dst[i] = rndb(ldb(src + i) * r * b2f(w[i]));
  __syncthreads();
}

// warp-reduced dot over elements [k0, k1) of a bf16 row against smem floats
__device__ __forceinline__ float dot_bf(const bf16* __restrict__ w, const float* __restrict__ xs,
                                       int k0, int k1, int lane) {
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  float a0 = 0.f, a1 = 0.f;
  #pragma unroll 8
  for (int c = (k0 >> 3) + lane; c < (k1 >> 3); c += 32) {
    const uint4 u = __ldg(w4 + c);
    const float4 xa = *reinterpret_cast<const float4*>(xs + c * 8);
    const float4 xb = *reinterpret_cast<const float4*>(xs + c * 8 + 4);
    const float2 f0 = u2f2(u.x), f1 = u2f2(u.y), f2 = u2f2(u.z), f3 = u2f2(u.w);
    a0 = fmaf(f0.x, xa.x, a0); a1 = fmaf(f0.y, xa.y, a1);
    a0 = fmaf(f1.x, xa.z, a0); a1 = fmaf(f1.y, xa.w, a1);
    a0 = fmaf(f2.x, xb.x, a0); a1 = fmaf(f2.y, xb.y, a1);
    a0 = fmaf(f3.x, xb.z, a0); a1 = fmaf(f3.y, xb.w, a1);
  }
  return warp_sum(a0 + a1);
}
// the same for an fp32 row (the router)
__device__ __forceinline__ float dot_f32(const float* __restrict__ w, const float* __restrict__ xs,
                                        int k0, int k1, int lane) {
  const float4* w4 = reinterpret_cast<const float4*>(w);
  float a0 = 0.f;
  for (int c = (k0 >> 2) + lane; c < (k1 >> 2); c += 32) {
    const float4 u = __ldg(w4 + c);
    const float4 x = *reinterpret_cast<const float4*>(xs + c * 4);
    a0 = fmaf(u.x, x.x, a0); a0 = fmaf(u.y, x.y, a0);
    a0 = fmaf(u.z, x.z, a0); a0 = fmaf(u.w, x.w, a0);
  }
  return warp_sum(a0);
}

// S warps per row ONLY when rows < warps, and only as far as still fits ONE round: every
// round costs a full DRAM round trip plus two block syncs, so 16-way splits of a 10K-row GEMV
// (39 rounds of 168-element dots) made e-layers v2 2.2x SLOWER than one warp per row.
// A piece must keep >= 256 elements (one 16-byte load per lane).
__device__ __forceinline__ int pick_split(int R, int K, int GW) {
  int best = 1;
  for (int s = 2; s <= NWARP; s <<= 1) {
    if (R * s > GW || K % (8 * s) != 0 || K / s < 256) break;
    best = s;
  }
  return best;
}

// Y[row] = W_row . x for row in [0, R), NR weight rows per task (a gate/up pair = 2).
// RP: w(row, j) -> row pointer, xo(row) -> offset into xs. EP: (row, float* acc) epilogue.
template <int NR, bool WF32, class RP, class EP>
__device__ void gemv(int R, int K, const float* xs, const RP& rp, const EP& ep, float* part) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int GW = gridDim.x * NWARP;
  const int S = pick_split(R, K, GW);
  const int T = R * S, kl = K / S;
  for (int base = blockIdx.x * NWARP; base < T; base += GW) {
    const int task = base + warp;
    const int row = task / S, k0 = (task % S) * kl;
    float acc[NR];
    #pragma unroll
    for (int j = 0; j < NR; ++j) {
      acc[j] = 0.f;
      if (task < T) {
        if constexpr (WF32)
          acc[j] = dot_f32(reinterpret_cast<const float*>(rp.w(row, j)), xs + rp.xo(row), k0, k0 + kl, lane);
        else
          acc[j] = dot_bf(reinterpret_cast<const bf16*>(rp.w(row, j)), xs + rp.xo(row), k0, k0 + kl, lane);
      }
    }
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
}

// prefetch `bytes` from `base` into L2, each block an equal contiguous slice
__device__ __forceinline__ void l2_prefetch(const void* base, size_t bytes) {
  const size_t per = (bytes + gridDim.x - 1) / gridDim.x;
  const char* p0 = reinterpret_cast<const char*>(base) + (size_t)blockIdx.x * per;
  const char* end = reinterpret_cast<const char*>(base) + bytes;
  for (size_t off = (size_t)threadIdx.x * 128; off < per; off += (size_t)NTH * 128) {
    const char* p = p0 + off;
    if (p < end) asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
  }
}

// ============================================================== MAMBA-2 v2
struct MP {
  const bf16* ln_w; const bf16* w_in; const bf16* conv_w; const bf16* conv_b;
  const float* A; const float* Dp; const float* dt_bias; const bf16* gn_w; const bf16* w_out;
  const bf16* h_in; bf16* h_out; bf16* conv_state; bf16* ssm_state;
  bf16* zbuf; bf16* xbc; float* dtb; bf16* ybuf;
  float eps; float gn_eps; int pref; int reps;
};

struct PlainRows { const bf16* base; int K;
  __device__ __forceinline__ const void* w(int row, int) const { return base + (size_t)row * K; }
  __device__ __forceinline__ int xo(int) const { return 0; } };

struct MambaInEpi { const MP* p;
  __device__ __forceinline__ void operator()(int row, const float* acc) const {
    const float v = rndb(acc[0]);
    if (row < DIN) {
      p->zbuf[row] = f2b(v);
    } else if (row < DIN + NCONV) {
      const int c = row - DIN;
      bf16* st = p->conv_state + (size_t)c * CW;
      const float s1 = b2f(st[1]), s2 = b2f(st[2]), s3 = b2f(st[3]);
      st[0] = f2b(s1); st[1] = f2b(s2); st[2] = f2b(s3); st[3] = f2b(v);
      const bf16* w = p->conv_w + (size_t)c * CW;
      float a = b2f(p->conv_b[c]);
      a = fmaf(b2f(w[0]), s1, a);
      a = fmaf(b2f(w[1]), s2, a);
      a = fmaf(b2f(w[2]), s3, a);
      a = fmaf(b2f(w[3]), v, a);
      p->xbc[c] = f2b(a / (1.f + __expf(-a)));
    } else {
      const int h = row - DIN - NCONV;
      const float t = v + p->dt_bias[h];
      p->dtb[h] = (t <= 20.f) ? log1pf(expf(t)) : t;
    }
  } };
struct MambaOutEpi { const MP* p;
  __device__ __forceinline__ void operator()(int row, const float* acc) const {
    p->h_out[row] = f2b(b2f(p->h_in[row]) + rndb(acc[0]));
  } };

__global__ void __launch_bounds__(NTH, 2) mamba_step(MP P) {
  cg::grid_group grid = cg::this_grid();
  __shared__ __align__(16) float xs[MAX2(HID, DIN)];
  __shared__ float red[NWARP + 1];
  __shared__ float part[NWARP * 2];
  __shared__ float gred[NG][NWARP];
  __shared__ float grs[NG];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gw = blockIdx.x * NWARP + warp, GW = gridDim.x * NWARP;

  // reps > 1 repeats the step inside ONE launch (same input, state carried): the per-step
  // time a fused megakernel sees, with no launch overhead in it
  for (int it = 0; it < P.reps; ++it) {
  rms_to_smem(P.h_in, P.ln_w, xs, HID, P.eps, red);
  gemv<1, false>(NIN, HID, xs, PlainRows{P.w_in, HID}, MambaInEpi{&P}, part);
  if (P.pref) l2_prefetch(P.w_out, (size_t)HID * DIN * 2);
  grid.sync();

  for (int hp = gw; hp < NH * HP; hp += GW) {
    const int h = hp / HP, p = hp % HP, g = h / (NH / NG);
    const float x = ldb(P.xbc + h * HP + p);
    const float dt = __ldcg(P.dtb + h);
    const float dA = expf(dt * P.A[h]);
    bf16* srow = P.ssm_state + (size_t)hp * NS;
    float y = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int n = lane * 4 + j;
      const float Bn = ldb(P.xbc + DIN + g * NS + n);
      const float Cn = ldb(P.xbc + DIN + NG * NS + g * NS + n);
      const float s = b2f(srow[n]) * dA + (Bn * dt) * x;
      srow[n] = f2b(s);
      y = fmaf(s, Cn, y);
    }
    y = warp_sum(y);
    if (lane == 0) P.ybuf[hp] = f2b(y + x * P.Dp[h]);
  }
  grid.sync();

  {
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
    for (int g = 0; g < NG; ++g) {
      const int i = g * GS + tid;
      xs[i] = rndb(v[g] * grs[g] * b2f(P.gn_w[i]));
    }
    __syncthreads();
  }
  gemv<1, false>(HID, DIN, xs, PlainRows{P.w_out, DIN}, MambaOutEpi{&P}, part);
  if (it + 1 < P.reps) grid.sync();
  }
}

// ============================================================== LATENT MoE
struct EP_ {
  const bf16* ln_w; const float* w_router; const float* bias;
  const bf16* w_lat1; const bf16* n_lat1; const bf16* n_lat2; const bf16* w_lat2;
  const bf16* w_sg; const bf16* w_su; const bf16* w_sd;
  const bf16* w_eg; const bf16* w_eu; const bf16* w_ed;     // [NE][FF][LAT], [NE][FF][LAT], [NE][LAT][FF]
  const bf16* h_in; bf16* h_out;
  float* logits; bf16* lat_raw; bf16* act_sh; bf16* sh_out; bf16* act_e; float* part_e;
  int* dbg_ids;
  float eps; float scale; int pref; int reps;
};

struct RouterRows2 { const float* base;
  __device__ __forceinline__ const void* w(int row, int) const { return base + (size_t)row * HID; }
  __device__ __forceinline__ int xo(int) const { return 0; } };
struct RouterEpi { float* logits;
  __device__ __forceinline__ void operator()(int row, const float* acc) const { logits[row] = acc[0]; } };
struct StoreEpi { bf16* y;
  __device__ __forceinline__ void operator()(int row, const float* acc) const { y[row] = f2b(acc[0]); } };
struct PairRows { const bf16* g; const bf16* u; int K;
  __device__ __forceinline__ const void* w(int row, int j) const { return (j ? u : g) + (size_t)row * K; }
  __device__ __forceinline__ int xo(int) const { return 0; } };
struct SwiGLUEpi { bf16* y;
  __device__ __forceinline__ void operator()(int row, const float* acc) const {
    y[row] = f2b(silu(rndb(acc[0])) * rndb(acc[1]));
  } };
struct ExpertPairRows { const bf16* g; const bf16* u; const int* ids;
  __device__ __forceinline__ const void* w(int row, int j) const {
    const int k = row / FF, r = row % FF;
    return (j ? u : g) + ((size_t)ids[k] * FF + r) * LAT;
  }
  __device__ __forceinline__ int xo(int) const { return 0; } };
struct ExpertActEpi { bf16* y; const float* wts;
  __device__ __forceinline__ void operator()(int row, const float* acc) const {
    y[row] = f2b(silu(rndb(acc[0])) * rndb(acc[1]) * wts[row / FF]);
  } };
struct ExpertDownRows { const bf16* d; const int* ids;
  __device__ __forceinline__ const void* w(int row, int) const {
    const int k = row / LAT, r = row % LAT;
    return d + ((size_t)ids[k] * LAT + r) * FF;
  }
  __device__ __forceinline__ int xo(int row) const { return (row / LAT) * FF; } };
struct PartEpi { float* part;
  __device__ __forceinline__ void operator()(int row, const float* acc) const { part[row] = rndb(acc[0]); } };
struct MoEOutEpi { const EP_* p;
  __device__ __forceinline__ void operator()(int row, const float* acc) const {
    const float y = rndb(rndb(acc[0]) + ldb(p->sh_out + row));
    p->h_out[row] = f2b(b2f(p->h_in[row]) + y);
  } };

__global__ void __launch_bounds__(NTH, 2) moe_step(EP_ P) {
  cg::grid_group grid = cg::this_grid();
  extern __shared__ __align__(16) float sm[];           // MOE_SMF floats
  __shared__ float red[NWARP + 1];
  __shared__ float part[NWARP * 2];
  __shared__ int ids[TOPK];
  __shared__ float wts[TOPK];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

  for (int it = 0; it < P.reps; ++it) {
  // ---- A: pre-norm; router (fp32), latent down, shared gate/up pairs
  rms_to_smem(P.h_in, P.ln_w, sm, HID, P.eps, red);
  gemv<1, true>(NE, HID, sm, RouterRows2{P.w_router}, RouterEpi{P.logits}, part);
  gemv<1, false>(LAT, HID, sm, PlainRows{P.w_lat1, HID}, StoreEpi{P.lat_raw}, part);
  gemv<2, false>(SFF, HID, sm, PairRows{P.w_sg, P.w_su, HID}, SwiGLUEpi{P.act_sh}, part);
  if (P.pref) l2_prefetch(P.w_sd, (size_t)HID * SFF * 2);
  grid.sync();

  // ---- B: every block routes (warp 0) and normalises the latent; experts' gate/up; shared down
  if (warp == 0) {
    float sc[4], ch[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int e = lane * 4 + j;
      sc[j] = 1.f / (1.f + expf(-__ldcg(P.logits + e)));
      ch[j] = sc[j] + P.bias[e];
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
      for (int j = 0; j < 4; ++j) {
        const int e = lane * 4 + j;
        if (e == bi) { s = sc[j]; ch[j] = NEG_INF; }
      }
      s = warp_sum(s);                                  // the chosen expert's unbiased score
      if (lane == 0) { ids[k] = bi; wts[k] = s; }
      wsum += s;
    }
    if (lane == 0) {
      const float inv = 1.f / (wsum + 1e-20f);
      for (int k = 0; k < TOPK; ++k) wts[k] = wts[k] * inv * P.scale;
      if (blockIdx.x == 0 && P.dbg_ids)
        for (int k = 0; k < TOPK; ++k) P.dbg_ids[k] = ids[k];
    }
  }
  rms_to_smem(P.lat_raw, P.n_lat1, sm, LAT, P.eps, red);
  for (int i = tid; i < SFF; i += NTH) sm[LAT + i] = ldb(P.act_sh + i);
  __syncthreads();
  gemv<2, false>(TOPK * FF, LAT, sm, ExpertPairRows{P.w_eg, P.w_eu, ids},
                 ExpertActEpi{P.act_e, wts}, part);
  gemv<1, false>(HID, SFF, sm + LAT, PlainRows{P.w_sd, SFF}, StoreEpi{P.sh_out}, part);
  if (P.pref)
    for (int k = 0; k < TOPK; ++k)
      l2_prefetch(P.w_ed + (size_t)ids[k] * LAT * FF, (size_t)LAT * FF * 2);
  grid.sync();

  // ---- C: the 6 experts' down projections, each output rounded to bf16
  for (int i = tid; i < TOPK * FF; i += NTH) sm[i] = ldb(P.act_e + i);
  __syncthreads();
  gemv<1, false>(TOPK * LAT, FF, sm, ExpertDownRows{P.w_ed, ids}, PartEpi{P.part_e}, part);
  if (P.pref) l2_prefetch(P.w_lat2, (size_t)HID * LAT * 2);
  grid.sync();

  // ---- D: fp32 sum in router order, latent norm, latent up, + shared, + residual
  {
    float ss = 0.f;
    for (int r = tid; r < LAT; r += NTH) {
      float s = 0.f;
      for (int k = 0; k < TOPK; ++k) s += __ldcg(P.part_e + k * LAT + r);
      const float v = rndb(s);
      sm[r] = v;
      ss += v * v;
    }
    ss = block_sum(ss, red);
    const float rr = rsqrtf(ss / (float)LAT + P.eps);
    for (int r = tid; r < LAT; r += NTH) sm[r] = rndb(sm[r] * rr * b2f(P.n_lat2[r]));
    __syncthreads();
  }
  gemv<1, false>(HID, LAT, sm, PlainRows{P.w_lat2, LAT}, MoEOutEpi{&P}, part);
  if (it + 1 < P.reps) grid.sync();
  }
}

// ============================================================== host
int64_t launch_mamba(std::vector<int64_t> pt, std::vector<double> fv, int64_t pref, int64_t reps,
                     int64_t grid) {
  MP p;
  p.ln_w = (const bf16*)pt[0];  p.w_in = (const bf16*)pt[1];   p.conv_w = (const bf16*)pt[2];
  p.conv_b = (const bf16*)pt[3]; p.A = (const float*)pt[4];    p.Dp = (const float*)pt[5];
  p.dt_bias = (const float*)pt[6]; p.gn_w = (const bf16*)pt[7]; p.w_out = (const bf16*)pt[8];
  p.h_in = (const bf16*)pt[9];   p.h_out = (bf16*)pt[10];      p.conv_state = (bf16*)pt[11];
  p.ssm_state = (bf16*)pt[12];   p.zbuf = (bf16*)pt[13];       p.xbc = (bf16*)pt[14];
  p.dtb = (float*)pt[15];        p.ybuf = (bf16*)pt[16];
  p.eps = (float)fv[0]; p.gn_eps = (float)fv[1]; p.pref = (int)pref; p.reps = (int)reps;
  void* args[] = {(void*)&p};
  return (int64_t)cudaLaunchCooperativeKernel((const void*)mamba_step, dim3((unsigned)grid),
                                              dim3(NTH), args, 0, 0);
}

int64_t launch_moe(std::vector<int64_t> pt, std::vector<double> fv, int64_t pref, int64_t reps,
                   int64_t grid) {
  EP_ p;
  p.ln_w = (const bf16*)pt[0];   p.w_router = (const float*)pt[1]; p.bias = (const float*)pt[2];
  p.w_lat1 = (const bf16*)pt[3]; p.n_lat1 = (const bf16*)pt[4];    p.n_lat2 = (const bf16*)pt[5];
  p.w_lat2 = (const bf16*)pt[6]; p.w_sg = (const bf16*)pt[7];      p.w_su = (const bf16*)pt[8];
  p.w_sd = (const bf16*)pt[9];   p.w_eg = (const bf16*)pt[10];     p.w_eu = (const bf16*)pt[11];
  p.w_ed = (const bf16*)pt[12];  p.h_in = (const bf16*)pt[13];     p.h_out = (bf16*)pt[14];
  p.logits = (float*)pt[15];     p.lat_raw = (bf16*)pt[16];        p.act_sh = (bf16*)pt[17];
  p.sh_out = (bf16*)pt[18];      p.act_e = (bf16*)pt[19];          p.part_e = (float*)pt[20];
  p.dbg_ids = (int*)pt[21];
  p.eps = (float)fv[0]; p.scale = (float)fv[1]; p.pref = (int)pref; p.reps = (int)reps;
  void* args[] = {(void*)&p};
  return (int64_t)cudaLaunchCooperativeKernel((const void*)moe_step, dim3((unsigned)grid),
                                              dim3(NTH), args, MOE_SMF * sizeof(float), 0);
}

std::vector<int64_t> info() {
  int d = 0, n = 0, om = 0, oe = 0;
  cudaGetDevice(&d);
  cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
  cudaFuncSetAttribute(moe_step, cudaFuncAttributeMaxDynamicSharedMemorySize, MOE_SMF * sizeof(float));
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&om, mamba_step, NTH, 0);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&oe, moe_step, NTH, MOE_SMF * sizeof(float));
  cudaFuncAttributes a, b;
  cudaFuncGetAttributes(&a, mamba_step);
  cudaFuncGetAttributes(&b, moe_step);
  return {(int64_t)n, (int64_t)om, (int64_t)oe, (int64_t)a.numRegs, (int64_t)a.localSizeBytes,
          (int64_t)b.numRegs, (int64_t)b.localSizeBytes};
}

std::string err(int64_t e) { return std::string(cudaGetErrorString((cudaError_t)e)); }
"""

CPP_SRC = r"""
#include <vector>
#include <string>
#include <cstdint>
int64_t launch_mamba(std::vector<int64_t> pt, std::vector<double> fv, int64_t pref, int64_t reps, int64_t grid);
int64_t launch_moe(std::vector<int64_t> pt, std::vector<double> fv, int64_t pref, int64_t reps, int64_t grid);
std::vector<int64_t> info();
std::string err(int64_t e);
"""


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=2400, memory=65536)
def run():
    import glob
    import json
    import time

    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from torch.utils import cpp_extension

    dev, bf = "cuda", torch.bfloat16
    cfg = json.load(open(os.path.join(REPO_DIR, "config.json")))
    HID = cfg["hidden_size"]
    NH, HP, NS, NG = (cfg["mamba_num_heads"], cfg["mamba_head_dim"], cfg["mamba_state_dim"],
                      cfg["mamba_num_groups"])
    DIN = NH * HP
    NCONV = DIN + 2 * NG * NS
    LAT, FF = cfg["moe_latent_size"], cfg["moe_intermediate_size"]
    SFF = FF * cfg["n_shared_experts"]
    NE, TOPK = cfg["n_routed_experts"], cfg["num_experts_per_tok"]
    SCALE = float(cfg["routed_scaling_factor"])
    EPS, GN_EPS = float(cfg["rms_norm_eps"]), 1e-5
    pat = cfg["hybrid_override_pattern"]
    assert all(pat[L] == "M" for L in MAMBA_LAYERS) and all(pat[L] == "E" for L in MOE_LAYERS)

    idx = {}
    for sh in sorted(glob.glob(os.path.join(REPO_DIR, "*.safetensors"))):
        with safe_open(sh, "pt", device="cpu") as f:
            for k in f.keys():
                idx[k] = sh
    _open = {}

    def get(name):
        assert name in idx, "missing weight %s (near: %s)" % (
            name, sorted(k for k in idx if k.startswith(name.rsplit(".", 2)[0]))[:8])
        if idx[name] not in _open:
            _open[idx[name]] = safe_open(idx[name], "pt", device="cpu")
        return _open[idx[name]].get_tensor(name)

    defs = dict(HID=HID, DIN=DIN, NH=NH, HP=HP, NS=NS, NG=NG, LAT=LAT, FF=FF, SFF=SFF, NE=NE,
                TOPK=TOPK)
    flags = ["-O3", "-gencode=arch=compute_90,code=sm_90", "-lineinfo", "-std=c++17"]
    flags += ["-DMK_%s=%d" % (k, v) for k, v in defs.items()]
    t0 = time.time()
    ext = cpp_extension.load_inline(name="eka_layers_v3", cpp_sources=CPP_SRC,
                                    cuda_sources=CUDA_SRC,
                                    functions=["launch_mamba", "launch_moe", "info", "err"],
                                    extra_cuda_cflags=flags, extra_cflags=["-O3"])
    nsm, om, oe, mr, ms, er, es = ext.info()
    gm, ge = nsm * om, nsm * oe
    print("built in %.0f s | %d SMs | mamba grid %d (%d regs, %d B spill) | moe grid %d"
          " (%d regs, %d B spill)" % (time.time() - t0, nsm, gm, mr, ms, ge, er, es))
    assert om >= 1 and oe >= 1

    a = torch.ones(512 * 1024 ** 2, dtype=bf, device=dev)
    b = torch.empty_like(a)
    for _ in range(3):
        b.copy_(a)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    e0.record()
    for _ in range(20):
        b.copy_(a)
    e1.record()
    torch.cuda.synchronize()
    BW = 2.0 * a.numel() * 2 * 20 / (e0.elapsed_time(e1) / 1000.0) / 1e9
    del a, b
    emb_w = get("model.embedding.word_embeddings.weight").to(dev, bf)
    print("copy bandwidth %.0f GB/s" % BW)

    def time_us(fn, n):
        with torch.no_grad():
            for _ in range(10):
                fn()
            torch.cuda.synchronize()
            e0.record()
            for _ in range(n):
                fn()
            e1.record()
            torch.cuda.synchronize()
        return 1000.0 * e0.elapsed_time(e1) / n

    def inputs(L):
        g = torch.Generator().manual_seed(100 + L)
        return torch.randint(1000, emb_w.shape[0] - 1000, (STEPS,), generator=g).tolist()

    def cos_rel(k, r):
        k, r = k.float(), r.float()
        return (float(F.cosine_similarity(k, r, dim=0)),
                float((k - r).abs().max() / r.abs().max().clamp_min(1e-6)))

    SUMMARY = []
    # ============================================================== Mamba-2 v2
    for L in MAMBA_LAYERS:
        pre = "model.decoder.layers.%d.mixer." % L
        W = dict(ln=get(pre + "in_proj.layer_norm_weight").to(dev, bf).contiguous(),
                 w_in=torch.cat([get(pre + "in_proj.weight." + s) for s in "z x B C dt".split()],
                                0).to(dev, bf).contiguous(),
                 conv_w=torch.cat([get(pre + "conv1d.weight." + s).reshape(-1, 4)
                                   for s in "x B C".split()], 0).to(dev, bf).contiguous(),
                 conv_b=torch.cat([get(pre + "conv1d.bias." + s) for s in "x B C".split()],
                                  0).to(dev, bf).contiguous(),
                 A=(-torch.exp(get(pre + "A_log").float())).to(dev).contiguous(),
                 D=get(pre + "D").float().to(dev).contiguous(),
                 dt_bias=get(pre + "dt_bias").float().to(dev).contiguous(),
                 gn=get(pre + "norm.weight").to(dev, bf).contiguous(),
                 w_out=get(pre + "out_proj.weight").to(dev, bf).contiguous())

        def mamba_ref(h, conv_st, ssm_st):
            hf = h.float()
            xn = (hf * torch.rsqrt(hf.pow(2).mean() + EPS) * W["ln"].float()).to(bf)
            z, xbc, dt = F.linear(xn.view(1, -1), W["w_in"]).view(-1).split([DIN, NCONV, NH])
            conv_st.copy_(torch.cat([conv_st[:, 1:], xbc.view(-1, 1)], 1))
            xbc = F.silu((conv_st.float() * W["conv_w"].float()).sum(-1) + W["conv_b"].float()).to(bf)
            x, Bm, Cm = xbc.split([DIN, NG * NS, NG * NS])
            dt = F.softplus(dt.float() + W["dt_bias"])
            xh = x.float().view(NH, HP)
            Bg = Bm.float().view(NG, NS).repeat_interleave(NH // NG, 0)
            Cg = Cm.float().view(NG, NS).repeat_interleave(NH // NG, 0)
            s = ssm_st.float() * torch.exp(dt * W["A"]).view(NH, 1, 1) \
                + (Bg * dt.view(NH, 1)).view(NH, 1, NS) * xh.view(NH, HP, 1)
            ssm_st.copy_(s.to(ssm_st.dtype))
            y = ((s * Cg.view(NH, 1, NS)).sum(-1) + xh * W["D"].view(NH, 1)).to(bf).view(-1)
            g = (y.float() * F.silu(z.float())).view(NG, -1)
            g = g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + GN_EPS)
            out = F.linear((g.view(-1) * W["gn"].float()).to(bf).view(1, -1), W["w_out"]).view(-1)
            return (h + out).to(bf)

        conv_k = torch.zeros(NCONV, 4, dtype=bf, device=dev)
        ssm_k = torch.zeros(NH, HP, NS, dtype=bf, device=dev)
        conv_r, ssm_r = conv_k.clone(), ssm_k.clone()
        h_in, h_out = torch.zeros(HID, dtype=bf, device=dev), torch.zeros(HID, dtype=bf, device=dev)
        bufs = [torch.zeros(DIN, dtype=bf, device=dev), torch.zeros(NCONV, dtype=bf, device=dev),
                torch.zeros(NH, dtype=torch.float32, device=dev), torch.zeros(DIN, dtype=bf, device=dev)]
        PT = [W[k].data_ptr() for k in ("ln", "w_in", "conv_w", "conv_b", "A", "D", "dt_bias",
                                        "gn", "w_out")]
        PT += [h_in.data_ptr(), h_out.data_ptr(), conv_k.data_ptr(), ssm_k.data_ptr()]
        PT += [t.data_ptr() for t in bufs]

        def kmamba(pref, reps=1):
            e = ext.launch_mamba(PT, [EPS, GN_EPS], int(pref), int(reps), gm)
            if e != 0:
                raise RuntimeError("mamba launch failed: " + ext.err(e))

        worst = (1.0, 0.0)
        with torch.no_grad():
            for tk in inputs(L):
                h = emb_w[tk].contiguous()
                h_in.copy_(h)
                kmamba(True)
                ref = mamba_ref(h, conv_r, ssm_r)
                torch.cuda.synchronize()
                c, r = cos_rel(h_out, ref)
                worst = (min(worst[0], c), max(worst[1], r))
        sc, _ = cos_rel(ssm_k.flatten(), ssm_r.flatten())
        nbytes = (W["w_in"].numel() + W["w_out"].numel()) * 2 + ssm_k.numel() * 2 * 2
        fl = 1e6 * nbytes / (BW * 1e9)
        t_on, t_off = time_us(lambda: kmamba(True), TIME_STEPS), time_us(lambda: kmamba(False), TIME_STEPS)
        t_in = time_us(lambda: kmamba(False, TIME_STEPS), 3) / TIME_STEPS
        print("=" * 78)
        print("MAMBA v3 layer %d | %d steps worst cos %.6f rel %.2e | state cos %.6f"
              % (L, STEPS, worst[0], worst[1], sc))
        print("  one launch per step: %.1f us (prefetch) / %.1f us (no prefetch) | %d steps in ONE"
              " launch: %.1f us/step | floor %.1f us | v1 was 46.0 us per launch"
              % (t_on, t_off, TIME_STEPS, t_in, fl))
        SUMMARY.append(("mamba", L, worst[0], t_on, t_off, t_in, fl))
        if worst[0] < CANARY_MIN_COS:
            raise SystemExit("Mamba layer %d failed the canary" % L)
        W = None

    # ============================================================== latent MoE
    for L in MOE_LAYERS:
        pre = "model.decoder.layers.%d." % L
        m = pre + "mlp."
        t0 = time.time()
        W = dict(ln=get(pre + "pre_mlp_layernorm.weight").to(dev, bf).contiguous(),
                 router=get(m + "router.weight").float().to(dev).contiguous(),
                 bias=get(m + "router.e_score_correction_bias").float().to(dev).contiguous(),
                 lat1=get(m + "fc1_latent_proj.weight").to(dev, bf).contiguous(),
                 n1=get(m + "fc1_latent_norm.weight").to(dev, bf).contiguous(),
                 n2=get(m + "fc2_latent_norm.weight").to(dev, bf).contiguous(),
                 lat2=get(m + "fc2_latent_proj.weight").to(dev, bf).contiguous(),
                 sg=get(m + "shared_experts.linear_fc1.gate_proj.weight").to(dev, bf).contiguous(),
                 su=get(m + "shared_experts.linear_fc1.up_proj.weight").to(dev, bf).contiguous(),
                 sd=get(m + "shared_experts.linear_fc2.weight").to(dev, bf).contiguous())
        W["eg"] = torch.stack([get(m + "experts.%d.linear_fc1.gate_proj.weight" % e)
                               for e in range(NE)]).to(dev, bf).contiguous()
        W["eu"] = torch.stack([get(m + "experts.%d.linear_fc1.up_proj.weight" % e)
                               for e in range(NE)]).to(dev, bf).contiguous()
        W["ed"] = torch.stack([get(m + "experts.%d.linear_fc2.weight" % e)
                               for e in range(NE)]).to(dev, bf).contiguous()
        assert W["router"].shape == (NE, HID) and W["lat1"].shape == (LAT, HID)
        assert W["sg"].shape == (SFF, HID) and W["sd"].shape == (HID, SFF)
        assert W["eg"].shape == (NE, FF, LAT) and W["ed"].shape == (NE, LAT, FF)
        print("=" * 78)
        print("MoE layer %d loaded in %.0f s (experts %s)" % (L, time.time() - t0,
                                                           tuple(W["eg"].shape)))

        def rms(x, w):
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean() + EPS) * w.float()).to(bf)

        def moe_ref(h):
            xn = rms(h, W["ln"])
            logits = F.linear(xn.float().view(1, -1), W["router"]).view(-1)
            sc = torch.sigmoid(logits)
            ids = torch.topk(sc + W["bias"], TOPK, sorted=True).indices
            w = sc[ids]
            w = w / (w.sum() + 1e-20) * SCALE
            lat = rms(F.linear(xn.view(1, -1), W["lat1"]).view(-1), W["n1"])
            acc = torch.zeros(LAT, dtype=torch.float32, device=dev)
            for k in range(TOPK):
                e = int(ids[k])
                g = F.linear(lat.view(1, -1), W["eg"][e]).view(-1)
                u = F.linear(lat.view(1, -1), W["eu"][e]).view(-1)
                a = (F.silu(g.float()) * u.float() * w[k]).to(bf)
                acc += F.linear(a.view(1, -1), W["ed"][e]).view(-1).float()
            routed = F.linear(rms(acc.to(bf), W["n2"]).view(1, -1), W["lat2"]).view(-1)
            sa = (F.silu(F.linear(xn.view(1, -1), W["sg"]).float())
                  * F.linear(xn.view(1, -1), W["su"]).float()).to(bf)
            sh = F.linear(sa, W["sd"]).view(-1)
            y = (routed.float() + sh.float()).to(bf)
            return (h + y).to(bf), ids.tolist()

        h_in, h_out = torch.zeros(HID, dtype=bf, device=dev), torch.zeros(HID, dtype=bf, device=dev)
        logits = torch.zeros(NE, dtype=torch.float32, device=dev)
        lat_raw = torch.zeros(LAT, dtype=bf, device=dev)
        act_sh = torch.zeros(SFF, dtype=bf, device=dev)
        sh_out = torch.zeros(HID, dtype=bf, device=dev)
        act_e = torch.zeros(TOPK * FF, dtype=bf, device=dev)
        part_e = torch.zeros(TOPK * LAT, dtype=torch.float32, device=dev)
        dbg = torch.zeros(TOPK, dtype=torch.int32, device=dev)
        PT = [W[k].data_ptr() for k in ("ln", "router", "bias", "lat1", "n1", "n2", "lat2",
                                        "sg", "su", "sd", "eg", "eu", "ed")]
        PT += [h_in.data_ptr(), h_out.data_ptr(), logits.data_ptr(), lat_raw.data_ptr(),
               act_sh.data_ptr(), sh_out.data_ptr(), act_e.data_ptr(), part_e.data_ptr(),
               dbg.data_ptr()]

        def kmoe(pref, reps=1):
            e = ext.launch_moe(PT, [EPS, SCALE], int(pref), int(reps), ge)
            if e != 0:
                raise RuntimeError("moe launch failed: " + ext.err(e))

        worst, idmis = (1.0, 0.0), 0
        with torch.no_grad():
            for tk in inputs(L):
                h = emb_w[tk].contiguous()
                h_in.copy_(h)
                kmoe(True)
                ref, rids = moe_ref(h)
                torch.cuda.synchronize()
                c, r = cos_rel(h_out, ref)
                worst = (min(worst[0], c), max(worst[1], r))
                idmis += int(dbg.tolist() != rids)
        used = TOPK * (2 * FF * LAT + LAT * FF)
        nbytes = (W["router"].numel() * 4 + (W["lat1"].numel() + W["lat2"].numel()
                  + W["sg"].numel() + W["su"].numel() + W["sd"].numel() + used) * 2)
        fl = 1e6 * nbytes / (BW * 1e9)
        t_on, t_off = time_us(lambda: kmoe(True), TIME_STEPS), time_us(lambda: kmoe(False), TIME_STEPS)
        t_in = time_us(lambda: kmoe(False, TIME_STEPS), 3) / TIME_STEPS
        t_ref = time_us(lambda: moe_ref(h_in), 20)
        print("MoE layer %d | %d steps worst cos %.6f rel %.2e | expert choice differs from the"
              " reference on %d of %d steps" % (L, STEPS, worst[0], worst[1], idmis, STEPS))
        print("  one launch per step: %.1f us (prefetch) / %.1f us (no prefetch) | %d steps in ONE"
              " launch: %.1f us/step | PyTorch eager %.0f us | floor %.1f us (%.1f MB)"
              % (t_on, t_off, TIME_STEPS, t_in, t_ref, fl, nbytes / 1e6))
        SUMMARY.append(("moe", L, worst[0], t_on, t_off, t_in, fl))
        if worst[0] < CANARY_MIN_COS:
            raise SystemExit("MoE layer %d failed the canary" % L)
        W = None
        torch.cuda.empty_cache()

    print("=" * 78)
    print("%-6s %5s %10s %11s %11s %12s %9s %13s" % ("kind", "layer", "worst cos", "us/launch",
                                                    "us +pref", "us in-launch", "floor us",
                                                    "in-launch/fl"))
    for k, L, c, ton, toff, tin, fl in SUMMARY:
        print("%-6s %5d %10.6f %11.1f %11.1f %12.1f %9.1f %13.2f"
              % (k, L, c, toff, ton, tin, fl, tin / fl))
    mam = [s for s in SUMMARY if s[0] == "mamba"]
    moe = [s for s in SUMMARY if s[0] == "moe"]
    if mam and moe:
        per_tok = 23 * sum(s[5] for s in mam) / len(mam) + 23 * sum(s[5] for s in moe) / len(moe)
        fl_tok = 23 * sum(s[6] for s in mam) / len(mam) + 23 * sum(s[6] for s in moe) / len(moe)
        print("23 Mamba + 23 MoE layers, in-launch: %.2f ms/token (floor %.2f) -- vLLM's whole"
              " model at batch 1 is 4.54 ms" % (per_tok / 1000, fl_tok / 1000))


@app.local_entrypoint()
def main():
    run.remote()
