"""eka_mk_v7.py -- EKA-1 batch-1 megakernel, v6 plus 8-bit weights (W8).

v7 (KDA task kda_eka/docs/draft.md): the v6 profile is bound by global-load latency and the overhead fixes are spent,
so v7 cuts bytes. W8 stores every big 2-D weight (Mamba in/out, MoE latent projections, shared and routed experts, all
MLA projections, lm_head) as int8 rows with a per-row fp32 scale in a 16-byte trailer after each row; routers,
norms, conv and SSM vectors, the embedding and all activations stay as they are. The GEMV unpacks 4 int8 per
32-bit word with one byte-permute into a float's mantissa and one subtract (no I2F), and applies the row scale once
after the warp sum. Variants with W8 must come after the bf16 ones: the weights are quantized in place between them,
so both are timed in the same container. Earlier evidence (eka_quant_lmhead_run1.log): int8 per-output-channel RTN of
the same matrices keeps 97.07% per-token greedy agreement with the bf16 model.

v6 notes:

eka_mk_v5.py's per-stage profile showed every stage costs ~10 us more than its bytes/bandwidth,
and only ~2 us of that is the barrier itself. The rest is each block's prologue (reading the
input vector from L2 in ~10 dependent 2-byte round trips), the first DRAM round trip of the next
weights, and waiting for the slowest block. Variants, each one change on top of the last:

  v5c  control: atomic sense barrier, fused MLA q path, tail split (best of v5)
  v6a  + VEC: input staging / norms / attention chunk loads as 16-byte loads all issued first;
         attention merge as two independent passes instead of a dependent online chain
  v6b  + FUZZY: the barrier is split into arrive (bump one monotonic counter) and wait
         (spin until it reaches the next multiple of the grid size)
  v6c  + PRE: between arrive and wait each warp cp.async's the first chunks of its next weight
         rows into shared memory (no registers held), so weight traffic overlaps the wait

Run from this folder:   modal run eka_mk_v6.py
"""
import os

import modal

PROMPT_LEN = 1024
GEN_LEN = 1024
MAXPOS = 2112
VARIANTS = {
    "v5c": dict(MINB=2, CBAR=1, FUZZY=0, VEC=0, PRE=0, TAIL=1, MLAF=1),
    "v6a": dict(MINB=2, CBAR=1, FUZZY=0, VEC=1, PRE=0, TAIL=1, MLAF=1),
    "v6b": dict(MINB=2, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1),
    "v6c": dict(MINB=2, CBAR=1, FUZZY=1, VEC=1, PRE=1, TAIL=1, MLAF=1),
    # idea 2: cross-layer expert prediction + L2 prefetch of the predicted experts' gate/up rows
    # (XPFB bytes per matrix per expert), optionally with streaming weights marked L2 evict-first (EVF)
    "x1": dict(MINB=2, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, XPF=1, XPFB=1 << 20),
    "x2": dict(MINB=2, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, XPF=1, XPFB=2 << 20),
    "x4": dict(MINB=2, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, XPF=1, XPFB=4 << 20),
    "x2e": dict(MINB=2, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, XPF=1, XPFB=2 << 20, EVF=1),
    "e": dict(MINB=2, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1),
    # GEMV rows round-robin over blocks (equal bytes per block), on top of e
    "r": dict(MINB=2, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, RR=1),
    # e with the per-block streamed-bytes counter (diagnostic only; costs speed)
    "ew": dict(MINB=2, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, WPROF=1),
    "rw": dict(MINB=2, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, RR=1, WPROF=1),
    # on top of e: MoE expert gate/up and down in one stage (4 -> 3 stages; down weights transposed, atomics)
    "m": dict(MINB=2, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, MOEF=1),
    # on top of e: MLA attention over the whole grid, merge + W_UV in one stage (6 -> 5 stages)
    "a": dict(MINB=2, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, MLAS=1),
    "ma": dict(MINB=2, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, MOEF=1, MLAS=1),
    "map": dict(MINB=2, CBAR=1, FUZZY=1, VEC=1, PRE=1, TAIL=1, MLAF=1, EVF=1, MOEF=1, MLAS=1),
    # v7: a with 8-bit weights (int8 rows + per-row fp32 scale)
    "aq": dict(MINB=2, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, MLAS=1, W8=1),
    # aq + lane-rotated x reads (no shared-memory bank conflicts in the int8 GEMV)
    "aqr": dict(MINB=2, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, MLAS=1, W8=1, ROT=1),
    # aqr + all of a row's loads issued before the math
    "aqrl": dict(MINB=2, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, MLAS=1, W8=1, ROT=1, LD2=1),
    # aqrl at one block per SM (128 registers per thread, half the warps)
    "aqrl1": dict(MINB=1, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, MLAS=1, W8=1, ROT=1, LD2=1),
    # aqrl1 + per-warp cp.async row ring, primed across every barrier (loads stream through the wait and the norm)
    "aqc": dict(MINB=1, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, MLAS=1, W8=1, ROT=1, LD2=1, CPQ=1),
    # aqrl1 + 2-4 rows per warp loaded together (gate+up pairs and neighbouring rows)
    "aqm": dict(MINB=1, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, MLAS=1, W8=1, ROT=1, LD2=1, MR=1),
    # aqrl1 + norm fixes: Mamba gated-norm sums formed in the scan; MoE routing overlapped with the shared down GEMV
    "aqn": dict(MINB=1, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, MLAS=1, W8=1, ROT=1, LD2=1, NFX=1),
    # aqn + MOEF in W8: expert gate/up and down in one stage (MoE 4 -> 3 stages; int8 transposed down rows, scales
    # applied at the block flush)
    "aqnm": dict(MINB=1, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, MLAS=1, W8=1, ROT=1, LD2=1, NFX=1,
                 MOEF=1),
    # aqn with the routed experts in int4 (groups of 64, fp32 scales; W4A16 as the Muse Spark entry's NVFP4 path)
    "aqn4": dict(MINB=1, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, MLAS=1, W8=1, ROT=1, LD2=1, NFX=1,
                 W4E=1),
    # aqn + TMA bulk L2 prefetch of each warp's next PFD rows, and of its first rows of the next GEMV before barriers
    "aqp2": dict(MINB=1, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, MLAS=1, W8=1, ROT=1, LD2=1, NFX=1,
                 BPF=1, PFD=2, PRD=3, LPF=2),
    "aqp4": dict(MINB=1, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, MLAS=1, W8=1, ROT=1, LD2=1, NFX=1,
                 BPF=1, PFD=4, PRD=5, LPF=4),
    # gemv_bench: the GEMV loop is already at its standalone limit; what is left is a ~5 us ramp per GEMV. Only the
    # cross-barrier part of BPF: each warp's first PRD rows of the next GEMV requested into L2 before the barrier,
    # no prefetch inside the loop; lm_head keeps its 2-ahead prefetch (LPF)
    "aqb1": dict(MINB=1, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, MLAS=1, W8=1, ROT=1, LD2=1, NFX=1,
                 BPF=1, PFD=0, PRD=1, LPF=2),
    "aqb3": dict(MINB=1, CBAR=1, FUZZY=1, VEC=1, PRE=0, TAIL=1, MLAF=1, EVF=1, MLAS=1, W8=1, ROT=1, LD2=1, NFX=1,
                 BPF=1, PFD=0, PRD=3, LPF=2),
}
FLAG_DEFAULTS = dict(XPF=0, XPFB=0, EVF=0, RR=0, WPROF=0, MOEF=0, MLAS=0, W8=0, ROT=0, LD2=0, CPQ=0, MR=0, NFX=0,
                     BPF=0, PFD=0, PRD=0, LPF=0, W4E=0)
STAGES = {"M": ["in_proj", "scan", "out_proj"],
          "E": ["shGU+router+L1", "shD+expGU", "expD", "L2"],
          "Ef": ["shGU+router+L1", "shD+expGU+expD", "L2"],
          "*s": ["qkv_down", "q_fused", "attn", "merge+v_up", "o_proj"],
          "*": ["qkv_down", "q_up", "absorb", "attn", "merge", "v_up", "o_proj"],
          "*f": ["qkv_down", "q_fused", "attn", "merge", "v_up", "o_proj"]}

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
REPO_DIR = "/vol/repo"
OUT_DIR = "/vol/out"
mk_image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
            .pip_install("torch", index_url="https://download.pytorch.org/whl/cu129")
            .pip_install("ninja", "numpy", "safetensors")
            .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "9.0"}))
app = modal.App("eka1-mk-v7")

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
#define PFL 4                                   // prefetched 16-byte chunks per lane (split over NR rows)
#define PFB (NWARP * PFL * 32 * 16)             // prefetch bytes per block
#define NEG_INF __int_as_float(0xff800000)
#define SMF (AH * KVR + AH * ROPE + ACH * KST + (ACH * CST) / 2 + 64)
// CPQ (v7): per-warp ring of CPQ_D row slots for the W8 GEMV, filled with cp.async (one 16-byte copy per lane per
// chunk, no registers held); a row is at most 4,096 int8 + its 16-byte scale trailer
#define CPQ_D 2
#define CPQ_SLOT 4112
#define CPQB (NWARP * CPQ_D * CPQ_SLOT)
#define SMB (SMF * 4 + (MK_PRE ? PFB : 0) + (MK_CPQ ? CPQB : 0))   // dynamic smem: activations [+ prefetch | ring]
typedef __nv_bfloat16 bf16;
// ---- weight storage (v7). W8: each row is K int8 then a 16-byte trailer whose first 4 bytes are the row's fp32 scale
#if MK_W8
typedef int8_t wq;
#define WPAD 16
#else
typedef bf16 wq;
#define WPAD 0
#endif
#define CE (16 / (int)sizeof(wq))               // weights per 16-byte chunk
static_assert(!MK_W8 || (!MK_PRE && !MK_XPF), "W8: the prefetch and expert-prefetch paths read bf16 rows");
static_assert(!MK_CPQ || (MK_W8 && !MK_PRE && !MK_RR), "CPQ: the ring holds W8 rows and replaces PRE");
static_assert(!MK_BPF || (!MK_PRE && !MK_CPQ && !MK_RR && !MK_MR), "BPF: L2 bulk prefetch replaces PRE / CPQ");
static_assert(!MK_MR || (MK_W8 && MK_ROT && !MK_RR && !MK_CPQ && MK_NH * MK_HP <= 4096 && MK_AH * MK_VD <= 4096),
              "MR: W8 rotated rows of at most 4,096 weights (8 loads per lane)");
static_assert(!MK_CPQ || (MK_HID + 16 <= CPQ_SLOT && MK_NH * MK_HP + 16 <= CPQ_SLOT && MK_AH * MK_VD + 16 <= CPQ_SLOT &&
                          MK_SFF + 16 <= CPQ_SLOT), "CPQ: a row must fit one ring slot");
static_assert(MK_HID % 16 == 0 && (MK_NH * MK_HP) % 16 == 0 && MK_LAT % 16 == 0 && MK_FF % 16 == 0 && MK_SFF % 16 == 0 &&
              MK_QLR % 16 == 0 && MK_NOPE % 16 == 0 && MK_KVR % 16 == 0 && (MK_AH * MK_VD) % 16 == 0,
              "every weight row length must be a whole number of 16-byte chunks");
__device__ __forceinline__ const wq* wrow(const void* base, size_t r, int K) {
  return reinterpret_cast<const wq*>(reinterpret_cast<const char*>(base) + r * ((size_t)K * sizeof(wq) + WPAD));
}
// W4E (v7): routed experts as int4 (W4A16): a row is K/2 bytes of nibbles (weight 2m low, 2m+1 high nibble of byte m,
// stored as q + 8) then K/64 fp32 group scales, padded to 16 bytes
#define RB4(K) ((((K) / 2 + (K) / 16) + 15) / 16 * 16)
__device__ __forceinline__ const unsigned char* wrow4(const void* base, size_t r, int K) {
  return reinterpret_cast<const unsigned char*>(base) + r * (size_t)RB4(K);
}
static_assert(!MK_W4E || (MK_W8 && !MK_MOEF && MK_LAT % 64 == 0 && MK_FF % 64 == 0 && MK_LAT <= 2048 && MK_FF <= 2048),
              "W4E: W8 trunk, int4 expert rows of <= 2,048 weights in groups of 64");
extern __shared__ __align__(16) float dsm[];
// ---- per-block stage breakdown (only on the profiled step; thread 0 of every block):
//      [stage][block][0 released into the stage | 1 first GEMV starts | 2 last GEMV ends |
//                     3 arrives at the barrier (atomic) | 4 starts waiting | 5 weight bytes this block streamed]
//      (FUZZY barrier only); [MAXSTG-1][block][0] = the block's SM id
#define MAXSTG 256
#define NSLOT2 6
__shared__ int g_stg;            // stage index within the profiled step, -1 otherwise
__shared__ int g_gfirst;         // the first GEMV of this stage has been stamped
__shared__ long long* g_ts2;
__shared__ unsigned g_work;      // weight bytes streamed by this block in the current stage (profiled step only)
__device__ __forceinline__ long long gclk() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return (long long)t;
}
#define STG_STAMP(k) do { if (threadIdx.x == 0 && g_stg >= 0 && g_stg < MAXSTG) \
    g_ts2[((size_t)g_stg * gridDim.x + blockIdx.x) * NSLOT2 + (k)] = gclk(); } while (0)
// at the arrival (whole block done with the stage): store and reset the block's streamed bytes
#define STG_WORK() do { if (threadIdx.x == 0 && g_stg >= 0 && g_stg < MAXSTG) { \
    g_ts2[((size_t)g_stg * gridDim.x + blockIdx.x) * NSLOT2 + 5] = (long long)g_work; g_work = 0u; } } while (0)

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
#define F_E_NRT 34      // next MoE layer's router weight (0 for the last MoE layer)
#define F_E_NBIAS 35    // next MoE layer's correction bias
#define F_E_EDT 36      // routed experts' down weights transposed, [NE][FF][LAT] (MOEF only, else 0)
#define NF 37

static_assert(NS == 128 && GS == NTH && NH % NG == 0 && NE == 128 && TOPK <= 32, "layout");
static_assert(SMF >= TOPK * FF + 64 && SMF >= DIN && SMF >= AH * VD && SMF >= AH * KVR, "smem");
static_assert(!MK_MOEF || (SMF >= 3 * LAT + SFF + 128 && LAT % 8 == 0), "MOEF smem: latent, act_sh, 2 accumulators, 128 acts");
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
__device__ __forceinline__ void unpack8(const uint4& u, float* f) {
  const float2 a = u2f2(u.x), b = u2f2(u.y), c = u2f2(u.z), d = u2f2(u.w);
  f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y; f[4] = c.x; f[5] = c.y; f[6] = d.x; f[7] = d.y;
}
// VEC: every thread issues all its 16-byte L2 loads first (one round trip instead of ~n/NTH)
template <int N>
__device__ __forceinline__ void rmsN(const bf16* src, const bf16* w, float* dst, float eps, float* red) {
#if MK_VEC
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
#else
  rms_to_smem(src, w, dst, N, eps, red);
#endif
}
// copy N bf16 activations (written by other blocks) into fp32 smem; caller syncs
template <int N>
__device__ __forceinline__ void stageN(const bf16* src, float* dst) {
#if MK_VEC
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
#else
  for (int i = threadIdx.x; i < N; i += NTH) dst[i] = ldb(src + i);
#endif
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
#if MK_EVF
// streaming weights are read once per step: mark them L2 evict-first so they do not push out prefetched experts
__device__ __forceinline__ uint4 ldw(const uint4* p) {
  uint4 r;
  unsigned long long pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
  return r;
}
__device__ __forceinline__ unsigned ldw32(const unsigned* p) {
  unsigned r;
  unsigned long long pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol));
  return r;
}
#else
#define ldw(p) __ldg(p)
#define ldw32(p) __ldg(p)
#endif
__device__ __forceinline__ void pf_l2_last(const void* p) {
  asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p));
}
__device__ __forceinline__ float dot_bf(const bf16* __restrict__ w, const float* __restrict__ xs,
                                       int k0, int k1, int lane) {
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  float a0 = 0.f, a1 = 0.f;
  #pragma unroll 8
  for (int c = (k0 >> 3) + lane; c < (k1 >> 3); c += 32) fma8(ldw(w4 + c), xs + c * 8, a0, a1);
  return warp_sum(a0 + a1);
}
#if MK_W8
// 4 int8 in one word -> 4 floats: flip the sign bit (b + 128 in 0..255), drop the byte into the mantissa of 2^23
// with one byte-permute, subtract 2^23 + 128 (exact)
__device__ __forceinline__ void fma4q(unsigned w, const float4& x, float& a0, float& a1) {
  const unsigned v = w ^ 0x80808080u;
  const float f0 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7540)) - 8388736.f;
  const float f1 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7541)) - 8388736.f;
  const float f2 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7542)) - 8388736.f;
  const float f3 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7543)) - 8388736.f;
  a0 = fmaf(f0, x.x, a0); a1 = fmaf(f1, x.y, a1);
  a0 = fmaf(f2, x.z, a0); a1 = fmaf(f3, x.w, a1);
}
#if MK_ROT
// Lane-rotated: lanes read 64-byte x slices, so the 4 float4 reads of neighbouring lanes collide 16-way on the banks
// (64 wavefronts per 512 weights caps the GEMV near 8 weights/clk/SM, ~2.1 TB/s of int8). Each lane starts at float4
// r = (c >> 1) & 3 (constant per lane, since c steps by 32), which spreads every 8 lanes over all 32 banks; the
// weight words are rotated the same way with two conditional swaps.
__device__ __forceinline__ void fma16q(const uint4& u, const float* x, int r, float& a0, float& a1) {
  const float4* x4 = reinterpret_cast<const float4*>(x);
  uint4 v = u;
  if (r & 1) v = make_uint4(v.y, v.z, v.w, v.x);
  if (r & 2) v = make_uint4(v.z, v.w, v.x, v.y);
  fma4q(v.x, x4[r], a0, a1); fma4q(v.y, x4[(r + 1) & 3], a0, a1);
  fma4q(v.z, x4[(r + 2) & 3], a0, a1); fma4q(v.w, x4[(r + 3) & 3], a0, a1);
}
#else
__device__ __forceinline__ void fma16q(const uint4& u, const float* x, int, float& a0, float& a1) {
  const float4* x4 = reinterpret_cast<const float4*>(x);
  fma4q(u.x, x4[0], a0, a1); fma4q(u.y, x4[1], a0, a1);
  fma4q(u.z, x4[2], a0, a1); fma4q(u.w, x4[3], a0, a1);
}
#endif
#endif
#if MK_W4E
// one int4 expert row (whole row: experts always run one row per warp) with xs. Lane chunk c = 32 weights = 8 x
// float4 of x; lanes start at float4 (lane & 7) so every 8 lanes cover all 32 banks. Nibble -> float by OR-ing it
// into the mantissa of 2^23 and subtracting 2^23 + 8; the group-64 scale multiplies each chunk's partial sum.
__device__ __forceinline__ float dot_w4(const unsigned char* row, const float* __restrict__ xs, int k0, int k1,
                                       int lane, int K) {
  if (k0 != 0 || k1 != K) __trap();
  const uint4* w4 = reinterpret_cast<const uint4*>(row);
  const float* sc = reinterpret_cast<const float*>(row + K / 2);
  const int nch = K >> 5, r = lane & 7;
  constexpr int MAXI = 2;
  uint4 u[MAXI];
  float s[MAXI];
  #pragma unroll
  for (int i = 0; i < MAXI; ++i) {
    const int c = lane + 32 * i;
    if (c < nch) { u[i] = ldw(w4 + c); s[i] = __ldg(sc + (c >> 1)); }
  }
  float acc = 0.f;
  #pragma unroll
  for (int i = 0; i < MAXI; ++i) {
    const int c = lane + 32 * i;
    if (c < nch) {
      const float4* x4 = reinterpret_cast<const float4*>(xs + c * 32);
      float a0 = 0.f, a1 = 0.f;
      #pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const int j = (jj + r) & 7, h = j >> 1;
        const unsigned wd = h == 0 ? u[i].x : (h == 1 ? u[i].y : (h == 2 ? u[i].z : u[i].w));
        const unsigned v = wd >> ((j & 1) * 16);
        const float4 x = x4[j];
        const float f0 = __uint_as_float(0x4B000000u | (v & 0xFu)) - 8388616.f;
        const float f1 = __uint_as_float(0x4B000000u | ((v >> 4) & 0xFu)) - 8388616.f;
        const float f2 = __uint_as_float(0x4B000000u | ((v >> 8) & 0xFu)) - 8388616.f;
        const float f3 = __uint_as_float(0x4B000000u | ((v >> 12) & 0xFu)) - 8388616.f;
        a0 = fmaf(f0, x.x, a0); a1 = fmaf(f1, x.y, a1);
        a0 = fmaf(f2, x.z, a0); a1 = fmaf(f3, x.w, a1);
      }
      acc = fmaf(a0 + a1, s[i], acc);
    }
  }
  return warp_sum(acc);
}
#endif
// dot of one stored weight row (K weights) with xs over [k0, k1); in W8 the row scale is applied here
__device__ __forceinline__ float dot_w(const wq* __restrict__ w, const float* __restrict__ xs,
                                      int k0, int k1, int lane, int K) {
#if MK_W8
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  float a0 = 0.f, a1 = 0.f;
  const int r = (((k0 >> 4) + lane) >> 1) & 3;
#if MK_LD2
  // two phases: every 16-byte load of this lane's share of the row is issued before any arithmetic (rows here are
  // at most 4,096 weights = 8 loads per lane), so a row's whole DRAM latency is paid once
  constexpr int MAXI = 8;
  const int c0 = (k0 >> 4) + lane, ce = k1 >> 4;
  if (ce - (k0 >> 4) <= 32 * MAXI) {
    uint4 u[MAXI];
    #pragma unroll
    for (int i = 0; i < MAXI; ++i) if (c0 + 32 * i < ce) u[i] = ldw(w4 + c0 + 32 * i);
    #pragma unroll
    for (int i = 0; i < MAXI; ++i) if (c0 + 32 * i < ce) fma16q(u[i], xs + (c0 + 32 * i) * 16, r, a0, a1);
  } else
#endif
  {
  #pragma unroll 8
  for (int c = (k0 >> 4) + lane; c < (k1 >> 4); c += 32) fma16q(ldw(w4 + c), xs + c * 16, r, a0, a1);
  }
  const float s = __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(w) + K));
  return warp_sum(a0 + a1) * s;
#else
  return dot_bf(w, xs, k0, k1, lane);
#endif
}
// ---- split (fuzzy) barrier: arrive early, wait late; one monotonic counter per launch
__shared__ unsigned* g_barp;   // set at kernel start
__shared__ unsigned g_epoch;   // thread 0's running target
__shared__ int g_arr;          // thread 0: already arrived for the coming wait
__device__ __forceinline__ unsigned ld_acq(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void fz_arrive() {
  __syncthreads();
  if (threadIdx.x == 0 && !g_arr) { STG_STAMP(3); STG_WORK(); __threadfence(); atomicAdd(g_barp, 1u); g_arr = 1; }
}
__device__ __forceinline__ void fz_wait() {
  __syncthreads();
  if (threadIdx.x == 0) {
    STG_STAMP(4);
    if (!g_arr) { STG_STAMP(3); STG_WORK(); __threadfence(); atomicAdd(g_barp, 1u); }
    g_arr = 0;
    g_epoch += gridDim.x;
    while (ld_acq(g_barp) < g_epoch) { }
    __threadfence();
  }
  __syncthreads();
}

// ---- weight prefetch into shared memory (cp.async: no registers held across the wait)
__device__ __forceinline__ uint4* pf_base() {
  return reinterpret_cast<uint4*>(dsm + SMF) + (threadIdx.x >> 5) * (PFL * 32);
}
__device__ __forceinline__ void cp16(void* s, const void* g) {
  const unsigned sa = (unsigned)__cvta_generic_to_shared(s);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_all;" ::: "memory"); }
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }
// BPF (v7): one thread asks the TMA unit to pull a whole weight row (16-byte aligned, multiple of 16 bytes) into L2;
// no registers, no shared memory, nothing to wait for. The warp's own loads of that row later hit L2.
__device__ __forceinline__ void pf_bulk(const void* p, unsigned bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ char* cpq_base() {
  return reinterpret_cast<char*>(dsm + SMF) + (threadIdx.x >> 5) * (CPQ_D * CPQ_SLOT);
}

// dot_bf whose first PJ chunks per lane were prefetched into this warp's smem slot pv[PJ][32]
template <int PJ>
__device__ __forceinline__ float dot_bf_pre(const bf16* __restrict__ w, const float* __restrict__ xs,
                                           int k0, int k1, int lane, const uint4* pv) {
  cp_wait();
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  float a0 = 0.f, a1 = 0.f;
  const int cend = k1 >> 3;
  int c = (k0 >> 3) + lane;
  #pragma unroll
  for (int i = 0; i < PJ; ++i)
    if (c + 32 * i < cend) fma8(pv[i * 32 + lane], xs + (c + 32 * i) * 8, a0, a1);
  c += 32 * PJ;
  #pragma unroll 8
  for (; c < cend; c += 32) fma8(ldw(w4 + c), xs + c * 8, a0, a1);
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
    if (R * s > GW || K % (CE * s) != 0 || K / s < 256) break;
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

struct Pre { const void* tag; };

#if MK_CPQ
// copy ring item q (row q / NR, matrix q % NR of this warp's row list r0 + gw + i * GW) into slot q % CPQ_D; one
// commit group per item, empty past the end, so cp.async.wait_group 1 always means "the oldest item has landed"
template <int NR, class RP>
__device__ __forceinline__ void cpq_issue(char* ring, int q, int N, int r0, int gw, int GW, const RP& rp, int K,
                                          int lane) {
  if (q < N) {
    const char* src = reinterpret_cast<const char*>(rp.w(r0 + gw + (q / NR) * GW, q % NR));
    char* dst = ring + (q % CPQ_D) * CPQ_SLOT;
    const int CH = K / 16 + 1;                               // the row's chunks + the scale trailer
    for (int c = lane; c < CH; c += 32) cp16(dst + c * 16, src + c * 16);
  }
  cp_commit();
}
#endif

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
// called right before a barrier: (FUZZY) arrive, then start this warp's first rows of the next
// GEMV streaming into shared memory, then the barrier only waits
template <int NR, class RP>
__device__ __forceinline__ void prime(Pre& p, const RP& rp, int R, int K) {
#if MK_PRE
#if MK_FUZZY
  fz_arrive();
#endif
  constexpr int PJ = PFL / NR;
  const int lane = threadIdx.x & 31;
  const int GW = gridDim.x * NWARP, gw = blockIdx.x * NWARP + (threadIdx.x >> 5);
  cp_wait();
  int row, k0, k1;
  if (!first_task(R, K, GW, gw, row, k0, k1)) { p.tag = nullptr; return; }
  uint4* pf = pf_base();
  #pragma unroll
  for (int j = 0; j < NR; ++j) {
    const uint4* w4 = reinterpret_cast<const uint4*>(rp.w(row, j));
    #pragma unroll
    for (int i = 0; i < PJ; ++i) {
      const int c = (k0 >> 3) + lane + 32 * i;
      if (c < (k1 >> 3)) cp16(pf + (j * PJ + i) * 32 + lane, w4 + c);
    }
  }
  cp_commit();
  p.tag = rp.w(row, 0);
#elif MK_CPQ
  // arrive, then start this warp's first CPQ_D ring items of the next GEMV, then the barrier only waits: the
  // weights stream during the wait and during the next stage's norm / prologue
#if MK_FUZZY
  fz_arrive();
#endif
  const int lane = threadIdx.x & 31;
  const int GW = gridDim.x * NWARP, gw = blockIdx.x * NWARP + (threadIdx.x >> 5);
  if (p.tag) cp_wait();                                      // an earlier prime nobody consumed: drain it
  p.tag = nullptr;
  int row, k0, k1;
  if (!first_task(R, K, GW, gw, row, k0, k1) || k1 - k0 != K) return;
  const int Rf = full_rows(R, GW);
  const int r1 = Rf > 0 ? Rf : R;
  const int n = (r1 - gw + GW - 1) / GW;
  char* ring = cpq_base();
  #pragma unroll
  for (int q = 0; q < CPQ_D; ++q) cpq_issue<NR>(ring, q, n * NR, 0, gw, GW, rp, K, lane);
  p.tag = rp.w(gw, 0);
#elif MK_BPF
  // arrive, then ask for this warp's first PFD + 1 rows (or k-slice) of the next GEMV in L2, then the barrier waits
#if MK_FUZZY
  fz_arrive();
#endif
  const int lane = threadIdx.x & 31;
  const int GW = gridDim.x * NWARP, gw = blockIdx.x * NWARP + (threadIdx.x >> 5);
  int row, k0, k1;
  if (lane == 0 && first_task(R, K, GW, gw, row, k0, k1)) {
    if (k1 - k0 == K) {
      for (int d = 0; d < MK_PRD; ++d)
        if (row + d * GW < R) {
          #pragma unroll
          for (int j = 0; j < NR; ++j) pf_bulk(rp.w(row + d * GW, j), (unsigned)(K * sizeof(wq) + WPAD));
        }
    } else {
      #pragma unroll
      for (int j = 0; j < NR; ++j)
        pf_bulk(reinterpret_cast<const char*>(rp.w(row, j)) + k0 * sizeof(wq), (unsigned)((k1 - k0) * sizeof(wq)));
    }
  }
#endif
}

#if MK_MR
// MR (v7): M weight rows per warp at once (P = M / NR of the warp's rows, each with its NR matrices): every 16-byte
// load of all M rows is issued before any arithmetic, so M rows' DRAM latency overlaps; MAXI = loads per lane per row
template <int NR, int M, int MAXI, class RP, class EP>
__device__ __forceinline__ void gemv_mr(int r0, int r1, int K, const float* xs, const RP& rp, const EP& ep) {
  constexpr int P = M / NR;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int GW = gridDim.x * NWARP, gw = blockIdx.x * NWARP + warp;
  const int n = (gw < r1 - r0) ? (r1 - r0 - gw + GW - 1) / GW : 0;
  const int ce = K >> 4, rr = (lane >> 1) & 3;
  for (int i = 0; i < n; i += P) {
    const uint4* wp[M];
    const float* xp[M];
    bool v[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
      const int ii = i + m / NR;
      v[m] = ii < n;
      const int row = r0 + gw + (v[m] ? ii : i) * GW;
      wp[m] = reinterpret_cast<const uint4*>(rp.w(row, m % NR));
      xp[m] = xs + rp.xo(row);
    }
    uint4 u[M][MAXI];
    #pragma unroll
    for (int k = 0; k < MAXI; ++k) {
      const int c = lane + 32 * k;
      #pragma unroll
      for (int m = 0; m < M; ++m) if (v[m] && c < ce) u[m][k] = ldw(wp[m] + c);
    }
    float sc[M], d[M];
    #pragma unroll
    for (int m = 0; m < M; ++m)
      sc[m] = v[m] ? __ldg(reinterpret_cast<const float*>(reinterpret_cast<const char*>(wp[m]) + K)) : 0.f;
    #pragma unroll
    for (int m = 0; m < M; ++m) {
      float a0 = 0.f, a1 = 0.f;
      #pragma unroll
      for (int k = 0; k < MAXI; ++k) {
        const int c = lane + 32 * k;
        if (v[m] && c < ce) fma16q(u[m][k], xp[m] + c * 16, rr, a0, a1);
      }
      d[m] = warp_sum(a0 + a1) * sc[m];
    }
    if (lane == 0) {
      #pragma unroll
      for (int p = 0; p < P; ++p) if (v[p * NR]) ep(r0 + gw + (i + p) * GW, d + p * NR);
    }
  }
}
#endif

#if MK_CPQ
// one-row-per-warp W8 GEMV through the ring: while item q is multiplied, items q+1 .. q+CPQ_D-1 are in flight
template <int NR, class RP, class EP>
__device__ __forceinline__ void gemv_pipe(int r0, int r1, int K, const float* xs, const RP& rp, const EP& ep,
                                          Pre* pre) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int GW = gridDim.x * NWARP, gw = blockIdx.x * NWARP + warp;
  const int n = (gw < r1 - r0) ? (r1 - r0 - gw + GW - 1) / GW : 0;
  const int N = n * NR;
  char* ring = cpq_base();
  const bool primed = pre && pre->tag && n > 0 && pre->tag == rp.w(r0 + gw, 0);
  if (pre && pre->tag && !primed) cp_wait();
  if (pre) pre->tag = nullptr;
  if (!primed) {
    #pragma unroll
    for (int q = 0; q < CPQ_D; ++q) cpq_issue<NR>(ring, q, N, r0, gw, GW, rp, K, lane);
  }
  const int r = (lane >> 1) & 3;
  float acc[NR];
  for (int q = 0; q < N; ++q) {
    cp_wait1();
    __syncwarp();
    const int i = q / NR, j = q % NR;
    const int row = r0 + gw + i * GW;
    const char* slot = ring + (q % CPQ_D) * CPQ_SLOT;
    const uint4* s4 = reinterpret_cast<const uint4*>(slot);
    const float* x = xs + rp.xo(row);
    float a0 = 0.f, a1 = 0.f;
    #pragma unroll 8
    for (int c = lane; c < (K >> 4); c += 32) fma16q(s4[c], x + c * 16, r, a0, a1);
    const float d = warp_sum(a0 + a1) * *reinterpret_cast<const float*>(slot + K);
    if (j == 0) acc[0] = d; else acc[NR - 1] = d;
    __syncwarp();                                            // every lane is done with the slot before it refills
    cpq_issue<NR>(ring, q + CPQ_D, N, r0, gw, GW, rp, K, lane);
    if (j == NR - 1 && lane == 0) ep(row, acc);
  }
}
#endif

template <int NR, bool WF32, class RP, class EP>
__device__ __forceinline__ void gemv_range(int r0, int r1, int S, int K, const float* xs, const RP& rp,
                                           const EP& ep, float* part, Pre* pre) {
#if MK_CPQ
  if constexpr (!WF32) {
    if (S == 1) { gemv_pipe<NR>(r0, r1, K, xs, rp, ep, pre); return; }
  }
#endif
#if MK_MR
  if constexpr (!WF32) {
    if (S == 1) {                                            // <= 64 registers of loads in flight per lane
      const int ch = ((K >> 4) + 31) >> 5;
      if (ch <= 2) gemv_mr<NR, 4, 2>(r0, r1, K, xs, rp, ep);
      else if (ch <= 4) gemv_mr<NR, 4, 4>(r0, r1, K, xs, rp, ep);
      else gemv_mr<NR, 2, 8>(r0, r1, K, xs, rp, ep);
      return;
    }
  }
#endif
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int GW = gridDim.x * NWARP;
  const int T = (r1 - r0) * S, kl = K / S;
  bool first = true;
#if MK_RR
  // rows go round-robin over BLOCKS (row i -> block (i + off) % G; the S warps of a row stay in one block), so every
  // block streams the same bytes +- one row; off (from the GEMV's shape) puts each GEMV's leftover rows on different
  // blocks, so the several GEMVs of one stage do not pile their remainders onto the same blocks
  const int G = gridDim.x, nrow = r1 - r0, slots = G * (NWARP / S);
  const int off = (int)(((unsigned)nrow * 37u + (unsigned)K * 11u + (unsigned)NR * 5u) % (unsigned)G);
  const int bpos = (blockIdx.x + G - off) % G;
  const int niter = (nrow + slots - 1) / slots;
  for (int it = 0; it < niter; ++it) {
    const int idx = it * slots + (warp / S) * G + bpos;
    const bool ok = idx < nrow;
    const int row = r0 + (ok ? idx : 0), k0 = (warp % S) * kl;
#else
  for (int base = blockIdx.x * NWARP; base < T; base += GW) {
    const int task = base + warp;
    const bool ok = task < T;
    const int row = r0 + task / S, k0 = (task % S) * kl;
#endif
    bool usep = false;
#if MK_BPF && MK_PFD > 0
    if constexpr (!WF32) {
      // keep this warp's next PFD tasks requested in L2: all of them at its first task, then one more per task
      if (lane == 0) {
        for (int d = first ? 1 : MK_PFD; d <= MK_PFD; ++d) {
          const int t2 = task + d * GW;
          if (t2 < T) {
            const int rw = r0 + t2 / S, kk = (t2 % S) * kl;
            #pragma unroll
            for (int j = 0; j < NR; ++j)
              pf_bulk(reinterpret_cast<const char*>(rp.w(rw, j)) + kk * sizeof(wq),
                      (unsigned)(kl * sizeof(wq) + (S == 1 ? WPAD : 0)));
          }
        }
      }
    }
#endif
#if MK_PRE
    if constexpr (!WF32) usep = first && pre && ok && pre->tag == rp.w(row, 0);
#endif
    float acc[NR];
    #pragma unroll
    for (int j = 0; j < NR; ++j) {
      acc[j] = 0.f;
      if (ok) {
        if constexpr (WF32) {
          acc[j] = dot_f32(reinterpret_cast<const float*>(rp.w(row, j)), xs + rp.xo(row), k0, k0 + kl, lane);
        } else {
#if MK_PRE
          if (usep) acc[j] = dot_bf_pre<PFL / NR>(reinterpret_cast<const bf16*>(rp.w(row, j)), xs + rp.xo(row), k0, k0 + kl, lane,
                                                 pf_base() + j * (PFL / NR) * 32);
          else
#endif
#if MK_W4E
          if constexpr (RP::Q4)
            acc[j] = dot_w4(reinterpret_cast<const unsigned char*>(rp.w(row, j)), xs + rp.xo(row), k0, k0 + kl, lane, K);
          else
#endif
          acc[j] = dot_w(reinterpret_cast<const wq*>(rp.w(row, j)), xs + rp.xo(row), k0, k0 + kl, lane, K);
        }
      }
    }
    first = false;
#if MK_WPROF
    if (lane == 0 && ok && g_stg >= 0) atomicAdd(&g_work, (unsigned)(kl * NR * (WF32 ? 4 : 2)));
#endif
    if (S > 1) {
      if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < NR; ++j) part[warp * NR + j] = acc[j];
      }
      __syncthreads();
      if (ok && (warp % S) == 0 && lane == 0) {
        #pragma unroll
        for (int j = 0; j < NR; ++j) {
          float s = 0.f;
          for (int q = 0; q < S; ++q) s += part[(warp + q) * NR + j];
          acc[j] = s;
        }
        ep(row, acc);
      }
      __syncthreads();
    } else if (ok && lane == 0) {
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
  if (threadIdx.x == 0 && g_stg >= 0 && !g_gfirst) { STG_STAMP(1); g_gfirst = 1; }
  if (Rf > 0) gemv_range<NR, WF32>(0, Rf, 1, K, xs, rp, ep, part, pre);
  if (R > Rf) gemv_range<NR, WF32>(Rf, R, RP::Q4 ? 1 : pick_split(R - Rf, K, GW), K, xs, rp, ep, part,
                                   Rf > 0 ? nullptr : pre);       // int4 rows are never split across warps
  STG_STAMP(2);
}

// ------------------------------------------------------------------ functors
struct PlainRows { const void* base; int K; int esz;          // esz 4: fp32 rows (routers), else stored weights
  static constexpr bool Q4 = false;
  __device__ __forceinline__ const void* w(int row, int) const {
    if (esz == 4) return reinterpret_cast<const char*>(base) + (size_t)row * K * 4;
    return wrow(base, row, K); }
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
struct PairRows { const void* g; const void* u; int K;
  static constexpr bool Q4 = false;
  __device__ __forceinline__ const void* w(int row, int j) const { return wrow(j ? u : g, row, K); }
  __device__ __forceinline__ int xo(int) const { return 0; } };
struct SwiGLUEpi { bf16* y;
  __device__ __forceinline__ void operator()(int row, const float* a) const {
    y[row] = f2b(silu(rndb(a[0])) * rndb(a[1])); } };
struct ExpertPairRows { const void* g; const void* u; const int* ids;
  static constexpr bool Q4 = MK_W4E;
  __device__ __forceinline__ const void* w(int row, int j) const {
#if MK_W4E
    return wrow4(j ? u : g, (size_t)ids[row / FF] * FF + row % FF, LAT);
#else
    return wrow(j ? u : g, (size_t)ids[row / FF] * FF + row % FF, LAT);
#endif
  }
  __device__ __forceinline__ int xo(int) const { return 0; } };
struct ExpertActEpi { bf16* y; const float* wts;
  __device__ __forceinline__ void operator()(int row, const float* a) const {
    y[row] = f2b(silu(rndb(a[0])) * rndb(a[1]) * wts[row / FF]); } };
struct ExpertDownRows { const void* d; const int* ids;
  static constexpr bool Q4 = MK_W4E;
  __device__ __forceinline__ const void* w(int row, int) const {
#if MK_W4E
    return wrow4(d, (size_t)ids[row / LAT] * LAT + row % LAT, FF);
#else
    return wrow(d, (size_t)ids[row / LAT] * LAT + row % LAT, FF);
#endif
  }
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
struct HeadRows { const void* base; int K; int per;
  static constexpr bool Q4 = false;
  __device__ __forceinline__ const void* w(int row, int) const { return wrow(base, row, K); }
  __device__ __forceinline__ int xo(int row) const { return (row / per) * K; } };
struct VupRows { const void* kvb;
  static constexpr bool Q4 = false;
  __device__ __forceinline__ const void* w(int row, int) const {
    return wrow(kvb, (size_t)(row / VD) * (NOPE + VD) + NOPE + row % VD, KVR); }
  __device__ __forceinline__ int xo(int row) const { return (row / VD) * KVR; } };

// ------------------------------------------------------------------ params, barrier
struct KP {
  const long long* L;
  const bf16* embed; const bf16* fnorm; const void* lmhead;
  const bf16* cosT; const bf16* sinT;
  bf16* x;
  bf16* zbuf; bf16* xbc; float* dtb; bf16* ybuf;
  float* logits; bf16* lat_raw; bf16* act_sh; bf16* sh_out; bf16* act_e; float* part_e;
  bf16* qkva; bf16* qnope; bf16* qpe; bf16* qlat; float* qper;
  float* apm; float* apl; float* apo; bf16* outlat; bf16* vout;
  float* bval; int* bidx;
  const int* forced; int* out; int* tok;
  long long* ts; long long* tss; unsigned* bar; float* nlogits; long long* ts2;
  float* gss; float* vbuf;                        // NFX: 2 x NG group sums of squares, DIN gated values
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
#if MK_FUZZY
  fz_wait();
#elif MK_CBAR
  gbar(P.bar, P.bar + 1);
#else
  grid.sync();
#endif
  if (threadIdx.x == 0 && g_tsn >= 0) P.tss[g_tsn++] = gtime();
  if (threadIdx.x == 0 && g_stg >= 0) { ++g_stg; g_gfirst = 0; }
  STG_STAMP(0);
}

#define LP(f, T) reinterpret_cast<T>(L[(f)])
#define PREP ((MK_PRE || MK_CPQ || MK_BPF) ? &pre : (Pre*)nullptr)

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
                                            float* part, Pre& pre, cg::grid_group& grid, int mamc) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gw = blockIdx.x * NWARP + warp, GW = gridDim.x * NWARP;
  __shared__ float gred[NG][NWARP];
  __shared__ float grs[NG];
  rmsN<HID>(P.x, LP(F_LN, const bf16*), xs, P.eps, red);
  gemv<1, false>(NIN, HID, xs, PlainRows{LP(F_M_IN, const void*), HID, 2},
                 MambaInEpi{P.zbuf, LP(F_M_CST, bf16*), LP(F_M_CW, const bf16*), LP(F_M_CB, const bf16*),
                            P.xbc, LP(F_M_DTB, const float*), P.dtb}, part, PREP);
  gsync(P, grid);
  const float* A = LP(F_M_A, const float*);
  const float* Dp = LP(F_M_D, const float*);
  bf16* sst = LP(F_M_SST, bf16*);
#if MK_NFX
  // NFX: the scan also forms the gated value v = y * silu(z) (fp32, from the bf16-rounded y as before) and each
  // norm group's sum of v^2 (block partials in shared memory, one global atomic per block and group), so out_proj
  // only rescales. Two sum buffers alternate by Mamba layer (counter over the launch); block 0 zeroes the other
  // one, whose last reader (the previous Mamba layer's out_proj) is several barriers back.
  __shared__ float bgs[NG];
  float* gss = P.gss + (mamc & 1) * NG;
  if (tid < NG) bgs[tid] = 0.f;
  if (blockIdx.x == 0 && tid < NG) P.gss[((mamc + 1) & 1) * NG + tid] = 0.f;
  __syncthreads();
#endif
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
#if MK_NFX
    if (lane == 0) {
      const bf16 yb = f2b(y + xv * Dp[h]);
      P.ybuf[hp] = yb;
      const float z = ldb(P.zbuf + hp);
      const float v = b2f(yb) * (z / (1.f + expf(-z)));
      P.vbuf[hp] = v;
      atomicAdd(&bgs[hp / GS], v * v);
    }
#else
    if (lane == 0) P.ybuf[hp] = f2b(y + xv * Dp[h]);
#endif
  }
#if MK_NFX
  __syncthreads();
  if (tid < NG && bgs[tid] != 0.f) atomicAdd(gss + tid, bgs[tid]);
#endif
  prime<1>(pre, PlainRows{LP(F_M_OUT, const void*), DIN, 2}, HID, DIN);
  gsync(P, grid);
  const bf16* gn = LP(F_M_GN, const bf16*);
#if MK_NFX
  {
    const float* gs = P.gss + (mamc & 1) * NG;
    float vv[NG], ss[NG];
    #pragma unroll
    for (int g = 0; g < NG; ++g) { vv[g] = __ldcg(P.vbuf + g * GS + tid); ss[g] = __ldcg(gs + g); }
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
      const int i = g * GS + tid;
      xs[i] = rndb(vv[g] * rsqrtf(ss[g] / (float)GS + P.gn_eps) * b2f(gn[i]));
    }
    __syncthreads();
  }
#else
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
#endif
  gemv<1, false>(HID, DIN, xs, PlainRows{LP(F_M_OUT, const void*), DIN, 2}, ResidEpi{P.x}, part, PREP);
}

// idea 2: the experts this MoE layer is PREDICTED to use (from the previous MoE layer's input through this
// layer's router), set in the previous MoE layer's stage B; every block holds its own copy
__shared__ int g_pvalid;
__shared__ int g_pids[TOPK];

// top-6 by score + correction bias (ids only), warp-wide, from fp32 router logits in global memory
__device__ __forceinline__ void topk_ids(const float* logits, const float* bias, int lane, int* out) {
  float ch[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int e = lane * 4 + j;
    ch[j] = 1.f / (1.f + expf(-__ldcg(logits + e))) + bias[e];
  }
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
    #pragma unroll
    for (int j = 0; j < 4; ++j) if (lane * 4 + j == bi) ch[j] = NEG_INF;
    if (lane == 0) out[k] = bi;
  }
}

// routing (warp 0 of every block): top-TOPK experts by sigmoid score + correction bias, weights renormalised and
// scaled; reads the router logits the previous stage wrote
__device__ __forceinline__ void moe_route(const KP& P, const long long* L, int lane, int* ids, float* wts) {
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
#if MK_XPF
  if (LP(F_E_NRT, const void*) != nullptr) {
    topk_ids(P.nlogits, LP(F_E_NBIAS, const float*), lane, g_pids);
    if (lane == 0) g_pvalid = 1;
  } else if (lane == 0) {
    g_pvalid = 0;
  }
#endif
}
__device__ __forceinline__ void moe_layer(const KP& P, const long long* L, float* sm, float* red,
                                          float* part, Pre& pre, cg::grid_group& grid, int moec) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ int ids[TOPK];
  __shared__ float wts[TOPK];
#if MK_XPF
  // prefetch the first XPFB bytes of each predicted expert's gate and up matrices into L2 (kept: evict_last);
  // stage B of this layer reads them, while stage A streams the shared expert, router and latent projection
  if (g_pvalid) {
    const char* eg = reinterpret_cast<const char*>(LP(F_E_EG, const bf16*));
    const char* eu = reinterpret_cast<const char*>(LP(F_E_EU, const bf16*));
    const size_t gt = (size_t)blockIdx.x * NTH + tid, GT = (size_t)gridDim.x * NTH;
    #pragma unroll 1
    for (int e = 0; e < TOPK; ++e) {
      const size_t base = (size_t)g_pids[e] * FF * LAT * 2;
      for (size_t o = gt * 128; o < (size_t)MK_XPFB; o += GT * 128) {
        pf_l2_last(eg + base + o);
        pf_l2_last(eu + base + o);
      }
    }
  }
#endif
  rmsN<HID>(P.x, LP(F_LN, const bf16*), sm, P.eps, red);
  gemv<2, false>(SFF, HID, sm, PairRows{LP(F_E_SG, const bf16*), LP(F_E_SU, const bf16*), HID},
                 SwiGLUEpi{P.act_sh}, part, PREP);
  gemv<1, true>(NE, HID, sm, PlainRows{LP(F_E_RT, const void*), HID, 4}, F32Epi{P.logits}, part, nullptr);
#if MK_XPF
  // the NEXT MoE layer's router on this layer's normed input: its top-6 is that layer's prediction
  if (LP(F_E_NRT, const void*) != nullptr)
    gemv<1, true>(NE, HID, sm, PlainRows{LP(F_E_NRT, const void*), HID, 4}, F32Epi{P.nlogits}, part, nullptr);
#endif
  gemv<1, false>(LAT, HID, sm, PlainRows{LP(F_E_L1, const void*), HID, 2}, StoreEpi{P.lat_raw}, part, nullptr);
  prime<1>(pre, PlainRows{LP(F_E_SD, const void*), SFF, 2}, HID, SFF);
  gsync(P, grid);
#if !MK_NFX
  if (warp == 0) moe_route(P, L, lane, ids, wts);
  rmsN<LAT>(P.lat_raw, LP(F_E_N1, const bf16*), sm, P.eps, red);
  stageN<SFF>(P.act_sh, sm + LAT);
  __syncthreads();
  gemv<1, false>(HID, SFF, sm + LAT, PlainRows{LP(F_E_SD, const void*), SFF, 2}, StoreEpi{P.sh_out}, part, PREP);
#else
  // NFX: the norm and staging first; then warp 0 routes while the other warps already run the shared expert's
  // down projection (it does not need the expert ids); the ids are published by the barrier after it
  rmsN<LAT>(P.lat_raw, LP(F_E_N1, const bf16*), sm, P.eps, red);
  stageN<SFF>(P.act_sh, sm + LAT);
  __syncthreads();
  if (warp == 0) moe_route(P, L, lane, ids, wts);
  gemv<1, false>(HID, SFF, sm + LAT, PlainRows{LP(F_E_SD, const void*), SFF, 2}, StoreEpi{P.sh_out}, part, PREP);
  __syncthreads();
#endif
#if 0
  {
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
#if MK_XPF
    if (LP(F_E_NRT, const void*) != nullptr) {
      topk_ids(P.nlogits, LP(F_E_NBIAS, const float*), lane, g_pids);
      if (lane == 0) g_pvalid = 1;
    } else if (lane == 0) {
      g_pvalid = 0;
    }
#endif
  }
#endif
#if MK_MOEF
  // B (fused with the old stage C, so one barrier fewer): block b owns a contiguous slice [f0, f1) of the TOPK*FF
  // expert rows (at most two experts). Each warp computes act[f] = silu(g.x) * (u.x) * w for its rows and at once
  // adds act[f] * EDT[e][f][:] (down weights stored transposed, so this is one contiguous row) into the block's
  // per-expert fp32 accumulator in smem, kept as even/odd halves so the shared atomics are conflict-free. The block
  // then adds its accumulator into the per-expert fp32 sums in global memory; stage D rounds each expert's sum to
  // bf16 exactly as PartEpi did. Sums alternate between two buffers; stage D zeroes the other one.
  {
    const int R = TOPK * FF, G = gridDim.x;
    const int f0 = (int)(((long long)R * blockIdx.x) / G), f1 = (int)(((long long)R * (blockIdx.x + 1)) / G);
    const int kb = f0 / FF;
    constexpr int C8 = LAT / 8;                                     // 16-byte chunks per down row
    float* acc = sm + LAT + SFF;                                    // [2 experts][8 planes][C8]: element 8c+j at j*C8+c
    float* av = acc + 2 * LAT;                                      // act value of each of the block's rows
    for (int i = tid; i < 2 * LAT; i += NTH) acc[i] = 0.f;
    if (threadIdx.x == 0 && g_stg >= 0 && !g_gfirst) { STG_STAMP(1); g_gfirst = 1; }
    const void* eg = LP(F_E_EG, const void*);
    const void* eu = LP(F_E_EU, const void*);
    // phase 1: gate/up dots for the block's rows (same access pattern as the old expGU GEMV)
    for (int f = f0 + warp; f < f1; f += NWARP) {
      const int k = f / FF;
      const size_t ro = (size_t)ids[k] * FF + (f % FF);
      const float g = dot_w(wrow(eg, ro, LAT), sm, 0, LAT, lane, LAT);
      const float u = dot_w(wrow(eu, ro, LAT), sm, 0, LAT, lane, LAT);
      if (lane == 0) av[f - f0] = rndb(silu(rndb(g)) * rndb(u) * wts[k]);
    }
    __syncthreads();
#if MK_W8
    // W8 phase 2: EDT is int8 [NE][FF][LAT] followed by fp32 scales [NE][LAT] (one per output element: the original
    // down matrix's per-row scale), so the block accumulates unscaled a * q and the flush applies the scale.
    // Element 16c+j of a row sits at plane j: acc[j * C16 + c] (shared atomics stay conflict-free).
    constexpr int C16 = LAT / 16;
    const int8_t* edt = LP(F_E_EDT, const int8_t*);
    const float* eds = reinterpret_cast<const float*>(edt + (size_t)NE * FF * LAT);
    for (int f = f0 + warp; f < f1; f += NWARP) {
      const int k = f / FF;
      const uint4* d4 = reinterpret_cast<const uint4*>(edt + ((size_t)ids[k] * FF + (f % FF)) * LAT);
      const float a = av[f - f0];
      float* ak = acc + (k - kb) * LAT;
      constexpr int NI = (C16 + 31) / 32;
      uint4 w[NI];
      #pragma unroll
      for (int i = 0; i < NI; ++i) {
        const int c = lane + 32 * i;
        w[i] = (c < C16) ? ldw(d4 + c) : make_uint4(0u, 0u, 0u, 0u);
      }
      #pragma unroll
      for (int i = 0; i < NI; ++i) {
        const int c = lane + 32 * i;
        if (c < C16) {
          const unsigned ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            const unsigned v = ws[q] ^ 0x80808080u;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
              const float x = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7540 + b)) - 8388736.f;
              atomicAdd(ak + (q * 4 + b) * C16 + c, a * x);
            }
          }
        }
      }
    }
    __syncthreads();
    STG_STAMP(2);
    float* pe = P.part_e + (moec & 1) * TOPK * LAT;
    const int nk = (f1 - 1) / FF - kb + 1;
    for (int i = tid; i < nk * LAT; i += NTH) {
      const int kk = i / LAT, r = i % LAT;
      atomicAdd(pe + (kb + kk) * LAT + r, acc[kk * LAT + (r & 15) * C16 + (r >> 4)] * eds[(size_t)ids[kb + kk] * LAT + r]);
    }
#else
    const bf16* edt = LP(F_E_EDT, const bf16*);
    // phase 2: stream the transposed down rows with 16-byte loads, all issued before the accumulation
    for (int f = f0 + warp; f < f1; f += NWARP) {
      const int k = f / FF;
      const uint4* d4 = reinterpret_cast<const uint4*>(edt + ((size_t)ids[k] * FF + (f % FF)) * LAT);
      const float a = av[f - f0];
      float* ak = acc + (k - kb) * LAT;
      constexpr int NI = (C8 + 31) / 32;
      uint4 w[NI];
      #pragma unroll
      for (int i = 0; i < NI; ++i) {
        const int c = lane + 32 * i;
        w[i] = (c < C8) ? ldw(d4 + c) : make_uint4(0u, 0u, 0u, 0u);
      }
      #pragma unroll
      for (int i = 0; i < NI; ++i) {
        const int c = lane + 32 * i;
        if (c < C8) {
          float x[8];
          unpack8(w[i], x);
          #pragma unroll
          for (int j = 0; j < 8; ++j) atomicAdd(ak + j * C8 + c, a * x[j]);
        }
      }
    }
    __syncthreads();
    STG_STAMP(2);
    float* pe = P.part_e + (moec & 1) * TOPK * LAT;
    const int nk = (f1 - 1) / FF - kb + 1;
    for (int i = tid; i < nk * LAT; i += NTH) {
      const int kk = i / LAT, r = i % LAT;
      atomicAdd(pe + (kb + kk) * LAT + r, acc[kk * LAT + (r & 7) * C8 + (r >> 3)]);
    }
#endif
  }
  gsync(P, grid);
  {
    const float* pe = P.part_e + (moec & 1) * TOPK * LAT;
    float* pz = P.part_e + ((moec + 1) & 1) * TOPK * LAT;
    for (int i = blockIdx.x * NTH + tid; i < TOPK * LAT; i += gridDim.x * NTH) pz[i] = 0.f;
    float ss = 0.f;
    for (int r = tid; r < LAT; r += NTH) {
      float s = 0.f;
      for (int k = 0; k < TOPK; ++k) s += rndb(__ldcg(pe + k * LAT + r));
      const float vv = rndb(s);
      sm[r] = vv;
      ss += vv * vv;
    }
#else
  gemv<2, false>(TOPK * FF, LAT, sm, ExpertPairRows{LP(F_E_EG, const bf16*), LP(F_E_EU, const bf16*), ids},
                 ExpertActEpi{P.act_e, wts}, part, nullptr);
  prime<1>(pre, ExpertDownRows{LP(F_E_ED, const bf16*), ids}, TOPK * LAT, FF);
  gsync(P, grid);
  stageN<TOPK * FF>(P.act_e, sm);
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
#endif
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
  rmsN<HID>(P.x, LP(F_LN, const bf16*), sm, P.eps, red);
  gemv<1, false>(QLR + KVR + ROPE, HID, sm, PlainRows{LP(F_A_QKVA, const void*), HID, 2},
                 StoreEpi{P.qkva}, part, PREP);
#if MK_MLAF
  prime<1>(pre, PlainRows{LP(F_A_MQ, const void*), QLR, 2}, AH * KVR + AH * ROPE, QLR);
#else
  prime<1>(pre, PlainRows{LP(F_A_QB, const void*), QLR, 2}, AH * QHD, QLR);
#endif
  gsync(P, grid);
  // B: q_layernorm then q (fused: straight to q_lat), block 0 writes this position's cache
  rmsN<QLR>(P.qkva, LP(F_A_QN, const bf16*), sm, 1e-6f, red);
  if (blockIdx.x == 0) {
    float* cn = sm + QLR;
    rmsN<KVR>(P.qkva + QLR, LP(F_A_KVN, const bf16*), cn, 1e-6f, red);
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
  stageN<AH * NOPE>(P.qnope, sm);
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
#if MK_MLAS
  static_assert(MK_MLAF && MK_VEC && NTH == 2 * KVR, "MLAS needs the fused q path, VEC staging and NTH == 2*KVR");
  // D: attention spread over the whole grid. A work item is (32-position chunk, group of HPI heads), one head per
  // warp; HPI is the smallest power of two that still fits all items in one wave of blocks, so far more blocks
  // share the work than the one-chunk-per-block layout (34 busy blocks at 1k context)
  {
    const int T = pos + 1, nitem = (T + ACH - 1) / ACH, G = gridDim.x;
    int HPI = NWARP;
    while (HPI > 1 && nitem * (AH / (HPI / 2)) <= G) HPI >>= 1;
    const int NGR = AH / HPI, nwork = nitem * NGR;
    float* Ql = sm;
    float* Qp = Ql + AH * KVR;
    float* Ks = Qp + AH * ROPE;
    bf16* Cs = reinterpret_cast<bf16*>(Ks + ACH * KST);
    for (int wk = blockIdx.x; wk < nwork; wk += G) {
      const int item = wk / NGR, h0 = (wk % NGR) * HPI;
      const int t0 = item * ACH, n = min(ACH, T - t0);
      __syncthreads();
      for (int i = tid; i < HPI * KVR / 8; i += NTH) {
        float f[8];
        unpack8(__ldcg(reinterpret_cast<const uint4*>(P.qlat + (size_t)h0 * KVR) + i), f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) Ql[i * 8 + k] = f[k];
      }
      for (int e = tid; e < HPI * ROPE / 2; e += NTH) {
        const int h = e / (ROPE / 2), i = e % (ROPE / 2), hg = h0 + h;
        const float x0 = ldb(P.qpe + hg * ROPE + 2 * i), x1 = ldb(P.qpe + hg * ROPE + 2 * i + 1);
        const float c = b2f(P.cosT[(size_t)pos * (ROPE / 2) + i]), s = b2f(P.sinT[(size_t)pos * (ROPE / 2) + i]);
        Qp[h * ROPE + 2 * i] = rndb(x0 * c - x1 * s);
        Qp[h * ROPE + 2 * i + 1] = rndb(x1 * c + x0 * s);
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
        const float* q = Ql + warp * KVR;
        float s = 0.f;
        #pragma unroll 8
        for (int c2 = 0; c2 < KVR / 2; ++c2) {
          const float2 cv = u2f2(crow[c2]);
          s = fmaf(q[2 * c2], cv.x, s);
          s = fmaf(q[2 * c2 + 1], cv.y, s);
        }
        #pragma unroll 8
        for (int c = 0; c < ROPE; ++c) s = fmaf(Qp[warp * ROPE + c], Ks[t * KST + c], s);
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
  // D2+E fused: head h = block % AH. Each of the blocks that share a head merges all of that head's chunks itself
  // (2 threads per latent element, online softmax merge), then computes its share of the head's VD rows of W_UV
  {
    const int T = pos + 1, nitem = (T + ACH - 1) / ACH, G = gridDim.x;
    const int hh = blockIdx.x % AH, sub = blockIdx.x / AH, nsub = G / AH + (hh < G % AH ? 1 : 0);
    const int c = tid % KVR, half = tid / KVR;
    float M = NEG_INF, Ls = 0.f, acc = 0.f;
    #pragma unroll 4
    for (int it = half; it < nitem; it += 2) {
      const size_t sl = (size_t)it * AH + hh;
      const float mi = __ldcg(P.apm + sl), li = __ldcg(P.apl + sl), oi = __ldcg(P.apo + sl * KVR + c);
      const float nm = fmaxf(M, mi);
      const float a = expf(M - nm), b = expf(mi - nm);
      Ls = Ls * a + li * b;
      acc = acc * a + oi * b;
      M = nm;
    }
    float* mm = sm;               // half 1's partial state
    float* ol = sm + 3 * KVR;     // merged latent output of head hh
    if (half == 1) { mm[c] = M; mm[KVR + c] = Ls; mm[2 * KVR + c] = acc; }
    __syncthreads();
    if (half == 0) {
      const float M1 = mm[c], L1 = mm[KVR + c], A1 = mm[2 * KVR + c];
      const float nm = fmaxf(M, M1);
      const float a = (M == NEG_INF) ? 0.f : expf(M - nm), b = (M1 == NEG_INF) ? 0.f : expf(M1 - nm);
      ol[c] = rndb((acc * a + A1 * b) / (Ls * a + L1 * b));
    }
    __syncthreads();
    if (threadIdx.x == 0 && g_stg >= 0 && !g_gfirst) { STG_STAMP(1); g_gfirst = 1; }
    const bf16* kvb = LP(F_A_KVB, const bf16*);
    for (int j = sub + warp * nsub; j < VD; j += NWARP * nsub) {
      const float d = dot_w(wrow(kvb, (size_t)hh * (NOPE + VD) + NOPE + j, KVR), ol, 0, KVR, lane, KVR);
      if (lane == 0) P.vout[hh * VD + j] = f2b(d);
    }
    STG_STAMP(2);
  }
  gsync(P, grid);
#else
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
      stageN<AH * KVR>(P.qlat, Ql);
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
#if MK_VEC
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
#else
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
#endif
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
#if MK_VEC
      #pragma unroll 8
      for (int it = 0; it < nitem; ++it) M = fmaxf(M, __ldcg(P.apm + (size_t)it * AH + hh));
      #pragma unroll 8
      for (int it = 0; it < nitem; ++it) {
        const size_t sl = (size_t)it * AH + hh;
        const float b = expf(__ldcg(P.apm + sl) - M);
        Ls = fmaf(__ldcg(P.apl + sl), b, Ls);
        acc = fmaf(__ldcg(P.apo + sl * KVR + c), b, acc);
      }
#else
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
#endif
      P.outlat[e] = f2b(acc / Ls);
    }
  }
  prime<1>(pre, VupRows{LP(F_A_KVB, const bf16*)}, AH * VD, KVR);
  gsync(P, grid);
  // E: W_UV per head
  stageN<AH * KVR>(P.outlat, sm);
  __syncthreads();
  gemv<1, false>(AH * VD, KVR, sm, VupRows{LP(F_A_KVB, const bf16*)}, StoreEpi{P.vout}, part, PREP);
  prime<1>(pre, PlainRows{LP(F_A_O, const void*), AH * VD, 2}, HID, AH * VD);
  gsync(P, grid);
#endif
  // F: o_proj + residual
  stageN<AH * VD>(P.vout, sm);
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
  if (tid == 0) g_pvalid = 0;
  if (tid == 0) { g_barp = P.bar; g_epoch = 0u; g_arr = 0; g_stg = -1; g_gfirst = 0; g_ts2 = P.ts2; g_work = 0u; }
  if (tid == 0 && P.ts2 != nullptr) {
    unsigned sm_id;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_id));
    P.ts2[((size_t)(MAXSTG - 1) * gridDim.x + blockIdx.x) * NSLOT2] = (long long)sm_id;
  }
  __syncthreads();
  int moec = 0;                      // MoE layers run so far in this launch (picks the expert-sum buffer)
  int mamc = 0;                      // Mamba layers run so far in this launch (NFX: picks the group-sum buffer)
  for (int step = 0; step < P.nsteps; ++step) {
    const int pos = P.pos0 + step;
    const bool pr = (P.ts != nullptr) && (step == P.ts_step) && blockIdx.x == 0 && tid == 0;
    int sk = 0;
    if (tid == 0) g_tsn = (P.tss != nullptr && step == P.ts_step && blockIdx.x == 0) ? 0 : -1;
    if (tid == 0) { g_ts2 = P.ts2; g_stg = (P.ts2 != nullptr && step == P.ts_step) ? 0 : -1; g_gfirst = 0; g_work = 0u; }
    STG_STAMP(0);
    if (pr) P.ts[sk++] = gtime();
    const int tk = (step < P.nforced) ? P.forced[step] : __ldcg(P.tok);
    for (int i = gt; i < HID; i += GT) P.x[i] = P.embed[(size_t)tk * HID + i];
#if MK_MOEF
    if (step == 0) for (int i = gt; i < 2 * TOPK * LAT; i += GT) P.part_e[i] = 0.f;   // both expert-sum buffers
#endif
    prime_layer(pre, P.L);
    gsync(P, grid);
    if (pr) P.ts[sk++] = gtime();
    for (int l = 0; l < NLAYER; ++l) {
      const long long* L = P.L + (size_t)l * NF;
      const int ty = (int)L[F_TYPE];
      if (ty == 0) mamba_layer(P, L, sm, red, part, pre, grid, mamc++);
      else if (ty == 1) moe_layer(P, L, sm, red, part, pre, grid, moec++);
      else mla_layer(P, L, pos, sm, red, part, pre, grid);
      if (l + 1 < NLAYER) prime_layer(pre, P.L + (size_t)(l + 1) * NF);
      gsync(P, grid);
      if (pr) P.ts[sk++] = gtime();
    }
    rmsN<HID>(P.x, P.fnorm, sm, P.eps, red);
    float bv = NEG_INF; int bi = 0x7fffffff;
    for (int r = gw; r < VOCAB; r += GW) {
#if MK_LPF > 0
      if (lane == 0)
        for (int d = (r == gw) ? 1 : MK_LPF; d <= MK_LPF; ++d)
          if (r + d * GW < VOCAB) pf_bulk(wrow(P.lmhead, (size_t)r + d * GW, HID), (unsigned)(HID * sizeof(wq) + WPAD));
#endif
      const float d = rndb(dot_w(wrow(P.lmhead, r, HID), sm, 0, HID, lane, HID));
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
    if (tid == 0) g_stg = -1;
  }
}

int64_t launch(std::vector<int64_t> pt, std::vector<int64_t> iv, std::vector<double> fv, int64_t grid) {
  KP p;
  int i = 0;
  p.L = (const long long*)pt[i++]; p.embed = (const bf16*)pt[i++]; p.fnorm = (const bf16*)pt[i++];
  p.lmhead = (const void*)pt[i++]; p.cosT = (const bf16*)pt[i++]; p.sinT = (const bf16*)pt[i++];
  p.x = (bf16*)pt[i++]; p.zbuf = (bf16*)pt[i++]; p.xbc = (bf16*)pt[i++]; p.dtb = (float*)pt[i++];
  p.ybuf = (bf16*)pt[i++]; p.logits = (float*)pt[i++]; p.lat_raw = (bf16*)pt[i++];
  p.act_sh = (bf16*)pt[i++]; p.sh_out = (bf16*)pt[i++]; p.act_e = (bf16*)pt[i++];
  p.part_e = (float*)pt[i++]; p.qkva = (bf16*)pt[i++]; p.qnope = (bf16*)pt[i++];
  p.qpe = (bf16*)pt[i++]; p.qlat = (bf16*)pt[i++]; p.qper = (float*)pt[i++];
  p.apm = (float*)pt[i++]; p.apl = (float*)pt[i++]; p.apo = (float*)pt[i++];
  p.outlat = (bf16*)pt[i++]; p.vout = (bf16*)pt[i++]; p.bval = (float*)pt[i++]; p.bidx = (int*)pt[i++];
  p.forced = (const int*)pt[i++]; p.out = (int*)pt[i++]; p.tok = (int*)pt[i++];
  p.ts = (long long*)pt[i++]; p.tss = (long long*)pt[i++]; p.bar = (unsigned*)pt[i++];
  p.nlogits = (float*)pt[i++]; p.ts2 = (long long*)pt[i++];
  p.gss = (float*)pt[i++]; p.vbuf = (float*)pt[i++];
  p.nforced = (int)iv[0]; p.nsteps = (int)iv[1]; p.pos0 = (int)iv[2]; p.ts_step = (int)iv[3];
  p.eps = (float)fv[0]; p.gn_eps = (float)fv[1]; p.scale = (float)fv[2]; p.att_scale = (float)fv[3];
  void* args[] = {(void*)&p};
  return (int64_t)cudaLaunchCooperativeKernel((const void*)eka_mk, dim3((unsigned)grid), dim3(NTH),
                                              args, SMB, 0);
}

__global__ void __launch_bounds__(NTH, MK_MINB) bar_bench(unsigned* bar, int n) {
  cg::grid_group grid = cg::this_grid();
  if (threadIdx.x == 0) { g_barp = bar; g_epoch = 0u; g_arr = 0; g_stg = -1; g_ts2 = nullptr; }
  __syncthreads();
  for (int i = 0; i < n; ++i) {
#if MK_FUZZY
    fz_wait();
#elif MK_CBAR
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
                                              args, SMB, 0);
}

std::vector<int64_t> info() {
  int d = 0, n = 0, occ = 0;
  cudaGetDevice(&d);
  cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
  cudaFuncSetAttribute(eka_mk, cudaFuncAttributeMaxDynamicSharedMemorySize, SMB);
  cudaFuncSetAttribute(bar_bench, cudaFuncAttributeMaxDynamicSharedMemorySize, SMB);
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
std::vector<int64_t> info();
int64_t barbench(int64_t bar, int64_t n, int64_t grid);
std::string err(int64_t e);
"""

F_IDX = dict(TYPE=0, LN=1, M_IN=2, M_CW=3, M_CB=4, M_A=5, M_D=6, M_DTB=7, M_GN=8, M_OUT=9,
             M_CST=10, M_SST=11, E_RT=12, E_BIAS=13, E_L1=14, E_N1=15, E_N2=16, E_L2=17,
             E_SG=18, E_SU=19, E_SD=20, E_EG=21, E_EU=22, E_ED=23, A_QKVA=24, A_QN=25, A_KVN=26,
             A_QB=27, A_UKT=28, A_KVB=29, A_O=30, A_CKV=31, A_KPE=32, A_MQ=33, E_NRT=34, E_NBIAS=35, E_EDT=36)
NF = 37


def imbalance_causes(T, WB, SMID, seq):
    """GEMV imbalance: static (uneven bytes per block) or speed (blocks stream at different rates)?
    Per GEMV stage and block b: work w_b (bytes), time t_b = arrival - first GEMV start, rate v_b = w_b / t_b.
    Critical path now = max t_b; with an equal static split (each block keeps its rate) = max (mean w / v_b);
    with perfect dynamic balancing (all blocks finish together) = sum w / sum v."""
    import torch
    agg, rates = {}, []
    for s, k in enumerate(seq):
        w = WB[s]
        G1, A = T[s, :, 1], T[s, :, 3]
        if float(w.sum()) <= 0 or not bool((G1 > 0).all()):
            continue
        t = (A - G1).clamp_min(1e-3)
        live = w > 0
        v = torch.where(live, w / t, torch.zeros_like(w))
        now = float(t.max())
        static = float((w.mean() / v[live]).max()) if bool(live.all()) else float("nan")
        dyn = float(w.sum() / v.sum())
        a = agg.setdefault(k, dict(n=0, now=0.0, static=0.0, dyn=0.0, wratio=0.0, vcv=0.0, mb=0.0))
        a["n"] += 1
        a["now"] += now
        a["static"] += static
        a["dyn"] += dyn
        a["wratio"] += float(w.max() / w.mean())
        a["vcv"] += float(v[live].std() / v[live].mean())
        a["mb"] += float(w.sum()) / 1e6
        if bool(live.all()):
            rates.append(v / v.mean())
    print("  GEMV imbalance causes (us per layer; critical path = slowest block, first GEMV start to arrival)",
          flush=True)
    print("    %-22s %5s %7s %8s %9s %10s %11s %9s" % ("stage", "n", "MB", "now", "eq-split", "dynamic",
                                                       "bytes max/mean", "rate cv"), flush=True)
    tn = ts = td = 0.0
    for k, a in agg.items():
        n = a["n"]
        print("    %-22s %5d %7.2f %8.2f %9.2f %10.2f %11.3f %12.3f" % ("%s/%s" % k, n, a["mb"] / n, a["now"] / n,
              a["static"] / n, a["dyn"] / n, a["wratio"] / n, a["vcv"] / n), flush=True)
        tn += a["now"]
        ts += a["static"]
        td += a["dyn"]
    print("    step totals: now %.0f us | equal static split %.0f us (saves %.0f) | dynamic balancing %.0f us (saves %.0f)"
          % (tn, ts, tn - ts, td, tn - td), flush=True)
    if len(rates) >= 2:
        R = torch.stack(rates)                                       # stages x blocks, rate / stage mean
        mr = R.mean(0)
        half = R.shape[0] // 2
        c = torch.corrcoef(torch.stack([R[:half].mean(0), R[half:].mean(0)]))[0, 1]
        sm_rate = {}
        for b in range(R.shape[1]):
            sm_rate.setdefault(int(SMID[b]), []).append(float(mr[b]))
        pair = [v for v in sm_rate.values() if len(v) == 2]
        pc = torch.corrcoef(torch.tensor(pair).T)[0, 1] if len(pair) > 2 else float("nan")
        print("    per-block rate (vs stage mean): min %.3f p10 %.3f median %.3f p90 %.3f max %.3f | split-half "
              "consistency r=%.2f | two blocks on one SM r=%.2f" % (float(mr.min()), float(mr.quantile(0.1)),
              float(mr.median()), float(mr.quantile(0.9)), float(mr.max()), float(c), float(pc)), flush=True)
        slow = mr.argsort()[:8].tolist()
        print("    slowest blocks (block:SM:rate): %s" % " ".join("%d:%d:%.2f" % (b, int(SMID[b]), float(mr[b]))
                                                            for b in slow), flush=True)


def code_size(ext):
    # SASS size of each kernel in the built extension: an SM caches about 128 KB of instructions
    import re, subprocess
    try:
        txt = subprocess.run(["cuobjdump", "-sass", ext.__file__], capture_output=True, text=True,
                             timeout=300).stdout
    except Exception as ex:
        return "cuobjdump failed: %r" % (ex,)
    out, name, last = [], None, 0
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith("Function :"):
            if name:
                out.append("%s %.1f KB" % (name, (last + 16) / 1024))
            name, last = s.split(":", 1)[1].strip(), 0
        else:
            m = re.match(r"/\*([0-9a-f]{4,})\*/", s)   # instruction address column, not the /* 0x... */ encodings
            if m:
                last = max(last, int(m.group(1), 16))
    if name:
        out.append("%s %.1f KB" % (name, (last + 16) / 1024))
    return " | ".join(out) or "no SASS found"


def stage_breakdown(TS2, seq, grid):
    """Per-block stage stamps of one decode step -> where each stage's wall time goes (us, mean per layer).
    Per stage s, over blocks b (R release into s, G1/G2 first GEMV start / last GEMV end, A barrier arrival, Rn release
    into s+1):  wall = mean(Rn) - mean(R)
                     = work (mean A - R) + imbalance (max A - mean A) + barrier (min Rn - max A) + spread (mean Rn - min Rn)
    work = prologue (G1 - R) + GEMV (G2 - G1) + epilogue (A - G2)."""
    import torch
    RAW = TS2[:256 * grid * 6].view(256, grid, 6).cpu()
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        torch.save(dict(raw=RAW, seq=seq, grid=grid), os.path.join(OUT_DIR, "eka_ts2.pt"))
    except Exception as ex:                                                          # noqa: BLE001
        print("  (raw stamps not saved: %s)" % ex, flush=True)
    WB = RAW[:len(seq), :, 5].double()                                              # weight bytes per block
    SMID = RAW[255, :, 0].long()
    T = RAW[:len(seq) + 1, :, :5].double() / 1e3                                    # us
    imbalance_causes(T, WB, SMID, seq)
    miss0 = int((T[:, :, 0] <= 0).sum())
    miss3 = int((T[:len(seq), :, 3] <= 0).sum())
    if miss0 or miss3:
        print("  !! per-block stage stamps incomplete (%d release, %d arrive missing); breakdown skipped"
              % (miss0, miss3), flush=True)
        return {}
    u = T[T > 0].flatten().sort().values
    du = (u[1:] - u[:-1])
    res_ns = 1e3 * float(du[du > 0].min())
    keys = ["wall", "work", "prologue", "gemv", "gemv_max", "epilogue", "imbalance", "barrier", "spread", "entry_skew"]
    agg = {}
    for s, k in enumerate(seq):
        R, G1, G2, A, Rn = T[s, :, 0], T[s, :, 1], T[s, :, 2], T[s, :, 3], T[s + 1, :, 0]
        hg = bool((G1 > 0).all()) and bool((G2 > 0).all())
        d = dict(wall=Rn.mean() - R.mean(), work=(A - R).mean(), imbalance=A.max() - A.mean(),
                 barrier=Rn.min() - A.max(), spread=Rn.mean() - Rn.min(), entry_skew=R.max() - R.min(),
                 prologue=(G1 - R).mean() if hg else 0.0, gemv=(G2 - G1).mean() if hg else 0.0,
                 gemv_max=(G2 - G1).max() if hg else 0.0, epilogue=(A - G2).mean() if hg else (A - R).mean())
        a = agg.setdefault(k, {kk: [] for kk in keys})
        for kk in keys:
            a[kk].append(float(d[kk]))
    print("  per-block breakdown (globaltimer step %.0f ns; us, mean per layer of that type)" % res_ns, flush=True)
    print("    %-22s %5s" % ("stage", "n") + "".join("%10s" % kk for kk in keys), flush=True)
    tot = {kk: 0.0 for kk in keys}
    out = {}
    for k, a in agg.items():
        m = {kk: sum(v) / len(v) for kk, v in a.items()}
        out["%s/%s" % k] = dict(n=len(a["wall"]), **m)
        for kk in keys:
            tot[kk] += sum(a[kk])
        print("    %-22s %5d" % ("%s/%s" % k, len(a["wall"])) + "".join("%10.2f" % m[kk] for kk in keys), flush=True)
    print("    %-22s %5d" % ("TOTAL per step (us)", len(seq)) + "".join("%10.1f" % tot[kk] for kk in keys), flush=True)
    out["TOTAL"] = tot
    out["res_ns"] = res_ns
    return out


@app.function(image=mk_image, gpu="H100", volumes={"/vol": VOL}, timeout=2 * 3600, memory=131072)
def mk_side(variants, speed=None):
    return _mk_body(variants, speed)


@app.function(image=mk_image, gpu="RTX-PRO-6000", volumes={"/vol": VOL}, timeout=2 * 3600, memory=131072)
def mk_side_rtx(variants, speed=None):
    return _mk_body(variants, speed)


NCU_CHILD = """import json, os, sys
sys.path.insert(0, os.environ["MK_MODDIR"])
import eka_mk_v7 as m
a = json.loads(sys.argv[1])
m._mk_body(a["variants"], a["speed"])
"""


@app.function(image=mk_image, gpu="H100", volumes={"/vol": VOL}, timeout=2 * 3600, memory=131072)
def mk_ncu(variants, speed):
    """Nsight Compute on the first eka_mk launch of each variant: warp stall reasons, in particular
    no_instruction (instruction-cache misses). Clocks and caches are left as in a normal run."""
    import glob
    import json
    import shutil
    import subprocess
    VOL.reload()
    ncu = shutil.which("ncu") or (sorted(glob.glob("/usr/local/cuda*/bin/ncu")) +
                                  sorted(glob.glob("/opt/nvidia/nsight-compute/*/ncu")) + [None])[0]
    print("ncu:", ncu, flush=True)
    if not ncu:
        return
    cdir = "/tmp/ncu_child"          # the child script lives in its own directory
    os.makedirs(cdir, exist_ok=True)
    with open(os.path.join(cdir, "run.py"), "w") as f:
        f.write(NCU_CHILD)
    env = dict(os.environ, MK_NCU_CHILD="1", MK_MODDIR=os.path.dirname(os.path.abspath(__file__)))
    stall = "regex:^smsp__average_warps_issue_stalled_.*_per_issue_active\\.ratio$"
    for v in variants:
        cmd = [ncu, "-k", "regex:^eka_mk", "--launch-count", "1", "--clock-control", "none",
               "--cache-control", "none", "--metrics",
               stall + ",smsp__inst_executed.sum,smsp__cycles_active.avg,gpu__time_duration.sum",
               "--csv", "--page", "raw", sys_exe(), os.path.join(cdir, "run.py"),
               json.dumps(dict(variants=[v], speed=speed))]
        print("=" * 78, "\n", v, " ".join(cmd[:14]), flush=True)
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=5400)
        lines = r.stdout.splitlines()
        csv0 = next((i for i, l in enumerate(lines) if l.startswith('"ID"')), None)
        for l in (lines[:csv0] if csv0 is not None else lines):
            if "ms/step" in l or "machine code" in l or "==PROF==" in l or "==ERROR==" in l or "==WARNING==" in l:
                print(" ", l)
        print("  stderr tail:", r.stderr[-1500:], flush=True)
        if csv0 is None:
            print("  no ncu CSV; stdout tail:", "\n".join(lines[-20:]))
            continue
        import csv
        rows = list(csv.reader(lines[csv0:]))
        hdr, units, vals = rows[0], rows[1], rows[2]
        got = {h: x for h, x in zip(hdr, vals)}
        print("  kernel time %s %s | inst %s | active cycles %s" % (
            got.get("gpu__time_duration.sum"), units[hdr.index("gpu__time_duration.sum")]
            if "gpu__time_duration.sum" in hdr else "", got.get("smsp__inst_executed.sum"),
            got.get("smsp__cycles_active.avg")))
        st = []
        for h, x in got.items():
            if h.startswith("smsp__average_warps_issue_stalled_"):
                try:
                    st.append((float(x.replace(",", "")), h[len("smsp__average_warps_issue_stalled_"):
                                                             -len("_per_issue_active.ratio")]))
                except ValueError:
                    pass
        tot = sum(s for s, _ in st) or 1.0
        print("  stall cycles per issued instruction (share of all stalls):")
        for s, n in sorted(st, reverse=True):
            if s > 0:
                print("    %-22s %7.3f  %5.1f%%" % (n, s, 100 * s / tot))


def sys_exe():
    import sys
    return sys.executable


def _mk_body(variants, speed=None):
    """speed (optional): dict(refs=<json with rows/ref/prompts>, n=<prompts to time>, out=<json name>) -- time the
    decode of GEN_LEN tokens after each real prompt (teacher-forced prefill) instead of one random prompt."""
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
    if not os.environ.get("MK_NCU_CHILD"):
        VOL.reload()
    ref = json.load(open(speed["refs"] if speed else os.path.join(OUT_DIR, "eka_full_vllm.json")))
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
    # v7: the matrices W8 stores as int8 rows (+ per-row scale); QT holds their bf16 tensors until quantized
    QKEYS = {"M_IN", "M_OUT", "E_L1", "E_L2", "E_SG", "E_SU", "E_SD", "E_EG", "E_EU", "E_ED",
             "A_QKVA", "A_QB", "A_MQ", "A_UKT", "A_KVB", "A_O"}
    QT = {}
    w8s = [VARIANTS[v].get("W8", 0) for v in variants]
    assert w8s == sorted(w8s), "W8 variants must come after the bf16 ones (weights are quantized in place)"
    need_edt = any(VARIANTS[v].get("MOEF", 0) for v in variants)
    table = torch.zeros(NLAYER, NF, dtype=torch.int64)
    STATES, CACHES = [], []
    t0 = time.time()
    for l, ty in enumerate(pat):
        pre = "model.decoder.layers.%d." % l
        row = table[l]

        def put(key, t, l=l):
            keep.append(t)
            row[F_IDX[key]] = t.data_ptr()
            if key in QKEYS:
                QT[(l, key)] = t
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
                if key == "E_ED" and need_edt:
                    put("E_EDT", t.transpose(1, 2).contiguous())          # [NE, FF, LAT]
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
    moe_rows = [l for l, ty in enumerate(pat) if ty == "E"]
    for a_l, b_l in zip(moe_rows, moe_rows[1:]):        # idea 2: each MoE layer knows the next one's router
        table[a_l][F_IDX["E_NRT"]] = table[b_l][F_IDX["E_RT"]]
        table[a_l][F_IDX["E_NBIAS"]] = table[b_l][F_IDX["E_BIAS"]]
    TABLE = table.to(dev)
    print("weights loaded in %.0f s | %.1f GB on the GPU" % (time.time() - t0, torch.cuda.memory_allocated() / 1e9),
          flush=True)

    def z(n, dt=bf):
        return torch.zeros(n, dtype=dt, device=dev)
    NIT = (MAXPOS + 31) // 32
    S = dict(x=z(HID), zbuf=z(DIN), xbc=z(NCONV), dtb=z(NH, torch.float32), ybuf=z(DIN),
             logits=z(NE, torch.float32), lat_raw=z(LAT), act_sh=z(SFF), sh_out=z(HID),
             act_e=z(TOPK * FF), part_e=z(2 * TOPK * LAT, torch.float32), qkva=z(QLR + KVR + ROPE),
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
    NLOG = torch.zeros(NE, dtype=torch.float32, device=dev)
    GSS = torch.zeros(2 * NG, dtype=torch.float32, device=dev)       # NFX group sums of squares (2 buffers)
    VBUF = torch.zeros(DIN, dtype=torch.float32, device=dev)         # NFX gated values
    TS2 = torch.zeros(256 * 512 * 6, dtype=torch.int64, device=dev)    # MAXSTG x grid x 6 slots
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
    # W8 floor: the same matrices at 1 byte per weight + 16 bytes per row; SSM state, KV cache, routers unchanged
    NIN = DIN + NCONV + NH
    ssm, kvc = NH * HP * NS * 2 * 2, CTX * (KVR + ROPE) * 2
    byts8 = {"M": (byts["M"] - ssm) / 2 + 16 * (NIN + HID) + ssm,
             "E": NE * HID * 4 + (byts["E"] - NE * HID * 4) / 2 + 16 * (2 * LAT + 3 * SFF + TOPK * 3 * FF),
             "*": (byts["*"] - kvc) / 2 + 16 * (QLR + KVR + ROPE + 2 * AH * QHD + AH * KVR + AH * VD + HID) + kvc}
    floor8 = {k: 1e6 * v / (BW * 1e9) for k, v in byts8.items()}
    floor8["lm"] = 1e6 * VOCAB * (HID + 16) / (BW * 1e9)
    whole = lambda f: (23 * f["M"] + 23 * f["E"] + 6 * f["*"] + f["lm"]) / 1000
    print("copy bandwidth %.0f GB/s | whole-model floor %.2f ms (bf16) | %.2f ms (W8)" % (
        BW, whole(floor), whole(floor8)), flush=True)

    def q8(t):
        """[.., K] bf16 -> [rows, K + 16] bytes: int8 RTN with a symmetric per-row scale, the fp32 scale in the trailer"""
        K = t.shape[-1]
        out = torch.zeros(t.numel() // K, K + 16, dtype=torch.uint8, device=dev)
        w = t.reshape(-1, K)
        for i in range(0, w.shape[0], 65536):
            wf = w[i:i + 65536].float()
            s = (wf.abs().amax(1) / 127.0).clamp_min(1e-12)
            out[i:i + 65536, :K] = torch.round(wf / s[:, None]).clamp_(-127, 127).to(torch.int8).view(torch.uint8)
            out[i:i + 65536, K:K + 4] = s.contiguous().view(torch.uint8).view(-1, 4)
        return out
    quantized = [False]
    EKEYS = ("E_EG", "E_EU", "E_ED")
    want_w4 = any(VARIANTS[v].get("W4E", 0) for v in variants)
    EXPCPU = {}                                   # bf16 routed experts kept in host RAM to switch W8 <-> W4E
    cur_w4 = [False]

    def q4(t):
        """[.., K] bf16 -> [rows, RB4(K)] bytes: int4 in groups of 64 (symmetric, stored q + 8), fp32 group scales"""
        K = t.shape[-1]
        RB = ((K // 2 + K // 16) + 15) // 16 * 16
        w = t.reshape(-1, K)
        out = torch.zeros(w.shape[0], RB, dtype=torch.uint8, device=dev)
        for i in range(0, w.shape[0], 32768):
            g = w[i:i + 32768].to(dev).float().view(-1, K // 64, 64)
            s = (g.abs().amax(-1) / 7.0).clamp_min(1e-12)                  # [n, K/64]
            q = (torch.round(g / s[..., None]).clamp_(-7, 7) + 8).to(torch.uint8).view(-1, K)
            out[i:i + 32768, :K // 2] = q[:, 0::2] | (q[:, 1::2] << 4)
            out[i:i + 32768, K // 2:K // 2 + K // 16] = s.contiguous().view(torch.uint8)
        return out

    def set_experts(w4):
        """re-quantize the routed experts of every MoE layer from the host bf16 copy as int4 (w4) or int8"""
        for (l, key), tc in EXPCPU.items():
            old = int(table[l][F_IDX[key]])
            q = q4(tc) if w4 else q8(tc.to(dev))
            keep[:] = [x for x in keep if x.data_ptr() != old]
            table[l][F_IDX[key]] = q.data_ptr()
            keep.append(q)
        TABLE.copy_(table.to(dev))
        torch.cuda.empty_cache()
        cur_w4[0] = w4
        print("experts now %s | %.1f GB on the GPU" % ("int4 g64" if w4 else "int8", torch.cuda.memory_allocated() / 1e9),
              flush=True)

    def quantize_all():
        nonlocal keep, LMH

        def drop(ptr):                       # free a bf16 tensor as soon as its int8 copy exists (peak memory)
            keep[:] = [x for x in keep if x.data_ptr() != ptr]

        # MOEF: transposed down weights as int8 [NE][FF][LAT] + fp32 scales [NE][LAT] (the down matrix's per-row
        # scale, i.e. one per output element), packed in one buffer, built from the bf16 E_ED before it is quantized
        for (l, key), t in list(QT.items()):
            if key != "E_ED" or table[l][F_IDX["E_EDT"]] == 0:
                continue
            q = torch.empty(NE * FF * LAT + NE * LAT * 4, dtype=torch.uint8, device=dev)
            qv = q[:NE * FF * LAT].view(NE, FF, LAT)
            sv = q[NE * FF * LAT:].view(torch.float32).view(NE, LAT)
            for e in range(NE):
                wf = t[e].float()                                           # [LAT, FF]
                s = (wf.abs().amax(1) / 127.0).clamp_min(1e-12)
                qv[e] = torch.round(wf / s[:, None]).clamp_(-127, 127).to(torch.int8).t().contiguous().view(torch.uint8)
                sv[e] = s
            drop(int(table[l][F_IDX["E_EDT"]]))
            table[l][F_IDX["E_EDT"]] = q.data_ptr()
            keep.append(q)
        if want_w4:
            for k in QT:
                if k[1] in EKEYS:
                    EXPCPU[k] = QT[k].cpu()
        for k in list(QT.keys()):
            t = QT.pop(k)
            q = q8(t)
            l, key = k
            drop(t.data_ptr())
            del t
            table[l][F_IDX[key]] = q.data_ptr()
            keep.append(q)
        lmq = q8(LMH)
        drop(LMH.data_ptr())
        LMH = lmq
        PT[3] = LMH.data_ptr()
        TABLE.copy_(table.to(dev))
        torch.cuda.empty_cache()
        quantized[0] = True
        print("W8: quantized in place | %.1f GB on the GPU" % (torch.cuda.memory_allocated() / 1e9), flush=True)

    rng = random.Random(123)
    sp = [rng.randrange(1000, VOCAB - 1000) for _ in range(PROMPT_LEN)]
    RESULTS = {}
    for vn in variants:
        flagset = dict(FLAG_DEFAULTS, **VARIANTS[vn])
        if flagset["W8"] and not quantized[0]:
            quantize_all()
        if flagset["W8"] and want_w4 and bool(flagset["W4E"]) != cur_w4[0]:
            set_experts(bool(flagset["W4E"]))
        fl = floor8 if flagset["W8"] else floor
        defs = dict(HID=HID, DIN=DIN, NH=NH, HP=HP, NS=NS, NG=NG, LAT=LAT, FF=FF, SFF=SFF, NE=NE,
                    TOPK=TOPK, AH=AH, QLR=QLR, KVR=KVR, NOPE=NOPE, ROPE=ROPE, VD=VD, VOCAB=VOCAB,
                    NLAYER=NLAYER, MAXPOS=MAXPOS, **flagset)
        cc = torch.cuda.get_device_capability(0)
        arch = "%d%d" % cc
        flags = ["-O3", "-gencode=arch=compute_%s,code=sm_%s" % (arch, arch), "-lineinfo", "-std=c++17"]
        flags += ["-DMK_%s=%d" % (k, v) for k, v in defs.items()]
        nm = "eka_v6_" + hashlib.sha1((CUDA_SRC + repr(sorted(defs.items()))).encode()).hexdigest()[:10]
        t0 = time.time()
        ext = cpp_extension.load_inline(name=nm, cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                                        functions=["launch", "info", "barbench", "err"], extra_cuda_cflags=flags,
                                        extra_cflags=["-O3"])
        nsm, occ, regs, spill = ext.info()
        grid = nsm * min(occ, flagset["MINB"])
        assert not flagset["MOEF"] or (TOPK * FF + grid - 1) // grid <= 128, "MOEF: too many expert rows per block"
        print("=" * 78)
        print("%s %s | built in %.0f s | grid %d (%d/SM possible) | %d regs | %d B spill"
              % (vn, flagset, time.time() - t0, grid, occ, regs, spill), flush=True)
        print("  machine code: %s" % code_size(ext), flush=True)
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
            GSS.zero_()
            pt = PT + [TS.data_ptr() if prof_step >= 0 else 0, TSS.data_ptr() if prof_step >= 0 else 0,
                       BAR.data_ptr(), NLOG.data_ptr(), TS2.data_ptr() if prof_step >= 0 else 0,
                       GSS.data_ptr(), VBUF.data_ptr()]
            e = ext.launch(pt, [len(forced), int(nsteps), int(pos0), int(max(prof_step, 0))],
                           [EPS, 1e-5, SCALE, ATT_SCALE], grid)
            if e != 0:
                raise RuntimeError("launch failed: " + ext.err(e))

        agree, ntot = 0, 0
        acat = {}                                  # per category: [agree, total]
        nref = speed.get("agree_n", 2) if speed else 2
        rcats = ref.get("ref_cats", ["all"] * len(ref["ref"]))
        for r, rc in list(zip(ref["ref"], rcats))[:nref]:
            p, g = r["prompt"], r["gen"]
            reset()
            seq = p + g[:-1]
            run(seq, len(seq), 0)
            torch.cuda.synchronize()
            pred = S["out"][len(p) - 1:len(p) - 1 + len(g)].tolist()
            ag = sum(int(x == y) for x, y in zip(pred, g))
            agree += ag
            ntot += len(g)
            c = acat.setdefault(rc, [0, 0])
            c[0] += ag
            c[1] += len(g)
        print("  agreement with vLLM bf16 over %d refs x %d tokens: %.2f%% | %s" % (
            nref, len(ref["ref"][0]["gen"]), 100 * agree / max(ntot, 1),
            " ".join("%s %.2f%%" % (k, 100 * v[0] / max(v[1], 1)) for k, v in acat.items())), flush=True)
        if speed:
            times = []
            for pi, pp in enumerate(ref["prompts"][:speed["n"]]):
                reset()
                run(pp, len(pp), 0)
                torch.cuda.synchronize()
                last = int(S["out"][len(pp) - 1])
                t1 = time.time()
                run([], GEN_LEN, len(pp), start_tok=last)
                torch.cuda.synchronize()
                times.append(1000.0 * (time.time() - t1) / GEN_LEN)
                print("  prompt %2d (%s, %d tokens): %.3f ms/step" % (pi, ref["cats"][pi], len(pp), times[-1]),
                      flush=True)
            ms = float(sum(times) / len(times))
            mcat = {}
            for t_, c_ in zip(times, ref["cats"]):
                mcat.setdefault(c_, []).append(t_)
            print("  SPEED-Bench decode: %.3f ms/step mean over %d prompts | %s" % (
                ms, len(times), " ".join("%s %.3f" % (k, sum(v) / len(v)) for k, v in mcat.items())), flush=True)
            sp = pp
            reset()
            run(sp, len(sp), 0)
            torch.cuda.synchronize()
            last = int(S["out"][len(sp) - 1])
            snap = [t.clone() for t in STATES + CACHES]
        else:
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
        TS2.zero_()
        run([], 64, len(sp), start_tok=last, prof_step=63)
        torch.cuda.synchronize()
        ts = TS.tolist()
        tss = TSS.tolist()
        nst = sum(1 for v in tss if v != 0)
        akey = ("*s" if flagset["MLAS"] else "*f") if flagset["MLAF"] else "*"
        ekey = "Ef" if flagset["MOEF"] else "E"
        seq = [("embed", "embed")]
        for ty in pat:
            k = akey if ty == "*" else (ekey if ty == "E" else ty)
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
        ovh = stage_breakdown(TS2, seq, grid)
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
        RESULTS[vn] = dict(ms=ms, agree=agree / max(ntot, 1), agree_cat={k: v[0] / max(v[1], 1) for k, v in acat.items()},
                           ms_cat=({k: sum(v) / len(v) for k, v in mcat.items()} if speed else None),
                           M=sum(per["M"]) / 23, E=sum(per["E"]) / 23,
                           A=sum(per["*"]) / 6, lm=lm_us, reps=times, bar_us=bar_us,
                           stages={"%s/%s" % k: sum(v) / len(v) for k, v in stage.items()}, ovh=ovh)
        rr = RESULTS[vn]
        print("%s | %.3f ms/step (%.0f tok/s) | teacher-forced agreement %.2f%% | per layer: Mamba %.1f us"
              " (floor %.1f), MoE %.1f (%.1f), MLA %.1f (%.1f), lm_head %.0f (%.0f)"
              % (vn, ms, 1000.0 / ms, 100 * rr["agree"], rr["M"], fl["M"], rr["E"], fl["E"],
                 rr["A"], fl["*"], lm_us, fl["lm"]), flush=True)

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
    print("W8 floors: Mamba %.1f | MoE %.1f | MLA %.1f | lm_head %.0f us"
          % (floor8["M"], floor8["E"], floor8["*"], floor8["lm"]))
    json.dump(dict(results=RESULTS, floor=floor, floor8=floor8, bw=BW),
              open(os.path.join(OUT_DIR, speed["out"] if speed else "eka_mk_v7.json"), "w"), indent=1)
    if not os.environ.get("MK_NCU_CHILD"):
        VOL.commit()


@app.local_entrypoint()
def main(variants: str = "v5c,v6a,v6b,v6c", speed: int = 0, out: str = "eka_mk_speed.json", gpu: str = "h100",
         agree_n: int = 16):
    """--speed N: time the decode after N real SPEED-Bench prompts (needs /vol/out/eka_speedbench_vllm.json).
    --gpu h100 | rtx (RTX PRO 6000)."""
    vs = [v.strip() for v in variants.split(",") if v.strip()]
    for v in vs:
        assert v in VARIANTS, "unknown variant %r" % v
    if gpu == "h100-ncu":
        mk_ncu.remote(vs, dict(refs="/vol/out/eka_speedbench_vllm.json", n=max(speed, 1), out="eka_ncu_tmp.json"))
        return
    fn = {"h100": mk_side, "rtx": mk_side_rtx}[gpu]
    if speed:
        # eka_sb_refs16.json (eka_sb_refs.py): the same 16 prompts with vLLM bf16 references for all of them
        fn.remote(vs, speed=dict(refs="/vol/out/eka_sb_refs16.json", n=speed, out=out, agree_n=agree_n))
    else:
        fn.remote(vs)
