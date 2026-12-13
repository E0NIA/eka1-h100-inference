"""eka_mk_full.py -- EKA-1 batch-1 MEGAKERNEL: all 52 layers + lm_head in ONE launch per run,
against vLLM 0.31 (hotpatched) at batch 1, 8, 32 and 100, on one Modal H100.

THE KERNEL (batch 1). One cooperative launch runs N tokens; per token:
  embed -> for each layer by hybrid_override_pattern:
    M  Mamba-2 (e-layers v3: in_proj with conv/dt epilogue | SSM | gated norm + out_proj)
    E  latent MoE (e-layers v3: router + latent down + shared gate/up | top-6 + experts gate/up +
       shared down | experts down | latent norm + up + shared + residual)
    *  MLA, absorbed form, 32 heads, cache = 256-value latent + 64-value roped key per position:
       A  [q_down | kv_down] (2688 -> 512 + 320)
       B  q_layernorm, q_up (512 -> 32 x 192); block 0 writes kv_layernorm(c) and rope(k_pe)
          into the cache at this position
       C  q_lat = W_UK^T q_nope per head (W_UK pre-transposed on the host); rope(q_pe)
       D  attention over the latent cache, 32-position chunks across blocks, fp32 softmax,
          merged by the last block (fence + counter)
       E  W_UV (latent 256 -> 128 per head)   F  o_proj + residual
  -> final norm -> lm_head argmax (bf16 logits, lowest index on ties) -> next token.
  Prefill = the same kernel fed the prompt tokens one by one (teacher forcing).

WHAT IS COMPARED
  vLLM  batch 1/8/32/100, random 1,024-token prompts, 1,024 tokens generated, decode ms/step
        (same as eka_vllm_bench.py), plus greedy references for 3 check prompts.
  MK    teacher-forced agreement with vLLM's greedy tokens (prompt + vLLM's output fed in;
        does our argmax equal vLLM's next token at every step?), free-run first divergence,
        and decode ms/step at batch 1 from the end of a 1,024-token prompt for 1,024 steps.
  Batch 8/32/100: vLLM against the bytes floor only -- see the note printed at the end.

Run from this folder:   modal run eka_mk_full.py
~25-35 min of H100 (two containers: vLLM, then the kernel), about $2-3.
"""
import os
import subprocess
import sys

import modal

REPO = "soketlabs/EKA-1"
VLLM_WHEEL = ("https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
              "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl")
BATCHES = (1, 8, 32, 100)
PROMPT_LEN = 1024
GEN_LEN = 1024
CHECK_PROMPTS = 3
CHECK_GEN = 256
MAXPOS = 2112
SEED = 0

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
REPO_DIR = "/vol/repo"
OUT_DIR = "/vol/out"
CODE_DIR = "/root/eka_code"


def _bake():
    from huggingface_hub import snapshot_download
    p = snapshot_download(REPO, local_dir=CODE_DIR, allow_patterns=["*.py", "*.json", "vllm_patch/*"])
    subprocess.run([sys.executable, "-u", "hotpatch_vllm.py", "--skip-install"],
                   cwd=os.path.join(p, "vllm_patch"), check=True)


vllm_image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
              .apt_install("git")
              .pip_install("huggingface_hub[hf_transfer]", "numpy", "safetensors")
              .pip_install("vllm @ " + VLLM_WHEEL,
                           extra_index_url="https://download.pytorch.org/whl/cu129")
              .pip_install("torchcodec==0.17.0+cu126",
                           index_url="https://download.pytorch.org/whl/cu126",
                           extra_options="--no-deps --force-reinstall")
              .run_function(_bake)
              .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/vol/hf", "EKA_PRINT_ARCH": "0",
                    "VLLM_USE_FLASHINFER_SAMPLER": "0", "CUDA_HOME": "/usr/local/cuda"}))
mk_image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
            .pip_install("torch", index_url="https://download.pytorch.org/whl/cu129")
            .pip_install("ninja", "numpy", "safetensors")
            .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "9.0"}))
app = modal.App("eka1-mk-full")


# ===================================================================== vLLM side
@app.function(image=vllm_image, gpu="H100", volumes={"/vol": VOL}, timeout=2 * 3600, memory=65536)
def vllm_side():
    import json
    import random
    import time

    # (re)apply the Eka hotpatch HERE, before vllm is imported: the image-build copy did not
    # survive in this image ("EkaV1ForCausalLM not supported"). The script is idempotent
    # ("applied hunks and blocks are detected and skipped"), then the full check on the GPU.
    pd = os.path.join(CODE_DIR, "vllm_patch")
    subprocess.run([sys.executable, "-u", "hotpatch_vllm.py", "--skip-install"], cwd=pd, check=True)
    subprocess.run([sys.executable, "test_hotpatch.py", "check"], cwd=pd, check=True)
    from vllm import LLM, SamplingParams
    cfg = json.load(open(os.path.join(REPO_DIR, "config.json")))
    vocab = int(cfg["vocab_size"])
    llm = LLM(model=REPO_DIR, trust_remote_code=True, dtype="bfloat16",
              max_model_len=PROMPT_LEN + GEN_LEN + 64, gpu_memory_utilization=0.90,
              max_num_seqs=max(BATCHES), seed=SEED)
    rng = random.Random(SEED)

    def rprompt():
        return [rng.randrange(1000, vocab - 1000) for _ in range(PROMPT_LEN)]

    checks = [rprompt() for _ in range(CHECK_PROMPTS)]
    outs = llm.generate([{"prompt_token_ids": p} for p in checks],
                        SamplingParams(temperature=0.0, max_tokens=CHECK_GEN, ignore_eos=True),
                        use_tqdm=False)
    ref = [dict(prompt=p, gen=list(o.outputs[0].token_ids)) for p, o in zip(checks, outs)]
    sp = SamplingParams(temperature=0.0, max_tokens=GEN_LEN, ignore_eos=True)
    rows = []
    for B in BATCHES:
        ps = [{"prompt_token_ids": rprompt()} for _ in range(B)]
        t0 = time.time()
        o = llm.generate(ps, sp, use_tqdm=False)
        dt = time.time() - t0
        ntok = sum(len(x.outputs[0].token_ids) for x in o)
        t1 = time.time()
        llm.generate(ps, SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True),
                     use_tqdm=False)
        tpre = time.time() - t1
        step = 1000.0 * (dt - tpre) / (GEN_LEN - 1)
        rows.append(dict(batch=B, ms_step=step, agg_tok_s=ntok / dt))
        print("vLLM batch %3d | decode %.2f ms/step | %.0f tok/s aggregate" % (B, step, ntok / dt))
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(dict(ref=ref, rows=rows), open(os.path.join(OUT_DIR, "eka_full_vllm.json"), "w"))
    VOL.commit()


# ===================================================================== the kernel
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
#define NITEM_MAX ((MAXPOS + ACH - 1) / ACH)
#define NEG_INF __int_as_float(0xff800000)
#define SMF (AH * KVR + AH * ROPE + ACH * KST + (ACH * CST) / 2 + 64)
typedef __nv_bfloat16 bf16;

// per-layer pointer table: indices shared with the host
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
#define NF 33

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
struct HeadRows { const bf16* base; int K; int per;
  __device__ __forceinline__ const void* w(int row, int) const { return base + (size_t)row * K; }
  __device__ __forceinline__ int xo(int row) const { return (row / per) * K; } };
struct VupRows { const bf16* kvb;
  __device__ __forceinline__ const void* w(int row, int) const {
    return kvb + ((size_t)(row / VD) * (NOPE + VD) + NOPE + row % VD) * KVR; }
  __device__ __forceinline__ int xo(int row) const { return (row / VD) * KVR; } };

// ------------------------------------------------------------------ params
struct KP {
  const long long* L;                           // [NLAYER][NF]
  const bf16* embed; const bf16* fnorm; const bf16* lmhead;
  const bf16* cosT; const bf16* sinT;           // [MAXPOS][ROPE/2]
  bf16* x;
  bf16* zbuf; bf16* xbc; float* dtb; bf16* ybuf;
  float* logits; bf16* lat_raw; bf16* act_sh; bf16* sh_out; bf16* act_e; float* part_e;
  bf16* qkva; bf16* qnope; bf16* qpe; bf16* qlat; float* qper;
  float* apm; float* apl; float* apo; int* acnt; bf16* outlat; bf16* vout;
  float* bval; int* bidx;
  const int* forced; int* out; int* tok;
  long long* ts;                                 // per-layer timestamps for step ts_step, or null
  int nforced; int nsteps; int pos0; int ts_step;
  float eps; float gn_eps; float scale; float att_scale;
};

__device__ __forceinline__ long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return (long long)t;
}

#define LP(f, T) reinterpret_cast<T>(L[(f)])

__device__ void mamba_layer(const KP& P, const long long* L, float* xs, float* red, float* part,
                            cg::grid_group& grid) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gw = blockIdx.x * NWARP + warp, GW = gridDim.x * NWARP;
  __shared__ float gred[NG][NWARP];
  __shared__ float grs[NG];
  rms_to_smem(P.x, LP(F_LN, const bf16*), xs, HID, P.eps, red);
  gemv<1, false>(NIN, HID, xs, PlainRows{LP(F_M_IN, const void*), HID, 2},
                 MambaInEpi{P.zbuf, LP(F_M_CST, bf16*), LP(F_M_CW, const bf16*), LP(F_M_CB, const bf16*),
                            P.xbc, LP(F_M_DTB, const float*), P.dtb}, part);
  grid.sync();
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
  grid.sync();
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
  gemv<1, false>(HID, DIN, xs, PlainRows{LP(F_M_OUT, const void*), DIN, 2}, ResidEpi{P.x}, part);
  grid.sync();
}

__device__ void moe_layer(const KP& P, const long long* L, float* sm, float* red, float* part,
                          cg::grid_group& grid) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ int ids[TOPK];
  __shared__ float wts[TOPK];
  rms_to_smem(P.x, LP(F_LN, const bf16*), sm, HID, P.eps, red);
  gemv<1, true>(NE, HID, sm, PlainRows{LP(F_E_RT, const void*), HID, 4}, F32Epi{P.logits}, part);
  gemv<1, false>(LAT, HID, sm, PlainRows{LP(F_E_L1, const void*), HID, 2}, StoreEpi{P.lat_raw}, part);
  gemv<2, false>(SFF, HID, sm, PairRows{LP(F_E_SG, const bf16*), LP(F_E_SU, const bf16*), HID},
                 SwiGLUEpi{P.act_sh}, part);
  grid.sync();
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
  gemv<2, false>(TOPK * FF, LAT, sm, ExpertPairRows{LP(F_E_EG, const bf16*), LP(F_E_EU, const bf16*), ids},
                 ExpertActEpi{P.act_e, wts}, part);
  gemv<1, false>(HID, SFF, sm + LAT, PlainRows{LP(F_E_SD, const void*), SFF, 2}, StoreEpi{P.sh_out}, part);
  grid.sync();
  for (int i = tid; i < TOPK * FF; i += NTH) sm[i] = ldb(P.act_e + i);
  __syncthreads();
  gemv<1, false>(TOPK * LAT, FF, sm, ExpertDownRows{LP(F_E_ED, const bf16*), ids}, PartEpi{P.part_e}, part);
  grid.sync();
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
  gemv<1, false>(HID, LAT, sm, PlainRows{LP(F_E_L2, const void*), LAT, 2}, MoEOutEpi{P.x, P.sh_out}, part);
  grid.sync();
}

__device__ void mla_layer(const KP& P, const long long* L, int pos, float* sm, float* red, float* part,
                          cg::grid_group& grid) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  bf16* ckv = LP(F_A_CKV, bf16*);
  bf16* kpe = LP(F_A_KPE, bf16*);
  // A: [q_down | kv_down]
  rms_to_smem(P.x, LP(F_LN, const bf16*), sm, HID, P.eps, red);
  gemv<1, false>(QLR + KVR + ROPE, HID, sm, PlainRows{LP(F_A_QKVA, const void*), HID, 2},
                 StoreEpi{P.qkva}, part);
  grid.sync();
  // B: q_layernorm + q_up; block 0 writes the latent + roped key into the cache
  rms_to_smem(P.qkva, LP(F_A_QN, const bf16*), sm, QLR, 1e-6f, red);
  if (blockIdx.x == 0) {
    float* cn = sm + QLR;                         // scratch after the q latent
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
  gemv<1, false>(AH * QHD, QLR, sm, PlainRows{LP(F_A_QB, const void*), QLR, 2}, QbEpi{P.qnope, P.qpe}, part);
  grid.sync();
  // C: absorb W_UK into q; rope(q_pe)
  for (int i = tid; i < AH * NOPE; i += NTH) sm[i] = ldb(P.qnope + i);
  __syncthreads();
  gemv<1, false>(AH * KVR, NOPE, sm, HeadRows{LP(F_A_UKT, const bf16*), NOPE, KVR}, StoreEpi{P.qlat}, part);
  if (blockIdx.x == 0)
    for (int e = tid; e < AH * ROPE / 2; e += NTH) {
      const int h = e / (ROPE / 2), i = e % (ROPE / 2);
      const float x0 = ldb(P.qpe + h * ROPE + 2 * i), x1 = ldb(P.qpe + h * ROPE + 2 * i + 1);
      const float c = b2f(P.cosT[(size_t)pos * (ROPE / 2) + i]), s = b2f(P.sinT[(size_t)pos * (ROPE / 2) + i]);
      P.qper[h * ROPE + 2 * i] = rndb(x0 * c - x1 * s);
      P.qper[h * ROPE + 2 * i + 1] = rndb(x1 * c + x0 * s);
    }
  grid.sync();
  // D: attention over the latent cache in 32-position chunks, merged by the last block
  {
    const int T = pos + 1, nitem = (T + ACH - 1) / ACH;
    float* Ql = sm;                               // [AH][KVR]
    float* Qp = Ql + AH * KVR;                    // [AH][ROPE]
    float* Ks = Qp + AH * ROPE;                   // [ACH][KST]
    bf16* Cs = reinterpret_cast<bf16*>(Ks + ACH * KST);   // [ACH][CST]
    for (int item = blockIdx.x; item < nitem; item += gridDim.x) {
      const int t0 = item * ACH, n = min(ACH, T - t0);
      __syncthreads();
      for (int i = tid; i < AH * KVR; i += NTH) Ql[i] = ldb(P.qlat + i);
      for (int i = tid; i < AH * ROPE; i += NTH) Qp[i] = __ldcg(P.qper + i);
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
  grid.sync();
  // D2: merge the chunks over the WHOLE grid, one (head, latent) output per thread, one online
  // pass. (eka_mk_full v1 merged in the last block alone: ~1.5 M dependent reads per layer.)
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
  grid.sync();
  // E: W_UV per head (latent 256 -> 128)
  for (int i = tid; i < AH * KVR; i += NTH) sm[i] = ldb(P.outlat + i);
  __syncthreads();
  gemv<1, false>(AH * VD, KVR, sm, VupRows{LP(F_A_KVB, const bf16*)}, StoreEpi{P.vout}, part);
  grid.sync();
  // F: o_proj + residual
  for (int i = tid; i < AH * VD; i += NTH) sm[i] = ldb(P.vout + i);
  __syncthreads();
  gemv<1, false>(HID, AH * VD, sm, PlainRows{LP(F_A_O, const void*), AH * VD, 2}, ResidEpi{P.x}, part);
  grid.sync();
}

__global__ void __launch_bounds__(NTH, 2) eka_mk(KP P) {
  cg::grid_group grid = cg::this_grid();
  extern __shared__ __align__(16) float sm[];
  __shared__ float red[NWARP + 1];
  __shared__ float part[NWARP * 2];
  __shared__ float wv[NWARP];
  __shared__ int wi[NWARP];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gt = blockIdx.x * NTH + tid, GT = gridDim.x * NTH;
  const int gw = blockIdx.x * NWARP + warp, GW = gridDim.x * NWARP;
  for (int step = 0; step < P.nsteps; ++step) {
    const int pos = P.pos0 + step;
    const bool pr = (P.ts != nullptr) && (step == P.ts_step) && blockIdx.x == 0 && tid == 0;
    int sk = 0;
    if (pr) P.ts[sk++] = gtime();
    const int tk = (step < P.nforced) ? P.forced[step] : __ldcg(P.tok);
    for (int i = gt; i < HID; i += GT) P.x[i] = P.embed[(size_t)tk * HID + i];
    grid.sync();
    if (pr) P.ts[sk++] = gtime();
    for (int l = 0; l < NLAYER; ++l) {
      const long long* L = P.L + (size_t)l * NF;
      const int ty = (int)L[F_TYPE];
      if (ty == 0) mamba_layer(P, L, sm, red, part, grid);
      else if (ty == 1) moe_layer(P, L, sm, red, part, grid);
      else mla_layer(P, L, pos, sm, red, part, grid);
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
    grid.sync();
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
    grid.sync();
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
  p.apm = (float*)pt[i++]; p.apl = (float*)pt[i++]; p.apo = (float*)pt[i++]; p.acnt = (int*)pt[i++];
  p.outlat = (bf16*)pt[i++]; p.vout = (bf16*)pt[i++]; p.bval = (float*)pt[i++]; p.bidx = (int*)pt[i++];
  p.forced = (const int*)pt[i++]; p.out = (int*)pt[i++]; p.tok = (int*)pt[i++];
  p.ts = (long long*)pt[i++];
  p.nforced = (int)iv[0]; p.nsteps = (int)iv[1]; p.pos0 = (int)iv[2]; p.ts_step = (int)iv[3];
  p.eps = (float)fv[0]; p.gn_eps = (float)fv[1]; p.scale = (float)fv[2]; p.att_scale = (float)fv[3];
  void* args[] = {(void*)&p};
  return (int64_t)cudaLaunchCooperativeKernel((const void*)eka_mk, dim3((unsigned)grid), dim3(NTH),
                                              args, SMF * sizeof(float), 0);
}

std::vector<int64_t> info() {
  int d = 0, n = 0, occ = 0;
  cudaGetDevice(&d);
  cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
  cudaFuncSetAttribute(eka_mk, cudaFuncAttributeMaxDynamicSharedMemorySize, SMF * sizeof(float));
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, eka_mk, NTH, SMF * sizeof(float));
  cudaFuncAttributes a;
  cudaFuncGetAttributes(&a, eka_mk);
  return {(int64_t)n, (int64_t)occ, (int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)(SMF * 4)};
}

std::string err(int64_t e) { return std::string(cudaGetErrorString((cudaError_t)e)); }
"""

CPP_SRC = r"""
#include <vector>
#include <string>
#include <cstdint>
int64_t launch(std::vector<int64_t> pt, std::vector<int64_t> iv, std::vector<double> fv, int64_t grid);
std::vector<int64_t> info();
std::string err(int64_t e);
"""

F_IDX = dict(TYPE=0, LN=1, M_IN=2, M_CW=3, M_CB=4, M_A=5, M_D=6, M_DTB=7, M_GN=8, M_OUT=9,
             M_CST=10, M_SST=11, E_RT=12, E_BIAS=13, E_L1=14, E_N1=15, E_N2=16, E_L2=17,
             E_SG=18, E_SU=19, E_SD=20, E_EG=21, E_EU=22, E_ED=23, A_QKVA=24, A_QN=25, A_KVN=26,
             A_QB=27, A_UKT=28, A_KVB=29, A_O=30, A_CKV=31, A_KPE=32)
NF = 33


@app.function(image=mk_image, gpu="H100", volumes={"/vol": VOL}, timeout=2 * 3600, memory=131072)
def mk_side():
    import glob
    import json
    import math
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

    # ---- the HF / Eka-vLLM YaRN table (eka_v1.py _compute_cos_sin_cache), GPT-J pairs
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

    # ---- build
    defs = dict(HID=HID, DIN=DIN, NH=NH, HP=HP, NS=NS, NG=NG, LAT=LAT, FF=FF, SFF=SFF, NE=NE,
                TOPK=TOPK, AH=AH, QLR=QLR, KVR=KVR, NOPE=NOPE, ROPE=ROPE, VD=VD, VOCAB=VOCAB,
                NLAYER=NLAYER, MAXPOS=MAXPOS)
    flags = ["-O3", "-gencode=arch=compute_90,code=sm_90", "-lineinfo", "-std=c++17"]
    flags += ["-DMK_%s=%d" % (k, v) for k, v in defs.items()]
    t0 = time.time()
    ext = cpp_extension.load_inline(name="eka_mk_full_v2", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                                    functions=["launch", "info", "err"], extra_cuda_cflags=flags,
                                    extra_cflags=["-O3"])
    nsm, occ, regs, spill, smb = ext.info()
    grid = nsm * occ
    print("built in %.0f s | %d SMs x %d = grid %d | %d regs | %d B spill | %d B dyn smem"
          % (time.time() - t0, nsm, occ, grid, regs, spill, smb))
    assert occ >= 1, "the kernel does not fit one block per SM"

    # ---- weights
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

    keep = []                                       # every tensor the table points at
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
            put("A_QB", gb(a + "linear_q_up_proj.weight"))
            kvb = gb(a + "linear_kv_up_proj.weight")                 # [AH*(NOPE+VD), KVR]
            assert kvb.shape == (AH * (NOPE + VD), KVR), kvb.shape
            ukT = kvb.view(AH, NOPE + VD, KVR)[:, :NOPE, :].transpose(1, 2).contiguous()  # [AH, KVR, NOPE]
            put("A_UKT", ukT)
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
    print("weights loaded in %.0f s | %.1f GB on the GPU" % (time.time() - t0, torch.cuda.memory_allocated() / 1e9))

    def z(n, dt=bf):
        return torch.zeros(n, dtype=dt, device=dev)
    NIT = (MAXPOS + 31) // 32
    S = dict(x=z(HID), zbuf=z(DIN), xbc=z(NCONV), dtb=z(NH, torch.float32), ybuf=z(DIN),
             logits=z(NE, torch.float32), lat_raw=z(LAT), act_sh=z(SFF), sh_out=z(HID),
             act_e=z(TOPK * FF), part_e=z(TOPK * LAT, torch.float32), qkva=z(QLR + KVR + ROPE),
             qnope=z(AH * NOPE), qpe=z(AH * ROPE), qlat=z(AH * KVR), qper=z(AH * ROPE, torch.float32),
             apm=z(NIT * AH, torch.float32), apl=z(NIT * AH, torch.float32),
             apo=z(NIT * AH * KVR, torch.float32), acnt=z(1, torch.int32), outlat=z(AH * KVR),
             vout=z(AH * VD), bval=z(grid, torch.float32), bidx=z(grid, torch.int32),
             forced=z(MAXPOS, torch.int32), out=z(MAXPOS, torch.int32), tok=z(1, torch.int32))
    ORDER = ["x", "zbuf", "xbc", "dtb", "ybuf", "logits", "lat_raw", "act_sh", "sh_out", "act_e",
             "part_e", "qkva", "qnope", "qpe", "qlat", "qper", "apm", "apl", "apo", "acnt", "outlat",
             "vout", "bval", "bidx", "forced", "out", "tok"]
    PT = [TABLE.data_ptr(), EMB.data_ptr(), FNORM.data_ptr(), LMH.data_ptr(), COS.data_ptr(),
          SIN.data_ptr()] + [S[k].data_ptr() for k in ORDER]

    TS = torch.zeros(NLAYER + 4, dtype=torch.int64, device=dev)

    def reset():
        for t in STATES + CACHES:
            t.zero_()
        S["acnt"].zero_()

    def run(forced, nsteps, pos0, start_tok=None, prof_step=-1):
        if forced:
            S["forced"][:len(forced)].copy_(torch.tensor(forced, dtype=torch.int32))
        if start_tok is not None:
            S["tok"].fill_(int(start_tok))
        pt = PT + [TS.data_ptr() if prof_step >= 0 else 0]
        e = ext.launch(pt, [len(forced), int(nsteps), int(pos0), int(max(prof_step, 0))],
                       [EPS, 1e-5, SCALE, ATT_SCALE], grid)
        if e != 0:
            raise RuntimeError("launch failed: " + ext.err(e))

    # ---- correctness: teacher-forced agreement, then free-run divergence
    print("=" * 78)
    agree_all, ntot = 0, 0
    for i, r in enumerate(ref["ref"]):
        p, g = r["prompt"], r["gen"]
        reset()
        seq = p + g[:-1]
        t0 = time.time()
        run(seq, len(seq), 0)
        torch.cuda.synchronize()
        out = S["out"][:len(seq)].tolist()
        pred = out[len(p) - 1:len(p) - 1 + len(g)]
        agree = sum(int(a == b) for a, b in zip(pred, g))
        agree_all += agree
        ntot += len(g)
        reset()
        run(p, len(p) + len(g), 0)
        torch.cuda.synchronize()
        free = S["out"][len(p) - 1:len(p) - 1 + len(g)].tolist()
        div = next((k for k in range(len(g)) if free[k] != g[k]), -1)
        print("check %d | teacher-forced: our argmax = vLLM's next token on %d / %d steps | free run"
              " matches vLLM for the first %s tokens | %.1f s"
              % (i, agree, len(g), ("all %d" % len(g)) if div < 0 else str(div), time.time() - t0))

    # ---- speed: 1,024-token prompt as prefill, then 1,024 decode steps in one launch
    import random
    rng = random.Random(123)
    p = [rng.randrange(1000, VOCAB - 1000) for _ in range(PROMPT_LEN)]
    reset()
    run(p, len(p), 0)
    torch.cuda.synchronize()
    last = int(S["out"][len(p) - 1])
    reset_states = [t.clone() for t in STATES + CACHES]
    times = []
    for rep in range(3):
        for t, s0 in zip(STATES + CACHES, reset_states):
            t.copy_(s0)
        torch.cuda.synchronize()
        t0 = time.time()
        run([], GEN_LEN, len(p), start_tok=last)
        torch.cuda.synchronize()
        times.append(1000.0 * (time.time() - t0) / GEN_LEN)
    mk_ms = sorted(times)[1]

    # ---- where a decode step goes: globaltimer after every layer, one step at ctx ~1,088
    PROF = 64
    for t, s0 in zip(STATES + CACHES, reset_states):
        t.copy_(s0)
    run([], PROF, len(p), start_tok=last, prof_step=PROF - 1)
    torch.cuda.synchronize()
    ts = TS.tolist()
    ctx = len(p) + PROF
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
    QHD = NOPE + ROPE
    byts = {"M": (( (DIN + NCONV + NH) * HID + HID * DIN) * 2 + NH * HP * NS * 2 * 2),
            "E": (NE * HID * 4 + (2 * LAT * HID + 3 * SFF * HID + TOPK * 3 * FF * LAT) * 2),
            "*": (((QLR + KVR + ROPE) * HID + AH * QHD * QLR + AH * KVR * NOPE + AH * VD * KVR
                   + HID * AH * VD) * 2 + ctx * (KVR + ROPE) * 2)}
    per = {"M": [], "E": [], "*": []}
    for l, ty in enumerate(pat):
        per[ty].append((ts[2 + l] - ts[1 + l]) / 1e3)
    emb_us = (ts[1] - ts[0]) / 1e3
    lm_us = (ts[NLAYER + 2] - ts[NLAYER + 1]) / 1e3
    tot_us = (ts[NLAYER + 2] - ts[0]) / 1e3
    print("=" * 78)
    print("one decode step at context %d, %.0f GB/s copy rate (total %.0f us)" % (ctx, BW, tot_us))
    print("%-10s %5s %10s %12s %12s %8s" % ("part", "count", "total us", "us / layer", "floor us", "x floor"))
    for ty, nm in (("M", "Mamba-2"), ("E", "latent MoE"), ("*", "MLA")):
        v = per[ty]
        fl = 1e6 * byts[ty] / (BW * 1e9)
        print("%-10s %5d %10.0f %12.1f %12.1f %8.2f" % (nm, len(v), sum(v), sum(v) / len(v), fl,
                                                        (sum(v) / len(v)) / fl))
    lm_fl = 1e6 * VOCAB * HID * 2 / (BW * 1e9)
    print("%-10s %5d %10.0f %12.1f %12.1f %8.2f" % ("lm_head", 1, lm_us, lm_us, lm_fl, lm_us / lm_fl))
    print("%-10s %5d %10.0f" % ("embed", 1, emb_us))

    # ---- the table
    vl = {r["batch"]: r for r in ref["rows"]}
    print("=" * 78)
    print("teacher-forced agreement with vLLM over %d steps: %.2f%%" % (ntot, 100.0 * agree_all / max(ntot, 1)))
    print("%6s %14s %12s %14s %12s %10s" % ("batch", "vLLM ms/step", "vLLM tok/s", "MK ms/step", "MK tok/s", "speedup"))
    for B in BATCHES:
        v = vl.get(B)
        if v is None:
            continue
        if B == 1:
            print("%6d %14.2f %12.0f %14.2f %12.0f %9.2fx" % (B, v["ms_step"], 1000.0 / v["ms_step"], mk_ms,
                                                             1000.0 / mk_ms, v["ms_step"] / mk_ms))
        else:
            print("%6d %14.2f %12.0f %14s %12s %10s" % (B, v["ms_step"], B * 1000.0 / v["ms_step"], "-", "-", "-"))
    print("  batch 8/32/100: no megakernel. eka_vllm_bench.py measured vLLM at 1.15x / 0.85x / 0.95x of the")
    print("  bytes floor there (each step reads 32% / 78% / 99% of all experts), so a batched megakernel")
    print("  could gain at most ~15% at batch 8 and nothing at 32 or 100.")
    print("  MK decode reps (ms/step): %s" % " ".join("%.3f" % t for t in times))


@app.local_entrypoint()
def main(skip_vllm: bool = False):
    # --skip-vllm reuses the vLLM numbers and greedy references already in the Volume
    if not skip_vllm:
        vllm_side.remote()
    mk_side.remote()
