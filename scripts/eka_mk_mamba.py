"""eka_mk_mamba.py -- EKA-1 batch-1 megakernel, piece 1: ONE Mamba-2 decode layer.

The full batch-1 megakernel is 23 Mamba-2 + 23 latent-MoE + 6 MLA layers + lm_head in one
launch. This file builds and proves the most numerous and fiddliest piece first, alone:

  one cooperative launch per token per layer, 2 grid barriers:
    A  pre-RMSNorm (fp32 stats, weight in fp32, one bf16 rounding) -> in_proj GEMV over the
       packed [z | x | B | C | dt] rows (2688 -> 10,304). Each row's EPILOGUE finishes its
       own channel at once: z is stored; an x/B/C row runs its 4-tap causal conv (shift the
       window, fp32 FMA per tap from the bias, fast-math SiLU, as the Eka vLLM patch does);
       a dt row stores softplus(dt + dt_bias) (threshold 20). No extra barrier for any of it.
    B  the SSM, one warp per (head, head-dim) row: state = state*exp(dt*A) + (B*dt)*x, stored
       in the state dtype; y = sum_n state*C (fp32, the unrounded state) + D*x.
    C  gated group RMSNorm: RMS(y * silu(z)) over 8 groups of 512, eps 1e-5, weight in fp32,
       one rounding; then out_proj GEMV (4096 -> 2688) and the bf16 residual add.

Checked against a PyTorch reference written from modeling_eka.py's decode path (fp32 maths,
the same bf16 rounding points), over 64 consecutive steps on layers 0 and 2, with the
recurrent state carried by both sides independently. Then timed against the bytes floor.

Run from this folder:   modal run eka_mk_mamba.py
Needs the checkpoint already in the Volume (eka_vllm_bench.py put it there). ~5 min of H100.
"""
import os

import modal

LAYERS = (0, 2)          # both are 'M' in MEMEM*E...
STEPS = 64               # consecutive decode steps compared against the reference
TIME_STEPS = 200
STATE_F32 = False        # False: bf16 SSM state, as vLLM's default cache dtype
CANARY_MIN_COS = 0.999

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
REPO_DIR = "/vol/repo"
image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .pip_install("torch", index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("ninja", "numpy", "safetensors")
         .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "9.0"}))
app = modal.App("eka1-mk-mamba")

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
#define NTH 512
#define NWARP (NTH / 32)
#define NCONV (DIN + 2 * NG * NS)
#define NIN (DIN + NCONV + NH)
#define GS (DIN / NG)
#define CW 4
#define MAX2(a, b) ((a) > (b) ? (a) : (b))
#if MK_STATE_F32
typedef float SST;
#define LDS(p) (*(p))
#define STS(p, v) (*(p) = (v))
#else
typedef __nv_bfloat16 SST;
#define LDS(p) __bfloat162float(*(p))
#define STS(p, v) (*(p) = __float2bfloat16_rn(v))
#endif
typedef __nv_bfloat16 bf16;

static_assert(HID % 8 == 0 && DIN % 8 == 0, "uint4 rows");
static_assert(NS == 128, "a warp holds 4 state values per lane");
static_assert(GS == NTH, "one gated-norm element per thread per group");
static_assert(NH % NG == 0, "heads per group");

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

// fp32 dot of one bf16 weight row with an fp32 vector in smem
template <int K>
__device__ __forceinline__ float dot_row(const bf16* __restrict__ wrow, const float* __restrict__ xs,
                                         int lane) {
  const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
  float a0 = 0.f, a1 = 0.f;
  #pragma unroll 4
  for (int c = lane; c < K / 8; c += 32) {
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

struct MP {
  const bf16* ln_w; const bf16* w_in; const bf16* conv_w; const bf16* conv_b;
  const float* A; const float* Dp; const float* dt_bias; const bf16* gn_w; const bf16* w_out;
  const bf16* h_in; bf16* h_out; bf16* conv_state; SST* ssm_state;
  bf16* zbuf; bf16* xbc; float* dtb; bf16* ybuf;
  float eps; float gn_eps;
};

__global__ void __launch_bounds__(NTH, 2) mamba_step(MP P) {
  cg::grid_group grid = cg::this_grid();
  __shared__ __align__(16) float xs[MAX2(HID, DIN)];
  __shared__ float red[NWARP + 1];
  __shared__ float gred[NG][NWARP];
  __shared__ float grs[NG];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gw = blockIdx.x * NWARP + warp, GW = gridDim.x * NWARP;

  // ---- A: pre-norm + in_proj, conv / dt in each row's epilogue
  {
    float ss = 0.f;
    for (int i = tid; i < HID; i += NTH) { const float v = b2f(P.h_in[i]); ss += v * v; }
    ss = block_sum(ss, red);
    const float r = rsqrtf(ss / (float)HID + P.eps);
    for (int i = tid; i < HID; i += NTH) xs[i] = rndb(b2f(P.h_in[i]) * r * b2f(P.ln_w[i]));
    __syncthreads();
  }
  for (int row = gw; row < NIN; row += GW) {
    const float d = dot_row<HID>(P.w_in + (size_t)row * HID, xs, lane);
    if (lane == 0) {
      const float v = rndb(d);
      if (row < DIN) {
        P.zbuf[row] = f2b(v);
      } else if (row < DIN + NCONV) {
        const int c = row - DIN;
        bf16* st = P.conv_state + (size_t)c * CW;
        const float s1 = b2f(st[1]), s2 = b2f(st[2]), s3 = b2f(st[3]);
        st[0] = f2b(s1); st[1] = f2b(s2); st[2] = f2b(s3); st[3] = f2b(v);
        const bf16* w = P.conv_w + (size_t)c * CW;
        float acc = b2f(P.conv_b[c]);
        acc = fmaf(b2f(w[0]), s1, acc);
        acc = fmaf(b2f(w[1]), s2, acc);
        acc = fmaf(b2f(w[2]), s3, acc);
        acc = fmaf(b2f(w[3]), v, acc);
        P.xbc[c] = f2b(acc / (1.f + __expf(-acc)));
      } else {
        const int h = row - DIN - NCONV;
        const float t = v + P.dt_bias[h];
        P.dtb[h] = (t <= 20.f) ? log1pf(expf(t)) : t;
      }
    }
  }
  grid.sync();

  // ---- B: SSM, one warp per (head, head-dim) row, 4 state values per lane
  for (int hp = gw; hp < NH * HP; hp += GW) {
    const int h = hp / HP, p = hp % HP, g = h / (NH / NG);
    const float x = ldb(P.xbc + h * HP + p);
    const float dt = __ldcg(P.dtb + h);
    const float dA = expf(dt * P.A[h]);
    SST* srow = P.ssm_state + (size_t)hp * NS;
    float y = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int n = lane * 4 + j;
      const float Bn = ldb(P.xbc + DIN + g * NS + n);
      const float Cn = ldb(P.xbc + DIN + NG * NS + g * NS + n);
      const float s = LDS(srow + n) * dA + (Bn * dt) * x;
      STS(srow + n, s);
      y = fmaf(s, Cn, y);
    }
    y = warp_sum(y);
    if (lane == 0) P.ybuf[hp] = f2b(y + x * P.Dp[h]);
  }
  grid.sync();

  // ---- C: gated group RMSNorm (every block, redundantly) + out_proj + residual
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
  for (int row = gw; row < HID; row += GW) {
    const float d = dot_row<DIN>(P.w_out + (size_t)row * DIN, xs, lane);
    if (lane == 0) P.h_out[row] = f2b(b2f(P.h_in[row]) + rndb(d));
  }
}

int64_t launch(std::vector<int64_t> pt, std::vector<double> fv, int64_t grid) {
  MP p;
  p.ln_w = (const bf16*)pt[0];  p.w_in = (const bf16*)pt[1];   p.conv_w = (const bf16*)pt[2];
  p.conv_b = (const bf16*)pt[3]; p.A = (const float*)pt[4];    p.Dp = (const float*)pt[5];
  p.dt_bias = (const float*)pt[6]; p.gn_w = (const bf16*)pt[7]; p.w_out = (const bf16*)pt[8];
  p.h_in = (const bf16*)pt[9];   p.h_out = (bf16*)pt[10];      p.conv_state = (bf16*)pt[11];
  p.ssm_state = (SST*)pt[12];    p.zbuf = (bf16*)pt[13];       p.xbc = (bf16*)pt[14];
  p.dtb = (float*)pt[15];        p.ybuf = (bf16*)pt[16];
  p.eps = (float)fv[0]; p.gn_eps = (float)fv[1];
  void* args[] = {(void*)&p};
  return (int64_t)cudaLaunchCooperativeKernel((const void*)mamba_step, dim3((unsigned)grid),
                                              dim3(NTH), args, 0, 0);
}

std::vector<int64_t> info() {
  int d = 0, n = 0, occ = 0;
  cudaGetDevice(&d);
  cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, mamba_step, NTH, 0);
  cudaFuncAttributes a;
  cudaFuncGetAttributes(&a, mamba_step);
  return {(int64_t)n, (int64_t)occ, (int64_t)a.numRegs, (int64_t)a.localSizeBytes};
}

std::string err(int64_t e) { return std::string(cudaGetErrorString((cudaError_t)e)); }
"""

CPP_SRC = r"""
#include <vector>
#include <string>
#include <cstdint>
int64_t launch(std::vector<int64_t> pt, std::vector<double> fv, int64_t grid);
std::vector<int64_t> info();
std::string err(int64_t e);
"""


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=1800, memory=32768)
def run():
    import json
    import time

    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from torch.utils import cpp_extension

    dev = "cuda"
    bf = torch.bfloat16
    cfg = json.load(open(os.path.join(REPO_DIR, "config.json")))
    HID = cfg["hidden_size"]
    NH, HP, NS, NG = (cfg["mamba_num_heads"], cfg["mamba_head_dim"], cfg["mamba_state_dim"],
                      cfg["mamba_num_groups"])
    DIN = NH * HP
    NCONV = DIN + 2 * NG * NS
    EPS, GN_EPS = float(cfg["rms_norm_eps"]), 1e-5
    pat = cfg["hybrid_override_pattern"]
    for L in LAYERS:
        assert pat[L] == "M", "layer %d is %r, not a Mamba layer" % (L, pat[L])
    # name -> shard map from the shard headers (this checkpoint ships no index json)
    import glob
    idx = {}
    shards = sorted(glob.glob(os.path.join(REPO_DIR, "*.safetensors")))
    assert shards, "no .safetensors files in %s: run eka_vllm_bench.py first" % REPO_DIR
    for sh in shards:
        with safe_open(sh, "pt", device="cpu") as f:
            for k in f.keys():
                idx[k] = os.path.basename(sh)
    print("checkpoint: %d tensors in %d shards" % (len(idx), len(shards)))

    def get(name):
        with safe_open(os.path.join(REPO_DIR, idx[name]), "pt", device="cpu") as f:
            return f.get_tensor(name)

    # ---------------------------------------------------------------- build
    defs = dict(HID=HID, DIN=DIN, NH=NH, HP=HP, NS=NS, NG=NG, STATE_F32=int(STATE_F32))
    flags = ["-O3", "-gencode=arch=compute_90,code=sm_90", "-lineinfo", "-std=c++17"]
    flags += ["-DMK_%s=%d" % (k, v) for k, v in defs.items()]
    t0 = time.time()
    ext = cpp_extension.load_inline(name="eka_mamba_step_%d" % int(STATE_F32),
                                    cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                                    functions=["launch", "info", "err"],
                                    extra_cuda_cflags=flags, extra_cflags=["-O3"])
    nsm, occ, regs, spill = ext.info()
    grid = nsm * occ
    print("built in %.0f s | %d SMs x %d blocks = grid %d | %d regs | %d B spill"
          % (time.time() - t0, nsm, occ, grid, regs, spill))
    assert occ >= 1

    # copy bandwidth, for the floor
    a = torch.ones(512 * 1024 ** 2, dtype=bf, device=dev)
    b = torch.empty_like(a)
    for _ in range(3):
        b.copy_(a)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(20):
        b.copy_(a)
    e1.record()
    torch.cuda.synchronize()
    BW = 2.0 * a.numel() * 2 * 20 / (e0.elapsed_time(e1) / 1000.0) / 1e9
    del a, b
    emb_w = get("model.embedding.word_embeddings.weight").to(dev, bf)
    sdt = torch.float32 if STATE_F32 else bf

    for L in LAYERS:
        pre = "model.decoder.layers.%d.mixer." % L
        W = {}
        W["ln"] = get(pre + "in_proj.layer_norm_weight").to(dev, bf).contiguous()
        W["w_in"] = torch.cat([get(pre + "in_proj.weight." + s) for s in ("z", "x", "B", "C", "dt")],
                              0).to(dev, bf).contiguous()
        W["conv_w"] = torch.cat([get(pre + "conv1d.weight." + s).reshape(-1, 4)
                                 for s in ("x", "B", "C")], 0).to(dev, bf).contiguous()
        W["conv_b"] = torch.cat([get(pre + "conv1d.bias." + s) for s in ("x", "B", "C")],
                                0).to(dev, bf).contiguous()
        W["A"] = (-torch.exp(get(pre + "A_log").float())).to(dev).contiguous()
        W["D"] = get(pre + "D").float().to(dev).contiguous()
        W["dt_bias"] = get(pre + "dt_bias").float().to(dev).contiguous()
        W["gn"] = get(pre + "norm.weight").to(dev, bf).contiguous()
        W["w_out"] = get(pre + "out_proj.weight").to(dev, bf).contiguous()
        assert W["w_in"].shape == (DIN + NCONV + NH, HID), W["w_in"].shape
        assert W["conv_w"].shape == (NCONV, 4) and W["w_out"].shape == (HID, DIN)

        # ------------------------------------------------ the PyTorch reference
        def ref_step(h, conv_st, ssm_st):
            hf = h.float()
            xn = (hf * torch.rsqrt(hf.pow(2).mean() + EPS) * W["ln"].float()).to(bf)
            zxbcdt = F.linear(xn.view(1, -1), W["w_in"]).view(-1)
            z, xbc, dt = zxbcdt.split([DIN, NCONV, NH])
            conv_st.copy_(torch.cat([conv_st[:, 1:], xbc.view(-1, 1)], 1))
            co = (conv_st.float() * W["conv_w"].float()).sum(-1) + W["conv_b"].float()
            xbc = F.silu(co).to(bf)
            x, Bm, Cm = xbc.split([DIN, NG * NS, NG * NS])
            dt = F.softplus(dt.float() + W["dt_bias"])
            dA = torch.exp(dt * W["A"])                                     # (NH,)
            xh = x.float().view(NH, HP)
            Bg = Bm.float().view(NG, NS).repeat_interleave(NH // NG, 0)     # (NH, NS)
            Cg = Cm.float().view(NG, NS).repeat_interleave(NH // NG, 0)
            s = ssm_st.float() * dA.view(NH, 1, 1) + (Bg * dt.view(NH, 1)).view(NH, 1, NS) * xh.view(NH, HP, 1)
            ssm_st.copy_(s.to(ssm_st.dtype))
            y = (s * Cg.view(NH, 1, NS)).sum(-1) + xh * W["D"].view(NH, 1)
            y = y.to(bf).view(-1)
            g = (y.float() * F.silu(z.float())).view(NG, -1)
            g = g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + GN_EPS)
            yn = (g.view(-1) * W["gn"].float()).to(bf)
            out = F.linear(yn.view(1, -1), W["w_out"]).view(-1)
            return (h + out).to(bf)

        # ------------------------------------------------ the kernel's buffers
        conv_k = torch.zeros(NCONV, 4, dtype=bf, device=dev)
        ssm_k = torch.zeros(NH, HP, NS, dtype=sdt, device=dev)
        conv_r, ssm_r = conv_k.clone(), ssm_k.clone()
        h_in = torch.zeros(HID, dtype=bf, device=dev)
        h_out = torch.zeros(HID, dtype=bf, device=dev)
        zbuf = torch.zeros(DIN, dtype=bf, device=dev)
        xbc = torch.zeros(NCONV, dtype=bf, device=dev)
        dtb = torch.zeros(NH, dtype=torch.float32, device=dev)
        ybuf = torch.zeros(DIN, dtype=bf, device=dev)
        PT = [W["ln"].data_ptr(), W["w_in"].data_ptr(), W["conv_w"].data_ptr(),
              W["conv_b"].data_ptr(), W["A"].data_ptr(), W["D"].data_ptr(),
              W["dt_bias"].data_ptr(), W["gn"].data_ptr(), W["w_out"].data_ptr(),
              h_in.data_ptr(), h_out.data_ptr(), conv_k.data_ptr(), ssm_k.data_ptr(),
              zbuf.data_ptr(), xbc.data_ptr(), dtb.data_ptr(), ybuf.data_ptr()]

        def kstep():
            e = ext.launch(PT, [EPS, GN_EPS], grid)
            if e != 0:
                raise RuntimeError("cooperative launch failed: " + ext.err(e))

        # ------------------------------------------------ canary: 64 steps, states carried
        g = torch.Generator().manual_seed(L)
        toks = torch.randint(1000, emb_w.shape[0] - 1000, (STEPS,), generator=g).tolist()
        worst_cos, worst_rel, stats = 1.0, 0.0, []
        with torch.no_grad():
            for t, tk in enumerate(toks):
                h = emb_w[tk].contiguous()
                h_in.copy_(h)
                kstep()
                ref = ref_step(h, conv_r, ssm_r)
                torch.cuda.synchronize()
                k = h_out.float()
                rf = ref.float()
                cos = float(F.cosine_similarity(k, rf, dim=0))
                rel = float((k - rf).abs().max() / rf.abs().max().clamp_min(1e-6))
                worst_cos, worst_rel = min(worst_cos, cos), max(worst_rel, rel)
                if t in (0, 1, 7, 31, STEPS - 1):
                    stats.append("step %2d cos %.6f rel %.2e" % (t, cos, rel))
        sc = float(F.cosine_similarity(ssm_k.float().flatten(), ssm_r.float().flatten(), dim=0))
        cc = float(F.cosine_similarity(conv_k.float().flatten(), conv_r.float().flatten(), dim=0))
        print("=" * 78)
        print("layer %d | %d steps | worst output cos %.6f | worst rel max diff %.2e"
              " | final SSM state cos %.6f | conv state cos %.6f"
              % (L, STEPS, worst_cos, worst_rel, sc, cc))
        print("  " + " | ".join(stats))
        if worst_cos < CANARY_MIN_COS:
            raise SystemExit("layer %d FAILED the canary (cos %.4f): nothing is timed" % (L, worst_cos))

        # ------------------------------------------------ timing against the floor
        with torch.no_grad():
            for _ in range(10):
                kstep()
            torch.cuda.synchronize()
            e0.record()
            for _ in range(TIME_STEPS):
                kstep()
            e1.record()
            torch.cuda.synchronize()
            k_us = 1000.0 * e0.elapsed_time(e1) / TIME_STEPS
            for _ in range(5):
                ref_step(h_in, conv_r, ssm_r)
            torch.cuda.synchronize()
            e0.record()
            for _ in range(50):
                ref_step(h_in, conv_r, ssm_r)
            e1.record()
            torch.cuda.synchronize()
            r_us = 1000.0 * e0.elapsed_time(e1) / 50
        nbytes = (W["w_in"].numel() + W["w_out"].numel() + W["conv_w"].numel()) * 2 \
            + ssm_k.numel() * ssm_k.element_size() * 2 + conv_k.numel() * 2 * 2
        floor_us = 1e6 * nbytes / (BW * 1e9)
        print("layer %d | kernel %.1f us/step | PyTorch eager %.1f us/step | floor %.1f us"
              " (%.1f MB at %.0f GB/s) | kernel = %.2fx floor"
              % (L, k_us, r_us, floor_us, nbytes / 1e6, BW, k_us / floor_us))
        print("  x 23 Mamba layers: kernel %.2f ms/token | floor %.2f ms/token"
              % (23 * k_us / 1000, 23 * floor_us / 1000))


@app.local_entrypoint()
def main():
    run.remote()
