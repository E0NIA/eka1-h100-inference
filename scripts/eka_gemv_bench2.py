"""eka_gemv_bench2.py -- what does a 2-token W8 GEMV cost relative to 1 token, per design? (KDA evidence for MTP v8)

v8 M1 measured a 2-token verify pass at 1.50-1.63x a 1-token pass inside the megakernel (logs/v8_m1_run5.log), with
every GEMV roughly doubling even where the weights are the same. Here the same GEMV designs run standalone on EKA
shapes for NB = 1 and NB = 2 activation vectors (weights rotating > 200 MB so they come from DRAM), so the cost of the
second token can be read per design without the megakernel's register budget:

  regs G   one row per warp, the lane's 16-byte loads issued in groups of G, each chunk unpacked once and multiplied
           with every token's x (v8's dot_wn); 512 threads, one block per SM (the megakernel's shape)
  regs G r same, compiled with -maxrregcount=R to mimic the megakernel's pressure (128 regs, plus its other code)
  tma D    per-warp ring of D row slots in shared memory, lane 0 issues one cp.async.bulk per row (no registers held)

Run from this folder:   modal run eka_gemv_bench2.py
"""
import modal

app = modal.App("eka-gemv-bench2")
image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .pip_install("torch", index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("ninja", "numpy")
         .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "9.0"}))

CUDA = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <torch/extension.h>
__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ uint4 ldw(const uint4* p) {
  uint4 r;
  unsigned long long pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
  return r;
}
template <int NB>
__device__ __forceinline__ void fma16n(const uint4& u, const float* xs, int K, int off, int r, float* a0, float* a1) {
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
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      const float4 x = reinterpret_cast<const float4*>(xs + b * K + off)[(r + q) & 3];
      a0[b] = fmaf(f0, x.x, a0[b]); a1[b] = fmaf(f1, x.y, a1[b]);
      a0[b] = fmaf(f2, x.z, a0[b]); a1[b] = fmaf(f3, x.w, a1[b]);
    }
  }
}
extern __shared__ __align__(16) unsigned char smem[];

template <int NB, int G>
__global__ void __launch_bounds__(512, 1) gemv_regs(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                                    float* __restrict__ y, int R, int K) {
  float* xs = reinterpret_cast<float*>(smem);
  for (int i = threadIdx.x; i < NB * K; i += blockDim.x) xs[i] = x[i];
  __syncthreads();
  const int lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int gw = blockIdx.x * nw + (threadIdx.x >> 5), GW = gridDim.x * nw;
  const size_t RB = (size_t)K + 16;
  const int ce = K >> 4, rr = (lane >> 1) & 3;
  for (int row = gw; row < R; row += GW) {
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)row * RB);
    float a0[NB], a1[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) { a0[b] = 0.f; a1[b] = 0.f; }
    #pragma unroll
    for (int g0 = 0; g0 < 8; g0 += G) {
      uint4 u[G];
      #pragma unroll
      for (int i = 0; i < G; ++i) { const int c = lane + 32 * (g0 + i); if (c < ce) u[i] = ldw(w4 + c); }
      #pragma unroll
      for (int i = 0; i < G; ++i) { const int c = lane + 32 * (g0 + i); if (c < ce) fma16n<NB>(u[i], xs, K, c * 16, rr, a0, a1); }
    }
    const float s = *reinterpret_cast<const float*>(W + (size_t)row * RB + K);
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      const float d = warp_sum(a0[b] + a1[b]) * s;
      if (lane == 0) y[b * R + row] = d;
    }
  }
}

__device__ __forceinline__ unsigned sa(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint64_t* b) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(b)) : "memory");
}
__device__ __forceinline__ void tma_row(void* dst, const void* src, unsigned bytes, uint64_t* b) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(b)), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(sa(dst)), "l"(src), "r"(bytes), "r"(sa(b)) : "memory");
}
__device__ __forceinline__ void mb_wait(uint64_t* b, unsigned parity) {
  asm volatile("{\n .reg .pred p;\n LAB_WAIT: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra LAB_WAIT;\n}"
               :: "r"(sa(b)), "r"(parity) : "memory");
}
template <int NB, int D>
__global__ void __launch_bounds__(512, 1) gemv_tma(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                                   float* __restrict__ y, int R, int K, int slot) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  float* xs = reinterpret_cast<float*>(smem);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + NB * K * 4) + warp * D;
  unsigned char* ring = smem + NB * K * 4 + nw * D * 8 + warp * D * slot;
  for (int i = threadIdx.x; i < NB * K; i += blockDim.x) xs[i] = x[i];
  if (lane == 0) for (int d = 0; d < D; ++d) mb_init(bars + d);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  const int gw = blockIdx.x * nw + warp, GW = gridDim.x * nw;
  const unsigned RB = (unsigned)K + 16;
  const int n = (gw < R) ? (R - gw + GW - 1) / GW : 0;
  const int ce = K >> 4, rr = (lane >> 1) & 3;
  if (lane == 0)
    for (int q = 0; q < D && q < n; ++q) tma_row(ring + q * slot, W + (size_t)(gw + q * GW) * RB, RB, bars + q);
  for (int q = 0; q < n; ++q) {
    const int s = q % D;
    mb_wait(bars + s, (q / D) & 1);
    const unsigned char* rowp = ring + s * slot;
    const uint4* s4 = reinterpret_cast<const uint4*>(rowp);
    float a0[NB], a1[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) { a0[b] = 0.f; a1[b] = 0.f; }
    #pragma unroll 4
    for (int c = lane; c < ce; c += 32) fma16n<NB>(s4[c], xs, K, c * 16, rr, a0, a1);
    const float sc = *reinterpret_cast<const float*>(rowp + K);
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      const float d = warp_sum(a0[b] + a1[b]) * sc;
      if (lane == 0) y[b * R + gw + q * GW] = d;
    }
    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (lane == 0 && q + D < n) tma_row(ring + s * slot, W + (size_t)(gw + (q + D) * GW) * RB, RB, bars + s);
  }
}

int64_t run(std::vector<int64_t> Wp, int64_t xp, int64_t yp, int64_t R, int64_t K, std::string kind, int64_t nb,
            int64_t a, int64_t iters, int64_t regs) {
  int dev = 0, nsm = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  const int grid = nsm, slot = (int)(((K + 16) + 127) / 128 * 128);
  void (*fn)(const unsigned char*, const float*, float*, int, int) = nullptr;
  void (*ft)(const unsigned char*, const float*, float*, int, int, int) = nullptr;
  size_t sm = nb * K * 4;
  if (kind == "regs") {
#define PICK(NBV, GV) if (nb == NBV && a == GV) fn = gemv_regs<NBV, GV>;
    PICK(1, 4) PICK(1, 8) PICK(2, 4) PICK(2, 6) PICK(2, 8)
#undef PICK
    if (!fn) return -1;
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
  } else {
#define PICKT(NBV, DV) if (nb == NBV && a == DV) ft = gemv_tma<NBV, DV>;
    PICKT(1, 2) PICKT(1, 3) PICKT(1, 4) PICKT(2, 2) PICKT(2, 3) PICKT(2, 4)
#undef PICKT
    if (!ft) return -1;
    sm += 16 * a * 8 + 16 * a * slot;
    if (cudaFuncSetAttribute(ft, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) != cudaSuccess) return -2;
  }
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0); cudaEventCreate(&e1);
  auto launch = [&](int i) {
    const unsigned char* W = (const unsigned char*)Wp[i % Wp.size()];
    if (fn) fn<<<grid, 512, sm>>>(W, (const float*)xp, (float*)yp, (int)R, (int)K);
    else ft<<<grid, 512, sm>>>(W, (const float*)xp, (float*)yp, (int)R, (int)K, slot);
  };
  for (int i = 0; i < (int)Wp.size(); ++i) launch(i);
  cudaEventRecord(e0);
  for (int i = 0; i < (int)iters; ++i) launch(i);
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, e0, e1);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return -100 - (int)err;
  return (int64_t)(1000.0 * ms / iters * 1000.0);
}
std::vector<int64_t> regs_of() {
  std::vector<int64_t> out;
  void* fs[] = {(void*)gemv_regs<1, 8>, (void*)gemv_regs<2, 4>, (void*)gemv_regs<2, 8>, (void*)gemv_tma<2, 3>};
  for (void* f : fs) {
    cudaFuncAttributes a;
    cudaFuncGetAttributes(&a, f);
    out.push_back(a.numRegs);
    out.push_back(a.localSizeBytes);
  }
  return out;
}
"""
CPP = ("int64_t run(std::vector<int64_t> Wp, int64_t xp, int64_t yp, int64_t R, int64_t K, std::string kind, "
       "int64_t nb, int64_t a, int64_t iters, int64_t regs); std::vector<int64_t> regs_of();")


@app.function(image=image, gpu="H100", timeout=1800)
def bench():
    import torch
    from torch.utils import cpp_extension
    res = {}
    for maxr in (0, 64):
        flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++17"]
        if maxr:
            flags.append("-maxrregcount=%d" % maxr)
        ext = cpp_extension.load_inline(name="eka_gemv_bench2_r%d" % maxr, cpp_sources=CPP, cuda_sources=CUDA,
                                        functions=["run", "regs_of"], extra_cuda_cflags=flags)
        ro = ext.regs_of()
        print("== register cap %s | regs/spill: regs<1,8> %d/%d  regs<2,4> %d/%d  regs<2,8> %d/%d  tma<2,3> %d/%d"
              % (maxr or "none (launch bound 128)", *ro), flush=True)
        dev = "cuda"
        for name, (R, K) in {"in_proj": (10304, 2688), "expGU": (6 * 1856 * 2, 1344), "out_proj": (2688, 4096)}.items():
            rb = (K + 16) * R
            nmat = max(2, int(256e6 // rb) + 1)
            Ws = []
            for i in range(nmat):
                w = torch.randint(-127, 128, (R, K + 16), dtype=torch.int8, device=dev).view(torch.uint8)
                w[:, K:K + 4] = torch.tensor([0.01], dtype=torch.float32).view(torch.uint8).to(dev)
                Ws.append(w)
            x = torch.randn(2 * K, device=dev)
            y = torch.zeros(2 * R, device=dev)
            line = []
            for kind, nb, a in (("regs", 1, 8), ("regs", 2, 4), ("regs", 2, 6), ("regs", 2, 8),
                                ("tma", 1, 3), ("tma", 2, 2), ("tma", 2, 3), ("tma", 2, 4)):
                ns = ext.run([w.data_ptr() for w in Ws], x.data_ptr(), y.data_ptr(), R, K, kind, nb, a, max(20, 3 * nmat), maxr)
                line.append("%s%d-%d %s" % (kind, nb, a, ("%.1f" % (ns / 1000)) if ns > 0 else "n/a(%d)" % ns))
                res[(maxr, name, kind, nb, a)] = ns / 1000 if ns > 0 else None
            print("  %-8s (floor %.1f us): %s" % (name, rb / 2.95e6, " | ".join(line)), flush=True)
            del Ws
            torch.cuda.empty_cache()
    return {"%s" % (k,): v for k, v in res.items()}


@app.local_entrypoint()
def main():
    bench.remote()
