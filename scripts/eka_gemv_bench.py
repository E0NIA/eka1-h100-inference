"""eka_gemv_bench.py -- which W8 GEMV design streams near copy bandwidth on H100? (KDA evidence before porting)

Standalone kernels on EKA-1's W8 shapes (int8 rows + a 16-byte fp32-scale trailer, x in shared memory as fp32,
lane-rotated x reads as in eka_mk_v7). Each design runs over a ROTATING set of matrices totalling > 200 MB, so
weights come from DRAM, not the 50 MB L2 (an isolated single matrix would sit in L2 and flatter the result).

  regs  RPW rows per warp, every 16-byte load of all RPW rows issued before the math (v7 LD2 is RPW = 1);
        threads per block x blocks per SM sets the warps per SM (16 is what the megakernel has)
  tma   per-warp ring of D row slots in shared memory, filled by lane 0 with ONE cp.async.bulk per row
        (mbarrier complete_tx); the warp computes row q while rows q+1 .. q+D-1 land

Shapes: in_proj 10304 x 2688, expert gate/up 6*1856*2 x 1344, out_proj 2688 x 4096, lm_head 256000 x 2688.
Run from this folder:   modal run eka_gemv_bench.py
"""
import modal

app = modal.App("eka-gemv-bench")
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
__device__ __forceinline__ void fma4q(unsigned w, const float4& x, float& a0, float& a1) {
  const unsigned v = w ^ 0x80808080u;
  const float f0 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7540)) - 8388736.f;
  const float f1 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7541)) - 8388736.f;
  const float f2 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7542)) - 8388736.f;
  const float f3 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7543)) - 8388736.f;
  a0 = fmaf(f0, x.x, a0); a1 = fmaf(f1, x.y, a1);
  a0 = fmaf(f2, x.z, a0); a1 = fmaf(f3, x.w, a1);
}
__device__ __forceinline__ void fma16q(const uint4& u, const float* x, int r, float& a0, float& a1) {
  const float4* x4 = reinterpret_cast<const float4*>(x);
  uint4 v = u;
  if (r & 1) v = make_uint4(v.y, v.z, v.w, v.x);
  if (r & 2) v = make_uint4(v.z, v.w, v.x, v.y);
  fma4q(v.x, x4[r], a0, a1); fma4q(v.y, x4[(r + 1) & 3], a0, a1);
  fma4q(v.z, x4[(r + 2) & 3], a0, a1); fma4q(v.w, x4[(r + 3) & 3], a0, a1);
}
__device__ __forceinline__ uint4 ldw(const uint4* p) {
  uint4 r;
  unsigned long long pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
  return r;
}
extern __shared__ __align__(16) unsigned char smem[];

// ---------------- regs: RPW rows per warp, MAXI loads per lane per row
template <int RPW, int MAXI>
__global__ void gemv_regs(const unsigned char* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                          int R, int K) {
  float* xs = reinterpret_cast<float*>(smem);
  for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = x[i];
  __syncthreads();
  const int lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  const int gw = blockIdx.x * nw + (threadIdx.x >> 5), GW = gridDim.x * nw;
  const size_t RB = (size_t)K + 16;
  const int ce = K >> 4, rr = (lane >> 1) & 3;
  for (int r0 = gw * RPW; r0 < R; r0 += GW * RPW) {
    uint4 u[RPW][MAXI];
    #pragma unroll
    for (int k = 0; k < MAXI; ++k) {
      const int c = lane + 32 * k;
      #pragma unroll
      for (int m = 0; m < RPW; ++m)
        if (r0 + m < R && c < ce) u[m][k] = ldw(reinterpret_cast<const uint4*>(W + (size_t)(r0 + m) * RB) + c);
    }
    #pragma unroll
    for (int m = 0; m < RPW; ++m) {
      if (r0 + m >= R) break;
      float a0 = 0.f, a1 = 0.f;
      #pragma unroll
      for (int k = 0; k < MAXI; ++k) {
        const int c = lane + 32 * k;
        if (c < ce) fma16q(u[m][k], xs + c * 16, rr, a0, a1);
      }
      const float s = *reinterpret_cast<const float*>(W + (size_t)(r0 + m) * RB + K);
      const float d = warp_sum(a0 + a1) * s;
      if (lane == 0) y[r0 + m] = d;
    }
  }
}

// ---------------- tma: per-warp ring of D row slots, one cp.async.bulk per row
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
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}"
               :: "r"(sa(b)), "r"(parity) : "memory");
}
template <int D>
__global__ void gemv_tma(const unsigned char* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                         int R, int K, int slot) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  float* xs = reinterpret_cast<float*>(smem);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + K * 4) + warp * D;
  unsigned char* ring = smem + K * 4 + nw * D * 8 + warp * D * slot;
  for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = x[i];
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
    const unsigned char* row = ring + s * slot;
    const uint4* s4 = reinterpret_cast<const uint4*>(row);
    float a0 = 0.f, a1 = 0.f;
    #pragma unroll 4
    for (int c = lane; c < ce; c += 32) fma16q(s4[c], xs + c * 16, rr, a0, a1);
    const float d = warp_sum(a0 + a1) * *reinterpret_cast<const float*>(row + K);
    if (lane == 0) y[gw + q * GW] = d;
    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (lane == 0 && q + D < n) tma_row(ring + s * slot, W + (size_t)(gw + (q + D) * GW) * RB, RB, bars + s);
  }
}

int64_t run(std::vector<int64_t> Wp, int64_t xp, int64_t yp, int64_t R, int64_t K, std::string kind, int64_t a,
            int64_t threads, int64_t bpsm, int64_t iters) {
  int dev = 0, nsm = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  const int grid = nsm * (int)bpsm, slot = (int)(((K + 16) + 127) / 128 * 128);
  size_t sm = 0;
  void (*fn)(const unsigned char*, const float*, float*, int, int) = nullptr;
  void (*ft)(const unsigned char*, const float*, float*, int, int, int) = nullptr;
  const int mi = (int)((K / 16 + 31) / 32);
  if (kind == "regs") {
    sm = K * 4;
#define PICK(RPW, MI) if (a == RPW && mi <= MI && !fn) fn = gemv_regs<RPW, MI>;
    PICK(1, 3) PICK(1, 6) PICK(1, 8) PICK(2, 3) PICK(2, 6) PICK(2, 8) PICK(4, 3) PICK(4, 6)
#undef PICK
    if (!fn) return -1;
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
  } else {
    sm = K * 4 + (threads / 32) * a * 8 + (threads / 32) * a * slot;
    if (a == 2) ft = gemv_tma<2>; else if (a == 3) ft = gemv_tma<3>; else if (a == 4) ft = gemv_tma<4>;
    else if (a == 6) ft = gemv_tma<6>; else return -1;
    if (cudaFuncSetAttribute(ft, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) != cudaSuccess) return -2;
  }
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0); cudaEventCreate(&e1);
  auto launch = [&](int i) {
    const unsigned char* W = (const unsigned char*)Wp[i % Wp.size()];
    if (fn) fn<<<grid, (int)threads, sm>>>(W, (const float*)xp, (float*)yp, (int)R, (int)K);
    else ft<<<grid, (int)threads, sm>>>(W, (const float*)xp, (float*)yp, (int)R, (int)K, slot);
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
  return (int64_t)(1000.0 * ms / iters * 1000.0);      // ns per launch
}
"""
CPP = "int64_t run(std::vector<int64_t> Wp, int64_t xp, int64_t yp, int64_t R, int64_t K, std::string kind, " \
      "int64_t a, int64_t threads, int64_t bpsm, int64_t iters);"


@app.function(image=image, gpu="H100", timeout=1800)
def bench():
    import torch
    from torch.utils import cpp_extension
    ext = cpp_extension.load_inline(name="eka_gemv_bench_v1", cpp_sources=CPP, cuda_sources=CUDA, functions=["run"],
                                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++17"])
    dev = "cuda"
    a = torch.ones(512 * 1024 ** 2, dtype=torch.uint8, device=dev)
    b = torch.empty_like(a)
    for _ in range(3):
        b.copy_(a)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(10):
        b.copy_(a)
    e1.record()
    torch.cuda.synchronize()
    bw = 2.0 * a.numel() * 10 / (e0.elapsed_time(e1) / 1000.0) / 1e9
    del a, b
    print("copy bandwidth %.0f GB/s" % bw, flush=True)
    shapes = {"in_proj": (10304, 2688), "expGU": (6 * 1856 * 2, 1344), "out_proj": (2688, 4096),
              "lm_head": (256000, 2688)}
    configs = [("regs", 1, 512, 1), ("regs", 2, 512, 1), ("regs", 1, 1024, 1), ("regs", 1, 256, 4),
               ("regs", 1, 256, 8), ("regs", 2, 256, 4), ("tma", 2, 512, 1), ("tma", 3, 512, 1),
               ("tma", 4, 512, 1), ("tma", 6, 256, 1), ("tma", 4, 256, 2)]
    for name, (R, K) in shapes.items():
        rb = (K + 16) * R
        nmat = max(2, int(256e6 // rb) + 1)
        Ws = []
        for i in range(nmat):
            w = torch.randint(-127, 128, (R, K + 16), dtype=torch.int8, device=dev).view(torch.uint8)
            w[:, K:K + 4] = torch.tensor([0.01], dtype=torch.float32).view(torch.uint8).to(dev)
            Ws.append(w)
        x = torch.randn(K, device=dev)
        y = torch.zeros(R, device=dev)
        ref = None
        print("== %s  %d x %d  (%.1f MB per matrix, %d matrices rotating) | floor %.1f us"
              % (name, R, K, rb / 1e6, nmat, rb / (bw * 1e3)), flush=True)
        for kind, arg, thr, bps in configs:
            ns = ext.run([w.data_ptr() for w in Ws], x.data_ptr(), y.data_ptr(), R, K, kind, arg, thr, bps,
                         max(20, 3 * nmat))
            if ns < 0:
                print("  %-4s a=%d %4d thr x %d/SM : n/a (%d)" % (kind, arg, thr, bps, ns), flush=True)
                continue
            ext.run([Ws[0].data_ptr()], x.data_ptr(), y.data_ptr(), R, K, kind, arg, thr, bps, 1)
            torch.cuda.synchronize()
            if ref is None:
                wf = Ws[0][:, :K].view(torch.int8).float() * 0.01
                ref = wf @ x
            err = float((y - ref).abs().max() / ref.abs().max())
            us = ns / 1000.0
            print("  %-4s a=%d %4d thr x %d/SM : %8.1f us  %6.0f GB/s  (%.0f%% of copy)  err %.1e"
                  % (kind, arg, thr, bps, us, rb / (us * 1e3), 100 * rb / (us * 1e3) / bw, err), flush=True)
        del Ws
        torch.cuda.empty_cache()


@app.local_entrypoint()
def main():
    bench.remote()
