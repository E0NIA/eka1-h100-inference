"""eka_vllm_bench.py -- EKA-1 on vLLM, the report's 1K/1K point, and the floor a megakernel
could reach, on one Modal H100.

WHAT IT MEASURES
  1. vLLM 0.31.0 (cu129, hotpatched as the repo says) at batch 1, 8, 32 and 100: random
     1,024-token prompts (fixed seed, as the report's benchmark), exactly 1,024 generated
     tokens each (ignore_eos, as a fixed-length benchmark must), greedy, all requests at
     once. Reported: aggregate output tok/s and ms per decode step.
     The report's own 1K/1K vLLM number is a mean TPOT of 24.3 ms at 100 requests.
  2. The H100's measured copy bandwidth.
  3. The bytes one decode step MUST move at each batch size, from the real tensor shapes
     in the checkpoint: the non-expert weights; the routed experts that the batch touches
     (each token picks 6 of 128, so at batch 100 about 99% of them); each sequence's
     Mamba-2 state, read and written; and the MLA cache it reads. Bytes / bandwidth is the
     floor no kernel can beat, so  vLLM ms / floor ms  is the most a megakernel could buy.

Run from this folder:
    modal run eka_vllm_bench.py
First run downloads the ~53 GB checkpoint into the Volume (cached afterwards).
Cost: ~15-25 min of H100, about $1-2.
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
SEED = 0

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
REPO_DIR = "/vol/repo"
OUT_DIR = "/vol/out"
CODE_DIR = "/root/eka_code"


def _bake():
    """Image build: fetch the repo's code (no weights) and hotpatch the installed vLLM, so
    every container starts already patched. --skip-install because the image installed the
    exact build the patch expects (0.31.0+cu129)."""
    from huggingface_hub import snapshot_download
    p = snapshot_download(REPO, local_dir=CODE_DIR,
                          allow_patterns=["*.py", "*.json", "vllm_patch/*"])
    pd = os.path.join(p, "vllm_patch")
    # hotpatch_vllm.py verifies its own edits and restores vLLM if they fail. The full
    # test_hotpatch.py check runs on the H100 in bench(): at image build there is no GPU,
    # so Triton kernels are placeholders and its autotune-config check cannot pass here.
    subprocess.run([sys.executable, "-u", "hotpatch_vllm.py", "--skip-install"], cwd=pd,
                   check=True)


# CUDA 12.9 DEVEL base: FlashInfer JIT-compiles kernels at engine warm-up and needs nvcc,
# and 12.9 matches the cu129 torch the Eka patch requires.
image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .apt_install("git")
         .pip_install("huggingface_hub[hf_transfer]", "numpy", "safetensors")
         .pip_install("vllm @ " + VLLM_WHEEL,
                      extra_index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("torchcodec==0.17.0+cu126",
                      index_url="https://download.pytorch.org/whl/cu126",
                      extra_options="--no-deps --force-reinstall")
         # bake FIRST, with the default HF cache under /root: anything written to /vol
         # during the build stays in the image and blocks the Volume mount at /vol
         .run_function(_bake)
         .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/vol/hf",
               "EKA_PRINT_ARCH": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0",
               "CUDA_HOME": "/usr/local/cuda"}))
app = modal.App("eka1-vllm-bench")


def _copy_bw():
    import torch
    n = 2 * 1024 ** 3 // 2
    a = torch.ones(n, dtype=torch.bfloat16, device="cuda")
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
    gbs = 2.0 * n * 2 * 20 / (e0.elapsed_time(e1) / 1000.0) / 1e9
    del a, b
    torch.cuda.empty_cache()
    return gbs


def _weight_bytes(path):
    """Bytes by role, from the safetensors headers (shapes only, nothing loaded)."""
    import glob
    from safetensors import safe_open
    roles = {"routed": 0, "dense": 0, "embed": 0, "mtp": 0}
    examples = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with safe_open(f, "pt") as st:
            for k in st.keys():
                sl = st.get_slice(k)
                n = 1
                for d in sl.get_shape():
                    n *= int(d)
                nbytes = n * {"BF16": 2, "F16": 2, "F32": 4}.get(sl.get_dtype(), 2)
                kl = k.lower()
                if kl.startswith("mtp."):
                    r = "mtp"
                elif "embedding" in kl or "embed_tokens" in kl:
                    r = "embed"            # only B rows of it are read per step
                elif "experts" in kl and "shared" not in kl:
                    r = "routed"
                else:
                    r = "dense"
                roles[r] += nbytes
                examples.setdefault(r, k)
    return roles, examples


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=3 * 3600,
              memory=65536)
def bench():
    import json
    import random
    import time

    # the full hotpatch test, now that a GPU (and real Triton kernels) is present
    subprocess.run([sys.executable, "test_hotpatch.py", "check"],
                   cwd=os.path.join(CODE_DIR, "vllm_patch"), check=True)
    from huggingface_hub import snapshot_download
    path = snapshot_download(REPO, local_dir=REPO_DIR)
    VOL.commit()
    cfg = json.load(open(os.path.join(path, "config.json")))

    bw = _copy_bw()
    roles, ex = _weight_bytes(path)
    E = int(cfg["n_routed_experts"])
    K = int(cfg["num_experts_per_tok"])
    n_mamba = cfg["hybrid_override_pattern"].count("M")
    n_mla = cfg["hybrid_override_pattern"].count("*")
    mamba_state = n_mamba * cfg["mamba_num_heads"] * cfg["mamba_head_dim"] * cfg["mamba_state_dim"]
    mla_per_tok = n_mla * (cfg["kv_lora_rank"] + cfg["qk_rope_head_dim"])
    print("=" * 78)
    print("checkpoint bytes by role (GB): %s" % {k: round(v / 1e9, 2) for k, v in roles.items()})
    print("  examples: %s" % ex)
    print("experts %d top-%d | %d Mamba layers, state %.2f M values/seq | %d MLA layers,"
          " %d cached values/token" % (E, K, n_mamba, mamba_state / 1e6, n_mla, mla_per_tok))
    print("H100 copy bandwidth %.0f GB/s" % bw)

    def floor_ms(B, ctx):
        cover = 1.0 - (1.0 - K / float(E)) ** B          # share of experts the batch touches
        w = roles["dense"] + roles["routed"] * cover
        state = B * mamba_state * 2 * 2                  # bf16, read + write
        kv = B * ctx * mla_per_tok * 2                   # bf16, read
        return 1000.0 * (w + state + kv) / (bw * 1e9), cover, w, state, kv

    from vllm import LLM, SamplingParams
    llm = LLM(model=path, trust_remote_code=True, dtype="bfloat16",
              max_model_len=PROMPT_LEN + GEN_LEN + 64, gpu_memory_utilization=0.90,
              max_num_seqs=max(BATCHES), seed=SEED)
    vocab = int(cfg["vocab_size"])
    rng = random.Random(SEED)

    def prompts(n):
        return [{"prompt_token_ids": [rng.randrange(1000, vocab - 1000)
                                      for _ in range(PROMPT_LEN)]} for _ in range(n)]

    sp = SamplingParams(temperature=0.0, max_tokens=GEN_LEN, ignore_eos=True)
    llm.generate(prompts(4), SamplingParams(temperature=0.0, max_tokens=64,
                                            ignore_eos=True), use_tqdm=False)
    rows = []
    for B in BATCHES:
        ps = prompts(B)
        t0 = time.time()
        outs = llm.generate(ps, sp, use_tqdm=False)
        dt = time.time() - t0
        ntok = sum(len(o.outputs[0].token_ids) for o in outs)
        # prefill-only timing at the same batch, so decode time per step can be separated
        t1 = time.time()
        llm.generate(ps, SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True),
                     use_tqdm=False)
        tpre = time.time() - t1
        step = 1000.0 * (dt - tpre) / max(GEN_LEN - 1, 1)
        fl, cover, w, st, kv = floor_ms(B, PROMPT_LEN + GEN_LEN // 2)
        rows.append(dict(batch=B, wall_s=dt, prefill_s=tpre, tokens=ntok,
                         agg_tok_s=ntok / dt, ms_step=step, floor_ms=fl, expert_cover=cover,
                         floor_weights_gb=w / 1e9, floor_state_gb=st / 1e9,
                         floor_kv_gb=kv / 1e9, headroom=step / fl))
        print("batch %3d | %6d tok in %6.1f s = %7.0f tok/s aggregate | decode %6.2f ms/step"
              " | floor %5.2f ms (experts touched %3.0f%%) | headroom %.2fx"
              % (B, ntok, dt, ntok / dt, step, fl, 100 * cover, step / fl))

    print("")
    print("  batch  vLLM tok/s  vLLM ms/step  floor ms  floor = weights + Mamba state + MLA cache (GB)  headroom")
    for r in rows:
        print("  %5d  %10.0f  %12.2f  %8.2f  %6.2f + %5.2f + %5.2f  %8.2fx"
              % (r["batch"], r["agg_tok_s"], r["ms_step"], r["floor_ms"], r["floor_weights_gb"],
                 r["floor_state_gb"], r["floor_kv_gb"], r["headroom"]))
    print("  report (vLLM, 100 requests, 1K/1K): mean TPOT 24.3 ms")
    print("  headroom = vLLM's step / the bytes-moved floor = the MOST a megakernel could gain")
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(dict(copy_gbs=bw, roles_gb={k: v / 1e9 for k, v in roles.items()}, rows=rows,
                   prompt_len=PROMPT_LEN, gen_len=GEN_LEN),
              open(os.path.join(OUT_DIR, "eka_vllm_bench.json"), "w"), indent=1)
    VOL.commit()


@app.local_entrypoint()
def main():
    bench.remote()
