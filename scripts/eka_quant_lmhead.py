"""eka_quant_lmhead.py -- two offline tests for EKA-1 speed strategies (one H100).

Text: EKA-1 greedy continuations (vLLM, 512 tokens) of the first N_TEXT SPEED-Bench 1k prompts of eka_speedbench.py.
The HF reference model then runs teacher-forced over prompt + continuation (pure-PyTorch Mamba path).

TEST 2 -- exact lm_head with cluster bounds. The 256k lm_head rows are k-means clustered (K clusters); for each cluster c
keep centroid mu_c and radius R_c = max ||w_r - mu_c||. For a hidden state h every logit in c is <= mu_c.h + R_c ||h||.
Scan clusters in decreasing bound order, stop when the best exact logit so far beats the next bound: the argmax is
EXACT. Reported: share of rows read (mean / p90 / max) and bytes read vs the full head, and exactness vs full argmax.

TEST 1 -- self-speculation with a quantised copy. All large 2-D weight matrices (Mamba in/out, shared + routed experts,
latent projections, MLA, lm_head) are fake-quantised (int4 per 64-element group, RTN symmetric; int8 per output
channel); routers, embeddings, norms, conv and Mamba vectors stay as they are. Per-token argmax agreement with the bf16
model on the same prefix = the acceptance a quantised self-drafter would get (its state equals the quantised model's
state on the accepted prefix). Then a greedy-decoding walk with k drafts per pass gives tokens per pass.
Run from this folder:   modal run eka_quant_lmhead.py
"""
import os
import subprocess
import sys

import modal

REPO = "soketlabs/EKA-1"
VLLM_WHEEL = ("https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
              "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl")
N_TEXT, GEN = 8, 512
VOL = modal.Volume.from_name("eka1", create_if_missing=True)
CODE_DIR = "/root/eka_code"


def _bake():
    from huggingface_hub import snapshot_download
    p = snapshot_download(REPO, local_dir=CODE_DIR, allow_patterns=["*.py", "*.json", "vllm_patch/*"])
    subprocess.run([sys.executable, "-u", "hotpatch_vllm.py", "--skip-install"], cwd=os.path.join(p, "vllm_patch"),
                   check=True)


image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .apt_install("git")
         .pip_install("huggingface_hub[hf_transfer]", "numpy", "safetensors", "ninja", "pyarrow")
         .pip_install("vllm @ " + VLLM_WHEEL, extra_index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("torchcodec==0.17.0+cu126", index_url="https://download.pytorch.org/whl/cu126",
                      extra_options="--no-deps --force-reinstall")
         .run_function(_bake)
         .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/vol/hf", "EKA_PRINT_ARCH": "0",
               "VLLM_USE_FLASHINFER_SAMPLER": "0", "CUDA_HOME": "/usr/local/cuda"}))
app = modal.App("eka1-quant-lmhead")

GEN_CHILD = r'''
import json, sys
from vllm import LLM, SamplingParams
N, G = int(sys.argv[1]), int(sys.argv[2])
d = json.load(open("/vol/out/eka_speedbench_vllm.json"))
P, C = d["prompts"][:N], d["cats"][:N]
llm = LLM(model="/vol/repo", trust_remote_code=True, dtype="bfloat16", max_model_len=2048 + 64,
          gpu_memory_utilization=0.90, max_num_seqs=16, seed=0)
outs = llm.generate([{"prompt_token_ids": p} for p in P], SamplingParams(temperature=0.0, max_tokens=G, ignore_eos=True),
                    use_tqdm=False)
json.dump(dict(prompts=P, cats=C, gens=[list(o.outputs[0].token_ids) for o in outs]), open("/tmp/texts.json", "w"))
print("generated %d x %d" % (len(outs), G), flush=True)
'''

HF_CHILD = r'''
import json, sys, time
import torch
from transformers import AutoModelForCausalLM
D = json.load(open("/tmp/texts.json"))
t00 = time.time()


def log(m):
    print("[%5.1fm] %s" % ((time.time() - t00) / 60, m), flush=True)


def load():
    return AutoModelForCausalLM.from_pretrained("/vol/repo", trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()


@torch.inference_mode()
def run(model, keep_h=False):
    args, hs = [], []
    for p, g in zip(D["prompts"], D["gens"]):
        ids = torch.tensor([p + g], device="cuda")
        L0 = len(p)
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, L0 - 1:-1]
        args.append(model.output_layer(h).float().argmax(-1).cpu())
        if keep_h:
            hs.append(h.float().cpu())
    return args, hs


@torch.inference_mode()
def fake_quant(model, mode):
    n = nb = 0
    for name, p in model.named_parameters():
        if p.dim() != 2 or "embed" in name or "router" in name or name.startswith("mtp") or min(p.shape) < 128:
            continue
        W = p.data
        for r0 in range(0, W.shape[0], 4096):
            blk = W[r0:r0 + 4096].float()
            if mode == "int4":
                R, Cc = blk.shape
                b = blk.view(R, Cc // 64, 64)
                s = b.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7.0
                blk = ((b / s).round().clamp(-8, 7) * s).view(R, Cc)
            else:
                s = blk.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127.0
                blk = (blk / s).round().clamp(-128, 127) * s
            W[r0:r0 + 4096] = blk.to(W.dtype)
        n += 1
        nb += p.numel()
    log("fake-quantised %d matrices (%.2f B params) to %s" % (n, nb / 1e9, mode))


model = load()
log("model loaded")
ref, H = run(model, keep_h=True)
log("bf16 reference pass done: %d positions" % sum(len(a) for a in ref))

# ---------------- TEST 2: exact lm_head with cluster bounds
W = model.output_layer.weight.detach().float()           # [V, D]
Hc = torch.cat(H).cuda()                                 # [N, D]
V = W.shape[0]
full = torch.cat([(Hc[i:i + 256] @ W.T).argmax(-1) for i in range(0, len(Hc), 256)])
res2 = {}
for K in (512, 2048, 8192):
    g = torch.Generator(device="cuda").manual_seed(0)
    C = W[torch.randperm(V, generator=g, device="cuda")[:K]].clone()
    for it in range(10):
        a = torch.cat([(W[i:i + 32768] @ C.T - 0.5 * (C * C).sum(-1)).argmax(-1) for i in range(0, V, 32768)])
        cnt = torch.bincount(a, minlength=K).float()
        S = torch.zeros_like(C).index_add_(0, a, W)
        ok = cnt > 0
        C[ok] = S[ok] / cnt[ok, None]
    a = torch.cat([(W[i:i + 32768] @ C.T - 0.5 * (C * C).sum(-1)).argmax(-1) for i in range(0, V, 32768)])
    size = torch.bincount(a, minlength=K)
    dist = (W - C[a]).norm(dim=-1)
    R = torch.zeros(K, device="cuda").scatter_reduce_(0, a, dist, "amax", include_self=True)
    fr, exact = [], 0
    for i in range(0, len(Hc), 128):
        h = Hc[i:i + 128]
        ub = h @ C.T + R[None] * h.norm(dim=-1, keepdim=True) + 1e-3          # [b, K]
        L = h @ W.T                                                            # [b, V]
        M = torch.full((len(h), K), float("-inf"), device="cuda").scatter_reduce_(
            1, a[None].expand(len(h), -1), L, "amax", include_self=True)        # best logit per cluster
        order = ub.argsort(-1, descending=True)
        ubs = ub.gather(1, order)
        Ms = M.gather(1, order)
        cm = Ms.cummax(-1).values                                              # best exact logit after j clusters
        prev = torch.cat([torch.full((len(h), 1), float("-inf"), device="cuda"), cm[:, :-1]], 1)
        stop = (ubs <= prev).float()
        stop[:, -1] = 1.0
        j = stop.argmax(-1)                                                    # first cluster not needed
        rows = size[order].cumsum(-1).gather(1, (j - 1).clamp_min(0)[:, None])[:, 0]
        rows = torch.where(j == 0, torch.zeros_like(rows), rows)
        fr.append(rows.float() / V)
        # exactness: the argmax over the scanned clusters' best equals the full argmax value
        best_scanned = prev.gather(1, j[:, None])[:, 0]
        exact += int((best_scanned >= L.max(-1).values - 1e-4).sum())
    fr = torch.cat(fr)
    byt = (K * W.shape[1] + fr * V * W.shape[1]) / (V * W.shape[1])
    res2[K] = dict(rows_mean=float(fr.mean()), rows_p90=float(fr.quantile(0.9)), rows_max=float(fr.max()),
                   bytes_mean=float(byt.mean()), exact=exact / len(Hc), sizes_max=int(size.max()))
    log("lm_head K=%5d | rows read mean %.1f%% p90 %.1f%% max %.1f%% | bytes vs full head %.1f%% | exact %.4f"
        % (K, 100 * fr.mean(), 100 * fr.quantile(0.9), 100 * fr.max(), 100 * byt.mean(), exact / len(Hc)))
del W, Hc, full

# ---------------- TEST 1: quantised self-drafting
res1 = {}
for mode in ("int4", "int8"):
    if mode != "int4":
        del model
        torch.cuda.empty_cache()
        model = load()
    fake_quant(model, mode)
    qa, _ = run(model)
    agree = [(x == y) for x, y in zip(qa, ref)]
    p = float(torch.cat(agree).float().mean())
    walk = {}
    for k in (2, 4, 6, 8, 12):
        tok = passes = 0
        for ag in agree:
            ag = ag.tolist()
            t = 0
            while t < len(ag):
                acc = 0
                while acc < k and t + acc < len(ag) and ag[t + acc]:
                    acc += 1
                passes += 1
                tok += acc + 1
                t += acc + 1
        walk[k] = tok / passes
    res1[mode] = dict(agree=p, tok_per_pass=walk)
    log("%s self-draft | per-token agreement with bf16 %.4f | tokens per pass: %s" % (
        mode, p, " ".join("k%d %.2f" % (k, v) for k, v in walk.items())))
json.dump(dict(lmhead=res2, selfdraft=res1), open("/vol/out/eka_quant_lmhead.json", "w"), indent=1)
'''


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=3 * 3600, memory=131072)
def run():
    VOL.reload()
    subprocess.run([sys.executable, "test_hotpatch.py", "check"], cwd=os.path.join(CODE_DIR, "vllm_patch"), check=True)
    open("/tmp/gen.py", "w").write(GEN_CHILD)
    open("/tmp/hf.py", "w").write(HF_CHILD)
    assert subprocess.run([sys.executable, "-u", "/tmp/gen.py", str(N_TEXT), str(GEN)]).returncode == 0
    assert subprocess.run([sys.executable, "-u", "/tmp/hf.py"]).returncode == 0
    VOL.commit()


@app.local_entrypoint()
def main():
    run.remote()
