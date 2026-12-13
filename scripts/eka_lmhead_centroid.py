"""eka_lmhead_centroid.py -- would a Gemma-4-style centroid-routed lm_head keep EKA-1's greedy tokens?

Gemma 4's E-series assistant drafters score C centroids, keep the top-K clusters and compute exact logits only for the
tokens in them (masked_embedder.py: equal-size clusters, learned centroids and token ordering). That is approximate:
the argmax can sit in a cluster that was not kept. Here, on EKA-1's real final hidden states (vLLM greedy text, the HF
model teacher-forced over it), the full argmax is compared with the routed argmax as a function of the share of the
256k rows read, for three routers:
  kmeans   score = h . mu_c over k-means clusters of the lm_head rows (untrained, Gemma's shape)
  bound    score = h . mu_c + R_c |h| (the exact test's upper bound, used as a ranking only)
  trained  a C x D linear router initialised at mu_c, trained by cross-entropy to rank the cluster that holds the
           full argmax first, on the TRAIN texts' positions; scored on the held-out texts
Texts: the first N_TEXT SPEED-Bench 1k prompts of eka_speedbench.py, continued GEN tokens; the last N_TEST texts are
held out. Hidden states are cached on the volume (/vol/out/eka_lmhead_h.pt) so reruns skip generation.
Run from this folder:   modal run eka_lmhead_centroid.py
"""
import os
import subprocess
import sys

import modal

REPO = "soketlabs/EKA-1"
VLLM_WHEEL = ("https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
              "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl")
N_TEXT, N_TEST, GEN = 24, 8, 512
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
app = modal.App("eka1-lmhead-centroid")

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
import json, time
import torch
from transformers import AutoModelForCausalLM
D = json.load(open("/tmp/texts.json"))
model = AutoModelForCausalLM.from_pretrained("/vol/repo", trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
hs, cats = [], []
with torch.inference_mode():
    for p, g, c in zip(D["prompts"], D["gens"], D["cats"]):
        ids = torch.tensor([p + g], device="cuda")
        hs.append(model.model(input_ids=ids, use_cache=False).last_hidden_state[0, len(p) - 1:-1].to(torch.bfloat16).cpu())
        cats.append(c)
torch.save(dict(H=hs, cats=cats, W=model.output_layer.weight.detach().to(torch.bfloat16).cpu()), "/vol/out/eka_lmhead_h.pt")
print("saved %d texts of hidden states" % len(hs), flush=True)
'''

STUDY = r'''
import json, sys, time
import torch
N_TEST = int(sys.argv[1])
t00 = time.time()
def log(m):
    print("[%5.1fm] %s" % ((time.time() - t00) / 60, m), flush=True)
d = torch.load("/vol/out/eka_lmhead_h.pt")
W = d["W"].cuda().float()                                   # [V, D]
V, D = W.shape
tr = torch.cat(d["H"][:-N_TEST]).cuda().float()
te = torch.cat(d["H"][-N_TEST:]).cuda().float()
def full_arg(H):
    return torch.cat([(H[i:i + 512] @ W.T).argmax(-1) for i in range(0, len(H), 512)])
ytr, yte = full_arg(tr), full_arg(te)
log("train positions %d | test positions %d | V %d" % (len(tr), len(te), V))

def kmeans(K, iters=12):
    g = torch.Generator(device="cuda").manual_seed(0)
    C = W[torch.randperm(V, generator=g, device="cuda")[:K]].clone()
    for _ in range(iters):
        a = torch.cat([(W[i:i + 32768] @ C.T - 0.5 * (C * C).sum(-1)).argmax(-1) for i in range(0, V, 32768)])
        cnt = torch.bincount(a, minlength=K).float()
        S = torch.zeros_like(C).index_add_(0, a, W)
        ok = cnt > 0
        C[ok] = S[ok] / cnt[ok, None]
    a = torch.cat([(W[i:i + 32768] @ C.T - 0.5 * (C * C).sum(-1)).argmax(-1) for i in range(0, V, 32768)])
    R = torch.zeros(K, device="cuda").scatter_reduce_(0, a, (W - C[a]).norm(dim=-1), "amax", include_self=True)
    return C, a, R

def evaluate(score_fn, a, K, H, y, budgets):
    """agreement with the full argmax when the top clusters are read until the row budget is used"""
    size = torch.bincount(a, minlength=K).float()
    out = {}
    for bud in budgets:
        agree, rows = 0, 0.0
        for i in range(0, len(H), 256):
            h = H[i:i + 256]
            s = score_fn(h)                                   # [b, K]
            order = s.argsort(-1, descending=True)
            cum = size[order].cumsum(-1)
            keep_n = (cum < bud * V).sum(-1) + 1              # clusters kept: first one that crosses the budget too
            rank = torch.empty_like(order)
            rank.scatter_(1, order, torch.arange(K, device="cuda").expand(len(h), -1))
            kept = rank < keep_n[:, None]                     # [b, K]
            L = h @ W.T
            L = L.masked_fill(~kept.gather(1, a[None].expand(len(h), -1)), float("-inf"))
            agree += int((L.argmax(-1) == y[i:i + 256]).sum())
            rows += float(cum.gather(1, (keep_n - 1)[:, None]).sum())
        out[bud] = (agree / len(H), rows / len(H) / V)
    return out

budgets = (0.01, 0.02, 0.05, 0.10, 0.20)
res = {}
for K in (1024, 4096):
    C, a, R = kmeans(K)
    log("k-means K=%d | cluster sizes max %d mean %.0f" % (K, int(torch.bincount(a, minlength=K).max()), V / K))
    # trained router: rank the cluster holding the full argmax first (cross-entropy over clusters)
    Wr = torch.nn.Parameter(C.clone())
    opt = torch.optim.Adam([Wr], lr=1e-3)
    ctr = a[ytr]
    for step in range(3000):
        idx = torch.randint(0, len(tr), (1024,), device="cuda")
        loss = torch.nn.functional.cross_entropy(tr[idx] @ Wr.T, ctr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    Wr = Wr.detach()
    routers = {"kmeans": lambda h: h @ C.T,
               "bound": lambda h: h @ C.T + R[None] * h.norm(dim=-1, keepdim=True),
               "trained": lambda h: h @ Wr.T}
    for name, fn in routers.items():
        r_te = evaluate(fn, a, K, te, yte, budgets)
        r_tr = evaluate(fn, a, K, tr[:4096], ytr[:4096], budgets) if name == "trained" else None
        res["%s K=%d" % (name, K)] = dict(test={str(b): v for b, v in r_te.items()},
                                          train={str(b): v for b, v in r_tr.items()} if r_tr else None)
        log("%-7s K=%5d | " % (name, K) + " | ".join(
            "read %4.1f%% -> agree %.4f" % (100 * v[1], v[0]) for v in r_te.values())
            + ("   (train: " + " ".join("%.4f" % v[0] for v in r_tr.values()) + ")" if r_tr else ""))
json.dump(res, open("/vol/out/eka_lmhead_centroid.json", "w"), indent=1)
'''


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=3 * 3600, memory=131072)
def run(regen: bool = False):
    VOL.reload()
    if regen or not os.path.exists("/vol/out/eka_lmhead_h.pt"):
        subprocess.run([sys.executable, "test_hotpatch.py", "check"], cwd=os.path.join(CODE_DIR, "vllm_patch"), check=True)
        open("/tmp/gen.py", "w").write(GEN_CHILD)
        open("/tmp/hf.py", "w").write(HF_CHILD)
        assert subprocess.run([sys.executable, "-u", "/tmp/gen.py", str(N_TEXT), str(GEN)]).returncode == 0
        assert subprocess.run([sys.executable, "-u", "/tmp/hf.py"]).returncode == 0
        VOL.commit()
    open("/tmp/study.py", "w").write(STUDY)
    assert subprocess.run([sys.executable, "-u", "/tmp/study.py", str(N_TEST)]).returncode == 0
    VOL.commit()


@app.local_entrypoint()
def main(regen: bool = False):
    run.remote(regen)
