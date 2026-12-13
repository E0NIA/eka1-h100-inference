"""eka_mtp_centroid.py -- does a centroid-routed lm_head on EKA-1's MTP DRAFT keep its acceptance?

The draft head only proposes; the full trunk head verifies, so a cheaper approximate draft head costs acceptance,
never correctness. Measured offline on the 16 SPEED-Bench prompts with their vLLM bf16 greedy continuations
(/vol/out/eka_sb_refs16.json, 1,024 tokens each, written by eka_sb_refs.py):

  HF EKA-1 teacher-forced over prompt + continuation -> trunk hidden h_t (after final_norm)
  HF MTP block, full-sequence path (the same math as the cached draft step): position t combines h_t with
  Emb(x_{t+1}) and its output predicts x_{t+2}
  draft accepted (k = 1) when argmax(head(mtp_t)) == x_{t+2}, the target's greedy token

Head variants on the MTP hidden states: full 256k head (sanity: vLLM measured 80.3% at k=1 on these prompts) and the
Gemma-style centroid head (k-means clusters of the shared lm_head rows, top clusters by h . mu_c until a row budget
is read). Tokens per pass at k = 1 = 1 + acceptance.
Run from this folder:   modal run eka_mtp_centroid.py
"""
import os
import subprocess
import sys

import modal

REPO = "soketlabs/EKA-1"
VLLM_WHEEL = ("https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
              "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl")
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
app = modal.App("eka1-mtp-centroid")

CHILD = r'''
import json, time
import torch
from transformers import AutoModelForCausalLM
t00 = time.time()
def log(m):
    print("[%5.1fm] %s" % ((time.time() - t00) / 60, m), flush=True)
d = json.load(open("/vol/out/eka_sb_refs16.json"))
model = AutoModelForCausalLM.from_pretrained("/vol/repo", trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
assert getattr(model, "mtp", None) is not None and len(model.mtp.layers) == 1, "MTP block not loaded"
log("model + MTP loaded")
MH, TG, CAT, TR = [], [], [], []
with torch.inference_mode():
    for r, c in zip(d["ref"], d["ref_cats"]):
        ids = torch.tensor([r["prompt"] + r["gen"]], device="cuda")
        P, G = len(r["prompt"]), len(r["gen"])
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state            # [1, T, D]
        both = model.mtp(h, input_ids=ids, embed_tokens=model.model.embed_tokens)    # [1, 2T, D]
        m = both[:, ids.shape[1]:]                                                     # MTP outputs
        lo, hi = P - 1, P + G - 2                     # t: x_{t+1} and x_{t+2} both inside the continuation's reach
        MH.append(m[0, lo:hi].to(torch.bfloat16).cpu())
        TG.append(ids[0, lo + 2:hi + 2].cpu())
        TR.append(((model.output_layer(h[0, lo:hi + 1]).float().argmax(-1)) == ids[0, lo + 1:hi + 2]).float().mean().item())
        CAT += [c] * (hi - lo)
log("MTP hidden states: %d positions | HF trunk vs vLLM refs teacher-forced agreement %.4f"
    % (sum(len(x) for x in MH), sum(TR) / len(TR)))
W = model.output_layer.weight.detach().float()
del model
torch.cuda.empty_cache()
H = torch.cat(MH).cuda().float()
Y = torch.cat(TG).cuda()
cats = CAT
V = W.shape[0]
def full_arg(Hx):
    return torch.cat([(Hx[i:i + 512] @ W.T).argmax(-1) for i in range(0, len(Hx), 512)])
fa = full_arg(H)
acc_full = (fa == Y).float()
def by_cat(x):
    out = {}
    for c in sorted(set(cats)):
        m = torch.tensor([cc == c for cc in cats], device="cuda")
        out[c] = float(x[m].mean())
    return out
res = {"positions": len(H), "full": dict(acc=float(acc_full.mean()), by_cat=by_cat(acc_full))}
log("full head    | MTP k=1 acceptance %.4f (tokens/pass %.3f) | %s" % (
    acc_full.mean(), 1 + acc_full.mean(), res["full"]["by_cat"]))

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
    return C, a

for K in (1024, 4096, 16384):
    C, a = kmeans(K)
    size = torch.bincount(a, minlength=K).float()
    for bud in (0.01, 0.02, 0.05, 0.10):
        hit, same, rows = [], 0, 0.0
        for i in range(0, len(H), 256):
            h = H[i:i + 256]
            s = h @ C.T
            order = s.argsort(-1, descending=True)
            cum = size[order].cumsum(-1)
            keep_n = (cum < bud * V).sum(-1) + 1
            rank = torch.empty_like(order)
            rank.scatter_(1, order, torch.arange(K, device="cuda").expand(len(h), -1))
            kept = rank < keep_n[:, None]
            L = (h @ W.T).masked_fill(~kept.gather(1, a[None].expand(len(h), -1)), float("-inf"))
            am = L.argmax(-1)
            hit.append((am == Y[i:i + 256]).float())
            same += int((am == fa[i:i + 256]).sum())
            rows += float(cum.gather(1, (keep_n - 1)[:, None]).sum())
        hit = torch.cat(hit)
        key = "centroid K=%d read %.0f%%" % (K, 100 * bud)
        res[key] = dict(acc=float(hit.mean()), by_cat=by_cat(hit), same_as_full=same / len(H),
                        rows_read=rows / len(H) / V, centroid_bytes_vs_head=K / V)
        log("%-26s | rows read %4.1f%% + centroids %4.1f%% | acceptance %.4f (full %.4f) | same draft as full %.4f | %s"
            % (key, 100 * res[key]["rows_read"], 100 * K / V, hit.mean(), acc_full.mean(), same / len(H),
               res[key]["by_cat"]))
json.dump(res, open("/vol/out/eka_mtp_centroid.json", "w"), indent=1)
'''


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=2 * 3600, memory=131072)
def run():
    VOL.reload()
    open("/tmp/child.py", "w").write(CHILD)
    assert subprocess.run([sys.executable, "-u", "/tmp/child.py"]).returncode == 0
    VOL.commit()


@app.local_entrypoint()
def main():
    run.remote()
