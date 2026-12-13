"""eka_expert_overlap.py -- how many distinct experts do consecutive tokens use? (prices an MTP 2-token verify)

A k-token speculative verify reads every expert any of the k tokens routes to, so the routed-expert bytes of a
verify pass scale with the UNION of their top-6 sets, not with 6. HF EKA-1 runs teacher-forced over the SPEED-Bench
references (/vol/out/eka_sb_refs16.json); a hook on every TopKRouter records each token's top-6 experts. Reported per
MoE layer and overall: mean union size for windows of k = 1, 2, 3 consecutive continuation tokens, i.e. the expert
bytes of a k-token verify relative to one token (6 experts).
Run from this folder:   modal run eka_expert_overlap.py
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

app = modal.App("eka1-expert-overlap")

CHILD = r'''
import json
import torch
from transformers import AutoModelForCausalLM
d = json.load(open("/vol/out/eka_sb_refs16.json"))
model = AutoModelForCausalLM.from_pretrained("/vol/repo", trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
routers = [(n, m) for n, m in model.named_modules() if type(m).__name__ == "TopKRouter" and not n.startswith("mtp")]
cap = {}
def hook(name):
    def f(_m, _i, out):
        cap[name] = out[0].detach().cpu()
    return f
for n, m in routers:
    m.register_forward_hook(hook(n))
print("MoE routers hooked:", len(routers), flush=True)
U = {k: [] for k in (1, 2, 3)}
per_layer = {n: [] for n, _ in routers}
with torch.inference_mode():
    for r in d["ref"][:8]:
        ids = torch.tensor([r["prompt"] + r["gen"]], device="cuda")
        P = len(r["prompt"])
        model.model(input_ids=ids, use_cache=False)
        for n, _ in routers:
            idx = cap[n][P:]                                   # [T_gen, 6] experts of the continuation tokens
            for k in (1, 2, 3):
                for t in range(0, idx.shape[0] - k + 1, k):
                    u = len(set(idx[t:t + k].flatten().tolist()))
                    U[k].append(u)
                    if k == 2:
                        per_layer[n].append(u)
res = {"union_mean": {k: sum(v) / len(v) for k, v in U.items()},
       "pair_union_per_layer": {n: sum(v) / len(v) for n, v in per_layer.items()}}
print("distinct experts per verify window (6 = one token):", {k: round(v, 2) for k, v in res["union_mean"].items()})
pl = sorted(res["pair_union_per_layer"].values())
print("2-token union per MoE layer: min %.2f median %.2f max %.2f" % (pl[0], pl[len(pl) // 2], pl[-1]))
json.dump(res, open("/vol/out/eka_expert_overlap.json", "w"), indent=1)
'''


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=3600, memory=131072)
def run():
    VOL.reload()
    open("/tmp/child.py", "w").write(CHILD)
    assert subprocess.run([sys.executable, "-u", "/tmp/child.py"]).returncode == 0
    VOL.commit()


@app.local_entrypoint()
def main():
    run.remote()
