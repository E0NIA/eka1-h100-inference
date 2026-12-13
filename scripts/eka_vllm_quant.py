"""eka_vllm_quant.py -- EKA-1 on vLLM in 8 bits: SPEED-Bench speed and agreement, bf16 vs fp8 vs experts_int8.

Every layer of the EKA vLLM patch is a standard vLLM linear (Column/Row/Merged/Replicated) or FusedMoE that passes
quant_config through, so vLLM's online 8-bit modes apply to the bf16 checkpoint as is:
  bf16          control (same container, same prompts)
  fp8           W8A8 FP8 (per-tensor dynamic activations) on every linear layer and the routed experts (H100 FP8 MMA);
                the lm_head and the router stay bf16
  experts_int8  int8 weights (W8A16) for the routed experts only; everything else bf16
The 16 SPEED-Bench prompts (8 low / 8 high entropy, 1,024 EKA tokens) and their vLLM bf16 greedy continuations come
from /vol/out/eka_sb_refs16.json (eka_sb_refs.py). Per mode, in its own process:
  batch 1      16 prompts one at a time, 1,024 greedy tokens: ms per decode step (prefill subtracted)
  batch 8/32/100  prompts repeated to fill the batch (prefix caching off): ms per step and aggregate tok/s
  agreement    teacher-forced: prompt + bf16 continuation scored with prompt_logprobs; the top-1 token at every
               continuation position vs the reference token (the metric of the megakernel tables)
Run from this folder:   modal run eka_vllm_quant.py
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
app = modal.App("eka1-vllm-quant")

CHILD = r'''
import json, sys, time
from vllm import LLM, SamplingParams
mode = sys.argv[1]
d = json.load(open("/vol/out/eka_sb_refs16.json"))
P, CATS, REF = d["prompts"], d["cats"], d["ref"]
G = d["gen_len"]
kw = dict(model="/vol/repo", trust_remote_code=True, dtype="bfloat16", max_model_len=len(P[0]) + G + 64,
          gpu_memory_utilization=0.90, max_num_seqs=100, seed=0, enable_prefix_caching=False)
if mode != "bf16":
    kw["quantization"] = mode
t0 = time.time()
llm = LLM(**kw)
print("[%s] engine loaded in %.0f s" % (mode, time.time() - t0), flush=True)
tp = lambda ps: [{"prompt_token_ids": p} for p in ps]
sp = SamplingParams(temperature=0.0, max_tokens=G, ignore_eos=True)
sp1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
llm.generate(tp(P[:4]), SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True), use_tqdm=False)
res = dict(mode=mode, rows=[])
steps = []
for i, p in enumerate(P):
    t0 = time.time(); llm.generate(tp([p]), sp, use_tqdm=False); dt = time.time() - t0
    t1 = time.time(); llm.generate(tp([p]), sp1, use_tqdm=False); tpre = time.time() - t1
    steps.append(1000.0 * (dt - tpre) / (G - 1))
ms = sum(steps) / len(steps)
res["rows"].append(dict(batch=1, ms_step=ms, tok_s=1000.0 / ms))
print("[%s] batch   1 | %.3f ms/step | %.0f tok/s" % (mode, ms, 1000.0 / ms), flush=True)
for B in (8, 32, 100):
    ps = (P * ((B + len(P) - 1) // len(P)))[:B]
    t0 = time.time(); outs = llm.generate(tp(ps), sp, use_tqdm=False); dt = time.time() - t0
    t1 = time.time(); llm.generate(tp(ps), sp1, use_tqdm=False); tpre = time.time() - t1
    ntok = sum(len(o.outputs[0].token_ids) for o in outs)
    msb = 1000.0 * (dt - tpre) / (G - 1)
    res["rows"].append(dict(batch=B, ms_step=msb, agg_tok_s=ntok / dt))
    print("[%s] batch %3d | %.2f ms/step | %.0f tok/s aggregate" % (mode, B, msb, ntok / dt), flush=True)
# teacher-forced agreement with the bf16 references: top-1 of every continuation position
spl = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)   # 1: the rank-1 token is always included
agree, tot, cat = 0, 0, {}
for r, c in zip(REF, d["ref_cats"]):
    p, g = r["prompt"], r["gen"]
    o = llm.generate(tp([p + g[:-1]]), spl, use_tqdm=False)[0]
    pl = o.prompt_logprobs                       # per prompt position: {token_id: Logprob} incl. the rank-1 token
    a = 0
    for j, ref_tok in enumerate(g):
        # g[j] sits at prompt index len(p)+j; vLLM's entry k holds the logprobs of token k given tokens < k; the last
        # reference token is not in the prompt, so it is compared with the one greedy token generated after it
        ent = pl[len(p) + j] if len(p) + j < len(pl) else None
        if ent is None:
            top = o.outputs[0].token_ids[0]
        else:
            top = min(ent.items(), key=lambda kv: kv[1].rank)[0]
        a += int(top == ref_tok)
    agree += a; tot += len(g)
    v = cat.setdefault(c, [0, 0]); v[0] += a; v[1] += len(g)
res["agree"] = agree / tot
res["agree_cat"] = {k: v[0] / v[1] for k, v in cat.items()}
print("[%s] teacher-forced agreement with vLLM bf16 refs: %.2f%% | %s" % (
    mode, 100 * agree / tot, " ".join("%s %.2f%%" % (k, 100 * v[0] / v[1]) for k, v in cat.items())), flush=True)
json.dump(res, open("/vol/out/eka_vllm_quant_%s.json" % mode, "w"), indent=1)
'''


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=3 * 3600, memory=131072)
def run(modes: list):
    VOL.reload()
    subprocess.run([sys.executable, "test_hotpatch.py", "check"], cwd=os.path.join(CODE_DIR, "vllm_patch"), check=True)
    open("/tmp/child.py", "w").write(CHILD)
    for m in modes:
        print("=" * 70 + "\n" + m + "\n" + "=" * 70, flush=True)
        rc = subprocess.run([sys.executable, "-u", "/tmp/child.py", m]).returncode
        if rc:
            print("!! %s failed (exit %d)" % (m, rc), flush=True)
    VOL.commit()


@app.local_entrypoint()
def main(modes: str = "bf16,fp8,experts_int8"):
    run.remote([m.strip() for m in modes.split(",")])
