"""eka_sb_refs.py -- vLLM bf16 greedy references for ALL 16 SPEED-Bench prompts (the old file kept only 2).

Reads /vol/out/eka_speedbench_vllm.json (16 prompts of 1,024 EKA tokens, 8 low + 8 high entropy), continues every
prompt GEN_LEN tokens greedily (ignore_eos, as eka_speedbench.py), and writes /vol/out/eka_sb_refs16.json with the
same fields plus ref (16 entries) and ref_cats, so eka_mk_v7.py --speed can measure teacher-forced agreement on all
16 x 1,024 tokens instead of 2 x 1,024.
Run from this folder:   modal run eka_sb_refs.py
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
app = modal.App("eka1-sb-refs")

CHILD = r'''
import json
from vllm import LLM, SamplingParams
d = json.load(open("/vol/out/eka_speedbench_vllm.json"))
G = d["gen_len"]
llm = LLM(model="/vol/repo", trust_remote_code=True, dtype="bfloat16", max_model_len=d["prompt_len"] + G + 64,
          gpu_memory_utilization=0.90, max_num_seqs=16, seed=0)
outs = llm.generate([{"prompt_token_ids": p} for p in d["prompts"]],
                    SamplingParams(temperature=0.0, max_tokens=G, ignore_eos=True), use_tqdm=False)
d["ref"] = [dict(prompt=p, gen=list(o.outputs[0].token_ids)) for p, o in zip(d["prompts"], outs)]
d["ref_cats"] = list(d["cats"])
old = json.load(open("/vol/out/eka_speedbench_vllm.json"))["ref"]
same = sum(int(a["gen"] == b["gen"]) for a, b in zip(old, d["ref"]))
json.dump(d, open("/vol/out/eka_sb_refs16.json", "w"))
print("refs: %d x %d tokens | the old file's 2 refs reproduced exactly: %d of %d" % (len(d["ref"]), G, same, len(old)),
      flush=True)
'''


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=3600, memory=131072)
def run():
    VOL.reload()
    subprocess.run([sys.executable, "test_hotpatch.py", "check"], cwd=os.path.join(CODE_DIR, "vllm_patch"), check=True)
    open("/tmp/child.py", "w").write(CHILD)
    assert subprocess.run([sys.executable, "-u", "/tmp/child.py"]).returncode == 0
    VOL.commit()


@app.local_entrypoint()
def main():
    run.remote()
