"""eka_speedbench.py -- EKA-1 on SPEED-Bench's 1k throughput split: vLLM at batch 1/8/32/100 and our batch-1
megakernel (eka_mk_v6.py, variant v6b), in ONE H100 container so both see the same card.

PROMPTS. nvidia/SPEED-Bench, config throughput_1k (1,536 prompts, built to ~1k o200k tokens). Its 'mixed' category
(HLE + AdaLEval StackSelect) ships only as placeholders that NVIDIA's SPECDEC_BENCH script must fetch (HLE is gated),
so the low_entropy (code, sorting) and high_entropy (book / writing continuation) prompts are used, alternating
low/high. Each is chat-framed with EKA's template and fitted to exactly PROMPT_LEN EKA tokens: truncated if longer,
padded with SPEED-Bench's own neutral suffix " please answer now." if shorter.
GENERATION. Greedy, exactly GEN_LEN tokens (ignore_eos), as EKA's report and the earlier random-prompt runs did.

vLLM: batch 1 times N_B1 prompts one at a time; batch B in (8, 32, 100) sends the first B prompts at once. Decode
ms/step = (wall - prefill-only wall) / (GEN_LEN - 1). Megakernel: N_MK prompts, teacher-forced prefill, then
GEN_LEN timed decode steps each; agreement checked on vLLM's batch-1 greedy output for 2 prompts.
Run from this folder:   modal run eka_speedbench.py          (~25-35 min of one H100)
"""
import os
import subprocess
import sys

import modal

REPO = "soketlabs/EKA-1"
VLLM_WHEEL = ("https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
              "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl")
PROMPT_LEN = 1024
GEN_LEN = 1024
BATCHES = (1, 8, 32, 100)
N_B1 = 16
N_MK = 10
PARQ = "/vol/inputs/speedbench/throughput_1k.parquet"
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
               "VLLM_USE_FLASHINFER_SAMPLER": "0", "CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "9.0"})
         .add_local_python_source("eka_mk_v6"))
app = modal.App("eka1-speedbench")

CHILD = r'''
import json, sys, time
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

PROMPT_LEN, GEN_LEN, N_B1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
BATCHES = [int(x) for x in sys.argv[4].split(",")]
rows = pq.read_table(sys.argv[5]).to_pylist()
real = [r for r in rows if "SHOULD BE FETCHED" not in r["turns"][0]]
low = [r for r in real if r["category"] == "low_entropy"]
high = [r for r in real if r["category"] == "high_entropy"]
order = [x for pair in zip(low, high) for x in pair][:max(BATCHES + [N_B1])]
print("SPEED-Bench throughput_1k: %d rows, %d real (%d low, %d high); 'mixed' is all placeholders" % (
    len(rows), len(real), len(low), len(high)), flush=True)
tok = AutoTokenizer.from_pretrained("/vol/repo", trust_remote_code=True)


def ids_of(text):
    s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False)["input_ids"]


def fit(text):
    if len(ids_of(text)) < PROMPT_LEN:
        while len(ids_of(text)) < PROMPT_LEN:
            text = text + " please answer now."
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(ids_of(text[:mid])) <= PROMPT_LEN:
            lo = mid
        else:
            hi = mid - 1
    return ids_of(text[:lo])


P = [fit(r["turns"][0]) for r in order]
CATS = [r["category"] for r in order]
print("fitted %d prompts | EKA-token lengths min %d max %d mean %.1f" % (
    len(P), min(map(len, P)), max(map(len, P)), sum(map(len, P)) / len(P)), flush=True)
llm = LLM(model="/vol/repo", trust_remote_code=True, dtype="bfloat16", max_model_len=PROMPT_LEN + GEN_LEN + 64,
          gpu_memory_utilization=0.90, max_num_seqs=max(BATCHES), seed=0)
sp = SamplingParams(temperature=0.0, max_tokens=GEN_LEN, ignore_eos=True)
sp1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)


def tp(ps):
    return [{"prompt_token_ids": p} for p in ps]


llm.generate(tp(P[:4]), SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True), use_tqdm=False)
out = dict(rows=[], ref=[], prompts=P[:max(N_B1, 16)], cats=CATS[:max(N_B1, 16)], prompt_len=PROMPT_LEN,
           gen_len=GEN_LEN)
for B in BATCHES:
    if B == 1:
        steps, n = [], 0
        for i, p in enumerate(P[:N_B1]):
            t0 = time.time()
            o = llm.generate(tp([p]), sp, use_tqdm=False)[0]
            dt = time.time() - t0
            t1 = time.time()
            llm.generate(tp([p]), sp1, use_tqdm=False)
            tpre = time.time() - t1
            steps.append(1000.0 * (dt - tpre) / (GEN_LEN - 1))
            n += len(o.outputs[0].token_ids)
            if i < 2:
                out["ref"].append(dict(prompt=p, gen=list(o.outputs[0].token_ids)))
            print("  b1 prompt %2d (%s): %.3f ms/step" % (i, CATS[i], steps[-1]), flush=True)
        ms = sum(steps) / len(steps)
        row = dict(batch=1, ms_step=ms, agg_tok_s=1000.0 / ms, user_tok_s=1000.0 / ms, n_prompts=N_B1)
    else:
        ps = P[:B]
        t0 = time.time()
        outs = llm.generate(tp(ps), sp, use_tqdm=False)
        dt = time.time() - t0
        t1 = time.time()
        llm.generate(tp(ps), sp1, use_tqdm=False)
        tpre = time.time() - t1
        ntok = sum(len(o.outputs[0].token_ids) for o in outs)
        ms = 1000.0 * (dt - tpre) / (GEN_LEN - 1)
        row = dict(batch=B, ms_step=ms, agg_tok_s=ntok / dt, user_tok_s=1000.0 / ms, n_prompts=B, wall_s=dt,
                   prefill_s=tpre)
    out["rows"].append(row)
    print("vLLM batch %3d | decode %.2f ms/step | %.0f tok/s aggregate | %.0f tok/s per user" % (
        B, row["ms_step"], row["agg_tok_s"], row["user_tok_s"]), flush=True)
json.dump(out, open("/vol/out/eka_speedbench_vllm.json", "w"))
'''


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=3 * 3600, memory=131072)
def bench():
    VOL.reload()
    subprocess.run([sys.executable, "test_hotpatch.py", "check"], cwd=os.path.join(CODE_DIR, "vllm_patch"),
                   check=True)
    open("/tmp/child.py", "w").write(CHILD)
    print("=" * 78 + "\n1. vLLM on SPEED-Bench 1k (low + high entropy), %d+%d tokens\n" % (PROMPT_LEN, GEN_LEN)
          + "=" * 78, flush=True)
    p = subprocess.run([sys.executable, "-u", "/tmp/child.py", str(PROMPT_LEN), str(GEN_LEN), str(N_B1),
                        ",".join(str(b) for b in BATCHES), PARQ])
    assert p.returncode == 0, "vLLM child failed"
    VOL.commit()
    print("=" * 78 + "\n2. megakernel v6b, batch 1, the same prompts\n" + "=" * 78, flush=True)
    import eka_mk_v6
    eka_mk_v6.mk_side.local(["v6b"], speed=dict(refs="/vol/out/eka_speedbench_vllm.json", n=N_MK,
                                                out="eka_speedbench_mk.json"))


@app.local_entrypoint()
def main():
    bench.remote()
