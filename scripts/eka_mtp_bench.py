"""eka_mtp_bench.py -- EKA-1's own MTP head as a speculative drafter in vLLM, batch 1.

The checkpoint ships one MTP depth (mtp.layers.0: eh_proj + MLA + latent MoE), but the Eka vLLM
patch skips it, and HF's mtp_speculative_generate verifies drafts one token at a time (so it
cannot be faster than plain decoding). This script:

  1. builds the same vLLM 0.31.0+cu129 image as eka_vllm_bench.py, hotpatched for Eka;
  2. installs eka_v1_mtp.py (this folder) as vLLM's draft model for method="mtp": registry entry
     EkaV1MTPModel, model type eka_v1_mtp in SpeculativeConfig, and an hf_config override that
     turns an eka_v1 config into the MTP draft config (the NemotronH-MTP recipe);
  3. at batch 1 (max_num_seqs=1, one request at a time), greedy, decodes 10 GSM8K test questions
     (chat template, up to 1,024 new tokens) with:  no drafting | MTP k=1 | k=2 | k=3
     (k>1 reuses the single MTP depth, as vLLM does for 1-layer MTP heads);
  4. reports decode tok/s, ms per token, speedup over k=0, MTP acceptance (accepted / drafted,
     tokens per verify pass), and how many output tokens match the k=0 greedy text.

Each configuration runs in its own process so the GPU is fully released between them.
Run from this folder:   modal run eka_mtp_bench.py            (~20-25 min of H100)
                        modal run eka_mtp_bench.py --ks 0,1
"""
import importlib.util
import os
import subprocess
import sys

import modal

REPO = "soketlabs/EKA-1"
VLLM_WHEEL = ("https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
              "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl")
N_PROMPTS = 10
MAX_TOKENS = 1024

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
REPO_DIR = "/vol/repo"
OUT_DIR = "/vol/out"
CODE_DIR = "/root/eka_code"
MTP_SRC = "/root/eka_v1_mtp.py"


def _install_mtp():
    """Register eka_v1_mtp as an MTP draft model in the installed (already hotpatched) vLLM."""
    import shutil
    vd = importlib.util.find_spec("vllm").submodule_search_locations[0]
    shutil.copy(MTP_SRC, os.path.join(vd, "model_executor", "models", "eka_v1_mtp.py"))

    def insert(rel, anchor, new_lines, after=True):
        p = os.path.join(vd, rel)
        lines = open(p).read().split("\n")
        if any(l.strip() == new_lines[0].strip() for l in lines):
            print("  %s: already patched" % rel)
            return
        hits = [i for i, l in enumerate(lines) if l.strip() == anchor]
        assert len(hits) == 1, (rel, anchor, len(hits))
        i = hits[0]
        ind = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
        block = [ind + l if l else l for l in new_lines]
        lines[i + 1 if after else i:i + 1 if after else i] = block
        open(p, "w").write("\n".join(lines))
        print("  %s: patched" % rel)

    insert("model_executor/models/registry.py",
           '"NemotronHMTPModel": ("nemotron_h_mtp", "NemotronHMTP"),',
           ['"EkaV1MTPModel": ("eka_v1_mtp", "EkaV1MTP"),'])
    insert("config/speculative.py", '"nemotron_h_mtp",', ['"eka_v1_mtp",'])
    insert("config/speculative.py", 'if hf_config.model_type == "qwen3_next":',
           ['if hf_config.model_type == "eka_v1":',
            '    hf_config.model_type = "eka_v1_mtp"',
            'if hf_config.model_type == "eka_v1_mtp":',
            '    n_predict = int(getattr(hf_config, "mtp_num_layers", 1) or 1)',
            '    hf_config.update({"n_predict": n_predict, "num_nextn_predict_layers": n_predict,',
            '                      "architectures": ["EkaV1MTPModel"]})',
            ''], after=False)
    p = os.path.join(vd, "transformers_utils", "model_arch_config_convertor.py")
    s = open(p).read()
    line = 'MODEL_ARCH_CONFIG_CONVERTORS["eka_v1_mtp"] = EkaV1ModelArchConfigConvertor'
    if line not in s:
        assert "class EkaV1ModelArchConfigConvertor" in s, "run hotpatch_vllm.py first"
        open(p, "w").write(s.rstrip("\n") + "\n" + line + "\n")
    subprocess.run([sys.executable, "-c",
                    "from typing import get_args\n"
                    "from vllm.model_executor.models.registry import _SPECULATIVE_DECODING_MODELS as M\n"
                    "from vllm.config.speculative import MTPModelTypes\n"
                    "assert 'EkaV1MTPModel' in M and 'eka_v1_mtp' in get_args(MTPModelTypes)\n"
                    "print('  verified: EkaV1MTPModel registered as an MTP draft')"], check=True)


def _bake():
    from huggingface_hub import snapshot_download
    p = snapshot_download(REPO, local_dir=CODE_DIR, allow_patterns=["*.py", "*.json", "vllm_patch/*"])
    subprocess.run([sys.executable, "-u", "hotpatch_vllm.py", "--skip-install"],
                   cwd=os.path.join(p, "vllm_patch"), check=True)
    _install_mtp()


image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .apt_install("git")
         .pip_install("huggingface_hub[hf_transfer]", "numpy", "safetensors", "datasets")
         .pip_install("vllm @ " + VLLM_WHEEL, extra_index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("torchcodec==0.17.0+cu126", index_url="https://download.pytorch.org/whl/cu126",
                      extra_options="--no-deps --force-reinstall")
         .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eka_v1_mtp.py"),
                         MTP_SRC, copy=True)
         .run_function(_bake)
         .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/vol/hf", "EKA_PRINT_ARCH": "0",
               "VLLM_USE_FLASHINFER_SAMPLER": "0", "CUDA_HOME": "/usr/local/cuda",
               "VLLM_CACHE_ROOT": "/vol/vllm_cache"}))
app = modal.App("eka1-mtp-bench")

CHILD = r'''
import json, sys, time
from vllm import LLM, SamplingParams

k = int(sys.argv[1])
qs = json.load(open("/tmp/eka_q.json"))
kw = dict(model=REPO_DIR, trust_remote_code=True, max_model_len=4096, max_num_seqs=1,
          gpu_memory_utilization=0.90, disable_log_stats=False, seed=0)
if k > 0:
    kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": k}
t0 = time.time()
llm = LLM(**kw)
load_s = time.time() - t0
tok = llm.get_tokenizer()
if qs and isinstance(qs[0], list):           # SPEED-Bench mode: token ids, fixed-length greedy output
    prompts = [{"prompt_token_ids": q} for q in qs]
    NTOK, IGN = 1024, True                    # 1,024 as the megakernel's SPEED-Bench decode (was 512)
else:
    prompts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                       add_generation_prompt=True) for q in qs]
    NTOK, IGN = MAX_TOKENS, False


def spec_counters():
    out = {}
    try:
        for m in llm.get_metrics():
            if "spec_decode" in m.name:
                out[m.name] = list(m.values) if hasattr(m, "values") else m.value
    except Exception as e:  # metrics API differences must not kill the timing run
        out["error"] = repr(e)
    return out


greedy = SamplingParams(temperature=0.0, max_tokens=NTOK, ignore_eos=IGN)
first = SamplingParams(temperature=0.0, max_tokens=1)
llm.generate(prompts[:1], SamplingParams(temperature=0.0, max_tokens=64), use_tqdm=False)
c0 = spec_counters()
rows = []
for p in prompts:
    t = time.perf_counter()
    llm.generate([p], first, use_tqdm=False)
    t_first = time.perf_counter() - t
    t = time.perf_counter()
    o = llm.generate([p], greedy, use_tqdm=False)[0].outputs[0]
    dt = time.perf_counter() - t
    rows.append(dict(n=len(o.token_ids), s=dt, s_first=t_first, ids=list(o.token_ids)))
c1 = spec_counters()
print("RESULT_JSON " + json.dumps(dict(k=k, load_s=load_s, rows=rows, c0=c0, c1=c1)), flush=True)
'''.replace("REPO_DIR", repr(REPO_DIR)).replace("MAX_TOKENS", str(MAX_TOKENS))


def _counter(c, key):
    v = c.get(key)
    if isinstance(v, list):
        return sum(v)
    return v or 0


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=3 * 3600, memory=65536)
def bench(ks, source="gsm8k"):
    import json

    subprocess.run([sys.executable, "test_hotpatch.py", "check"],
                   cwd=os.path.join(CODE_DIR, "vllm_patch"), check=True)
    subprocess.run([sys.executable, "-c", "import vllm.model_executor.models.eka_v1_mtp as m; "
                    "print('  eka_v1_mtp imports:', m.EkaV1MTP.__name__)"], check=True)
    VOL.reload()
    assert os.path.exists(os.path.join(REPO_DIR, "config.json")), "run eka_vllm_bench.py once first"
    if source == "speedbench":
        qs = json.load(open(os.path.join(OUT_DIR, "eka_speedbench_vllm.json")))["prompts"][:16]
        print("SPEED-Bench 1k: %d prompts of %d EKA tokens, 1024 greedy tokens each (ignore_eos)"
              % (len(qs), len(qs[0])), flush=True)
    elif source == "random":
        # the report's 1K/1K setting: random 1,024-token prompts (fixed seed), 1,024 greedy tokens each
        import random
        cfgv = json.load(open(os.path.join(REPO_DIR, "config.json")))["vocab_size"]
        rng = random.Random(123)
        qs = [[rng.randrange(1000, cfgv - 1000) for _ in range(1024)] for _ in range(16)]
        print("random 1K/1K: %d prompts of 1024 random tokens, 1024 greedy tokens each (ignore_eos)" % len(qs),
              flush=True)
    else:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="test")
        qs = [ds[i]["question"] + "\nSolve step by step and give the final answer."
              for i in range(N_PROMPTS)]
    json.dump(qs, open("/tmp/eka_q.json", "w"))
    open("/tmp/eka_child.py", "w").write(CHILD)

    res = {}
    for k in ks:
        print("=" * 78 + "\nk = %d %s" % (k, "(no drafting)" if k == 0 else "(MTP drafts per pass)"),
              flush=True)
        pr = subprocess.run([sys.executable, "/tmp/eka_child.py", str(k)], capture_output=True, text=True)
        line = [l for l in pr.stdout.splitlines() if l.startswith("RESULT_JSON ")]
        if pr.returncode != 0 or not line:
            print(pr.stdout[-4000:])
            print(pr.stderr[-8000:])
            print("!! k=%d failed (exit %d)" % (k, pr.returncode), flush=True)
            continue
        r = json.loads(line[-1][len("RESULT_JSON "):])
        res[k] = r
        ntok = sum(x["n"] for x in r["rows"])
        dec_s = sum(x["s"] - x["s_first"] for x in r["rows"])
        dec_n = sum(x["n"] - 1 for x in r["rows"])
        r["tok_s"] = dec_n / dec_s
        drafts = _counter(r["c1"], "vllm:spec_decode_num_drafts") - _counter(r["c0"], "vllm:spec_decode_num_drafts")
        dtoks = (_counter(r["c1"], "vllm:spec_decode_num_draft_tokens")
                 - _counter(r["c0"], "vllm:spec_decode_num_draft_tokens"))
        acc = (_counter(r["c1"], "vllm:spec_decode_num_accepted_tokens")
               - _counter(r["c0"], "vllm:spec_decode_num_accepted_tokens"))
        r["accept"] = acc / dtoks if dtoks else None
        r["tok_per_pass"] = 1 + acc / drafts if drafts else None
        print("  engine load %.0f s | %d tokens over %d prompts | decode %.1f tok/s (%.2f ms/token)"
              % (r["load_s"], ntok, len(r["rows"]), r["tok_s"], 1000.0 / r["tok_s"]), flush=True)
        if k > 0:
            print("  drafts %d, draft tokens %d, accepted %d -> acceptance %s, tokens per verify pass %s"
                  % (drafts, dtoks, acc, "%.1f%%" % (100 * r["accept"]) if r["accept"] is not None else "?",
                     "%.2f" % r["tok_per_pass"] if r["tok_per_pass"] else "?"), flush=True)
            if "error" in r["c1"]:
                print("  metrics:", r["c1"]["error"])
            pp1 = r["c1"].get("vllm:spec_decode_num_accepted_tokens_per_pos")
            pp0 = r["c0"].get("vllm:spec_decode_num_accepted_tokens_per_pos")
            if isinstance(pp1, list) and drafts:
                pp0 = pp0 if isinstance(pp0, list) else [0] * len(pp1)
                per = [(a - b) / drafts for a, b in zip(pp1, pp0)]
                cond = [per[0]] + [per[i] / per[i - 1] if per[i - 1] else 0.0 for i in range(1, len(per))]
                r["per_pos"] = per
                print("  accepted per draft position (of all passes): %s | conditional on the previous: %s"
                      % (" ".join("%.3f" % x for x in per), " ".join("%.3f" % x for x in cond)), flush=True)

    print("=" * 78)
    base = res.get(0)
    print("%-4s %9s %10s %9s %11s %12s %14s" % ("k", "tok/s", "ms/token", "speedup", "acceptance",
                                                 "tok/pass", "same as k=0"))
    for k, r in res.items():
        same = "-"
        if base is not None and k != 0:
            m = t = 0
            for a, b in zip(base["rows"], r["rows"]):
                n = 0
                for x, y in zip(a["ids"], b["ids"]):
                    if x != y:
                        break
                    n += 1
                m += n
                t += len(a["ids"])
            same = "%.1f%%" % (100.0 * m / max(t, 1))
        print("%-4d %9.1f %10.2f %8.2fx %11s %12s %14s"
              % (k, r["tok_s"], 1000.0 / r["tok_s"], r["tok_s"] / base["tok_s"] if base else float("nan"),
                 "%.1f%%" % (100 * r["accept"]) if r.get("accept") is not None else "-",
                 "%.2f" % r["tok_per_pass"] if r.get("tok_per_pass") else "-", same))
    print("(same as k=0 = share of k=0's greedy tokens reproduced before the first divergence)")
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump({str(k): {kk: vv for kk, vv in r.items() if kk != "rows"} | {"rows": [
        {kk: vv for kk, vv in x.items() if kk != "ids"} for x in r["rows"]]} for k, r in res.items()},
        open(os.path.join(OUT_DIR, "eka_mtp_bench.json"), "w"), indent=1)
    VOL.commit()


@app.local_entrypoint()
def main(ks: str = "0,1,2,3", source: str = "gsm8k"):
    bench.remote([int(x) for x in ks.split(",") if x.strip()], source)
