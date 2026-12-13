"""eka_ceiling.py -- how many tokens per pass can a PHRASE drafter (+ a copy-from-context drafter) reach on EKA-1's
own SPEED-Bench continuations? Ceilings only (a perfect head), measured before any training money is spent.

Texts: every real prompt of SPEED-Bench throughput_1k (low + high entropy; 'mixed' is placeholders), fitted to 1,024
EKA tokens exactly as eka_speedbench.py does, continued GREEDILY by EKA-1 in vLLM. The first EVAL prompts of the
low/high alternation (the ones the speed benchmarks use) are held out and continued for EVAL_NEW tokens; the rest
are the mining corpus (MINE_NEW tokens each). Vocabularies of 8k / 14k / 33k / 80k entries are mined on the mining
corpus with e138's rules (1-3 words, modal expansion >= 0.75, phrases ranked by expected banked tokens, unigrams
capped at half). On the held-out continuations, per category:
  ceiling   e138's 1 + coverage x expansion over the greedy segmentation
  phrase    a greedy-decoding walk where each pass drafts the BEST matching entry (bonus = the entry's first token,
            e138's alignment) -- a perfect head, landing 1.0
  copy      prompt lookup: the last 3 (else 2) tokens are looked up in prompt + text so far, the 8 tokens that
            followed their latest earlier occurrence are drafted
  both      the better of the two each pass
Head sizes for EKA (d_model 2688, H 256): params = 2dH + H^2 + 6H + V(H+1) -> 8k 3.5 M, 14k 5.0 M, 33k 9.9 M, 80k 22 M.
Run from this folder:   modal run eka_ceiling.py      (~10-15 min of one H100)
"""
import os
import subprocess
import sys

import modal

REPO = "soketlabs/EKA-1"
VLLM_WHEEL = ("https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
              "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl")
PARQ = "/vol/inputs/speedbench/throughput_1k.parquet"
EVAL, EVAL_NEW, MINE_NEW = 64, 512, 1024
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
app = modal.App("eka1-ceiling")

GEN = r'''
import json, sys
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
EVAL, EVAL_NEW, MINE_NEW = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
rows = pq.read_table(sys.argv[4]).to_pylist()
real = [r for r in rows if "SHOULD BE FETCHED" not in r["turns"][0]]
low = [r for r in real if r["category"] == "low_entropy"]
high = [r for r in real if r["category"] == "high_entropy"]
order = [x for pair in zip(low, high) for x in pair]
order += [r for r in (low + high) if r not in order]
tok = AutoTokenizer.from_pretrained("/vol/repo", trust_remote_code=True)


def ids_of(text):
    s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False)["input_ids"]


def fit(text, L=1024):
    while len(ids_of(text)) < L:
        text = text + " please answer now."
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(ids_of(text[:mid])) <= L:
            lo = mid
        else:
            hi = mid - 1
    return ids_of(text[:lo])


P = [fit(r["turns"][0]) for r in order]
C = [r["category"] for r in order]
llm = LLM(model="/vol/repo", trust_remote_code=True, dtype="bfloat16", max_model_len=1024 + MINE_NEW + 64,
          gpu_memory_utilization=0.92, max_num_seqs=256, seed=0)
ev = llm.generate([{"prompt_token_ids": p} for p in P[:EVAL]],
                  SamplingParams(temperature=0.0, max_tokens=EVAL_NEW, ignore_eos=True), use_tqdm=False)
mi = llm.generate([{"prompt_token_ids": p} for p in P[EVAL:]],
                  SamplingParams(temperature=0.0, max_tokens=MINE_NEW), use_tqdm=False)
json.dump(dict(eval=[dict(p=P[i], g=list(o.outputs[0].token_ids), c=C[i]) for i, o in enumerate(ev)],
               mine=[dict(p=P[EVAL + i], g=list(o.outputs[0].token_ids), c=C[EVAL + i]) for i, o in enumerate(mi)]),
          open("/tmp/eka_ceiling_texts.json", "w"))
print("eval %d texts x %d tokens | mining %d texts, %d tokens" % (
    len(ev), EVAL_NEW, len(mi), sum(len(o.outputs[0].token_ids) for o in mi)), flush=True)
'''

CEIL = r'''
import json, re
from collections import Counter, defaultdict
from transformers import AutoTokenizer
D = json.load(open("/tmp/eka_ceiling_texts.json"))
tok = AutoTokenizer.from_pretrained("/vol/repo", trust_remote_code=True)
WORD_RE = re.compile(r"(?u)\s*(?:\w+|[^\s\w])")
MAX_GRAM, MAX_UNIT_TOK, MIN_MODAL, UNI_CAP, MIN_COUNT = 3, 16, 0.75, 0.5, 3
EOS = {tok.eos_token_id} if tok.eos_token_id is not None else set()


def align(ids):
    txt = tok.decode(ids).rstrip()
    ws = WORD_RE.findall(txt)
    if "".join(ws) != txt:
        return None
    enc = tok(txt, add_special_tokens=False, return_offsets_mapping=True)
    ids2, offs = list(enc["input_ids"]), enc["offset_mapping"]
    st, ti, pos = [], 0, 0
    for w in ws:
        a, b = pos, pos + len(w)
        pos = b
        while ti < len(ids2) and offs[ti][1] <= a:
            ti += 1
        st.append(ti)
        while ti < len(ids2) and offs[ti][0] < b:
            ti += 1
    st.append(len(ids2))
    return ids2, ws, st


def strip_eos(g):
    while g and g[-1] in EOS:
        g = g[:-1]
    return g


MINE = [a for a in (align(strip_eos(r["g"])) for r in D["mine"]) if a]
EV = []
for r in D["eval"]:
    a = align(strip_eos(r["g"]))
    if a:
        EV.append((r["c"], r["p"], a))
print("aligned: mining %d texts (%d tokens) | eval %d texts" % (len(MINE), sum(len(a[0]) for a in MINE), len(EV)),
      flush=True)
CNT, EXPN = {}, {}
alive = None
for n in range(1, MAX_GRAM + 1):
    CNT[n], EXPN[n] = Counter(), defaultdict(Counter)
    for ids, ws, st in MINE:
        for i in range(len(ws) - n + 1):
            if n > 1 and "".join(ws[i:i + n - 1]) not in alive:
                continue
            a, b = st[i], st[i + n]
            if b > a and b - a <= MAX_UNIT_TOK:
                k = "".join(ws[i:i + n])
                CNT[n][k] += 1
                EXPN[n][k][tuple(ids[a:b])] += 1
    alive = {k for k, c in CNT[n].items() if c >= MIN_COUNT}
uni_all = [w for w, c in CNT[1].most_common() if c >= MIN_COUNT]
ph_all = []
for n in range(2, MAX_GRAM + 1):
    for k, c in CNT[n].items():
        if c < MIN_COUNT:
            continue
        tup, hits = max(EXPN[n][k].items(), key=lambda z: z[1])
        modal = hits / sum(EXPN[n][k].values())
        if modal >= MIN_MODAL:
            ph_all.append((c * (len(tup) - 1) * modal, k, n))
ph_all.sort(reverse=True)
print("candidates: %d unigrams, %d phrases (count >= %d)" % (len(uni_all), len(ph_all), MIN_COUNT), flush=True)


def build(V):
    uni = uni_all[:int(UNI_CAP * V)]
    voc = uni + [k for _s, k, _n in ph_all[:max(0, V - len(uni))]]
    pre = []
    for w in voc:
        n = next(m for m in range(1, MAX_GRAM + 1) if w in EXPN[m])
        pre.append(max(EXPN[n][w].items(), key=lambda z: z[1])[0])
    return {w: i for i, w in enumerate(voc)}, pre, len(voc)


def banked(ws, st, ids, i, wrow, pre):
    """best entry matching at word i whose modal expansion equals the real tokens: tokens beyond the first."""
    best = 0
    for g in range(min(MAX_GRAM, len(ws) - i), 0, -1):
        r = wrow.get("".join(ws[i:i + g]))
        if r is None:
            continue
        a, b = st[i], st[i + g]
        if b > a and tuple(ids[a:b]) == pre[r]:
            best = max(best, b - a - 1)
    return best


def copy_len(ctx, t, rest, K=8):
    """prompt lookup at text position t (bonus = ctx[t] already emitted): last 3 / 2 tokens -> what followed."""
    for n in (3, 2):
        if t + 1 < n:
            continue
        key = ctx[t + 1 - n:t + 1]
        for j in range(t - n, -1, -1):
            if ctx[j:j + n] == key:
                prop = ctx[j + n:j + n + K]
                k = 0
                while k < len(prop) and k < len(rest) and prop[k] == rest[k]:
                    k += 1
                return k
    return 0


res = {}
for V in (8000, 14000, 33000, 80000):
    wrow, pre, Vr = build(V)
    npar = 2 * 2688 * 256 + 256 * 256 + 6 * 256 + Vr * 257
    out = {}
    for cat in ("low_entropy", "high_entropy", "all"):
        cov_n = cov_d = exp_s = 0
        walk = {"phrase": [0, 0], "copy": [0, 0], "both": [0, 0]}
        for c, p, (ids, ws, st) in EV:
            if cat != "all" and c != cat:
                continue
            i = 0
            while i < len(ws):
                bestg = None
                for g in range(min(MAX_GRAM, len(ws) - i), 0, -1):
                    if "".join(ws[i:i + g]) in wrow:
                        bestg = g
                        break
                cov_d += 1
                if bestg is None:
                    i += 1
                    continue
                b = banked(ws, st, ids, i, wrow, pre)
                if b or any(st[i + g] > st[i] and tuple(ids[st[i]:st[i + g]]) == pre[wrow["".join(ws[i:i + g])]]
                            for g in range(1, min(MAX_GRAM, len(ws) - i) + 1) if "".join(ws[i:i + g]) in wrow):
                    cov_n += 1
                    exp_s += b
                i += bestg
            # walk: per token position, banked tokens by a phrase starting there (word starts only) and by copying
            wstart = {s: k for k, s in enumerate(st[:-1])}
            ctx = list(p) + list(ids)
            L0 = len(p)
            for mode in walk:
                t = passes = 0
                while t < len(ids):
                    ph = banked(ws, st, ids, wstart[t], wrow, pre) if t in wstart else 0
                    cp = copy_len(ctx, L0 + t, ids[t + 1:]) if mode != "phrase" else 0
                    acc = {"phrase": ph, "copy": cp, "both": max(ph, cp)}[mode]
                    passes += 1
                    t += 1 + acc
                walk[mode][0] += len(ids)
                walk[mode][1] += passes
        cov = cov_n / max(cov_d, 1)
        expn = exp_s / max(cov_n, 1)
        out[cat] = dict(ceiling=1 + cov * expn, coverage=cov, expansion=expn,
                        **{m: v[0] / max(v[1], 1) for m, v in walk.items()})
    res[V] = dict(params_m=npar / 1e6, entries=Vr, **out)
    print("V %5d (%.1f M params) | " % (Vr, npar / 1e6) + " | ".join(
        "%s: ceiling %.2f, phrase walk %.2f, copy %.2f, both %.2f" % (
            k[:4], out[k]["ceiling"], out[k]["phrase"], out[k]["copy"], out[k]["both"])
        for k in ("low_entropy", "high_entropy", "all")), flush=True)
json.dump(res, open("/vol/out/eka_ceiling.json", "w"), indent=1)
'''


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=2 * 3600, memory=65536, cpu=8)
def run():
    VOL.reload()
    subprocess.run([sys.executable, "test_hotpatch.py", "check"], cwd=os.path.join(CODE_DIR, "vllm_patch"),
                   check=True)
    open("/tmp/gen.py", "w").write(GEN)
    open("/tmp/ceil.py", "w").write(CEIL)
    assert subprocess.run([sys.executable, "-u", "/tmp/gen.py", str(EVAL), str(EVAL_NEW), str(MINE_NEW),
                           PARQ]).returncode == 0
    assert subprocess.run([sys.executable, "-u", "/tmp/ceil.py"]).returncode == 0
    VOL.commit()


@app.local_entrypoint()
def main():
    run.remote()
