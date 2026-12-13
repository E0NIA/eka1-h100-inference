"""eka_stage2b.py -- Step 2B (Fusion 1): 3-layer EAGLE-3 dense multi-step drafter (~98M params)
trained at max H100 GPU utilization on ~11M decontaminated Code + General + Math tokens.

Architecture (DenseEagle3Drafter, ~98.0M trainable params -> ~98 MB in INT8):
  - 3-layer fusion: fc_fusion(cat[h_layer14, h_layer35, h_final]) -> H=2688 (EAGLE-3 style)
  - Token+state combiner: enorm + hnorm + eh_proj (5376 -> 2688, 14.45M)
  - 1-layer MLA attention (32 heads, q_lora=512, kv_lora=256, rope=64, 18.50M)
  - 1-layer dense SwiGLU MLP (2688 -> 5376 -> 2688, 43.35M)
  - Reuses frozen EKA embed_tokens & lm_head (validated w/ K=4096 centroid shortlist)

Max-util optimizations:
  1. Prefix-matched batched vLLM extraction (enforce_eager=True, zero batch=1 fallback, ~30-40k tok/s).
  2. Sharded on /vol/out/stage2b_shards (h_final bf16 + h_14/h_35 per-token int8 + teacher top-32).
  3. Epochs 0-2 use dynamic Freq-16k + Batch-Targets + Teacher-Top32 shortlist (~12x less lm_head FLOPs);
     Epoch 3 runs full 256k calibration so tail logits stay sharp.

Run from this folder:   modal run eka_stage2b.py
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
    subprocess.run([sys.executable, "-u", "hotpatch_vllm.py", "--skip-install"],
                   cwd=os.path.join(p, "vllm_patch"), check=True)


image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .apt_install("git")
         .pip_install("huggingface_hub[hf_transfer]", "numpy", "safetensors", "ninja", "pyarrow", "datasets")
         .pip_install("vllm @ " + VLLM_WHEEL, extra_index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("torchcodec==0.17.0+cu126", index_url="https://download.pytorch.org/whl/cu126",
                      extra_options="--no-deps --force-reinstall")
         .run_function(_bake)
         .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/vol/hf", "EKA_PRINT_ARCH": "0",
               "VLLM_USE_FLASHINFER_SAMPLER": "0", "CUDA_HOME": "/usr/local/cuda",
               "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "TOKENIZERS_PARALLELISM": "false"}))
app = modal.App("eka1-stage2b")

CHILD = r'''
import gc
import glob
import json
import math
import os
import random
import sys
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
sys.path.insert(0, "/vol")

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from datasets import load_dataset
from safetensors import safe_open
from transformers import AutoTokenizer

t00 = time.time()


def log(m):
    print("[%5.1fm] %s" % ((time.time() - t00) / 60.0, m), flush=True)


SHARD_DIR = "/vol/out/stage2b_shards"
SEQS_PT = "/vol/out/stage2b_seqs.pt"
META_JSON = os.path.join(SHARD_DIR, "meta.json")
os.makedirs(SHARD_DIR, exist_ok=True)
dev, bf = "cuda", torch.bfloat16

sb_refs = json.load(open("/vol/out/eka_sb_refs16.json"))


def q_int8_tok(t):
    """Per-token symmetric int8 + fp16 scale -> (int8 [..., D], fp16 [...])."""
    tf = t.float()
    s = (tf.abs().amax(dim=-1) / 127.0).clamp_min(1e-12)
    q = torch.round(tf / s.unsqueeze(-1)).clamp_(-127, 127).to(torch.int8)
    return q, s.to(torch.float16)


def dq_int8_tok(q, s):
    return q.to(bf) * s.to(bf).unsqueeze(-1)


# ------------------------------------------------------------------ 1. Build / load sequences & on-policy gens
if not os.path.exists(SEQS_PT):
    log("Building large decontaminated Code + General + Math dataset (~11M tokens)...")
    tok = AutoTokenizer.from_pretrained("/vol/repo", trust_remote_code=True)
    sb_rows = pq.read_table("/vol/inputs/speedbench/throughput_1k.parquet").to_pylist()
    banned_shingles = set()
    for r in sb_refs["ref"]:
        w = tok.decode(r["prompt"][:128], skip_special_tokens=True).lower().split()
        for i in range(max(0, len(w) - 9)):
            banned_shingles.add(" ".join(w[i:i + 10]))
    for r in sb_rows[:64]:
        txt = str(r["turns"][0]).lower().split()
        for i in range(max(0, len(txt) - 9)):
            banned_shingles.add(" ".join(txt[i:i + 10]))

    def is_clean(text):
        w = text.lower().split()
        if len(w) < 8:
            return False
        for i in range(0, max(1, len(w) - 9), 5):
            if " ".join(w[i:i + 10]) in banned_shingles:
                return False
        return True

    def fmt_prompt(user_text):
        s = tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True)
        return tok(s, add_special_tokens=False)["input_ids"]

    def fmt_pair(user_text, asst_text):
        s = tok.apply_chat_template(
            [{"role": "user", "content": user_text}, {"role": "assistant", "content": asst_text}],
            tokenize=False, add_generation_prompt=False,
        )
        return tok(s, add_special_tokens=False)["input_ids"]

    rng = random.Random(42)
    cats = {"code": [], "general": [], "math": []}
    ds_c = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K", split="train[:22000]")
    for row in ds_c:
        q = str(row.get("instruction", "")).strip()
        a = str(row.get("response", "")).strip()
        if is_clean(q) and len(a) > 20:
            cats["code"].append((q, a))
    ds_g = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:22000]")
    for row in ds_g:
        msgs = row.get("messages", [])
        if len(msgs) >= 2 and msgs[0].get("role") == "user":
            q, a = str(msgs[0].get("content", "")).strip(), str(msgs[1].get("content", "")).strip()
            if is_clean(q) and len(a) > 20:
                cats["general"].append((q, a))
    for row in load_dataset("openai/gsm8k", "main", split="train"):
        q, a = str(row["question"]).strip(), str(row["answer"]).strip()
        if is_clean(q):
            cats["math"].append((q, a))
    for row in load_dataset("AI-MO/NuminaMath-CoT", split="train[:18000]"):
        q, a = str(row["problem"]).strip(), str(row["solution"]).strip()
        if is_clean(q) and len(a) > 20:
            cats["math"].append((q, a))
    for k in cats:
        rng.shuffle(cats[k])
        log("Loaded %s: %d items" % (k, len(cats[k])))

    N_VAL, N_GEN, N_CORP, MAX_LEN = 40, 1800, 4800, 1024
    val_prompts, gen_prompts, corp_seqs = [], [], []
    for cname in ("code", "general", "math"):
        items = cats[cname]
        for q, _ in items[:N_VAL]:
            val_prompts.append((cname, fmt_prompt(q)[:512]))
        for q, _ in items[N_VAL:N_VAL + N_GEN]:
            p = fmt_prompt(q)[:512]
            if len(p) >= 16:
                gen_prompts.append((cname, p))
        for q, a in items[N_VAL + N_GEN:N_VAL + N_GEN + N_CORP]:
            ids = fmt_pair(q, a)[:MAX_LEN]
            if len(ids) >= 64:
                corp_seqs.append(ids)
    log("Tokenized: val=%d, gen_prompts=%d, corp_seqs=%d" % (len(val_prompts), len(gen_prompts), len(corp_seqs)))

    from vllm import LLM, SamplingParams
    llm = LLM(model="/vol/repo", trust_remote_code=True, dtype="bfloat16", max_model_len=1536,
              gpu_memory_utilization=0.90, max_num_seqs=256, max_num_batched_tokens=32768, seed=0)
    _ = llm.generate([{"prompt_token_ids": gen_prompts[0][1]}],
                     SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
    t_gen = time.time()
    outs_gen = llm.generate([{"prompt_token_ids": p} for _, p in gen_prompts],
                            SamplingParams(temperature=0.0, max_tokens=512, ignore_eos=False), use_tqdm=False)
    on_policy_seqs, ntok_gen = [], 0
    for (_, p), o in zip(gen_prompts, outs_gen):
        g = list(o.outputs[0].token_ids)
        ntok_gen += len(g)
        if len(g) >= 24:
            on_policy_seqs.append((p + g)[:MAX_LEN])
    dt_gen = time.time() - t_gen
    log("On-policy gen: %d tok in %.1fs (%.0f tok/s aggregate)" % (ntok_gen, dt_gen, ntok_gen / max(dt_gen, 1e-6)))

    outs_val = llm.generate([{"prompt_token_ids": p} for _, p in val_prompts],
                            SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=False), use_tqdm=False)
    val_records = [(c, p, list(o.outputs[0].token_ids)) for (c, p), o in zip(val_prompts, outs_val) if len(o.outputs[0].token_ids) >= 32]
    all_seqs = on_policy_seqs + corp_seqs
    random.Random(123).shuffle(all_seqs)
    torch.save(dict(all_seqs=all_seqs, val_records=val_records), SEQS_PT)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    log("Saved %s (%d train seqs, %d val seqs)" % (SEQS_PT, len(all_seqs), len(val_records)))
else:
    log("Reusing %s" % SEQS_PT)

# ------------------------------------------------------------------ 2. Extract 3-layer EAGLE-3 hidden states + top-32 teacher
if not os.path.exists(META_JSON):
    seq_blob = torch.load(SEQS_PT, map_location="cpu", weights_only=False)
    all_seqs = seq_blob["all_seqs"]
    val_records = seq_blob["val_records"]

    # Load standalone lm_w for teacher top-32 precomputation right inside extraction shards
    idx_map = {}
    for sh in sorted(glob.glob("/vol/repo/*.safetensors")):
        with safe_open(sh, "pt", device="cpu") as f:
            for k in f.keys():
                idx_map[k] = sh
    opened_tmp = {}
    def get_tmp(name):
        if idx_map[name] not in opened_tmp:
            opened_tmp[idx_map[name]] = safe_open(idx_map[name], "pt", device="cpu")
        return opened_tmp[idx_map[name]].get_tensor(name)
    lm_w_cpu = get_tmp("output_layer.weight")
    del opened_tmp

    from vllm import LLM, SamplingParams
    log("Starting vLLM (enforce_eager=True) for 3-layer EAGLE-3 extraction (~35k tok/s)...")
    llm = LLM(model="/vol/repo", trust_remote_code=True, dtype="bfloat16", max_model_len=2112,
              gpu_memory_utilization=0.75, max_num_seqs=64, max_num_batched_tokens=32768,
              enable_prefix_caching=False, enforce_eager=True, seed=0)

    CAP = {"on": False, "min_len": 1024, "ids": [], "h14": [], "h35": [], "hf": []}

    def _install_hooks(m):
        orig_fwd = m.forward

        def hook14(mod, args, kwargs, out):
            if CAP["on"]:
                t = out[0] if isinstance(out, tuple) else out
                if t.shape[0] >= CAP["min_len"]:
                    CAP["h14"].append(t.detach())

        def hook35(mod, args, kwargs, out):
            if CAP["on"]:
                t = out[0] if isinstance(out, tuple) else out
                if t.shape[0] >= CAP["min_len"]:
                    CAP["h35"].append(t.detach())

        def wrapped_fwd(input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
            out = orig_fwd(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
            if CAP["on"] and input_ids is not None and input_ids.shape[0] >= CAP["min_len"]:
                hs = out[0] if isinstance(out, tuple) else out
                CAP["ids"].append(input_ids.detach())
                CAP["hf"].append(hs.detach())
            return out

        m.model.layers[14].norm.register_forward_hook(hook14, with_kwargs=True)
        m.model.layers[35].norm.register_forward_hook(hook35, with_kwargs=True)
        m.forward = wrapped_fwd
        return True

    assert llm.apply_model(_install_hooks)[0]

    # Pre-load lm_w onto GPU cleanly if VRAM permits (~1.4 GB fits alongside 82% vLLM!)
    lm_w_ext = lm_w_cpu.to(dev, bf)
    sp1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

    def extract_3layer(seq_list, bucket_len=1024, max_batch=16):
        """
        Pad to uniform bucket_len (1024 or 2048) within each batch and match rows by [0:32] prefix
        so vLLM scheduler reordering never causes batch=1 fallback!
        """
        out_ids, out_qhf, out_shf, out_q14, out_s14, out_q35, out_s35, out_len = [], [], [], [], [], [], [], []
        out_tidx, out_tprob = [], []
        for b0 in range(0, len(seq_list), max_batch):
            sub = seq_list[b0:b0 + max_batch]
            Lmax = bucket_len
            padded = []
            lens = []
            for s in sub:
                L = min(len(s), Lmax)
                lens.append(L)
                padded.append(s[:L] + [0] * (Lmax - L))
            CAP["ids"].clear(); CAP["h14"].clear(); CAP["h35"].clear(); CAP["hf"].clear()
            CAP["min_len"] = Lmax
            CAP["on"] = True
            _ = llm.generate([{"prompt_token_ids": p} for p in padded], sp1, use_tqdm=False)
            CAP["on"] = False
            N = len(padded)
            tot = N * Lmax
            ci = torch.cat(CAP["ids"], dim=0)[:tot].view(N, Lmax).cpu()
            chf = torch.cat(CAP["hf"], dim=0)[:tot].view(N, Lmax, -1)
            ch14 = torch.cat(CAP["h14"], dim=0)[:tot].view(N, Lmax, -1)
            ch35 = torch.cat(CAP["h35"], dim=0)[:tot].view(N, Lmax, -1)

            row_map = {}
            for r_idx in range(N):
                fp = tuple(ci[r_idx, :32].tolist())
                row_map.setdefault(fp, []).append(r_idx)
            perm = []
            used = set()
            matched = True
            for j in range(N):
                fp = tuple(padded[j][:32])
                cands = [r for r in row_map.get(fp, []) if r not in used and ci[r, :lens[j]].tolist() == padded[j][:lens[j]]]
                if not cands:
                    matched = False
                    break
                perm.append(cands[0])
                used.add(cands[0])
            if not matched:
                if N > 1:
                    h1 = extract_3layer(sub[:N // 2], bucket_len, max(1, max_batch // 2))
                    h2 = extract_3layer(sub[N // 2:], bucket_len, max(1, max_batch // 2))
                    for dst, a, b in zip((out_ids, out_qhf, out_shf, out_q14, out_s14, out_q35, out_s35, out_len, out_tidx, out_tprob), h1, h2):
                        dst.extend([a, b])
                    continue
                raise RuntimeError("Single-seq mismatch!")

            perm_t = torch.tensor(perm, device=chf.device)
            chf = chf[perm_t]
            ch14 = ch14[perm_t]
            ch35 = ch35[perm_t]
            with torch.no_grad():
                chf_flat = chf.reshape(-1, chf.shape[-1])
                ti_list, tp_list = [], []
                for c0 in range(0, chf_flat.shape[0], 1024):
                    lg = (chf_flat[c0:c0 + 1024] @ lm_w_ext.T).float()
                    tv, ti_c = lg.topk(32, dim=-1)
                    ti_list.append(ti_c.to(torch.int32).cpu())
                    tp_list.append(torch.softmax(tv, dim=-1).to(bf).cpu())
                qhf, shf = q_int8_tok(chf)
                q14, s14 = q_int8_tok(ch14)
                q35, s35 = q_int8_tok(ch35)
            out_ids.append(torch.tensor(padded, dtype=torch.int32))
            out_qhf.append(qhf.cpu()); out_shf.append(shf.cpu())
            out_q14.append(q14.cpu()); out_s14.append(s14.cpu())
            out_q35.append(q35.cpu()); out_s35.append(s35.cpu())
            out_len.append(torch.tensor(lens, dtype=torch.int32))
            out_tidx.append(torch.cat(ti_list, 0).view(N, Lmax, 32))
            out_tprob.append(torch.cat(tp_list, 0).view(N, Lmax, 32))
        return (torch.cat(out_ids, 0), torch.cat(out_qhf, 0), torch.cat(out_shf, 0),
                torch.cat(out_q14, 0), torch.cat(out_s14, 0),
                torch.cat(out_q35, 0), torch.cat(out_s35, 0),
                torch.cat(out_len, 0), torch.cat(out_tidx, 0), torch.cat(out_tprob, 0))

    # Sanity check on SPEED-Bench refs (full 2048 len)
    sb_seqs = [(r["prompt"] + r["gen"])[:2048] for r in sb_refs["ref"]]
    sb_res = extract_3layer(sb_seqs, bucket_len=2048, max_batch=8)
    ok_cnt, tot_cnt = 0, 0
    for j, r in enumerate(sb_refs["ref"]):
        P = len(r["prompt"])
        L = int(sb_res[7][j].item())
        pred = sb_res[8][j, P - 1:L - 1, 0]
        tgt = sb_res[0][j, P:L]
        ok_cnt += int((pred == tgt).sum())
        tot_cnt += tgt.numel()
    t_acc = ok_cnt / max(tot_cnt, 1)
    log("Sanity 3-layer extraction SPEED-Bench parity = %.4f (%d/%d)" % (t_acc, ok_cnt, tot_cnt))
    assert t_acc > 0.95

    val_seqs = [(p + g)[:1024] for _, p, g in val_records]
    val_res = extract_3layer(val_seqs, bucket_len=1024, max_batch=16)
    torch.save(dict(sb_res=sb_res, val_res=val_res, val_records=val_records, teacher_acc=t_acc),
               os.path.join(SHARD_DIR, "eval_bundle.pt"))

    # Extract training shards (~3,000 seqs per shard -> compact ~105 GB total)
    SHARD_SZ = 3000
    n_shards = (len(all_seqs) + SHARD_SZ - 1) // SHARD_SZ
    tot_tok = 0
    shard_files = []
    t_ex = time.time()
    freq = torch.zeros(256000, dtype=torch.int64)
    for si in range(n_shards):
        chunk = all_seqs[si * SHARD_SZ:(si + 1) * SHARD_SZ]
        res = extract_3layer(chunk, bucket_len=1024, max_batch=24)
        nt = int(res[7].sum().item())
        tot_tok += nt
        for j in range(len(chunk)):
            L = int(res[7][j].item())
            ids_j = res[0][j, :L].long()
            freq.index_add_(0, ids_j, torch.ones_like(ids_j))
        sf = "shard_%d.pt" % si
        torch.save(dict(ids=res[0], qhf=res[1], shf=res[2], q14=res[3], s14=res[4],
                        q35=res[5], s35=res[6], lens=res[7], tidx=res[8], tprob=res[9]),
                   os.path.join(SHARD_DIR, sf))
        shard_files.append(sf)
        log("Saved %s (%d seqs, %d tok, %.1f s elapsed)" % (sf, len(chunk), nt, time.time() - t_ex))

    top16k = freq.topk(16384).indices.to(torch.int32)
    torch.save(top16k, os.path.join(SHARD_DIR, "top16k.pt"))
    json.dump(dict(shards=shard_files, n_seqs=len(all_seqs), tot_tokens=tot_tok, teacher_acc=t_acc),
              open(META_JSON, "w"), indent=1)
    del llm, lm_w_ext
    gc.collect()
    torch.cuda.empty_cache()
    log("All %d shards extracted (%d total tokens in %.1fs = %.0f tok/s)!" % (
        n_shards, tot_tok, time.time() - t_ex, tot_tok / max(time.time() - t_ex, 1e-6)))
else:
    log("Reusing extracted 3-layer shards from %s" % SHARD_DIR)

meta = json.load(open(META_JSON))
top16k = torch.load(os.path.join(SHARD_DIR, "top16k.pt"), map_location="cpu").to(dev, torch.long)

# ------------------------------------------------------------------ 3. Build DenseEagle3Drafter (~98M params)
idx_map = {}
for sh in sorted(glob.glob("/vol/repo/*.safetensors")):
    with safe_open(sh, "pt", device="cpu") as f:
        for k in f.keys():
            idx_map[k] = sh
opened = {}
def get_w(name):
    if idx_map[name] not in opened:
        opened[idx_map[name]] = safe_open(idx_map[name], "pt", device="cpu")
    return opened[idx_map[name]].get_tensor(name)

emb_w = get_w("model.embedding.word_embeddings.weight").to(dev, bf)
lm_w = get_w("output_layer.weight").to(dev, bf)

from repo import modeling_eka as meka
from repo.configuration_eka import EkaV1Config

cfg = EkaV1Config.from_json_file("/vol/repo/config.json")
cfg._attn_implementation = "eager"


class DenseSwiGLU(nn.Module):
    def __init__(self, hid, ff):
        super().__init__()
        self.gate_proj = nn.Linear(hid, ff, bias=False)
        self.up_proj = nn.Linear(hid, ff, bias=False)
        self.down_proj = nn.Linear(ff, hid, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DenseEagle3Drafter(nn.Module):
    def __init__(self, cfg, ff_dense=5376):
        super().__init__()
        H = cfg.hidden_size
        self.fc_fusion = nn.Linear(3 * H, H, bias=False)
        self.enorm = meka.RMSNorm(H, eps=cfg.rms_norm_eps)
        self.hnorm = meka.RMSNorm(H, eps=cfg.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * H, H, bias=False)
        self.input_layernorm = meka.RMSNorm(H, eps=cfg.rms_norm_eps)
        self.self_attn = meka.MLASelfAttention(cfg, layer_idx=0)
        self.pre_mlp_layernorm = meka.RMSNorm(H, eps=cfg.rms_norm_eps)
        self.mlp = DenseSwiGLU(H, ff_dense)
        self.final_layernorm = meka.RMSNorm(H, eps=cfg.rms_norm_eps)

    def warm_start(self):
        H = cfg.hidden_size
        with torch.no_grad():
            self.fc_fusion.weight.zero_()
            self.fc_fusion.weight[:, 2 * H:].copy_(torch.eye(H, dtype=bf, device=dev))
        s2a_pt = "/vol/out/eka_stage2a_drafter.pt"
        if os.path.exists(s2a_pt):
            sd = torch.load(s2a_pt, map_location="cpu", weights_only=True)
            missing, unexpected = self.load_state_dict(sd, strict=False)
            log("Warm-started from Stage 2A drafter! (missing=%s)" % missing)
        else:
            pref = "mtp.layers.0."
            with torch.no_grad():
                self.enorm.weight.copy_(get_w(pref + "enorm.weight"))
                self.hnorm.weight.copy_(get_w(pref + "hnorm.weight"))
                self.eh_proj.weight.copy_(get_w(pref + "eh_proj.weight"))
                self.final_layernorm.weight.copy_(get_w(pref + "final_layernorm.weight"))
                tl = pref + "transformer_layer."
                self.input_layernorm.weight.copy_(get_w(tl + "input_layernorm.weight"))
                self.pre_mlp_layernorm.weight.copy_(get_w(tl + "pre_mlp_layernorm.weight"))
                for n, p in self.self_attn.named_parameters():
                    p.copy_(get_w(tl + "self_attention." + n))

    def _mla_qkv(self, x, pos_ids):
        attn = self.self_attn
        bsz, q_len, _ = x.shape
        q = attn.linear_q_up_proj(attn.q_layernorm(attn.linear_q_down_proj(x)))
        q = q.view(bsz, q_len, attn.num_heads, attn.q_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [attn.qk_nope_head_dim, attn.qk_rope_head_dim], dim=-1)
        ckv = attn.linear_kv_down_proj(x)
        ckv, k_pe = torch.split(ckv, [attn.kv_lora_rank, attn.qk_rope_head_dim], dim=-1)
        k_pe = k_pe.view(bsz, q_len, 1, attn.qk_rope_head_dim).transpose(1, 2)
        kv = attn.linear_kv_up_proj(attn.kv_layernorm(ckv)).view(
            bsz, q_len, attn.num_heads, attn.qk_nope_head_dim + attn.v_head_dim).transpose(1, 2)
        k_nope, v = torch.split(kv, [attn.qk_nope_head_dim, attn.v_head_dim], dim=-1)
        max_pos = int(pos_ids.max().item()) + 1
        cos, sin = attn.rotary_pos_emb(v, seq_len=max_pos)
        q_pe, k_pe = meka.apply_rotary_pos_emb(
            q_pe, k_pe, cos, sin, pos_ids,
            rotary_interleaved=getattr(attn.config, "rotary_interleaved", False),
            multi_latent_attention=True,
        )
        qs = torch.cat([q_nope, q_pe], dim=-1)
        ks = torch.cat([k_nope, k_pe.expand(-1, attn.num_heads, -1, -1)], dim=-1)
        return qs, ks, v

    def forward_unrolled(self, h14, h35, hfin, tok_ids_shifted, triu_mask, K=3):
        B, L, D = hfin.shape
        pos_base = torch.arange(L, device=hfin.device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        scale = float(self.self_attn.softmax_scale)
        cur_h = self.fc_fusion(torch.cat([h14, h35, hfin], dim=-1))
        outs = []
        k_past, v_past = None, None
        k_self_list, v_self_list = [], []
        for d in range(K):
            tok_emb = F.embedding(tok_ids_shifted[:, :, d], emb_w)
            x = self.eh_proj(torch.cat([self.enorm(tok_emb), self.hnorm(cur_h)], dim=-1))
            res = x
            xn = self.input_layernorm(x)
            qd, kd, vd = self._mla_qkv(xn, pos_base + d)
            if d == 0:
                k_past, v_past = kd, vd
                ao = F.scaled_dot_product_attention(qd, kd, vd, is_causal=True, scale=scale)
            else:
                k_self_list.append(kd)
                v_self_list.append(vd)
                scores_p = torch.matmul(qd, k_past.transpose(-2, -1)) * scale
                scores_p = scores_p.masked_fill(triu_mask[None, None, :, :], float("-inf"))
                self_scores = [(qd * ks).sum(-1, keepdim=True) * scale for ks in k_self_list]
                probs = torch.softmax(torch.cat([scores_p] + self_scores, dim=-1).float(), dim=-1).to(qd.dtype)
                ao = torch.matmul(probs[..., :L], v_past)
                for m_idx, vm in enumerate(v_self_list):
                    ao = ao + probs[..., L + m_idx:L + m_idx + 1] * vm
            ao = ao.transpose(1, 2).contiguous().view(B, L, -1)
            x = res + self.self_attn.linear_proj(ao)
            x = x + self.mlp(self.pre_mlp_layernorm(x))
            cur_h = self.final_layernorm(x)
            outs.append(cur_h)
        return outs


drafter = DenseEagle3Drafter(cfg, ff_dense=5376).to(dev, bf)
drafter.warm_start()
n_params = sum(p.numel() for p in drafter.parameters())
log("DenseEagle3Drafter ready | params = %.2f M | GPU alloc %.2f GB" % (
    n_params / 1e6, torch.cuda.memory_allocated() / 1e9))

# ------------------------------------------------------------------ 4. Max-Util Sharded Training (3 shortlist ep + 1 full ep)
K_STEPS = 3
T_PACK = 1024
L_EFF = T_PACK - (K_STEPS + 1)
triu_mask = torch.triu(torch.ones((L_EFF, L_EFF), device=dev, dtype=torch.bool), diagonal=1)
EPOCHS = 4
BS_SHORT = 16
BS_FULL = 8

# Total steps estimate
steps_ep_short = (meta["n_seqs"] // BS_SHORT)
steps_ep_full = (meta["n_seqs"] // BS_FULL)
tot_steps = 3 * steps_ep_short + steps_ep_full

opt = torch.optim.AdamW(drafter.parameters(), lr=2.5e-4, weight_decay=0.01, betas=(0.9, 0.95))
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot_steps, eta_min=1.5e-5)
step_weights = (1.0, 0.85, 0.70)

# Pre-build lookup tensor for fast candidate mapping on GPU
cand_lut = torch.empty(256000, dtype=torch.int32, device=dev)


def shortlist_loss(h_pred, tgt_ids, tidx, tprob, mask):
    """Dynamic union vocab: top16k + batch targets + batch teacher top-32 (~18-22k rows, ~12x faster)."""
    hf = h_pred[mask]
    tf = tgt_ids[mask]
    if hf.numel() == 0:
        return h_pred.sum() * 0.0, 0.0
    tif = tidx[mask].long()
    tpf = tprob[mask].float()
    cand = torch.unique(torch.cat([top16k, tf, tif.reshape(-1)]))
    cand_lut.fill_(-1)
    cand_lut[cand] = torch.arange(cand.numel(), dtype=torch.int32, device=dev)
    tf_loc = cand_lut[tf].long()
    tif_loc = cand_lut[tif].long()
    w_sub = lm_w[cand]
    logits = (hf @ w_sub.T).float()
    logp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    ce = -logp.gather(-1, tf_loc[:, None]).squeeze(-1).mean()
    kl = -(tpf * logp.gather(-1, tif_loc)).sum(-1).mean()
    acc = float((logits.argmax(-1) == tf_loc).float().mean())
    return 0.20 * ce + 1.00 * kl, acc


def _chunk_ce_kl(hf_c, tf_c, tif_c, tpf_c):
    logits = (hf_c @ lm_w.T).float()
    logp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    ce = -logp.gather(-1, tf_c[:, None]).squeeze(-1).mean()
    kl = -(tpf_c * logp.gather(-1, tif_c)).sum(-1).mean()
    return 0.20 * ce + 1.00 * kl, logits.argmax(-1)


def full_loss(h_pred, tgt_ids, tidx, tprob, mask, chunk_tok=2048):
    hf = h_pred[mask]
    tf = tgt_ids[mask]
    if hf.numel() == 0:
        return h_pred.sum() * 0.0, 0.0
    tif = tidx[mask].long()
    tpf = tprob[mask].float()
    N = hf.shape[0]
    tot_l, hits = 0.0, 0
    for c0 in range(0, N, chunk_tok):
        c1 = min(c0 + chunk_tok, N)
        w = (c1 - c0) / N
        lc, ac = torch.utils.checkpoint.checkpoint(
            _chunk_ce_kl, hf[c0:c1], tf[c0:c1], tif[c0:c1], tpf[c0:c1], use_reentrant=False
        )
        tot_l = tot_l + w * lc
        hits += int((ac == tf[c0:c1]).sum())
    return tot_l, hits / max(N, 1)


t_tr = time.time()
drafter.train()
g_step = 0
rng_shuf = random.Random(0)
for ep in range(EPOCHS):
    full_mode = (ep == EPOCHS - 1)
    bs = BS_FULL if full_mode else BS_SHORT
    shards = list(meta["shards"])
    rng_shuf.shuffle(shards)
    ep_loss, ep_acc, n_log = 0.0, [0.0] * K_STEPS, 0
    t_ep = time.time()
    for sf in shards:
        sh = torch.load(os.path.join(SHARD_DIR, sf), map_location="cpu", weights_only=False)
        N_s = sh["ids"].shape[0]
        perm = torch.randperm(N_s)
        for b0 in range(0, (N_s // bs) * bs, bs):
            idx = perm[b0:b0 + bs]
            ids_b = sh["ids"][idx].to(dev, torch.long, non_blocking=True)
            qhf_b = sh["qhf"][idx].to(dev, non_blocking=True)
            shf_b = sh["shf"][idx].to(dev, non_blocking=True)
            q14_b = sh["q14"][idx].to(dev, non_blocking=True)
            s14_b = sh["s14"][idx].to(dev, non_blocking=True)
            q35_b = sh["q35"][idx].to(dev, non_blocking=True)
            s35_b = sh["s35"][idx].to(dev, non_blocking=True)
            len_b = sh["lens"][idx].to(dev, torch.long, non_blocking=True)
            tidx_b = sh["tidx"][idx].to(dev, non_blocking=True)
            tprob_b = sh["tprob"][idx].to(dev, non_blocking=True)

            h14_in = dq_int8_tok(q14_b[:, :L_EFF], s14_b[:, :L_EFF])
            h35_in = dq_int8_tok(q35_b[:, :L_EFF], s35_b[:, :L_EFF])
            hfin_in = dq_int8_tok(qhf_b[:, :L_EFF], shf_b[:, :L_EFF])
            tok_shift = torch.stack([ids_b[:, 1 + d:1 + d + L_EFF] for d in range(K_STEPS)], dim=-1)

            opt.zero_grad(set_to_none=True)
            outs = drafter.forward_unrolled(h14_in, h35_in, hfin_in, tok_shift, triu_mask, K=K_STEPS)
            pos_ar = torch.arange(L_EFF, device=dev)[None, :]
            loss_tot, accs = 0.0, []
            for d in range(K_STEPS):
                valid = (pos_ar + 2 + d) < len_b[:, None]
                tgt_d = ids_b[:, 2 + d:2 + d + L_EFF]
                tidx_d = tidx_b[:, 1 + d:1 + d + L_EFF]
                tprob_d = tprob_b[:, 1 + d:1 + d + L_EFF]
                if full_mode:
                    ld, ad = full_loss(outs[d], tgt_d, tidx_d, tprob_d, valid)
                else:
                    ld, ad = shortlist_loss(outs[d], tgt_d, tidx_d, tprob_d, valid)
                loss_tot = loss_tot + step_weights[d] * ld
                accs.append(ad)
            loss_tot.backward()
            torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
            opt.step()
            sched.step()

            ep_loss += float(loss_tot.detach())
            for d in range(K_STEPS):
                ep_acc[d] += accs[d]
            n_log += 1
            g_step += 1
            if g_step % 100 == 0 or g_step == 1:
                log("ep %d (%s) step %4d | loss %.3f | acc d1=%.3f d2=%.3f d3=%.3f | mem %.1f GB" % (
                    ep, "full256k" if full_mode else "short20k", g_step, float(loss_tot.detach()),
                    accs[0], accs[1], accs[2], torch.cuda.max_memory_allocated() / 1e9))
        del sh
    torch.save({k: v.cpu() for k, v in drafter.state_dict().items()}, "/vol/out/eka_stage2b_drafter.pt")
    log("Epoch %d done in %.1fs | avg loss %.3f | avg acc d1=%.3f d2=%.3f d3=%.3f" % (
        ep, time.time() - t_ep, ep_loss / max(n_log, 1),
        ep_acc[0] / max(n_log, 1), ep_acc[1] / max(n_log, 1), ep_acc[2] / max(n_log, 1)))

# ------------------------------------------------------------------ 5. Build K=4096 Centroid Table + Full NB=1..4 Eval
log("Building K=4096 k-means centroids for lm_head shortlist test...")
Wf = lm_w.float()
V = Wf.shape[0]
K_CEN = 4096
g_k = torch.Generator(device=dev).manual_seed(0)
C_cen = Wf[torch.randperm(V, generator=g_k, device=dev)[:K_CEN]].clone()
for _ in range(12):
    a_cen = torch.cat([(Wf[i:i + 32768] @ C_cen.T - 0.5 * (C_cen * C_cen).sum(-1)).argmax(-1)
                       for i in range(0, V, 32768)])
    cnt = torch.bincount(a_cen, minlength=K_CEN).float()
    S_cen = torch.zeros_like(C_cen).index_add_(0, a_cen, Wf)
    ok = cnt > 0
    C_cen[ok] = S_cen[ok] / cnt[ok, None]
a_cen = torch.cat([(Wf[i:i + 32768] @ C_cen.T - 0.5 * (C_cen * C_cen).sum(-1)).argmax(-1)
                   for i in range(0, V, 32768)])
cen_size = torch.bincount(a_cen, minlength=K_CEN).float()
C_cen_bf = C_cen.to(bf)
del Wf

drafter.eval()
eval_bundle = torch.load(os.path.join(SHARD_DIR, "eval_bundle.pt"), map_location="cpu", weights_only=False)


def shortlist_logits_bf(h_vec, bud=0.05):
    """h_vec: [N, D] -> returns logits masked to top `bud` fraction of centroid rows."""
    s = h_vec @ C_cen_bf.T
    order = s.argsort(-1, descending=True)
    cum = cen_size[order].cumsum(-1)
    keep_n = (cum < bud * V).sum(-1) + 1
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(K_CEN, device=dev).expand(len(h_vec), -1))
    kept = rank < keep_n[:, None]
    L = (h_vec @ lm_w.T).float().masked_fill(~kept.gather(1, a_cen[None].expand(len(h_vec), -1)), float("-inf"))
    return L


@torch.no_grad()
def eval_bundle_split(name, bundle, cats_list, prompt_lens, taus_123, cen_bud=None):
    """
    taus_123: list of (tau1, tau23) pairs.
      tau1 gates whether d=1 is drafted (if prob1 < tau1 -> wait: we always draft d=1 with 1 draft?
      Actually if tau1 > 0 and prob_last_trunk_or_d1? Note: trunk ALREADY computed full softmax prob at bonus!
      Better: tau_d23 gates depth 2 & depth 3 (NB=2 vs NB=3 vs NB=4)!
      Plus we test tau1 gating NB=1 (`0` drafts when trunk confidence or draft1 prob < tau1 -> NB=1 verify 3.43ms!).
    """
    ids_all, qhf_all, shf_all, q14_all, s14_all, q35_all, s35_all, lens_all = bundle[:8]
    depth_hits = {d: [] for d in range(K_STEPS)}
    cat_set = sorted(set(cats_list))
    sim_res = {t: {c: [0, 0, 0.0] for c in cat_set + ["ALL"]} for t in taus_123}
    # NB verify latencies (measured on H100) + compact 98M drafter + ~50us centroid / ~250us full head
    head_ms = 0.04 if cen_bud else 0.25
    NB_MS = {0: 3.428, 1: 4.440 + 0.08 + head_ms, 2: 5.85 + 0.14 + 2 * head_ms, 3: 7.448 + 0.20 + 3 * head_ms}

    for j in range(len(cats_list)):
        L = int(lens_all[j].item())
        P = prompt_lens[j]
        if L < P + 16:
            continue
        seq_ids = ids_all[j, :L].to(dev, torch.long)
        hf_s = dq_int8_tok(qhf_all[j, :L].to(dev), shf_all[j, :L].to(dev))
        h14_s = dq_int8_tok(q14_all[j, :L].to(dev), s14_all[j, :L].to(dev))
        h35_s = dq_int8_tok(q35_all[j, :L].to(dev), s35_all[j, :L].to(dev))
        Le = L - (K_STEPS + 1)
        if Le <= P:
            continue
        triu_e = torch.triu(torch.ones((Le, Le), device=dev, dtype=torch.bool), diagonal=1)
        if cen_bud is None:
            tok_sh = torch.stack([seq_ids[1 + d:1 + d + Le] for d in range(K_STEPS)], dim=-1).unsqueeze(0)
            outs_tf = drafter.forward_unrolled(h14_s[:Le].unsqueeze(0), h35_s[:Le].unsqueeze(0),
                                               hf_s[:Le].unsqueeze(0), tok_sh, triu_e, K=K_STEPS)
            for d in range(K_STEPS):
                pr = (outs_tf[d][0, P - 1:] @ lm_w.T).argmax(-1)
                tg = seq_ids[P - 1 + 2 + d:Le + 2 + d]
                depth_hits[d].append((pr == tg).float())

        # Precompute step-1 KV & predictions across 0..Le-1
        h0_in = drafter.fc_fusion(torch.cat([h14_s[:Le], h35_s[:Le], hf_s[:Le]], dim=-1))
        x1_in = drafter.eh_proj(torch.cat([
            drafter.enorm(F.embedding(seq_ids[1:1 + Le], emb_w)),
            drafter.hnorm(h0_in),
        ], dim=-1)).unsqueeze(0)
        pos1 = torch.arange(Le, device=dev).unsqueeze(0)
        q1, k1_all, v1_all = drafter._mla_qkv(drafter.input_layernorm(x1_in), pos1)
        scale = float(drafter.self_attn.softmax_scale)
        ao1 = F.scaled_dot_product_attention(q1, k1_all, v1_all, is_causal=True, scale=scale)
        ao1 = ao1.transpose(1, 2).contiguous().view(1, Le, -1)
        m1_base = x1_in + drafter.self_attn.linear_proj(ao1)
        m1_all = drafter.final_layernorm(m1_base + drafter.mlp(drafter.pre_mlp_layernorm(m1_base)))[0]
        lg1 = shortlist_logits_bf(m1_all, cen_bud) if cen_bud else (m1_all @ lm_w.T).float()
        pr1 = torch.softmax(lg1, dim=-1)
        p1_val, p1_tok = pr1.max(-1)

        cat = cats_list[j]
        for tau_pair in taus_123:
            tau1, tau23 = tau_pair
            p = P - 1
            n_tok, n_pass, ms_sum = 0, 0, 0.0
            while p + 1 < Le:
                d1 = int(p1_tok[p].item())
                prob1 = float(p1_val[p].item())
                if tau1 > 0.0 and prob1 < tau1:
                    drafts = []  # NB=1 skip draft verify
                else:
                    drafts = [d1]
                    if p + 2 < Le and (tau23 == 0.0 or prob1 >= tau23):
                        cur_h = m1_all[p:p + 1].unsqueeze(0)
                        cur_t = torch.tensor([[d1]], device=dev)
                        k_list = [k1_all[:, :, :p + 1]]
                        v_list = [v1_all[:, :, :p + 1]]
                        for d in (1, 2):
                            if p + 1 + d >= Le:
                                break
                            xd = drafter.eh_proj(torch.cat([
                                drafter.enorm(F.embedding(cur_t, emb_w)),
                                drafter.hnorm(cur_h),
                            ], dim=-1))
                            qd, kd, vd = drafter._mla_qkv(drafter.input_layernorm(xd), torch.tensor([[p + d]], device=dev))
                            k_list.append(kd); v_list.append(vd)
                            sc = torch.matmul(qd, torch.cat(k_list, dim=2).transpose(-2, -1)) * scale
                            ao = torch.matmul(torch.softmax(sc.float(), dim=-1).to(qd.dtype),
                                              torch.cat(v_list, dim=2)).transpose(1, 2).contiguous().view(1, 1, -1)
                            x2 = xd + drafter.self_attn.linear_proj(ao)
                            cur_h = drafter.final_layernorm(x2 + drafter.mlp(drafter.pre_mlp_layernorm(x2)))
                            lgd = shortlist_logits_bf(cur_h[0], cen_bud)[0] if cen_bud else (cur_h[0, 0] @ lm_w.T).float()
                            pv, pt = torch.softmax(lgd, dim=-1).max(-1)
                            drafts.append(int(pt.item()))
                            cur_t = pt.view(1, 1)
                            if tau23 > 0.0 and float(pv.item()) < tau23:
                                break
                n_acc = 0
                for k_i, dk in enumerate(drafts):
                    if p + 2 + k_i < L and dk == int(seq_ids[p + 2 + k_i].item()):
                        n_acc += 1
                    else:
                        break
                emitted = 1 + n_acc
                ms_p = NB_MS[len(drafts)]
                n_tok += emitted
                n_pass += 1
                ms_sum += ms_p
                p += emitted
            sim_res[tau_pair][cat][0] += n_tok; sim_res[tau_pair][cat][1] += n_pass; sim_res[tau_pair][cat][2] += ms_sum
            sim_res[tau_pair]["ALL"][0] += n_tok; sim_res[tau_pair]["ALL"][1] += n_pass; sim_res[tau_pair]["ALL"][2] += ms_sum

    print("=" * 78)
    head_tag = ("Cen%.0f%%" % (100 * cen_bud)) if cen_bud else "Full256k"
    out = {"head": head_tag, "sim": {}}
    if cen_bud is None:
        tf_acc = {d + 1: float(torch.cat(depth_hits[d]).mean()) for d in range(K_STEPS)}
        out["teacher_forced_acc"] = tf_acc
        print("EVAL %-12s (%s) | TF hit: d1=%.3f d2=%.3f d3=%.3f" % (
            name, head_tag, tf_acc[1], tf_acc[2], tf_acc[3]), flush=True)
    else:
        print("EVAL %-12s (%s)" % (name, head_tag), flush=True)
    for tp in taus_123:
        tok_a, pas_a, ms_a = sim_res[tp]["ALL"]
        tpp = tok_a / max(pas_a, 1)
        toks = 1000.0 * tok_a / max(ms_a, 1e-6)
        by_c = {c: 1000.0 * sim_res[tp][c][0] / max(sim_res[tp][c][2], 1e-6) for c in cat_set}
        by_t = {c: sim_res[tp][c][0] / max(sim_res[tp][c][1], 1) for c in cat_set}
        out["sim"][str(tp)] = dict(tok_per_pass=tpp, proj_tok_s=toks, by_cat_tpp=by_t, by_cat_tok_s=by_c)
        print("  tau=(%.2f,%.2f) | tok/pass=%.3f | est ~%.0f tok/s | %s" % (
            tp[0], tp[1], tpp, toks, " ".join("%s=%.2f(%.0f)" % (c, by_t[c], by_c[c]) for c in cat_set)), flush=True)
    return out


TAUS = [(0.0, 0.0), (0.0, 0.45), (0.0, 0.60), (0.25, 0.55), (0.35, 0.60), (0.40, 0.70)]
sb_cats = sb_refs["ref_cats"]
sb_plens = [len(r["prompt"]) for r in sb_refs["ref"]]
val_cats = [c for c, _, _ in eval_bundle["val_records"]]
val_plens = [len(p) for _, p, _ in eval_bundle["val_records"]]

res_sb_full = eval_bundle_split("SPEED-Bench", eval_bundle["sb_res"], sb_cats, sb_plens, TAUS, cen_bud=None)
res_sb_c5 = eval_bundle_split("SPEED-Bench", eval_bundle["sb_res"], sb_cats, sb_plens, [(0.0, 0.60), (0.25, 0.55), (0.35, 0.60)], cen_bud=0.05)
res_val_full = eval_bundle_split("MultiDomain", eval_bundle["val_res"], val_cats, val_plens, TAUS, cen_bud=None)
res_val_c5 = eval_bundle_split("MultiDomain", eval_bundle["val_res"], val_cats, val_plens, [(0.0, 0.60), (0.25, 0.55), (0.35, 0.60)], cen_bud=0.05)

json.dump(dict(
    meta=meta, n_params=n_params,
    sb_full=res_sb_full, sb_cen5=res_sb_c5,
    md_full=res_val_full, md_cen5=res_val_c5,
), open("/vol/out/eka_stage2b.json", "w"), indent=1)
log("Saved /vol/out/eka_stage2b_drafter.pt and /vol/out/eka_stage2b.json")
'''


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=7200, memory=131072)
def run():
    VOL.reload()
    open("/tmp/stage2b.py", "w").write(CHILD)
    try:
        assert subprocess.run([sys.executable, "-u", "/tmp/stage2b.py"]).returncode == 0
    finally:
        VOL.commit()


@app.local_entrypoint()
def main():
    run.remote()
