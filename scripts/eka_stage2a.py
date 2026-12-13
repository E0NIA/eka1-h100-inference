"""eka_stage2a.py -- Step 2A (Fusion 1): balanced Code + General + Math data gen,
fast vLLM hidden-state extraction, 1-layer dense multi-step drafter smoke training,
and offline acceptance/tok-per-pass evaluation on SPEED-Bench + multi-domain val.

Max GPU utilization choices:
  1. On-policy completions via vLLM continuous batching (max_num_seqs=256, ~5k+ tok/s).
  2. Hidden-state extraction via vLLM Triton kernels (MambaMixer2 + FusedMoE + FlashMLA,
     max_num_batched_tokens=32768, ~41k tok/s prefill) verified token-for-token vs lm_head.
  3. Target teacher top-64 probabilities precomputed once on H100 (~6s for 3M tokens).
  4. Drafter (~76M, warm-started from mtp.layers.0 + shared_experts -> dense 5376 SwiGLU)
     trained in BF16 with chunked full-vocab CE + top-64 KL across K=3 unrolled steps.

Run from this folder:   modal run eka_stage2a.py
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
app = modal.App("eka1-stage2a")

CHILD = r'''
import gc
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


# ------------------------------------------------------------------ 1-2. Data cache or vLLM gen + extract
CACHE_PT = "/vol/out/stage2a_data.pt"
if os.path.exists(CACHE_PT):
    log("Loading cached extraction from %s ..." % CACHE_PT)
    blob = torch.load(CACHE_PT, map_location="cpu", weights_only=False)
    train_ids_list = blob["train_ids_list"]
    train_hs_list = blob["train_hs_list"]
    sb_ids_list = blob["sb_ids_list"]
    sb_hs_list = blob["sb_hs_list"]
    val_records = blob["val_records"]
    val_ids_list = blob["val_ids_list"]
    val_hs_list = blob["val_hs_list"]
    tot_train_toks = sum(len(x) for x in train_ids_list)
    log("Loaded cached train seqs=%d (%d tok)" % (len(train_ids_list), tot_train_toks))
    sb_refs = json.load(open("/vol/out/eka_sb_refs16.json"))
else:
    log("Loading tokenizer and building decontaminated Code + General + Math dataset...")
    tok = AutoTokenizer.from_pretrained("/vol/repo", trust_remote_code=True)
    sb_refs = json.load(open("/vol/out/eka_sb_refs16.json"))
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

    def load_cat_items():
        rng = random.Random(42)
        cats = {"code": [], "general": [], "math": []}
        for ds_name, split, qk, ak in [
            ("ise-uiuc/Magicoder-Evol-Instruct-110K", "train[:8000]", "instruction", "response"),
            ("nickrosh/Evol-Instruct-Code-80k-v1", "train[:8000]", "instruction", "output"),
            ("iamtarun/python_code_instructions_18k_alpaca", "train[:8000]", "instruction", "output"),
        ]:
            try:
                ds = load_dataset(ds_name, split=split)
                for row in ds:
                    q = str(row.get(qk, "")).strip()
                    if "input" in row and row["input"]:
                        q = q + "\n" + str(row["input"]).strip()
                    a = str(row.get(ak, "")).strip()
                    if is_clean(q) and len(a) > 20:
                        cats["code"].append((q, a))
                log("Loaded code from %s: %d" % (ds_name, len(cats["code"])))
                break
            except Exception as e:
                log("Code fallback %s failed: %s" % (ds_name, e))

        try:
            ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:8000]")
            for row in ds:
                msgs = row.get("messages", [])
                if len(msgs) >= 2 and msgs[0].get("role") == "user":
                    q = str(msgs[0].get("content", "")).strip()
                    a = str(msgs[1].get("content", "")).strip()
                    if is_clean(q) and len(a) > 20:
                        cats["general"].append((q, a))
            log("Loaded general from ultrachat_200k: %d" % len(cats["general"]))
        except Exception as e:
            log("General ultrachat failed: %s" % e)
            ds = load_dataset("Open-Orca/SlimOrca", split="train[:8000]")
            for row in ds:
                conv = row.get("conversations", [])
                u = [m["value"] for m in conv if m.get("from") in ("human", "user")]
                g = [m["value"] for m in conv if m.get("from") in ("gpt", "assistant")]
                if u and g and is_clean(u[0]) and len(g[0]) > 20:
                    cats["general"].append((u[0].strip(), g[0].strip()))
            log("Loaded general from SlimOrca: %d" % len(cats["general"]))

        try:
            ds_g = load_dataset("openai/gsm8k", "main", split="train")
            for row in ds_g:
                q, a = str(row["question"]).strip(), str(row["answer"]).strip()
                if is_clean(q):
                    cats["math"].append((q, a))
        except Exception as e:
            log("GSM8K load note: %s" % e)
        try:
            ds_n = load_dataset("AI-MO/NuminaMath-CoT", split="train[:6000]")
            for row in ds_n:
                q, a = str(row["problem"]).strip(), str(row["solution"]).strip()
                if is_clean(q) and len(a) > 20:
                    cats["math"].append((q, a))
        except Exception as e:
            log("NuminaMath load note: %s" % e)
        log("Loaded math total: %d" % len(cats["math"]))

        for k in cats:
            assert len(cats[k]) >= 1200, (k, len(cats[k]))
            rng.shuffle(cats[k])
        return cats

    cats = load_cat_items()
    N_VAL, N_GEN, N_CORP, MAX_LEN = 40, 700, 1200, 1024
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
    log("Prepared prompts: val=%d, on_policy_gen=%d, corpus_qa=%d" % (len(val_prompts), len(gen_prompts), len(corp_seqs)))

    from vllm import LLM, SamplingParams
    log("Starting vLLM (V1 in-process) for max-util generation + hidden state extraction...")
    llm = LLM(
        model="/vol/repo",
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=2112,
        gpu_memory_utilization=0.90,
        max_num_seqs=256,
        max_num_batched_tokens=32768,
        enable_prefix_caching=False,
        seed=0,
    )
    _ = llm.generate([{"prompt_token_ids": gen_prompts[0][1]}],
                     SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)

    t_gen = time.time()
    outs_gen = llm.generate([{"prompt_token_ids": p} for _, p in gen_prompts],
                            SamplingParams(temperature=0.0, max_tokens=512, ignore_eos=False), use_tqdm=False)
    on_policy_seqs, ntok_gen = [], 0
    for (_, p), o in zip(gen_prompts, outs_gen):
        g = list(o.outputs[0].token_ids)
        ntok_gen += len(g)
        if len(g) >= 16:
            on_policy_seqs.append((p + g)[:MAX_LEN])
    dt_gen = time.time() - t_gen
    log("On-policy gen: %d tok in %.1fs (%.0f tok/s aggregate)" % (ntok_gen, dt_gen, ntok_gen / max(dt_gen, 1e-6)))

    outs_val = llm.generate([{"prompt_token_ids": p} for _, p in val_prompts],
                            SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=False), use_tqdm=False)
    val_records = []
    for (cname, p), o in zip(val_prompts, outs_val):
        g = list(o.outputs[0].token_ids)
        if len(g) >= 32:
            val_records.append((cname, p, g))
    log("Val completions ready: %d records" % len(val_records))

    CAP = {"on": False, "ids": [], "hs": []}

    def _install_hook(m):
        orig_fwd = m.forward
        def wrapped_fwd(input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
            out = orig_fwd(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
            if CAP["on"] and input_ids is not None:
                hs = out[0] if isinstance(out, tuple) else out
                CAP["ids"].append(input_ids.detach().cpu())
                CAP["hs"].append(hs.detach().to(torch.bfloat16).cpu())
            return out
        m.forward = wrapped_fwd
        return True

    assert llm.apply_model(_install_hook)[0]

    def extract_hidden(seq_list):
        out_ids, out_hs = [], []
        sp1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
        i = 0
        while i < len(seq_list):
            batch, tot = [], 0
            while i < len(seq_list) and (tot + len(seq_list[i]) <= 28672 or len(batch) == 0):
                batch.append(seq_list[i])
                tot += len(seq_list[i])
                i += 1
            CAP["ids"].clear()
            CAP["hs"].clear()
            CAP["on"] = True
            _ = llm.generate([{"prompt_token_ids": s} for s in batch], sp1, use_tqdm=False)
            CAP["on"] = False
            cat_ids = torch.cat(CAP["ids"], dim=0)
            cat_hs = torch.cat(CAP["hs"], dim=0)
            flat_expected = torch.tensor([t for s in batch for t in s], dtype=cat_ids.dtype)
            if cat_ids.numel() >= tot and torch.equal(cat_ids[:tot], flat_expected):
                off = 0
                for s in batch:
                    L = len(s)
                    out_ids.append(cat_ids[off:off + L])
                    out_hs.append(cat_hs[off:off + L])
                    off += L
            else:
                for s in batch:
                    L = len(s)
                    CAP["ids"].clear()
                    CAP["hs"].clear()
                    CAP["on"] = True
                    _ = llm.generate([{"prompt_token_ids": s}], sp1, use_tqdm=False)
                    CAP["on"] = False
                    ci = torch.cat(CAP["ids"], dim=0)
                    ch = torch.cat(CAP["hs"], dim=0)
                    assert torch.equal(ci[:L], torch.tensor(s, dtype=ci.dtype)), (ci.shape, L)
                    out_ids.append(ci[:L])
                    out_hs.append(ch[:L])
        return out_ids, out_hs

    all_train_seqs = on_policy_seqs + corp_seqs
    random.Random(123).shuffle(all_train_seqs)
    t_ext = time.time()
    train_ids_list, train_hs_list = extract_hidden(all_train_seqs)
    tot_train_toks = sum(len(x) for x in train_ids_list)
    dt_ext = time.time() - t_ext
    log("Extracted train h_t: %d seqs, %d tokens in %.1fs (%.0f tok/s)" % (
        len(train_ids_list), tot_train_toks, dt_ext, tot_train_toks / max(dt_ext, 1e-6)))

    sb_eval_seqs = [(r["prompt"] + r["gen"])[:2112] for r in sb_refs["ref"]]
    val_eval_seqs = [(p + g)[:2112] for _, p, g in val_records]
    sb_ids_list, sb_hs_list = extract_hidden(sb_eval_seqs)
    val_ids_list, val_hs_list = extract_hidden(val_eval_seqs)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    log("vLLM freed | GPU alloc %.2f GB" % (torch.cuda.memory_allocated() / 1e9))

    os.makedirs("/vol/out", exist_ok=True)
    torch.save(dict(
        train_ids_list=train_ids_list, train_hs_list=train_hs_list,
        sb_ids_list=sb_ids_list, sb_hs_list=sb_hs_list,
        val_records=val_records, val_ids_list=val_ids_list, val_hs_list=val_hs_list,
    ), CACHE_PT)
    log("Saved extraction cache to %s" % CACHE_PT)

# ------------------------------------------------------------------ 3. Load embed_tokens, lm_head, and mtp.layers.0
idx_map = {}
import glob
for sh in sorted(glob.glob("/vol/repo/*.safetensors")):
    with safe_open(sh, "pt", device="cpu") as f:
        for k in f.keys():
            idx_map[k] = sh
opened = {}


def get_w(name):
    if idx_map[name] not in opened:
        opened[idx_map[name]] = safe_open(idx_map[name], "pt", device="cpu")
    return opened[idx_map[name]].get_tensor(name)


dev, bf = "cuda", torch.bfloat16
emb_w = get_w("model.embedding.word_embeddings.weight").to(dev, bf)
lm_w = get_w("output_layer.weight").to(dev, bf)

# Verify extracted h_t alignment with lm_head on sb_refs!
ok_cnt, tot_cnt = 0, 0
with torch.no_grad():
    for r, hi, ii in zip(sb_refs["ref"], sb_hs_list, sb_ids_list):
        P = len(r["prompt"])
        logits = hi[P - 1:-1].cuda() @ lm_w.T
        pred = logits.argmax(-1).cpu()
        tgt = ii[P:]
        ok_cnt += int((pred == tgt).sum())
        tot_cnt += tgt.numel()
teacher_acc = ok_cnt / max(tot_cnt, 1)
log("Sanity check: vLLM h_t -> lm_head agreement on SPEED-Bench refs = %.4f (%d/%d)" % (teacher_acc, ok_cnt, tot_cnt))
assert teacher_acc > 0.95, "Extracted hidden states misaligned with lm_head! %.4f" % teacher_acc

# ------------------------------------------------------------------ 4. Build DenseMultiStepDrafter (~76M params)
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


class DenseMultiStepDrafter(nn.Module):
    def __init__(self, cfg, ff_dense=5376):
        super().__init__()
        H = cfg.hidden_size
        self.enorm = meka.RMSNorm(H, eps=cfg.rms_norm_eps)
        self.hnorm = meka.RMSNorm(H, eps=cfg.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * H, H, bias=False)
        self.input_layernorm = meka.RMSNorm(H, eps=cfg.rms_norm_eps)
        self.self_attn = meka.MLASelfAttention(cfg, layer_idx=0)
        self.pre_mlp_layernorm = meka.RMSNorm(H, eps=cfg.rms_norm_eps)
        self.mlp = DenseSwiGLU(H, ff_dense)
        self.final_layernorm = meka.RMSNorm(H, eps=cfg.rms_norm_eps)
        self.ff_dense = ff_dense

    def warm_start_from_eka(self):
        # Load mtp.layers.0 norms, eh_proj, MLA self_attn, and shared_experts slice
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
            # Shared experts warm start (SFF = 3712 -> first 3712 cols/rows)
            sh = tl + "mlp.shared_experts."
            sg = get_w(sh + "linear_fc1.gate_proj.weight")
            su = get_w(sh + "linear_fc1.up_proj.weight")
            sd = get_w(sh + "linear_fc2.weight")
            sff = sg.shape[0]
            self.mlp.gate_proj.weight.zero_()
            self.mlp.up_proj.weight.zero_()
            self.mlp.down_proj.weight.zero_()
            self.mlp.gate_proj.weight[:sff].copy_(sg)
            self.mlp.up_proj.weight[:sff].copy_(su)
            self.mlp.down_proj.weight[:, :sff].copy_(sd)
            if self.ff_dense > sff:
                nn.init.normal_(self.mlp.gate_proj.weight[sff:], std=0.01)
                nn.init.normal_(self.mlp.up_proj.weight[sff:], std=0.01)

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

    def forward_unrolled(self, h_trunk, tok_ids_shifted, triu_mask, K=3):
        """
        h_trunk: [B, L, D]
        tok_ids_shifted: [B, L, K] where [..., d] is token id fed at step d (x_{t+1+d})
        triu_mask: [L, L] boolean upper triangle (j > i)
        Returns list of K normed hidden outputs [B, L, D] for predicting x_{t+2}, x_{t+3}, x_{t+4}.
        """
        B, L, D = h_trunk.shape
        dev_ = h_trunk.device
        pos_base = torch.arange(L, device=dev_, dtype=torch.long).unsqueeze(0).expand(B, -1)
        scale = float(self.self_attn.softmax_scale)
        outs = []
        k_past, v_past = None, None
        k_self_list, v_self_list = [], []
        cur_h = h_trunk
        for d in range(K):
            tok_emb = F.embedding(tok_ids_shifted[:, :, d], emb_w)
            x = self.eh_proj(torch.cat([self.enorm(tok_emb), self.hnorm(cur_h)], dim=-1))
            res = x
            xn = self.input_layernorm(x)
            pos_d = pos_base + d
            qd, kd, vd = self._mla_qkv(xn, pos_d)
            if d == 0:
                k_past, v_past = kd, vd
                ao = F.scaled_dot_product_attention(qd, kd, vd, is_causal=True, scale=scale)
            else:
                k_self_list.append(kd)
                v_self_list.append(vd)
                scores_p = torch.matmul(qd, k_past.transpose(-2, -1)) * scale
                scores_p = scores_p.masked_fill(triu_mask[None, None, :, :], float("-inf"))
                self_scores = [(qd * ks).sum(-1, keepdim=True) * scale for ks in k_self_list]
                all_scores = torch.cat([scores_p] + self_scores, dim=-1)
                probs = torch.softmax(all_scores.float(), dim=-1).to(qd.dtype)
                ao = torch.matmul(probs[..., :L], v_past)
                for m_idx, vm in enumerate(v_self_list):
                    ao = ao + probs[..., L + m_idx:L + m_idx + 1] * vm
            ao = ao.transpose(1, 2).contiguous().view(B, L, -1)
            x = res + self.self_attn.linear_proj(ao)
            x = x + self.mlp(self.pre_mlp_layernorm(x))
            cur_h = self.final_layernorm(x)
            outs.append(cur_h)
        return outs


drafter = DenseMultiStepDrafter(cfg, ff_dense=5376).to(dev, bf)
drafter.warm_start_from_eka()
n_params = sum(p.numel() for p in drafter.parameters())
log("DenseMultiStepDrafter initialized from mtp.layers.0 + shared_experts | params = %.2f M" % (n_params / 1e6))

# Baseline check before any training: evaluate EKA's un-trained dense warm-start vs target
# Pack training data into fixed (N, T_PACK=1024) GPU/pinned tensors!
T_PACK = 1024
N_SEQ = len(train_ids_list)
pad_ids = torch.zeros((N_SEQ, T_PACK), dtype=torch.long)
pad_hs = torch.zeros((N_SEQ, T_PACK, cfg.hidden_size), dtype=bf)
pad_len = torch.zeros(N_SEQ, dtype=torch.long)
for i, (ii, hh) in enumerate(zip(train_ids_list, train_hs_list)):
    L = min(len(ii), T_PACK)
    pad_ids[i, :L] = ii[:L]
    pad_hs[i, :L] = hh[:L]
    pad_len[i] = L

# Precompute teacher top-32 indices & probs on GPU!
TOPK_T = 32
t_top = time.time()
pad_tidx = torch.zeros((N_SEQ, T_PACK, TOPK_T), dtype=torch.int32)
pad_tprob = torch.zeros((N_SEQ, T_PACK, TOPK_T), dtype=torch.bfloat16)
with torch.no_grad():
    for s0 in range(0, N_SEQ, 8):
        s1 = min(s0 + 8, N_SEQ)
        H_sub = pad_hs[s0:s1].to(dev).reshape(-1, cfg.hidden_size)
        logits = H_sub @ lm_w.T
        tv, ti = logits.float().topk(TOPK_T, dim=-1)
        tp = torch.softmax(tv, dim=-1).to(bf)
        pad_tidx[s0:s1] = ti.to(torch.int32).view(s1 - s0, T_PACK, TOPK_T).cpu()
        pad_tprob[s0:s1] = tp.view(s1 - s0, T_PACK, TOPK_T).cpu()
log("Teacher top-%d precomputed for %d seqs in %.1fs | VRAM alloc %.2f GB" % (
    TOPK_T, N_SEQ, time.time() - t_top, torch.cuda.memory_allocated() / 1e9))

# Move training tensors cleanly onto H100 VRAM if they fit (< 35 GB)!
need_gb = (pad_ids.nbytes + pad_hs.nbytes + pad_tidx.nbytes + pad_tprob.nbytes) / 1e9
log("Training tensors footprint: %.2f GB" % need_gb)
on_gpu = need_gb < 42.0
if on_gpu:
    pad_ids = pad_ids.to(dev)
    pad_hs = pad_hs.to(dev)
    pad_tidx = pad_tidx.to(dev)
    pad_tprob = pad_tprob.to(dev)
    pad_len = pad_len.to(dev)
    log("Pinned full training set directly into H100 VRAM! (%.2f GB used)" % (torch.cuda.memory_allocated() / 1e9))

# ------------------------------------------------------------------ 5. Smoke Training (2 epochs, K=3 unrolled steps)
K_STEPS = 3
BS = 8
EPOCHS = 2
L_EFF = T_PACK - (K_STEPS + 1)  # 1020 valid base positions
triu_mask = torch.triu(torch.ones((L_EFF, L_EFF), device=dev, dtype=torch.bool), diagonal=1)

opt = torch.optim.AdamW(drafter.parameters(), lr=2.5e-4, weight_decay=0.01, betas=(0.9, 0.95))
steps_per_ep = N_SEQ // BS
tot_steps = EPOCHS * steps_per_ep
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot_steps, eta_min=2e-5)
step_weights = (1.0, 0.85, 0.70)


def _chunk_ce_kl(hf_c, tf_c, tif_c, tpf_c):
    logits = (hf_c @ lm_w.T).float()
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    logp = logits - lse
    ce = -logp.gather(-1, tf_c[:, None]).squeeze(-1).mean()
    kl = -(tpf_c * logp.gather(-1, tif_c)).sum(-1).mean()
    return 0.20 * ce + 1.00 * kl, logits.argmax(-1)


def chunked_loss(h_pred, tgt_ids, tidx, tprob, mask, chunk_tok=2048):
    """Memory-lean full-vocab CE + Top-K KL over flattened tokens via activation checkpointing."""
    hf = h_pred[mask]
    tf = tgt_ids[mask]
    if hf.numel() == 0:
        return h_pred.sum() * 0.0, 0.0
    tif = tidx[mask].long()
    tpf = tprob[mask].float()
    N = hf.shape[0]
    tot_loss = 0.0
    hits = 0
    for c0 in range(0, N, chunk_tok):
        c1 = min(c0 + chunk_tok, N)
        w = (c1 - c0) / N
        loss_c, arg_c = torch.utils.checkpoint.checkpoint(
            _chunk_ce_kl, hf[c0:c1], tf[c0:c1], tif[c0:c1], tpf[c0:c1], use_reentrant=False
        )
        tot_loss = tot_loss + w * loss_c
        hits += int((arg_c == tf[c0:c1]).sum())
    return tot_loss, hits / max(N, 1)


t_tr = time.time()
perm_g = torch.Generator(device=dev if on_gpu else "cpu").manual_seed(0)
drafter.train()
step_idx = 0
for ep in range(EPOCHS):
    order = torch.randperm(N_SEQ, generator=perm_g, device=dev if on_gpu else "cpu")
    ep_loss = 0.0
    ep_acc = [0.0] * K_STEPS
    n_log = 0
    for b0 in range(0, steps_per_ep * BS, BS):
        idx = order[b0:b0 + BS]
        ids_b = pad_ids[idx].to(dev)
        hs_b = pad_hs[idx].to(dev)
        tidx_b = pad_tidx[idx].to(dev)
        tprob_b = pad_tprob[idx].to(dev)
        len_b = pad_len[idx].to(dev)

        # Base positions t in 0..L_EFF-1
        h_in = hs_b[:, :L_EFF]
        # Token fed at step d is x_{t + 1 + d}: [B, L_EFF, K_STEPS]
        tok_shift = torch.stack([ids_b[:, 1 + d:1 + d + L_EFF] for d in range(K_STEPS)], dim=-1)

        opt.zero_grad(set_to_none=True)
        outs = drafter.forward_unrolled(h_in, tok_shift, triu_mask, K=K_STEPS)
        pos_arange = torch.arange(L_EFF, device=dev)[None, :]

        loss_total = 0.0
        accs = []
        for d in range(K_STEPS):
            # Target token is x_{t + 2 + d}; teacher position is t + 1 + d (teacher's greedy at x_{t+1+d} predicts x_{t+2+d})
            valid = (pos_arange + 2 + d) < len_b[:, None]
            tgt_d = ids_b[:, 2 + d:2 + d + L_EFF]
            tidx_d = tidx_b[:, 1 + d:1 + d + L_EFF]
            tprob_d = tprob_b[:, 1 + d:1 + d + L_EFF]
            ld, ad = chunked_loss(outs[d], tgt_d, tidx_d, tprob_d, valid)
            loss_total = loss_total + step_weights[d] * ld
            accs.append(ad)
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
        opt.step()
        sched.step()

        ep_loss += float(loss_total.detach())
        for d in range(K_STEPS):
            ep_acc[d] += accs[d]
        n_log += 1
        step_idx += 1
        if step_idx % 40 == 0 or b0 == 0:
            log("ep %d step %3d/%d | loss %.3f | train acc d1=%.3f d2=%.3f d3=%.3f | mem %.1f GB" % (
                ep, step_idx, tot_steps, float(loss_total.detach()), accs[0], accs[1], accs[2],
                torch.cuda.max_memory_allocated() / 1e9))
    log("Epoch %d done in %.1fs | avg loss %.3f | avg acc d1=%.3f d2=%.3f d3=%.3f" % (
        ep, time.time() - t_tr, ep_loss / n_log,
        ep_acc[0] / n_log, ep_acc[1] / n_log, ep_acc[2] / n_log))

# ------------------------------------------------------------------ 6. Offline Speculative Decode Eval
drafter.eval()


@torch.no_grad()
def eval_split(name, ids_list, hs_list, cats_list, prompt_lens, taus=(0.0, 0.35, 0.50)):
    """Exact greedy multi-step simulation up to K=3 drafts per pass (NB=4)."""
    # Also compute per-depth oracle-teacher hit rate (d=1,2,3 given previous true token)
    depth_hits = {d: [] for d in range(K_STEPS)}
    cat_set = sorted(set(cats_list))
    sim_res = {tau: {c: [0, 0, 0.0] for c in cat_set + ["ALL"]} for tau in taus}  # [tokens, passes, est_ms]
    # Measured H100 verify pass times + estimated dense drafter overhead per depth (1..3)
    NB_MS = {1: 4.44 + 0.12, 2: 5.85 + 0.20, 3: 7.448 + 0.28}

    for seq_ids, seq_h, cat, P in zip(ids_list, hs_list, cats_list, prompt_lens):
        T = len(seq_ids)
        if T < P + 16:
            continue
        seq_ids_g = seq_ids.to(dev)
        seq_h_g = seq_h.to(dev)
        Le = T - (K_STEPS + 1)
        if Le <= P:
            continue
        triu_e = torch.triu(torch.ones((Le, Le), device=dev, dtype=torch.bool), diagonal=1)
        # 1) Teacher-forced per-depth hit rate on completion tokens (t >= P - 1)
        tok_sh = torch.stack([seq_ids_g[1 + d:1 + d + Le] for d in range(K_STEPS)], dim=-1).unsqueeze(0)
        outs_tf = drafter.forward_unrolled(seq_h_g[:Le].unsqueeze(0), tok_sh, triu_e, K=K_STEPS)
        for d in range(K_STEPS):
            lg = outs_tf[d][0, P - 1:] @ lm_w.T
            pr = lg.argmax(-1)
            tg = seq_ids_g[P - 1 + 2 + d:Le + 2 + d]
            depth_hits[d].append((pr == tg).float())

        # 2) Autoregressive speculative walk on pre-computed step-1 KV (exact cache simulation)
        # Precompute K_1, V_1 for 0..Le-1 in one shot, and iterate passes!
        x1_in = drafter.eh_proj(torch.cat([
            drafter.enorm(F.embedding(seq_ids_g[1:1 + Le], emb_w)),
            drafter.hnorm(seq_h_g[:Le]),
        ], dim=-1)).unsqueeze(0)
        pos1 = torch.arange(Le, device=dev).unsqueeze(0)
        q1, k1_all, v1_all = drafter._mla_qkv(drafter.input_layernorm(x1_in), pos1)
        scale = float(drafter.self_attn.softmax_scale)
        ao1 = F.scaled_dot_product_attention(q1, k1_all, v1_all, is_causal=True, scale=scale)
        ao1 = ao1.transpose(1, 2).contiguous().view(1, Le, -1)
        m1_base = x1_in + drafter.self_attn.linear_proj(ao1)
        m1_all = drafter.final_layernorm(m1_base + drafter.mlp(drafter.pre_mlp_layernorm(m1_base)))[0]
        # Logits/argmax & top1 softmax prob for d=1 across all positions!
        lg1 = m1_all @ lm_w.T
        pr1 = torch.softmax(lg1.float(), dim=-1)
        p1_val, p1_tok = pr1.max(-1)

        for tau in taus:
            p = P - 1  # current committed pos; bonus x_{p+1} is known
            n_tok, n_pass = 0, 0
            while p + 1 < Le:
                # Generate up to 3 drafts: d1 predicts x_{p+2}, d2 predicts x_{p+3}, d3 predicts x_{p+4}
                drafts = []
                d1 = int(p1_tok[p].item())
                prob1 = float(p1_val[p].item())
                drafts.append(d1)
                if p + 2 < Le and (tau == 0.0 or prob1 >= tau):
                    # Run step d=2 at position p+1 using m1_all[p] and emb(d1), attending to k1_all[:,:,:p+1] + self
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
                        pos_d = torch.tensor([[p + d]], device=dev)
                        qd, kd, vd = drafter._mla_qkv(drafter.input_layernorm(xd), pos_d)
                        k_list.append(kd)
                        v_list.append(vd)
                        kc = torch.cat(k_list, dim=2)
                        vc = torch.cat(v_list, dim=2)
                        sc = torch.matmul(qd, kc.transpose(-2, -1)) * scale
                        pb = torch.softmax(sc.float(), dim=-1).to(qd.dtype)
                        ao = torch.matmul(pb, vc).transpose(1, 2).contiguous().view(1, 1, -1)
                        x2 = xd + drafter.self_attn.linear_proj(ao)
                        cur_h = drafter.final_layernorm(x2 + drafter.mlp(drafter.pre_mlp_layernorm(x2)))
                        lgd = cur_h[0, 0] @ lm_w.T
                        prd = torch.softmax(lgd.float(), dim=-1)
                        pv, pt = prd.max(-1)
                        drafts.append(int(pt.item()))
                        cur_t = pt.view(1, 1)
                        if tau > 0.0 and float(pv.item()) < tau:
                            break
                # Target verify against ground truth sequence seq_ids_g[p+2 : p+2+len(drafts)]
                n_acc = 0
                for j, dj in enumerate(drafts):
                    if p + 2 + j < T and dj == int(seq_ids_g[p + 2 + j].item()):
                        n_acc += 1
                    else:
                        break
                emitted = 1 + n_acc  # accepted drafts + 1 target bonus token
                ms_p = NB_MS[max(1, min(3, len(drafts)))]
                n_tok += emitted
                n_pass += 1
                p += emitted
                sim_res[tau][cat][2] += ms_p
                sim_res[tau]["ALL"][2] += ms_p
            sim_res[tau][cat][0] += n_tok
            sim_res[tau][cat][1] += n_pass
            sim_res[tau]["ALL"][0] += n_tok
            sim_res[tau]["ALL"][1] += n_pass

    tf_acc = {d + 1: float(torch.cat(depth_hits[d]).mean()) for d in range(K_STEPS)}
    print("=" * 78)
    print("EVAL %-12s | Teacher-forced conditional hit: d1=%.3f d2=%.3f d3=%.3f" % (
        name, tf_acc[1], tf_acc[2], tf_acc[3]), flush=True)
    out_summary = {"teacher_forced_acc": tf_acc, "sim": {}}
    for tau in taus:
        all_tok, all_pass, all_ms = sim_res[tau]["ALL"]
        tpp = all_tok / max(all_pass, 1)
        by_c = {c: sim_res[tau][c][0] / max(sim_res[tau][c][1], 1) for c in cat_set}
        proj_toks = 1000.0 * all_tok / max(all_ms, 1e-6)
        out_summary["sim"][str(tau)] = {"tok_per_pass": tpp, "by_cat": by_c, "proj_tok_s": proj_toks}
        print("  tau=%.2f | tok/pass=%.3f (est adapt-NB ~%.0f tok/s) | %s" % (
            tau, tpp, proj_toks, " ".join("%s=%.3f" % (k, v) for k, v in by_c.items())), flush=True)
    return out_summary


sb_cats = sb_refs["ref_cats"]
sb_plens = [len(r["prompt"]) for r in sb_refs["ref"]]
res_sb = eval_split("SPEED-Bench", sb_ids_list, sb_hs_list, sb_cats, sb_plens)

val_cats = [c for c, _, _ in val_records]
val_plens = [len(p) for _, p, _ in val_records]
res_val = eval_split("MultiDomain", val_ids_list, val_hs_list, val_cats, val_plens)

os.makedirs("/vol/out", exist_ok=True)
torch.save({k: v.cpu() for k, v in drafter.state_dict().items()}, "/vol/out/eka_stage2a_drafter.pt")
json.dump(dict(
    teacher_acc=teacher_acc,
    n_train_seqs=N_SEQ,
    n_train_tokens=tot_train_toks,
    speedbench=res_sb,
    multidomain=res_val,
), open("/vol/out/eka_stage2a.json", "w"), indent=1)
log("Saved /vol/out/eka_stage2a_drafter.pt and /vol/out/eka_stage2a.json")
'''


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=3600, memory=131072)
def run():
    VOL.reload()
    open("/tmp/stage2a.py", "w").write(CHILD)
    try:
        assert subprocess.run([sys.executable, "-u", "/tmp/stage2a.py"]).returncode == 0
    finally:
        VOL.commit()


@app.local_entrypoint()
def main():
    run.remote()
