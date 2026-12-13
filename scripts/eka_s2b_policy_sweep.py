"""eka_s2b_policy_sweep.py -- Item #1: Fast (~90s) sweep on saved Step 2B drafter:
  1. Exact Bayes joint-probability gating: p1 >= t1, p1*p2 >= t2, p1*p2*p3 >= t3 (NB=1..4)
  2. Zero-cost n-gram prompt/context copy hybrid (fallback when ngram matches)
  3. Centroid shortlist budgets (3%, 5%, 8%) vs Full 256k head
  4. Verify-latency sensitivity table (current NB4=7.45ms vs faster MoE verify targets)

Run from this folder:   modal run eka_s2b_policy_sweep.py
"""
import os
import subprocess
import sys

import modal

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
VLLM_WHEEL = ("https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
              "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl")
CODE_DIR = "/root/eka_code"


def _bake():
    from huggingface_hub import snapshot_download
    p = snapshot_download("soketlabs/EKA-1", local_dir=CODE_DIR, allow_patterns=["*.py", "*.json", "vllm_patch/*"])
    subprocess.run([sys.executable, "-u", "hotpatch_vllm.py", "--skip-install"],
                   cwd=os.path.join(p, "vllm_patch"), check=True)


image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .apt_install("git")
         .pip_install("huggingface_hub[hf_transfer]", "numpy", "safetensors", "ninja", "pyarrow", "datasets")
         .pip_install("vllm @ " + VLLM_WHEEL, extra_index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("torchcodec==0.17.0+cu126", index_url="https://download.pytorch.org/whl/cu126",
                      extra_options="--no-deps --force-reinstall")
         .run_function(_bake)
         .env({"HF_HOME": "/vol/hf"}))
app = modal.App("eka1-s2b-sweep")

CHILD = r'''
import glob
import json
import os
import sys
import time

sys.path.insert(0, "/vol")
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from repo import modeling_eka as meka
from repo.configuration_eka import EkaV1Config

t0 = time.time()
dev, bf = "cuda", torch.bfloat16
SHARD_DIR = "/vol/out/stage2b_shards"
sb_refs = json.load(open("/vol/out/eka_sb_refs16.json"))
eval_bundle = torch.load(os.path.join(SHARD_DIR, "eval_bundle.pt"), map_location="cpu", weights_only=False)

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
cfg = EkaV1Config.from_json_file("/vol/repo/config.json")
cfg._attn_implementation = "eager"


def dq_int8_tok(q, s):
    return q.to(bf) * s.to(bf).unsqueeze(-1)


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


drafter = DenseEagle3Drafter(cfg, ff_dense=5376).to(dev, bf)
drafter.load_state_dict(torch.load("/vol/out/eka_stage2b_drafter.pt", map_location="cpu", weights_only=True))
drafter.eval()

# Centroids K=4096
Wf = lm_w.float()
V = Wf.shape[0]
K_CEN = 4096
g_k = torch.Generator(device=dev).manual_seed(0)
C_cen = Wf[torch.randperm(V, generator=g_k, device=dev)[:K_CEN]].clone()
for _ in range(12):
    a_cen = torch.cat([(Wf[i:i + 32768] @ C_cen.T - 0.5 * (C_cen * C_cen).sum(-1)).argmax(-1) for i in range(0, V, 32768)])
    cnt = torch.bincount(a_cen, minlength=K_CEN).float()
    S_cen = torch.zeros_like(C_cen).index_add_(0, a_cen, Wf)
    ok = cnt > 0
    C_cen[ok] = S_cen[ok] / cnt[ok, None]
a_cen = torch.cat([(Wf[i:i + 32768] @ C_cen.T - 0.5 * (C_cen * C_cen).sum(-1)).argmax(-1) for i in range(0, V, 32768)])
cen_size = torch.bincount(a_cen, minlength=K_CEN).float()
C_cen_bf = C_cen.to(bf)
del Wf


def shortlist_logits_bf(h_vec, bud):
    s = h_vec @ C_cen_bf.T
    order = s.argsort(-1, descending=True)
    cum = cen_size[order].cumsum(-1)
    keep_n = (cum < bud * V).sum(-1) + 1
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(K_CEN, device=dev).expand(len(h_vec), -1))
    kept = rank < keep_n[:, None]
    return (h_vec @ lm_w.T).float().masked_fill(~kept.gather(1, a_cen[None].expand(len(h_vec), -1)), float("-inf"))


@torch.no_grad()
def precompute_trajectories(bundle, cats_list, prompt_lens, cen_bud=0.05):
    """For every completion position p, record full 3-step draft tokens + probs (so sweeps take 0.1s!)."""
    ids_all, qhf_all, shf_all, q14_all, s14_all, q35_all, s35_all, lens_all = bundle[:8]
    trajs = []
    for j in range(len(cats_list)):
        L = int(lens_all[j].item())
        P = prompt_lens[j]
        if L < P + 16:
            continue
        seq_ids = ids_all[j, :L].to(dev, torch.long)
        hf_s = dq_int8_tok(qhf_all[j, :L].to(dev), shf_all[j, :L].to(dev))
        h14_s = dq_int8_tok(q14_all[j, :L].to(dev), s14_all[j, :L].to(dev))
        h35_s = dq_int8_tok(q35_all[j, :L].to(dev), s35_all[j, :L].to(dev))
        Le = L - 4
        if Le <= P:
            continue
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
        p1_val, p1_tok = torch.softmax(lg1, dim=-1).max(-1)

        # Batched-in-time evaluation for d=2,3 across completion positions p in [P-1, Le-1)!
        # Run sequential per pass on this sequence (only ~1000 positions per seq -> 0.5s total)
        seq_cpu = seq_ids.cpu().tolist()
        p1_v_cpu = p1_val.cpu().tolist()
        p1_t_cpu = p1_tok.cpu().tolist()
        d_toks = {}
        d_probs = {}
        # Build all step-2 and step-3 greedily for each position p >= P-1
        for p in range(P - 1, Le - 2):
            d1 = p1_t_cpu[p]
            pr1 = p1_v_cpu[p]
            cur_h = m1_all[p:p + 1].unsqueeze(0)
            cur_t = torch.tensor([[d1]], device=dev)
            k_list = [k1_all[:, :, :p + 1]]
            v_list = [v1_all[:, :, :p + 1]]
            dt, dp = [d1], [pr1]
            for d in (1, 2):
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
                dt.append(int(pt.item()))
                dp.append(float(pv.item()))
                cur_t = pt.view(1, 1)
            d_toks[p] = dt
            d_probs[p] = dp
        trajs.append((cats_list[j], P, Le, seq_cpu, d_toks, d_probs))
    return trajs


def ngram_copy(seq_cpu, end_pos, k=3):
    """Zero-cost 3-gram lookup from seq_cpu[:end_pos+1] (matching end_pos-2..end_pos)."""
    if end_pos < 4:
        return None
    pat = (seq_cpu[end_pos - 2], seq_cpu[end_pos - 1], seq_cpu[end_pos])
    # Search backwards for latest earlier occurrence
    for i in range(end_pos - 3, 1, -1):
        if seq_cpu[i - 2] == pat[0] and seq_cpu[i - 1] == pat[1] and seq_cpu[i] == pat[2]:
            return seq_cpu[i + 1:i + 4]
    return None


def score_policy(trajs, t1, t2_joint, t3_joint, use_copy=False, nb_ms=None):
    if nb_ms is None:
        nb_ms = {0: 3.428, 1: 4.560, 2: 6.070, 3: 7.728}
    by_c = {}
    tot_tok, tot_pass, tot_ms = 0, 0, 0.0
    nb_hist = [0, 0, 0, 0]
    for cat, P, Le, seq_cpu, d_toks, d_probs in trajs:
        p = P - 1
        c_tok, c_pass, c_ms = 0, 0, 0.0
        while p + 3 < Le:
            # Check n-gram copy if enabled (match ending at x_{p+1})
            cp = ngram_copy(seq_cpu, p + 1) if use_copy else None
            dt = d_toks[p]
            dp = d_probs[p]
            if cp is not None and len(cp) == 3 and dp[0] < 0.70:
                drafts = cp
            else:
                if dp[0] < t1:
                    drafts = []
                elif dp[0] * dp[1] < t2_joint:
                    drafts = dt[:1]
                elif dp[0] * dp[1] * dp[2] < t3_joint:
                    drafts = dt[:2]
                else:
                    drafts = dt[:3]
            n_acc = 0
            for j, dj in enumerate(drafts):
                if dj == seq_cpu[p + 2 + j]:
                    n_acc += 1
                else:
                    break
            emitted = 1 + n_acc
            nb_hist[len(drafts)] += 1
            ms_p = nb_ms[len(drafts)]
            c_tok += emitted; c_pass += 1; c_ms += ms_p
            p += emitted
        tot_tok += c_tok; tot_pass += c_pass; tot_ms += c_ms
        by_c.setdefault(cat, [0, 0, 0.0])
        by_c[cat][0] += c_tok; by_c[cat][1] += c_pass; by_c[cat][2] += c_ms
    return (tot_tok / max(tot_pass, 1), 1000.0 * tot_tok / max(tot_ms, 1e-6),
            {c: (v[0] / v[1], 1000.0 * v[0] / v[2]) for c, v in by_c.items()},
            [x / max(tot_pass, 1) for x in nb_hist])


sb_cats = sb_refs["ref_cats"]
sb_plens = [len(r["prompt"]) for r in sb_refs["ref"]]
val_cats = [c for c, _, _ in eval_bundle["val_records"]]
val_plens = [len(p) for _, p, _ in eval_bundle["val_records"]]

print("Precomputing Cen5%% trajectories (%.1fs)..." % (time.time() - t0), flush=True)
sb_traj = precompute_trajectories(eval_bundle["sb_res"], sb_cats, sb_plens, cen_bud=0.05)
md_traj = precompute_trajectories(eval_bundle["val_res"], val_cats, val_plens, cen_bud=0.05)
print("Trajectories ready in %.1fs" % (time.time() - t0), flush=True)

# Grid search optimal Bayes (t1, t2_joint, t3_joint)
best_sb, best_md = (0.0,), (0.0,)
for t1 in (0.0, 0.20, 0.30, 0.38, 0.45):
    for t2 in (0.0, 0.35, 0.45, 0.55, 0.62, 0.70):
        for t3 in (0.0, 0.40, 0.50, 0.60, 0.70):
            if t3 > t2 and t2 > 0:
                continue
            for cp in (False, True):
                tpp_s, ts_s, bc_s, hs_s = score_policy(sb_traj, t1, t2, t3, use_copy=cp)
                tpp_m, ts_m, bc_m, hs_m = score_policy(md_traj, t1, t2, t3, use_copy=cp)
                if ts_s > best_sb[0]:
                    best_sb = (ts_s, tpp_s, (t1, t2, t3, cp), bc_s, hs_s)
                if ts_m > best_md[0]:
                    best_md = (ts_m, tpp_m, (t1, t2, t3, cp), bc_m, hs_m)

print("=" * 78)
print("BEST SPEED-Bench (Cen5%, current NB ms):", best_sb[2], "-> %.1f tok/s | %.3f tok/pass | NB_mix=%s" % (
    best_sb[0], best_sb[1], [round(x, 2) for x in best_sb[4]]))
print("  by_cat:", {k: (round(v[0], 3), round(v[1], 0)) for k, v in best_sb[3].items()})
print("BEST MultiDomain (Cen5%, current NB ms):", best_md[2], "-> %.1f tok/s | %.3f tok/pass | NB_mix=%s" % (
    best_md[0], best_md[1], [round(x, 2) for x in best_md[4]]))
print("  by_cat:", {k: (round(v[0], 3), round(v[1], 0)) for k, v in best_md[3].items()})

# Sensitivity check: what if #3 reduces NB=2/3/4 verify latency by 10%, 20%, 30%?
print("=" * 78)
print("Sensitivity if #3 reduces MoE/NB verify latency:")
for tag, nb_ms in [
    ("Current W8 (3.43/4.56/6.07/7.73)", {0: 3.428, 1: 4.560, 2: 6.070, 3: 7.728}),
    ("-15% NB>1  (3.43/3.90/5.16/6.57)", {0: 3.428, 1: 3.900, 2: 5.160, 3: 6.570}),
    ("-25% all   (2.60/3.42/4.55/5.80)", {0: 2.600, 1: 3.420, 2: 4.550, 3: 5.800}),
    ("-35% all   (2.25/2.96/3.95/5.02)", {0: 2.250, 1: 2.960, 2: 3.950, 3: 5.020}),
]:
    bs, bm = 0.0, 0.0
    bs_p, bm_p = None, None
    for t1 in (0.0, 0.25, 0.35):
        for t2 in (0.0, 0.45, 0.55, 0.65):
            for t3 in (0.0, 0.45, 0.55, 0.65):
                _, ts_s, _, _ = score_policy(sb_traj, t1, t2, t3, use_copy=True, nb_ms=nb_ms)
                _, ts_m, _, _ = score_policy(md_traj, t1, t2, t3, use_copy=True, nb_ms=nb_ms)
                if ts_s > bs:
                    bs, bs_p = ts_s, (t1, t2, t3)
                if ts_m > bm:
                    bm, bm_p = ts_m, (t1, t2, t3)
    print("  %-34s | SPEED-Bench: %.0f tok/s %s | MultiDomain: %.0f tok/s %s" % (
        tag, bs, bs_p, bm, bm_p))
'''


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=1200, memory=65536)
def run():
    VOL.reload()
    open("/tmp/sweep.py", "w").write(CHILD)
    assert subprocess.run([sys.executable, "-u", "/tmp/sweep.py"]).returncode == 0


@app.local_entrypoint()
def main():
    run.remote()
