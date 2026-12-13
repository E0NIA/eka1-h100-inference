# KDA task: EKA-1 MTP megakernel (v8)

Parent: `eka_mk_v7.py` variant `aqn` (W8, 3.23 ms/token on SPEED-Bench, 96.5% agreement with vLLM bf16).
Target: greedy batch-1 decode with EKA's own MTP head (k = 1 draft), exact w.r.t. the kernel's own greedy output.
Projection (docs/draft.md, candidates.jsonl): pass ~3.9 ms / 1.78 tokens ~ 2.2 ms/token. Sub-1.9 is not reachable with
k = 1 (2-token expert union 9.64 experts = 1.61x routed bytes; vLLM measured 80.3% acceptance).

## Pass n (NB = 2 tokens)

input [x_p (committed, position p), d (draft for p+1)]
1. trunk on both positions: every GEMV streams each weight row once for both activation vectors; MoE runs the
   UNION of the two tokens' top-6 experts (a token's activation is 0 on an expert it did not pick, so its down
   contribution vanishes); MLA writes cache entries p and p+1 before attention, query b sees positions <= p+b
2. verify: lm_head 2 dots per row, two argmaxes: y1 = argmax(h_p); accept iff y1 == d, then y2 = argmax(h_{p+1})
3. state commit: Mamba SSM and conv states are written twice per pass (after token 1 into the other buffer, after
   token 2 in place); a per-pass flag picks the committed buffer (s2 if accepted, s1 if not). MLA / MTP caches need
   no rollback (entry p+1 is rewritten next pass when rejected).
4. MTP on positions [p, p+1] with tokens [y1, y2]: x = eh_proj(cat(enorm(emb), hnorm(h))), MLA (own cache),
   latent MoE, final norm; draft = head(mtp output at p+1 if accepted else p) -- full head, then centroid head
   (K = 4096, 5% rows: 77.9% vs 80.4% acceptance, logs/mtp_centroid_run1.log)
5. next input: accepted [y2, draft] at p+2; rejected [y1, draft] at p+1

## Milestones (each promoted only on its check)

- M1 NB=2 trunk + lm_head, forced mode (pairs of known tokens). Check: per-position argmax = NB=1 kernel on >= 99.5%
  of positions (the rest near-ties), agreement with vLLM refs ~96.5%; measure the 2-token pass time (expect 3.6-3.7 ms).
- M2 state double-buffer + accept/reject with an oracle drafter (draft = reference token, every 3rd one corrupted).
  Check: the decoded sequence equals the NB=1 kernel's greedy sequence token for token.
- M3 MTP layer (mtp.layers.0 weights) + full-head draft. Check: acceptance ~80% on SPEED-Bench; ms/token.
- M4 centroid draft head. Check: acceptance ~78%; ms/token.
