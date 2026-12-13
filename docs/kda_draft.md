# KDA task: EKA-1 batch-1 decode at 3 ms/token

Workflow: NVlabs/kda `prompts/basic-flow.md` (no Humanize). References: the Muse Spark H200 serving entry
(DongyunZou/muse-spark-h200-serving) and KernelWiki (mit-han-lab, pinned in KDA).

## Task contract

- Task name: `eka-b1-3ms`
- Objective: greedy batch-1 decode of EKA-1 (52 layers: 23 Mamba-2, 23 latent MoE, 6 MLA; 256k vocab) at
  <= 3.0 ms per token on one H100, from 4.38 ms (v6 `ma`).
- Correctness: the megakernel's teacher-forced greedy agreement with vLLM bf16 on the 2 reference sequences.
  bf16 v6 sits at 95.9-96.6%. A candidate may not drop more than ~1.5 points below the bf16 variant in the same run
  (the measured int8 per-channel ceiling is 97.07% agreement with bf16, `logs/eka_quant_lmhead_run1.log`).
- Target: ms/step over 1,024 decode steps after a 1,024-token prompt, the median of 3, in `_mk_body`.
- Allowed: CUDA C++ inside the eka_mk megakernel (NVRTC via torch cpp_extension), PTX, H100 only.
- Validation and evaluation (one command, same container for every compared variant):
  `modal run eka_mk_v7.py --variants a,aq`
- Promotion: faster than the parent in the same container, agreement within the bound above, stage profile counts
  intact (no "!! barrier stamps").
- Budget: $20 of Modal (H100 ~ $4/h -> ~5 GPU-hours).

## Baseline (v6 `ma`, logs/v6_*.log)

| | measured | bytes/BW floor (bf16) |
|---|---|---|
| Mamba x23 | 55.6 us | 26.8 |
| MoE x23 | 98.9 | 55.8 |
| MLA x6 | 60.9 | 12.7 |
| lm_head | 478 | 464 |
| step | 4.38 ms | 2.44 ms |

ncu (v6_ncu.log): stalls long_scoreboard 54%, barrier 27%, no_instruction 2.8% -> latency of global loads, not
instruction supply. Overhead fixes (fuzzy barriers, vector prologues, stage fusion) are spent; PRE (cp.async
prefetch by compute warps) and XPF (expert L2 prefetch) both lost time.

## What the Muse Spark winner did (and what transfers)

- Experts in NVFP4 (the checkpoint ships them), run W4A16: 4-bit weights unpacked to bf16 inside one fused MoE kernel
  (both expert GEMMs + post-expert norm + top-k sum). BF16 layers stored losslessly in 12.5 bits (BF12).
- Small-M BF16 GEMV for projections and router; fused norms with communication; DFlash2 speculative decoding with
  an 8-node token tree.
- Transfer to EKA: bytes. EKA ships bf16 only, and 4-bit RTN without calibration drops agreement to 83.5%
  (eka_quant_lmhead_run1.log), so 8-bit per-row is the safe first step; 4-bit needs GPTQ/AWQ-style calibration.

## Candidates, ranked

1. **W8 weights** (v7 `aq`): every big matrix as int8 rows + per-row fp32 scale; unpack = 1 PRMT + 1 FADD per
   weight. Floor 2.44 -> ~1.27 ms. If per-stage overhead stays fixed: ~3.2-3.3 ms. Risk: fewer 16-byte loads per lane
   (K/16 per row) worsens the latency-bound GEMV; agreement loss.
2. **Two rows per warp** for short rows (K <= 1344 in W8), so each lane keeps more loads in flight.
3. **TMA bulk producer warp + mbarrier ring** (Muse/KernelWiki warp-specialisation pattern) for the weight stream:
   bytes in flight per SM no longer limited by compute warps' registers. Targets the ~1.9 ms of non-byte overhead.
4. **lm_head**: top-k-free argmax over int8 rows is already in 1; a 4-bit calibrated lm_head would cut another 0.17 ms.
5. **4-bit experts with calibration** (only if 1-3 fall short): the Muse path; needs a calibration pass and a quality gate.

## Iteration 2 (GEMV phase, target < 1 ms of the step)

State: `aqn` 3.222 ms; GEMV phase 1.66 ms at ~1.8 TB/s; W8 GEMV byte floor ~0.95 ms (step floor 1.26 incl. lm_head).

Diagnosis (Little's law): one row in flight per warp (LD2) = 16 warps x ~2.7 KB ~ 43 KB per SM; at loaded DRAM
latency (~2 us) that caps near 1.8-2 TB/s. More in flight per warp failed twice: registers (aqm, 760 B spill) and a
per-lane cp.async smem ring (aqc, +smem trips/syncs, still ~1 row ahead).

Next candidates:
1. `aqp*` TMA bulk L2 prefetch (cp.async.bulk.prefetch.L2): lane 0 requests the warp's next PFD rows (one instruction
   per row; no registers, no smem), plus its first rows of the next GEMV before each barrier. Loads then hit L2.
2. If (1) moves the bottleneck to L2 latency: an mbarrier TMA ring (cp.async.bulk to smem) with 3-7 rows per warp.
3. Imbalance (gemv_max vs mean ~0.33 ms): byte-equal row split per block once the stream is fast.

### Evidence: standalone GEMV bench (eka_gemv_bench.py, logs/gemv_bench_run1.log; weights rotate > 200 MB)

| shape | floor | best | spread over 11 designs |
|---|---|---|---|
| lm_head 692 MB | 233 us | 226-233 us (100% of copy) | 95-103% |
| in_proj 28 MB | 9.4 | 14.6 (64%) | 51-64% |
| expGU 30 MB | 10.2 | 14.3 (71%) | 57-71% |
| out_proj 11 MB | 3.7 | 9.8 (38%) | 30-38% |

Conclusion: the loop design is not the limit (one row per warp in registers is as good as TMA rings, 2-4 rows per
warp, or 32-64 warps/SM). Each GEMV pays a fixed ~5 us (first DRAM round trip + tail drain); x ~200 GEMVs ~ 1 ms.
The megakernel's GEMVs already run at the standalone speed. Remaining lever: overlap each GEMV's ramp with the
previous stage's tail / barrier (cross-barrier prefetch only: `aqb1`, `aqb3`), or fewer, larger GEMV stages.
A GEMV phase under 1 ms at W8 is not reachable by loop design; it needs that overlap or fewer bytes (4-bit).

## Evidence to promote / reject

- ms/step and per-type layer times vs the parent in the same container; agreement; regs/spill from the build line.
- For 2-3: ncu long_scoreboard share must fall.
