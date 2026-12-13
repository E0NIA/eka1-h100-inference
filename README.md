# EKA-1 batch-1 inference on one H100: custom CUDA engines vs vLLM

Hand-written CUDA engines for [soketlabs/EKA-1](https://huggingface.co/soketlabs/EKA-1) at **batch size 1**
(single-user latency), compared with vLLM on the same GPU.

EKA-1 is a 52-layer hybrid model: 23 Mamba-2 layers, 23 latent-MoE layers (128 experts, top-6), 6 MLA attention
layers, a 256k vocabulary and one MTP (multi-token prediction) head. General-purpose servers leave a lot of time on
the table for a model this irregular at batch 1. Every token streams several GB of weights through ~200 small
matrix-vector products, so the time goes to per-kernel ramp-up and synchronisation, not to arithmetic.

> Status: research code, in progress. Numbers come from Modal H100 80 GB containers. Modal H100 memory bandwidth varies
> by up to ~35% between containers, so only numbers measured in the same container are directly comparable
> (each table says where that matters).

## Results (H100, batch 1, greedy, 1,024 generated tokens)

### Baselines: vLLM 0.31.0 with the official EKA patch

| System | SPEED-Bench | Random 1K/1K |
|---|---|---|
| vLLM bf16 | 4.42 ms/token (226 tok/s) | 4.51 ms/token (222 tok/s) |
| vLLM, int8 experts | 4.08 ms/token (245 tok/s) | - |
| vLLM + EKA's MTP head (our draft model, 1 token) | 3.33 ms/token (301 tok/s), 80.3% accepted | 3.04 ms/token (329 tok/s), 96.5% accepted |

The official vLLM patch does not use the MTP head. `scripts/eka_v1_mtp.py` adds it as a vLLM `method="mtp"` draft model.

### Engine 1: single persistent megakernel (W8 weights)

| Engine | SPEED-Bench | Random 1K/1K |
|---|---|---|
| Megakernel v7 (`aqn`), 1 token per pass | 3.23 ms/token (310 tok/s) | 3.22 ms/token |
| Megakernel v8 + MTP speculative decoding * | 2.63 ms/token (381 tok/s), 1.78 tokens/pass, 78.4% accepted | 2.46 ms/token (407 tok/s), 97.9% accepted |

### Engine 2: per-stage kernels in a CUDA Graph (W8 weights, no register spills)

| Stage | ms/token | tok/s | Top-1 agreement with bf16 |
|---|---|---|---|
| Stage 1 (fused stages) | 2.778 | 360 | - |
| Stage 2 | 2.514 | 398 | - |
| Stage 2.5 (fused shared-expert + latent L2) | 2.484 | 402 | 96.2% |
| Stage 3, centroid lm_head (5% of rows) | 2.286 | 437 | 91.3% |
| Stage 3, int4 routed experts + centroid lm_head | 2.239 | 447 | 89.0% |

Speculative decoding on the graph engine (EAGLE-3-style drafter, adaptive 1-4 token verify). All rows are from one
container, which ran slower than average: its no-spec baseline was 2.93 ms/token. *

| Variant | Prompts | tok/s | ms/token | tokens/pass | accepted | vs no-spec |
|---|---|---|---|---|---|---|
| No spec, W8 lm_head | 8 | 341 | 2.931 | 1.00 | - | 1.00x |
| Spec, exact lm_head | 16 | 405 | 2.467 | 1.79 | 77.3% | 1.19x |
| Spec, centroid lm_head (5%) | 16 | 438 | 2.281 | 1.80 | 78.0% | 1.28x |
| Spec, centroid lm_head (10%) | 8 | 450 | 2.224 | 1.84 | 82.2% | 1.32x |

\* **Not yet verified as lossless.** Speculative decoding should reproduce plain greedy output. Ours diverges from
greedy early: 49.6% positional match over 2 x 256 tokens. That can come from int8 rounding differing between 1-token
and multi-token passes, or from a rollback bug in the 3-4 token path. Until that is settled, treat the speculative
numbers as upper bounds.

### Accuracy of the int8 (W8) weights

Teacher-forced top-1 agreement with vLLM bf16 on SPEED-Bench prompts: W8 engine 96.6%, our bf16 kernels 97.0%, vLLM
int8 experts 97.3%.

## What did not work (also worth knowing)

Every attempt, with its hypothesis, prediction and outcome, is in [`docs/experiment_log.jsonl`](docs/experiment_log.jsonl). Highlights:

- **Programmatic Dependent Launch** (Hopper PDL) across the CUDA Graph: +57 us/token with launch overlap alone. With
  L2 weight prefetch it was 24 us faster but produced wrong tokens. Nsight shows the kernel times already add up to the
  graph time, so there are no gaps between nodes to recover.
- **TMA / hybrid load rings** in the megakernel: they shrink L1 and lose.
- **Fewer register spills** in the megakernel (482 -> ~250 bytes): no speed change.
- **Equalising bytes per block:** 2% slower. Shared bandwidth hides block imbalance.
- **Isolated per-layer timings** read 10-15% fast on H100's 50 MB L2. Only timings inside the full launch count.

## Repository layout

Everything is in `scripts/`, flat, because scripts mount their neighbours by file name.

| Area | Files |
|---|---|
| vLLM baselines | `eka_vllm_bench.py`, `eka_speedbench.py`, `eka_sb_refs.py`, `eka_vllm_quant.py` |
| vLLM + MTP | `eka_v1_mtp.py` (draft model), `eka_mtp_bench.py` |
| Studies | `eka_ceiling.py`, `eka_spec_analysis.py`, `eka_quant_lmhead.py`, `eka_expert_overlap.py`, `eka_lmhead_centroid.py`, `eka_mtp_centroid.py`, `eka_gemv_bench*.py` |
| Megakernel | `eka_mk_v4.py` ... `eka_mk_v7.py`, `eka_mk_v8.py` (multi-token + MTP spec), `eka_mk_full.py`, `eka_mk_layers.py`, `eka_mk_mamba.py` |
| CUDA-graph engine | `eka_nospec_graph.py`, `eka_stage1.py`, `eka_nospec_stage2.py`, `eka_stage2a.py`, `eka_stage2b.py`, `eka_nospec_stage25.py`, `eka_nospec_stage3.py`, `eka_nospec_stage3_cenfix.py`, `eka_stage2c_spec.py`, `eka_stage3_spec.py`, plus the `*_opt` / `*_retry` / sweep scripts |
| Profiling tools | `eka_v8_spills.py`, `eka_s1_spills.py`, `eka_s3_regs.py` (CPU-only ptxas reports), `eka_nsys_compare.py` |
| Experiments | `eka_nospec_stage25_pdl.py` (PDL A/B) |

`logs/` holds the raw output of the runs behind the numbers above. `docs/` holds the experiment log and design notes.

## Running

Every script is a [Modal](https://modal.com) app; nothing runs on the local machine.

```bash
pip install modal && modal setup
modal run scripts/eka_vllm_bench.py        # first run downloads EKA-1 into the Modal volume "eka1" (/vol/repo)
modal run scripts/eka_mk_v7.py             # megakernel
modal run scripts/eka_nospec_stage25.py    # CUDA-graph engine, Stage 2.5
modal run scripts/eka_stage3_spec.py       # speculative engine (add --diag for per-stage timings)
```

Each script's docstring states what it measures and its flags. Scripts that reference SPEED-Bench prompts expect
`/vol/out/eka_sb_refs16.json`, which `eka_sb_refs.py` writes.

## Acknowledgements

- [Soket Labs](https://huggingface.co/soketlabs/EKA-1) for EKA-1 and its vLLM patch. The vLLM baselines use their
  patch as published, and `scripts/eka_v1_mtp.py` builds on the patch's own model classes.
- [SPEED-Bench](https://huggingface.co/datasets/nvidia/SPEED-Bench) prompts were used for the decode benchmarks.

## License

Code: Apache-2.0 (see `LICENSE`). EKA-1's weights are published by Soket Labs under Apache-2.0 and are not included here.
