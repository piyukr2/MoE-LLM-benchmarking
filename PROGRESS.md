# Progress Tracker

**Timeline: 2-day project.** See `PROJECT_PLAN.md` → "2-Day Schedule" for the hour-by-hour plan
(Day 1 = Milestones 1-2, Day 2 = Milestones 3-5) and the explicit list of cut scope (no second
seed, one pilot per task, cache-aware greedy only, one profiler trace per task, etc.).
Target CU spend: ≤35 on Day 1, ≤35 on Day 2.

## Status Legend
- Not started
- [ ] In progress
- [x] Complete
- [SKIP] Skipped (with reason)
- [BLOCKED] Blocked (with reason)

---

## Experiment Ledger (CU Tracking)

| Date | Phase | GPU Type | CU Before | CU After | CU Used | Wall Time | Notes |
|------|-------|----------|-----------|----------|---------|-----------|-------|
| 2027-01-01 | M1.2 env inspection + M2.4 pilot (5 variants, 200k tok each) | T4 | 70 | 69.5 | 0.5 | ~10 min total across both sessions | Very cheap — T4 CU rate much lower than feared. Locked moe.yaml token_budget=20M/variant, batch_size 16->64 on the strength of this. |
| 2027-01-01 | M2.5 full MoE training (5 variants, 20M tok each) + debug sessions to fix HF Hub push/git push auth | T4 | 69.5 | 65.55 | 3.95 | ~77 min GPU (all 5 variants) + extra CPU-only sessions to push results | All 5 variants trained cleanly on first attempt; only the HF Hub checkpoint push and GitHub results push needed fixing (auth issues), no retraining needed. |
| 2027-01-01 | M3.4 optimizer pilot (4 optimizers, 200k tok each) | T4 | 65.55 | ~65.4 | ~0.15 | ~6.3 min GPU (4 x ~95s) | All 4 optimizers (AdamW, MARS, Lion, Muon) trained stably, no errors. Aggregate tok/s in the print was misleading (dragged down by eval overhead at this tiny scale); real per-step throughput 9,863-11,606 tok/s matched Milestone 2's dense baseline. Locked token_budget=20M/optimizer, batch_size 16->64 in configs/optimizers.yaml. |
| 2027-01-02 | M3.5 full optimizer training (4 optimizers, 20M tok each) | T4 | ~65.4 | ~58.9 (estimated — confirm against Resources panel) | ~6.5 (estimated) | ~129 min GPU (4 x ~32-34 min) + a ~10s aborted first attempt | All 4 completed cleanly on the second attempt (first was manually interrupted after 11 steps, no wasted GPU time). HF Hub checkpoint push hit the same 401 auth issue as Milestone 2 — training unaffected, checkpoints saved locally + backed up to Drive. |

**Total CU Used:** ~11.1 / 70 (estimated; please confirm against the Colab Resources panel)
**CU Remaining:** ~58.9 (estimated)

---

## Milestone 1: Environment & Baseline

| Task | Status | Date | Notes |
|------|--------|------|-------|
| Initialize git repo + structure | [x] | 2027-01-01 | Local repo init; not yet pushed to GitHub remote |
| Create pyproject.toml | [x] | 2027-01-01 | transformers pinned to 5.27.1 (verified cache format) |
| Create config YAMLs | [x] | 2027-01-01 | moe.yaml, optimizers.yaml, decoding.yaml; model sizes verified by param count |
| Write README.md | [x] | 2027-01-01 | |
| Record Python/PyTorch/CUDA versions | [x] | 2027-01-01 | Colab: PyTorch 2.14.1+cu130, transformers 5.27.1 (matches pin) — see docs/environment.md |
| Check GPU type + VRAM | [x] | 2027-01-01 | Tesla T4, 15.64 GB VRAM, CUDA 13.0, driver 580.82.07 |
| Verify `belumind/en-vi-ja-curated-500k-triplets` | [x] | 2027-01-01 | schema + splits confirmed, see docs/environment.md |
| Verify `browndw/human-ai-parallel-corpus` | [x] | 2027-01-01 | no native split; human-text-only decision documented |
| Verify `hamishivi/ROCStories` | [x] | 2027-01-01 | test split = 19,633 examples |
| Verify `EleutherAI/pythia-160m` | [x] | 2027-01-01 | config + cache format (DynamicCache) inspected locally; re-verify on Colab |
| Implement translation dataset loader | [x] | 2027-01-01 | `src/data/datasets.py::load_moe_translation_dataset`; tested end-to-end (892,501 train examples) |
| Implement parallel corpus loader | [x] | 2027-01-01 | `load_optimizer_lm_dataset`; tested end-to-end (90/5/5 split by doc id) |
| Implement ROCStories loader | [x] | 2027-01-01 | `load_rocstories_dataset`; tested end-to-end |
| Train/select multilingual tokenizer | [x] | 2027-01-01 | SentencePiece BPE w/ byte-fallback, tested on real Vi/Ja/En data |
| Implement decoder-only Transformer | [x] | 2027-01-01 | `src/models/transformer.py`, `attention.py`; param counts verified (~16.8M MoE task, ~27.6M optimizer task) |
| Add CPU smoke test | [x] | 2027-01-01 | `tests/test_smoke_cpu.py`, 6/6 passing |
| Verify training pipeline on CPU | [x] | 2027-01-01 | forward/backward pass + causal-mask test passing |

**Milestone 1 Status:** Complete. HF Hub login + write access confirmed via `whoami()` and a
test repo create. CU rate/balance from Colab Resources panel still not reported — get this
before the first full training run and log it in the Experiment Ledger above. Repo pushed to
https://github.com/piyukr2/MoE-LLM-benchmarking.

---

## Milestone 2: Mixture of Experts

| Task | Status | Date | Notes |
|------|--------|------|-------|
| Implement Router (top-k selection) | [x] | 2027-01-01 | `src/models/moe.py::Router` |
| Implement Expert (2-layer MLP) | [x] | 2027-01-01 | `src/models/moe.py::Expert` |
| Implement MoELayer (token dispatch) | [x] | 2027-01-01 | Real dynamic per-expert dispatch via gather/index_add, not masking; verified by test_dispatch_only_routes_to_selected_experts |
| Implement aux loss (top-1 Switch-style) | [x] | 2027-01-01 | Reduces to exact Switch formula at top_k=1 |
| Implement aux loss (top-k compatible) | [x] | 2027-01-01 | Generalized f_e/P_e over T*k assignment slots |
| Implement shared + routed variant | [x] | 2027-01-01 | Shared experts excluded from router + aux loss, verified by test |
| Config 1: Dense baseline | [x] | 2027-01-01 | d_model=384,n_layers=6,d_ff=1536 -> 16,831,488 total params |
| Config 2: MoE Top-1 | [x] | 2027-01-01 | d_ff_expert=384 -> 16,847,616 total params |
| Config 3: MoE Top-2 | [x] | 2027-01-01 | d_ff_expert=384 -> 16,847,616 total params |
| Config 4: Shared + routed | [x] | 2027-01-01 | 1 shared+3 routed, d_ff_expert=384 -> 16,845,312 total params |
| Config 5: Active-param-matched | [x] | 2027-01-01 | d_ff_expert=768 -> 23,934,720 total, active params match dense to 0.03% |
| MoE unit tests | [x] | 2027-01-01 | `tests/test_moe.py` (9 tests) + `tests/test_build.py` (3 tests), all passing |
| Training loop + data packing + metrics | [x] | 2027-01-01 | `src/training/train.py`, `data_utils.py`, `src/evaluation/metrics.py`; tested end-to-end on CPU (dense + MoE variant), loss decreases correctly, tqdm progress bar shown |
| Pilot run + CU estimation | [x] | 2027-01-01 | 200k tok/variant on T4: 8,911-11,655 tok/s, peak mem 902-1,106 MB (of 15.64 GB). Only 0.5 CU used for all of M1+M2 pilot work. Locked token_budget=20M/variant, batch_size 16->64 in configs/moe.yaml. |
| Full training (5 configs) | [x] | 2027-01-01 | All 5 variants, 20M tok each, T4: ~77 min total wall time. See comparison table below. |
| Expert utilization logging | [x] (code) / [x] (run) | 2027-01-01 | `MoEFFN.last_assignment_counts` populated each forward; wired to per-language breakdown via `scripts/analyze_expert_routing.py` |
| Vi/Ja routing analysis | [x] | 2027-01-01 | `scripts/analyze_expert_routing.py`, run on Colab T4 against the trained checkpoints. See routing analysis below. |
| MoE comparison table | [x] | 2027-01-01 | `scripts/analyze_moe_results.py` -> `results/figures/moe_comparison_table.md` |
| Training curve plots | [x] | 2027-01-01 | `results/figures/moe_train_loss_curves.png`, `moe_val_loss_curves.png` |
| Expert heatmaps | [x] | 2027-01-01 | `results/figures/expert_heatmap_<variant>.png` (layer x expert, Vi vs Ja side by side), for all 4 routed variants |
| MoE profiling | [x] | 2027-01-01 | `scripts/profile_moe.py`, run on Colab T4. See profiling results below. |

**Milestone 2 Status:** Complete. Full training (5 variants, 20M tokens each), comparison table plus training/val curves, Vi/Ja per-language routing analysis plus expert heatmaps, and MoE profiling are all done. Only remaining item for Milestone 2 is folding these findings into the final report (Milestone 5).

**Key result:** `moe_matched` (active-param-matched, more total capacity) got the best final
val loss (3.0600), `shared_routed` next best (3.0802) — both beat `dense` (3.0941). The
same-total-params MoE configs (`moe_top1` 3.1743, `moe_top2` 3.1498) underperformed dense —
splitting the same FFN capacity across experts hurt without adding either a shared expert or
extra total capacity. Worth highlighting in the report's Analysis section.

| Variant | Total Params | Final Train Loss | Final Val Loss | Final Val PPL | Avg tok/s | Peak Mem (MB) |
|---|---:|---:|---:|---:|---:|---:|
| dense | 16,831,488 | 3.2547 | 3.0941 | 22.07 | 20,882 | 2,917 |
| moe_top1 | 16,847,616 | 3.3395 | 3.1743 | 23.91 | 25,361 | 2,863 |
| moe_top2 | 16,847,616 | 3.3204 | 3.1498 | 23.33 | 22,512 | 3,082 |
| shared_routed | 16,845,312 | 3.2449 | 3.0802 | 21.76 | 22,968 | 2,970 |
| moe_matched | 23,934,720 | 3.2157 | 3.0600 | 21.33 | 19,064 | 3,330 |

**Vi/Ja routing analysis (Milestone 2.6):** ran each routed variant's trained checkpoint on
2000 Vietnamese-only and 2000 Japanese-only validation examples separately, recording each
MoE layer's per-expert assignment fractions. Quantified language specialization as the total
variation distance (TVD) between the Vi and Ja expert-assignment distributions, averaged
across the 6 layers (0 = identical routing for both languages, 1 = fully disjoint):

| Variant | Avg per-layer TVD (Vi vs Ja) |
|---|---:|
| moe_top1 | 0.244 |
| moe_top2 | 0.170 |
| shared_routed | 0.299 |
| moe_matched | 0.152 |

`shared_routed` shows the strongest language-based specialization (fewer routed experts — 3,
since 1 is always-active/shared — seems to push the router toward sharper per-language splits),
while `moe_matched` (top_k=2, 4 routed experts, most capacity) shows the weakest — more
capacity reduces the pressure to specialize by language. Full per-layer/per-expert fractions:
`results/figures/expert_routing_by_language.json`; heatmaps: `results/figures/expert_heatmap_<variant>.png`;
specialization bar chart: `results/figures/routing_specialization_by_variant.png`.

**MoE profiling (Milestone 2.7):** forward-only and forward+backward timing on fresh (untrained)
weights, T4 GPU, batch_size=64, seq_len=128, 20 timed steps after 5 warmup steps:

| Variant | Fwd-only (ms) | Fwd+Bwd (ms) | Fwd+Bwd tok/s | Fwd+Bwd peak mem (MB) | vs dense |
|---|---:|---:|---:|---:|---:|
| dense | 72.2 | 242.1 | 33,842 | 3,889 | — |
| moe_top1 | 58.4 | 202.4 | 40,468 | 3,683 | -16.4% |
| moe_top2 | 69.4 | 229.4 | 35,715 | 4,050 | -5.2% |
| shared_routed | 66.7 | 224.5 | 36,494 | 3,830 | -7.3% |
| moe_matched | 85.7 | 278.8 | 29,382 | 4,435 | +15.2% |

At this small scale, the thin MoE configs (top1/top2/shared_routed — same total params as
dense, smaller per-expert `d_ff`) are actually *faster* than dense despite the router/dispatch
overhead, because each expert's matmuls are smaller even though extra gather/scatter work is
added — the smaller-matmul savings win out on a GPU this lightly loaded. `moe_matched` (larger
total capacity, d_ff_expert=768) is slower than dense as expected, since its active compute
per token is already matched to dense but it carries the routing overhead on top. This is a
useful counter-example to "MoE is only a training-time speedup" — on a small model/short
sequence regime, well-proportioned sparse configs can also have a modest inference-time edge.

**Known issue (resolved operationally, not in code):** HF Hub checkpoint pushes failed with
401 on every attempt during the full run (token/scope issue) — training was unaffected
(try/except fallback to local checkpoints worked as designed). Local checkpoints +
`results/raw/*.jsonl` were backed up to Drive by the notebook's backup cell, then manually
copied into a fresh clone and pushed to GitHub (needed `git config` identity + a token-based
push URL, since the fresh runtime had neither).

---

## Milestone 3: Optimizers

| Task | Status | Date | Notes |
|------|--------|------|-------|
| Implement AdamW (from scratch) | [x] | 2027-01-01 | verified step-for-step against torch.optim.AdamW on identical gradients |
| Implement variance-reduced variant | [x] | 2027-01-01 | MARS-AdamW (arXiv:2411.10438), STORM-style gradient correction, clipped to unit norm |
| Implement memory-efficient optimizer | [x] | 2027-01-01 | Lion (arXiv:2302.06675), sign-based update, 1 state tensor vs AdamW's 2 |
| Implement matrix-based optimizer | [x] | 2027-01-01 | Muon, Newton-Schulz-orthogonalized momentum for 2D params, AdamW fallback for 1D/embeddings |
| Optimizer unit tests | [x] | 2027-01-01 | tests/test_optimizers.py, 16 tests, all passing |
| Pilot run + CU estimation | [x] | 2027-01-01 | 200k tok/optimizer on T4: real per-step tok/s 9,863-11,606 (aggregate print was lower due to eval overhead at this scale), peak mem 1,869-2,090 MB (of 15.64 GB). ~0.15 CU used. Locked token_budget=20M/optimizer, batch_size 16->64 in configs/optimizers.yaml. |
| Full training (4 optimizers) | [x] | 2027-01-02 | 20M tokens/optimizer on T4, ~33 min each (~2.1h total). First attempt was interrupted (KeyboardInterrupt) after 11 steps; re-run completed cleanly. |
| Val loss vs tokens plot | [x] | 2027-01-02 | results/figures/optimizer_val_loss_curves.png |
| Test BLEU vs tokens plot | [x] (code) | 2027-01-02 | Wired via src/evaluation/metrics.py's make_continuation_bleu_fn + a minimal no-cache greedy decode helper: since the corpus is plain English text (not translation), BLEU is measured as a continuation-quality proxy — split each held-out test block into a prompt + reference continuation, greedily generate the continuation, score vs. reference with corpus BLEU. 5 tests added (tests/test_metrics.py). Not yet re-run on Colab — needs a full-run repeat to get real test_bleu-vs-tokens values and the plot. |
| Optimizer comparison table | [x] | 2027-01-02 | results/figures/optimizer_comparison_table.md, built by scripts/analyze_optimizer_results.py |
| Optimizer profiling | [x] (code) | 2027-01-02 | scripts/profile_optimizers.py, mirrors profile_moe.py: per-step time split into forward/backward/optimizer-update, plus peak memory, for all 4 optimizers on the same dense model/batch/seq_len. Dry-run tested on CPU only — not yet re-run on Colab GPU for real numbers. |

**Milestone 3 Status:** Core implementation done locally on CPU. All 4 optimizers dry-run tested end to end with real (subsetted) data via scripts/train_optimizer.py. Category mapping follows "Fantastic Pretraining Optimizers and Where to Find Them" (Wen, Hall, Ma, Liang, arXiv:2509.02046), confirmed via web search: scalar-based (AdamW, variance-reduced, memory-efficient) vs matrix-based (Muon, Soap, Kron). See src/optimizers/custom_optimizers.py module docstring for exact references and implementation choices. Pilot run on Colab T4 (notebooks/03_optimizer_pilot.ipynb) confirmed all 4 train stably; token_budget locked at 20M tokens/optimizer, batch_size raised to 64.

Full training run (notebooks/04_optimizer_full_training.ipynb) completed on 2027-01-02, all 4 optimizers to 20M tokens. Final val losses: **AdamW 5.098** (best) < MARS 5.150 < Muon 5.240 < **Lion 5.575** (worst). This is a reversal from the 200k-token pilot, where Muon looked best — with more training, AdamW's simpler update caught up and overtook. Throughput was consistent across optimizers (9,873-10,977 tok/s at batch_size=64), peak memory 6.6-6.8 GB of 15.64 GB available. HF Hub checkpoint push hit the same 401 auth issue seen in Milestone 2 (not a code bug — training unaffected, checkpoints saved locally + backed up to Drive).

BLEU eval is now wired in (scripts/train_optimizer.py builds a continuation-BLEU closure from the test split and passes it to train_model) and scripts/profile_optimizers.py is written, both unit/dry-run tested locally (39/39 tests pass). Next: re-run the full training on Colab GPU (same notebook, now produces test_bleu in optimizer_train_log_eval.jsonl) to get real BLEU-vs-tokens numbers and plot them, and run scripts/profile_optimizers.py on the T4 for real profiling numbers (the dry run above used CPU + a tiny batch, just to validate the script, not for real results).

---

## Milestone 4: Decoding Strategies

| Task | Status | Date | Notes |
|------|--------|------|-------|
| Load Pythia-160M + record revision | Not started | | |
| Inspect forward signature + cache format | Not started | | |
| Pin transformers version | Not started | | |
| Load ROCStories dataset | Not started | | |
| Implement greedy decoding | Not started | | |
| Implement top-k sampling | Not started | | |
| Implement top-p sampling | Not started | | |
| Implement beam search (widths 1,2,4) | Not started | | |
| Implement KV-cache prefill | Not started | | |
| Implement cached generation loop | Not started | | |
| Cache-aware greedy | Not started | | |
| Cache-aware top-k/top-p | Not started | | |
| Cached vs uncached correctness tests | Not started | | |
| Evaluate on 1000+ ROCStories | Not started | | |
| KV-cache benchmark (multiple prompt lengths) | Not started | | |
| Decoding comparison table | Not started | | |
| Generation examples | Not started | | |
| Inference profiling | Not started | | |

**Milestone 4 Status:** Not started

---

## Milestone 5: Reproducibility & Report

| Task | Status | Date | Notes |
|------|--------|------|-------|
| Verify all configs saved | Not started | | |
| Re-generate plots from raw data | Not started | | |
| Test README commands | Not started | | |
| Write report: Introduction | Not started | | |
| Write report: Implementation | Not started | | |
| Write report: Experimental setup | Not started | | |
| Write report: Results (tables + plots) | Not started | | |
| Write report: Analysis | Not started | | |
| Write report: Limitations | Not started | | |
| Write report: Reproduction instructions | Not started | | |
| Final cleanup (no large files in git) | Not started | | |
| Verify Drive backup | Not started | | |

**Milestone 5 Status:** Not started

---

## Decisions Log

| Date | Decision | Rationale |
|------|----------|-----------|
| — | — | No decisions made yet |

---

## Issues & Blockers

| Date | Issue | Resolution | Status |
|------|-------|------------|--------|
| 2027-01-01 | HF Hub checkpoint push failed with 401 "Invalid username or password" on every attempt during M2.5 full training | Not fixed in code — training's try/except fallback to local checkpoints worked as designed, no data lost. Root cause: read-only or stale token used in `login()`. Fix for next run: generate a Write-role token at huggingface.co/settings/tokens and pass it explicitly via `login(token=...)`. | [BLOCKED] (operational, not code) |
| 2027-01-01 | `git push` of results/raw JSONL logs failed repeatedly across several attempts: wrong directory nesting, empty results/raw in fresh clones (empty dirs aren't tracked by git), no git identity configured, and a literal `<TOKEN>` placeholder run as shell redirection syntax | Resolved: `mkdir -p results/raw` before copying from Drive, `git config user.name/email` set explicitly, pushed via `https://{TOKEN}@github.com/...` with a real PAT substituted in | [x] Resolved |
| 2027-01-02 | Same HF Hub 401 recurred during M3.5 full optimizer training (still unfixed — the suggested Write-role `login(token=...)` fix above was not applied before this run) | Still not fixed in code; training unaffected again (local + Drive fallback). If it keeps recurring, apply the fix noted in the row above before the Milestone 4 decoding runs. | [BLOCKED] (operational, not code) |
| 2027-01-02 | First attempt at the M3.5 full training run was interrupted (KeyboardInterrupt) after only 11/2441 steps for `adamw` | Not a bug — cell was stopped manually or the runtime was interrupted. Re-ran the training cell to completion on the second attempt; negligible GPU time wasted (~10s). | [x] Resolved |

---

## Notes

- All GPU experiments require CU ledger entry before and after
- Token budgets will be set after pilot runs (Milestone 2.4 and 3.3)
- Specific optimizer algorithms (categories 2-4) to be chosen after reviewing the "Fantastic Pretraining Optimizers" paper
