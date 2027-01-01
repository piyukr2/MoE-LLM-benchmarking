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
| — | — | — | — | — | — | — | No experiments run yet |

**Total CU Used:** 0 / 70
**CU Remaining:** 70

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

**Milestone 1 Status:** Complete except: (1) CU rate/balance from Colab Resources panel not yet
reported — needed for the ledger below before any training run; (2) HF Hub login not yet
explicitly confirmed successful (notebook cell ran but captured no output). Repo pushed to
https://github.com/piyukr2/MoE-LLM-benchmarking.

---

## Milestone 2: Mixture of Experts

| Task | Status | Date | Notes |
|------|--------|------|-------|
| Implement Router (top-k selection) | Not started | | |
| Implement Expert (2-layer MLP) | Not started | | |
| Implement MoELayer (token dispatch) | Not started | | |
| Implement aux loss (top-1 Switch-style) | Not started | | |
| Implement aux loss (top-k compatible) | Not started | | |
| Implement shared + routed variant | Not started | | |
| Config 1: Dense baseline | Not started | | |
| Config 2: MoE Top-1 | Not started | | |
| Config 3: MoE Top-2 | Not started | | |
| Config 4: Shared + routed | Not started | | |
| Config 5: Active-param-matched | Not started | | |
| MoE unit tests | Not started | | |
| Pilot run + CU estimation | Not started | | |
| Full training (5 configs) | Not started | | |
| Expert utilization logging | Not started | | |
| Vi/Ja routing analysis | Not started | | |
| MoE comparison table | Not started | | |
| Training curve plots | Not started | | |
| Expert heatmaps | Not started | | |
| MoE profiling | Not started | | |

**Milestone 2 Status:** Not started

---

## Milestone 3: Optimizers

| Task | Status | Date | Notes |
|------|--------|------|-------|
| Implement AdamW (from scratch) | Not started | | |
| Implement variance-reduced variant | Not started | | Algorithm TBD |
| Implement memory-efficient optimizer | Not started | | Algorithm TBD |
| Implement matrix-based optimizer | Not started | | Algorithm TBD |
| Optimizer unit tests | Not started | | |
| Pilot run + CU estimation | Not started | | |
| Full training (4 optimizers) | Not started | | |
| Val loss vs tokens plot | Not started | | |
| Test BLEU vs tokens plot | Not started | | |
| Optimizer comparison table | Not started | | |
| Optimizer profiling | Not started | | |

**Milestone 3 Status:** Not started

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
| — | — | — | — |

---

## Notes

- All GPU experiments require CU ledger entry before and after
- Token budgets will be set after pilot runs (Milestone 2.4 and 3.3)
- Specific optimizer algorithms (categories 2-4) to be chosen after reviewing the "Fantastic Pretraining Optimizers" paper
