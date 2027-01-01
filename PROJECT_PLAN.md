# Project Plan: LLM Training & Inference Benchmarking

## Overview

Implement and benchmark three areas of modern LLM design on Google Colab (70 CU budget):
1. **Mixture of Experts (MoE)** — 5 FFN variants on a translation task
2. **Optimizers** — 4 custom optimizer implementations compared on LM training
3. **Decoding Strategies** — 4 decoding algorithms + KV-cache on Pythia-160M

All code lives in a GitHub repo. Large files (checkpoints, tokenizers, raw results) go to Google Drive.

**Timeline constraint: this project must be completed in 2 days.** This compresses the original
19-day milestone plan drastically. See the [2-Day Schedule](#2-day-schedule) section below for the
hour-by-hour plan and the cuts required to make this realistic. The milestone sections further down
still describe *what* needs to be built, but the day ranges in their headings now refer to this
2-day schedule, not the original estimate.

---

## 2-Day Schedule

**Reality check:** 19 days of planned work compressed into 2 days means heavy parallelization
(write code for the next stage while the current GPU run executes) and cutting every piece of
scope the spec marks as optional. No slack for hyperparameter exploration, multiple pilot
iterations, or second-seed reruns.

### Day 1 — Setup + MoE (Milestones 1 & 2)

| Time block | Work | GPU? |
|---|---|---|
| Hours 0–2 | Repo scaffold, `pyproject.toml`, configs, data loaders, tokenizer training, base Transformer, CPU smoke test | No |
| Hours 2–3 | Push to GitHub, open Colab, environment inspection (GPU type/VRAM, CU rate), dataset/checkpoint verification | GPU connect, minimal compute |
| Hours 3–4 | Implement MoE router/expert/dispatch + aux loss (can be written locally while waiting on Colab I/O); unit tests on CPU | No |
| Hours 4–5 | **Single combined pilot**: dense baseline, ~100–200 steps, measure tokens/sec + peak memory; extrapolate CU cost for all 5 configs; lock token budget | GPU |
| Hours 5–9 | Full training runs, all 5 FFN configs, back-to-back in one session if possible; checkpoint to Drive periodically | GPU |
| Hours 9–10 | Expert-utilization logging, comparison table, training curves, Vi/Ja heatmaps; one profiler trace (dense vs one MoE variant) for the "sparse ≠ faster" point | Minimal GPU |

**Day 1 target CU spend: ≤35** (setup+pilot ~7, MoE training+profiling ~28). Check the ledger at
the end of Day 1 — if over 35, shrink Day 2's token budgets accordingly.

### Day 2 — Optimizers + Decoding + Report (Milestones 3, 4 & 5)

| Time block | Work | GPU? |
|---|---|---|
| Hours 0–1 | Implement 4 custom optimizers (can be drafted/unit-tested on CPU before connecting) | No |
| Hours 1–2 | **Single combined pilot**: ~100 steps with each optimizer, check stability, lock token budget | GPU |
| Hours 2–5 | Full training runs, all 4 optimizers, same token budget, back-to-back | GPU |
| Hours 5–5.5 | Val loss / BLEU vs tokens plots, comparison table, one profiling pass (step-time breakdown) | Minimal GPU |
| Hours 5.5–6.5 | Decoding: load Pythia-160M, implement greedy/top-k/top-p/beam(1,2,4), KV-cache prefill+generation loop, correctness tests | GPU (model is pretrained — cheap) |
| Hours 6.5–7.5 | Evaluate on 1,000+ ROCStories examples; KV-cache cached-vs-uncached benchmark (2–3 prompt lengths) | GPU |
| Hours 7.5–8.5 | Generate all final plots/tables from raw CSV/JSONL; copy everything to Drive; clean up repo (no large files in git) | No |
| Hours 8.5–10 | Write the report (intro, implementation, setup, results, analysis, limitations, repro instructions); final README pass | No |

**Day 2 target CU spend: ≤35** (optimizers ~25, decoding+cache ~7, final profiling/contingency ~3).

### What gets cut to make 2 days realistic

Per the spec's own priority rule ("prioritize completing one fair, controlled comparison for each
of the three tasks over repeating runs or adding optional features"), the following are explicitly
**out of scope** for the 2-day version unless time remains:
- Second-seed reruns of any comparison (spec allows single-seed; state this explicitly in the report)
- Multiple pilot iterations per task — one pilot per task, sized conservatively
- Extensive `torch.profiler` traces — one representative trace per task, not per configuration
- Cache-aware top-k/top-p (only cache-aware **greedy** is required; add top-k/top-p only if Day 2
  hours 6.5–7.5 finishes early)
- Any hyperparameter sweep beyond the single documented default configuration per task
- Sophia or any bonus optimizer

If a GPU run is clearly going to blow the day's CU budget partway through, stop it, record it as
a partial/failed run in the ledger with a reason, and reduce the token budget for the remaining
configs in that comparison rather than letting one comparison consume the whole day's allowance.

---

## Workflow

```
Local/Claude Code  -->  GitHub  -->  Colab (git pull)
                                       |
                                       v
                                  Google Drive (checkpoints, results, large files)
```

- Edit and commit code locally, push to GitHub
- On Colab: `git clone` / `git pull` the repo, install deps, run experiments
- Save checkpoints + large outputs to Google Drive (`/content/drive/MyDrive/MoE_project/`)
- Copy final plots/CSVs back to repo for the report

---

## Compute Budget (70 CU)

| Phase | CU Allocation | Notes |
|---|---:|---|
| Environment setup, debugging, pilots | 7 | No-GPU where possible |
| Task 1: MoE (5 configs) | 24 | ~4.8 CU per config |
| Task 2: Optimizers (4 configs) | 21 | ~5.25 CU per config |
| Task 3: Decoding + KV-cache | 7 | Uses pretrained Pythia-160M |
| Profiling & reruns | 7 | Selected configs only |
| Contingency | 4 | Emergency buffer |
| **Total** | **70** | |

**Critical rule:** Before every GPU run, check CU balance in Colab Resources panel. Record CU before/after in the experiment ledger. Revise token budgets downward if actual CU rate is higher than expected.

---

## Repository Structure

```
llm-training-inference-benchmarks/
├── README.md
├── pyproject.toml
├── configs/
│   ├── moe.yaml
│   ├── optimizers.yaml
│   └── decoding.yaml
├── src/
│   ├── models/
│   │   ├── transformer.py      # Decoder-only transformer
│   │   ├── attention.py        # Causal self-attention
│   │   └── moe.py              # MoE routing, experts, aux loss
│   ├── data/
│   │   ├── datasets.py         # Dataset loaders for all 3 tasks
│   │   └── tokenizer.py        # Tokenizer training/loading
│   ├── optimizers/
│   │   └── custom_optimizers.py # 4 custom optimizer implementations
│   ├── decoding/
│   │   ├── strategies.py       # Greedy, top-k, top-p, beam search
│   │   └── cache_utils.py      # KV-cache management
│   ├── training/
│   │   └── train.py            # Training loop (shared)
│   ├── evaluation/
│   │   └── metrics.py          # Loss, perplexity, BLEU
│   └── profiling/
│       └── benchmarks.py       # Timing, memory measurement utils
├── scripts/
│   ├── train_moe.py
│   ├── train_optimizer.py
│   ├── evaluate_decoding.py
│   └── run_benchmarks.py
├── notebooks/
│   ├── 00_setup.ipynb          # Environment check, dataset verification
│   ├── 01_pilot.ipynb          # Pilot runs for CU estimation
│   ├── 02_moe_training.ipynb   # MoE experiment runs
│   ├── 03_optimizer_training.ipynb
│   ├── 04_decoding_eval.ipynb
│   └── 05_profiling.ipynb
├── tests/
│   ├── test_moe.py
│   ├── test_optimizers.py
│   ├── test_decoding.py
│   └── test_smoke_cpu.py
├── results/
│   ├── raw/                    # CSVs, JSONLs (small ones in git)
│   └── figures/                # Generated plots
└── docs/
    ├── environment.md
    └── experiment_ledger.md    # CU tracking
```

---

## Milestone 1: Environment & Baseline (Day 1, hours 0-3)

### 1.1 Repository setup
- [ ] Initialize git repo with the structure above
- [ ] Create `pyproject.toml` with dependencies (torch, transformers, datasets, sentencepiece, sacrebleu, pyyaml, matplotlib, pandas)
- [ ] Create config YAML files with default hyperparameters
- [ ] Write `README.md` with setup instructions

### 1.2 Environment inspection (Colab — CPU first)
- [ ] Record Python, PyTorch, CUDA versions
- [ ] Check GPU name, VRAM when GPU runtime is used
- [ ] Verify dataset access:
  - `belumind/en-vi-ja-curated-500k-triplets` — check schema, splits, sample data
  - `browndw/human-ai-parallel-corpus` — check schema, splits
  - `hamishivi/ROCStories` — check schema, splits
- [ ] Verify `EleutherAI/pythia-160m` checkpoint loads

### 1.3 Data pipeline
- [ ] Implement dataset loader for translation triplets (Vi->En, Ja->En)
- [ ] Implement dataset loader for human-AI parallel corpus
- [ ] Implement ROCStories loader
- [ ] Train or select multilingual tokenizer for Task 1 (Vietnamese + Japanese + English)
- [ ] Select/use tokenizer for Task 2
- [ ] Document filtering criteria for malformed/long examples

### 1.4 Model baseline
- [ ] Implement decoder-only Transformer:
  - Token + positional embeddings (RoPE or learned)
  - Causal self-attention
  - Dense FFN (baseline)
  - RMSNorm or LayerNorm
  - LM head
- [ ] Target ~10-30M parameters initially
- [ ] Add CPU smoke test
- [ ] Run 1 short training step on CPU to verify pipeline

---

## Milestone 2: Mixture of Experts (Day 1, hours 3-10)

### 2.1 MoE implementation
- [ ] Implement `Router` class: token scores -> top-k selection -> routing weights
- [ ] Implement `Expert` class: standard 2-layer MLP
- [ ] Implement `MoELayer` class with actual token dispatch (not multiply-by-zero masking)
- [ ] Implement Switch-style load-balancing auxiliary loss (top-1)
- [ ] Implement compatible load-balancing loss for top-k
- [ ] Implement shared + routed expert variant (aux loss over routed experts only)

### 2.2 Five FFN configurations
- [ ] Config 1: Dense baseline (standard MLP)
- [ ] Config 2: MoE Top-1 (4 experts, 1 active)
- [ ] Config 3: MoE Top-2 (4 experts, 2 active)
- [ ] Config 4: Shared + routed (1 shared + 3 routed, top-1 routing, 2 active total)
- [ ] Config 5: Active-param-matched MoE Top-2 (4 experts, 2 active, ~same active params as dense)
- [ ] Calculate and report total params + active params for each

### 2.3 Testing
- [ ] Unit test: router produces valid top-k selections and weights
- [ ] Unit test: aux loss reduces with balanced routing
- [ ] Unit test: only selected experts process tokens (verify dispatch)
- [ ] Unit test: parameter counts match expectations

### 2.4 Pilot run (Colab GPU — first GPU usage)
- [ ] Record GPU type, VRAM, CU rate
- [ ] Train dense baseline for ~100 steps, measure time/memory
- [ ] Estimate full-run CU cost for all 5 configs
- [ ] Decide final token budget (same for all 5)
- [ ] **Record in experiment ledger**

### 2.5 Full training runs
- [ ] Train all 5 configs with identical: data split, tokenizer, token budget, eval schedule
- [ ] Log per-step: train loss, LM loss, aux loss, learning rate
- [ ] Evaluate at intervals: val loss, val perplexity, BLEU
- [ ] Log expert utilization: per-expert token counts, avg router probs
- [ ] Log separately for Vi and Ja inputs where applicable
- [ ] Save checkpoints to Google Drive

### 2.6 Analysis & plots
- [ ] Table: 5 configs x (val loss, perplexity, BLEU, total params, active params, train time, tokens/sec, peak memory)
- [ ] Training curves: loss vs tokens for all 5 configs
- [ ] Expert utilization heatmaps: Vi vs Ja inputs
- [ ] Expert token count bar charts
- [ ] Router probability distributions

### 2.7 MoE profiling
- [ ] Profile forward pass time (same batch/seq for all 5)
- [ ] Profile forward + backward time
- [ ] Measure tokens/sec and peak GPU memory
- [ ] Measure router/dispatch overhead if separable
- [ ] Write analysis: why sparse MoE may not be faster at small scale

---

## Milestone 3: Optimizers (Day 2, hours 0-5.5)

### 3.1 Optimizer implementations
Choose one from each category per the "Fantastic Pretraining Optimizers" paper:
- [ ] **Category 1 — AdamW:** Implement from scratch (momentum + adaptive LR + weight decay)
- [ ] **Category 2 — Variance-reduced AdamW variant:** e.g., Adan or StableAdamW — implement update rule
- [ ] **Category 3 — Memory-efficient:** e.g., Adafactor or GaLore — implement update rule
- [ ] **Category 4 — Matrix-based:** e.g., Shampoo (simplified) or SOAP — implement update rule
- [ ] Document chosen algorithms with paper references

### 3.2 Testing
- [ ] Unit test: each optimizer updates parameters correctly on a toy function
- [ ] Unit test: weight decay applied correctly
- [ ] Unit test: optimizer state shapes are correct
- [ ] Smoke test: train 10 steps on CPU with each optimizer

### 3.3 Pilot run
- [ ] Train dense model 100 steps with each optimizer
- [ ] Check numerical stability
- [ ] Estimate full-run CU cost
- [ ] Decide token budget (same for all 4)

### 3.4 Full training runs
- [ ] Same model architecture, init, data order, token budget for all 4
- [ ] Log: train loss, val loss at same token intervals
- [ ] Evaluate: test BLEU at same intervals
- [ ] Log: step time, tokens/sec, peak memory

### 3.5 Analysis & plots
- [ ] Val loss vs tokens seen (4 curves)
- [ ] Test BLEU vs tokens seen (4 curves)
- [ ] Table: final val loss, test BLEU, train time, tokens/sec, peak memory, time/step
- [ ] Discussion of trade-offs

### 3.6 Optimizer profiling
- [ ] Profile representative steps: forward, backward, optimizer update time
- [ ] Measure peak memory per optimizer
- [ ] Compare step time across optimizers

---

## Milestone 4: Decoding Strategies (Day 2, hours 5.5-7.5)

### 4.1 Load pretrained model
- [ ] Load `EleutherAI/pythia-160m` — record exact revision
- [ ] Inspect forward signature and cache format
- [ ] Pin transformers version in dependencies
- [ ] Load ROCStories dataset — record split info

### 4.2 Decoding implementations (no `model.generate()`)
- [ ] Greedy decoding
- [ ] Top-k sampling (configurable k)
- [ ] Top-p / nucleus sampling (configurable p)
- [ ] Beam search (widths 1, 2, 4) with proper EOS handling
- [ ] Fixed random seeds for sampling methods

### 4.3 KV-cache implementation
- [ ] Implement prefill pass to get initial cache
- [ ] Implement cached generation loop (pass only new token + past_key_values)
- [ ] Cache-aware greedy decoding (required)
- [SKIP by default] Extend to top-k and top-p — only if Day 2 hours 6.5-7.5 finish early
- [ ] Document beam search cache status: uncached path only, clearly documented (cache reordering
      for beam search is not required by the spec and is cut for time)
- [ ] Keep uncached path as baseline

### 4.4 Correctness tests
- [ ] Compare cached vs uncached logits at each step (numerical tolerance)
- [ ] Verify greedy cached == greedy uncached token sequences
- [ ] Test cache growth / sequence length tracking
- [ ] Test beam search cache reordering (if implemented)

### 4.5 Evaluation (1000+ ROCStories examples)
- [ ] Run all decoding methods on test set
- [ ] Compute: perplexity (where meaningful), ROCStories metric, avg generated length
- [ ] Collect generation examples for qualitative comparison
- [ ] Measure: generation time, tokens/sec, peak memory
- [ ] Beam search: runtime for widths 1, 2, 4

### 4.6 KV-cache benchmark
- [ ] Compare cached vs uncached greedy on representative subset
- [ ] Multiple prompt lengths
- [ ] Measure: total generation time, time to first token, avg inter-token latency, tokens/sec, peak memory

### 4.7 Inference profiling
- [ ] Profile decoding time (same model, inputs, max gen length, hardware)
- [ ] Report tokens/sec for each method
- [ ] Discuss beam width vs runtime (time complexity analysis)

---

## Milestone 5: Reproducibility & Report (Day 2, hours 7.5-10)

### 5.1 Reproducibility
- [ ] Verify all configs are saved with results
- [ ] Re-generate plots from raw CSV/JSONL files
- [ ] Test README commands in clean environment
- [ ] Ensure every number in report traces to a result file

### 5.2 Final report sections
- [ ] Introduction: what's compared and why
- [ ] Implementation: model, MoE variants, optimizers, decoding algorithms
- [ ] Experimental setup: datasets, preprocessing, model sizes, hardware, budgets, metrics
- [ ] Results: tables + plots
  - Table: 5 FFN/MoE variants comparison
  - Expert utilization heatmaps (Vi vs Ja)
  - Val loss + BLEU plots for optimizer comparison
  - Optimizer time/memory table
  - Decoding comparison table (greedy, top-k, top-p, beam 1/2/4)
  - KV-cache benchmark table
- [ ] Analysis: trade-offs, cases where theory != practice
- [ ] Limitations: compute limits, small model, single seed, any skipped experiments
- [ ] Reproduction instructions

### 5.3 Final cleanup
- [ ] Ensure no large files in git (checkpoints, datasets, traces)
- [ ] Verify Google Drive has all persistent artifacts
- [ ] Final README review

---

## Checkpointing Strategy

**Checkpoints are saved frequently during training and pushed to the Hugging Face Hub**, not
just Google Drive. This is the primary persistent store for model weights; Drive is a secondary
backup for checkpoints plus the only store for non-checkpoint large files (profiler traces, etc).

- Each training run (per MoE config, per optimizer) gets its own HF Hub model repo, e.g.
  `<username>/moe-dense-baseline`, `<username>/moe-top1`, `<username>/optimizer-adamw`, etc.
- Checkpoint on the same interval as `checkpoint_interval_steps` in the config (currently 200
  steps — revise after the pilot run if that is too frequent/infrequent given the token budget).
- Requires `huggingface-cli login` or an `HF_TOKEN` secret configured in the Colab session before
  any training run starts (check this during Milestone 1.2 environment setup).
- Keep a local copy during the run as a fallback in case an upload fails or is rate-limited; don't
  block training on a slow upload — push asynchronously or at checkpoint boundaries only.
- Large checkpoint files are never committed to the git repo (unchanged rule) — only configs,
  code, small CSV/JSONL logs, and plots go to GitHub.
- If a runtime is interrupted, resume from the latest checkpoint pulled from the HF Hub repo
  rather than restarting the run.

## Google Drive Layout

```
/content/drive/MyDrive/MoE_project/
├── checkpoints/          # Backup copies only — primary store is the Hugging Face Hub (see
│                         # "Checkpointing Strategy" above); kept here in case of upload failure
│   ├── moe/
│   └── optimizers/
├── tokenizer/            # Trained tokenizer files
├── results/
│   ├── raw/              # All CSV/JSONL logs
│   └── figures/          # All generated plots
└── profiling/            # Profiler traces (selected runs only)
```

---

## Key Design Decisions

1. **Model size:** d_model=384, n_layers=6, n_heads=6 for both tasks. MoE task: d_ff=1536,
   vocab=16000 (trained tokenizer) -> ~16.8M total params. Optimizer task: d_ff=1024,
   vocab=50257 (GPT-2 tokenizer) -> ~27.6M total params. Both verified by local CPU
   parameter count on 2027-01-01. Revise only if the pilot run shows the budget allows more,
   or forces less.
2. **Sequence length:** Start at 128 tokens. Increase to 256 if memory allows.
3. **Mixed precision:** Use BF16 if GPU supports it (A100/L4), else FP16 with grad scaling. Keep FP32 debug path.
4. **Tokenizer (Task 1):** Train a SentencePiece BPE tokenizer on the training set (handles Vi diacritics + Ja characters). Vocab size ~16K-32K.
5. **Tokenizer (Task 2):** Use GPT-2 tokenizer or train a simple one on the corpus.
6. **Batch size:** Start small (8-16), use gradient accumulation if needed for effective batch size.
7. **Evaluation:** Compute BLEU with sacrebleu. Compute perplexity from cross-entropy loss.
8. **No W&B:** All logging to CSV/JSONL files.

---

## Risk Mitigations

| Risk | Mitigation |
|---|---|
| CU budget exceeded | Pilot runs first; reduce token budget equally across configs; prioritize 1 fair comparison per task |
| GPU disconnects | Checkpoint every N steps to Drive; resume from checkpoint |
| Dataset unavailable | Check access in Milestone 1 before writing loaders |
| Numerical instability | FP32 debug path; pilot each optimizer before full run |
| Results not reproducible | Fixed seeds; save full configs; generate plots from raw data |
