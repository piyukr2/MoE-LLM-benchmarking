# LLM Training & Inference Benchmarks

Implementation and benchmarking of three modern decoder-only Transformer techniques:

1. **Mixture of Experts (MoE)** — dense baseline vs. 4 MoE FFN variants, on Vietnamese/Japanese
   -> English translation.
2. **Optimizers** — 4 from-scratch optimizer implementations, compared on next-token prediction.
3. **Decoding strategies** — greedy, top-k, top-p, beam search (widths 1/2/4), plus a basic
   KV-cache, on a pretrained `EleutherAI/pythia-160m` with ROCStories.

Built as a student-scale project for a single Google Colab GPU with a 70-compute-unit budget.
See `PROJECT_PLAN.md` for the full plan (including the 2-day execution schedule and explicit
list of cut scope) and `PROGRESS.md` for live status and the compute-unit ledger.

## Project status

This project is in early implementation. See `PROGRESS.md` for what is actually done vs. planned
— do not assume anything described here has been run yet unless the progress tracker says so.

## Setup

### Local (code authoring / CPU-only checks)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pip install -e ".[dev]"   # for pytest
```

Run the CPU smoke test (no GPU required):

```bash
pytest tests/test_smoke_cpu.py -v
```

### Google Colab (GPU experiments)

```python
!git clone <this-repo-url>
%cd llm-training-inference-benchmarks
!pip install -e .
```

Then, **before any training**, run the environment inspection script and record its output in
`docs/environment.md`:

```python
!python scripts/inspect_environment.py
```

Also check the Colab Resources panel for the current compute-unit (CU) usage rate and record it
in `PROGRESS.md`'s experiment ledger.

### Hugging Face Hub authentication (required for checkpointing)

Training checkpoints are pushed frequently to the Hugging Face Hub (not just kept locally/on
Drive — see `PROJECT_PLAN.md` → "Checkpointing Strategy"). Authenticate before starting any run:

```python
from huggingface_hub import login
login()  # or set the HF_TOKEN Colab secret and `login(token=os.environ["HF_TOKEN"])`
```

### Google Drive (backup storage for large files)

```python
from google.colab import drive
drive.mount('/content/drive')
```

Persistent copies (backup checkpoints, full result logs, profiler traces) go under
`/content/drive/MyDrive/MoE_project/` — see `PROJECT_PLAN.md` for the exact layout.

## Repository layout

```
configs/        Experiment configs (moe.yaml, optimizers.yaml, decoding.yaml)
src/
  models/       Transformer, attention, MoE layers
  data/         Dataset loaders, tokenizer training/loading
  optimizers/   From-scratch optimizer implementations
  decoding/     Decoding strategies, KV-cache utilities
  training/     Shared training loop, checkpointing (-> Hugging Face Hub)
  evaluation/   Loss/perplexity/BLEU metrics
  profiling/    Timing and memory measurement utilities
scripts/        Entry points: train_moe.py, train_optimizer.py, evaluate_decoding.py, ...
tests/          Unit tests + CPU smoke test
results/        raw/ (CSV/JSONL logs, small enough for git) and figures/ (plots)
docs/           environment.md (hardware/software + dataset verification notes),
                experiment_notes.md
```

## Datasets and checkpoint (verified 2027-01-01 — see `docs/environment.md` for full detail)

| Task | Dataset | Revision | Notes |
|---|---|---|---|
| MoE | `belumind/en-vi-ja-curated-500k-triplets` | `849990d...` | native train/val/test splits |
| Optimizers | `browndw/human-ai-parallel-corpus` | `b514ff6...` | human-text files only; custom 90/5/5 split by doc id (no native split) |
| Decoding | `hamishivi/ROCStories` | `cd2b389...` | native splits; test split has 19,633 examples |
| Decoding | `EleutherAI/pythia-160m` (model) | — | GPTNeoXForCausalLM; cache format documented in `docs/environment.md` |

## Reproducing experiments

Commands below will be filled in as each script is implemented (see `PROGRESS.md`):

```bash
# Task 1: MoE — train all 5 FFN configurations with the locked token budget
python scripts/train_moe.py --config configs/moe.yaml

# Task 2: Optimizers — train the dense model with each of the 4 optimizers
python scripts/train_optimizer.py --config configs/optimizers.yaml

# Task 3: Decoding — evaluate all 4 decoding strategies + KV-cache benchmark
python scripts/evaluate_decoding.py --config configs/decoding.yaml

# Generate plots/tables from saved raw results
python scripts/run_benchmarks.py
```

Every run saves its full config, random seed, and raw measurements to `results/raw/`. Plots in
`results/figures/` are generated from those files, never from numbers typed by hand.

## Compute budget

70 Colab compute units total, split across two days — see `PROJECT_PLAN.md` → "2-Day Schedule"
and "Compute Budget" for the full breakdown and the experiment ledger in `PROGRESS.md`.

## Known limitations (updated as the project proceeds)

- Single random seed for all main comparisons (documented per spec; a second seed is only added
  if compute remains after required experiments).
- Model sizes are modest (~17-28M parameters) to fit the compute budget.
- Cache-aware decoding is implemented for greedy decoding only by default (top-k/top-p caching and
  beam-search cache reordering are cut from the 2-day schedule unless time remains — see
  `PROJECT_PLAN.md`).
