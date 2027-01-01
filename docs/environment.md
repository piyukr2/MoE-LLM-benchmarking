# Environment Report

## Local development environment (CPU-only, code authoring + smoke tests)

Recorded 2027-01-01, on the machine used to write this code (not Colab).

- OS: Linux-7.0.0-44-generic-x86_64, glibc 2.39
- Python: 3.12.3
- PyTorch: 2.16.0+cpu (CPU build — no CUDA here, used only for writing/testing code)
- transformers: 5.27.1
- datasets: 5.2.0
- sentencepiece: 0.2.3
- sacrebleu: 2.6.0
- CUDA available: No (this machine has no GPU; all GPU work happens on Colab)

This environment is used only to write, lint, and CPU-smoke-test code before it runs on Colab.
It is NOT where any benchmark numbers are measured.

## Colab GPU environment

Recorded 2027-01-01, via `notebooks/00_setup.ipynb` run on a Colab GPU runtime.

- GPU name: **Tesla T4**
- GPU VRAM: **15.64 GB**
- CUDA version (torch built with): **13.0**
- Driver version: **580.82.07**
- Colab-reported CU usage rate (from Resources panel): **TODO — not yet reported by user**
- Python: 3.13.18
- PyTorch: 2.14.1+cu130
- transformers: 5.27.1 — **matches the `pyproject.toml` pin exactly**, no update needed
- datasets: 5.2.0
- CPU model: Intel(R) Xeon(R) CPU @ 2.00GHz
- System RAM: 12 GiB total (~10 GiB available)
- `torch.cuda.is_bf16_supported()`: **True** — however, the T4 is a Turing-generation GPU
  (compute capability 7.5) without native BF16 tensor cores (only Ampere/compute 8.0+ has
  hardware BF16 matmul support). PyTorch reporting `True` here may reflect software-level
  support rather than a genuine throughput benefit. **Decision:** do not assume BF16 is the
  faster choice on this GPU. The Milestone 2.4 / 3.3 pilot runs must measure actual tokens/sec
  for both BF16 and FP16 on a few steps before locking in the precision setting in
  `configs/moe.yaml` / `configs/optimizers.yaml` (currently defaulted to `bf16`, subject to
  change based on that measurement).
- `pip install -e .` produced one harmless dependency-resolver warning: Colab's pre-installed
  `cudf-cu13` (RAPIDS) wants `pyarrow<24` but `pyarrow==27.0.0` is installed. This project does
  not use `cudf`, so it is not relevant and can be ignored.

### Pythia-160M cache format — re-verified on Colab

Re-ran the inspection snippet from the section below on this Colab session:
```
transformers version on Colab: 5.27.1
past_key_values type: <class 'transformers.cache_utils.DynamicCache'>
```
**Confirms the local-machine finding exactly** — `DynamicCache`, not a legacy tuple. No changes
needed to the KV-cache implementation plan in `PROJECT_PLAN.md` Milestone 4.

### Open items

- [ ] Report the Colab Resources panel CU rate/balance back, for `PROGRESS.md`'s ledger
- [ ] Confirm the Hugging Face Hub `login()` cell completed successfully (no output was captured
      for that cell in the saved notebook — interactive widgets often don't serialize their
      result; needs explicit confirmation before any checkpoint-pushing training run)

## Dataset verification (done 2027-01-01, via `huggingface_hub` / `datasets` from local machine)

All three datasets and the Pythia checkpoint are publicly accessible; no auth token required.

### 1. `belumind/en-vi-ja-curated-500k-triplets` (Task 1: MoE)

- Revision (sha): `849990daee76e0f9e2eb9965e30e34bc1909a93d`
- Files: `train.parquet`, `validation.parquet`, `test.parquet`, `quality_report.json`
- Splits (native): train=446,252, validation=24,792, test=24,792
- Schema: `{en: string, vi: string, ja: string, quality_score: float64, labse_score: float64, source: string}`
- Example row:
  ```json
  {"en": "Samantekt: based on working", "vi": "Tóm lược: dựa trên làm việc",
   "ja": "要約: 作業に基づいて、", "quality_score": 1.0, "labse_score": 0.8982, "source": "HPLT"}
  ```
- Each row yields 2 translation examples (vi->en, ja->en) per the project spec's prompt format.
- `quality_score` / `labse_score` available for optional additional filtering of low-quality pairs;
  not required by the spec, but documented here in case filtering becomes necessary under time
  pressure. Default plan: use rows as-is, filtering only by `max_chars` (see `configs/moe.yaml`).

### 2. `browndw/human-ai-parallel-corpus` (Task 2: Optimizers)

- Revision (sha): `b514ff64988d9e322fd81c5d70d69a38e78491f5`
- **No native train/val/test split** — the dataset ships as per-source parquet files under
  `text_data/`: `hape-text_human-chunk-1.parquet`, `hape-text_human-chunk-2.parquet`, and one file
  per LLM (gpt-4o, gpt-4o-mini, llama-3-8B/70B, llama-3-8B/70B-Instruct).
- Dataset purpose (per its card): pairs of human-authored text chunks and LLM continuations of the
  same prompt, built for human-vs-LLM writing-style comparison (not originally a LM-pretraining
  corpus).
- **Decision for this project:** use only the **human-authored** text — `hape-text_human-chunk-1`
  and `hape-text_human-chunk-2` — for next-token-prediction training. This avoids training on
  LLM-generated text and keeps the task a standard LM-pretraining task on natural English prose.
  The AI-generated files are not used.
- Schema (both human chunk files): `{doc_id: string, text: string}`
  - `doc_id` format: `{text_type}_{doc_number}@chunk_{1|2}`, e.g. `acad_0001@chunk_1`
  - Text types: academic, news, fiction, spoken, blogs, TV/movie scripts
- Row counts: chunk-1 = 8,290 docs, chunk-2 = 8,290 docs (16,580 total text chunks)
- Chunk length: ~470-500 words each (sampled average 471.9 words over first 50 chunk-1 rows)
- **Split plan (documented here since none exists natively):** split by base document id
  (`{text_type}_{doc_number}`, ignoring the `@chunk_N` suffix) so that chunk-1 and chunk-2 of the
  same source document never land in different splits. Use 90% train / 5% validation / 5% test,
  fixed by seed 42. Implemented in `src/data/datasets.py`.

### 3. `hamishivi/ROCStories` (Task 3: Decoding)

- Revision (sha): `cd2b3893a6ee30afada293d5a8f877c3023530e1`
- Native splits: train=70,676, validation=7,852, **test=19,633** (well above the spec's minimum
  of 1,000 examples for the main decoding evaluation)
- Schema: `{prompt: string, continuation: string, text: string}`
  - `prompt`: the story's first sentence
  - `continuation`: the remaining sentences (the reference continuation, ~4 sentences)
  - `text`: full story (`prompt` + `continuation` concatenated)
- Example:
  ```json
  {"prompt": "David had achieved his lifelong goal.",
   "continuation": "He had just become a pilot! He had learned how to fly many kinds of planes. He decided to buy a small plane of his own. He couldn't wait to get up in the air.",
   "text": "David had achieved his lifelong goal. He had just become a pilot! ..."}
  ```
- Plan: use `prompt` as the decoding prompt, `continuation` as the reference to score generations
  against (perplexity over the reference continuation; ROCStories-appropriate generation metric
  per spec 5.5). Use the `test` split for the main evaluation (>= 1,000 examples).

### 4. `EleutherAI/pythia-160m` (Task 3: pretrained checkpoint)

- Architecture: `GPTNeoXForCausalLM`, 12 layers, hidden_size=768, 12 heads, vocab_size=50,304,
  max_position_embeddings=2048, rotary embeddings (rotary_pct=0.25), parallel residual connections.
- Tokenizer special tokens: `eos_token = bos_token = "<|endoftext|>"` (id 0),
  `pad_token = "<|padding|>"` (id 1). **Note:** BOS and EOS share the same id (0) — generation
  loops must treat id 0 as the stop condition; there is no separate BOS marker to rely on.
- **Cache format (important, version-specific):** with the locally installed `transformers==5.27.1`,
  `model(input_ids, use_cache=True)` returns `past_key_values` as a `transformers.cache_utils.DynamicCache`
  object (one `DynamicLayer` per transformer layer), **not** the legacy tuple-of-tuples format used
  by older transformers versions. The library also emits a deprecation warning that the
  `past_key_values` kwarg/attribute name itself is being renamed to `cache`. The KV-cache
  implementation in `src/decoding/cache_utils.py` must:
  1. Use the `DynamicCache` object directly (pass it back into the next forward call) rather than
     manually indexing into a tuple.
  2. Re-verify this exact behavior on Colab once the GPU environment is up — if Colab installs a
     different transformers version, re-run the inspection snippet below and update this section.
- Inspection snippet used (re-run on Colab to confirm):
  ```python
  from transformers import AutoModelForCausalLM, AutoTokenizer
  tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
  model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-160m")
  out = model(tok("test", return_tensors="pt").input_ids, use_cache=True)
  print(type(out.past_key_values))
  ```

## Open items for the Colab GPU session (Milestone 1.2, hours 2-3)

- [ ] Fill in GPU name/VRAM/CUDA/driver/CU-rate section above
- [ ] Re-run the Pythia cache-format inspection snippet and confirm/update the cache-format note
- [ ] Confirm transformers version installed on Colab matches the `transformers==5.27.1` pin in
      `pyproject.toml`, or update the pin and this doc if Colab's default differs
