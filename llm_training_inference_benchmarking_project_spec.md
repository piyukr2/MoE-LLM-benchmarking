# Project Specification: Implementing and Benchmarking LLM Training and Decoding Techniques

## 1. Instructions to the coding agent

Build this as a student-scale, well-engineered PyTorch project that will run on a single Google Colab GPU with a total budget of **70 compute units**. Stay close to the three original tasks: **Mixture of Experts, optimizers, and decoding strategies**. The goal is to implement the algorithms, compare them fairly, measure their computational cost, and make the experiments reproducible without exhausting the available compute.

Do not turn this into a production LLM-serving platform. Do not add distributed training, multi-GPU parallelism, custom CUDA/Triton kernels, a web API, PagedAttention, continuous batching, or unrelated features. Include only the basic KV-cache functionality specified in Task 3; do not expand it into a serving system.

Before coding:
1. Inspect the available Python, PyTorch, CUDA, GPU, and VRAM environment.
2. Check the current dataset cards and model availability for the named datasets/checkpoints below. Confirm schemas and split names rather than guessing.
3. Create a short implementation plan and a simple compute estimate.
4. Implement in stages and run tests after each stage.
5. Target a single-GPU Colab runtime. Do not assume a particular GPU model or VRAM size; inspect the assigned hardware at the start of each session.
6. Start with a small model, approximately 10M–30M parameters, and short pilot runs. Choose the final model size, sequence length, batch size, and training-token budget only after measuring actual throughput and GPU memory.
7. Treat 70 compute units as a hard project budget. Before long runs, check the current Colab usage rate in the Resources panel and estimate the cost of the run.
8. Never invent benchmark results. If an experiment cannot be run within the budget, record it as not run and explain why.

The code should be understandable to a student who knows Python, PyTorch, and basic Transformer concepts. Prefer straightforward implementations over clever abstractions.

---

## 2. Project title and problem statement

### Title

**Implementation and Benchmarking of Modern LLM Techniques: Mixture of Experts, Optimizers, and Decoding Strategies**

### Problem statement

Decoder-only Transformers are widely used in modern language models. Their training and inference behaviour is influenced by several important design choices, including the feed-forward network architecture, the optimizer used during training, and the decoding algorithm used to generate text.

This project will implement and evaluate three such areas using PyTorch:

1. **Mixture of Experts (MoE):** Replace the standard Transformer feed-forward network with different MoE variants and study their effect on model quality, expert utilization, parameter counts, and computational cost.
2. **Optimizers:** Implement optimizers from different categories and compare their training behaviour on the same language-modeling task.
3. **Decoding and KV caching:** Implement common autoregressive decoding algorithms, add basic cache-aware generation, and compare generation quality, speed, and memory use.

The project should go beyond simply implementing the algorithms. It must include profiling and controlled benchmarks so that the trade-offs can be explained using measured results. All experiments should be repeatable from saved configurations, scripts, and logs.

### Main objectives

- Understand and implement the core algorithms rather than relying on high-level library functions that perform the task automatically.
- Compare methods under clearly stated and as-fair-as-possible experimental conditions.
- Measure both model quality and computational cost.
- Analyze results using plots, tables, and examples of generated text.
- Publish clean, documented code and instructions that allow another person to reproduce the experiments.

---

## 3. Task 1 — Mixture of Experts (MoE)

### 3.1 Objective

Implement a Mixture-of-Experts module that can replace the MLP/FFN in a decoder-only Transformer. Compare a dense FFN with four MoE configurations. Study translation quality and which experts are selected for Vietnamese and Japanese inputs.

### 3.2 Dataset and task

Use the Hugging Face dataset:

- `belumind/en-vi-ja-curated-500k-triplets`

Each valid triplet should produce two translation examples:
- Vietnamese → English
- Japanese → English

Use a decoder-only language-model format. A simple prompt format is sufficient, for example:

```text
Translate Vietnamese to English:
{source sentence}
English:
{target sentence}<eos>
```

and the equivalent prompt for Japanese.

Inspect the dataset card and actual dataset schema before writing the loader. Use the available train, validation, and test splits. Document any filtering of malformed or excessively long examples. Do not use test data for tuning.

Train a tokenizer using training data only, or use a suitable multilingual tokenizer if there is a clear reason. It must handle Vietnamese diacritics and Japanese text. Save the tokenizer and its configuration with the project.

### 3.3 Transformer model

Implement a small decoder-only Transformer in PyTorch. The model should have:
- Token embeddings and positional information.
- Causal self-attention.
- Residual connections and normalization.
- A configurable feed-forward layer.
- A final language-model head.

Keep the model small enough for the available Colab GPU. Start around 10M–30M parameters and only increase the size if the pilot run shows that the compute budget allows it. Use the same non-FFN architecture for all five FFN variants.

### 3.4 FFN variants to implement

Implement these five configurations:

1. **Dense baseline:** Standard two-layer MLP/FFN.
2. **MoE Top-1:** Four experts, with one expert active per token.
3. **MoE Top-2:** Four experts, with two experts active per token.
4. **Shared + routed experts:** One shared expert that is always active, plus three routed experts of which one is selected per token. Two experts are therefore active per token.
5. **Active-parameter-matched MoE Top-2:** Four experts, with two active per token, configured so the number of active parameters is approximately the same as the dense baseline.

For the first four configurations, keep the total parameter count comparable as required by the original experiment design. For the fifth configuration, keep the active parameter count comparable to the dense baseline. Calculate and report the actual parameter counts rather than assuming they match exactly.

The router should calculate scores for each token, select the required top-k experts, and combine expert outputs using the selected routing weights. Implement actual token dispatch so that only selected experts process a token. Use dynamic per-expert token groups (or an equivalent straightforward dispatch implementation) so that every selected token-to-expert assignment is processed.

**Load balancing and auxiliary loss are required, but capacity-based token dropping is out of scope.** Implement a standard Switch-style load-balancing auxiliary loss for the top-1 router and a clearly documented compatible load-balancing loss for top-k routing where needed. For the shared-plus-routed configuration, calculate the balancing loss over the routed experts only; the always-active shared expert should not be treated as a routed expert. Combine the losses as `total_loss = language_model_loss + lambda_aux * auxiliary_loss`, make `lambda_aux` configurable, and log both loss terms separately. Keep the initial coefficient fixed for the main comparison rather than running extensive tuning.

Measure load balancing using the number and fraction of token-to-expert assignments received by each routed expert, together with average router probabilities. For top-2 routing, count both assignments per token. Report these statistics overall and separately for Vietnamese and Japanese inputs where applicable.

**Do not implement a capacity factor, fixed per-expert capacity, token dropping, overflow handling, or token rerouting.** Every expert selected by the router must process its assignment. This keeps the MoE implementation focused on routing, auxiliary-loss-based load balancing, expert utilization, and the original architecture comparisons.

### 3.5 Training and evaluation

Train each FFN variant using the same dataset split, tokenizer, token budget, and comparable training settings. First run a short pilot to estimate the cost of a full experiment. Then select one practical token budget that fits the Colab allowance and keep that token budget constant across all five variants. Use the same evaluation procedure for all variants. If the full dataset is too expensive, use a documented, fixed subset for every variant rather than giving different variants different amounts of data.

Report:
- Validation/test loss and perplexity.
- BLEU score for translation quality.
- Total parameters and active parameters per token.
- Training time and tokens per second.
- Peak GPU memory.
- Expert token counts and expert utilization.
- Routing distribution for Vietnamese and Japanese inputs.

Create plots comparing translation quality and training behaviour. Create heatmaps showing expert activation by input language. Discuss whether the experts appear to specialize by language, but do not claim specialization based only on a visual impression.

### 3.6 MoE profiling

Profile the dense FFN and each MoE variant under the same batch size, sequence length, and hardware conditions. Measure:
- Forward-pass and forward-plus-backward time.
- Tokens processed per second.
- Peak allocated GPU memory.
- Total and active parameter counts.
- Router/dispatch overhead where it can be measured reliably.

Explain an important point in the report: sparse MoE reduces the number of experts evaluated per token, but it does not automatically guarantee lower wall-clock latency. Routing and token-dispatch overhead can offset the theoretical savings, especially for small models and small batches.

---

## 4. Task 2 — Optimizers

### 4.1 Objective

Use a decoder-only Transformer with the dense FFN baseline and train it from scratch using optimizers from four categories. Implement the optimizer update rules yourself rather than using ready-made `torch.optim` implementations. `torch.optim.Optimizer` may be used as a base class.

### 4.2 Dataset and task

Use:

- `browndw/human-ai-parallel-corpus`

Train the model for next-token prediction. Inspect the dataset card and schema first, and document the exact split and preprocessing used. Keep the model architecture, initialization procedure, data order, and token budget consistent across optimizer comparisons.

### 4.3 Optimizers

Implement one optimizer from each of the first four categories discussed in *Fantastic Pretraining Optimizers and Where to Find Them*:

1. AdamW.
2. A variance-reduced AdamW variant.
3. A memory-efficient optimizer.
4. A matrix-based optimizer.

Choose one concrete algorithm from each category after checking the paper and its pseudocode. Record the paper/reference and any implementation choices. Sophia may be added as an optional bonus, but it is not required.

Do not silently substitute an algorithm or use a built-in optimizer update implementation. Add unit tests for the update equations and verify that parameters change as expected.

### 4.4 Training comparison

Train the same small dense Transformer using each optimizer. First run short pilot experiments to check that each implementation is stable. Then use one fixed, practical training-token budget for all four optimizers. Compare their training dynamics at the same token-count intervals. Do not run broad hyperparameter sweeps; use a reasonable common configuration for the primary comparison and clearly document it.

Report:
- Training loss and validation loss versus tokens seen.
- Test BLEU versus tokens seen, where the task/evaluation setup supports it.
- Final validation loss and test BLEU.
- Training time and tokens per second.
- Peak GPU memory.
- Time per training step.
- Optimizer-state memory only if it is straightforward to measure; it is not a required deliverable.

Plot validation loss and test BLEU against the number of training tokens. Use the same evaluation intervals for all optimizers. Do not spend the compute budget on extensive hyperparameter searches. Prioritize a controlled comparison with documented settings.

### 4.5 Optimizer profiling

Profile one or more representative training steps for each optimizer using the same model, batch, sequence length, precision, and hardware. Measure step time and peak memory. Where possible, separate the time spent in the forward pass, backward pass, and optimizer update. Do not overcomplicate the profiling: reliable end-to-end step measurements are more important than noisy micro-measurements.

---

## 5. Task 3 — Decoding strategies

### 5.1 Objective

Implement four autoregressive decoding strategies and compare their generation quality and runtime using a pretrained decoder-only model.

### 5.2 Model and dataset

Use the pretrained checkpoint:

- `EleutherAI/pythia-160m`

Use the dataset:

- `hamishivi/ROCStories`

Use at least 1,000 test examples for the main evaluation. Inspect the model and dataset formats before implementing the evaluation pipeline. Record the exact checkpoint revision and dataset split.

### 5.3 Decoding algorithms

Implement the following without using the high-level `model.generate()` method. Use the model's forward pass and implement the token-selection loop yourself.

1. **Greedy decoding:** Select the highest-probability next token at every step.
2. **Top-k sampling:** Sample from the k highest-probability tokens.
3. **Top-p sampling:** Sample from the smallest token set whose cumulative probability reaches p.
4. **Beam search:** Implement beam search with beam widths 1, 2, and 4.

Support configurable generation length and the relevant parameters (`k`, `p`, beam width, and any required stopping settings). Ensure EOS handling and padding are correct. Use fixed random seeds for sampling experiments.

### 5.4 Basic KV-cache implementation

Add a simple KV-cache path to the manual decoding loop. The purpose is to demonstrate an important autoregressive inference optimization without building a production serving system.

- Use the model's `forward` interface and its supported cache interface (for example, `use_cache` and the returned `past_key_values`, depending on the installed Transformers version).
- For each prompt, run a prefill pass to obtain the initial cache. For subsequent generation steps, pass only the newest token together with the cache returned by the previous forward pass.
- Explicitly manage the cache in the decoding loop. Do not use `model.generate()`.
- Support cache-aware greedy decoding first. Extend the same mechanism to top-k and top-p if the implementation remains straightforward. For beam search, cache reordering by selected parent beam is required only if cache support is enabled for beam search; otherwise, clearly document that beam search uses the uncached path.
- Keep an uncached generation path as the baseline.
- Do not implement PagedAttention, cache quantization, cache offloading, continuous batching, custom attention kernels, or a custom GPU memory allocator.
- Check the installed Transformers version and inspect the Pythia model's actual `forward` signature/cache format. Pin the tested version in the project dependencies and document any version-specific handling.

**Correctness tests:**
- On a few fixed prompts, compare the next-token logits from cached and uncached execution at each generation step within a documented numerical tolerance.
- Confirm that greedy cached and uncached generation produce the same token sequence for the test prompts, allowing for documented numerical edge cases.
- Test cache growth/sequence length and ensure that only newly generated token positions are processed after prefill.
- If beam search supports caching, test that cache entries are reordered correctly when beams select different parent hypotheses.

**Benchmark:** Compare cached and uncached greedy generation using the same checkpoint, prompts, generation length, precision, and hardware. Use a small representative subset for the cache benchmark; the main decoding-quality evaluation still uses at least 1,000 ROCStories examples. Measure generation time, time to first token where practical, average inter-token latency, tokens per second, and peak GPU memory. Include more than one prompt length so the effect of reusing past keys and values is visible. Do not claim a speedup unless the measurements demonstrate one.

### 5.5 Evaluation

For each decoding method and configuration, report:
- Perplexity, where it is meaningful for the evaluation setup.
- The task-appropriate generation accuracy/score used by the ROCStories evaluation protocol.
- Generation examples for qualitative comparison.
- Average generated length.
- Generation time and tokens per second.
- Peak GPU memory, measured on a representative run.
- Beam-search runtime for widths 1, 2, and 4.

Explain how beam width affects runtime and give the expected time-complexity discussion. Be clear about the exact evaluation metric: do not label a metric as accuracy unless it is genuinely an accuracy measure defined by the evaluation protocol. Keep prompts, examples, and evaluation settings identical across decoding strategies.

### 5.6 Inference profiling

Measure decoding time using the same model, input examples, maximum generation length, hardware, and precision. Report average generation time and tokens per second. For the KV-cache comparison, also report time to first token, average inter-token latency, and peak GPU memory for cached and uncached greedy generation. Keep this as a focused offline benchmark; do not build a separate serving benchmark.

---

## 6. Google Colab environment and 70-compute-unit budget

This project will be run on Google Colab using a single GPU and a total allowance of 70 compute units (CU). The exact GPU assigned and the CU consumption rate can vary. Do not hard-code assumptions about T4, L4, A100, or any other accelerator. At the start of a GPU session, record the actual GPU name, VRAM, and the current CU usage rate shown in Colab's Resources panel. Check the rate again after a short pilot run.

Google's documentation notes that hardware availability and resource limits vary and are not guaranteed. It does not provide a fixed public CU-per-hour table for each GPU. Therefore, use the rate displayed in the user's Colab session to estimate run cost. Prefer a standard GPU runtime when it is sufficient; do not select a premium GPU just because it is available.

### 6.1 Suggested CU planning limits

Use this only as an initial budget, not as a claim about how long a run will take:

| Activity | Initial CU allowance |
|---|---:|
| Environment setup, debugging, pilot runs | 7 |
| Five MoE/dense configurations | 24 |
| Four optimizer comparisons | 21 |
| Decoding algorithms and basic KV-cache evaluation | 7 |
| Selected profiling and important repeat runs | 7 |
| Contingency | 4 |
| **Total** | **70** |

The pilot run must be used to revise these limits. If the actual GPU is expensive in CU or slower than expected, reduce the training-token budget for every configuration in the affected comparison equally. Do not let the coding agent silently exceed the budget. Keep a simple experiment ledger with the phase, wall-clock time, CU balance before and after (read manually from Colab), and completed work.

### 6.2 Colab execution rules

- Run environment inspection, data validation, code formatting, and CPU unit tests without a GPU runtime wherever possible.
- Do not request a GPU until the code is ready for a short pilot.
- Use a small 10M–30M parameter model initially. Start with modest sequence lengths and batch sizes; use gradient accumulation if needed.
- Use mixed precision (BF16 where supported, otherwise FP16) only after checking numerical stability. Keep a simple FP32 path for debugging.
- Run a short pilot for each type of workload and estimate the full run's time and CU cost before launching it.
- Use the same training-token budget for all models within the MoE comparison and the same budget for all optimizers. If the budget must be reduced, reduce it consistently across the corresponding comparison.
- Keep generation length bounded during decoding evaluation and use the required minimum of 1,000 ROCStories samples. Do not repeatedly evaluate the entire set during development.
- Profile only representative configurations in detail. For the other configurations, collect reliable end-to-end step time, throughput, and peak memory. The cached-versus-uncached generation comparison is one of the representative inference profiles.
- Save checkpoints and result files regularly. Colab virtual-machine storage is temporary, so copy important checkpoints, CSV/JSONL logs, configuration files, and plots to Google Drive at the end of each experiment (and before disconnecting). Use `/content` for active computation and Drive for persistent copies.
- Avoid leaving GPU runtimes idle. Disconnect the runtime when GPU work is finished.
- If a runtime is interrupted, resume from the latest saved checkpoint rather than restarting a completed experiment.

### 6.3 Compute-aware stopping rule

Before each full experiment, estimate the remaining CU cost using the actual Colab usage rate. Do not start a run if it would consume the reserve needed to complete the other required components. If the project approaches the CU limit, prioritize completing one fair, controlled comparison for each of the three tasks over repeating runs or adding optional features.

## 7. Profiling and benchmark methodology

Profiling is required for all three tasks, but keep the process practical and consistent.

### 7.1 Hardware and software information

Every benchmark report must include:
- GPU name and VRAM.
- CPU model and system RAM, if available.
- Operating system.
- Python and PyTorch versions.
- CUDA version and driver version, if using CUDA.
- Precision used (FP32, BF16, or FP16).
- Batch size, sequence length, and relevant model configuration.

Save this information in an environment report and include it in the benchmark output.

### 7.2 Measurement rules

- Run a few warm-up iterations before timing.
- Synchronize CUDA before and after timed GPU regions.
- Repeat timing runs a few times and report the mean. Report standard deviation when multiple reliable measurements are available.
- Use the same hardware and settings for methods being compared.
- Do not run unrelated GPU-heavy jobs during timing.
- Measure peak allocated GPU memory and state how it was measured.
- Keep raw measurements in CSV or JSONL files; plots must be generated from those raw files.
- Separate model-quality evaluation from performance measurement where practical.
- Record failures and skipped runs rather than removing them from the report without explanation.

Use `torch.profiler` for selected representative runs to inspect operator time and memory. Do not profile every training step if that makes experiments unnecessarily slow. Save profiler traces for a small number of useful runs and explain what they show.

### 7.3 Fair comparisons

For every comparison, explicitly state what is held constant and what changes. Examples:
- MoE comparison: same data, tokenizer, token budget, non-FFN Transformer structure, and evaluation procedure.
- Optimizer comparison: same model, initialization policy, data order, token budget, and evaluation intervals.
- Decoding comparison: same checkpoint, prompts, examples, generation limit, and hardware.

If a method requires different hyperparameters, document that fact and avoid presenting the comparison as perfectly controlled.

---

## 8. Engineering and code quality requirements

Use a simple modular Python project. Suggested structure:

```text
llm-training-inference-benchmarks/
├── README.md
├── pyproject.toml
├── uv.lock                  # if using uv
├── configs/
│   ├── moe.yaml
│   ├── optimizers.yaml
│   └── decoding.yaml
├── src/
│   ├── models/
│   │   ├── transformer.py
│   │   ├── attention.py
│   │   └── moe.py
│   ├── data/
│   │   ├── datasets.py
│   │   └── tokenizer.py
│   ├── optimizers/
│   │   └── custom_optimizers.py
│   ├── decoding/
│   │   ├── strategies.py
│   └── cache_utils.py
│   ├── training/
│   │   └── train.py
│   ├── evaluation/
│   │   └── metrics.py
│   └── profiling/
│       └── benchmarks.py
├── scripts/
│   ├── train_moe.py
│   ├── train_optimizer.py
│   ├── evaluate_decoding.py
│   └── run_benchmarks.py
├── tests/
├── results/
│   ├── raw/
│   └── figures/
└── docs/
    ├── environment.md
    └── experiment_notes.md
```

The exact structure may be adjusted slightly, but keep the three tasks clearly separated and share common utilities where sensible.

Requirements:
- Use configuration files or command-line arguments for model and experiment settings.
- Keep training, evaluation, and benchmarking commands separate.
- Save checkpoints periodically and support resuming a training run where practical.
- Save random seeds and configuration files alongside results.
- Use local CSV/JSONL files as the experiment logger. Save metrics such as training/validation loss, BLEU, tokens per second, step time, and peak GPU memory together with the run configuration. Generate plots from these saved files. Do not add W&B as a dependency.
- Add focused unit tests for MoE routing, optimizer updates, decoding behaviour, and KV-cache correctness.
- Add a small CPU smoke test so basic functionality can be checked without a GPU.
- Use clear function names, type hints where useful, and comments for non-obvious algorithmic details.
- Do not commit large model checkpoints, datasets, or profiler traces to Git. Provide download/reproduction instructions instead.

---

## 9. Reproducibility requirements

Each experiment must save:
- Full configuration used.
- Random seed.
- Dataset identifier and revision, where available.
- Tokenizer identifier/version or tokenizer-file hash.
- Model configuration and parameter counts.
- Software and hardware environment information.
- Raw training/evaluation/benchmark measurements.

Provide scripts that reproduce the main tables and figures from saved raw results. Use one fixed seed for the main comparisons. Repeat only the most important comparison with a second seed if compute remains after the required experiments. State clearly when results use only one seed.

A clean run should not depend on manually editing source code. The README must show the commands needed to run each experiment with the supplied configuration.

---

## 10. Expected results and report

Prepare a concise technical report containing:

1. **Introduction:** What is being compared and why these techniques matter.
2. **Implementation:** Model, MoE variants, optimizer algorithms, and decoding algorithms.
3. **Experimental setup:** Datasets, preprocessing, model sizes, hardware, training budgets, and evaluation metrics.
4. **Results:** Tables and plots for model quality, training dynamics, memory, throughput, and latency.
5. **Analysis:** Explain the observed trade-offs. Discuss cases where a theoretically efficient method is not faster in practice.
6. **Limitations:** Compute limits, small model size, number of seeds, and any experiments not completed.
7. **Reproduction instructions:** Exact commands to reproduce the main results.

At minimum, include:
- A table comparing the five FFN/MoE variants.
- Expert utilization plots/heatmaps for Vietnamese and Japanese inputs.
- Validation loss and test BLEU plots for the optimizer experiments.
- A table comparing optimizer training time and peak memory.
- A decoding comparison table for greedy, top-k, top-p, and beam search widths 1, 2, and 4.

---

## 11. Suggested implementation milestones

Implement in this order:

### Milestone 1 — Environment and baseline
- Inspect hardware and software.
- Verify datasets and checkpoint access.
- Implement the data pipeline and a small decoder-only Transformer.
- Add a CPU smoke test and run a short baseline training experiment.

### Milestone 2 — MoE
- Implement the four MoE variants and retain the dense baseline.
- Add routing and auxiliary-loss tests, plus expert-utilization logging.
- Train/evaluate all variants using the same token budget.
- Profile training time and memory.

### Milestone 3 — Optimizers
- Implement one optimizer from each of the four required categories.
- Add optimizer tests.
- Train the dense model with each optimizer and save comparable training curves.
- Profile step time and memory.

### Milestone 4 — Decoding
- Load the Pythia-160M checkpoint.
- Implement greedy, top-k, top-p, and beam search.
- Add basic cache-aware greedy generation using the model's `forward`/cache interface; extend to other strategies only where practical.
- Test cached versus uncached correctness and benchmark their generation performance on a representative subset.
- Evaluate decoding quality on at least 1,000 ROCStories examples, subject to the chosen generation-length limit, and profile representative generation runs.

### Milestone 5 — Reproducibility and final report
- Re-run key benchmarks from saved configs.
- Generate final plots and tables from raw results.
- Check README instructions in a clean environment.
- Document limitations and ensure every reported number is traceable to a result file.

---

## 12. Definition of done

The project is complete when:

- All five FFN configurations (dense plus four MoE variants) are implemented and tested.
- The MoE variants include a documented load-balancing auxiliary loss and expert-utilization measurements; no capacity factor or token-dropping mechanism is implemented.
- One optimizer from each of the four required categories is implemented and tested.
- Greedy, top-k, top-p, and beam search (widths 1, 2, and 4) are implemented without `model.generate()`.
- A basic cache-aware generation path is implemented and tested against uncached generation; its speed and memory are benchmarked.
- The required experiments have been run, or any unrun experiment is clearly identified with a reason.
- Profiling results include runtime and memory measurements under documented settings.
- Raw data, configs, plots, and logs are saved.
- The README explains setup, Colab usage, commands, datasets, results, and reproduction steps.
- The report discusses both quality and computational trade-offs without making unsupported claims.

**Final instruction:** Do not add more MoE variants or unrelated infrastructure. For MoE, implement routing, the auxiliary load-balancing loss, and expert-utilization analysis, but do not implement capacity factors or token dropping. Prioritize the original MoE, optimizer, and decoding comparisons, plus the one focused KV-cache extension described above. Correctness, clarity, and fair experiments matter more than feature count. A smaller project with trustworthy benchmarks is better than a large project with incomplete or unreliable results.


Colab resource guidance: https://research.google.com/colaboratory/faq.html
