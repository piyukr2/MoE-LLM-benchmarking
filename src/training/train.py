"""Generic training loop shared by the MoE and optimizer comparisons.

Trains for a fixed token budget, evaluates val loss/perplexity at a fixed
token interval, checkpoints periodically (locally + pushed to the Hugging
Face Hub per project requirements), and logs every step and eval to JSONL.
Displays a tqdm progress bar, per project requirements.
"""

import time
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.evaluation.metrics import evaluate_lm
from src.profiling.benchmarks import append_jsonl, get_peak_memory_mb, reset_peak_memory
from src.training.checkpointing import push_checkpoint_to_hub, save_checkpoint


def get_autocast_ctx(precision: str, device: str):
    if device != "cuda" or precision == "fp32":
        return torch.autocast(device_type="cpu", enabled=False)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


class BatchSampler:
    """Epoch-shuffled sampler over pre-packed (n_blocks, seq_len+1) data,
    so every block is seen once per epoch before any repeats."""

    def __init__(self, blocks: torch.Tensor, batch_size: int, seed: int = 42):
        self.blocks = blocks
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self._order = torch.randperm(blocks.shape[0], generator=self.generator)
        self._pos = 0

    def next_batch(self) -> torch.Tensor:
        if self._pos + self.batch_size > len(self._order):
            self._order = torch.randperm(self.blocks.shape[0], generator=self.generator)
            self._pos = 0
        idx = self._order[self._pos : self._pos + self.batch_size]
        self._pos += self.batch_size
        return self.blocks[idx]


def train_model(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_blocks: torch.Tensor,
    val_blocks: torch.Tensor,
    token_budget: int,
    batch_size: int,
    lambda_aux: float,
    precision: str,
    device: str,
    log_path: str,
    run_name: str,
    eval_interval_tokens: int,
    checkpoint_interval_steps: int,
    grad_accum_steps: int = 1,
    hub_repo_id: Optional[str] = None,
    local_checkpoint_dir: Optional[str] = None,
    bleu_eval_fn: Optional[Callable[[torch.nn.Module], float]] = None,
    seed: int = 42,
) -> dict:
    """Returns a summary dict (elapsed_seconds, tokens_seen, steps, peak_memory_mb,
    tokens_per_sec, final_val_loss, final_val_perplexity)."""
    model.to(device)
    model.train()

    seq_len = train_blocks.shape[1] - 1
    tokens_per_step = batch_size * seq_len * grad_accum_steps
    sampler = BatchSampler(train_blocks, batch_size, seed=seed)

    use_fp16_scaler = device == "cuda" and precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)

    autocast_ctx = get_autocast_ctx(precision, device)

    reset_peak_memory(device)
    total_steps = max(1, token_budget // tokens_per_step)

    step = 0
    tokens_seen = 0
    next_eval_at = eval_interval_tokens
    t_start = time.time()

    pbar = tqdm(total=total_steps, desc=run_name, unit="step")
    final_val_metrics = {"loss": None, "perplexity": None}
    final_test_bleu = None

    while step < total_steps:
        step_start = time.time()
        optimizer.zero_grad(set_to_none=True)

        lm_loss_val, aux_loss_val = 0.0, 0.0
        for _ in range(grad_accum_steps):
            batch = sampler.next_batch().to(device)
            input_ids, targets = batch[:, :-1], batch[:, 1:]

            with autocast_ctx:
                logits, aux_loss = model(input_ids)
                lm_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1))
                loss = (lm_loss + lambda_aux * aux_loss) / grad_accum_steps

            if use_fp16_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            lm_loss_val += lm_loss.item() / grad_accum_steps
            aux_loss_val += aux_loss.item() / grad_accum_steps

        if use_fp16_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        step += 1
        tokens_seen += tokens_per_step
        step_time = time.time() - step_start

        pbar.update(1)
        pbar.set_postfix(lm_loss=f"{lm_loss_val:.3f}", aux_loss=f"{aux_loss_val:.4f}", tok_s=f"{tokens_per_step / step_time:.0f}")

        append_jsonl(log_path, {
            "run_name": run_name,
            "step": step,
            "tokens_seen": tokens_seen,
            "lm_loss": lm_loss_val,
            "aux_loss": aux_loss_val,
            "total_loss": lm_loss_val + lambda_aux * aux_loss_val,
            "step_time_seconds": step_time,
            "tokens_per_second": tokens_per_step / step_time,
            "peak_memory_mb": get_peak_memory_mb(device),
        })

        if tokens_seen >= next_eval_at or step == total_steps:
            val_metrics = evaluate_lm(model, val_blocks, batch_size, device, autocast_ctx)
            final_val_metrics = val_metrics
            eval_row = {
                "run_name": run_name,
                "step": step,
                "tokens_seen": tokens_seen,
                "val_loss": val_metrics["loss"],
                "val_perplexity": val_metrics["perplexity"],
            }
            if bleu_eval_fn is not None:
                final_test_bleu = bleu_eval_fn(model)
                eval_row["test_bleu"] = final_test_bleu
            append_jsonl(log_path.replace(".jsonl", "_eval.jsonl"), eval_row)
            next_eval_at += eval_interval_tokens

        if local_checkpoint_dir and step % checkpoint_interval_steps == 0:
            ckpt_path = save_checkpoint(
                model, optimizer, step, tokens_seen,
                local_dir=f"{local_checkpoint_dir}/{run_name}",
            )
            if hub_repo_id:
                push_checkpoint_to_hub(ckpt_path, hub_repo_id)

    pbar.close()
    elapsed = time.time() - t_start

    return {
        "run_name": run_name,
        "elapsed_seconds": elapsed,
        "tokens_seen": tokens_seen,
        "steps": step,
        "peak_memory_mb": get_peak_memory_mb(device),
        "tokens_per_second": tokens_seen / elapsed,
        "final_val_loss": final_val_metrics["loss"],
        "final_val_perplexity": final_val_metrics["perplexity"],
        "final_test_bleu": final_test_bleu,
    }
