"""Milestone 3.7: optimizer profiling — per-step time (split into forward,
backward, and optimizer-update time) and peak memory, for all 4 optimizers on
the same dense model, batch size, sequence length, precision, and hardware.

Does not require trained checkpoints or real data (timing/memory don't depend
on weight or token values, only shapes), so this can run standalone on a fresh
GPU runtime, mirroring scripts/profile_moe.py.

Usage:
    python scripts/profile_optimizers.py --config configs/optimizers.yaml
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from src.models.transformer import DecoderOnlyTransformer, dense_ffn_factory
from src.optimizers.build import build_optimizer_for_config
from src.profiling.benchmarks import StepTimer, get_peak_memory_mb, reset_peak_memory

GPT2_VOCAB_SIZE = 50257


def build_dense_model(model_cfg: dict, vocab_size: int) -> DecoderOnlyTransformer:
    # Duplicated from scripts/train_optimizer.py (scripts/ isn't an importable
    # package) — keep in sync if the model construction changes.
    return DecoderOnlyTransformer(
        vocab_size=vocab_size,
        d_model=model_cfg["d_model"],
        n_layers=model_cfg["n_layers"],
        n_heads=model_cfg["n_heads"],
        max_seq_len=model_cfg["max_seq_len"],
        ffn_factory=dense_ffn_factory(model_cfg["d_model"], model_cfg["d_ff"], dropout=model_cfg.get("dropout", 0.0)),
        dropout=model_cfg.get("dropout", 0.0),
    )


def time_optimizer(model, optimizer, batch_size: int, seq_len: int, vocab_size: int, device: str,
                    warmup_steps: int = 5, timed_steps: int = 20):
    model.to(device).train()
    timer = StepTimer(device)

    def run_step(record: bool):
        block = torch.randint(0, vocab_size, (batch_size, seq_len + 1), device=device)
        input_ids, targets = block[:, :-1], block[:, 1:]

        optimizer.zero_grad(set_to_none=True)

        if record:
            timer.start()
        logits, aux_loss = model(input_ids)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1)) + aux_loss
        if record:
            fwd_t = timer.stop()
            timer.start()
        loss.backward()
        if record:
            bwd_t = timer.stop()
            timer.start()
        optimizer.step()
        if record:
            step_t = timer.stop()
            return fwd_t, bwd_t, step_t
        return None

    for _ in range(warmup_steps):
        run_step(record=False)

    reset_peak_memory(device)
    total_timer = StepTimer(device)
    fwd_times, bwd_times, step_times, total_times = [], [], [], []
    for _ in range(timed_steps):
        total_timer.start()
        fwd_t, bwd_t, step_t = run_step(record=True)
        total_t = total_timer.stop()
        fwd_times.append(fwd_t)
        bwd_times.append(bwd_t)
        step_times.append(step_t)
        total_times.append(total_t)
    peak_mem = get_peak_memory_mb(device)

    n = timed_steps
    avg_total = sum(total_times) / n
    tokens_per_step = batch_size * seq_len
    return {
        "fwd_ms": sum(fwd_times) / n * 1000,
        "bwd_ms": sum(bwd_times) / n * 1000,
        "optimizer_step_ms": sum(step_times) / n * 1000,
        "total_step_ms": avg_total * 1000,
        "tokens_per_second": tokens_per_step / avg_total,
        "peak_memory_mb": peak_mem,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/optimizers.yaml")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--timed-steps", type=int, default=20)
    parser.add_argument("--out-dir", default="results/figures")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    seq_len = cfg["model"]["max_seq_len"]
    vocab_size = GPT2_VOCAB_SIZE
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {args.device}, batch_size={args.batch_size}, seq_len={seq_len}")
    results = {}
    for opt_cfg in cfg["optimizers"]:
        name = opt_cfg["name"]
        print(f"\n=== Profiling optimizer: {name} ({opt_cfg['algorithm']}) ===")
        torch.manual_seed(cfg["seed"])
        model = build_dense_model(cfg["model"], vocab_size)
        optimizer = build_optimizer_for_config(model, opt_cfg)
        stats = time_optimizer(
            model, optimizer, args.batch_size, seq_len, vocab_size, args.device,
            warmup_steps=args.warmup_steps, timed_steps=args.timed_steps,
        )
        results[name] = stats
        print(stats)
        del model, optimizer
        if args.device == "cuda":
            torch.cuda.empty_cache()

    print("\n=== Profiling summary ===")
    header = f"{'optimizer':<18}{'fwd_ms':>10}{'bwd_ms':>10}{'opt_step_ms':>13}{'total_ms':>11}{'tok_s':>12}{'peak_mem_mb':>13}"
    print(header)
    for name, stats in results.items():
        print(
            f"{name:<18}{stats['fwd_ms']:>10.2f}{stats['bwd_ms']:>10.2f}{stats['optimizer_step_ms']:>13.2f}"
            f"{stats['total_step_ms']:>11.2f}{stats['tokens_per_second']:>12,.0f}{stats['peak_memory_mb']:>13,.0f}"
        )

    (out_dir / "optimizer_profiling.json").write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_dir / 'optimizer_profiling.json'}")


if __name__ == "__main__":
    main()
