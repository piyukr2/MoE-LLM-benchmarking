"""Milestone 2.7: MoE profiling — forward-only and forward+backward timing,
tokens/sec, peak memory, and router/dispatch overhead, for all 5 FFN configs.

Does not require trained checkpoints (timing/memory don't depend on weight
values, only shapes), so this can run standalone on a fresh GPU runtime.

Usage:
    python scripts/profile_moe.py --config configs/moe.yaml
"""

import argparse
import json
from pathlib import Path

import torch
import yaml

from src.models.build import build_model_for_variant
from src.profiling.benchmarks import StepTimer, get_peak_memory_mb, reset_peak_memory


def time_variant(model, batch_size: int, seq_len: int, vocab_size: int, device: str,
                  warmup_steps: int = 5, timed_steps: int = 20):
    model.to(device)
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    timer = StepTimer(device)

    # --- forward only ---
    model.eval()
    with torch.no_grad():
        for _ in range(warmup_steps):
            model(input_ids)
        reset_peak_memory(device)
        timer.start()
        for _ in range(timed_steps):
            model(input_ids)
        fwd_only_time = timer.stop() / timed_steps
        fwd_only_peak_mem = get_peak_memory_mb(device)

    # --- forward + backward ---
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for _ in range(warmup_steps):
        optimizer.zero_grad()
        logits, aux_loss = model(input_ids)
        loss = logits.float().pow(2).mean() + aux_loss
        loss.backward()
        optimizer.step()
    reset_peak_memory(device)
    timer.start()
    for _ in range(timed_steps):
        optimizer.zero_grad()
        logits, aux_loss = model(input_ids)
        loss = logits.float().pow(2).mean() + aux_loss
        loss.backward()
        optimizer.step()
    fwd_bwd_time = timer.stop() / timed_steps
    fwd_bwd_peak_mem = get_peak_memory_mb(device)

    tokens_per_step = batch_size * seq_len
    return {
        "fwd_only_ms": fwd_only_time * 1000,
        "fwd_only_tokens_per_sec": tokens_per_step / fwd_only_time,
        "fwd_only_peak_mem_mb": fwd_only_peak_mem,
        "fwd_bwd_ms": fwd_bwd_time * 1000,
        "fwd_bwd_tokens_per_sec": tokens_per_step / fwd_bwd_time,
        "fwd_bwd_peak_mem_mb": fwd_bwd_peak_mem,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/moe.yaml")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--timed-steps", type=int, default=20)
    parser.add_argument("--out-dir", default="results/figures")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    seq_len = cfg["model"]["max_seq_len"]
    vocab_size = cfg["tokenizer"]["vocab_size"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {args.device}, batch_size={args.batch_size}, seq_len={seq_len}")
    results = {}
    for variant in cfg["moe"]["variants"]:
        name = variant["name"]
        print(f"\n=== Profiling: {name} ===")
        torch.manual_seed(cfg["seed"])
        model = build_model_for_variant(cfg["model"], variant, vocab_size)
        stats = time_variant(
            model, args.batch_size, seq_len, vocab_size, args.device,
            warmup_steps=args.warmup_steps, timed_steps=args.timed_steps,
        )
        results[name] = stats
        print(stats)
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()

    print("\n=== Profiling summary (forward+backward) ===")
    header = f"{'variant':<15}{'fwd_ms':>10}{'fwd_bwd_ms':>12}{'fwd_bwd_tok_s':>15}{'fwd_bwd_mem_mb':>16}"
    print(header)
    dense_fwd_bwd_ms = results["dense"]["fwd_bwd_ms"]
    for name, stats in results.items():
        overhead_pct = (stats["fwd_bwd_ms"] / dense_fwd_bwd_ms - 1.0) * 100
        print(
            f"{name:<15}{stats['fwd_only_ms']:>10.2f}{stats['fwd_bwd_ms']:>12.2f}"
            f"{stats['fwd_bwd_tokens_per_sec']:>15,.0f}{stats['fwd_bwd_peak_mem_mb']:>16,.0f}"
            f"  ({overhead_pct:+.1f}% vs dense)"
        )

    (out_dir / "moe_profiling.json").write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_dir / 'moe_profiling.json'}")


if __name__ == "__main__":
    main()
