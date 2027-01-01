"""Milestone 2.6: build the MoE comparison table and training curve plots
from results/raw/moe_train_log.jsonl + moe_train_log_eval.jsonl."""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

RAW_DIR = Path("results/raw")
FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

TOTAL_PARAMS = {
    "dense": 16_831_488,
    "moe_top1": 16_847_616,
    "moe_top2": 16_847_616,
    "shared_routed": 16_845_312,
    "moe_matched": 23_934_720,
}


def load_jsonl(path):
    rows = defaultdict(list)
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            rows[rec["run_name"]].append(rec)
    return rows


def main():
    train = load_jsonl(RAW_DIR / "moe_train_log.jsonl")
    eval_ = load_jsonl(RAW_DIR / "moe_train_log_eval.jsonl")

    variants = list(TOTAL_PARAMS.keys())

    # --- Comparison table ---
    print("\n=== MoE Comparison Table (final values) ===\n")
    header = f"{'variant':<15}{'total_params':>14}{'final_train_loss':>18}{'final_val_loss':>16}{'final_val_ppl':>14}{'avg_tok_s':>12}{'peak_mem_mb':>13}"
    print(header)
    print("-" * len(header))
    table_rows = []
    for v in variants:
        t_recs = train[v]
        e_recs = eval_[v]
        final_train_loss = t_recs[-1]["lm_loss"]
        final_val_loss = e_recs[-1]["val_loss"]
        final_val_ppl = e_recs[-1]["val_perplexity"]
        avg_tok_s = sum(r["tokens_per_second"] for r in t_recs) / len(t_recs)
        peak_mem = max(r["peak_memory_mb"] for r in t_recs)
        row = f"{v:<15}{TOTAL_PARAMS[v]:>14,}{final_train_loss:>18.4f}{final_val_loss:>16.4f}{final_val_ppl:>14.2f}{avg_tok_s:>12,.0f}{peak_mem:>13,.0f}"
        print(row)
        table_rows.append((v, final_train_loss, final_val_loss, final_val_ppl, avg_tok_s, peak_mem))

    # markdown table
    md_lines = [
        "| Variant | Total Params | Final Train Loss | Final Val Loss | Final Val PPL | Avg tok/s | Peak Mem (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for v, ftl, fvl, fvp, ats, pm in table_rows:
        md_lines.append(f"| {v} | {TOTAL_PARAMS[v]:,} | {ftl:.4f} | {fvl:.4f} | {fvp:.2f} | {ats:,.0f} | {pm:,.0f} |")
    (FIG_DIR / "moe_comparison_table.md").write_text("\n".join(md_lines) + "\n")
    print(f"\nWrote {FIG_DIR / 'moe_comparison_table.md'}")

    # --- Training curves: lm_loss vs tokens_seen ---
    plt.figure(figsize=(8, 5))
    for v in variants:
        recs = train[v]
        xs = [r["tokens_seen"] for r in recs]
        ys = [r["lm_loss"] for r in recs]
        plt.plot(xs, ys, label=v, linewidth=1)
    plt.xlabel("Tokens seen")
    plt.ylabel("Train LM loss")
    plt.title("MoE: training loss vs tokens seen")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "moe_train_loss_curves.png", dpi=150)
    plt.close()
    print(f"Wrote {FIG_DIR / 'moe_train_loss_curves.png'}")

    # --- Eval curves: val_loss vs tokens_seen ---
    plt.figure(figsize=(8, 5))
    for v in variants:
        recs = eval_[v]
        xs = [r["tokens_seen"] for r in recs]
        ys = [r["val_loss"] for r in recs]
        plt.plot(xs, ys, marker="o", label=v, linewidth=1.5)
    plt.xlabel("Tokens seen")
    plt.ylabel("Validation loss")
    plt.title("MoE: validation loss vs tokens seen")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "moe_val_loss_curves.png", dpi=150)
    plt.close()
    print(f"Wrote {FIG_DIR / 'moe_val_loss_curves.png'}")

    # --- Throughput / memory bar chart ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    avg_tok_s_list = [r[4] for r in table_rows]
    peak_mem_list = [r[5] for r in table_rows]
    axes[0].bar(variants, avg_tok_s_list, color="steelblue")
    axes[0].set_ylabel("Avg tokens/sec")
    axes[0].set_title("Throughput by variant")
    axes[0].tick_params(axis="x", rotation=30)
    axes[1].bar(variants, peak_mem_list, color="indianred")
    axes[1].set_ylabel("Peak memory (MB)")
    axes[1].set_title("Peak memory by variant")
    axes[1].tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "moe_throughput_memory.png", dpi=150)
    plt.close()
    print(f"Wrote {FIG_DIR / 'moe_throughput_memory.png'}")


if __name__ == "__main__":
    main()
