"""Train the 5 MoE/dense FFN configurations on the Vi/Ja -> En translation task.

Usage (Colab):
    # Pilot first — short run to estimate CU cost before locking a token budget:
    python scripts/train_moe.py --config configs/moe.yaml --pilot --pilot-tokens 200000

    # Pilot a single variant only (faster iteration):
    python scripts/train_moe.py --config configs/moe.yaml --pilot --pilot-tokens 200000 --variant dense

    # Full run, once configs/moe.yaml's training.token_budget is set from the pilot:
    python scripts/train_moe.py --config configs/moe.yaml --hub-prefix <your-hf-username>/moe
"""

import argparse
from pathlib import Path

import torch
import yaml

from src.data.datasets import load_moe_translation_dataset
from src.data.tokenizer import SentencePieceTokenizerWrapper, train_sentencepiece_tokenizer
from src.models.build import build_model_for_variant
from src.training.checkpointing import hub_repo_id_for
from src.training.data_utils import tokenize_and_pack
from src.training.train import train_model

TOKENIZER_TRAIN_SAMPLE_SIZE = 200_000  # subsample for speed; training-data-only, per spec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/moe.yaml")
    parser.add_argument("--pilot", action="store_true", help="Run a short pilot (overrides token_budget)")
    parser.add_argument("--pilot-tokens", type=int, default=200_000)
    parser.add_argument("--variant", default=None, help="Run only this variant name")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hub-prefix", default=None, help="Overrides checkpointing.hub_repo_prefix")
    parser.add_argument("--val-subset", type=int, default=2000, help="Val examples used for packing (speed)")
    parser.add_argument(
        "--train-subset", type=int, default=None,
        help="Limit train examples used for packing (for fast local dry-runs; omit for real runs)",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    torch.manual_seed(cfg["seed"])

    print(f"Device: {args.device}")
    print("Loading MoE translation dataset...")
    ds = load_moe_translation_dataset(max_chars=cfg["data"]["max_chars"], min_chars=cfg["data"]["min_chars"])
    print({split: len(ds[split]) for split in ds})

    tok_cfg = cfg["tokenizer"]
    tok_model_path = tok_cfg["save_path"] + ".model"
    if not Path(tok_model_path).exists():
        print(f"Training SentencePiece tokenizer (vocab_size={tok_cfg['vocab_size']})...")
        sample = ds["train"]["text"][:TOKENIZER_TRAIN_SAMPLE_SIZE]
        train_sentencepiece_tokenizer(sample, tok_cfg["vocab_size"], tok_cfg["save_path"])
    else:
        print(f"Using existing tokenizer at {tok_model_path}")
    tokenizer = SentencePieceTokenizerWrapper(tok_model_path)

    seq_len = cfg["model"]["max_seq_len"]
    print("Packing train/val token blocks...")
    train_texts = ds["train"]["text"]
    if args.train_subset:
        train_texts = train_texts[: args.train_subset]
    train_blocks = tokenize_and_pack(train_texts, tokenizer.encode, seq_len)
    val_texts = ds["validation"]["text"][: args.val_subset]
    val_blocks = tokenize_and_pack(val_texts, tokenizer.encode, seq_len)
    print(f"train_blocks={tuple(train_blocks.shape)} val_blocks={tuple(val_blocks.shape)}")

    token_budget = args.pilot_tokens if args.pilot else cfg["training"]["token_budget"]
    if token_budget is None:
        raise ValueError(
            "training.token_budget is null in the config and --pilot was not passed. "
            "Run --pilot first, then set training.token_budget in configs/moe.yaml."
        )

    variants = cfg["moe"]["variants"]
    if args.variant:
        variants = [v for v in variants if v["name"] == args.variant]
        if not variants:
            raise ValueError(f"No variant named '{args.variant}' in config")

    log_path = cfg["training"]["log_path"]
    if args.pilot:
        log_path = log_path.replace(".jsonl", "_pilot.jsonl")

    hub_prefix = args.hub_prefix or cfg["checkpointing"].get("hub_repo_prefix")

    results = []
    for variant in variants:
        print(f"\n=== Training variant: {variant['name']} ===")
        model = build_model_for_variant(cfg["model"], variant, tokenizer.vocab_size)
        param_counts = model.count_parameters()
        print(f"Parameter counts: {param_counts}")

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg["training"]["lr"], weight_decay=cfg["training"]["weight_decay"]
        )

        hub_repo_id = hub_repo_id_for(hub_prefix, variant["name"]) if hub_prefix else None
        eval_interval = cfg["training"]["eval_interval_tokens"] or max(token_budget // 5, 1)

        summary = train_model(
            model,
            optimizer,
            train_blocks,
            val_blocks,
            token_budget=token_budget,
            batch_size=cfg["training"]["batch_size"],
            lambda_aux=cfg["moe"]["lambda_aux"],
            precision=cfg["training"]["precision"],
            device=args.device,
            log_path=log_path,
            run_name=variant["name"],
            eval_interval_tokens=eval_interval,
            checkpoint_interval_steps=cfg["training"]["checkpoint_interval_steps"],
            grad_accum_steps=cfg["training"]["grad_accum_steps"],
            hub_repo_id=hub_repo_id,
            local_checkpoint_dir=None if args.pilot else cfg["checkpointing"]["local_backup_dir"],
            seed=cfg["seed"],
        )
        summary["total_params"] = param_counts["total"]
        results.append(summary)
        print(summary)

    print("\n=== Summary across variants ===")
    for r in results:
        print(
            f"{r['run_name']:<15} tokens/s={r['tokens_per_second']:.0f}  "
            f"peak_mem_mb={r['peak_memory_mb']:.0f}  elapsed_s={r['elapsed_seconds']:.1f}  "
            f"final_val_loss={r['final_val_loss']:.4f}  total_params={r['total_params']:,}"
        )

    if args.pilot:
        print("\nPilot complete. Use tokens_per_second and peak_memory_mb above, plus the")
        print("actual Colab CU rate, to estimate the full-run cost for all 5 variants before")
        print("setting training.token_budget in configs/moe.yaml. Record the decision in")
        print("PROGRESS.md's experiment ledger.")


if __name__ == "__main__":
    main()
