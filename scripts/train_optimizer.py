"""Train the dense Transformer with each of the 4 from-scratch optimizers
(AdamW, MARS, Lion, Muon) on the human-authored half of the parallel corpus.

Usage (Colab):
    # Pilot first:
    python scripts/train_optimizer.py --config configs/optimizers.yaml --pilot --pilot-tokens 200000

    # Pilot a single optimizer only:
    python scripts/train_optimizer.py --config configs/optimizers.yaml --pilot --pilot-tokens 200000 --optimizer adamw

    # Full run, once configs/optimizers.yaml's training.token_budget is set from the pilot:
    python scripts/train_optimizer.py --config configs/optimizers.yaml --hub-prefix <your-hf-username>/optimizer
"""

import argparse

import torch
import yaml

from src.data.datasets import load_optimizer_lm_dataset
from src.data.tokenizer import load_gpt2_tokenizer
from src.evaluation.metrics import make_continuation_bleu_fn
from src.models.transformer import DecoderOnlyTransformer, dense_ffn_factory
from src.optimizers.build import build_optimizer_for_config
from src.training.checkpointing import hub_repo_id_for
from src.training.data_utils import tokenize_and_pack
from src.training.train import train_model


def build_dense_model(model_cfg: dict, vocab_size: int) -> DecoderOnlyTransformer:
    return DecoderOnlyTransformer(
        vocab_size=vocab_size,
        d_model=model_cfg["d_model"],
        n_layers=model_cfg["n_layers"],
        n_heads=model_cfg["n_heads"],
        max_seq_len=model_cfg["max_seq_len"],
        ffn_factory=dense_ffn_factory(model_cfg["d_model"], model_cfg["d_ff"], dropout=model_cfg.get("dropout", 0.0)),
        dropout=model_cfg.get("dropout", 0.0),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/optimizers.yaml")
    parser.add_argument("--pilot", action="store_true", help="Run a short pilot (overrides token_budget)")
    parser.add_argument("--pilot-tokens", type=int, default=200_000)
    parser.add_argument("--optimizer", default=None, help="Run only this optimizer name")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hub-prefix", default=None, help="Overrides checkpointing.hub_repo_prefix")
    parser.add_argument("--val-subset", type=int, default=2000, help="Val examples used for packing (speed)")
    parser.add_argument(
        "--train-subset", type=int, default=None,
        help="Limit train examples used for packing (for fast local dry-runs; omit for real runs)",
    )
    parser.add_argument("--test-subset", type=int, default=500, help="Test examples used for packing (speed)")
    parser.add_argument(
        "--no-bleu", action="store_true",
        help="Skip the continuation-BLEU eval (useful for fast local dry-runs)",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    torch.manual_seed(cfg["seed"])

    print(f"Device: {args.device}")
    print("Loading optimizer LM dataset (human-authored text only)...")
    ds = load_optimizer_lm_dataset(seed=cfg["seed"])
    print({split: len(ds[split]) for split in ds})

    tokenizer = load_gpt2_tokenizer()
    eos_id = tokenizer.eos_token_id

    def tokenize_fn(text: str) -> list[int]:
        return tokenizer.encode(text) + [eos_id]

    seq_len = cfg["model"]["max_seq_len"]
    print("Packing train/val token blocks...")
    train_texts = ds["train"]["text"]
    if args.train_subset:
        train_texts = train_texts[: args.train_subset]
    train_blocks = tokenize_and_pack(train_texts, tokenize_fn, seq_len)
    val_texts = ds["validation"]["text"][: args.val_subset]
    val_blocks = tokenize_and_pack(val_texts, tokenize_fn, seq_len)
    print(f"train_blocks={tuple(train_blocks.shape)} val_blocks={tuple(val_blocks.shape)}")

    bleu_eval_fn = None
    if not args.no_bleu:
        test_texts = ds["test"]["text"][: args.test_subset]
        test_blocks = tokenize_and_pack(test_texts, tokenize_fn, seq_len)
        print(f"test_blocks={tuple(test_blocks.shape)} (for continuation-BLEU eval)")
        bleu_eval_fn = make_continuation_bleu_fn(test_blocks, tokenizer, args.device)

    token_budget = args.pilot_tokens if args.pilot else cfg["training"]["token_budget"]
    if token_budget is None:
        raise ValueError(
            "training.token_budget is null in the config and --pilot was not passed. "
            "Run --pilot first, then set training.token_budget in configs/optimizers.yaml."
        )

    optimizers_cfg = cfg["optimizers"]
    if args.optimizer:
        optimizers_cfg = [o for o in optimizers_cfg if o["name"] == args.optimizer]
        if not optimizers_cfg:
            raise ValueError(f"No optimizer named '{args.optimizer}' in config")

    log_path = cfg["training"]["log_path"]
    if args.pilot:
        log_path = log_path.replace(".jsonl", "_pilot.jsonl")

    hub_prefix = args.hub_prefix or cfg["checkpointing"].get("hub_repo_prefix")

    results = []
    for opt_cfg in optimizers_cfg:
        print(f"\n=== Training optimizer: {opt_cfg['name']} ({opt_cfg['algorithm']}) ===")
        model = build_dense_model(cfg["model"], tokenizer.vocab_size)
        param_counts = model.count_parameters()
        print(f"Parameter counts: {param_counts}")

        optimizer = build_optimizer_for_config(model, opt_cfg)

        hub_repo_id = hub_repo_id_for(hub_prefix, opt_cfg["name"]) if hub_prefix else None
        eval_interval = cfg["training"]["eval_interval_tokens"] or max(token_budget // 5, 1)

        summary = train_model(
            model,
            optimizer,
            train_blocks,
            val_blocks,
            token_budget=token_budget,
            batch_size=cfg["training"]["batch_size"],
            lambda_aux=0.0,  # no MoE aux loss for the dense optimizer-comparison model
            precision=cfg["training"]["precision"],
            device=args.device,
            log_path=log_path,
            run_name=opt_cfg["name"],
            eval_interval_tokens=eval_interval,
            checkpoint_interval_steps=cfg["training"]["checkpoint_interval_steps"],
            grad_accum_steps=cfg["training"]["grad_accum_steps"],
            hub_repo_id=hub_repo_id,
            local_checkpoint_dir=None if args.pilot else cfg["checkpointing"]["local_backup_dir"],
            bleu_eval_fn=bleu_eval_fn,
            seed=cfg["seed"],
        )
        summary["total_params"] = param_counts["total"]
        results.append(summary)
        print(summary)

    print("\n=== Summary across optimizers ===")
    for r in results:
        bleu_str = f"{r['final_test_bleu']:.2f}" if r.get("final_test_bleu") is not None else "n/a"
        print(
            f"{r['run_name']:<18} tokens/s={r['tokens_per_second']:.0f}  "
            f"peak_mem_mb={r['peak_memory_mb']:.0f}  elapsed_s={r['elapsed_seconds']:.1f}  "
            f"final_val_loss={r['final_val_loss']:.4f}  final_test_bleu={bleu_str}  total_params={r['total_params']:,}"
        )

    if args.pilot:
        print("\nPilot complete. Use tokens_per_second and peak_memory_mb above, plus the")
        print("actual Colab CU rate, to estimate the full-run cost for all 4 optimizers before")
        print("setting training.token_budget in configs/optimizers.yaml. Record the decision in")
        print("PROGRESS.md's experiment ledger.")


if __name__ == "__main__":
    main()
