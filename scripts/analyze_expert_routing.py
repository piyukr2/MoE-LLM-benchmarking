"""Milestone 2.6 (Vi/Ja routing analysis + expert heatmaps).

Loads each routed MoE variant's latest local checkpoint, runs eval-mode
forward passes separately over Vietnamese-only and Japanese-only validation
examples, and records each MoEFFN layer's per-expert assignment fraction for
each language. Writes a JSON of the raw per-layer/per-expert fractions and a
heatmap figure (rows=layers, cols=experts) per variant, one subplot per
language, so the two languages are directly comparable.

Requires checkpoints under --checkpoint-dir/<variant_name>/step_*.pt (the
structure src/training/train.py writes, e.g. checkpoints/moe/moe_top2/).

Usage (Colab, after copying checkpoints + tokenizer down from Drive):
    python scripts/analyze_expert_routing.py --config configs/moe.yaml \
        --checkpoint-dir checkpoints/moe --tokenizer-path tokenizer/moe_tokenizer.model \
        --num-examples 2000
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import yaml

from src.data.datasets import load_moe_translation_dataset
from src.data.tokenizer import SentencePieceTokenizerWrapper
from src.models.build import build_model_for_variant
from src.models.moe import MoEFFN
from src.training.data_utils import tokenize_and_pack

ROUTED_VARIANT_TYPES = {"moe", "shared_moe"}


def find_latest_checkpoint(checkpoint_dir: Path, variant_name: str) -> Path:
    variant_dir = checkpoint_dir / variant_name
    ckpts = sorted(variant_dir.glob("step_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {variant_dir}")
    return ckpts[-1]


def moe_layers(model) -> list[MoEFFN]:
    return [block.ffn for block in model.blocks if isinstance(block.ffn, MoEFFN)]


@torch.no_grad()
def routing_fractions_for_language(model, blocks: torch.Tensor, batch_size: int, device: str):
    """Forward eval-mode batches through `model`, accumulate each MoEFFN
    layer's assignment_counts, and return fractions per layer per expert."""
    model.eval()
    layers = moe_layers(model)
    n_experts = layers[0].num_routed_experts
    totals = [torch.zeros(n_experts) for _ in layers]

    n = blocks.shape[0]
    for i in range(0, n, batch_size):
        batch = blocks[i : i + batch_size].to(device)
        inputs = batch[:, :-1]
        model(inputs)
        for layer_idx, layer in enumerate(layers):
            totals[layer_idx] += layer.last_assignment_counts.detach().cpu()

    fractions = []
    for t in totals:
        total = t.sum().item()
        fractions.append((t / total).tolist() if total > 0 else t.tolist())
    return fractions  # list[num_layers] of list[num_experts]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/moe.yaml")
    parser.add_argument("--checkpoint-dir", default="checkpoints/moe")
    parser.add_argument("--tokenizer-path", default="tokenizer/moe_tokenizer.model")
    parser.add_argument("--num-examples", type=int, default=2000, help="Val examples per language")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", default="results/figures")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    tokenizer = SentencePieceTokenizerWrapper(args.tokenizer_path)
    seq_len = cfg["model"]["max_seq_len"]
    checkpoint_dir = Path(args.checkpoint_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading validation split and separating by language...")
    ds = load_moe_translation_dataset(max_chars=cfg["data"]["max_chars"], min_chars=cfg["data"]["min_chars"])
    val = ds["validation"]
    vi_texts = [t for t, lang in zip(val["text"], val["source_lang"]) if lang == "vi"][: args.num_examples]
    ja_texts = [t for t, lang in zip(val["text"], val["source_lang"]) if lang == "ja"][: args.num_examples]
    print(f"vi examples: {len(vi_texts)}, ja examples: {len(ja_texts)}")

    vi_blocks = tokenize_and_pack(vi_texts, tokenizer.encode, seq_len)
    ja_blocks = tokenize_and_pack(ja_texts, tokenizer.encode, seq_len)
    print(f"vi_blocks={tuple(vi_blocks.shape)} ja_blocks={tuple(ja_blocks.shape)}")

    variants = [v for v in cfg["moe"]["variants"] if v["type"] in ROUTED_VARIANT_TYPES]
    all_results = {}

    for variant in variants:
        name = variant["name"]
        print(f"\n=== Routing analysis: {name} ===")
        ckpt_path = find_latest_checkpoint(checkpoint_dir, name)
        print(f"Loading checkpoint: {ckpt_path}")
        model = build_model_for_variant(cfg["model"], variant, tokenizer.vocab_size).to(args.device)
        state = torch.load(ckpt_path, map_location=args.device)
        model.load_state_dict(state["model_state_dict"])

        vi_fracs = routing_fractions_for_language(model, vi_blocks, args.batch_size, args.device)
        ja_fracs = routing_fractions_for_language(model, ja_blocks, args.batch_size, args.device)
        all_results[name] = {"vi": vi_fracs, "ja": ja_fracs}

        # Heatmap: rows=layers, cols=experts, one subplot per language
        n_layers = len(vi_fracs)
        n_experts = len(vi_fracs[0])
        fig, axes = plt.subplots(1, 2, figsize=(3 + n_experts, 2 + 0.5 * n_layers))
        for ax, lang, fracs in ((axes[0], "Vietnamese", vi_fracs), (axes[1], "Japanese", ja_fracs)):
            im = ax.imshow(fracs, cmap="viridis", vmin=0, vmax=1, aspect="auto")
            ax.set_title(lang)
            ax.set_xlabel("Expert")
            ax.set_ylabel("Layer")
            ax.set_xticks(range(n_experts))
            ax.set_yticks(range(n_layers))
            for li in range(n_layers):
                for ei in range(n_experts):
                    ax.text(ei, li, f"{fracs[li][ei]:.2f}", ha="center", va="center",
                             color="white" if fracs[li][ei] < 0.5 else "black", fontsize=8)
        fig.suptitle(f"Expert routing fraction by language — {name}")
        fig.colorbar(im, ax=axes, shrink=0.8, label="fraction of tokens")
        fig.savefig(out_dir / f"expert_heatmap_{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {out_dir / f'expert_heatmap_{name}.png'}")

    (out_dir / "expert_routing_by_language.json").write_text(json.dumps(all_results, indent=2))
    print(f"\nWrote {out_dir / 'expert_routing_by_language.json'}")


if __name__ == "__main__":
    main()
