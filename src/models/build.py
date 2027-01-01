"""Builds a DecoderOnlyTransformer from a moe.yaml variant entry."""

from src.models.moe import moe_ffn_factory
from src.models.transformer import DecoderOnlyTransformer, dense_ffn_factory


def build_model_for_variant(model_cfg: dict, variant_cfg: dict, vocab_size: int) -> DecoderOnlyTransformer:
    """model_cfg: the `model:` section of moe.yaml. variant_cfg: one entry
    from `moe.variants` (e.g. {"name": "moe_top1", "type": "moe", ...})."""
    d_model = model_cfg["d_model"]
    n_layers = model_cfg["n_layers"]
    n_heads = model_cfg["n_heads"]
    max_seq_len = model_cfg["max_seq_len"]
    dropout = model_cfg.get("dropout", 0.0)

    variant_type = variant_cfg["type"]
    if variant_type == "dense":
        ffn_factory = dense_ffn_factory(d_model, model_cfg["d_ff"], dropout=dropout)
    elif variant_type == "moe":
        ffn_factory = moe_ffn_factory(
            d_model=d_model,
            d_ff_expert=variant_cfg["d_ff_expert"],
            num_routed_experts=variant_cfg["num_routed_experts"],
            top_k=variant_cfg["top_k"],
            num_shared_experts=0,
            dropout=dropout,
        )
    elif variant_type == "shared_moe":
        ffn_factory = moe_ffn_factory(
            d_model=d_model,
            d_ff_expert=variant_cfg["d_ff_expert"],
            num_routed_experts=variant_cfg["num_routed_experts"],
            top_k=variant_cfg["top_k"],
            num_shared_experts=variant_cfg["num_shared_experts"],
            dropout=dropout,
        )
    else:
        raise ValueError(f"Unknown FFN variant type: {variant_type}")

    return DecoderOnlyTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        max_seq_len=max_seq_len,
        ffn_factory=ffn_factory,
        dropout=dropout,
    )
