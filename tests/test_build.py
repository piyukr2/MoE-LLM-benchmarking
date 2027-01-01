"""Verifies the config-driven model builder produces all 5 FFN variants correctly,
and that configs 1-4 have comparable total params while config 5 matches dense's
active params (not total params) — the spec's core MoE requirement."""

import yaml

from src.models.build import build_model_for_variant


def _load_moe_config():
    with open("configs/moe.yaml") as f:
        return yaml.safe_load(f)


def test_all_five_variants_build_and_run_forward():
    cfg = _load_moe_config()
    model_cfg = cfg["model"]
    vocab_size = cfg["tokenizer"]["vocab_size"]

    import torch

    input_ids = torch.randint(0, vocab_size, (2, 8))
    for variant in cfg["moe"]["variants"]:
        model = build_model_for_variant(model_cfg, variant, vocab_size)
        logits, aux_loss = model(input_ids)
        assert logits.shape == (2, 8, vocab_size)
        assert aux_loss.dim() == 0


def test_configs_1_to_4_have_comparable_total_params():
    cfg = _load_moe_config()
    model_cfg = cfg["model"]
    vocab_size = cfg["tokenizer"]["vocab_size"]

    totals = {}
    for variant in cfg["moe"]["variants"]:
        model = build_model_for_variant(model_cfg, variant, vocab_size)
        totals[variant["name"]] = model.count_parameters()["total"]

    first_four = [totals["dense"], totals["moe_top1"], totals["moe_top2"], totals["shared_routed"]]
    spread = (max(first_four) - min(first_four)) / min(first_four)
    assert spread < 0.01, f"Configs 1-4 total params differ by {spread:.2%}, expected < 1%"


def test_config_5_total_params_differs_but_is_documented():
    """Config 5 is explicitly allowed (by the spec) to have a different total
    param count, as long as ACTIVE params match the dense baseline — checked
    via the d_ff_expert value computed in configs/moe.yaml."""
    cfg = _load_moe_config()
    model_cfg = cfg["model"]
    vocab_size = cfg["tokenizer"]["vocab_size"]

    dense_variant = next(v for v in cfg["moe"]["variants"] if v["name"] == "dense")
    matched_variant = next(v for v in cfg["moe"]["variants"] if v["name"] == "moe_matched")

    dense_model = build_model_for_variant(model_cfg, dense_variant, vocab_size)
    matched_model = build_model_for_variant(model_cfg, matched_variant, vocab_size)

    d_model = model_cfg["d_model"]
    n_layers = model_cfg["n_layers"]
    dense_d_ff = model_cfg["d_ff"]

    def ffn_params(d_ff):
        return 2 * d_model * d_ff + d_ff + d_model

    dense_active = ffn_params(dense_d_ff) * n_layers
    matched_active = ffn_params(matched_variant["d_ff_expert"]) * matched_variant["top_k"] * n_layers

    active_diff = abs(matched_active - dense_active) / dense_active
    assert active_diff < 0.01, f"Config 5 active params differ from dense by {active_diff:.2%}, expected < 1%"

    # And total params SHOULD differ meaningfully (sanity check our own setup assumption).
    total_diff = abs(matched_model.count_parameters()["total"] - dense_model.count_parameters()["total"])
    assert total_diff > 0
