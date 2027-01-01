"""Builds one of the four from-scratch optimizers from a config entry."""

import torch.nn as nn

from src.optimizers.custom_optimizers import AdamW, Lion, MARS, Muon


def build_optimizer_for_config(model: nn.Module, opt_cfg: dict):
    """opt_cfg: one entry from optimizers.yaml's `optimizers` list."""
    algorithm = opt_cfg["algorithm"]

    if algorithm == "adamw":
        return AdamW(
            model.parameters(),
            lr=opt_cfg["lr"],
            betas=tuple(opt_cfg["betas"]),
            eps=opt_cfg["eps"],
            weight_decay=opt_cfg["weight_decay"],
        )
    if algorithm == "mars":
        return MARS(
            model.parameters(),
            lr=opt_cfg["lr"],
            betas=tuple(opt_cfg["betas"]),
            eps=opt_cfg["eps"],
            weight_decay=opt_cfg["weight_decay"],
            gamma=opt_cfg["gamma"],
            betas_1d=tuple(opt_cfg["betas_1d"]),
            weight_decay_1d=opt_cfg["weight_decay_1d"],
        )
    if algorithm == "lion":
        return Lion(
            model.parameters(),
            lr=opt_cfg["lr"],
            betas=tuple(opt_cfg["betas"]),
            weight_decay=opt_cfg["weight_decay"],
        )
    if algorithm == "muon":
        # Embeddings and the (tied) LM head are excluded from orthogonalization
        # and routed to Muon's internal AdamW fallback, matching standard practice.
        adamw_params = list(model.token_emb.parameters()) + list(model.pos_emb.parameters())
        return Muon(
            model.parameters(),
            lr=opt_cfg["lr"],
            momentum=opt_cfg["momentum"],
            weight_decay=opt_cfg["weight_decay"],
            ns_steps=opt_cfg["ns_steps"],
            adamw_params=adamw_params,
            adamw_lr=opt_cfg["adamw_lr"],
            adamw_betas=tuple(opt_cfg["adamw_betas"]),
            adamw_eps=opt_cfg["adamw_eps"],
            adamw_weight_decay=opt_cfg["adamw_weight_decay"],
        )
    raise ValueError(f"Unknown optimizer algorithm: {algorithm}")
