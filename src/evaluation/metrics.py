"""Loss/perplexity/BLEU metrics shared by the MoE and optimizer training loops."""

import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate_lm(model, val_blocks: torch.Tensor, batch_size: int, device: str, autocast_ctx) -> dict:
    """Compute mean per-token cross-entropy loss and perplexity over val_blocks.
    val_blocks: (n_blocks, seq_len + 1), same packing as tokenize_and_pack."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    n = val_blocks.shape[0]

    for i in range(0, n, batch_size):
        batch = val_blocks[i : i + batch_size].to(device)
        input_ids, targets = batch[:, :-1], batch[:, 1:]
        with autocast_ctx:
            logits, _ = model(input_ids)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1),
                reduction="sum",
            )
        total_loss += loss.item()
        total_tokens += targets.numel()

    model.train()
    avg_loss = total_loss / total_tokens
    return {"loss": avg_loss, "perplexity": math.exp(min(avg_loss, 20.0))}  # cap to avoid overflow


def compute_bleu(hypotheses: list[str], references: list[str]) -> float:
    """Corpus-level BLEU via sacrebleu. references: one reference per hypothesis."""
    import sacrebleu

    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    return bleu.score
