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


@torch.no_grad()
def _generate_greedy(model, prompt_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    """Minimal no-cache greedy decoding loop, used only for the continuation-BLEU
    eval below. Milestone 4 implements the project's actual decoding strategies
    (greedy/top-k/top-p/beam, with a KV-cache) in src/decoding/ — this helper
    predates that and is deliberately kept separate and simple."""
    model.eval()
    generated = prompt_ids
    for _ in range(max_new_tokens):
        logits, _ = model(generated)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=1)
    model.train()
    return generated


def make_continuation_bleu_fn(
    test_blocks: torch.Tensor,
    tokenizer,
    device: str,
    prompt_len: int = 64,
    max_new_tokens: int = 64,
    n_examples: int = 50,
):
    """Build a `bleu_eval_fn(model) -> float` closure for train_model.

    The optimizer task's corpus (browndw/human-ai-parallel-corpus) is plain
    English text, not a translation dataset, so there is no natural source/target
    pair for BLEU. Per the spec ("Test BLEU versus tokens seen, where the
    task/evaluation setup supports it"), we use a standard proxy for this kind of
    task: split each held-out test block into a prompt and a reference
    continuation, greedily generate a continuation of the same length from the
    prompt alone, and score it against the reference with corpus BLEU. This is a
    rough measure of next-token-prediction quality, not translation quality;
    packed blocks may also cross document boundaries (same caveat as training).
    """
    block_len = test_blocks.shape[1]
    prompt_len = min(prompt_len, block_len - 1)
    max_new_tokens = min(max_new_tokens, block_len - prompt_len)
    n_examples = min(n_examples, test_blocks.shape[0])
    subset = test_blocks[:n_examples]
    prompts = subset[:, :prompt_len].to(device)
    reference_ids = subset[:, prompt_len : prompt_len + max_new_tokens]
    references = [tokenizer.decode(ids.tolist(), skip_special_tokens=True) for ids in reference_ids]

    def bleu_eval_fn(model) -> float:
        generated = _generate_greedy(model, prompts, max_new_tokens)
        hyp_ids = generated[:, prompt_len:]
        hypotheses = [tokenizer.decode(ids.tolist(), skip_special_tokens=True) for ids in hyp_ids.cpu()]
        return compute_bleu(hypotheses, references)

    return bleu_eval_fn
