"""Tokenize-and-pack utility shared by the MoE and optimizer training loops.

Packs tokenized texts into fixed-length contiguous blocks (standard approach
for small-scale LM pretraining): simpler and more throughput-efficient than
padding each example individually, and avoids needing attention-mask logic
for padding in the small model used here.
"""

from typing import Callable

import torch


def tokenize_and_pack(texts: list[str], tokenize_fn: Callable[[str], list[int]], seq_len: int) -> torch.Tensor:
    """Concatenate all tokenized texts (each expected to end with an EOS id,
    added by `tokenize_fn`) into one stream, then split into non-overlapping
    blocks of length seq_len + 1 (model input = block[:-1], target = block[1:]).

    Returns a (n_blocks, seq_len + 1) LongTensor. Any leftover tokens that
    don't fill a final full block are dropped (documented, standard practice).
    """
    all_ids: list[int] = []
    for text in texts:
        all_ids.extend(tokenize_fn(text))

    block_len = seq_len + 1
    n_blocks = len(all_ids) // block_len
    if n_blocks == 0:
        raise ValueError(
            f"Not enough tokens ({len(all_ids)}) to form a single block of length {block_len}. "
            "Provide more text or reduce seq_len."
        )
    all_ids = all_ids[: n_blocks * block_len]
    return torch.tensor(all_ids, dtype=torch.long).view(n_blocks, block_len)


def count_tokens(texts: list[str], tokenize_fn: Callable[[str], list[int]]) -> int:
    """Used for quick budget estimates before actually packing (e.g. to decide
    how much raw text is needed for a given token_budget)."""
    return sum(len(tokenize_fn(t)) for t in texts)
