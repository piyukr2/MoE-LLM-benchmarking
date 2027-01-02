"""Tests for src/evaluation/metrics.py, in particular the continuation-BLEU
eval wired into Milestone 3's optimizer training (train_optimizer.py)."""

import pytest
import torch

from src.evaluation.metrics import compute_bleu, make_continuation_bleu_fn
from src.models.transformer import DecoderOnlyTransformer, dense_ffn_factory


def build_tiny_model(vocab_size: int = 64, d_model: int = 32, n_layers: int = 2, n_heads: int = 4, max_seq_len: int = 16):
    return DecoderOnlyTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        max_seq_len=max_seq_len,
        ffn_factory=dense_ffn_factory(d_model, d_ff=4 * d_model),
    )


class DummyTokenizer:
    """Minimal tokenizer stand-in: each token id maps to its own word, so
    decoded text differs iff the token ids differ (and BLEU is meaningful)."""

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"tok{i}" for i in ids)


def test_compute_bleu_is_100_for_identical_hypothesis_and_reference():
    hyps = ["the cat sat on the mat"]
    refs = ["the cat sat on the mat"]
    assert compute_bleu(hyps, refs) == pytest.approx(100.0)


def test_compute_bleu_is_low_for_unrelated_text():
    hyps = ["completely unrelated words here"]
    refs = ["the cat sat on the mat"]
    assert compute_bleu(hyps, refs) < 10.0


def test_continuation_bleu_fn_returns_float_in_valid_range():
    torch.manual_seed(0)
    model = build_tiny_model()
    test_blocks = torch.randint(0, 64, (5, 16))
    tokenizer = DummyTokenizer()

    bleu_fn = make_continuation_bleu_fn(
        test_blocks, tokenizer, device="cpu", prompt_len=8, max_new_tokens=8, n_examples=5,
    )
    score = bleu_fn(model)
    assert isinstance(score, float)
    assert 0.0 <= score <= 100.0


def test_continuation_bleu_fn_clamps_lengths_to_block_size():
    """prompt_len + max_new_tokens must not exceed the block length (and
    therefore the model's max_seq_len) even if requested larger."""
    torch.manual_seed(0)
    model = build_tiny_model(max_seq_len=16)
    test_blocks = torch.randint(0, 64, (3, 16))
    tokenizer = DummyTokenizer()

    # Requesting far more than the block supports should not error or exceed
    # max_seq_len during generation.
    bleu_fn = make_continuation_bleu_fn(
        test_blocks, tokenizer, device="cpu", prompt_len=100, max_new_tokens=100, n_examples=3,
    )
    score = bleu_fn(model)
    assert isinstance(score, float)


def test_continuation_bleu_fn_leaves_model_in_train_mode():
    torch.manual_seed(0)
    model = build_tiny_model()
    model.train()
    test_blocks = torch.randint(0, 64, (3, 16))
    tokenizer = DummyTokenizer()

    bleu_fn = make_continuation_bleu_fn(
        test_blocks, tokenizer, device="cpu", prompt_len=8, max_new_tokens=4, n_examples=3,
    )
    bleu_fn(model)
    assert model.training is True
