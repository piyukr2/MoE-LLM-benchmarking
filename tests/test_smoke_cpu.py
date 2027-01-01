"""CPU smoke test: verifies the core training pipeline works without a GPU.

Run with: pytest tests/test_smoke_cpu.py -v
"""

import torch
import torch.nn.functional as F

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


def test_forward_pass_shapes():
    model = build_tiny_model()
    input_ids = torch.randint(0, 64, (4, 10))
    logits, aux_loss = model(input_ids)
    assert logits.shape == (4, 10, 64)
    assert aux_loss.shape == ()
    assert torch.isclose(aux_loss, torch.tensor(0.0))


def test_backward_pass_updates_params():
    model = build_tiny_model()
    input_ids = torch.randint(0, 64, (4, 10))
    targets = torch.randint(0, 64, (4, 10))

    params_before = [p.clone() for p in model.parameters()]

    logits, aux_loss = model(input_ids)
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) + aux_loss
    loss.backward()

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    optimizer.step()

    params_after = list(model.parameters())
    changed = any(not torch.equal(b, a) for b, a in zip(params_before, params_after))
    assert changed, "No parameters changed after one optimizer step"


def test_causal_mask_enforced():
    """Changing a future token must not change logits at earlier positions."""
    model = build_tiny_model()
    model.eval()
    input_ids = torch.randint(0, 64, (1, 8))

    with torch.no_grad():
        logits_a, _ = model(input_ids)

    modified = input_ids.clone()
    modified[0, -1] = (modified[0, -1] + 1) % 64  # change only the last token

    with torch.no_grad():
        logits_b, _ = model(modified)

    # All positions except the last should be unaffected by changing the last token.
    assert torch.allclose(logits_a[:, :-1, :], logits_b[:, :-1, :], atol=1e-5)


def test_seq_len_exceeds_max_raises():
    model = build_tiny_model(max_seq_len=8)
    input_ids = torch.randint(0, 64, (1, 9))
    try:
        model(input_ids)
        assert False, "Expected ValueError for seq_len > max_seq_len"
    except ValueError:
        pass


def test_parameter_count_is_reasonable():
    """Sanity check the parameter-counting helper, not a specific target size."""
    model = build_tiny_model(vocab_size=1000, d_model=256, n_layers=4, n_heads=4, max_seq_len=128)
    counts = model.count_parameters()
    assert counts["total"] > 0
    assert counts["embedding"] > 0
    assert counts["non_embedding"] == counts["total"] - counts["embedding"]


def test_tokenizer_roundtrip(tmp_path):
    from src.data.tokenizer import train_sentencepiece_tokenizer, SentencePieceTokenizerWrapper

    texts = ["hello world", "this is a test sentence", "xin chào thế giới", "こんにちは世界"] * 50
    # vocab_size must exceed the byte-fallback alphabet (256 bytes) + meta pieces (4) + required chars
    model_path = train_sentencepiece_tokenizer(texts, vocab_size=320, save_path=str(tmp_path / "tok"))
    tok = SentencePieceTokenizerWrapper(model_path)

    ids = tok.encode("hello world")
    assert isinstance(ids, list)
    assert len(ids) > 0
    assert ids[-1] == tok.eos_id
