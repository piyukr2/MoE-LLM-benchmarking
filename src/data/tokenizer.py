"""Tokenizer training/loading utilities.

Task 1 (MoE, Vietnamese + Japanese + English): trains a SentencePiece BPE
tokenizer on the training split only, so it correctly handles Vietnamese
diacritics and Japanese script without relying on a pretrained multilingual
tokenizer.

Task 2 (Optimizers, English only): uses the standard GPT-2 tokenizer — there
is no multilingual requirement, and training a from-scratch tokenizer would
spend time/compute without changing the optimizer comparison's conclusions.
"""

import io
from pathlib import Path

import sentencepiece as spm
from transformers import GPT2TokenizerFast, PreTrainedTokenizerFast


def train_sentencepiece_tokenizer(
    texts: list[str],
    vocab_size: int,
    save_path: str,
    model_type: str = "bpe",
) -> str:
    """Train a SentencePiece tokenizer on the given texts (training split ONLY —
    caller must not pass validation/test text, to avoid tokenizer leakage).

    Writes `{save_path}.model` and `{save_path}.vocab`. Returns the path to the
    `.model` file. Handles Vietnamese/Japanese via SentencePiece's
    byte-fallback + raw Unicode training, no language-specific preprocessing.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    sentence_iterator = iter(texts)
    spm.SentencePieceTrainer.train(
        sentence_iterator=sentence_iterator,
        model_prefix=str(save_path),
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=0.9995,  # high coverage needed for Japanese kanji
        byte_fallback=True,        # avoids <unk> explosions on rare CJK/Vi chars
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<bos>",
        eos_piece="<eos>",
    )
    return f"{save_path}.model"


class SentencePieceTokenizerWrapper:
    """Minimal wrapper exposing the encode/decode interface the training code needs."""

    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor(model_file=model_path)
        self.pad_id = self.sp.pad_id()
        self.unk_id = self.sp.unk_id()
        self.bos_id = self.sp.bos_id()
        self.eos_id = self.sp.eos_id()
        self.vocab_size = self.sp.get_piece_size()

    def encode(self, text: str, add_eos: bool = True) -> list[int]:
        ids = self.sp.encode(text, out_type=int)
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: list[int]) -> str:
        ids = [i for i in ids if i not in (self.pad_id, self.eos_id, self.bos_id)]
        return self.sp.decode(ids)


def load_gpt2_tokenizer() -> PreTrainedTokenizerFast:
    """Load the standard GPT-2 tokenizer for the optimizer task (English only)."""
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok
