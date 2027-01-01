"""Small decoder-only Transformer shared by the MoE and optimizer tasks.

The FFN sub-layer is configurable: pass any nn.Module whose forward returns
`(output, aux_loss)` where `aux_loss` is a scalar tensor (0.0 for the dense
baseline, a load-balancing loss for MoE variants — see src/models/moe.py).
This keeps the non-FFN architecture identical across all five FFN variants,
as required by the project spec.
"""

import torch
import torch.nn as nn

from src.models.attention import CausalSelfAttention


class DenseFFN(nn.Module):
    """Standard two-layer MLP feed-forward network (the dense baseline)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        h = self.act(self.fc1(x))
        h = self.fc2(h)
        h = self.dropout(h)
        # aux_loss = 0.0 keeps the interface identical to MoE FFN variants.
        aux_loss = x.new_zeros(())
        return h, aux_loss


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block: attention + residual, then FFN + residual."""

    def __init__(self, d_model: int, n_heads: int, ffn: nn.Module, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = ffn
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        x = x + self.dropout(self.attn(self.norm1(x)))
        ffn_out, aux_loss = self.ffn(self.norm2(x))
        x = x + self.dropout(ffn_out)
        return x, aux_loss


class DecoderOnlyTransformer(nn.Module):
    """Decoder-only Transformer with learned token + positional embeddings.

    `ffn_factory` is called once per layer with no arguments and must return
    a fresh nn.Module implementing the FFN interface described above. This
    lets callers plug in DenseFFN for the baseline or an MoE layer (see
    src/models/moe.py) without changing this class.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        max_seq_len: int,
        ffn_factory,
        dropout: float = 0.0,
        tie_weights: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ffn_factory(), dropout=dropout)
            for _ in range(n_layers)
        ])

        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        if tie_weights:
            self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor):
        """input_ids: (batch, seq_len) -> logits: (batch, seq_len, vocab_size), total_aux_loss."""
        batch, seq_len = input_ids.shape
        if seq_len > self.max_seq_len:
            raise ValueError(f"seq_len ({seq_len}) exceeds max_seq_len ({self.max_seq_len})")

        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        x = self.dropout(x)

        total_aux_loss = x.new_zeros(())
        for block in self.blocks:
            x, aux_loss = block(x)
            total_aux_loss = total_aux_loss + aux_loss

        x = self.norm_f(x)
        logits = self.lm_head(x)
        return logits, total_aux_loss

    def count_parameters(self) -> dict:
        """Return total and per-component parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        embedding = sum(p.numel() for p in self.token_emb.parameters()) + sum(
            p.numel() for p in self.pos_emb.parameters()
        )
        return {"total": total, "embedding": embedding, "non_embedding": total - embedding}


def dense_ffn_factory(d_model: int, d_ff: int, dropout: float = 0.0):
    """Returns a zero-arg factory producing DenseFFN instances, for use as ffn_factory."""
    return lambda: DenseFFN(d_model, d_ff, dropout=dropout)
