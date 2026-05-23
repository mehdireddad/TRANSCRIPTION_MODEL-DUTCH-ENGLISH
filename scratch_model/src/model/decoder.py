"""Text decoder: Transformer decoder with masked self-attention + cross-attention."""

import torch
import torch.nn as nn

from src.model.attention import MultiHeadAttention, generate_causal_mask
from src.model.positional import SinusoidalPositionalEncoding


class DecoderBlock(nn.Module):
    """Single transformer decoder block with pre-norm.

    Contains: masked self-attention -> cross-attention -> feed-forward.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()

        # Masked self-attention
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # Cross-attention (attends to encoder output)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # Feed-forward
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm3 = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        encoder_out: torch.Tensor,
        causal_mask: torch.Tensor = None,
        target_padding_mask: torch.Tensor = None,
        encoder_padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Decoder input [B, S, d_model]
            encoder_out: Encoder output [B, T, d_model]
            causal_mask: [S, S] upper-triangular mask. True = masked.
            target_padding_mask: [B, S] True = padding in target.
            encoder_padding_mask: [B, T] True = padding in encoder output.

        Returns:
            [B, S, d_model]
        """
        # Masked self-attention
        residual = x
        x = self.norm1(x)
        x = self.self_attn(
            x, x, x,
            mask=causal_mask,
            key_padding_mask=target_padding_mask,
        )
        x = residual + x

        # Cross-attention
        residual = x
        x = self.norm2(x)
        x = self.cross_attn(
            x, encoder_out, encoder_out,
            key_padding_mask=encoder_padding_mask,
        )
        x = residual + x

        # Feed-forward
        residual = x
        x = self.norm3(x)
        x = self.ff(x)
        x = residual + x

        return x


class TextDecoder(nn.Module):
    """Full text decoder: Token embedding + N transformer decoder blocks + output projection.

    Input:  Token IDs [B, S] + Encoder output [B, T, d_model]
    Output: Logits [B, S, vocab_size]
    """

    def __init__(
        self,
        vocab_size: int = 5000,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_len: int = 448,
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len, dropout)

        self.layers = nn.ModuleList([
            DecoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size, bias=False)

        # Tie weights between embedding and output projection
        self.output_proj.weight = self.token_embedding.weight

    def forward(
        self,
        token_ids: torch.Tensor,
        encoder_out: torch.Tensor,
        target_padding_mask: torch.Tensor = None,
        encoder_padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            token_ids: [B, S] input token IDs.
            encoder_out: [B, T, d_model] encoder hidden states.
            target_padding_mask: [B, S] True = padding in target.
            encoder_padding_mask: [B, T] True = padding in encoder output.

        Returns:
            logits: [B, S, vocab_size]
        """
        S = token_ids.shape[1]

        # Token embedding + positional encoding
        x = self.token_embedding(token_ids)  # [B, S, d_model]
        x = self.pos_encoding(x)

        # Causal mask
        causal_mask = generate_causal_mask(S, device=token_ids.device)

        # Decoder blocks
        for layer in self.layers:
            x = layer(
                x, encoder_out,
                causal_mask=causal_mask,
                target_padding_mask=target_padding_mask,
                encoder_padding_mask=encoder_padding_mask,
            )

        x = self.final_norm(x)
        logits = self.output_proj(x)  # [B, S, vocab_size]

        return logits
