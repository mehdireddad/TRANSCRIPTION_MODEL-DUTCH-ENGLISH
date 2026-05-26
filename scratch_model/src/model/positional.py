"""Positional encoding for transformer encoder and decoder."""

import math
import torch
import torch.nn as nn


# ============================================================
# Sinusoidal Positional Encoding
#
# Transformers have no built-in sense of order — they process
# all positions in parallel. Without positional encoding,
# "the cat sat on the mat" and "mat the on sat cat the" would
# look identical to the model.
#
# This module adds a unique signal to each position using
# sine and cosine waves of different frequencies:
#
#   PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
#   PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
#
# Why sine/cosine?
# - Each position gets a unique encoding
# - The model can learn to attend to relative positions
#   (because sin(a+b) can be expressed as a function of
#   sin(a) and sin(b))
# - Works for any sequence length (unlike learned embeddings
#   which are fixed to a maximum length)
#
# This encoding is FIXED (not learned) — it's computed once
# and added to the input at every forward pass.
# ============================================================
class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Pre-compute positional encodings for all positions up to max_len
        pe = torch.zeros(max_len, d_model)  # [max_len, d_model]

        # position = [0, 1, 2, ..., max_len-1] as a column vector
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # div_term creates exponentially decreasing frequencies
        # Low dimensions = high frequency (captures fine position details)
        # High dimensions = low frequency (captures coarse position)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        # Even indices get sine, odd indices get cosine
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Register as buffer: not a trainable parameter, but moves
        # to GPU with the model when you call .to(device)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input.

        Args:
            x: Tensor of shape [B, T, d_model].

        Returns:
            Tensor of shape [B, T, d_model] with positional encoding added.
        """
        # Simply ADD the positional signal to the input embeddings
        # (the model learns to use this signal to understand position)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)
