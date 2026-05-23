"""Multi-head attention implementations for encoder and decoder."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product attention.

    Supports both self-attention and cross-attention, with optional causal masking.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor = None,
        key_padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            query: [B, T_q, d_model]
            key:   [B, T_k, d_model]
            value: [B, T_k, d_model]
            mask: Attention mask [T_q, T_k] or [B, T_q, T_k]. True = masked.
            key_padding_mask: [B, T_k]. True = padding (masked).

        Returns:
            Output tensor [B, T_q, d_model].
        """
        B, T_q, _ = query.shape
        T_k = key.shape[1]

        # Linear projections and reshape to [B, n_heads, T, d_k]
        Q = self.w_q(query).view(B, T_q, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(B, T_k, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(B, T_k, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention: [B, n_heads, T_q, T_k]
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # Apply attention mask (causal mask for decoder self-attention)
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, T_q, T_k]
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)  # [B, 1, T_q, T_k]
            scores = scores.masked_fill(mask, float("-inf"))

        # Apply key padding mask
        if key_padding_mask is not None:
            # key_padding_mask: [B, T_k] -> [B, 1, 1, T_k]
            kpm = key_padding_mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(kpm, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum: [B, n_heads, T_q, d_k]
        context = torch.matmul(attn_weights, V)

        # Concat heads: [B, T_q, d_model]
        context = context.transpose(1, 2).contiguous().view(B, T_q, self.d_model)

        return self.w_o(context)


def generate_causal_mask(size: int, device: torch.device = None) -> torch.Tensor:
    """Generate a causal (upper-triangular) attention mask.

    Returns:
        Boolean mask of shape [size, size]. True = masked (future positions).
    """
    return torch.triu(torch.ones(size, size, dtype=torch.bool, device=device), diagonal=1)
