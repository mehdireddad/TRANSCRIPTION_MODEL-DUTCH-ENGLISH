"""Multi-head attention implementations for encoder and decoder."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Multi-Head Attention
#
# This is THE core mechanism of the Transformer architecture.
# Instead of using one big attention, we split the input into
# multiple "heads" that each learn to focus on different things
# (e.g., one head might focus on nearby words, another on
# long-range dependencies).
#
# The math:
#   Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
#
# - Q (Query): "what am I looking for?"
# - K (Key):   "what do I contain?"
# - V (Value): "what information do I give back?"
# - The division by sqrt(d_k) prevents the dot products from
#   getting too large, which would push softmax into regions
#   with tiny gradients.
#
# Two modes:
# - Self-attention: Q, K, V all come from the same input
#   (e.g., encoder looking at itself)
# - Cross-attention: Q comes from the decoder, K and V come
#   from the encoder (decoder "looking at" the audio)
# ============================================================
class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product attention.

    Supports both self-attention and cross-attention, with optional causal masking.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model      # Total model dimension (e.g., 256)
        self.n_heads = n_heads      # Number of attention heads (e.g., 4)
        self.d_k = d_model // n_heads  # Dimension per head (e.g., 64)

        # Linear projections: transform input into Q, K, V
        # Each one maps [d_model] -> [d_model], but we then split into heads
        self.w_q = nn.Linear(d_model, d_model)  # Query projection
        self.w_k = nn.Linear(d_model, d_model)  # Key projection
        self.w_v = nn.Linear(d_model, d_model)  # Value projection
        self.w_o = nn.Linear(d_model, d_model)  # Output projection (after concat)

        self.dropout = nn.Dropout(dropout)
        # Scale factor = sqrt(d_k), used to normalize dot products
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
            query: [B, T_q, d_model]  — what we're looking for
            key:   [B, T_k, d_model]  — what we're looking in
            value: [B, T_k, d_model]  — what we extract
            mask: Attention mask [T_q, T_k] or [B, T_q, T_k]. True = masked.
            key_padding_mask: [B, T_k]. True = padding (masked).

        Returns:
            Output tensor [B, T_q, d_model].
        """
        B, T_q, _ = query.shape
        T_k = key.shape[1]

        # Step 1: Project inputs and reshape into multiple heads
        # [B, T, d_model] -> [B, T, n_heads, d_k] -> [B, n_heads, T, d_k]
        Q = self.w_q(query).view(B, T_q, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(B, T_k, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(B, T_k, self.n_heads, self.d_k).transpose(1, 2)

        # Step 2: Compute attention scores
        # Q @ K^T -> [B, n_heads, T_q, T_k]
        # Each score tells us how much "query position i" should attend to "key position j"
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # Step 3: Apply attention mask (if provided)
        # Used for causal masking in the decoder: prevents looking at future tokens
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, T_q, T_k]
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)  # [B, 1, T_q, T_k]
            # Masked positions get -inf so softmax gives them 0 weight
            scores = scores.masked_fill(mask, float("-inf"))

        # Step 4: Apply key padding mask (ignore padding tokens)
        if key_padding_mask is not None:
            kpm = key_padding_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T_k]
            scores = scores.masked_fill(kpm, float("-inf"))

        # Step 5: Softmax -> attention weights (probabilities that sum to 1)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Step 6: Weighted sum of values
        # [B, n_heads, T_q, d_k] — each position gets a weighted mix of all values
        context = torch.matmul(attn_weights, V)

        # Step 7: Concatenate all heads back together
        # [B, n_heads, T_q, d_k] -> [B, T_q, d_model]
        context = context.transpose(1, 2).contiguous().view(B, T_q, self.d_model)

        # Step 8: Final linear projection
        return self.w_o(context)


# ============================================================
# Causal mask generator
# Creates an upper-triangular boolean mask to prevent the
# decoder from "cheating" by looking at future tokens.
#
# Example for size=4:
#   [[False, True,  True,  True ],   ← token 0 can only see itself
#    [False, False, True,  True ],   ← token 1 can see 0 and 1
#    [False, False, False, True ],   ← token 2 can see 0, 1, 2
#    [False, False, False, False]]   ← token 3 can see everything
# ============================================================
def generate_causal_mask(size: int, device: torch.device = None) -> torch.Tensor:
    """Generate a causal (upper-triangular) attention mask.

    Returns:
        Boolean mask of shape [size, size]. True = masked (future positions).
    """
    return torch.triu(torch.ones(size, size, dtype=torch.bool, device=device), diagonal=1)
