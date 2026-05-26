"""Audio encoder: Conv subsampling + Transformer encoder blocks."""

import torch
import torch.nn as nn

from src.model.attention import MultiHeadAttention
from src.model.positional import SinusoidalPositionalEncoding


# ============================================================
# Convolutional Subsampling
#
# Raw mel spectrograms have too many time frames for the
# Transformer to process efficiently (e.g., 1 second of audio
# at 16kHz = 100 mel frames). This module reduces the time
# dimension by 4x using two Conv1D layers with stride 2.
#
# Example: 400 mel frames → 200 after conv1 → 100 after conv2
#
# This serves two purposes:
# 1. Reduces sequence length (less memory, faster attention)
# 2. Extracts local audio patterns (like edges in vision CNNs)
#
# GELU activation is used (smoother than ReLU, works better
# in Transformers).
# ============================================================
class ConvSubsampling(nn.Module):
    """Convolutional subsampling: reduces time dimension by 4x."""

    def __init__(self, n_mels: int, d_model: int):
        super().__init__()
        self.conv = nn.Sequential(
            # First conv: n_mels channels → d_model channels, stride 2 (halves time)
            nn.Conv1d(n_mels, d_model, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            # Second conv: d_model → d_model, stride 2 (halves time again)
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Mel spectrogram [B, n_mels, T].

        Returns:
            Subsampled features [B, T//4, d_model].
        """
        x = self.conv(x)          # [B, d_model, T//4]
        return x.transpose(1, 2)  # [B, T//4, d_model] — Transformer expects time as dim 1


# ============================================================
# Encoder Block (one Transformer layer)
#
# Each block has two sub-layers:
#   1. Self-attention: each time frame looks at ALL other frames
#      to build a contextualized representation of the audio
#   2. Feed-forward network: a small MLP applied independently
#      to each position (adds non-linearity and capacity)
#
# Both sub-layers use:
# - Pre-norm: LayerNorm BEFORE the sub-layer (more stable training)
# - Residual connection: output = input + sub_layer(input)
#   (helps gradients flow through deep networks)
# ============================================================
class EncoderBlock(nn.Module):
    """Single transformer encoder block with pre-norm."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()

        # Self-attention: each position attends to all other positions
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Feed-forward network: d_model → d_ff → d_model
        # d_ff is typically 4x d_model (e.g., 256 → 1024 → 256)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),   # Expand
            nn.GELU(),                  # Non-linearity
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),   # Project back
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, T, d_model]
            key_padding_mask: [B, T], True = padding.

        Returns:
            [B, T, d_model]
        """
        # Sub-layer 1: Self-attention with residual connection
        # Pre-norm: normalize → attend → add back original input
        residual = x
        x = self.norm1(x)
        x = self.self_attn(x, x, x, key_padding_mask=key_padding_mask)
        x = residual + x

        # Sub-layer 2: Feed-forward with residual connection
        residual = x
        x = self.norm2(x)
        x = self.ff(x)
        x = residual + x

        return x


# ============================================================
# Full Audio Encoder
#
# Combines all components into the complete encoder pipeline:
#
#   Mel spectrogram [B, 80, T]
#       → Conv subsampling [B, T//4, d_model]     (reduce time)
#       → Positional encoding                      (add position info)
#       → N × Encoder blocks                       (build representations)
#       → Final LayerNorm                           (stabilize output)
#       → Encoder output [B, T//4, d_model]
#
# The encoder output is a sequence of vectors, where each vector
# represents ~40ms of audio (10ms hop × 4x subsampling). These
# vectors capture rich, contextualized representations of the
# speech signal that the decoder will use to generate text.
# ============================================================
class AudioEncoder(nn.Module):
    """Full audio encoder: Conv subsampling + N transformer encoder blocks."""

    def __init__(
        self,
        n_mels: int = 80,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_len: int = 5000,
    ):
        super().__init__()

        self.conv_subsample = ConvSubsampling(n_mels, d_model)
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        # Stack N identical encoder blocks
        self.layers = nn.ModuleList([
            EncoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        mel: torch.Tensor,
        mel_lengths: torch.Tensor = None,
    ) -> tuple:
        """
        Args:
            mel: [B, n_mels, T] — batch of mel spectrograms
            mel_lengths: [B] original mel frame lengths (before padding)

        Returns:
            encoder_out: [B, T//4, d_model] — contextualized audio representations
            encoder_lengths: [B] — subsampled lengths (for CTC loss)
            encoder_padding_mask: [B, T//4] — True = padding position
        """
        # Step 1: Conv subsampling (4x time reduction)
        x = self.conv_subsample(mel)  # [B, T//4, d_model]

        # Step 2: Compute padding mask for the subsampled sequence
        # Since we reduced time by 4x, lengths must be adjusted accordingly
        if mel_lengths is not None:
            # Each conv with stride 2: new_len = (old_len - 1) // 2 + 1
            encoder_lengths = ((mel_lengths - 1) // 2 + 1)
            encoder_lengths = ((encoder_lengths - 1) // 2 + 1)

            # Padding mask: True for positions beyond the actual audio length
            max_len = x.shape[1]
            encoder_padding_mask = torch.arange(max_len, device=x.device).unsqueeze(0) >= encoder_lengths.unsqueeze(1)
        else:
            encoder_lengths = None
            encoder_padding_mask = None

        # Step 3: Add positional encoding (so the model knows "where" in time)
        x = self.pos_encoding(x)

        # Step 4: Pass through all N encoder blocks
        # Each block refines the representations using self-attention
        for layer in self.layers:
            x = layer(x, key_padding_mask=encoder_padding_mask)

        # Step 5: Final normalization
        x = self.final_norm(x)

        return x, encoder_lengths, encoder_padding_mask
