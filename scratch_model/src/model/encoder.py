"""Audio encoder: Conv subsampling + Transformer encoder blocks."""

import torch
import torch.nn as nn

from src.model.attention import MultiHeadAttention
from src.model.positional import SinusoidalPositionalEncoding


class ConvSubsampling(nn.Module):
    """Convolutional subsampling: reduces time dimension by 4x.

    Two Conv1D layers with stride 2 each => 4x downsampling.
    """

    def __init__(self, n_mels: int, d_model: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_mels, d_model, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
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
        return x.transpose(1, 2)  # [B, T//4, d_model]


class EncoderBlock(nn.Module):
    """Single transformer encoder block with pre-norm."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()

        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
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
        # Pre-norm self-attention with residual
        residual = x
        x = self.norm1(x)
        x = self.self_attn(x, x, x, key_padding_mask=key_padding_mask)
        x = residual + x

        # Pre-norm feed-forward with residual
        residual = x
        x = self.norm2(x)
        x = self.ff(x)
        x = residual + x

        return x


class AudioEncoder(nn.Module):
    """Full audio encoder: Conv subsampling + N transformer encoder blocks.

    Input:  Mel spectrogram [B, n_mels, T]
    Output: Encoder hidden states [B, T//4, d_model]
    """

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
            mel: [B, n_mels, T]
            mel_lengths: [B] original mel frame lengths.

        Returns:
            encoder_out: [B, T//4, d_model]
            encoder_lengths: [B] subsampled lengths
            encoder_padding_mask: [B, T//4] True = padding
        """
        # Conv subsampling
        x = self.conv_subsample(mel)  # [B, T//4, d_model]

        # Compute subsampled lengths
        if mel_lengths is not None:
            encoder_lengths = ((mel_lengths - 1) // 2 + 1)
            encoder_lengths = ((encoder_lengths - 1) // 2 + 1)

            # Create padding mask
            max_len = x.shape[1]
            encoder_padding_mask = torch.arange(max_len, device=x.device).unsqueeze(0) >= encoder_lengths.unsqueeze(1)
        else:
            encoder_lengths = None
            encoder_padding_mask = None

        # Positional encoding
        x = self.pos_encoding(x)

        # Transformer encoder blocks
        for layer in self.layers:
            x = layer(x, key_padding_mask=encoder_padding_mask)

        x = self.final_norm(x)

        return x, encoder_lengths, encoder_padding_mask
