"""Text decoder: Transformer decoder with masked self-attention + cross-attention."""

import torch
import torch.nn as nn

from src.model.attention import MultiHeadAttention, generate_causal_mask
from src.model.positional import SinusoidalPositionalEncoding


# ============================================================
# Decoder Block (one Transformer decoder layer)
#
# Each decoder block has THREE sub-layers (vs two in the encoder):
#
#   1. Masked self-attention:
#      The decoder looks at previously generated tokens ONLY.
#      A causal mask prevents it from seeing future tokens
#      (otherwise it would just copy the answer during training).
#
#   2. Cross-attention:
#      This is where the decoder "looks at" the encoder output.
#      Query = decoder state (what text to generate next?)
#      Key/Value = encoder output (what was said in the audio?)
#      This is the bridge between audio and text.
#
#   3. Feed-forward network:
#      Same as in the encoder — adds non-linearity and capacity.
#
# All three sub-layers use pre-norm + residual connections.
# ============================================================
class DecoderBlock(nn.Module):
    """Single transformer decoder block with pre-norm."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()

        # Sub-layer 1: Masked self-attention (decoder looks at itself)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # Sub-layer 2: Cross-attention (decoder looks at encoder output)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # Sub-layer 3: Feed-forward network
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
            causal_mask: [S, S] upper-triangular mask. True = masked (future).
            target_padding_mask: [B, S] True = padding in target.
            encoder_padding_mask: [B, T] True = padding in encoder output.

        Returns:
            [B, S, d_model]
        """
        # Sub-layer 1: Masked self-attention
        # The decoder can only attend to past and current tokens (not future)
        residual = x
        x = self.norm1(x)
        x = self.self_attn(
            x, x, x,  # Q, K, V all from decoder (self-attention)
            mask=causal_mask,
            key_padding_mask=target_padding_mask,
        )
        x = residual + x

        # Sub-layer 2: Cross-attention
        # Q from decoder, K and V from encoder — this is how the decoder
        # "reads" the audio to decide what word to generate next
        residual = x
        x = self.norm2(x)
        x = self.cross_attn(
            x, encoder_out, encoder_out,  # Q from decoder, K/V from encoder
            key_padding_mask=encoder_padding_mask,
        )
        x = residual + x

        # Sub-layer 3: Feed-forward
        residual = x
        x = self.norm3(x)
        x = self.ff(x)
        x = residual + x

        return x


# ============================================================
# Full Text Decoder
#
# Combines all components into the complete decoder pipeline:
#
#   Token IDs [B, S]
#       → Token embedding [B, S, d_model]       (look up vectors)
#       → Positional encoding                    (add position info)
#       → N × Decoder blocks                     (attend to self + encoder)
#       → Final LayerNorm                        (stabilize)
#       → Linear projection [B, S, vocab_size]   (predict next token)
#
# Key detail: Weight tying
#   The output projection and the token embedding share the same
#   weight matrix. This means the model uses the SAME vectors to
#   represent tokens as inputs (embedding) and as outputs (prediction).
#   This reduces parameters and often improves performance.
#
# The decoder is AUTOREGRESSIVE: it generates one token at a time,
# using all previously generated tokens as context. During training,
# we use "teacher forcing" — we feed the ground truth tokens as input
# instead of the model's own predictions (faster and more stable).
# ============================================================
class TextDecoder(nn.Module):
    """Full text decoder: Token embedding + N decoder blocks + output projection."""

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

        # Convert token IDs → dense vectors
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        # Add position information
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len, dropout)

        # Stack N identical decoder blocks
        self.layers = nn.ModuleList([
            DecoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)
        # Project from d_model → vocab_size to get prediction scores for each token
        self.output_proj = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: embedding and output projection share the same weights
        # This means "the vector for token X" is used both to represent X as input
        # and to predict X as output — reduces parameters by vocab_size × d_model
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
            logits: [B, S, vocab_size] — raw scores for each token in vocabulary
        """
        S = token_ids.shape[1]

        # Step 1: Convert token IDs to vectors + add position info
        x = self.token_embedding(token_ids)  # [B, S, d_model]
        x = self.pos_encoding(x)

        # Step 2: Create causal mask (prevent looking at future tokens)
        causal_mask = generate_causal_mask(S, device=token_ids.device)

        # Step 3: Pass through all N decoder blocks
        for layer in self.layers:
            x = layer(
                x, encoder_out,
                causal_mask=causal_mask,
                target_padding_mask=target_padding_mask,
                encoder_padding_mask=encoder_padding_mask,
            )

        # Step 4: Normalize and project to vocabulary size
        x = self.final_norm(x)
        logits = self.output_proj(x)  # [B, S, vocab_size]

        return logits
