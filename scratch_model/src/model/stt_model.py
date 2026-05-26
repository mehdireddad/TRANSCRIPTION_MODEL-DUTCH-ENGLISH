"""Full Speech-to-Text model: Encoder + Decoder + optional CTC head."""

import torch
import torch.nn as nn

from src.model.encoder import AudioEncoder
from src.model.decoder import TextDecoder
from src.config.model_config import ModelConfig


# ============================================================
# Speech-to-Text Model
#
# This is the top-level model that puts everything together:
#
#   Audio (mel spectrogram)
#       → AudioEncoder  →  encoder output (audio representations)
#       → TextDecoder   →  logits (token predictions)
#
# The model takes audio in and produces text out. During training,
# it also receives the target text (teacher forcing) to learn
# from its mistakes.
#
# Optional CTC head:
#   CTC (Connectionist Temporal Classification) is an alternative
#   loss computed directly on the encoder output, WITHOUT the decoder.
#   It helps the encoder learn better representations by giving it
#   a direct training signal. The final loss is a weighted mix:
#       L = (1 - λ) × CrossEntropy(decoder) + λ × CTC(encoder)
#   This is called "hybrid CTC + attention" training.
# ============================================================
class SpeechToTextModel(nn.Module):
    """End-to-end encoder-decoder speech-to-text model."""

    def __init__(self, config: ModelConfig, use_ctc: bool = False):
        super().__init__()
        self.config = config

        # ── Encoder: audio → contextualized representations ──
        self.encoder = AudioEncoder(
            n_mels=config.n_mels,
            d_model=config.d_model,
            n_layers=config.encoder_layers,
            n_heads=config.encoder_heads,
            d_ff=config.encoder_ff_dim,
            dropout=config.encoder_dropout,
        )

        # ── Decoder: encoder output + previous tokens → next token prediction ──
        self.decoder = TextDecoder(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            n_layers=config.decoder_layers,
            n_heads=config.decoder_heads,
            d_ff=config.decoder_ff_dim,
            dropout=config.decoder_dropout,
            max_len=config.max_target_length,
        )

        # ── Optional CTC head: a simple linear projection on encoder output ──
        # Maps encoder output [d_model] → [vocab_size] for CTC loss
        self.use_ctc = use_ctc
        if use_ctc:
            self.ctc_proj = nn.Linear(config.d_model, config.vocab_size)

    def forward(
        self,
        mel: torch.Tensor,
        mel_lengths: torch.Tensor,
        token_ids: torch.Tensor,
        token_lengths: torch.Tensor,
    ) -> dict:
        """Forward pass for training.

        Args:
            mel: [B, n_mels, T] log-mel spectrograms.
            mel_lengths: [B] mel frame lengths (before padding).
            token_ids: [B, S] target token IDs (with BOS prepended).
            token_lengths: [B] target lengths.

        Returns:
            dict with:
                - "logits": [B, S-1, vocab_size] decoder output logits
                - "ctc_logits": [B, T//4, vocab_size] (if use_ctc=True)
                - "encoder_lengths": [B] subsampled lengths
        """
        # ── Step 1: Encode the audio ──
        # Mel spectrogram → encoder representations
        encoder_out, encoder_lengths, encoder_padding_mask = self.encoder(
            mel, mel_lengths
        )

        # ── Step 2: Prepare decoder input (teacher forcing) ──
        # During training, we feed the GROUND TRUTH tokens as input to the
        # decoder (not the model's own predictions). We remove the last token
        # because the decoder predicts the NEXT token at each position.
        #
        # Example: if target = [BOS, "Hallo", ".", EOS]
        #   decoder input  = [BOS, "Hallo", "."]     ← all except last
        #   decoder target = ["Hallo", ".", EOS]      ← all except first
        decoder_input = token_ids[:, :-1]

        # Create padding mask for the decoder input
        max_dec_len = decoder_input.shape[1]
        target_padding_mask = torch.arange(
            max_dec_len, device=token_ids.device
        ).unsqueeze(0) >= (token_lengths - 1).unsqueeze(1)

        # ── Step 3: Decode ──
        # The decoder uses cross-attention to "read" the encoder output
        # and predicts one token at each position
        logits = self.decoder(
            decoder_input,
            encoder_out,
            target_padding_mask=target_padding_mask,
            encoder_padding_mask=encoder_padding_mask,
        )

        result = {
            "logits": logits,
            "encoder_lengths": encoder_lengths,
        }

        # ── Step 4 (optional): CTC head ──
        # Project encoder output directly to vocabulary for CTC loss.
        # This gives the encoder its own training signal, independent
        # of the decoder, which helps it learn better representations.
        if self.use_ctc:
            ctc_logits = self.ctc_proj(encoder_out)  # [B, T//4, vocab_size]
            result["ctc_logits"] = ctc_logits

        return result

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    def from_config(cls, config: ModelConfig, use_ctc: bool = False) -> "SpeechToTextModel":
        """Create model from a ModelConfig."""
        return cls(config, use_ctc=use_ctc)
