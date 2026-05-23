"""Full Speech-to-Text model: Encoder + Decoder + optional CTC head."""

import torch
import torch.nn as nn

from src.model.encoder import AudioEncoder
from src.model.decoder import TextDecoder
from src.config.model_config import ModelConfig


class SpeechToTextModel(nn.Module):
    """End-to-end encoder-decoder speech-to-text model.

    Architecture:
        Mel Spectrogram -> AudioEncoder -> TextDecoder -> Token Logits

    Optionally includes a CTC head on the encoder output for hybrid training.
    """

    def __init__(self, config: ModelConfig, use_ctc: bool = False):
        super().__init__()
        self.config = config

        self.encoder = AudioEncoder(
            n_mels=config.n_mels,
            d_model=config.d_model,
            n_layers=config.encoder_layers,
            n_heads=config.encoder_heads,
            d_ff=config.encoder_ff_dim,
            dropout=config.encoder_dropout,
        )

        self.decoder = TextDecoder(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            n_layers=config.decoder_layers,
            n_heads=config.decoder_heads,
            d_ff=config.decoder_ff_dim,
            dropout=config.decoder_dropout,
            max_len=config.max_target_length,
        )

        # Optional CTC projection head on encoder output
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
            mel_lengths: [B] mel frame lengths.
            token_ids: [B, S] target token IDs (with BOS prepended).
            token_lengths: [B] target lengths.

        Returns:
            dict with:
                - "logits": [B, S-1, vocab_size] decoder output logits
                - "ctc_logits": [B, T//4, vocab_size] (if use_ctc=True)
                - "encoder_lengths": [B] subsampled lengths
        """
        # Encode audio
        encoder_out, encoder_lengths, encoder_padding_mask = self.encoder(
            mel, mel_lengths
        )

        # Decoder input: all tokens except last (teacher forcing)
        decoder_input = token_ids[:, :-1]

        # Target padding mask
        max_dec_len = decoder_input.shape[1]
        target_padding_mask = torch.arange(
            max_dec_len, device=token_ids.device
        ).unsqueeze(0) >= (token_lengths - 1).unsqueeze(1)

        # Decode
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

        # CTC head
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
