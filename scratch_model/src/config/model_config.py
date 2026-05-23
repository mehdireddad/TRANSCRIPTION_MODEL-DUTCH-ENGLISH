"""Model configuration dataclasses for STT model variants."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class ModelConfig:
    # Audio features
    n_mels: int = 80
    sample_rate: int = 16000
    n_fft: int = 400
    hop_length: int = 160
    win_length: int = 400
    fmin: float = 0.0
    fmax: float = 8000.0
    max_audio_seconds: int = 30

    # Encoder
    d_model: int = 256
    encoder_layers: int = 4
    encoder_heads: int = 4
    encoder_ff_dim: int = 1024
    encoder_dropout: float = 0.1

    # Decoder
    decoder_layers: int = 4
    decoder_heads: int = 4
    decoder_ff_dim: int = 1024
    decoder_dropout: float = 0.1

    # Tokenizer
    vocab_size: int = 5000
    max_target_length: int = 448

    # Special token IDs (set after tokenizer is built)
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2

    # Languages
    languages: List[str] = field(default_factory=lambda: ["nl", "en"])

    @property
    def max_audio_frames(self) -> int:
        """Max mel spectrogram frames for max_audio_seconds."""
        return (self.max_audio_seconds * self.sample_rate) // self.hop_length

    @property
    def encoder_output_length(self) -> int:
        """Length after conv subsampling (4x reduction)."""
        return self.max_audio_frames // 4


# Predefined model sizes
TINY_CONFIG = ModelConfig(
    d_model=256,
    encoder_layers=4,
    encoder_heads=4,
    encoder_ff_dim=1024,
    decoder_layers=4,
    decoder_heads=4,
    decoder_ff_dim=1024,
    vocab_size=5000,
)

SMALL_CONFIG = ModelConfig(
    d_model=512,
    encoder_layers=6,
    encoder_heads=8,
    encoder_ff_dim=2048,
    decoder_layers=6,
    decoder_heads=8,
    decoder_ff_dim=2048,
    vocab_size=10000,
)

MEDIUM_CONFIG = ModelConfig(
    d_model=768,
    encoder_layers=12,
    encoder_heads=12,
    encoder_ff_dim=3072,
    decoder_layers=12,
    decoder_heads=12,
    decoder_ff_dim=3072,
    vocab_size=32000,
)

LARGE_CONFIG = ModelConfig(
    d_model=1024,
    encoder_layers=24,
    encoder_heads=16,
    encoder_ff_dim=4096,
    decoder_layers=24,
    decoder_heads=16,
    decoder_ff_dim=4096,
    vocab_size=51865,
)

MODEL_CONFIGS = {
    "tiny": TINY_CONFIG,
    "small": SMALL_CONFIG,
    "medium": MEDIUM_CONFIG,
    "large": LARGE_CONFIG,
}
