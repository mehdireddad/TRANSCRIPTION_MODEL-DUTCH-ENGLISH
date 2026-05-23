"""Training configuration for STT model."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


# Predefined training profiles for different phases
TRAIN_PROFILES: Dict[str, dict] = {
    "tiny-fleurs": {
        "model_size": "tiny",
        "train_datasets": ["google/fleurs:nl", "google/fleurs:en"],
        "val_datasets": ["google/fleurs:nl"],
        "batch_size": 16,
        "gradient_accumulation_steps": 2,
        "max_steps": 50_000,
        "learning_rate": 3e-4,
        "warmup_steps": 2000,
        "tokenizer_vocab_size": 5000,
    },
    "small-fleurs": {
        "model_size": "small",
        "train_datasets": ["google/fleurs:nl", "google/fleurs:en"],
        "val_datasets": ["google/fleurs:nl"],
        "batch_size": 8,
        "gradient_accumulation_steps": 4,
        "max_steps": 100_000,
        "learning_rate": 2e-4,
        "warmup_steps": 3000,
        "tokenizer_vocab_size": 10000,
    },
    "tiny-fleurs-local": {
        "model_size": "tiny",
        "train_datasets": [
            "google/fleurs:nl",
            "google/fleurs:en",
            "local:data/manifests/dutch_calls.csv:nl",
        ],
        "val_datasets": ["google/fleurs:nl"],
        "batch_size": 16,
        "gradient_accumulation_steps": 2,
        "max_steps": 50_000,
        "learning_rate": 3e-4,
        "warmup_steps": 2000,
        "tokenizer_vocab_size": 5000,
    },
    "small-full": {
        "model_size": "small",
        "train_datasets": [
            "google/fleurs:nl",
            "google/fleurs:en",
            "librispeech_asr:en",
            "mozilla-foundation/common_voice_17_0:nl",
            "mozilla-foundation/common_voice_17_0:en",
        ],
        "val_datasets": ["google/fleurs:nl", "google/fleurs:en"],
        "batch_size": 8,
        "gradient_accumulation_steps": 4,
        "max_steps": 200_000,
        "learning_rate": 2e-4,
        "warmup_steps": 5000,
        "tokenizer_vocab_size": 10000,
        "noise_augment": True,
    },
}


@dataclass
class TrainConfig:
    # Model
    model_size: str = "tiny"

    # Data
    train_datasets: List[str] = field(default_factory=lambda: [
        "google/fleurs:nl",              # Dutch (priority)
        "google/fleurs:en",              # English
    ])
    val_datasets: List[str] = field(default_factory=lambda: [
        "google/fleurs:nl",              # Dutch validation
    ])
    num_workers: int = 4
    pin_memory: bool = True

    # Training
    batch_size: int = 16
    gradient_accumulation_steps: int = 2
    max_steps: int = 100_000
    val_every_n_steps: int = 1000
    log_every_n_steps: int = 50
    save_every_n_steps: int = 5000

    # Optimizer
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.98)
    eps: float = 1e-9

    # Scheduler
    warmup_steps: int = 2000
    lr_scheduler: str = "cosine"  # "cosine" or "linear"

    # Regularization
    max_grad_norm: float = 1.0
    label_smoothing: float = 0.1

    # Mixed precision
    use_amp: bool = True
    amp_dtype: str = "float16"  # "float16" or "bfloat16"

    # Augmentation
    use_spec_augment: bool = True
    spec_augment_freq_masks: int = 2
    spec_augment_time_masks: int = 5
    spec_augment_freq_width: int = 27
    spec_augment_time_width: int = 100
    speed_perturb: bool = True
    speed_perturb_factors: List[float] = field(default_factory=lambda: [0.9, 1.0, 1.1])
    noise_augment: bool = False
    noise_snr_range: tuple = (5, 20)

    # CTC auxiliary loss
    use_ctc_loss: bool = True
    ctc_weight: float = 0.3

    # Paths
    output_dir: str = "checkpoints"
    log_dir: str = "logs"
    resume_from: Optional[str] = None

    # Tokenizer
    tokenizer_model_path: str = "data/tokenizer/stt_bpe.model"
    tokenizer_vocab_size: int = 5000

    # Reproducibility
    seed: int = 42

    # Dutch priority: ratio of Dutch to English samples in each batch
    dutch_ratio: float = 0.7

    @classmethod
    def from_profile(cls, profile_name: str) -> "TrainConfig":
        """Create a TrainConfig from a predefined training profile."""
        if profile_name not in TRAIN_PROFILES:
            raise ValueError(
                f"Unknown profile '{profile_name}'. "
                f"Available: {list(TRAIN_PROFILES.keys())}"
            )
        return cls(**TRAIN_PROFILES[profile_name])
