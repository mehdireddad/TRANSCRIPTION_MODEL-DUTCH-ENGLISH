"""Entry point for training the STT model.

Usage:
    python scripts/train.py                          # Train with defaults (tiny, Dutch priority)
    python scripts/train.py --model_size small        # Train small model
    python scripts/train.py --resume_from checkpoints/checkpoint_step_5000.pt
"""

import argparse
import logging
import os
import sys
import random

import numpy as np
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config.model_config import MODEL_CONFIGS
from src.config.train_config import TrainConfig, TRAIN_PROFILES
from src.data.preprocessing import AudioPreprocessor
from src.data.tokenizer import STTTokenizer
from src.data.dataset import create_dataloaders
from src.model.stt_model import SpeechToTextModel
from src.training.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_tokenizer_if_needed(config: TrainConfig) -> STTTokenizer:
    """Train tokenizer if model file doesn't exist, then load it."""
    model_path = config.tokenizer_model_path

    if os.path.exists(model_path):
        logger.info(f"Loading existing tokenizer from {model_path}")
        return STTTokenizer(model_path)

    logger.info("Training new tokenizer on Dutch + English text...")

    # Collect text from datasets
    from datasets import load_dataset

    texts = []

    # Dutch text (priority - more data)
    logger.info("Loading Dutch FLEURS for tokenizer training...")
    try:
        nl_data = load_dataset("google/fleurs", "nl_nl", split="train")
        nl_texts = [item["transcription"] for item in nl_data if item["transcription"]]
        texts.extend(nl_texts)
        logger.info(f"  Dutch sentences: {len(nl_texts)}")
    except Exception as e:
        logger.warning(f"Could not load Dutch FLEURS: {e}")

    # English text
    logger.info("Loading English FLEURS for tokenizer training...")
    try:
        en_data = load_dataset("google/fleurs", "en_us", split="train")
        en_texts = [item["transcription"] for item in en_data if item["transcription"]]
        texts.extend(en_texts)
        logger.info(f"  English sentences: {len(en_texts)}")
    except Exception as e:
        logger.warning(f"Could not load English FLEURS: {e}")

    if len(texts) == 0:
        raise RuntimeError("No text data available for tokenizer training!")

    # Train tokenizer
    output_dir = os.path.dirname(model_path)
    trained_path = STTTokenizer.train(
        input_texts=texts,
        output_dir=output_dir,
        vocab_size=config.tokenizer_vocab_size,
        model_prefix=os.path.splitext(os.path.basename(model_path))[0],
        character_coverage=1.0,
    )

    logger.info(f"Tokenizer trained and saved to {trained_path}")
    return STTTokenizer(trained_path)


def main():
    parser = argparse.ArgumentParser(description="Train STT Model")
    parser.add_argument("--profile", type=str, default=None,
                        choices=list(TRAIN_PROFILES.keys()),
                        help="Use a predefined training profile")
    parser.add_argument("--model_size", type=str, default="tiny",
                        choices=["tiny", "small", "medium", "large"])
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument("--dutch_ratio", type=float, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Build config from profile or defaults
    if args.profile:
        config = TrainConfig.from_profile(args.profile)
        logger.info(f"Using training profile: {args.profile}")
    else:
        config = TrainConfig(model_size=args.model_size)

    # Override config with CLI args
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.learning_rate is not None:
        config.learning_rate = args.learning_rate
    if args.max_steps is not None:
        config.max_steps = args.max_steps
    if args.resume_from is not None:
        config.resume_from = args.resume_from
    if args.dutch_ratio is not None:
        config.dutch_ratio = args.dutch_ratio
    if args.output_dir is not None:
        config.output_dir = args.output_dir

    config.seed = args.seed
    set_seed(config.seed)

    # Model config
    model_config = MODEL_CONFIGS[config.model_size]
    model_config.vocab_size = config.tokenizer_vocab_size

    logger.info(f"Model size: {config.model_size}")
    logger.info(f"Dutch ratio: {config.dutch_ratio}")
    logger.info(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    # Train/load tokenizer
    tokenizer = train_tokenizer_if_needed(config)
    model_config.vocab_size = tokenizer.vocab_size
    model_config.pad_token_id = tokenizer.pad_id
    model_config.bos_token_id = tokenizer.bos_id
    model_config.eos_token_id = tokenizer.eos_id

    # Preprocessor
    preprocessor = AudioPreprocessor(
        sample_rate=model_config.sample_rate,
        n_mels=model_config.n_mels,
        n_fft=model_config.n_fft,
        hop_length=model_config.hop_length,
    )

    # Data loaders
    logger.info("Creating data loaders...")
    train_loader, val_loader = create_dataloaders(config, tokenizer, preprocessor)

    # Model
    model = SpeechToTextModel.from_config(model_config, use_ctc=config.use_ctc_loss)
    logger.info(f"Model parameters: {model.count_parameters():,}")

    # Train
    trainer = Trainer(model, train_loader, val_loader, tokenizer, config)
    trainer.train()


if __name__ == "__main__":
    main()
