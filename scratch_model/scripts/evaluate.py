"""Evaluate a trained STT model on a test set.

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/best_model.pt --language nl
    python scripts/evaluate.py --checkpoint checkpoints/best_model.pt --language en --beam_size 5
    python scripts/evaluate.py --checkpoint checkpoints/best_model.pt --language nl --dataset google/fleurs
"""

import argparse
import logging
import os
import sys

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config.model_config import MODEL_CONFIGS
from src.config.train_config import TrainConfig
from src.data.preprocessing import AudioPreprocessor
from src.data.tokenizer import STTTokenizer
from src.data.dataset import STTDataset, collate_fn
from src.model.stt_model import SpeechToTextModel
from src.inference.transcriber import Transcriber
from src.inference.beam_search import beam_search_decode
from src.utils.metrics import compute_wer, compute_cer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate STT Model")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--tokenizer", type=str, default="data/tokenizer/stt_bpe.model",
                        help="Path to tokenizer model")
    parser.add_argument("--model_size", type=str, default="tiny")
    parser.add_argument("--language", type=str, default="nl",
                        choices=["nl", "en"])
    parser.add_argument("--dataset", type=str,
                        default="google/fleurs")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--beam_size", type=int, default=1)
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit number of samples to evaluate")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model_config = MODEL_CONFIGS[args.model_size]

    tokenizer = STTTokenizer(args.tokenizer)
    model_config.vocab_size = tokenizer.vocab_size
    model_config.pad_token_id = tokenizer.pad_id
    model_config.bos_token_id = tokenizer.bos_id
    model_config.eos_token_id = tokenizer.eos_id

    preprocessor = AudioPreprocessor(
        sample_rate=model_config.sample_rate,
        n_mels=model_config.n_mels,
        n_fft=model_config.n_fft,
        hop_length=model_config.hop_length,
        win_length=model_config.win_length,
    )

    transcriber = Transcriber.from_checkpoint(
        args.checkpoint, args.tokenizer, model_config, device=str(device)
    )

    # Load test dataset
    logger.info(f"Loading {args.dataset} ({args.language}) - {args.split} split...")
    test_dataset = STTDataset(
        dataset_name=args.dataset,
        language=args.language,
        split=args.split,
        tokenizer=tokenizer,
        preprocessor=preprocessor,
        augmentor=None,
    )

    if args.max_samples:
        indices = list(range(min(args.max_samples, len(test_dataset))))
    else:
        indices = list(range(len(test_dataset)))

    logger.info(f"Evaluating {len(indices)} samples (beam_size={args.beam_size})...")

    references = []
    hypotheses = []

    lang_id = tokenizer.lang_nl_id if args.language == "nl" else tokenizer.lang_en_id

    for idx in tqdm(indices, desc="Evaluating"):
        item = test_dataset.hf_dataset[idx]
        text = item[test_dataset.text_column]

        # Preprocess audio
        audio_item = item["audio"]
        from src.data.dataset import decode_audio_safe
        waveform = decode_audio_safe(audio_item, preprocessor.sample_rate)
        mel = preprocessor(waveform).unsqueeze(0).to(device)
        mel_lengths = torch.tensor([mel.shape[2]], device=device)

        encoder_out, encoder_lengths, encoder_padding_mask = transcriber.model.encoder(
            mel, mel_lengths
        )

        bos_seq = [tokenizer.bos_id, lang_id]

        if args.beam_size <= 1:
            pred_ids = transcriber._greedy_decode(
                encoder_out, encoder_padding_mask, bos_seq, max_length=448
            )
        else:
            pred_ids = beam_search_decode(
                transcriber.model, encoder_out, encoder_padding_mask,
                bos_id=tokenizer.bos_id, eos_id=tokenizer.eos_id,
                beam_size=args.beam_size,
            )

        pred_text = tokenizer.decode(pred_ids)
        references.append(text.strip().lower())
        hypotheses.append(pred_text.strip().lower())

    # Compute metrics
    wer = compute_wer(references, hypotheses)
    cer = compute_cer(references, hypotheses)

    logger.info(f"\n{'='*50}")
    logger.info(f"Results for {args.language.upper()} ({args.split})")
    logger.info(f"{'='*50}")
    logger.info(f"  Dataset:    {args.dataset}")
    logger.info(f"  Samples:    {len(references)}")
    logger.info(f"  Beam size:  {args.beam_size}")
    logger.info(f"  WER:        {wer:.2f}%")
    logger.info(f"  CER:        {cer:.2f}%")
    logger.info(f"{'='*50}")

    # Print some examples
    logger.info("\nSample predictions:")
    for i in range(min(10, len(references))):
        logger.info(f"  REF: {references[i]}")
        logger.info(f"  HYP: {hypotheses[i]}")
        logger.info("")


if __name__ == "__main__":
    main()
