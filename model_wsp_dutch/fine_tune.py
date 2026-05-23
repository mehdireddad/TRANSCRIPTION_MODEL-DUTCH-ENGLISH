"""Fine-tune Whisper on Dutch call recordings.

Usage:
    python model_wsp_dutch/fine_tune.py
    python model_wsp_dutch/fine_tune.py --model openai/whisper-medium --epochs 5
"""

import argparse
import csv
import os
import sys

import torch
import torchaudio
import evaluate
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from datasets import Dataset, Audio
from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data_model_dutch_train")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "model_wsp_dutch", "checkpoints")


def load_manifest(manifest_path: str, segments_dir: str) -> Dataset:
    """Load the manifest CSV into a HuggingFace Dataset."""
    audio_paths = []
    transcriptions = []

    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="|")
        for row in reader:
            # Build absolute path to segment
            seg_filename = os.path.basename(row["audio_path"])
            seg_path = os.path.join(segments_dir, seg_filename)
            if os.path.exists(seg_path):
                audio_paths.append(seg_path)
                transcriptions.append(row["transcription"])

    ds = Dataset.from_dict({
        "audio": audio_paths,
        "transcription": transcriptions,
    })
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    return ds


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Collator that pads input features and labels for Whisper."""
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Split inputs and labels
        input_features = [{"input_features": f["input_features"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]

        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Replace padding with -100 so it's ignored in loss
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Remove BOS token if it was appended
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Whisper on Dutch calls")
    parser.add_argument("--model", default="openai/whisper-small",
                        help="Base Whisper model (small, medium, large)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--eval_split", type=float, default=0.1,
                        help="Fraction of data to use for evaluation")
    args = parser.parse_args()

    print("=" * 60)
    print(f"Fine-tuning {args.model} on Dutch call recordings")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Load processor
    print(f"\n[1/5] Loading Whisper processor ({args.model})...")
    feature_extractor = WhisperFeatureExtractor.from_pretrained(args.model)
    tokenizer = WhisperTokenizer.from_pretrained(args.model, language="dutch", task="transcribe")
    processor = WhisperProcessor.from_pretrained(args.model, language="dutch", task="transcribe")

    # Load data
    print("[2/5] Loading dataset...")
    manifest_path = os.path.join(DATA_DIR, "manifest.csv")
    segments_dir = os.path.join(DATA_DIR, "segments")
    dataset = load_manifest(manifest_path, segments_dir)
    print(f"  Total samples: {len(dataset)}")

    # Train/eval split
    split = dataset.train_test_split(test_size=args.eval_split, seed=42)
    train_ds = split["train"]
    eval_ds = split["test"]
    print(f"  Train: {len(train_ds)} | Eval: {len(eval_ds)}")

    # Preprocess
    print("[3/5] Preprocessing audio...")

    def prepare_dataset(batch):
        audio = batch["audio"]
        batch["input_features"] = feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        batch["labels"] = tokenizer(batch["transcription"]).input_ids
        return batch

    train_ds = train_ds.map(prepare_dataset, remove_columns=train_ds.column_names)
    eval_ds = eval_ds.map(prepare_dataset, remove_columns=eval_ds.column_names)

    # Load model
    print(f"[4/5] Loading model {args.model}...")
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.generation_config.language = "dutch"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    # Data collator
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    # Metrics
    wer_metric = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = tokenizer.pad_token_id
        pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        wer = 100 * wer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    # Training arguments
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=2,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.epochs,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=225,
        report_to="none",
        save_total_limit=3,
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=0,
    )

    # Trainer
    print("[5/5] Starting fine-tuning...")
    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    )

    trainer.train()

    # Save final model
    final_path = os.path.join(PROJECT_ROOT, "model_wsp_dutch", "final_model")
    trainer.save_model(final_path)
    processor.save_pretrained(final_path)

    print(f"\n{'=' * 60}")
    print("DONE!")
    print(f"  Model saved to: {final_path}")
    print(f"  Checkpoints in: {OUTPUT_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
