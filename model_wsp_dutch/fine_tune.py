"""Fine-tune Whisper on Dutch call recordings.

Usage:
    python model_wsp_dutch/fine_tune.py
    python model_wsp_dutch/fine_tune.py --model openai/whisper-medium --epochs 5
"""

# ============================================================
# STEP 0: Imports
# Standard libraries + PyTorch + HuggingFace ecosystem
# - transformers: provides the Whisper model, tokenizer, trainer
# - datasets: handles data loading and audio resampling
# - evaluate: computes WER (Word Error Rate) metric
# ============================================================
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

# ============================================================
# Project paths configuration
# - DATA_DIR: where the training audio segments and manifest live
# - OUTPUT_DIR: where checkpoints will be saved during training
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data_model_dutch_train")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "model_wsp_dutch", "checkpoints")


# ============================================================
# STEP 1: Data loading
# Reads a CSV manifest (pipe-separated) that maps each audio
# file to its transcription. Only keeps entries where the audio
# file actually exists on disk. The audio column is cast to
# 16kHz so Whisper gets the sample rate it expects.
# ============================================================
def load_manifest(manifest_path: str, segments_dir: str) -> Dataset:
    """Load the manifest CSV into a HuggingFace Dataset."""
    audio_paths = []
    transcriptions = []

    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="|")
        for row in reader:
            seg_filename = os.path.basename(row["audio_path"])
            seg_path = os.path.join(segments_dir, seg_filename)
            if os.path.exists(seg_path):
                audio_paths.append(seg_path)
                transcriptions.append(row["transcription"])

    ds = Dataset.from_dict({
        "audio": audio_paths,
        "transcription": transcriptions,
    })
    # Whisper expects 16kHz audio — this resamples automatically on load
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    return ds


# ============================================================
# STEP 2: Data collator
# When training, each batch contains samples of different lengths.
# This collator pads them to the same length so they can be
# stacked into tensors. Key detail: padding tokens in labels are
# replaced with -100, which tells PyTorch's loss function to
# ignore them (we don't want the model to learn to predict padding).
# ============================================================
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Collator that pads input features and labels for Whisper."""
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Separate audio features and text labels for independent padding
        input_features = [{"input_features": f["input_features"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]

        # Pad audio features (spectrograms) to same length
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        # Pad text labels (token IDs) to same length
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Replace padding token IDs with -100 so they are ignored by the loss function
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Remove the BOS (beginning-of-sequence) token if present —
        # the model adds its own during generation
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def main():
    # ============================================================
    # STEP 3: CLI arguments
    # All hyperparameters can be overridden from the command line.
    # Defaults are tuned for fine-tuning Whisper-small on a small
    # domain-specific dataset (~150 samples).
    # ============================================================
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

    # Check if a GPU is available — fine-tuning on CPU is possible but very slow
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ============================================================
    # STEP 4: Load the Whisper processor
    # The processor bundles two components:
    # - FeatureExtractor: converts raw audio → log-mel spectrogram
    # - Tokenizer: converts text → token IDs (and back)
    # We set language="dutch" so the tokenizer uses the correct
    # language token and the model knows to transcribe Dutch.
    # ============================================================
    print(f"\n[1/5] Loading Whisper processor ({args.model})...")
    feature_extractor = WhisperFeatureExtractor.from_pretrained(args.model)
    tokenizer = WhisperTokenizer.from_pretrained(args.model, language="dutch", task="transcribe")
    processor = WhisperProcessor.from_pretrained(args.model, language="dutch", task="transcribe")

    # ============================================================
    # STEP 5: Load and split the dataset
    # Load audio + transcription pairs from the manifest CSV,
    # then split into training (90%) and evaluation (10%) sets.
    # The eval set is used to monitor WER during training and
    # pick the best checkpoint.
    # ============================================================
    print("[2/5] Loading dataset...")
    manifest_path = os.path.join(DATA_DIR, "manifest.csv")
    segments_dir = os.path.join(DATA_DIR, "segments")
    dataset = load_manifest(manifest_path, segments_dir)
    print(f"  Total samples: {len(dataset)}")

    split = dataset.train_test_split(test_size=args.eval_split, seed=42)
    train_ds = split["train"]
    eval_ds = split["test"]
    print(f"  Train: {len(train_ds)} | Eval: {len(eval_ds)}")

    # ============================================================
    # STEP 6: Preprocessing
    # For each sample, we:
    # 1. Convert the raw audio waveform into a log-mel spectrogram
    #    (this is what Whisper's encoder actually "sees")
    # 2. Tokenize the transcription text into token IDs
    #    (this is what the decoder learns to predict)
    # After this step, the dataset only contains input_features
    # and labels — ready for training.
    # ============================================================
    print("[3/5] Preprocessing audio...")

    def prepare_dataset(batch):
        audio = batch["audio"]
        # Audio waveform → log-mel spectrogram (input for the encoder)
        batch["input_features"] = feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        # Transcription text → token IDs (target for the decoder)
        batch["labels"] = tokenizer(batch["transcription"]).input_ids
        return batch

    train_ds = train_ds.map(prepare_dataset, remove_columns=train_ds.column_names)
    eval_ds = eval_ds.map(prepare_dataset, remove_columns=eval_ds.column_names)

    # ============================================================
    # STEP 7: Load the pre-trained Whisper model
    # This is the model we're going to fine-tune. It already knows
    # how to transcribe speech in ~99 languages — we just need to
    # adapt it to our specific domain (Dutch telephone calls).
    # We set forced_decoder_ids=None to let the model generate
    # freely instead of forcing specific language/task tokens.
    # ============================================================
    print(f"[4/5] Loading model {args.model}...")
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.generation_config.language = "dutch"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    # Instantiate the data collator (see STEP 2 above)
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    # ============================================================
    # STEP 8: Evaluation metric — Word Error Rate (WER)
    # WER measures how many words the model gets wrong compared to
    # the reference transcription. Lower is better.
    # WER = (substitutions + insertions + deletions) / total words
    # This function is called after each evaluation epoch to track
    # how well the model is learning.
    # ============================================================
    wer_metric = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        # Replace -100 (ignored tokens) back to pad tokens for decoding
        label_ids[label_ids == -100] = tokenizer.pad_token_id
        # Decode token IDs back to text strings
        pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        wer = 100 * wer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    # ============================================================
    # STEP 9: Training configuration
    # Key hyperparameters explained:
    # - learning_rate=1e-5: very low LR because we're fine-tuning,
    #   not training from scratch — we want small adjustments
    # - gradient_accumulation_steps=2: simulates a batch size of
    #   batch_size × 2 = 16, useful when GPU memory is limited
    # - fp16: uses half-precision floats to save GPU memory
    # - load_best_model_at_end: after training, automatically loads
    #   the checkpoint with the lowest WER (not the last one)
    # - save_total_limit=3: only keeps the 3 most recent checkpoints
    #   on disk to avoid filling up storage
    # ============================================================
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=2,          # effective batch = batch_size × 2
        learning_rate=args.learning_rate,       # low LR for fine-tuning
        warmup_steps=args.warmup_steps,         # gradually ramp up LR at start
        num_train_epochs=args.epochs,
        fp16=torch.cuda.is_available(),         # half-precision to save VRAM
        eval_strategy="epoch",                  # evaluate after each epoch
        save_strategy="epoch",                  # save checkpoint after each epoch
        logging_steps=10,                       # log loss every 10 steps
        load_best_model_at_end=True,            # keep the best model, not the last
        metric_for_best_model="wer",            # select best model by lowest WER
        greater_is_better=False,                # lower WER = better
        predict_with_generate=True,             # use autoregressive generation for eval
        generation_max_length=225,              # max tokens per generated transcript
        report_to="none",                       # no external logging (wandb, etc.)
        save_total_limit=3,                     # keep max 3 checkpoints on disk
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=0,
    )

    # ============================================================
    # STEP 10: Launch training
    # The Seq2SeqTrainer handles the entire training loop:
    # - Forward pass (model predicts transcription)
    # - Loss computation (compare prediction vs ground truth)
    # - Backward pass (compute gradients)
    # - Optimizer step (update model weights)
    # - Evaluation at the end of each epoch
    # - Checkpoint saving
    # ============================================================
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

    # ============================================================
    # STEP 11: Save the final fine-tuned model
    # We save both the model weights and the processor (feature
    # extractor + tokenizer) so the model can be loaded and used
    # for inference without needing to download anything again.
    # ============================================================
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
