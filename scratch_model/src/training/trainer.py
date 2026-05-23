"""Main training loop for the STT model."""

import os
import time
import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from src.model.stt_model import SpeechToTextModel
from src.training.losses import STTLoss
from src.training.scheduler import get_scheduler
from src.utils.metrics import compute_wer
from src.data.tokenizer import STTTokenizer

logger = logging.getLogger(__name__)


class Trainer:
    """Handles the full training lifecycle for the STT model."""

    def __init__(
        self,
        model: SpeechToTextModel,
        train_loader,
        val_loader,
        tokenizer: STTTokenizer,
        config,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.tokenizer = tokenizer
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Move model to device
        self.model = self.model.to(self.device)

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            betas=config.betas,
            eps=config.eps,
            weight_decay=config.weight_decay,
        )

        # Scheduler
        self.scheduler = get_scheduler(
            config.lr_scheduler,
            self.optimizer,
            warmup_steps=config.warmup_steps,
            total_steps=config.max_steps,
        )

        # Loss
        self.criterion = STTLoss(
            vocab_size=model.config.vocab_size,
            pad_id=tokenizer.pad_id,
            blank_id=tokenizer.blank_id,
            label_smoothing=config.label_smoothing,
            ctc_weight=config.ctc_weight if config.use_ctc_loss else 0.0,
            use_ctc=config.use_ctc_loss,
        )

        # Mixed precision
        self.use_amp = config.use_amp
        self.amp_dtype = getattr(torch, config.amp_dtype)
        self.scaler = GradScaler("cuda", enabled=self.use_amp)

        # Logging
        os.makedirs(config.log_dir, exist_ok=True)
        os.makedirs(config.output_dir, exist_ok=True)
        self.writer = SummaryWriter(config.log_dir)

        # State
        self.global_step = 0
        self.best_val_loss = float("inf")

        # Resume from checkpoint if specified
        if config.resume_from:
            self._load_checkpoint(config.resume_from)

    def train(self):
        """Run the full training loop."""
        logger.info(f"Starting training on {self.device}")
        logger.info(f"Model parameters: {self.model.count_parameters():,}")
        logger.info(f"Max steps: {self.config.max_steps}")

        self.model.train()
        accumulation_steps = self.config.gradient_accumulation_steps
        accumulated_loss = 0.0

        train_iter = iter(self.train_loader)

        while self.global_step < self.config.max_steps:
            # Get next batch (restart iterator if exhausted)
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(self.train_loader)
                batch = next(train_iter)

            loss_dict = self._train_step(batch)
            accumulated_loss += loss_dict["loss"].item()

            # Gradient accumulation step
            if (self.global_step + 1) % accumulation_steps == 0:
                # Gradient clipping
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.max_grad_norm
                )

                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.scheduler.step()
                self.optimizer.zero_grad()

            self.global_step += 1

            # Logging
            if self.global_step % self.config.log_every_n_steps == 0:
                avg_loss = accumulated_loss / self.config.log_every_n_steps
                lr = self.scheduler.get_last_lr()[0]

                logger.info(
                    f"Step {self.global_step}/{self.config.max_steps} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"CE: {loss_dict['ce_loss']:.4f} | "
                    f"CTC: {loss_dict['ctc_loss']:.4f} | "
                    f"LR: {lr:.2e}"
                )

                self.writer.add_scalar("train/loss", avg_loss, self.global_step)
                self.writer.add_scalar("train/ce_loss", loss_dict["ce_loss"], self.global_step)
                self.writer.add_scalar("train/ctc_loss", loss_dict["ctc_loss"], self.global_step)
                self.writer.add_scalar("train/lr", lr, self.global_step)

                accumulated_loss = 0.0

            # Validation
            if self.global_step % self.config.val_every_n_steps == 0:
                val_metrics = self.validate()
                self.model.train()

                logger.info(
                    f"Validation | Loss: {val_metrics['val_loss']:.4f} | "
                    f"WER: {val_metrics['wer']:.2f}%"
                )

                self.writer.add_scalar("val/loss", val_metrics["val_loss"], self.global_step)
                self.writer.add_scalar("val/wer", val_metrics["wer"], self.global_step)

                # Save best model
                if val_metrics["val_loss"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["val_loss"]
                    self._save_checkpoint("best_model.pt")

            # Periodic checkpoint
            if self.global_step % self.config.save_every_n_steps == 0:
                self._save_checkpoint(f"checkpoint_step_{self.global_step}.pt")

        # Final save
        self._save_checkpoint("final_model.pt")
        self.writer.close()
        logger.info("Training complete!")

    def _train_step(self, batch: dict) -> dict:
        """Single training step."""
        mel = batch["mel"].to(self.device)
        mel_lengths = batch["mel_lengths"].to(self.device)
        token_ids = batch["token_ids"].to(self.device)
        token_lengths = batch["token_lengths"].to(self.device)

        with autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp):
            outputs = self.model(mel, mel_lengths, token_ids, token_lengths)
            loss_dict = self.criterion(
                logits=outputs["logits"],
                targets=token_ids,
                target_lengths=token_lengths,
                ctc_logits=outputs.get("ctc_logits"),
                encoder_lengths=outputs.get("encoder_lengths"),
            )

        # Scale loss for gradient accumulation
        scaled_loss = loss_dict["loss"] / self.config.gradient_accumulation_steps

        if self.use_amp:
            self.scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        return {
            "loss": loss_dict["loss"].detach(),
            "ce_loss": loss_dict["ce_loss"].detach().item(),
            "ctc_loss": loss_dict["ctc_loss"].detach().item(),
        }

    @torch.no_grad()
    def validate(self) -> dict:
        """Run validation and compute metrics."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        all_predictions = []
        all_references = []

        for batch in self.val_loader:
            mel = batch["mel"].to(self.device)
            mel_lengths = batch["mel_lengths"].to(self.device)
            token_ids = batch["token_ids"].to(self.device)
            token_lengths = batch["token_lengths"].to(self.device)

            with autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                outputs = self.model(mel, mel_lengths, token_ids, token_lengths)
                loss_dict = self.criterion(
                    logits=outputs["logits"],
                    targets=token_ids,
                    target_lengths=token_lengths,
                    ctc_logits=outputs.get("ctc_logits"),
                    encoder_lengths=outputs.get("encoder_lengths"),
                )

            total_loss += loss_dict["loss"].item()
            num_batches += 1

            # Greedy decode for WER (sample a few batches)
            if num_batches <= 5:
                pred_ids = outputs["logits"].argmax(dim=-1)  # [B, S-1]
                for i in range(pred_ids.size(0)):
                    pred_text = self.tokenizer.decode(pred_ids[i].tolist())
                    ref_ids = token_ids[i, 1 : token_lengths[i]].tolist()
                    ref_text = self.tokenizer.decode(ref_ids)
                    all_predictions.append(pred_text)
                    all_references.append(ref_text)

        avg_loss = total_loss / max(num_batches, 1)
        wer = compute_wer(all_references, all_predictions) if all_references else 100.0

        return {"val_loss": avg_loss, "wer": wer}

    def _save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        path = os.path.join(self.config.output_dir, filename)
        torch.save(
            {
                "global_step": self.global_step,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "scaler_state_dict": self.scaler.state_dict(),
                "best_val_loss": self.best_val_loss,
                "config": self.config,
            },
            path,
        )
        logger.info(f"Saved checkpoint: {path}")

    def _load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        logger.info(f"Resumed from step {self.global_step}")
