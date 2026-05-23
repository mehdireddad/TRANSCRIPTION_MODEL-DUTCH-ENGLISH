"""Loss functions for STT training: Cross-Entropy + CTC hybrid."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class STTLoss(nn.Module):
    """Combined Cross-Entropy (decoder) + CTC (encoder) loss.

    The CTC loss provides an auxiliary training signal on the encoder,
    helping it learn better audio representations and speeding convergence.
    """

    def __init__(
        self,
        vocab_size: int,
        pad_id: int = 0,
        blank_id: int = 6,
        label_smoothing: float = 0.1,
        ctc_weight: float = 0.3,
        use_ctc: bool = True,
    ):
        super().__init__()
        self.ctc_weight = ctc_weight
        self.use_ctc = use_ctc

        # Cross-entropy loss for decoder (ignores padding)
        self.ce_loss = nn.CrossEntropyLoss(
            ignore_index=pad_id,
            label_smoothing=label_smoothing,
        )

        # CTC loss for encoder
        if use_ctc:
            self.ctc_loss = nn.CTCLoss(blank=blank_id, zero_infinity=True)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
        ctc_logits: torch.Tensor = None,
        encoder_lengths: torch.Tensor = None,
    ) -> dict:
        """Compute combined loss.

        Args:
            logits: Decoder output [B, S-1, vocab_size].
            targets: Target token IDs [B, S] (with BOS, shifted by 1 for labels).
            target_lengths: [B] target sequence lengths.
            ctc_logits: Encoder CTC output [B, T, vocab_size] (optional).
            encoder_lengths: [B] encoder output lengths (optional).

        Returns:
            dict with "loss", "ce_loss", "ctc_loss" values.
        """
        # CE loss: compare decoder output with target (shifted by 1)
        # logits: [B, S-1, V], labels: [B, S-1] (tokens 1..S, i.e., without BOS)
        labels = targets[:, 1:]  # Remove BOS, keep EOS

        # Flatten for CE loss
        ce_loss = self.ce_loss(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
        )

        result = {"ce_loss": ce_loss}

        # CTC loss
        if self.use_ctc and ctc_logits is not None and encoder_lengths is not None:
            # CTC expects: [T, B, V] (time-first)
            ctc_log_probs = F.log_softmax(ctc_logits, dim=-1).transpose(0, 1)

            # CTC targets: strip BOS and EOS, just the content tokens
            # We need to build clean target sequences for CTC
            ctc_targets = []
            ctc_target_lengths = []
            for i in range(targets.size(0)):
                # Skip BOS (pos 0) and language tag (pos 1), stop at EOS
                tgt_len = target_lengths[i].item()
                # Tokens: [BOS, LANG, tok1, tok2, ..., EOS]
                # CTC targets: [tok1, tok2, ...] (no BOS, no LANG, no EOS)
                content = targets[i, 2 : tgt_len - 1]
                ctc_targets.append(content)
                ctc_target_lengths.append(len(content))

            if all(l > 0 for l in ctc_target_lengths):
                ctc_targets_flat = torch.cat(ctc_targets)
                ctc_target_lengths_t = torch.tensor(
                    ctc_target_lengths, dtype=torch.long, device=targets.device
                )

                ctc_loss = self.ctc_loss(
                    ctc_log_probs,
                    ctc_targets_flat,
                    encoder_lengths,
                    ctc_target_lengths_t,
                )
            else:
                ctc_loss = torch.tensor(0.0, device=targets.device)

            result["ctc_loss"] = ctc_loss
            result["loss"] = (1 - self.ctc_weight) * ce_loss + self.ctc_weight * ctc_loss
        else:
            result["ctc_loss"] = torch.tensor(0.0, device=targets.device)
            result["loss"] = ce_loss

        return result
