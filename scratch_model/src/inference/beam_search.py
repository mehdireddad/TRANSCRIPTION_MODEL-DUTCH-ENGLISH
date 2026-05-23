"""Beam search decoding for autoregressive text generation."""

from dataclasses import dataclass, field
from typing import List

import torch
import torch.nn.functional as F


@dataclass
class BeamHypothesis:
    """A single beam search hypothesis."""
    tokens: List[int] = field(default_factory=list)
    score: float = 0.0

    @property
    def avg_score(self) -> float:
        """Length-normalized score."""
        if len(self.tokens) == 0:
            return 0.0
        return self.score / len(self.tokens)


def beam_search_decode(
    model,
    encoder_out: torch.Tensor,
    encoder_padding_mask: torch.Tensor,
    bos_id: int,
    eos_id: int,
    beam_size: int = 5,
    max_length: int = 448,
    length_penalty: float = 1.0,
) -> List[int]:
    """Beam search decoding.

    Args:
        model: SpeechToTextModel instance.
        encoder_out: [1, T, d_model] encoder output (single example).
        encoder_padding_mask: [1, T] encoder padding mask.
        bos_id: Beginning of sequence token ID.
        eos_id: End of sequence token ID.
        beam_size: Number of beams.
        max_length: Maximum output sequence length.
        length_penalty: Length penalty alpha (>1 favors longer, <1 favors shorter).

    Returns:
        List of token IDs for the best hypothesis.
    """
    device = encoder_out.device

    # Expand encoder output for beam_size copies
    encoder_out = encoder_out.expand(beam_size, -1, -1)
    if encoder_padding_mask is not None:
        encoder_padding_mask = encoder_padding_mask.expand(beam_size, -1)

    # Initialize beams with BOS token
    beams = [BeamHypothesis(tokens=[bos_id], score=0.0) for _ in range(beam_size)]
    completed = []

    for step in range(max_length):
        if len(beams) == 0:
            break

        # Build decoder input from current beams
        current_beam_size = len(beams)
        max_seq_len = max(len(b.tokens) for b in beams)
        decoder_input = torch.full(
            (current_beam_size, max_seq_len), 0, dtype=torch.long, device=device
        )
        for i, beam in enumerate(beams):
            decoder_input[i, : len(beam.tokens)] = torch.tensor(beam.tokens, device=device)

        # Adjust encoder dimensions
        enc = encoder_out[:current_beam_size]
        epm = encoder_padding_mask[:current_beam_size] if encoder_padding_mask is not None else None

        # Get logits for the last token
        logits = model.decoder(decoder_input, enc, encoder_padding_mask=epm)
        next_token_logits = logits[:, -1, :]  # [beam, vocab]
        log_probs = F.log_softmax(next_token_logits, dim=-1)

        # Collect all candidates
        candidates = []
        for i, beam in enumerate(beams):
            top_probs, top_ids = log_probs[i].topk(beam_size * 2)
            for prob, tid in zip(top_probs.tolist(), top_ids.tolist()):
                new_score = beam.score + prob
                candidates.append((
                    new_score,
                    beam.tokens + [tid],
                    tid,
                ))

        # Sort by score and keep top beam_size
        candidates.sort(key=lambda x: x[0], reverse=True)

        new_beams = []
        for score, tokens, last_token in candidates:
            if len(new_beams) >= beam_size:
                break

            hyp = BeamHypothesis(tokens=tokens, score=score)

            if last_token == eos_id:
                # Apply length penalty
                lp = ((5 + len(tokens)) / 6) ** length_penalty
                hyp.score = score / lp
                completed.append(hyp)
            else:
                new_beams.append(hyp)

        beams = new_beams

        # Early stopping: if we have enough completed hypotheses
        if len(completed) >= beam_size:
            break

    # Add remaining beams to completed
    for beam in beams:
        lp = ((5 + len(beam.tokens)) / 6) ** length_penalty
        beam.score = beam.score / lp
        completed.append(beam)

    # Return best hypothesis
    if not completed:
        return [bos_id, eos_id]

    best = max(completed, key=lambda x: x.score)
    return best.tokens
