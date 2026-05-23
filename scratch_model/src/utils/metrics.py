"""Evaluation metrics for speech-to-text: WER and CER."""

from typing import List
from rapidfuzz.distance import Levenshtein


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate between a single reference and hypothesis.

    WER = (Substitutions + Deletions + Insertions) / Number of reference words
    """
    ref_words = reference.strip().lower().split()
    hyp_words = hypothesis.strip().lower().split()

    if len(ref_words) == 0:
        return 0.0 if len(hyp_words) == 0 else 1.0

    distance = Levenshtein.distance(ref_words, hyp_words)
    return distance / len(ref_words)


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate between a single reference and hypothesis."""
    ref_chars = list(reference.strip().lower())
    hyp_chars = list(hypothesis.strip().lower())

    if len(ref_chars) == 0:
        return 0.0 if len(hyp_chars) == 0 else 1.0

    distance = Levenshtein.distance(ref_chars, hyp_chars)
    return distance / len(ref_chars)


def compute_wer(references: List[str], hypotheses: List[str]) -> float:
    """Compute average WER over a batch of reference/hypothesis pairs.

    Returns WER as a percentage (0-100).
    """
    assert len(references) == len(hypotheses)

    total_errors = 0
    total_words = 0

    for ref, hyp in zip(references, hypotheses):
        ref_words = ref.strip().lower().split()
        hyp_words = hyp.strip().lower().split()
        total_errors += Levenshtein.distance(ref_words, hyp_words)
        total_words += len(ref_words)

    if total_words == 0:
        return 0.0

    return (total_errors / total_words) * 100.0


def compute_cer(references: List[str], hypotheses: List[str]) -> float:
    """Compute average CER over a batch. Returns percentage (0-100)."""
    assert len(references) == len(hypotheses)

    total_errors = 0
    total_chars = 0

    for ref, hyp in zip(references, hypotheses):
        ref_chars = list(ref.strip().lower())
        hyp_chars = list(hyp.strip().lower())
        total_errors += Levenshtein.distance(ref_chars, hyp_chars)
        total_chars += len(ref_chars)

    if total_chars == 0:
        return 0.0

    return (total_errors / total_chars) * 100.0
