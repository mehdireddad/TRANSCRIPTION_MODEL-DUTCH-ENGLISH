"""Learning rate schedulers for STT training."""

import math
from torch.optim.lr_scheduler import LambdaLR


def get_cosine_schedule_with_warmup(
    optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.0,
):
    """Cosine annealing with linear warmup.

    LR ramps linearly from 0 to peak during warmup,
    then decays following a cosine curve to min_lr_ratio * peak_lr.
    """

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


def get_linear_schedule_with_warmup(
    optimizer,
    warmup_steps: int,
    total_steps: int,
):
    """Linear decay with linear warmup."""

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        return max(
            0.0,
            float(total_steps - current_step) / float(max(1, total_steps - warmup_steps)),
        )

    return LambdaLR(optimizer, lr_lambda)


def get_scheduler(name: str, optimizer, warmup_steps: int, total_steps: int):
    """Factory function for LR schedulers."""
    if name == "cosine":
        return get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    elif name == "linear":
        return get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    else:
        raise ValueError(f"Unknown scheduler: {name}. Use 'cosine' or 'linear'.")
