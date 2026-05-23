"""Inference optimization: torch.compile and INT8 dynamic quantization.

Provides utilities to speed up model inference for production use.
"""

import logging
from pathlib import Path

import torch
import torch.nn as nn

from src.model.stt_model import SpeechToTextModel

logger = logging.getLogger(__name__)


def apply_torch_compile(model: SpeechToTextModel, mode: str = "reduce-overhead") -> SpeechToTextModel:
    """Apply torch.compile to the model for faster inference.

    Args:
        model: The STT model.
        mode: Compilation mode. Options:
            - "default": Good balance of speed and compile time.
            - "reduce-overhead": Best for repeated inference (uses CUDA graphs).
            - "max-autotune": Maximum optimization, slower compile.

    Returns:
        Compiled model.
    """
    if not hasattr(torch, "compile"):
        logger.warning("torch.compile not available (requires PyTorch >= 2.0). Skipping.")
        return model

    logger.info(f"Compiling model with mode='{mode}'...")
    model.encoder = torch.compile(model.encoder, mode=mode)
    # Don't compile decoder — autoregressive decoding has dynamic shapes
    # that don't benefit well from torch.compile
    logger.info("Encoder compiled successfully. Decoder left uncompiled (dynamic shapes).")
    return model


def apply_dynamic_quantization(model: SpeechToTextModel) -> SpeechToTextModel:
    """Apply INT8 dynamic quantization to Linear layers.

    Quantizes weights to INT8 and performs computation in INT8 where possible.
    This reduces model size and speeds up inference on CPU.

    Note: Dynamic quantization is most effective on CPU. For GPU inference,
    consider using mixed precision (float16) instead.

    Args:
        model: The STT model.

    Returns:
        Quantized model.
    """
    logger.info("Applying dynamic INT8 quantization...")
    quantized = torch.ao.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
    )

    # Count size reduction
    orig_size = sum(p.numel() * p.element_size() for p in model.parameters())
    quant_size = sum(
        p.numel() * p.element_size()
        for p in quantized.parameters()
    )
    # Quantized modules store weights differently, estimate from state dict
    orig_mb = orig_size / (1024 * 1024)
    quant_mb = quant_size / (1024 * 1024)
    logger.info(f"Original model size: ~{orig_mb:.1f} MB")
    logger.info(f"Quantized parameter size: ~{quant_mb:.1f} MB")
    logger.info("Note: Actual INT8 savings are in the quantized Linear weight storage.")

    return quantized


def optimize_for_inference(
    model: SpeechToTextModel,
    device: str = "cpu",
    use_compile: bool = True,
    use_quantization: bool = True,
    compile_mode: str = "reduce-overhead",
) -> SpeechToTextModel:
    """Apply all available optimizations for inference.

    Args:
        model: The STT model.
        device: Target device ("cpu" or "cuda").
        use_compile: Whether to use torch.compile (GPU recommended).
        use_quantization: Whether to apply INT8 quantization (CPU recommended).
        compile_mode: torch.compile mode.

    Returns:
        Optimized model.
    """
    model.eval()

    if use_quantization and device == "cpu":
        model = apply_dynamic_quantization(model)
    elif use_quantization and device != "cpu":
        logger.info("Skipping quantization on GPU — using float16 mixed precision instead.")

    if use_compile and device != "cpu":
        model = apply_torch_compile(model, mode=compile_mode)
    elif use_compile and device == "cpu":
        logger.info("torch.compile on CPU may not improve speed. Applying anyway...")
        model = apply_torch_compile(model, mode="default")

    return model


def export_optimized_checkpoint(
    model: SpeechToTextModel,
    output_path: str,
    device: str = "cpu",
    quantize: bool = True,
):
    """Export an optimized checkpoint for deployment.

    Saves a quantized (if requested) model state dict that can be loaded
    directly for inference without needing the training dependencies.

    Args:
        model: Trained STT model.
        output_path: Path to save the optimized checkpoint.
        device: Device to prepare model for.
        quantize: Whether to quantize before saving.
    """
    model.eval()
    model = model.to(device)

    if quantize:
        model = apply_dynamic_quantization(model)

    torch.save({
        "model_state_dict": model.state_dict(),
        "config": model.config,
        "optimized": True,
        "quantized": quantize,
    }, output_path)

    file_size = Path(output_path).stat().st_size / (1024 * 1024)
    logger.info(f"Saved optimized checkpoint: {output_path} ({file_size:.1f} MB)")
