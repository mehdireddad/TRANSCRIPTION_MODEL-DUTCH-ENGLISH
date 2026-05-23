"""Audio I/O utilities."""

import os
from pathlib import Path

import torch
import torchaudio


SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".wma"}


def get_audio_duration(path: str) -> float:
    """Get audio duration in seconds without loading the full file."""
    info = torchaudio.info(path)
    return info.num_frames / info.sample_rate


def get_audio_info(path: str) -> dict:
    """Get audio file metadata."""
    info = torchaudio.info(path)
    return {
        "sample_rate": info.sample_rate,
        "num_channels": info.num_channels,
        "num_frames": info.num_frames,
        "duration": info.num_frames / info.sample_rate,
        "encoding": info.encoding,
        "bits_per_sample": info.bits_per_sample,
    }


def find_audio_files(directory: str) -> list:
    """Recursively find all audio files in a directory."""
    audio_files = []
    for root, _, files in os.walk(directory):
        for f in files:
            if Path(f).suffix.lower() in SUPPORTED_EXTENSIONS:
                audio_files.append(os.path.join(root, f))
    return sorted(audio_files)


def save_audio(waveform: torch.Tensor, path: str, sample_rate: int = 16000):
    """Save a waveform tensor to a WAV file."""
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    torchaudio.save(path, waveform, sample_rate)


def load_audio_segment(
    path: str,
    offset_sec: float = 0.0,
    duration_sec: float = None,
    target_sr: int = 16000,
) -> torch.Tensor:
    """Load a segment of an audio file.

    Args:
        path: Path to audio file.
        offset_sec: Start time in seconds.
        duration_sec: Duration to load in seconds. None = load all.
        target_sr: Target sample rate for resampling.

    Returns:
        Mono waveform tensor of shape [1, num_samples].
    """
    info = torchaudio.info(path)
    sr = info.sample_rate
    frame_offset = int(offset_sec * sr)
    num_frames = int(duration_sec * sr) if duration_sec else -1

    waveform, sr = torchaudio.load(
        path, frame_offset=frame_offset, num_frames=num_frames
    )

    # Mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample
    if sr != target_sr:
        waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)

    return waveform
