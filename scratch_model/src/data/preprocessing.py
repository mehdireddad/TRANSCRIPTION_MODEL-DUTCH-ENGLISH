"""Audio preprocessing: raw waveform -> log-mel spectrogram features."""

import torch
import torchaudio
import torchaudio.transforms as T


class AudioPreprocessor:
    """Converts raw audio waveforms to log-mel spectrograms."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        n_fft: int = 400,
        hop_length: int = 160,
        win_length: int = 400,
        fmin: float = 0.0,
        fmax: float = 8000.0,
    ):
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length

        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=fmin,
            f_max=fmax,
            power=2.0,
            normalized=False,
        )

    def load_audio(self, path: str) -> torch.Tensor:
        """Load audio file and resample to target sample rate.

        Returns:
            Tensor of shape [1, num_samples] (mono).
        """
        waveform, sr = torchaudio.load(path)

        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample if needed
        if sr != self.sample_rate:
            resampler = T.Resample(orig_freq=sr, new_freq=self.sample_rate)
            waveform = resampler(waveform)

        return waveform

    def waveform_to_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        """Convert waveform to log-mel spectrogram.

        Args:
            waveform: Tensor of shape [1, num_samples] or [num_samples].

        Returns:
            Log-mel spectrogram of shape [n_mels, T].
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        # Peak normalization
        waveform = waveform / (waveform.abs().max() + 1e-8)

        # Mel spectrogram
        mel = self.mel_transform(waveform)  # [1, n_mels, T]

        # Log scale
        log_mel = torch.clamp(mel, min=1e-10).log10()
        log_mel = torch.maximum(log_mel, log_mel.max() - 8.0)

        # Normalize to roughly [-1, 1]
        log_mel = (log_mel + 4.0) / 4.0

        return log_mel.squeeze(0)  # [n_mels, T]

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        """Process waveform to log-mel spectrogram."""
        return self.waveform_to_mel(waveform)

    def from_file(self, path: str) -> torch.Tensor:
        """Load audio file and convert to log-mel spectrogram."""
        waveform = self.load_audio(path)
        return self.waveform_to_mel(waveform)


def pad_or_trim_mel(mel: torch.Tensor, max_frames: int) -> torch.Tensor:
    """Pad or trim a mel spectrogram to a fixed number of frames.

    Args:
        mel: Tensor of shape [n_mels, T].
        max_frames: Target number of frames.

    Returns:
        Tensor of shape [n_mels, max_frames].
    """
    n_mels, t = mel.shape
    if t > max_frames:
        mel = mel[:, :max_frames]
    elif t < max_frames:
        pad = torch.zeros(n_mels, max_frames - t, dtype=mel.dtype)
        mel = torch.cat([mel, pad], dim=1)
    return mel
