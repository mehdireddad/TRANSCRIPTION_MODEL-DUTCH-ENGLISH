"""Data augmentation for audio training: SpecAugment, speed perturbation, noise."""

import random
import torch
import torchaudio.transforms as T


class SpecAugment:
    """SpecAugment: frequency and time masking on mel spectrograms.

    Reference: https://arxiv.org/abs/1904.08779
    """

    def __init__(
        self,
        freq_mask_param: int = 27,
        time_mask_param: int = 100,
        n_freq_masks: int = 2,
        n_time_masks: int = 5,
    ):
        self.freq_mask = T.FrequencyMasking(freq_mask_param=freq_mask_param)
        self.time_mask = T.TimeMasking(time_mask_param=time_mask_param)
        self.n_freq_masks = n_freq_masks
        self.n_time_masks = n_time_masks

    def __call__(self, mel: torch.Tensor) -> torch.Tensor:
        """Apply SpecAugment to a mel spectrogram.

        Args:
            mel: Tensor of shape [n_mels, T] or [batch, n_mels, T].

        Returns:
            Augmented mel spectrogram with same shape.
        """
        needs_batch = mel.dim() == 2
        if needs_batch:
            mel = mel.unsqueeze(0)

        for _ in range(self.n_freq_masks):
            mel = self.freq_mask(mel)
        for _ in range(self.n_time_masks):
            mel = self.time_mask(mel)

        if needs_batch:
            mel = mel.squeeze(0)

        return mel


class SpeedPerturbation:
    """Speed perturbation by resampling the waveform."""

    def __init__(
        self,
        sample_rate: int = 16000,
        factors: list = None,
    ):
        self.sample_rate = sample_rate
        self.factors = factors or [0.9, 1.0, 1.1]

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        """Apply random speed perturbation.

        Args:
            waveform: Tensor of shape [1, num_samples] or [num_samples].

        Returns:
            Speed-perturbed waveform.
        """
        factor = random.choice(self.factors)
        if factor == 1.0:
            return waveform

        orig_freq = int(self.sample_rate * factor)
        resampler = T.Resample(orig_freq=orig_freq, new_freq=self.sample_rate)
        return resampler(waveform)


class NoiseInjection:
    """Additive Gaussian noise injection at random SNR."""

    def __init__(self, snr_range: tuple = (5, 20)):
        self.snr_min, self.snr_max = snr_range

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        """Add Gaussian noise at a random SNR level.

        Args:
            waveform: Tensor of shape [1, num_samples].

        Returns:
            Noisy waveform.
        """
        snr_db = random.uniform(self.snr_min, self.snr_max)
        signal_power = waveform.pow(2).mean()
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = torch.randn_like(waveform) * noise_power.sqrt()
        return waveform + noise


class AudioAugmentor:
    """Combines all augmentations into a single pipeline."""

    def __init__(self, config):
        self.spec_augment = None
        self.speed_perturb = None
        self.noise_inject = None

        if config.use_spec_augment:
            self.spec_augment = SpecAugment(
                freq_mask_param=config.spec_augment_freq_width,
                time_mask_param=config.spec_augment_time_width,
                n_freq_masks=config.spec_augment_freq_masks,
                n_time_masks=config.spec_augment_time_masks,
            )

        if config.speed_perturb:
            self.speed_perturb = SpeedPerturbation(
                factors=config.speed_perturb_factors,
            )

        if config.noise_augment:
            self.noise_inject = NoiseInjection(
                snr_range=config.noise_snr_range,
            )

    def augment_waveform(self, waveform: torch.Tensor) -> torch.Tensor:
        """Apply waveform-level augmentations."""
        if self.speed_perturb is not None:
            waveform = self.speed_perturb(waveform)
        if self.noise_inject is not None:
            waveform = self.noise_inject(waveform)
        return waveform

    def augment_mel(self, mel: torch.Tensor) -> torch.Tensor:
        """Apply spectrogram-level augmentations."""
        if self.spec_augment is not None:
            mel = self.spec_augment(mel)
        return mel
