"""Dataset classes for Dutch/English STT training using FLEURS, LibriSpeech, and local audio."""

import csv
import io
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torchaudio
import soundfile as sf
from torch.utils.data import Dataset, DataLoader, Sampler
from datasets import load_dataset, Audio

from src.data.preprocessing import AudioPreprocessor, pad_or_trim_mel
from src.data.augmentation import AudioAugmentor
from src.data.tokenizer import STTTokenizer


def decode_audio_safe(audio_item: dict, target_sr: int) -> torch.Tensor:
    """Decode audio from a HuggingFace dataset item safely.

    Falls back through multiple methods to handle audio decoding
    without depending on torchcodec/ffmpeg.

    Returns:
        Mono waveform tensor [1, num_samples] at target_sr.
    """
    # Method 1: array is already decoded
    if "array" in audio_item and audio_item["array"] is not None:
        array = audio_item["array"]
        if isinstance(array, np.ndarray):
            waveform = torch.tensor(array, dtype=torch.float32)
        else:
            waveform = torch.tensor(np.array(array), dtype=torch.float32)

        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        sr = audio_item.get("sampling_rate", target_sr)
        if sr != target_sr:
            waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)
        return waveform

    # Method 2: load from file path
    if "path" in audio_item and audio_item["path"]:
        waveform, sr = torchaudio.load(audio_item["path"])
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != target_sr:
            waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)
        return waveform

    # Method 3: load from bytes
    if "bytes" in audio_item and audio_item["bytes"]:
        audio_bytes = io.BytesIO(audio_item["bytes"])
        data, sr = sf.read(audio_bytes, dtype="float32")
        waveform = torch.tensor(data, dtype=torch.float32)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.dim() == 2:
            waveform = waveform.mean(dim=1, keepdim=True).T
        if sr != target_sr:
            waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)
        return waveform

    raise ValueError("Cannot decode audio: no array, path, or bytes found")


class STTDataset(Dataset):
    """Speech-to-text dataset that loads from HuggingFace datasets.

    Supports:
        - google/fleurs (Dutch: nl_nl, English: en_us)
        - librispeech_asr (English)
        - mozilla-foundation/common_voice_* (if authenticated)
    """

    def __init__(
        self,
        dataset_name: str,
        language: str,
        split: str,
        tokenizer: STTTokenizer,
        preprocessor: AudioPreprocessor,
        augmentor: Optional[AudioAugmentor] = None,
        max_audio_seconds: int = 30,
        max_target_length: int = 448,
    ):
        self.language = language
        self.tokenizer = tokenizer
        self.preprocessor = preprocessor
        self.augmentor = augmentor
        self.max_audio_seconds = max_audio_seconds
        self.max_target_length = max_target_length
        self.max_audio_frames = (max_audio_seconds * preprocessor.sample_rate) // preprocessor.hop_length

        # Load dataset based on type
        if "fleurs" in dataset_name:
            lang_code = "nl_nl" if language == "nl" else "en_us"
            self.hf_dataset = load_dataset(dataset_name, lang_code, split=split)
            self.text_column = "transcription"
        elif "librispeech" in dataset_name:
            # LibriSpeech splits: train.clean.100, train.clean.360, train.other.500
            # For training, concatenate clean.100 + clean.360 + other.500
            if split == "train":
                from datasets import concatenate_datasets
                splits = []
                for s in ["train.clean.100", "train.clean.360", "train.other.500"]:
                    try:
                        splits.append(load_dataset(dataset_name, split=s))
                    except Exception:
                        pass
                if splits:
                    self.hf_dataset = concatenate_datasets(splits)
                else:
                    self.hf_dataset = load_dataset(dataset_name, split="train.clean.100")
            elif split == "validation":
                self.hf_dataset = load_dataset(dataset_name, split="validation.clean")
            elif split == "test":
                self.hf_dataset = load_dataset(dataset_name, split="test.clean")
            else:
                self.hf_dataset = load_dataset(dataset_name, split=split)
            self.text_column = "text"
        elif "common_voice" in dataset_name:
            self.hf_dataset = load_dataset(dataset_name, language, split=split)
            self.text_column = "sentence"
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")

        # Do NOT use cast_column with Audio() - we handle decoding ourselves
        # to avoid torchcodec dependency issues on Windows

    def __len__(self) -> int:
        return len(self.hf_dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.hf_dataset[idx]

        # Audio - use safe decoder
        audio_item = item["audio"]
        waveform = decode_audio_safe(audio_item, self.preprocessor.sample_rate)

        # Skip too-long audio
        max_samples = self.max_audio_seconds * self.preprocessor.sample_rate
        if waveform.shape[1] > max_samples:
            waveform = waveform[:, :max_samples]

        # Waveform augmentation (speed perturbation, noise)
        if self.augmentor is not None:
            waveform = self.augmentor.augment_waveform(waveform)

        # Convert to mel spectrogram
        mel = self.preprocessor(waveform)  # [n_mels, T]

        # Spectrogram augmentation (SpecAugment)
        if self.augmentor is not None:
            mel = self.augmentor.augment_mel(mel)

        mel_length = mel.shape[1]

        # Text
        text = item[self.text_column]
        token_ids = self.tokenizer.encode(
            text, language=self.language, add_bos=True, add_eos=True
        )

        # Truncate if too long
        if len(token_ids) > self.max_target_length:
            token_ids = token_ids[: self.max_target_length - 1] + [self.tokenizer.eos_id]

        token_length = len(token_ids)

        return {
            "mel": mel,                                          # [n_mels, T]
            "mel_length": torch.tensor(mel_length),              # scalar
            "token_ids": torch.tensor(token_ids, dtype=torch.long),
            "token_length": torch.tensor(token_length),          # scalar
            "language": self.language,
        }


class LocalAudioDataset(Dataset):
    """Dataset that loads local audio files from a CSV manifest.

    Manifest format (pipe-separated):
        audio_path|transcription|duration|confidence|source_file|language
    """

    def __init__(
        self,
        manifest_path: str,
        project_root: str,
        language: str,
        tokenizer: STTTokenizer,
        preprocessor: AudioPreprocessor,
        augmentor: Optional[AudioAugmentor] = None,
        max_audio_seconds: int = 30,
        max_target_length: int = 448,
        min_confidence: float = 0.0,
    ):
        self.language = language
        self.tokenizer = tokenizer
        self.preprocessor = preprocessor
        self.augmentor = augmentor
        self.max_audio_seconds = max_audio_seconds
        self.max_target_length = max_target_length
        self.project_root = project_root

        # Load manifest
        self.samples = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="|")
            for row in reader:
                if float(row.get("confidence", 1.0)) >= min_confidence:
                    self.samples.append(row)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.samples[idx]

        # Load audio
        audio_path = os.path.join(self.project_root, row["audio_path"])
        waveform, sr = torchaudio.load(audio_path)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.preprocessor.sample_rate:
            waveform = torchaudio.transforms.Resample(sr, self.preprocessor.sample_rate)(waveform)

        # Trim if too long
        max_samples = self.max_audio_seconds * self.preprocessor.sample_rate
        if waveform.shape[1] > max_samples:
            waveform = waveform[:, :max_samples]

        # Waveform augmentation
        if self.augmentor is not None:
            waveform = self.augmentor.augment_waveform(waveform)

        # Convert to mel spectrogram
        mel = self.preprocessor(waveform)

        # Spectrogram augmentation
        if self.augmentor is not None:
            mel = self.augmentor.augment_mel(mel)

        mel_length = mel.shape[1]

        # Tokenize text
        text = row["transcription"]
        token_ids = self.tokenizer.encode(
            text, language=self.language, add_bos=True, add_eos=True
        )

        if len(token_ids) > self.max_target_length:
            token_ids = token_ids[: self.max_target_length - 1] + [self.tokenizer.eos_id]

        token_length = len(token_ids)

        return {
            "mel": mel,
            "mel_length": torch.tensor(mel_length),
            "token_ids": torch.tensor(token_ids, dtype=torch.long),
            "token_length": torch.tensor(token_length),
            "language": self.language,
        }


class MultilingualDataset(Dataset):
    """Combines multiple STTDatasets with configurable language ratios."""

    def __init__(
        self,
        datasets: List[STTDataset],
        dutch_ratio: float = 0.7,
    ):
        self.datasets = datasets
        self.dutch_ratio = dutch_ratio

        # Build flat index mapping
        self._build_index()

    def _build_index(self):
        """Build an index mapping global idx -> (dataset_idx, local_idx)."""
        self.index_map = []
        for ds_idx, ds in enumerate(self.datasets):
            for local_idx in range(len(ds)):
                self.index_map.append((ds_idx, local_idx))

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ds_idx, local_idx = self.index_map[idx]
        return self.datasets[ds_idx][local_idx]


class DutchPrioritySampler(Sampler):
    """Sampler that ensures dutch_ratio fraction of each batch is Dutch."""

    def __init__(
        self,
        dataset: MultilingualDataset,
        batch_size: int,
        dutch_ratio: float = 0.7,
        shuffle: bool = True,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.dutch_ratio = dutch_ratio
        self.shuffle = shuffle

        # Separate indices by language
        self.dutch_indices = []
        self.other_indices = []
        for global_idx, (ds_idx, _) in enumerate(dataset.index_map):
            if dataset.datasets[ds_idx].language == "nl":
                self.dutch_indices.append(global_idx)
            else:
                self.other_indices.append(global_idx)

    def __iter__(self):
        dutch = list(self.dutch_indices)
        other = list(self.other_indices)

        if self.shuffle:
            random.shuffle(dutch)
            random.shuffle(other)

        dutch_per_batch = max(1, int(self.batch_size * self.dutch_ratio))
        other_per_batch = self.batch_size - dutch_per_batch

        indices = []
        di, oi = 0, 0

        while di < len(dutch) or oi < len(other):
            batch = []

            # Add Dutch samples
            for _ in range(dutch_per_batch):
                if di < len(dutch):
                    batch.append(dutch[di])
                    di += 1

            # Add other samples
            for _ in range(other_per_batch):
                if oi < len(other):
                    batch.append(other[oi])
                    oi += 1

            if self.shuffle:
                random.shuffle(batch)

            indices.extend(batch)

        return iter(indices)

    def __len__(self) -> int:
        return len(self.dataset)


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Collate variable-length mel spectrograms and token sequences into a batch."""
    # Find max lengths in this batch
    max_mel_len = max(item["mel"].shape[1] for item in batch)
    max_token_len = max(item["token_length"].item() for item in batch)

    n_mels = batch[0]["mel"].shape[0]
    batch_size = len(batch)

    # Pre-allocate padded tensors
    mel_batch = torch.zeros(batch_size, n_mels, max_mel_len)
    mel_lengths = torch.zeros(batch_size, dtype=torch.long)
    token_batch = torch.zeros(batch_size, max_token_len, dtype=torch.long)
    token_lengths = torch.zeros(batch_size, dtype=torch.long)

    for i, item in enumerate(batch):
        mel_len = item["mel"].shape[1]
        tok_len = item["token_length"].item()

        mel_batch[i, :, :mel_len] = item["mel"]
        mel_lengths[i] = mel_len
        token_batch[i, :tok_len] = item["token_ids"]
        token_lengths[i] = tok_len

    return {
        "mel": mel_batch,                # [B, n_mels, T_max]
        "mel_lengths": mel_lengths,      # [B]
        "token_ids": token_batch,        # [B, S_max]
        "token_lengths": token_lengths,  # [B]
    }


def create_dataloaders(
    train_config,
    tokenizer: STTTokenizer,
    preprocessor: AudioPreprocessor,
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation DataLoaders from config."""
    augmentor = AudioAugmentor(train_config)

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    project_root = os.path.dirname(project_root)  # up from src/ to project root

    # Build training datasets
    train_datasets = []
    for ds_spec in train_config.train_datasets:
        if ds_spec.startswith("local:"):
            # Local manifest dataset, format: "local:path/to/manifest.csv:lang"
            _, manifest_path, lang = ds_spec.split(":", 2)
            manifest_full = os.path.join(project_root, manifest_path)
            ds = LocalAudioDataset(
                manifest_path=manifest_full,
                project_root=project_root,
                language=lang,
                tokenizer=tokenizer,
                preprocessor=preprocessor,
                augmentor=augmentor,
                max_audio_seconds=30,
            )
        else:
            name, lang = ds_spec.rsplit(":", 1)
            ds = STTDataset(
                dataset_name=name,
                language=lang,
                split="train",
                tokenizer=tokenizer,
                preprocessor=preprocessor,
                augmentor=augmentor,
                max_audio_seconds=30,
            )
        train_datasets.append(ds)

    multilingual_train = MultilingualDataset(
        train_datasets, dutch_ratio=train_config.dutch_ratio
    )
    train_sampler = DutchPrioritySampler(
        multilingual_train,
        batch_size=train_config.batch_size,
        dutch_ratio=train_config.dutch_ratio,
        shuffle=True,
    )
    train_loader = DataLoader(
        multilingual_train,
        batch_size=train_config.batch_size,
        sampler=train_sampler,
        collate_fn=collate_fn,
        num_workers=train_config.num_workers,
        pin_memory=train_config.pin_memory,
        drop_last=True,
    )

    # Build validation datasets
    val_datasets = []
    for ds_spec in train_config.val_datasets:
        name, lang = ds_spec.rsplit(":", 1)
        ds = STTDataset(
            dataset_name=name,
            language=lang,
            split="validation",
            tokenizer=tokenizer,
            preprocessor=preprocessor,
            augmentor=None,
            max_audio_seconds=30,
        )
        val_datasets.append(ds)

    multilingual_val = MultilingualDataset(val_datasets, dutch_ratio=1.0)
    val_loader = DataLoader(
        multilingual_val,
        batch_size=train_config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=train_config.num_workers,
        pin_memory=train_config.pin_memory,
    )

    return train_loader, val_loader
